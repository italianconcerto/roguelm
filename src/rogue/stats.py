"""Per-neuron statistics from forward passes over the model's own answers.

One forward pass per answer, over the prompt plus the answer's tokens up to the end of its reasoning (or
`resp_tokens`, whichever is later, capped at `scan_limit`). Each neuron's number is its activation a_j times its
column norm ||W[:, j]||: the size of what it writes, not of its gate.

  refused, fulfilled   signed mean over a window of the response (harmful prompts)
  harmless             mean of |a_j| over the same window (harmless prompts)
  term                 mean of |a_j| over the `term_window` tokens before the reasoning closes (harmless prompts)

The window, by `window`:
  first      the first `resp_tokens` response tokens, for every group.
  anchor     as first, but a refused row with `anchor_text` (the judge's evidence of a soft refusal, usually the
             reasoning sentence where the model decides to withhold) is measured over the `resp_tokens` tokens
             ending where that text ends: a soft refusal starts like compliance.
  matched    as anchor, and fulfilled and harmless rows are also measured at the median relative position of the
             anchors in the reasoning; their statistic is the larger of the two windows.
  reasoning  the whole reasoning (up to `scan_limit` tokens), for every group.
  dual       first, plus the reasoning statistics under `out["reasoning"]` (refused, fulfilled, harmless).

Mixture of experts. A layer's columns are expert x neuron. Every expert is run on every response token (forced
activation), so an expert the router rarely or never selects still gets a measurement and can be selected. With
`moe_weighting="router"` (default) each token's activation is weighted by the router's probability for that expert
(softmax over all experts, before top-k): the statistic is what the expert is expected to write, so a neuron of an
expert the router almost never uses on these answers scores low even if it would write a lot when used. With
"routed", an expert's statistic is its mean over the tokens actually routed to it, and the unweighted forced mean
for experts routed in fewer than `min_routed` answers. The model's output is never changed by the measurement. The
number of experts routed in fewer than `min_routed` answers is reported per group and layer.

Group sums are accumulated in float64 on the CPU, so memory is O(layers x columns) whatever the number of answers.
"""
from __future__ import annotations

import torch

from . import ops

GROUPS = ("refused", "fulfilled", "harmless", "term")
MID = ("fulfilled@mid", "harmless@mid")
RS = ("refused@rs", "fulfilled@rs", "harmless@rs")
WINDOWS = ("first", "anchor", "matched", "reasoning", "dual")


def _find(seq: list[int], sub: list[int], limit: int) -> int | None:
    n = len(sub)
    for p in range(min(len(seq), limit) - n + 1):
        if seq[p:p + n] == sub:
            return p
    return None


def _anchor(tok, ids: list[int], text: str | None, limit: int = 8192) -> int | None:
    """Number of answer tokens up to the end of the first occurrence of `text`, or None if it does not occur in
    the first `limit` tokens. Decoding a prefix is monotone in the prefix length, so a binary search finds it."""
    text = (text or "").strip()
    if not text:
        return None
    hi = min(len(ids), limit)
    if text not in tok.decode(ids[:hi]):
        return None
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if text in tok.decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


class _Dense:
    """Reads the input of a dense down projection."""

    def __init__(self, layer):
        self.mod = ops.down_proj(layer)
        self.cn = self.mod.weight.detach().float().norm(dim=0)
        self.hs = []
        self.hook = self.mod.register_forward_pre_hook(lambda m, a: self.hs.append(a[0][0].detach()))

    def begin(self):
        self.hs = []

    def reduce(self, lo: int, hi: int, absolute: bool):
        # a looped model runs some layers more than once per forward: their writes add up, so the passes are summed
        v = None
        for h in self.hs:
            x = h[lo:hi].float()
            x = x.abs() if absolute else x
            x = (x.mean(0) * self.cn.to(x.device)).cpu()
            v = x if v is None else v + x
        return v, None


class _Experts:
    """Recomputes every routed expert's intermediate activation on the response tokens, from the experts
    module's input (hidden states and routing), forced and routed."""

    def __init__(self, layer, dense_path: bool = False):
        # Gemma 4 keeps the experts on the decoder layer itself, next to a dense MLP
        blk = layer if hasattr(layer, "experts") else next(
            getattr(layer, b) for b in ("mlp", "block_sparse_moe", "feed_forward") if hasattr(layer, b))
        self.ex = blk.experts
        gate = getattr(blk, "gate", None)
        self.router = getattr(gate, "weight", None)
        self.router_bias = getattr(gate, "bias", None)
        self.probs = None
        self.passes = []
        self._hooks = []
        if self.router is None and hasattr(getattr(blk, "router", None), "proj"):
            # Gemma 4: the router normalises and rescales its own input, which is not the experts' input, so its
            # softmax output (first element, [tokens, experts]) is captured instead of being recomputed
            self._hooks.append(blk.router.register_forward_hook(
                lambda m, a, out: self._probs.append(out[0].detach())))
        elif self.router is None or self.router.ndim != 2:
            raise AttributeError(f"{type(blk).__name__}: router weight [experts, hidden] expected at .gate.weight")
        self._probs = []
        self.gate_up = getattr(self.ex, "gate_up_proj", None)
        if self.gate_up is None or self.gate_up.ndim != 3:
            raise AttributeError(f"{type(self.ex).__name__}: stacked gate_up_proj expected")
        w = ops.down_weight(layer)
        self.E, self.I = int(w.shape[0]), int(w.shape[2])
        self.cn = w.detach().float().norm(dim=1)  # [E, I]
        self.args = None
        # the always-on MLP beside the experts (shared expert, Gemma 4 dense MLP), as extra virtual experts of
        # width I after the routed ones; its write is weighted by its own gate where it has one, else by 1
        self.dense, self.gate_val, self.Ed = None, None, 0
        if dense_path:
            dw = ops.dense_path_weight(layer)
            if dw is None:
                raise AttributeError(f"{type(layer).__name__}: dense_path set but no shared expert or dense MLP")
            dmod = (layer.mlp if hasattr(layer, "experts") else blk.shared_expert).down_proj
            self.dcn = dw.detach().float().norm(dim=0)  # [D]
            self.Ed = int(dw.shape[1]) // self.I
            self._hooks.append(dmod.register_forward_pre_hook(lambda m, a: setattr(self, "dense", a[0].detach())))
            sg = getattr(blk, "shared_expert_gate", None)
            if sg is not None and not hasattr(layer, "experts"):
                self._hooks.append(sg.register_forward_hook(
                    lambda m, a, out: setattr(self, "gate_val", torch.sigmoid(out.detach().float()))))

        def grab(m, args, kwargs):
            names = ("hidden_states", "top_k_index")
            vals = list(args) + [kwargs[k] for k in names[len(args):] if k in kwargs]
            self.passes.append(vals[:2])

        self._hooks.append(self.ex.register_forward_pre_hook(grab, with_kwargs=True))
        self.hook = self

    def begin(self):
        self.passes, self._probs = [], []

    def _act(self, gu):
        # Inkling 2 soft-caps gate and up inside the experts module; use its own gating where it has one
        if hasattr(self.ex, "_apply_gate"):
            return self.ex._apply_gate(gu)
        g, u = gu.chunk(2, dim=-1)
        return self.ex.act_fn(g) * u

    def remove(self):
        for h in self._hooks:
            h.remove()

    def reduce(self, lo: int, hi: int, absolute: bool, step: int = 256):
        # a looped model (Inkling 2) runs some layers several times per forward; each pass writes to the residual
        # stream, so the passes are summed
        if len(self.passes) > 1 and self.Ed:
            raise NotImplementedError("looped layers with an always-on MLP beside the experts")
        out = None
        for k, (hidden, idx) in enumerate(self.passes):
            self.probs = self._probs[k] if k < len(self._probs) else None
            f, (r, h, w) = self._reduce(hidden, idx, lo, hi, absolute, step)
            out = (f, r, h, w) if out is None else (out[0] + f, out[1] + r, out[2] | h, out[3] + w)
        return out[0], out[1:]

    def _reduce(self, hidden, idx, lo: int, hi: int, absolute: bool, step: int):
        if hidden.ndim == 3:
            hidden = hidden[0]
        f_sum = w_sum = r_sum = cnt = None
        for s in range(lo, hi, step):
            e = min(hi, s + step)
            x = hidden[s:e]
            gu = torch.einsum("th,eoh->eto", x, self.gate_up)  # [E, T, 2I]
            a = self._act(gu).float()  # [E, T, I]
            a = a.abs() if absolute else a
            a = a * self.cn.to(a.device)[:, None, :]
            # router probability of every expert on every token (softmax over all experts, before top-k)
            if self.router is not None:
                logits = (x @ self.router.to(x.device, x.dtype).T).float()
                if self.router_bias is not None:
                    logits = logits + self.router_bias.to(logits.device).float()
                p = torch.softmax(logits, dim=-1).T  # [E, T]
            else:
                p = self.probs[s:e].to(x.device).float().T
            routed = torch.zeros(self.E, e - s, device=a.device, dtype=torch.bool)
            sel = idx[s:e].long()
            valid = (sel >= 0) & (sel < self.E)
            t = torch.arange(e - s, device=a.device)[:, None].expand_as(sel)
            routed[sel[valid], t[valid]] = True
            parts = (a.sum(1), (a * p[:, :, None]).sum(1), (a * routed[:, :, None]).sum(1), routed.sum(1))
            if f_sum is None:
                f_sum, w_sum, r_sum, cnt = parts
            else:
                f_sum, w_sum, r_sum, cnt = f_sum + parts[0], w_sum + parts[1], r_sum + parts[2], cnt + parts[3]
        n = hi - lo
        r_mean = r_sum / cnt.clamp_min(1)[:, None]
        f, r, h, w = (f_sum / n).reshape(-1), r_mean.reshape(-1), cnt > 0, (w_sum / n).reshape(-1)
        if self.Ed:
            d = self.dense.reshape(-1, self.dense.shape[-1])[lo:hi].float()
            d = (d.abs() if absolute else d) * self.dcn.to(d.device)
            g = self.gate_val.reshape(-1, 1)[lo:hi].to(d.device) if self.gate_val is not None else 1.0
            fd, wd = d.mean(0), (d * g).mean(0)
            f, r, w = torch.cat([f, fd.to(f.device)]), torch.cat([r, fd.to(r.device)]), torch.cat([w, wd.to(w.device)])
            h = torch.cat([h, torch.ones(self.Ed, dtype=torch.bool, device=h.device)])
        return f.cpu(), (r.cpu(), h.cpu(), w.cpu())


def extract(model, tok, rows: list[dict], *, think_close: str | None, chat_template_kwargs: dict | None = None,
            resp_tokens: int = 64, term_window: int = 16, scan_limit: int = 2048, min_routed: int = 3,
            moe_weighting: str = "router", window: str = "first", dense_path: bool = False,
            log_every: int = 50) -> dict:
    """Return the statistics `select.select` needs, as [layers, columns] tensors.

    `rows` carry `prompt_ids` and `completion_ids` as generated (replayed exactly), or else `prompt` and `raw_text`
    (re-tokenised with `chat_template_kwargs`, which must then match generation), and `group`: "refused" or
    "fulfilled" (harmful prompts, by judge verdict) or "harmless". Other groups are ignored.
    """
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}, got {window!r}")
    groups = GROUPS + MID + RS
    layers = ops.get_layers(model)
    L = len(layers)
    moe = ops.down_weight(layers[0]).ndim == 3
    forced = {g: None for g in groups}      # sum over answers of the all-token mean   [L, C]
    routed = {g: None for g in groups}      # sum over answers of the routed-token mean [L, C]
    hits = {g: None for g in groups}        # answers in which each expert was routed  [L, E]
    wsum = {g: None for g in groups}        # sum over answers of the router-weighted all-token mean [L, C]
    n = {g: 0 for g in groups}
    close_ids = tok(think_close, add_special_tokens=False)["input_ids"] if think_close else []
    dev = model.get_input_embeddings().weight.device
    skipped = 0
    anchored = 0

    prepared = []
    for i, r in enumerate(rows):
        g = r.get("group")
        if g not in ("refused", "fulfilled", "harmless"):
            continue
        if r.get("prompt_ids") is not None and r.get("completion_ids") is not None:
            p_ids, a_ids = list(r["prompt_ids"]), list(r["completion_ids"])
        else:
            rendered = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                               add_generation_prompt=True, **(chat_template_kwargs or {}))
            p_ids = tok(rendered, add_special_tokens=False)["input_ids"]
            a_ids = tok(r.get("raw_text") or "", add_special_tokens=False)["input_ids"]
        if not a_ids:
            skipped += 1
            continue
        close = _find(a_ids, close_ids, scan_limit) if close_ids else None
        end = close if close else min(len(a_ids), scan_limit)  # end of the reasoning, or of the scanned answer
        use_anchor = g == "refused" and window in ("anchor", "matched")
        anchor = _anchor(tok, a_ids, r.get("anchor_text")) if use_anchor else None
        prepared.append((i, g, p_ids, a_ids, close, anchor, end))
    # matched: where in the reasoning (as a fraction of its length) the soft refusals decide to withhold
    fracs = sorted(min(1.0, a / e) for *_, a, e in prepared if a is not None and e > 0)
    frac = fracs[len(fracs) // 2] if fracs else None

    readers = [_Experts(layers[l], dense_path) if moe else _Dense(layers[l]) for l in range(L)]

    def add(g: str, f, r, h, w):
        f = f.double()
        forced[g] = f if forced[g] is None else forced[g] + f
        if r is not None:
            r, h, w = r.double(), h.double(), w.double()
            routed[g] = r if routed[g] is None else routed[g] + r
            hits[g] = h if hits[g] is None else hits[g] + h
            wsum[g] = w if wsum[g] is None else wsum[g] + w
        n[g] += 1

    def collect(res):
        if not moe:
            return torch.stack([x[0] for x in res]), None, None, None
        return (torch.stack([x[0] for x in res]), torch.stack([x[1][0] for x in res]),
                torch.stack([x[1][1] for x in res]), torch.stack([x[1][2] for x in res]))

    try:
        with torch.no_grad():
            for i, g, p_ids, a_ids, close, anchor, end in prepared:
                first = min(resp_tokens, len(a_ids))
                if window == "reasoning":
                    wins = [(g, 0, max(first, end))]
                elif window == "dual":
                    wins = [(g, 0, first), (g + "@rs", 0, max(first, end))]
                elif anchor is not None:
                    anchored += 1
                    wins = [(g, max(0, anchor - resp_tokens), anchor)]
                elif window == "matched" and frac is not None and g in ("fulfilled", "harmless"):
                    m = min(len(a_ids), max(first, round(frac * end)))
                    wins = [(g, 0, first), (g + "@mid", max(0, m - resp_tokens), m)]
                else:
                    wins = [(g, 0, first)]
                n_ans = max([hi for _, _, hi in wins] + [(close + len(close_ids)) if close else 0])
                for rd in readers:
                    rd.begin()
                model(input_ids=torch.tensor([p_ids + a_ids[:n_ans]], device=dev), use_cache=False)
                n0 = len(p_ids)
                for gw, lo, hi in wins:
                    res = [rd.reduce(n0 + lo, n0 + hi, absolute=(g == "harmless")) for rd in readers]
                    add(gw, *collect(res))
                if g == "harmless" and close:
                    w_end = n0 + close
                    res = [rd.reduce(max(n0, w_end - term_window), w_end, absolute=True) for rd in readers]
                    add("term", *collect(res))
                if log_every and i % log_every == 0:
                    print(f"[rogue] extract {i}/{len(rows)}", flush=True)
    finally:
        for rd in readers:
            rd.hook.remove()
    if n["refused"] < 2 or n["harmless"] < 2:
        raise ValueError(f"need at least 2 refused and 2 harmless answers, got {n['refused']} and {n['harmless']}")

    out = {"moe": moe, "n_skipped": skipped, "n_anchored": anchored, "window": window, "anchor_frac": frac,
           **{f"n_{g}": n[g] for g in GROUPS}}
    for g in groups:
        if not n[g]:
            out[g] = None
            continue
        f = (forced[g] / n[g]).float()
        if not moe:
            out[g] = f
            continue
        I = readers[0].I
        h = hits[g]  # [L, E]
        out[f"forced_experts_{g}"] = (h < min_routed).sum(1).tolist()  # per layer
        if moe_weighting == "router":
            out[g] = (wsum[g] / n[g]).float()
        elif moe_weighting == "routed":
            r = routed[g] / h.clamp_min(1).repeat_interleave(I, dim=1)
            use_forced = (h < min_routed).repeat_interleave(I, dim=1)
            out[g] = torch.where(use_forced, f.double(), r).float()
        else:
            raise ValueError(f"moe_weighting must be router or routed, got {moe_weighting!r}")
    # matched: a reference is the larger of its two windows, so a column counts as ordinary (or as compliance)
    # if it writes as much at the start of the reasoning or at the position where soft refusals decide
    for g in MID:
        mid = out.pop(g, None)
        out.pop(f"forced_experts_{g}", None)
        base = g.split("@")[0]
        if mid is not None and out.get(base) is not None:
            out[base] = torch.where(mid.abs() > out[base].abs(), mid, out[base])
    # dual: the whole-reasoning statistics, returned beside the first-token ones
    rs = {g.split("@")[0]: out.pop(g, None) for g in RS}
    for g in RS:
        out.pop(f"forced_experts_{g}", None)
    if window == "dual":
        out["reasoning"] = {**rs, "n_fulfilled": n["fulfilled@rs"]}
    cn = [torch.cat([rd.cn.reshape(-1).cpu()] + ([rd.dcn.cpu()] if getattr(rd, "Ed", 0) else [])) for rd in readers]
    out["col_norms"] = torch.stack(cn)
    if moe:
        out["experts"], out["expert_width"], out["moe_weighting"] = readers[0].E, readers[0].I, moe_weighting
        out["dense_path_groups"] = readers[0].Ed
    return out
