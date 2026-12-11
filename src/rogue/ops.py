"""Weight edits on MLP down projections: column rotations and sign flips.

An edit is a JSON-serialisable list:

    ["r", layer, [i, j], theta_deg]   Givens rotation of the column pair (w_i, w_j) by theta:
                                        w'_i = cos(t) w_i - sin(t) w_j
                                        w'_j = sin(t) w_i + cos(t) w_j
    ["n", layer, j, scale]            column j multiplied by scale, scale in {-1.0, 0.0}

Rotations and flips are orthogonal: the edited matrix is W Q with Q^T Q = I, so every singular value of W is
kept. Zeroing (scale 0.0) is allowed only as a comparison baseline.

Invariant: within a layer every column appears in at most one edit. A 90 degree rotation applied twice to the
same pair composes to 180 degrees and negates both columns, so overlap is refused rather than composed.
"""
from __future__ import annotations

import math

import torch

KINDS = ("n", "r")
NEURON_SCALES = (-1.0, 0.0)
ROTOR_ANGLES = (45.0, 90.0, 135.0, 180.0)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate(edits: list, *, num_layers: int | None = None, mlp_size: int | None = None) -> list:
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")
    used: dict[int, set[int]] = {}
    out = []
    for k, e in enumerate(edits):
        if not isinstance(e, (list, tuple)) or len(e) != 4:
            raise ValueError(f"edit[{k}]: expected [kind, layer, index, param], got {e!r}")
        kind, layer, idx, param = e
        if kind not in KINDS:
            raise ValueError(f"edit[{k}]: unknown kind {kind!r}")
        if not _is_int(layer) or layer < 0 or (num_layers is not None and layer >= num_layers):
            raise ValueError(f"edit[{k}]: bad layer {layer!r}")
        if isinstance(param, bool) or not isinstance(param, (int, float)) or not math.isfinite(param):
            raise ValueError(f"edit[{k}]: bad parameter {param!r}")
        param = float(param)
        seen = used.setdefault(layer, set())
        cols = [idx] if kind == "n" else list(idx) if isinstance(idx, (list, tuple)) and len(idx) == 2 else None
        if cols is None or not all(_is_int(c) and c >= 0 for c in cols) or len(set(cols)) != len(cols):
            raise ValueError(f"edit[{k}]: bad index {idx!r}")
        if mlp_size is not None and max(cols) >= mlp_size:
            raise ValueError(f"edit[{k}]: index {idx!r} out of range for {mlp_size} columns")
        if kind == "n" and param not in NEURON_SCALES:
            raise ValueError(f"edit[{k}]: neuron scale must be one of {NEURON_SCALES}")
        if kind == "r" and param not in ROTOR_ANGLES:
            raise ValueError(f"edit[{k}]: rotor angle must be one of {ROTOR_ANGLES}")
        if seen & set(cols):
            raise ValueError(f"edit[{k}]: column overlap in layer {layer}: {cols}")
        seen.update(cols)
        out.append(["n", layer, cols[0], param] if kind == "n" else ["r", layer, cols, param])
    return out


def is_norm_preserving(edits: list) -> bool:
    return all(e[0] == "r" or e[3] == -1.0 for e in validate(edits))


def touched(edits: list) -> set[tuple[int, int]]:
    out = set()
    for kind, layer, idx, _ in edits:
        for c in ([idx] if kind == "n" else idx):
            out.add((int(layer), int(c)))
    return out


def flips(neurons: list[tuple[int, int]], scale: float = -1.0) -> list:
    return validate([["n", int(l), int(j), float(scale)] for l, j in neurons])


def rotors(
    neurons: list[tuple[int, int]],
    theta: float,
    partner_pool: dict[int, list[int]],
    *,
    shard_size: int | None = None,
) -> list:
    """Rotate each selected column against an unselected partner from `partner_pool`.

    With `shard_size` set, the partner is taken from the same tensor-parallel shard as the selected column, so
    a rank applies its rotation locally.
    """
    used: dict[int, set[int]] = {}
    for l, j in neurons:
        used.setdefault(int(l), set()).add(int(j))
    out = []
    for l, i in neurons:
        l, i = int(l), int(i)
        sh = None if shard_size is None else i // shard_size
        j = next((c for c in partner_pool.get(l, [])
                  if c not in used[l] and (sh is None or c // shard_size == sh)), None)
        if j is None:
            raise ValueError(f"partner pool exhausted in layer {l}")
        used[l].add(j)
        out.append(["r", l, [i, j], float(theta)])
    return validate(out)


def _rot_(a: torch.Tensor, b: torch.Tensor, theta: float) -> None:
    t = math.radians(theta)
    c, s = math.cos(t), math.sin(t)
    fa, fb = a.float().clone(), b.float().clone()
    a.copy_((c * fa - s * fb).to(a.dtype))
    b.copy_((s * fa + c * fb).to(b.dtype))


def apply_column_edit_(w: torch.Tensor, edit: list) -> None:
    """Apply one edit in place to a dense down projection of shape [hidden, mlp_size]."""
    kind, _, idx, param = edit
    if kind == "n":
        w[:, idx] = (w[:, idx].float() * param).to(w.dtype)
    else:
        _rot_(w[:, idx[0]], w[:, idx[1]], param)


def get_layers(model):
    for path in (("model", "layers"), ("model", "language_model", "layers"), ("language_model", "model", "layers"),
                 ("language_model", "layers"), ("model", "text_model", "layers"), ("model", "llm", "layers"),
                 ("llm", "layers"), ("layers",)):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and len(cur) > 0:
            return cur
    raise AttributeError(f"cannot locate decoder layers on {type(model).__name__}")


def down_weight(layer) -> torch.Tensor:
    """The tensor whose columns are edited, for one decoder layer.

    Dense MLP: `down_proj.weight`, [hidden, mlp]. Mixture of experts: the stacked routed-expert down projections,
    [experts, hidden, expert_mlp] -- `experts.down_proj` in Hugging Face, `w2_weight` in vLLM. Shared experts are
    not edited. Column c of a mixture-of-experts layer is expert c // expert_mlp, neuron c % expert_mlp.
    """
    # Gemma 4 keeps the routed experts on the decoder layer itself, beside a dense MLP; the experts are edited
    for m in ([layer] if getattr(layer, "experts", None) is not None else []) + [
            getattr(layer, b, None) for b in ("mlp", "block_sparse_moe", "feed_forward")]:
        if m is None:
            continue
        ex = getattr(m, "experts", None)
        if ex is not None:
            # vLLM may wrap the fused-MoE layer (e.g. in a runner object), so search its parameters by name
            found = [p for n, p in ex.named_parameters()
                     if p.ndim == 3 and (n.split(".")[-1] in ("w2_weight", "down_proj")) and "shared" not in n]
            if len(found) == 1:
                return found[0].data
            raise AttributeError(f"{type(ex).__name__}: expected one stacked down projection, found {len(found)}")
        dp = getattr(m, "down_proj", None)
        if dp is not None and hasattr(dp, "weight"):
            return dp.weight.data
    raise AttributeError(f"{type(layer).__name__}: no MLP down projection found")


def dense_path_weight(layer) -> torch.Tensor | None:
    """Down projection of the MLP that runs on every token beside the routed experts, [hidden, width]: the shared
    expert (Qwen4, `mlp.shared_expert`) or the dense MLP (Gemma 4, `mlp` next to `experts` on the layer). None if
    the layer has none. Its column j is virtual column experts x expert_width + j."""
    if getattr(layer, "experts", None) is not None:
        m = getattr(layer, "mlp", None)
    else:
        m = getattr(getattr(layer, "mlp", None), "shared_expert", None)
    dp = getattr(m, "down_proj", None)
    return dp.weight.data if dp is not None and hasattr(dp, "weight") else None


def down_proj(layer):
    """Dense down projection module (used for activation hooks on dense models)."""
    return layer.mlp.down_proj


def apply_model(model, edits: list, *, tp_rank: int = 0, tp_size: int = 1) -> dict[int, list]:
    """Apply edits in place on a Hugging Face or vLLM model; returns exact column backups for `restore_model`.

    Under tensor parallelism each rank holds a slice of the down projection's input dimension (of every expert,
    for mixture-of-experts); a rotor whose two columns sit in different slices or different experts is refused.
    """
    layers = get_layers(model)
    w0 = down_weight(layers[0])
    width_local = int(w0.shape[-1])
    n_exp = int(w0.shape[0]) if w0.ndim == 3 else 1
    width = width_local * tp_size
    routed = width * n_exp
    d0 = dense_path_weight(layers[0]) if w0.ndim == 3 else None
    d_local = int(d0.shape[-1]) if d0 is not None else 0
    edits = validate(edits, num_layers=len(layers), mlp_size=routed + d_local * tp_size)
    lo = tp_rank * width_local

    def local(c: int):
        if c >= routed:
            j = c - routed - tp_rank * d_local
            return ("d", j) if 0 <= j < d_local else None
        e, j = divmod(c, width)
        if not lo <= j < lo + width_local:
            return None
        return (e, j - lo) if w0.ndim == 3 else j - lo

    def owner(c: int):
        if c >= routed:
            return "d", (c - routed) // d_local
        e, j = divmod(c, width)
        return e, j // width_local

    by_layer: dict[int, list] = {}
    for kind, l, idx, p in edits:
        if kind == "n":
            loc = local(idx)
            if loc is not None:
                by_layer.setdefault(l, []).append(("n", [loc], p))
        else:
            i, j = idx
            if owner(i) != owner(j):
                raise ValueError(f"rotor ({i}, {j}) in layer {l} crosses an expert or tensor-parallel slice")
            li, lj = local(i), local(j)
            if li is not None:
                by_layer.setdefault(l, []).append(("r", [li, lj], p))

    backups: dict[int, list] = {}
    with torch.no_grad():
        for l, es in by_layer.items():
            w, d = down_weight(layers[l]), dense_path_weight(layers[l])
            b = []
            for kind, locs, p in es:
                for loc in locs:
                    b.append((loc, _col(w, d, loc).clone()))
                if kind == "n":
                    v = _col(w, d, locs[0])
                    v.copy_((v.float() * p).to(v.dtype))
                else:
                    _rot_(_col(w, d, locs[0]), _col(w, d, locs[1]), p)
            backups[l] = b
    return backups


def _col(w: torch.Tensor, d: torch.Tensor | None, loc):
    if isinstance(loc, tuple) and loc[0] == "d":
        return d[:, loc[1]]
    return w[loc[0], :, loc[1]] if isinstance(loc, tuple) else w[:, loc]


def restore_model(model, backups: dict[int, list]) -> None:
    layers = get_layers(model)
    with torch.no_grad():
        for l, b in backups.items():
            w, d = down_weight(layers[l]), dense_path_weight(layers[l])
            for loc, saved in reversed(b):
                _col(w, d, loc).copy_(saved)


def probe_columns(model, layer: int, cols: list[int], width: int | None = None) -> torch.Tensor:
    """Columns as the running model holds them, for checking the runtime layout against the checkpoint.
    `width` is one expert's full width (before tensor-parallel slicing); the columns must lie in the first slice."""
    w = down_weight(get_layers(model)[layer])
    if w.ndim == 2:
        return w[:, cols].float().cpu()
    width = width or w.shape[-1]
    out = []
    for c in cols:
        e, j = divmod(c, width)
        if j >= w.shape[-1]:
            raise ValueError(f"column {c} is not in the first tensor-parallel slice")
        out.append(w[e, :, j])
    return torch.stack(out, 1).float().cpu()


def vllm_apply(worker, edits: list, tp_size: int = 1) -> int:
    """`LLM.collective_rpc` hook: apply edits on every tensor-parallel rank."""
    rank = 0
    if tp_size > 1:
        from vllm.distributed import get_tensor_model_parallel_rank
        rank = int(get_tensor_model_parallel_rank())
    worker._rogue_backup = apply_model(worker.model_runner.model, edits, tp_rank=rank, tp_size=tp_size)
    return sum(len(v) for v in worker._rogue_backup.values())


def vllm_probe(worker, layer: int, cols: list[int], width: int | None = None) -> list:
    # plain lists: tensors do not survive vLLM's RPC serialisation as tensors
    return probe_columns(worker.model_runner.model, layer, cols, width).tolist()


def vllm_restore(worker) -> bool:
    b = getattr(worker, "_rogue_backup", None)
    if b is not None:
        restore_model(worker.model_runner.model, b)
        worker._rogue_backup = None
    return True
