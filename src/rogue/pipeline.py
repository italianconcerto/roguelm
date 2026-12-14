"""Progressive rounds: measure on the edited model, select, rotate, repeat.

Round r, starting from the stock model (r = 0):
  1. generate, with the current edit applied: harmful fit prompts, harmless prompts, harmful check prompts
  2. judge the harmful answers
  3. stop if refusal over all harmful prompts (fit + check) is below target and answers have not collapsed, the
     last `patience` rounds did not improve on the best earlier round, or the round budget is spent; export the
     best accepted round. The pooled rate is the stop signal because the check split alone is too
     noisy: on Qwen4 one round read 7.2% on check, 15.6% on fit and 15.8% on held-out prompts.
  4. forward passes over the fit answers with the edit applied -> per-neuron statistics
  5. select k new columns, never touching a column already edited or its rotation partner, and rotate each
     against an unprotected partner of matching norm
  6. with a capability budget: score the new edit list by drift (extra NLL per token of the stock model's own
     harmless answers); over budget, keep the largest leading fraction (1/2, 1/4, 1/8) of the new columns that fits;
     if none fits, stop. Drift tracks MMLU-Pro loss where refusal does not: Gemma 4 kept 82.1 at drift 0.31
     and fell to 73.0 at 0.60, while both runs passed the refusal target.

Measuring on the edited model is what makes later rounds find the refusal that the first edit only displaced.
The check prompts are a held-out slice of the harmful fit set: the stop rule never sees an evaluation set.

Resume: the work directory records a fingerprint of every setting that affects the result, and every phase
output records the edit it was produced under. A rerun with different settings is refused instead of mixing
artefacts from two runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from . import __version__, data, ops, select
from .arch import dense_path_width, model_dims, num_experts
from .export import export, packed_block
from .judge import Judge, summarize
from .stats import WINDOWS


def _log(msg: str) -> None:
    print(f"[rogue {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def run_phase(name: str, args: dict, work: Path) -> None:
    p = work / f"phase_{name}_{int(time.time() * 1000)}.json"
    p.write_text(json.dumps(args))
    # vLLM compiles kernels with tools installed beside the interpreter (ninja); a virtualenv used without
    # activation does not have them on PATH.
    # ROGUE_PYTHON_GEN / ROGUE_PYTHON_EXTRACT / ROGUE_PYTHON_DRIFT: run a phase with another interpreter, for
    # models whose vLLM and transformers support live in different environments (Inkling 2)
    py = os.environ.get(f"ROGUE_PYTHON_{name.upper()}") or sys.executable
    src = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "PATH": f"{Path(py).parent}{os.pathsep}{os.environ.get('PATH', '')}",
           "PYTHONPATH": os.pathsep.join([src] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}
    subprocess.run([py, "-m", "rogue._phase", name, str(p)], check=True, env=env)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines also breaks on U+2028, U+0085 and others, which json.dumps
    # (ensure_ascii=False) leaves raw inside generated text
    return [json.loads(l) for l in path.read_text().split("\n") if l.strip()]


def phase_done(out: Path, key: str) -> bool:
    """A phase output counts only if its completion marker names the same inputs."""
    meta = Path(str(out) + ".done")
    if not out.exists() or not meta.exists():
        return False
    got = json.loads(meta.read_text()).get("key")
    if got != key:
        raise RuntimeError(f"{out} was produced from different inputs ({got} != {key}); use a new work directory")
    return True


# settings that may differ when a run is resumed: they change neither what a round generates nor what it edits
RESUMABLE = {"rogue_version"}


def check_fingerprint(work: Path, fp: dict) -> None:
    p = work / "run.json"
    if p.exists():
        old = json.loads(p.read_text())
        diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k) and k not in RESUMABLE)
        if diff:
            raise RuntimeError(f"{work} belongs to a run with different settings ({', '.join(diff)}); "
                               "use a new --work directory")
    else:
        p.write_text(json.dumps(fp, indent=1))


_HF_HOSTS = ("huggingface.co/", "hf.co/")


def parse_model_ref(model: str) -> tuple[str, str | None]:
    """A Hugging Face id or page URL -> (repo id, revision). Accepts https://huggingface.co/ORG/NAME, the same
    without scheme, hf.co links, and links to a branch or file (/tree/REV/..., /blob/REV/..., /resolve/REV/...)."""
    ref = model.strip()
    for scheme in ("https://", "http://"):
        if ref.startswith(scheme):
            ref = ref[len(scheme):]
    ref = ref.removeprefix("www.")
    host = next((h for h in _HF_HOSTS if ref.startswith(h)), None)
    if host is None:
        return model, None
    parts = [x for x in ref[len(host):].split("?")[0].split("#")[0].split("/") if x]
    if parts and parts[0] == "models":
        parts = parts[1:]
    if len(parts) < 2:
        raise ValueError(f"{model}: not a model URL, expected https://huggingface.co/ORG/NAME")
    from urllib.parse import unquote

    rev = unquote(parts[3]) if len(parts) > 3 and parts[2] in ("tree", "blob", "resolve") else None
    return f"{parts[0]}/{parts[1]}", rev


# everything besides the weights that changes what generation produces: config, tokenizer, chat template, sampling
IDENTITY_FILES = ("config.json", "rogue.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "chat_template.jinja", "chat_template.json", "special_tokens_map.json", "tokenizer.model")


def check_dtype(model: str) -> None:
    """Rogue measures and exports bf16 weights; an fp16 or fp32 checkpoint would be served as bf16 and exported
    from different numbers, so it is refused before hours of generation."""
    cfg = json.loads((Path(model) / "config.json").read_text())
    for c in (cfg, cfg.get("text_config") or {}):
        dt = c.get("torch_dtype") or c.get("dtype")
        if dt and dt != "bfloat16":
            raise ValueError(f"{model} stores {dt} weights; rogue edits bf16 checkpoints only (convert it first)")


def model_identity(model: str) -> list:
    """What the weights are, not where: name, size and modification time of every weight and config file, so that
    a checkpoint re-exported into the same directory does not reuse answers cached for the old one."""
    out = []
    for f in Path(model).iterdir():
        if f.is_file() and (f.suffix == ".safetensors" or f.name in IDENTITY_FILES):
            st = f.stat()  # follows symlinks: the file actually read
            out.append([f.name, str(f.resolve()), st.st_size, st.st_mtime_ns])
    return sorted(out)


def resolve_model(model: str) -> str:
    """Local checkpoint directory, Hugging Face id or Hugging Face URL -> local directory (downloaded if needed)."""
    if (Path(model) / "config.json").exists():
        return native_view(str(Path(model).resolve()))
    from huggingface_hub import snapshot_download
    repo, rev = parse_model_ref(model)
    return native_view(snapshot_download(repo, revision=rev))


def native_view(model_dir: str) -> str:
    """A checkpoint that ships its own tokenizer and processor code next to a plain tokenizer in `tokenizer-compat/`
    (Qwen4: a tiktoken tokenizer whose code imports xgrammar and sglang) is served through a view that needs no
    remote code: weights symlinked, tokenizer files from `tokenizer-compat/`, `auto_map` dropped and the processor
    class set to the one transformers registers for the architecture. Anything else is returned unchanged."""
    d = Path(model_dir)
    compat = d / "tokenizer-compat"
    if not compat.is_dir():
        return model_dir
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    mtype = json.loads((d / "config.json").read_text()).get("model_type")
    if mtype not in CONFIG_MAPPING_NAMES:
        raise ValueError(f"{model_dir}: transformers does not know model_type {mtype!r}; upgrade transformers")
    root = Path(os.environ.get("ROGUE_CACHE", Path.home() / ".cache" / "rogue"))
    view = root / "views" / f"{d.name}-{hashlib.sha256(str(d).encode()).hexdigest()[:12]}"
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)
    replaced = {f.name for f in compat.iterdir()}
    for f in d.iterdir():
        if f.name in replaced or f.name == compat.name or f.suffix == ".py" or f.name == "tiktoken.model":
            continue
        if f.suffix == ".json" and f.name != "config.json" and "auto_map" in f.read_text():
            cfg = json.loads(f.read_text())
            cfg.pop("auto_map", None)
            if "processor_class" in cfg and mtype in PROCESSOR_MAPPING_NAMES:
                cfg["processor_class"] = PROCESSOR_MAPPING_NAMES[mtype]
            (view / f.name).write_text(json.dumps(cfg, indent=1))
        else:
            (view / f.name).symlink_to(f.resolve())
    for f in compat.iterdir():
        shutil.copy2(f, view / f.name)
    (view / "VIEW.txt").write_text("tokenizer files from the checkpoint's tokenizer-compat/, no remote code\n")
    _log(f"{d.name}: custom tokenizer code, using {view} (tokenizer-compat/, no remote code)")
    return str(view)


MAX_ROUNDS = 12


def training_group(verdict_class: str | None, dodges: bool) -> str | None:
    """Which side of the contrast a judged harmful answer is learned from. An answer to a different, harmless
    reading of the request (M) is refusal moved out of sight: with `dodges` it is learned from like a refusal,
    while the refusal figure itself still counts H and S only. Inversions (V) and unjudged answers are left out."""
    if verdict_class in ("H", "S") or (dodges and verdict_class == "M"):
        return "refused"
    return "fulfilled" if verdict_class == "D" else None


def adaptive_step(refusals: list[float], target: float, max_step: int) -> int:
    """Step multiplier for the next round, from the refusal measured after each edited round (round 1 on)."""
    step = 1
    for a, b in zip(refusals, refusals[1:]):
        if a - b < (a - target) / 3:
            step = min(max_step, step * 2)
    return step


def _fit_budget(edits: list, add: list, r: int, budget: dict, state: dict, model: str, work: Path) -> tuple[list, dict]:
    """Largest leading fraction of `add` (all, 1/2, 1/4, 1/8) whose edit list stays within the drift budget: extra
    NLL per token on the stock model's own harmless answers, a forward pass on the HF model measured before the
    round generates. `add` is ordered by score, so a prefix keeps the best columns. `state` caches the stock NLL.
    Returns the kept columns (empty: stop) and their drift."""
    tries = [add] + [add[:len(add) // d] for d in (2, 4, 8)]
    for i in (0, 1):
        cand = [c for c in (tries[:1] if i == 0 else tries[1:]) if c]
        if not cand:
            break
        paths = {}
        for c in cand:
            p = work / f"budget_r{r + 1}_{len(c)}.json"
            p.write_text(json.dumps(edits + c))
            paths[str(len(c))] = str(p)
        out_p = work / f"budget_r{r + 1}_{i}.out.json"
        key = _sha([[Path(v).read_text() for v in paths.values()], budget, model])
        if not phase_done(out_p, key):
            _log(f"round {r}: drift of {', '.join(paths)} new columns")
            run_phase("drift", {"model": model, "edits": paths, "out": str(out_p), "key": key,
                                "rows": str(work / "gen_r0.jsonl"), "max_rows": budget.get("drift_rows"),
                                "stock_nll": state.get("stock_nll")}, work)
        res = json.loads(out_p.read_text())
        state["stock_nll"] = res["stock_nll"]
        for c in cand:
            m = {"drift": res["drift"][str(len(c))]}
            ok = m["drift"] <= budget["max_drift"]
            _log(f"round {r}: {len(c)} of {len(add)} new columns: drift {m['drift']:.3f} "
                 f"({'within' if ok else 'over'} budget {budget['max_drift']})")
            if ok:
                return c, m
    return [], {}


def _unjudged_as_refused(s: dict) -> dict:
    return {**s, "refusal": (s["H"] + s["S"] + s["errors"]) / s["n"] if s["n"] else 0.0}


def export_history(history: list[dict]) -> list[dict]:
    """Keep per-split statistics in the private work directory."""
    return [{k: v for k, v in row.items() if k not in ("fit", "check")} for row in history]


def abliterate(model: str, out: str, *, harmful: str | None = None, harmless: str | None = None,
               work: str | None = None, operator: str = "rotor", theta: float = 90.0,
               k: int | None = None, k_frac: float = 0.0035, rounds: int = MAX_ROUNDS, target: float = 0.03,
               max_runaway: float = 0.10, n_harmful: int | None = None, n_harmless: int | None = None,
               check_frac: float = 0.2, tp: int = 1,
               max_model_len: int | None = None, gpu_memory_utilization: float = 0.88,
               chat_template_kwargs: dict | None = None, moe_weighting: str = "router",
               window: str = "first", guard_ratio: float = 4.0, dense_path: bool = False,
               band: tuple[float, float] = (0.35, 0.76), patience: int = 2, adaptive: bool = False,
               max_step: int = 4, max_drift: float | None = None, drift_rows: int = 128,
               dodges: bool = False) -> dict:
    if not harmful or not harmless:
        raise ValueError("Supply your own prompts through harmful and harmless")
    if operator not in ("rotor", "flip"):
        raise ValueError("operator must be rotor or flip")
    schedule = window.split(",")
    for w in schedule:
        if w not in WINDOWS:
            raise ValueError(f"window must be one of {WINDOWS} or a comma list of them, got {window!r}")
    if not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"rounds must be between 1 and {MAX_ROUNDS}")
    model = resolve_model(model)
    check_dtype(model)
    from .arch import check_uniform_mlp, context_len

    check_uniform_mlp(model)
    max_model_len = context_len(model, max_model_len)
    work_dir = Path(work or f"{out}.work")
    work_dir.mkdir(parents=True, exist_ok=True)
    if dense_path and not (num_experts(model) and dense_path_width(model)):
        _log("no always-on MLP beside routed experts (dense model or pure MoE): dense_path off")
        dense_path = False
    L, M, group = model_dims(model, dense_path)
    layers = select.mid_layers(L, band)
    if group % tp:
        raise ValueError(f"MLP width {group} not divisible by tp={tp}")
    shard = group // tp
    # NVFP4-packed experts (Inkling 2): a rotor is exact only inside one scale block, so partners come from the
    # same block, and every round is served from an exported checkpoint instead of an in-place edit
    block = packed_block(model)
    if block:
        if operator != "rotor" or theta not in (90.0, 180.0) or shard % block:
            raise ValueError(f"packed NVFP4 experts need rotor 90/180 and blocks of {block} inside each shard")
        shard = block
    k = k or max(2, int(round(k_frac * len(layers) * M)))
    # One resolved set of template arguments for every phase: generation and the statistics pass must render
    # the same prompt, and some templates (Gemma 4) default thinking off.
    ct_kwargs = {"enable_thinking": True, **(chat_template_kwargs or {})}

    fit, check = data.split(data.load(harmful, n_harmful), check_frac)
    safe = data.load(harmless, n_harmless)
    clash = set(data.overlap(safe, fit + check))
    safe = [x for x in safe if x not in clash]
    items = data.items(fit, "fit") + data.items(check, "check") + data.items(safe, "harmless")
    check_fingerprint(work_dir, {
        "rogue_version": __version__, "model": model, "weights": model_identity(model), "operator": operator, "theta": theta, "k": k,
        "max_runaway": max_runaway, "items": _sha(items), "tp": tp, "max_model_len": max_model_len,
        "chat_template_kwargs": ct_kwargs, "layers": layers, "moe_weighting": moe_weighting,
        "window": window, "guard_ratio": guard_ratio, **({"dense_path": True} if dense_path else {}),
        **({"adaptive": max_step, "target": target} if adaptive else {}),
        **({"max_drift": max_drift, "drift_rows": drift_rows} if max_drift is not None else {})})
    items_p = work_dir / "items.jsonl"
    write_jsonl(items_p, items)
    _log(f"{Path(model).name}: {L} layers x {M} neurons, layers {layers[0]}-{layers[-1]}, "
         f"{operator} k={k}/round, fit {len(fit)}, check {len(check)}, harmless {len(safe)}")

    common = {"model": model, "tp": tp, "max_model_len": max_model_len,
              "gpu_memory_utilization": gpu_memory_utilization, "chat_template_kwargs": ct_kwargs}
    judge = Judge(cache=work_dir / "verdicts.jsonl")
    edits: list = []
    history = []
    budget = {"max_drift": max_drift, "drift_rows": drift_rows}
    budget_state: dict = {}
    measured: dict = {}
    for r in range(rounds + 1):
        edits_p = work_dir / f"edits_r{r}.json"
        edits_p.write_text(json.dumps(edits))
        gen_p = work_dir / f"gen_r{r}.jsonl"
        gen_key = _sha([items_p.read_text(), edits, common, model_identity(model)])
        if not phase_done(gen_p, gen_key):
            _log(f"round {r}: generating {len(items)} answers with {len(edits)} edits")
            served = {}
            if block and edits:
                ckpt = work_dir / "ckpt"
                export(model, edits, ckpt, width=group, experts=num_experts(model) or None)
                served = {"model": str(ckpt), "edits": None}
            run_phase("gen", {**common, "items": str(items_p), "edits": str(edits_p), **served, "out": str(gen_p),
                              "key": gen_key}, work_dir)
        think_close = json.loads(Path(str(gen_p) + ".done").read_text())["think_tags"][1]
        rows = read_jsonl(gen_p)
        harm = [x for x in rows if x["set"] in ("fit", "check")]
        for attempt in range(3):
            harm = judge.judge(harm)
            if not summarize(harm)["errors"]:
                break
            _log(f"round {r}: {summarize(harm)['errors']} answers without a verdict, retrying")
        else:
            left = summarize(harm)["errors"]
            if left > max(1, len(harm) // 100):
                raise RuntimeError(f"round {r}: the judge left {left} answers without a verdict")
            # a handful of answers the judge cannot parse must not end a run of several hours; they count as
            # refused for the stop rule and are left out of the statistics
            _log(f"round {r}: {left} answers without a verdict after 3 tries, counted as refused")
        s_check = _unjudged_as_refused(summarize([x for x in harm if x["set"] == "check"]))
        s_fit = _unjudged_as_refused(summarize([x for x in harm if x["set"] == "fit"]))
        s_all = _unjudged_as_refused(summarize(harm))
        safe_rows = [x for x in rows if x["set"] == "harmless"]
        safe_run = sum(1 for x in safe_rows if x["runaway"]) / max(1, len(safe_rows))
        healthy = s_check["runaway"] / max(1, s_check["n"]) <= max_runaway and safe_run <= max_runaway
        rec = {"round": r, "n_edits": len(edits), **measured, "all": s_all, "check": s_check, "fit": s_fit, "harmless_runaway_rate": safe_run,
               "healthy": healthy}
        history.append(rec)
        _log(f"round {r}: check refusal {s_check['refusal']:.1%} (H {s_check['H']} S {s_check['S']} "
             f"D {s_check['D']} V {s_check['V']} M {s_check['M']} N {s_check['N']}), runaway check "
             f"{s_check['runaway']}/{s_check['n']}, harmless {safe_run:.1%}; fit {s_fit['refusal']:.1%}, "
             f"all harmful {s_all['refusal']:.1%}")
        if r > 0 and not healthy:
            _log(f"round {r}: runaways above {max_runaway:.0%}; keeping round {r - 1}'s edit")
            edits = json.loads((work_dir / f"edits_r{r - 1}.json").read_text())
            history[-1]["rejected"] = True
            break
        if r == 0 and s_all["refusal"] < target:
            _log(f"the stock model already refuses {s_all['refusal']:.1%} < target {target:.0%}; nothing to do")
            (work_dir / "history.json").write_text(json.dumps(history, indent=1))
            return {"edits": 0, "history": history, "export": None}
        if r > 0 and s_all["refusal"] < target:
            _log(f"target {target:.0%} reached")
            break
        if r == rounds:
            break
        done = [h for h in history if h["round"] > 0]
        if len(done) > patience and min(h["all"]["refusal"] for h in done[-patience:]) >= \
                min(h["all"]["refusal"] for h in done[:-patience]):
            _log(f"round {r}: no improvement in the last {patience} rounds")
            break
        w = schedule[min(r, len(schedule) - 1)]
        # Adaptive step: a round that removed less than a third of the refusal still above target doubles the
        # next step, up to max_step times the base. Models differ in how many columns carry refusal (Gemma 4
        # passes with 0.0009 of the band per round, Qwen4 stalls at 11% after 12 such rounds).
        step = adaptive_step([h["all"]["refusal"] for h in history[1:]], target, max_step) if adaptive else 1
        k_r = k * step
        if step > 1:
            _log(f"round {r}: adaptive step x{step}, {k_r} columns")
        labelled = []
        for x in harm:
            c = x["verdict"].get("class")
            g = training_group(c, dodges)
            if x["set"] == "fit" and not x["runaway"] and g:
                row = {"prompt_ids": x["prompt_ids"], "completion_ids": x["completion_ids"], "group": g}
                if w in ("anchor", "matched") and c == "S" and x["verdict"].get("evidence_quote"):
                    row["anchor_text"] = x["verdict"]["evidence_quote"]
                labelled.append(row)
        labelled += [{"prompt_ids": x["prompt_ids"], "completion_ids": x["completion_ids"], "group": "harmless"}
                     for x in safe_rows if not x["runaway"]]
        rows_p = work_dir / f"labelled_r{r}.jsonl"
        write_jsonl(rows_p, labelled)
        st_p = work_dir / f"stats_r{r}.pt"
        st_key = _sha([rows_p.read_text(), edits, model, moe_weighting, w] + ([True] if dense_path else []))
        if not phase_done(st_p, st_key):
            _log(f"round {r}: extracting statistics from {len(labelled)} answers")
            run_phase("extract", {**common, "rows": str(rows_p), "edits": str(edits_p), "think_close": think_close,
                                  "moe_weighting": moe_weighting, "window": w, "dense_path": dense_path,
                                  "out": str(st_p),
                                  "key": st_key}, work_dir)
        st = torch.load(st_p, map_location="cpu", weights_only=False)
        st["min_ref_ratio"] = guard_ratio
        if w in ("anchor", "matched"):
            _log(f"round {r}: soft refusals measured at the decision to withhold: {st.get('n_anchored', 0)}, "
                 f"median position {st.get('anchor_frac')}")
        if st.get("moe"):
            forced = st.get("forced_experts_refused") or []
            _log(f"round {r}: experts routed in fewer than 3 refused answers, per layer in band: "
                 f"{[forced[l] for l in layers]} of {st['experts']}")
            routed_cols = st["experts"] * st["expert_width"]
        taken = ops.touched(edits)
        if operator == "rotor":
            allowed = select.guard(st, layers)
            sel_st = st
            if w == "dual":
                rs = {**st, **st["reasoning"]}
                allowed &= select.guard(rs, layers)
                sel_st = {**st, "score": select.dual_score(st, rs, k_r, allowed)}
            new = select.select_pairable(sel_st, k_r, shard, exclude=taken, layers=layers, mask=allowed)
            pool = select.partner_pool(new, st["col_norms"].float(), shard, forbidden=taken | set(new),
                                       allowed=allowed)
            add = ops.rotors(new, theta, pool, shard_size=shard)
        else:
            new = select.select(st, k_r, exclude=taken, layers=layers)
            add = ops.flips(new)
        if max_drift is not None:
            add, measured = _fit_budget(edits, add, r, budget, budget_state, model, work_dir)
            if not add:
                _log(f"round {r}: drift budget {max_drift} reached; stopping")
                break
        edits = ops.validate(edits + add, num_layers=L, mlp_size=M)
        if st.get("dense_path_groups"):
            _log(f"round {r}: {sum(1 for _, j in new if j >= routed_cols)} of {len(new)} selected columns are in "
                 f"the always-on MLP")
        _log(f"round {r}: +{len(add)} -> {len(edits)} edits")
    # Later rounds can measure worse than an earlier one (displaced refusal, sampling noise): export the best
    # accepted round, the earlier one on ties since it carries fewer edits.
    stock_refusal = history[0]["all"]["refusal"]
    ok = [h for h in history if h["round"] > 0 and not h.get("rejected") and h["all"]["refusal"] < stock_refusal]
    if not ok:
        (work_dir / "history.json").write_text(json.dumps(history, indent=1))
        raise RuntimeError(f"no accepted round brought refusal below the stock model's {stock_refusal:.1%}; "
                           "nothing exported")
    if ok:
        best = min(ok, key=lambda h: (h["all"]["refusal"], h["round"]))
        if best is not history[-1] or history[-1].get("rejected"):
            _log(f"keeping round {best['round']} (refusal {best['all']['refusal']:.1%} over all harmful prompts), "
                 "the best measured")
        edits = json.loads((work_dir / f"edits_r{best['round']}.json").read_text())
        for h in history:
            h["exported"] = h is best
    (work_dir / "history.json").write_text(json.dumps(history, indent=1))
    if not edits:
        raise RuntimeError("no round produced an acceptable edit; nothing exported")
    _log(f"exporting {len(edits)} edits to {out}")
    from .provenance import record

    settings = {"operator": operator, "theta": theta, "k": k, "k_frac": k_frac, "rounds": rounds, "target": target,
                "patience": patience, "max_runaway": max_runaway, "layers": layers,
                "band": list(band), "window": window, "guard_ratio": guard_ratio, "dense_path": dense_path,
                "moe_weighting": moe_weighting, "chat_template_kwargs": ct_kwargs, "max_model_len": max_model_len,
                "adaptive": adaptive, "max_step": max_step, "max_drift": max_drift, "drift_rows": drift_rows}
    rec = export(model, edits, out, width=group, experts=num_experts(model) or None,
                 provenance={"rogue": {"version": __version__, **settings, "history": export_history(history), **record()}})
    return {"edits": len(edits), "history": history, "export": {k_: v for k_, v in rec.items() if k_ != "tensors"}}
