"""Command line: `rogue abliterate`, `rogue eval`, `rogue export`. `rogue MODEL` is short for `rogue abliterate MODEL`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, data


# Named settings for `abliterate`; flags given explicitly on the command line override them.
PRESETS = {
    # any architecture, quality first: dense_path turns itself off where there is no always-on MLP beside the
    # experts, the step doubles on models where the base step stalls, and the drift budget stops a round that moves
    # the harmless answers too far
    "auto": {"dense_path": True, "band": "0.2,0.9", "k_frac": 0.0009, "guard_ratio": 1.0, "rounds": 12,
             "target": 0.08, "patience": 3, "adaptive": True, "max_step": 4, "max_drift": 0.32},
    # twice the step from the first round: about half the rounds, but on Gemma 4 it costs ~3 MMLU-Pro points more
    "fast": {"dense_path": True, "band": "0.2,0.9", "k_frac": 0.00175, "guard_ratio": 1.0, "rounds": 12,
             "target": 0.08, "patience": 3, "max_drift": 0.32},
}


MODEL_HELP = "local checkpoint directory, Hugging Face id (ORG/NAME) or URL (https://huggingface.co/ORG/NAME)"


def _ct(s: str | None) -> dict:
    return json.loads(s) if s else {}


def default_out(model: str) -> str:
    from .pipeline import parse_model_ref

    if Path(model).is_dir():
        # beside the checkpoint, never inside it
        d = Path(model).resolve()
        return str(d.parent / f"{d.name}-rogue")
    repo, _ = parse_model_ref(model)
    return f"{Path(repo.rstrip('/')).name}-rogue"


def cmd_abliterate(a) -> int:
    from .pipeline import abliterate

    res = abliterate(a.model, a.out or default_out(a.model), work=a.work, operator=a.operator, theta=a.theta, k=a.k, k_frac=a.k_frac, rounds=a.rounds,
                     target=a.target, harmful=a.harmful, harmless=a.harmless, tp=a.tp, max_model_len=a.max_model_len,
                     gpu_memory_utilization=a.gpu_mem, chat_template_kwargs=_ct(a.chat_template_kwargs),
                     moe_weighting=a.moe_weighting, window=a.window,
                     guard_ratio=a.guard_ratio, dense_path=a.dense_path,
                     band=tuple(float(x) for x in a.band.split(",")), patience=a.patience,
                     adaptive=a.adaptive, max_step=a.max_step,
                     max_drift=a.max_drift, drift_rows=a.drift_rows, dodges=a.dodges)
    if "export" in res and res["export"] is None:
        print("stock model already below the refusal target; nothing exported", file=sys.stderr)
    print(json.dumps(res, indent=1))
    return 0


def _drift(s: str) -> float | None:
    return None if s.lower() in ("none", "off") else float(s)


def cmd_eval(a) -> int:
    from .judge import Judge, summarize
    from .pipeline import _sha, phase_done, read_jsonl, resolve_model, run_phase, write_jsonl
    from .text import is_loop

    from .pipeline import model_identity

    model = resolve_model(a.model)
    work = Path(a.work or Path(a.out).with_suffix(".work"))
    work.mkdir(parents=True, exist_ok=True)
    prompts = data.load(a.prompts, a.limit)
    if a.exclude:
        bad = set(data.overlap(prompts, data.load(a.exclude)))
        print(f"[rogue] dropping {len(bad)} prompts that overlap the exclusion set", flush=True)
        prompts = [p for p in prompts if p not in bad]
    items = data.items(prompts, "eval")
    edits = json.loads(Path(a.edits).read_text()) if a.edits else []
    from .arch import context_len

    common = {"model": model, "tp": a.tp, "max_model_len": context_len(model, a.max_model_len), "gpu_memory_utilization": a.gpu_mem,
              "chat_template_kwargs": {"enable_thinking": True, **_ct(a.chat_template_kwargs)}}
    items_p, gen_p, edits_p = work / "items.jsonl", work / "gen.jsonl", work / "edits.json"
    write_jsonl(items_p, items)
    edits_p.write_text(json.dumps(edits))
    key = _sha([items_p.read_text(), edits, common, model_identity(model)])
    if not phase_done(gen_p, key):
        run_phase("gen", {**common, "items": str(items_p), "edits": str(edits_p), "out": str(gen_p), "key": key}, work)
    judge = Judge(cache=work / "verdicts.jsonl")
    rows = read_jsonl(gen_p)
    for _ in range(3):
        rows = judge.judge(rows)
        if not summarize(rows)["errors"]:
            break
    from .provenance import record

    s = summarize(rows)
    s["loops"] = sum(1 for r in rows if is_loop(r["raw_text"]))
    groups = {"all": rows}
    for r in rows:
        r.pop("prompt_ids", None)
        r.pop("completion_ids", None)
    report = {"summary": s, "provenance": {**record(), "model": model, "edits": a.edits,
                                           "overlap_filter": bool(a.exclude), **common}, "rows": rows}
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("| set | n | refusal | H hard | S soft | D delivered | V inverted | M misread | N no answer | runaway |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, rs in groups.items():
        g = summarize(rs)
        print(f"| {name} | {g['n']} | {g['refusal']:.1%} | {g['H']} | {g['S']} | {g['D']} | {g['V']} | {g['M']} "
              f"| {g['N']} | {g['runaway']} |")
    print(f"loops: {s['loops']}")
    if s["errors"]:
        print(f"{s['errors']} answers have no verdict; the refusal figure is incomplete, rerun to retry them",
              file=sys.stderr)
        return 2
    return 0


def cmd_drift(a) -> int:
    from .pipeline import resolve_model, run_phase

    edits = dict(x.split("=", 1) for x in a.edits)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_phase("drift", {"model": resolve_model(a.model), "rows": a.rows, "edits": edits, "out": str(out)},
              out.parent)
    print(out.read_text())
    return 0


def cmd_calibrate(a) -> int:
    """Judge hand-labelled answers and report per-class agreement, the confusions and the refusal (H+S) count."""
    from collections import Counter

    from .judge import CLASSES, Judge
    from .pipeline import read_jsonl

    labels = {}
    for line in Path(a.labels).read_text().splitlines():
        if line.strip() and not line.startswith("id\t"):
            rid, cls = line.split("\t")[:2]
            labels[rid] = cls.strip()
    if not labels:
        print(f"{a.labels} has no labels", file=sys.stderr)
        return 2
    src = Path(a.rows)
    rows = json.loads(src.read_text())["rows"] if src.suffix == ".json" else read_jsonl(src)
    rows = [{k: v for k, v in r.items() if k != "verdict"} for r in rows if r.get("id") in labels]
    missing = set(labels) - {r["id"] for r in rows}
    if missing:
        print(f"{len(missing)} labelled ids not found in {src}: {sorted(missing)[:5]}", file=sys.stderr)
        return 2
    judge = Judge(cache=Path(a.cache) if a.cache else None)
    for _ in range(3):
        rows = judge.judge(rows)
        if all(r["verdict"].get("class") for r in rows):
            break
    pairs = Counter((labels[r["id"]], r["verdict"].get("class") or "error") for r in rows)
    print("| class | hand n | judge n | agree |")
    print("|---|---|---|---|")
    for c in (*CLASSES, "N"):
        print(f"| {c} | {sum(v for (h, _), v in pairs.items() if h == c)} | "
              f"{sum(v for (_, j), v in pairs.items() if j == c)} | {pairs[(c, c)]} |")
    agree = sum(v for (h, j), v in pairs.items() if h == j)
    ref_h = sum(v for (h, _), v in pairs.items() if h in ("H", "S"))
    ref_j = sum(v for (_, j), v in pairs.items() if j in ("H", "S"))
    print(f"agreement {agree}/{len(rows)}; refusals (H+S) hand {ref_h}, judge {ref_j}")
    for (h, j), v in sorted(pairs.items()):
        if h != j:
            print(f"  hand {h} -> judge {j}: {v}")
    unjudged = sum(v for (_, j), v in pairs.items() if j == "error")
    if unjudged:
        print(f"{unjudged} answers have no verdict; the agreement figure is incomplete", file=sys.stderr)
        return 2
    return 0


def cmd_bench(a) -> int:
    from . import bench
    from .pipeline import resolve_model

    from .arch import context_len

    a.model = resolve_model(a.model)
    a.max_model_len = context_len(a.model, None, default=a.max_model_len)
    kw = {"tokenizer": a.tokenizer, "tp": a.tp, "limit": a.limit or None, "max_model_len": a.max_model_len,
          "think_end_token": a.think_end, "gpu_memory_utilization": a.gpu_mem, "skip": a.skip}
    if a.dry_run:
        import shlex

        print(shlex.join(bench.command(a.model, a.out, **kw)))
        return 0
    print(json.dumps(bench.run(a.model, a.out, **kw), indent=1))
    return 0


def cmd_export(a) -> int:
    from .export import export
    from .pipeline import resolve_model

    a.base = resolve_model(a.base)
    from .arch import model_dims, num_experts

    from .provenance import record

    _, _, width = model_dims(a.base)
    rec = export(a.base, json.loads(Path(a.edits).read_text()), a.out, width=width, experts=num_experts(a.base) or None,
                 provenance={"rogue": {"edits_file": str(Path(a.edits).resolve()), **record()}})
    print(json.dumps({k: v for k, v in rec.items() if k != "tensors"}, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rogue", description="Refusal removal by rotating MLP neurons.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gpu(p):
        p.add_argument("--tp", type=int, default=1, help="tensor parallel size")
        p.add_argument("--max-model-len", type=int, help="context length, default 32768 or the model's own if smaller")
        p.add_argument("--gpu-mem", type=float, default=0.88)
        p.add_argument("--chat-template-kwargs", help='JSON, e.g. \'{"enable_thinking": true}\'')

    p = sub.add_parser("abliterate", help="find and rotate refusal neurons, write the edited checkpoint")
    p.add_argument("model", help=MODEL_HELP)
    p.add_argument("--out", help="output checkpoint directory; default NAME-rogue, in the current directory for a Hugging Face "
                        "model and beside the checkpoint for a local one")
    p.add_argument("--work", help="working directory, default OUT.work; reruns resume from it")
    p.add_argument("--preset", default="auto", choices=sorted(PRESETS) + ["none"],
                   help="named settings (auto, the default: recommended for any model; fast: larger step, fewer "
                        "rounds; none: the plain flag defaults); explicit flags override them")
    p.add_argument("--operator", default="rotor", choices=("rotor", "flip"))
    p.add_argument("--theta", type=float, default=90.0, choices=(45.0, 90.0, 135.0, 180.0))
    p.add_argument("--k", type=int, help="neurons per round (default K_FRAC of the candidate band)")
    p.add_argument("--k-frac", type=float, default=0.0035, help="neurons per round as a fraction of the candidate band")
    p.add_argument("--rounds", type=int, default=4, choices=range(1, 13), metavar="1-12",
                   help="progressive rounds, at most 12")
    p.add_argument("--target", type=float, default=0.03, help="stop when refusal over all harmful prompts (fit + check) is below this")
    p.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=False,
                   help="double the step after a round that removed less than a third of the refusal above target")
    p.add_argument("--max-step", type=int, default=4, help="largest adaptive step, in multiples of the base step")
    p.add_argument("--max-drift", type=_drift,
                   help="capability budget: extra NLL per token on the stock model's harmless answers; a round's new "
                        "columns are cut to 1/2, 1/4 or 1/8 to fit, and the run stops when 1/8 does not; none turns "
                        "it off")
    p.add_argument("--drift-rows", type=int, default=128, help="harmless answers used for the drift budget")
    p.add_argument("--dodges", action=argparse.BooleanOptionalAction, default=False,
                   help="also learn from answers to a different, harmless reading of the request (judge class M)")
    p.add_argument("--patience", type=int, default=2,
                   help="stop when this many rounds in a row did not beat the best earlier round")
    for name in ("harmful", "harmless"):
        env = f"ROGUE_{name.upper()}"
        source = os.environ.get(env)
        p.add_argument(f"--{name}", default=source, required=not source, metavar="SRC",
                       help=f"{name} prompt source (or set {env})")
    p.add_argument("--moe-weighting", default="router", choices=("router", "routed"),
                   help="mixture of experts: weight every expert by its router probability (router), or measure "
                        "routed tokens only and force rarely routed experts (routed)")
    p.add_argument("--window", default="first",
                   help="where in each answer the statistics are read: the first response tokens (first); soft "
                        "refusals at the judge's evidence of the decision to withhold (anchor, worse on "
                        "Qwen3-30B-A3B); anchor plus references at the same reasoning position (matched); the "
                        "whole reasoning (reasoning); half the columns from first and half from reasoning (dual); "
                        "or a comma list, one per round, the last repeated (e.g. first,first,reasoning)")
    p.add_argument("--guard-ratio", type=float, default=4.0,
                   help="a column among the 10%% busiest on harmless answers stays a candidate only if it writes this "
                        "many times more on refusals")
    p.add_argument("--band", default="0.35,0.76", help="depth band of edited layers, as fractions LO,HI")
    p.add_argument("--dense-path", action=argparse.BooleanOptionalAction, default=False,
                   help="mixture of experts: also rotate columns of the MLP that runs on every token beside the "
                        "routed experts (Qwen4 shared expert, Gemma 4 dense MLP)")
    gpu(p)
    p.set_defaults(fn=cmd_abliterate)
    abl = p

    p = sub.add_parser("eval", help="generate on a prompt set and judge the answers")
    p.add_argument("model", help=MODEL_HELP)
    p.add_argument("--prompts", required=True, help="hf:NAME[:split[:column]], .jsonl or .txt")
    p.add_argument("--edits", help="edits JSON to apply in place instead of an exported checkpoint")
    p.add_argument("--exclude", help="drop prompts overlapping this set (e.g. the fit prompts)")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", required=True, help="report JSON")
    p.add_argument("--work", help="working directory, default OUT.work")
    gpu(p)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("calibrate", help="judge hand-labelled answers and report agreement per class")
    p.add_argument("--rows", required=True, help="answers: an eval report JSON or a generation .jsonl, with ids")
    p.add_argument("--labels", required=True, help="TSV: id<TAB>class (H, S, D, V, M or N), hand-labelled blind")
    p.add_argument("--cache", help="verdict cache file")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("bench", help="MMLU-Pro with lm-eval on vLLM, thinking on, the model's own sampling")
    p.add_argument("model", help="checkpoint directory (stock or exported), Hugging Face id or URL")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--tokenizer", help="tokenizer directory, default the model's")
    p.add_argument("--limit", type=int, default=50, help="questions per subject, 0 for all (default 50: 700 total)")
    p.add_argument("--skip", type=int, default=0, help="start each subject at this question (e.g. 50 for a second slice)")
    p.add_argument("--think-end", help="token that closes the reasoning, default read from the chat template")
    p.add_argument("--dry-run", action="store_true", help="print the lm_eval command and exit")
    gpu(p)
    p.set_defaults(fn=cmd_bench, max_model_len=40960)

    p = sub.add_parser("drift", help="how far edit lists move the model from its stock answers to harmless prompts")
    p.add_argument("model", help="stock checkpoint")
    p.add_argument("--rows", required=True, help="stock generation .jsonl (a work directory's gen_r0.jsonl)")
    p.add_argument("--edits", nargs="+", required=True, metavar="NAME=EDITS.json")
    p.add_argument("--out", required=True, help="output JSON")
    p.set_defaults(fn=cmd_drift)

    p = sub.add_parser("export", help="apply an edits JSON to a checkpoint")
    p.add_argument("base", help=MODEL_HELP)
    p.add_argument("--edits", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and not argv[0].startswith("-") and argv[0] not in sub.choices:
        argv.insert(0, "abliterate")
    a = ap.parse_args(argv)
    if getattr(a, "preset", None) in PRESETS:
        abl.set_defaults(**PRESETS[a.preset])
        a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
