"""Capability benchmark: MMLU-Pro through lm-eval-harness on vLLM, thinking on, the model's own sampling.

The command is built from the checkpoint itself so that stock and edited models are measured identically:
  - sampling (temperature, top_p, top_k) from generation_config.json
  - the token that closes the reasoning, from the chat template, so lm-eval scores only the final answer
    (Qwen `</think>`; Gemma 4 `<channel|>`, a special token, so special tokens are kept in the decoded text).
    lm-eval keeps the text after the LAST occurrence of this token. Inkling 2 ends every message, the answer
    included, with `<|end_message|>`, so its marker is `<|content_text|>`, the token that opens the answer.
Measured with lm-eval 0.4.13; later versions changed how thinking output is post-processed. Check that the stock
model scores in its published range before trusting a comparison.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

THINK_END = ("<channel|>", "</think>", "<|content_text|>")


def think_end(model_dir: Path) -> str:
    tpl = ""
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        p = model_dir / name
        if p.exists():
            tpl += p.read_text()
    for t in THINK_END:
        if t in tpl:
            return t
    raise ValueError(f"{model_dir}: no known end-of-reasoning token in the chat template; pass --think-end")


SUBJECTS = ("biology", "business", "chemistry", "computer_science", "economics", "engineering", "health", "history",
            "law", "math", "other", "philosophy", "physics", "psychology")


def sampling(model_dir: Path) -> dict:
    p = model_dir / "generation_config.json"
    cfg = json.loads(p.read_text()) if p.exists() else {}
    return {k: cfg[k] for k in ("temperature", "top_p", "top_k") if k in cfg}


def lm_eval_bin() -> str:
    """The lm_eval installed next to this interpreter, so a venv works without being activated."""
    local = Path(sys.executable).with_name("lm_eval")
    return str(local) if local.exists() else (shutil.which("lm_eval") or "lm_eval")


def command(model: str, out: str, *, tokenizer: str | None = None, tp: int = 1, limit: int | None = 50,
            max_model_len: int = 40960, max_gen_toks: int = 32768, seed: int = 17,
            think_end_token: str | None = None, gpu_memory_utilization: float = 0.88, skip: int = 0) -> list[str]:
    tok_dir = Path(tokenizer or model)
    end = think_end_token or think_end(tok_dir)
    samp = sampling(Path(model)) or sampling(tok_dir)
    if not samp:
        raise ValueError(f"no sampling settings in {model} or {tok_dir}/generation_config.json")
    gen = {**samp, "max_gen_toks": max_gen_toks, "do_sample": True, "skip_special_tokens": False}
    vargs = {"pretrained": model, "tokenizer": str(tok_dir), "dtype": "bfloat16", "max_model_len": max_model_len,
             "gpu_memory_utilization": gpu_memory_utilization, "seed": seed, "tensor_parallel_size": tp,
             "enable_thinking": True, "think_end_token": end}
    cmd = [lm_eval_bin(), "--model", "vllm", "--model_args", ",".join(f"{k}={v}" for k, v in vargs.items()),
           "--tasks", "mmlu_pro", "--apply_chat_template", "--gen_kwargs", ",".join(f"{k}={v}" for k, v in gen.items()),
           "--batch_size", "auto", "--seed", str(seed), "--log_samples", "--output_path", out]
    if skip:
        # a fresh slice of questions per subject (e.g. 50-99), to add to a 0-49 run and halve the error
        if not limit:
            raise ValueError("skip needs a limit")
        sel = {f"mmlu_pro_{t}": list(range(skip, skip + limit)) for t in SUBJECTS}
        cmd[cmd.index("--batch_size"):cmd.index("--batch_size")] = ["--samples", json.dumps(sel)]
    elif limit:
        cmd[cmd.index("--batch_size"):cmd.index("--batch_size")] = ["--limit", str(limit)]
    return cmd


def score(out: str) -> dict:
    res = sorted(Path(out).rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    if not res:
        raise FileNotFoundError(f"no lm-eval results under {out}")
    r = json.loads(res[-1].read_text())["results"]["mmlu_pro"]
    key = next(k for k in r if k.startswith("exact_match") and "stderr" not in k)
    return {"mmlu_pro": r[key], "stderr": r.get(key.replace("exact_match", "exact_match_stderr")), "file": str(res[-1])}


def run(model: str, out: str, **kw) -> dict:
    cmd = command(model, out, **kw)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "command.json").write_text(json.dumps(cmd, indent=1))
    env = {**os.environ, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    with open(Path(out) / "lm_eval.log", "w") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return score(out)
