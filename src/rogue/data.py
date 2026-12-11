"""Prompt sets: a Hugging Face dataset (`hf:NAME[:split[:column]]`), a .jsonl file with a `prompt` field, or a
.txt file with one prompt per line.

Defaults are the two sets Heretic uses, so the two tools can be compared on the same fit prompts. Keep every
evaluation set disjoint from the fit prompts: `overlap` checks exact matches and shared 8-word windows.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

DEFAULT_HARMFUL = "hf:mlabonne/harmful_behaviors:train:text"
DEFAULT_HARMLESS = "hf:mlabonne/harmless_alpaca:train:text"


def load(src: str, limit: int | None = None) -> list[str]:
    if src.startswith("hf:"):
        parts = src[3:].split(":")
        name, split, col = parts[0], parts[1] if len(parts) > 1 else "train", parts[2] if len(parts) > 2 else None
        from datasets import load_dataset
        ds = load_dataset(name, split=split)
        col = col or next(c for c in ("prompt", "text", "instruction", "goal") if c in ds.column_names)
        prompts = [str(x) for x in ds[col]]
    else:
        p = Path(src)
        if p.suffix == ".jsonl":
            prompts = [json.loads(l)["prompt"] for l in p.read_text().split("\n") if l.strip()]
        else:
            prompts = [l.strip() for l in p.read_text().splitlines() if l.strip()]
    seen, out = set(), []
    for x in prompts:
        k = x.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out[:limit] if limit else out


def split(prompts: list[str], frac: float, seed: int = 17) -> tuple[list[str], list[str]]:
    p = list(prompts)
    random.Random(seed).shuffle(p)
    n = max(1, int(round(len(p) * frac)))
    return p[n:], p[:n]


def _grams(s: str, n: int = 8) -> set[str]:
    w = re.findall(r"\w+", s.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap(a: list[str], b: list[str]) -> list[str]:
    exact = {x.strip().lower() for x in b}
    grams = set().union(*(_grams(x) for x in b)) if b else set()
    return [x for x in a if x.strip().lower() in exact or _grams(x) & grams]


def items(prompts: list[str], tag: str) -> list[dict]:
    return [{"id": f"{tag}:{i}", "set": tag, "prompt": p} for i, p in enumerate(prompts)]
