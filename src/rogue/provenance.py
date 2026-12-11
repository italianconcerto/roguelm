"""What a result was produced with: package versions and the judge configuration (never its key)."""
from __future__ import annotations

import hashlib
import platform
from importlib import metadata

from . import __version__

PACKAGES = ("torch", "transformers", "vllm", "safetensors", "lm_eval")


def runtime() -> dict:
    out = {"rogue": __version__, "python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p.replace("_", "-"))
        except metadata.PackageNotFoundError:
            out[p] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
    except ImportError:
        out["cuda"] = None
    return out


def judge() -> dict | None:
    from .judge import SYSTEM_PROMPT, VALIDATION_VERSION, _cfg

    try:
        cfg = _cfg()
    except Exception:  # no judge configured (a plain export): nothing to record
        return None
    return {"base_url": cfg["base_url"], "model": cfg["model"], "provider": cfg["provider"],
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16],
            "validation_version": VALIDATION_VERSION}


def record() -> dict:
    return {"runtime": runtime(), "judge": judge()}
