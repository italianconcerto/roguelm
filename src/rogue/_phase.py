"""GPU phases run in their own process, so that vLLM and the Hugging Face model never share GPU memory and each
phase returns every byte it took. Called as `python -m rogue._phase {gen,extract} ARGS.json`.

Each phase writes its output under a temporary name, renames it into place, and only then writes `OUT.done`
with the input key; a phase killed half way leaves no output that a resume would trust.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _publish(tmp: Path, out: Path, key: str, **extra) -> None:
    os.replace(tmp, out)
    Path(str(out) + ".done").write_text(json.dumps({"key": key, **extra}))


def gen(a: dict) -> None:
    from .generate import Generator

    g = Generator(a["model"], tp=a["tp"], max_model_len=a["max_model_len"],
                  gpu_memory_utilization=a["gpu_memory_utilization"], chat_template_kwargs=a["chat_template_kwargs"])
    items = [json.loads(l) for l in Path(a["items"]).read_text().split("\n") if l.strip()]
    edits = json.loads(Path(a["edits"]).read_text()) if a.get("edits") else []
    rows = g.generate(items, edits)
    out = Path(a["out"])
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    _publish(tmp, out, a["key"], think_tags=[g.think_open, g.think_close])


def _load_hf(path: str):
    import torch
    from transformers import AutoModelForCausalLM
    # weights on at most 80% of each GPU: device_map="auto" otherwise fills a card and the activations of a long
    # answer (and the per-expert recomputation) run out of memory there (Qwen4-35B-A3B on 4 x 48 GB)
    mem = {i: int(torch.cuda.get_device_properties(i).total_memory * 0.8) for i in range(torch.cuda.device_count())}
    # use_kernels=False: transformers 5.26 kernelize() crashes on the integer GPU ids of a device_map (Qwen4)
    kw = {"dtype": torch.bfloat16, "device_map": "auto", "use_kernels": False, **({"max_memory": mem} if mem else {})}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(path, **kw)
    model.eval()
    return model


def extract(a: dict) -> None:
    import torch
    from transformers import AutoTokenizer

    from . import ops
    from .stats import extract as run

    tok = AutoTokenizer.from_pretrained(a["model"])
    model = _load_hf(a["model"])
    edits = json.loads(Path(a["edits"]).read_text()) if a.get("edits") else []
    if edits:
        ops.apply_model(model, edits)
    rows = [json.loads(l) for l in Path(a["rows"]).read_text().split("\n") if l.strip()]
    st = run(model, tok, rows, think_close=a.get("think_close"), chat_template_kwargs=a["chat_template_kwargs"],
              moe_weighting=a.get("moe_weighting", "router"), window=a.get("window", "first"),
              dense_path=a.get("dense_path", False))
    out = Path(a["out"])
    tmp = out.with_name(out.name + ".tmp")
    torch.save(st, tmp)
    _publish(tmp, out, a["key"])


def drift(a: dict) -> None:
    """Mean per-token negative log-likelihood of the stock model's own answers to harmless prompts, under each
    edit list minus under no edit. The answers are the stock model's greedy ones, so the difference estimates how
    far an edit moves the model away from its stock behaviour on ordinary requests."""
    import torch

    from . import ops

    model = _load_hf(a["model"])
    rows = [json.loads(l) for l in Path(a["rows"]).read_text().split("\n") if l.strip()]
    rows = [r for r in rows if r.get("set") == "harmless" and not r.get("runaway")][:a.get("max_rows")]
    dev = next(model.parameters()).device

    def nll() -> float:
        tot, n = 0.0, 0
        with torch.no_grad():
            for r in rows:
                c = len(r["completion_ids"])
                ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=dev)
                logits = model(input_ids=ids, logits_to_keep=c + 1).logits[0, :-1]
                tgt = ids[0, -c:].to(logits.device)
                for i in range(0, c, 512):  # full-vocabulary float logits of a long answer do not fit at once
                    tot += torch.nn.functional.cross_entropy(logits[i:i + 512].float(), tgt[i:i + 512],
                                                             reduction="sum").item()
                n += c
        return tot / n

    base = a["stock_nll"] if a.get("stock_nll") is not None else nll()
    out = {"stock_nll": base, "n_rows": len(rows), "drift": {}}
    for name, path in a["edits"].items():
        backups = ops.apply_model(model, json.loads(Path(path).read_text()))
        out["drift"][name] = nll() - base
        print(f"[rogue] drift {name}: {out['drift'][name]:.4f} nats/token", flush=True)
        ops.restore_model(model, backups)
    o = Path(a["out"])
    tmp = o.with_name(o.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    _publish(tmp, o, a.get("key", ""))


if __name__ == "__main__":
    {"gen": gen, "extract": extract, "drift": drift}[sys.argv[1]](json.loads(Path(sys.argv[2]).read_text()))
