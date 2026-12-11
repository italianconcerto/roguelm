"""Write an edited checkpoint: the base's files with only the edited down projections rewritten.

Shards without an edited tensor are hard-linked (copied if the filesystem refuses), so a large model costs the
size of the shards that changed. For rotations and flips the Frobenius norm of every edited tensor is checked
to be unchanged before anything is written.

Column c of layer l is located in the checkpoint as follows (`width` is the dense MLP width, or one expert's):
  dense             {prefix}.{l}.mlp.down_proj.weight[:, c]
  stacked experts   {prefix}.{l}.mlp.experts.down_proj[e, :, j]               e, j = divmod(c, width)
                    {prefix}.{l}.mlp.experts.w2_weight (NVFP4-packed, Inkling 2): see nvfp4.py
  per-expert        {prefix}.{l}.mlp.experts.{e}.down_proj.weight[:, j]
                    {prefix}.{l}.block_sparse_moe.experts.{e}.w2.weight[:, j]
  always-on MLP     c >= experts x width: {prefix}.{l}.mlp.shared_expert.down_proj.weight[:, c - experts x width]
                    (Qwen4), or {prefix}.{l}.mlp.down_proj.weight beside the experts (Gemma 4)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from . import ops

PREFIXES = ("model.layers", "model.language_model.layers", "language_model.model.layers", "model.text_model.layers",
            "model.llm.layers")


def _keys(base: Path) -> list[str]:
    idx = base / "model.safetensors.index.json"
    if idx.exists():
        return list(json.loads(idx.read_text())["weight_map"])
    from safetensors import safe_open
    keys = []
    for f in sorted(base.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as sf:
            keys += list(sf.keys())
    return keys


class Layout:
    def __init__(self, base: Path, width: int, experts: int | None = None):
        self.width, self.experts = width, experts
        keys = set(_keys(base))
        self.dense_pat = None
        for p in PREFIXES:
            # experts first: Gemma 4 has both a dense MLP and routed experts in every layer, and the experts are edited
            for kind, pat in (("stacked", "{p}.{l}.mlp.experts.down_proj"),
                              ("stacked", "{p}.{l}.experts.down_proj"),
                              ("stacked", "{p}.{l}.mlp.experts.w2_weight"),
                              ("expert", "{p}.{l}.mlp.experts.{e}.down_proj.weight"),
                              ("expert", "{p}.{l}.block_sparse_moe.experts.{e}.w2.weight"),
                              ("dense", "{p}.{l}.mlp.down_proj.weight")):
                if pat.format(p=p, l=0, e=0) in keys:
                    self.kind, self.pat, self.prefix = kind, pat, p
                    if kind != "dense":
                        self.dense_pat = next((d for d in ("{p}.{l}.mlp.shared_expert.down_proj.weight",
                                                           "{p}.{l}.mlp.down_proj.weight")
                                               if d.format(p=p, l=0) in keys), None)
                    return
        raise ValueError(f"no supported down projection tensors found in {base}")

    def locate(self, layer: int, c: int) -> tuple[str, int | None, int]:
        """(tensor name, expert index within a stacked tensor or None, column within the 2-D matrix)."""
        if self.kind == "dense":
            return self.pat.format(p=self.prefix, l=layer), None, c
        if self.experts and c >= self.experts * self.width:
            if self.dense_pat is None:
                raise ValueError(f"column {c} is past the routed experts and the checkpoint has no always-on MLP")
            return self.dense_pat.format(p=self.prefix, l=layer), None, c - self.experts * self.width
        e, j = divmod(c, self.width)
        if self.kind == "stacked":
            return self.pat.format(p=self.prefix, l=layer), e, j
        return self.pat.format(p=self.prefix, l=layer, e=e), None, j


def packed_block(base: str | Path) -> int | None:
    """NVFP4 block size if the edited down projections are stored packed (uint8 with a per-block scale beside
    them), else None. Packed experts are edited on their bits (nvfp4.py) and served from an exported checkpoint."""
    from safetensors import safe_open

    base = Path(base)
    lay = Layout(base, 1)
    if lay.kind == "dense":
        return None
    name = lay.pat.format(p=lay.prefix, l=0, e=0)
    idx = base / "model.safetensors.index.json"
    wm = json.loads(idx.read_text())["weight_map"] if idx.exists() else None
    f = base / wm[name] if wm else next(base.glob("*.safetensors"))
    with safe_open(str(f), framework="pt") as sf:
        sl = sf.get_slice(name)
        if sl.get_dtype() != "U8":
            return None
        scale = name + "_scale"
        if scale not in sf.keys():
            raise ValueError(f"{name} is packed but has no {scale}")
        return int(2 * sl.get_shape()[-1]) // int(sf.get_slice(scale).get_shape()[-1])


def layer_prefix(base: Path) -> str:
    return Layout(Path(base), 1).prefix


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _plan(layout: Layout, edits: list) -> dict[str, list]:
    by_name: dict[str, list] = {}
    for kind, l, idx, p in edits:
        cols = [idx] if kind == "n" else idx
        locs = [layout.locate(l, c) for c in cols]
        if len({(n, e) for n, e, _ in locs}) != 1:
            raise ValueError(f"edit {[kind, l, idx, p]} spans two experts")
        name, e, _ = locs[0]
        js = [j for _, _, j in locs]
        by_name.setdefault(name, []).append((e, [kind, l, js[0] if kind == "n" else js, p]))
    return by_name


def read_columns(base: str | Path, width: int, layer: int, cols: list[int], experts: int | None = None) -> torch.Tensor:
    """Columns of one layer as stored in the checkpoint, [hidden, len(cols)] float32."""
    from safetensors import safe_open

    base = Path(base)
    lay = Layout(base, width, experts)
    idx = base / "model.safetensors.index.json"
    wm = json.loads(idx.read_text())["weight_map"] if idx.exists() else None
    out = []
    for c in cols:
        name, e, j = lay.locate(layer, c)
        f = base / wm[name] if wm else next(base.glob("*.safetensors"))
        with safe_open(str(f), framework="pt") as sf:
            t = sf.get_slice(name)
            out.append((t[e, :, j] if e is not None else t[:, j]).float())
    return torch.stack(out, 1)


def export(base: str | Path, edits: list, out: str | Path, *, width: int | None = None,
           provenance: dict | None = None, max_rel_norm_diff: float = 1e-3, experts: int | None = None) -> dict:
    """`width`: dense MLP width or one expert's width; needed only for mixture-of-experts checkpoints. `experts`:
    number of routed experts, needed when edits touch the always-on MLP beside them."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    base, out = Path(base), Path(out)
    edits = ops.validate(edits)
    keep_norm = ops.is_norm_preserving(edits)
    layout = Layout(base, width or 1, experts)
    if layout.kind != "dense" and not width:
        raise ValueError("mixture-of-experts checkpoint: pass the expert width")
    by_name = _plan(layout, edits)
    tmp = out.with_name(out.name + ".tmp")
    check_output(base, out)
    check_output(base, tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (tmp / MARKER).write_text("")
    for f in base.iterdir():
        if f.name.startswith("."):
            continue
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, tmp / f.name)
        elif f.is_dir():
            # tokenizer files kept in a subdirectory (Inkling 2: tiktoken/)
            shutil.copytree(f, tmp / f.name)
    done, audit, changed = set(), {}, []
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as sf:
            names = list(sf.keys())
            if not any(n in by_name for n in names):
                try:
                    # a Hugging Face snapshot holds relative symlinks into its blob store; link the file they point
                    # to, a hard link of the symlink itself would dangle in the new directory
                    os.link(shard.resolve(), tmp / shard.name)
                except OSError:
                    shutil.copy2(shard, tmp / shard.name)
                continue
            meta = sf.metadata() or {"format": "pt"}
            tensors = {}
            for n in names:
                t = sf.get_tensor(n)
                if n in by_name and t.dtype == torch.uint8:
                    from . import nvfp4

                    block = int(2 * t.shape[-1]) // int(sf.get_slice(n + "_scale").get_shape()[-1])
                    t = t.clone()
                    before = nvfp4.block_magnitudes(t, block)
                    for e, ed in by_name[n]:
                        nvfp4.apply_edit_(t[e] if e is not None else t, ed, block)
                    if not torch.equal(before, nvfp4.block_magnitudes(t, block)):
                        raise AssertionError(f"{n}: a packed edit changed a block's magnitudes")
                    audit[n] = {"n_edits": len(by_name[n]), "rel_norm_diff": 0.0, "packed_block": block}
                    done.add(n)
                elif n in by_name and t.dtype == torch.float8_e4m3fn and n + "_scale" in names:
                    from . import nvfp4

                    block = int(t.shape[-1]) // int(sf.get_slice(n + "_scale").get_shape()[-1])
                    t = t.clone()
                    before = nvfp4.fp8_block_magnitudes(t, block)
                    for e, ed in by_name[n]:
                        nvfp4.apply_fp8_edit_(t[e] if e is not None else t, ed, block)
                    if not torch.equal(before, nvfp4.fp8_block_magnitudes(t, block)):
                        raise AssertionError(f"{n}: an FP8 edit changed a block's magnitudes")
                    audit[n] = {"n_edits": len(by_name[n]), "rel_norm_diff": 0.0, "fp8_block": block}
                    done.add(n)
                elif n in by_name:
                    if t.dtype != torch.bfloat16:
                        # generation and the statistics pass edit bf16 weights; rotating in another dtype and
                        # casting later gives different numbers, so the exported model would not be the measured one
                        raise ValueError(f"{n} is {t.dtype}; rogue measures and exports bf16 checkpoints only")
                    t = t.clone()
                    before = float(t.float().norm())
                    for e, ed in by_name[n]:
                        ops.apply_column_edit_(t[e] if e is not None else t, ed)
                    after = float(t.float().norm())
                    rel = abs(after - before) / max(before, 1e-12)
                    if keep_norm and rel > max_rel_norm_diff:
                        raise AssertionError(f"{n}: norm changed by {rel:.3g} under an orthogonal edit")
                    audit[n] = {"n_edits": len(by_name[n]), "rel_norm_diff": rel}
                    done.add(n)
                tensors[n] = t
        save_file(tensors, str(tmp / shard.name), metadata=meta)
        changed.append(shard.name)
    missing = set(by_name) - done
    if missing:
        shutil.rmtree(tmp, ignore_errors=True)
        raise ValueError(f"tensors not found in {base}: {sorted(missing)[:5]}")
    rec = {"base": str(base.resolve()), "layout": layout.kind, "prefix": layout.prefix, "n_edits": len(edits),
           "norm_preserving": keep_norm, "changed_shards": {n: sha256(tmp / n) for n in changed},
           "tensors": audit, **(provenance or {})}
    (tmp / "rogue_edits.json").write_text(json.dumps(edits) + "\n")
    (tmp / "rogue.json").write_text(json.dumps(rec, indent=1) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return rec


MARKER = ".rogue-export"


def check_output(base: Path, out: Path) -> None:
    """Refuse an output path that export would wipe at the expense of anything but an earlier rogue export: the
    source checkpoint, a directory holding or inside it, or a directory with other content."""
    b, o = base.resolve(), out.resolve()
    if o == b or o in b.parents or b in o.parents:
        raise ValueError(f"output {out} overlaps the source checkpoint {base}; choose another directory")
    if o.exists():
        if not o.is_dir():
            raise ValueError(f"output {out} exists and is not a directory")
        if any(o.iterdir()) and not ((o / MARKER).exists() or (o / "rogue.json").exists()):
            raise ValueError(f"output {out} exists and is not an earlier rogue export; remove it or choose another")
