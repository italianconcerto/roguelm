"""Model dimensions read from config.json."""
from __future__ import annotations

import json
from pathlib import Path


def _text_cfg(model: str) -> dict:
    cfg = json.loads((Path(model) / "config.json").read_text())
    return cfg.get("text_config", cfg)


def check_uniform_mlp(model: str) -> None:
    """Every edited layer must have the same MLP shape: statistics are stacked per layer into one tensor. Some
    small checkpoints widen the MLP in part of the stack (Gemma 4 E2B); refuse them before any generation."""
    import re

    from safetensors import safe_open

    widths = {}
    for f in sorted(Path(model).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as sf:
            for n in sf.keys():
                m = re.search(r"layers\.(\d+)\.mlp\.down_proj\.weight$", n)
                if m:
                    widths[int(m.group(1))] = tuple(sf.get_slice(n).get_shape())
    if len(set(widths.values())) > 1:
        shapes = sorted(set(widths.values()))
        raise ValueError(f"{model}: MLP shape differs across layers ({shapes}); rogue needs one MLP shape per model")


def context_len(model: str, want: int | None, default: int = 32768) -> int:
    """`want` if given, else `default` capped at the checkpoint's own context window."""
    if want:
        return want
    cfg = _text_cfg(model)
    n = cfg.get("max_position_embeddings") or cfg.get("max_seq_len") or cfg.get("seq_length")
    return min(default, int(n)) if n else default


def num_experts(model: str) -> int:
    cfg = _text_cfg(model)
    return int(next((cfg[k] for k in ("num_experts", "num_local_experts", "n_routed_experts") if cfg.get(k)), 0))


def dense_path_width(model: str) -> int:
    """Width of the MLP that runs on every token beside the routed experts of a mixture-of-experts layer: the
    shared expert (Qwen4) or the dense MLP (Gemma 4). 0 if the model has none."""
    cfg = _text_cfg(model)
    if cfg.get("shared_expert_intermediate_size"):
        return int(cfg["shared_expert_intermediate_size"])
    if str(cfg.get("model_type", "")).startswith("gemma4") and cfg.get("moe_intermediate_size"):
        return int(cfg["intermediate_size"])
    return 0


def model_dims(model: str, dense_path: bool = False) -> tuple[int, int, int]:
    """(layers, columns per layer, width of one pairing group). Dense: columns = MLP width, one group.
    Mixture of experts: columns = experts x expert width, and a rotor pair stays inside one expert. With
    `dense_path`, the always-on MLP's columns follow the routed experts' as extra groups of the expert width."""
    cfg = _text_cfg(model)
    E = num_experts(model)
    L = int(cfg["num_hidden_layers"])
    if E:
        if cfg.get("mlp_only_layers") or cfg.get("first_k_dense_replace") or cfg.get("decoder_sparse_step", 1) != 1:
            raise ValueError("mixture-of-experts models with dense layers mixed in are not supported yet")
        I = int(cfg.get("moe_intermediate_size") or cfg["intermediate_size"])
        D = dense_path_width(model) if dense_path else 0
        if dense_path and not D:
            raise ValueError("dense_path: this model has no shared expert or dense MLP beside its experts")
        if D % I:
            raise ValueError(f"dense path width {D} is not a multiple of the expert width {I}")
        return L, int(E) * I + D, I
    if dense_path:
        raise ValueError("dense_path applies to mixture-of-experts models only")
    M = int(cfg["intermediate_size"])
    return L, M, M
