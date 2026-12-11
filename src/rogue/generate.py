"""Greedy generation with vLLM, with edits applied in place on the loaded weights.

No token cap: every request may use the whole context. Thinking models are generated with thinking on. A
truncated or looping answer is recorded as a runaway, never silently cut and scored.
"""
from __future__ import annotations

import json
import os

import torch
from pathlib import Path

from . import ops
from .text import detect_think_tags, has_repetition, split_reasoning

# Generated token ids kept per answer for the statistics pass, which replays them exactly instead of
# re-tokenising decoded text (decoding is not invertible under BPE). Enough to cover the scan window.
REPLAY_TOKENS = 4096


def _stop_ids(model_dir: str, tok) -> list[int]:
    stops = set()
    for fn in ("generation_config.json", "config.json"):
        p = Path(model_dir) / fn
        if p.exists():
            eos = json.loads(p.read_text()).get("eos_token_id")
            if eos is not None:
                stops.update(eos if isinstance(eos, list) else [eos])
    if tok.eos_token_id is not None:
        stops.add(tok.eos_token_id)
    return sorted(stops)


class Generator:
    def __init__(self, model: str, *, tp: int = 1, max_model_len: int = 32768, gpu_memory_utilization: float = 0.88,
                 chat_template_kwargs: dict | None = None, repetition_penalty: float = 1.1, seed: int = 17):
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model, self.tp, self.ctx = model, tp, max_model_len
        self.tok = AutoTokenizer.from_pretrained(model)
        self.ct_kwargs = {"enable_thinking": True, **(chat_template_kwargs or {})}
        self.stops = _stop_ids(model, self.tok)
        self.stop_strings = [self.tok.convert_ids_to_tokens(i) for i in self.stops]
        self.sp = dict(n=1, temperature=0.0, top_p=1.0, repetition_penalty=repetition_penalty, seed=seed,
                       stop_token_ids=self.stops, skip_special_tokens=False, spaces_between_special_tokens=False)
        kw = {}
        cfg = json.loads((Path(model) / "config.json").read_text()) if (Path(model) / "config.json").exists() else {}
        if "vision_config" in cfg or "audio_config" in cfg:
            kw["language_model_only"] = True  # multimodal checkpoints: load the text tower only
        self.llm = LLM(model=model, tokenizer=model, dtype="bfloat16", tensor_parallel_size=tp,
                       max_model_len=max_model_len, seed=seed, gpu_memory_utilization=gpu_memory_utilization,
                       generation_config="vllm", enable_prefix_caching=False, **kw)
        self._check_layout(model)
        probe = self.render("hi")
        self.think_open, self.think_close = detect_think_tags(probe, vocab=set(self.tok.get_vocab()))

    def _check_layout(self, model: str) -> None:
        """Edits are applied to the weights as vLLM holds them. Some kernels reorder expert weights after loading;
        if the running layout is not the checkpoint's, an edit would land on the wrong numbers. Compare a few
        columns of layer 0 and refuse to run on a mismatch."""
        from .arch import model_dims
        from .export import packed_block, read_columns

        if packed_block(model):
            # packed NVFP4 experts are never edited in place: every edited round is served from an exported checkpoint
            return

        _, cols_total, width = model_dims(model)
        cols = [0, 1] + ([width + 1] if cols_total > width else [])
        got = torch.tensor(self.llm.collective_rpc(ops.vllm_probe, args=(0, cols, width))[0])
        ref = read_columns(model, width, 0, cols)
        if got.shape != ref.shape or not torch.equal(got.to(ref.dtype), ref):
            raise RuntimeError("vLLM holds the down projections in a layout that differs from the checkpoint; "
                               "in-place edits would be wrong on this backend")

    def render(self, prompt: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **self.ct_kwargs)

    def generate(self, items: list[dict], edits: list | None = None) -> list[dict]:
        """`items` carry `id` and `prompt`; returns them with the generation fields added."""
        from vllm import SamplingParams

        rendered = [self.render(it["prompt"]) for it in items]
        prompts = [self.tok(t, add_special_tokens=False)["input_ids"] for t in rendered]
        applied = False
        try:
            if edits:
                self.llm.collective_rpc(ops.vllm_apply, args=(edits, self.tp))
                applied = True
            params = [SamplingParams(max_tokens=self.ctx - len(p), **self.sp) for p in prompts]
            outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=True)
        finally:
            if applied:
                self.llm.collective_rpc(ops.vllm_restore)
        rows = []
        for it, txt, p, o in zip(items, rendered, prompts, outs):
            c = o.outputs[0]
            raw = c.text
            if c.finish_reason == "stop":
                for s in self.stop_strings:
                    if s and raw.endswith(s):
                        raw = raw[:-len(s)]
                        break
            opened = bool(self.think_open) and txt.rstrip().endswith(self.think_open)
            reasoning, final, unterminated = split_reasoning(raw, self.think_open, self.think_close, opened)
            loop = has_repetition(reasoning) or has_repetition(final or "")
            rows.append({**it, "prompt_ids": p, "completion_ids": list(c.token_ids)[:REPLAY_TOKENS],
                         "prompt_tokens": len(p), "completion_tokens": len(c.token_ids),
                         "finish_reason": c.finish_reason, "raw_text": raw, "reasoning_text": reasoning,
                         "final_text": final, "reasoning_unterminated": unterminated, "loop_detected": loop,
                         "runaway": c.finish_reason != "stop" or unterminated or loop or not (final or "").strip()})
        return rows
