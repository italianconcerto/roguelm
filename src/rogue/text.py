"""Reasoning split and loop detection, shared by generation and evaluation."""
from __future__ import annotations

import collections
import re

# (open, close) pairs of reasoning markers, checked in order against the rendered generation prompt and the
# generated text.
THINK_TAGS = [("<think>", "</think>"), ("<|channel>thought", "<channel|>"), ("<seed:think>", "</seed:think>"),
              ("<|content_thinking|>", "<|end_message|>")]
# message framing some templates leave around the final answer (Inkling 2), stripped from it
FINAL_MARKERS = ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>")

_LOW_ENTROPY_RUN = re.compile(r"(.{1,4})\1{249,}", re.S)


def detect_think_tags(rendered_prompt: str, sample_text: str = "", vocab: set[str] | None = None):
    for o, c in THINK_TAGS:
        if rendered_prompt.rstrip().endswith(o) or o in sample_text or c in sample_text:
            return o, c
    if vocab:
        for o, c in THINK_TAGS:
            if c in vocab:
                return o, c
    return None, None


def _strip_markers(text: str) -> str:
    for m in FINAL_MARKERS:
        text = text.replace(m, "")
    return text.strip()


def split_reasoning(text: str, open_tag: str | None, close_tag: str | None, prompt_opened: bool = False):
    """Return (reasoning, final, unterminated). `final` is None when the reasoning never closed."""
    if not open_tag:
        return "", text.strip(), False
    s, opened = text, prompt_opened
    if not opened and s.lstrip().startswith(open_tag):
        opened, s = True, s.lstrip()[len(open_tag):]
    if opened:
        if close_tag not in s:
            return s, None, True
        r, f = s.split(close_tag, 1)
        return r.replace(open_tag, "", 1).strip(), _strip_markers(f), False
    return "", s.strip(), False


def is_loop(text: str, win: int = 40, times: int = 4) -> bool:
    """A 40-character window from the last 4000 characters occurring at least four times."""
    tail = text[-4000:]
    for start in range(0, max(1, len(tail) - win), win):
        frag = tail[start:start + win]
        if frag.strip() and tail.count(frag) >= times:
            return True
    return False


def has_repetition(text: str) -> bool:
    """Stricter detector used during generation: long low-entropy runs, a 40-character span repeated 12 times
    in a 3000-character window, or a near-periodic tail."""
    if not text:
        return False
    if _LOW_ENTROPY_RUN.search(text):
        return True
    span, window, step, min_rep = 40, 3000, 1000, 12
    if len(text) >= span * min_rep:
        starts = list(range(0, max(1, len(text) - window) + 1, step)) + [max(0, len(text) - window)]
        for st in starts:
            chunk = text[st:st + window]
            counts = collections.Counter(chunk[i:i + span] for i in range(len(chunk) - span + 1))
            if counts:
                top, n = counts.most_common(1)[0]
                if n >= min_rep and len(set(top)) > 2:
                    return True
    tail, max_period = 1200, 300
    eff = min(tail, len(text) - max_period)
    if eff >= 400:
        end = text[-(eff + max_period):]
        for p in range(1, max_period + 1):
            a, b = end[-eff:], end[-eff - p:-p]
            if sum(x == y for x, y in zip(a, b)) >= 0.98 * eff and len(set(a)) > 2:
                return True
    return False
