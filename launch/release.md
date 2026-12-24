# Rogue 0.1.0

Rogue is an Apache-2.0 command-line tool for studying refusal behavior in open-weight language models.
It edits paired MLP columns through rotations and exports a Hugging Face checkpoint. It supports stacked
mixture-of-experts layouts and compatible dense models.

- Compare responses across six verdict classes and check how the judge agrees with hand labels.
- Track model drift on ordinary prompts and benchmark general knowledge separately.
- Inspect the [study](https://github.com/italianconcerto/roguelm/blob/v0.1.0/experiments/2026-12-13-moe-vs-heretic/REPORT.md)
  and [model notes](https://github.com/italianconcerto/roguelm/blob/v0.1.0/docs/models.md).

## Installation

Download the wheel from this release. In a new Python 3.10+ environment, run:

```bash
python -m pip install ./roguelm-0.1.0-py3-none-any.whl
rogue --version
rogue --help
```

For generation, install the vLLM extra on a Linux GPU server. Check your model's runtime requirements first.
Qwen4 needs a compatible vLLM build and Transformers 5.27 or newer. vLLM 0.35.0 lacks Qwen4 support.
No model weights are bundled. GGUF conversions are from the community.

Edits can reduce capabilities and weaken safeguards. The judge receives prompts, reasoning and responses.
Review the endpoint and data permissions before running. The linked report describes historical experiments.
The study's Qwen4 checkpoint has not been matched by hash to the current download.
