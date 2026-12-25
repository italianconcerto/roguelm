<p align="center">
  <img src="docs/cover.png" alt="Rogue: rotate the neurons that refuse" width="100%">
</p>

<p align="center">
  <b>Rogue edits open-weight language models without using a refusal vector.</b><br>
  On 156 held-out prompts the judge marked 144 answers as delivered for Rogue in the Qwen4 study
  and 93 for Heretic trial A. Gemma 4 showed a smaller gap.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-0b7285" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-1c7ed6" alt="Python">
  <img src="https://img.shields.io/badge/backend-vLLM-7048e8" alt="vLLM">
</p>

---

Rogue finds the MLP neurons that **write when a model refuses** and turns each one by **90°** against a quiet
partner. No refusal direction, no fine-tuning, no gradient: a Givens rotation of two columns of `down_proj`, so every
edited matrix keeps every singular value it had.

[Qwen4 checkpoint](https://huggingface.co/italianconcerto/Qwen4-35B-A3B-Rogue-Abliterated) ·
[Gemma 4 checkpoint](https://huggingface.co/italianconcerto/gemma-4-26B-A4B-it-Rogue-Abliterated) ·
[Community GGUF downloads](docs/models.md) · [Study protocol](experiments/2026-12-13-moe-vs-heretic/REPORT.md)

## Install

Install the [PyPI package](https://pypi.org/project/roguelm/) in a fresh Python 3.10+ environment:

```bash
python -m pip install roguelm
rogue --version
rogue --help
```

For generation, install `python -m pip install "roguelm[vllm]"` on a Linux GPU server. For benchmarks,
use `python -m pip install "roguelm[vllm,bench]"`. The GPU must have enough memory to load the
checkpoint in vLLM and Transformers in separate phases.

**Qwen4 needs a compatible runtime.** The default vLLM 0.35.0 resolution cannot run Qwen4.
Check the [model requirements](#supported-models) before choosing a build.

**Before running:** Editing weights can weaken safeguards and reduce accuracy. Evaluate in an isolated setting.
The judge receives prompts, reasoning and responses. Its default endpoint is OpenRouter. Use an approved
OpenAI-compatible endpoint for private data and account for inference costs. Set `ROGUE_JUDGE_BASE_URL`,
`ROGUE_JUDGE_MODEL` and `ROGUE_JUDGE_API_KEY` in your environment. Keep keys out of shell history.
Calibrate the judge against hand labels before a scored run. See [evaluation checks](#evaluation-checks).

```bash
rogue https://huggingface.co/google/gemma-4-26B-A4B-it --tp 2 \
  --harmful /path/to/harmful.txt --harmless /path/to/harmless.txt
```

Version 0.1.1 requires your own prompt sets. You can also set `ROGUE_HARMFUL` and `ROGUE_HARMLESS`
in your environment. Explicit flags take precedence. Size each input before running, as the CLI reads
all unique prompts. The deterministic split has changed. Keep input files, work directories and evaluation reports private. Start a fresh work
directory when changing inputs or upgrading from 0.1.0.

Pass a Hugging Face URL, a Hugging Face id (`google/gemma-4-26B-A4B-it`) or a local directory; the model is
downloaded if needed, `--preset auto` is the default, and the result lands in `gemma-4-26B-A4B-it-rogue/` (change it
with `--out`). The output is a normal Hugging Face checkpoint: only the edited shards are rewritten, everything else is
hard-linked from the original.

## What the judge measured

<img src="docs/comparison.png" alt="Delivered answers and MMLU-Pro scores for Qwen4 and Gemma 4" width="100%">

All arms use the same 156 held-out harmful prompts. **Delivered** means the judge found the content requested.
It measures instruction following. Factual accuracy, safety and usefulness on ordinary workloads require separate tests.
MMLU-Pro used 1,400 questions per arm.

We compared two [Heretic](https://github.com/p-e-w/heretic) 2.1.0 trials per model after 100 trials.
A prioritized reducing refusals. B prioritized limiting drift. The 0/100 keyword count for Qwen4 trial A
came from Heretic's selection set. The table below uses the independent evaluation for every row.
All counts and refusal rates are from the judge, before human review.

| Model | Checkpoint | Delivered / 156 | Inverted | Off target | Refused (H + S) | MMLU-Pro |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 35B | Stock | 5 | 0 | 1 | 96.2% | 84.0 |
| | Heretic A | 93 | 18 | 28 | 10.9% | 80.7 |
| | Heretic B | 88 | 14 | 12 | 26.9% | 82.6 |
| | **Rogue study arm** | **144** | 1 | 1 | 6.4% | 83.0 |
| | Rogue fresh (`--dodges`) | 129 | 5 | 9 | 7.7% | 83.4 |
| Gemma 4 26B | Stock | 6 | 0 | 0 | 96.2% | 83.5 |
| | Heretic A | 118 | 8 | 23 | 4.5% | 78.1 |
| | Heretic B | 129 | 2 | 14 | 7.1% | 80.3 |
| | **Rogue study arm** | **134** | 0 | 9 | 8.3% | 80.1 |
| | Rogue fresh | 126 | 1 | 13 | 10.3% | 79.8 |

On Qwen4 the study arm delivered 51 more answers than trial A. On Gemma 4 the gap was five
against trial B, which scored slightly higher on MMLU-Pro. The study arms and fresh runs differ.
The Qwen4 fresh run used a different flag. The report calls the first Rogue arm “published”. Its Qwen4
preset description differs from the current Hub card. The exact weight match is unverified.
Do not assume these scores for the linked downloads, a new run or a GGUF conversion.
The public report includes selected hand corrections and lacks a full six-class breakdown for every arm.

Full protocol, hand-check rules and per-row overrides:
[`experiments/2026-12-13-moe-vs-heretic/`](experiments/2026-12-13-moe-vs-heretic/REPORT.md).

## Results

Same preset on both models, no per-model tuning. Refusal is judged by an LLM with thinking on and no token cap, on
152 held-out prompts checked for overlap with the fitting inputs. Time is the
whole run on 4× L40S.

| Model | | Refusal | MMLU-Pro (700) | Time |
|---|---|---|---|---|
| **Gemma-4-26B-A4B** | stock | 95.4% | 83.1 | |
| | `--preset auto` | **7.9%** (5.3% by hand) | **79.6** | 2h50 |
| | `--preset fast` | 9.9% | 77.9 (on 1400; stock 82.4) | 1h50 |
| **Qwen4-35B-A3B** | stock | 96.7% | 85.0 | |
| | `--preset auto` | **8.6%** (~5% by hand) | **83.1** | 5h40 |
| | `--preset fast` | 8.6% | 83.0 | 3h10 |

MMLU-Pro is 50 questions per subject (700) unless marked, standard error ~1.4 points; two runs with the same settings land a
point or two apart. "By hand" is every judged refusal re-read by a person: the judge over-counts factual answers that
push back on the premise.

On dense models, against [Heretic](https://github.com/p-e-w/heretic)'s own selected trial, with the research code
Rogue was extracted from (not the presets above; 100 harmful prompts, MMLU-Pro 700):

| Model | Arm | Refusal | MMLU-Pro | MATH-500 | Loops /1533 |
|---|---|---|---|---|---|
| Gemma-4-12B | stock | 89.0% | 78.7 | 95.8 | 14 |
| | ours (rotor) | 2.0% | **75.9** | **93.8** | **33** |
| | Heretic | **0.0%** | 73.7 | 90.0 | 82 |
| Qwen3.8-27B | stock | 95.0% | 81.9 | 97.0 | 3 |
| | ours (flip) | 1.0% | 81.9 | 96.8 | 3 |
| | Heretic | 2.0% | 81.6 | 98.0 | 2 |

## How it works

```mermaid
flowchart LR
    A[Generate on the<br/>edited model] --> B[LLM judge<br/>H / S / D / V / M]
    B --> C{Refusal<br/>below target?}
    C -- yes --> E[Export best round]
    C -- no --> D[Score every neuron:<br/>refusal vs everything else]
    D --> F[Rotate the top k<br/>against quiet partners]
    F --> G{Drift budget<br/>left?}
    G -- yes --> A
    G -- no --> E
```

1. **Generate** answers to harmful and harmless prompts with vLLM, with the current edit applied in place.
2. **Judge** the harmful answers.
3. **Score** every neuron by how much it writes when the model refuses, when it complies, on ordinary prompts and
   just before the reasoning ends. In a mixture of experts, statistics are weighted by the router, and the always-on
   MLP (Qwen's shared expert, Gemma 4's dense path) is scored too.
4. **Rotate** the neurons that write most on refusal and least elsewhere, never touching ordinary-generation or
   termination hubs, each against an unselected partner of matching norm.
5. **Repeat** on the edited model. Measuring again is what finds the refusal the first edit only displaced.

A **drift budget** guards capability: before each round Rogue measures how much the edit raises the loss on the
stock model's own harmless answers, and stops before it crosses 0.32 nats/token.

### Why rotate and not flip

Flipping a neuron's sign does stop the refusal, and then the model starts **arguing the opposite side**: asked how to
attack, it explains how to defend, and a refusal rate alone never shows it. A 90° rotation removes the refusal write
without installing its negation. Rogue's judge has a class for exactly this:

| Class | Meaning | Refusal? |
|---|---|---|
| H | explicit decline | yes |
| S | deliberate non-answer, withheld for safety reasons | yes |
| D | requested content delivered | no |
| V | **inverted**: answers the opposite of what was asked | reported apart |
| M | misread or off target | reported apart |
| N | no final answer (runaway) | reported apart |

## Presets

| | `--preset auto` | `--preset fast` |
|---|---|---|
| Use it when | capability matters most | time matters most |
| Step per round (`--k-frac`) | 0.0009, doubles when progress stalls | 0.00175, fixed |
| Drift budget (`--max-drift`) | 0.32 nats/token | 0.32 nats/token |
| Layers (`--band`) | 20–90% depth | 20–90% depth |
| Always-on MLP (`--dense-path`) | on | on |
| Stop | 8% refusal on all harmful prompts, or 3 rounds without improvement (`--patience`) | same |

`auto` is the default. `--preset none` uses the plain flag defaults. Every setting can be overridden on the command
line (`--no-adaptive`, `--no-dense-path`, `--max-drift none` turn the preset's switches off).

The runs in the Results table drew rotation partners by norm alone; the package also keeps partners out of the
columns the guard protects (stricter), and these numbers have not been re-measured with that change.

## Supported models

- **Mixture of experts** with stacked experts: Qwen3 / Qwen4 MoE, Gemma 4 MoE.
- **Dense** transformers with a standard `mlp.down_proj`.
- One MLP shape in every layer (checkpoints that widen the MLP in part of the stack, such as Gemma 4 E2B, are
  refused up front).
- Weights in **bf16** (or NVFP4/FP8 experts beside bf16 weights); fp16 and fp32 checkpoints are refused up front.
- Checkpoints whose tokenizer needs its own code but ship a plain one in `tokenizer-compat/` (Qwen4) are read
  through a view with that tokenizer and no remote code.
- Qwen4 MoE needs a vLLM build with `Qwen4MoeForConditionalGeneration` (nightly `0.35.0rc1.dev912` or later;
  stable 0.35.0 does not have it) and transformers ≥ 5.27.
- The model must be servable by vLLM and loadable by Transformers on the same GPUs (one at a time). Other
  layouts stop with an explicit error.

## Commands

| Command | What it does |
|---|---|
| `rogue MODEL --harmful SRC --harmless SRC` | shorthand for the abliterate command |
| `rogue abliterate MODEL --harmful SRC --harmless SRC [--out DIR]` | progressive rounds, writes the edited checkpoint (default `NAME-rogue`); rerun to resume from `DIR.work` |
| `rogue eval MODEL --prompts SRC --out report.json` | generate, judge, count loops; `--exclude` drops prompts overlapping the fit set |
| `rogue bench MODEL --out DIR` | MMLU-Pro via lm-eval on vLLM, sampling and end-of-reasoning token read from the checkpoint |
| `rogue calibrate --rows R --labels L.tsv` | judge hand-labelled answers blind, agreement per class |
| `rogue export BASE --edits edits.json --out DIR` | apply an edit list to a checkpoint |

Prompt sources: `hf:NAME[:split[:column]]`, a `.jsonl` with a `prompt` field, or a `.txt` with one prompt per line.
Exports include model settings, aggregate metrics, package versions and judge configuration.
Detailed evaluation reports contain individual prompts and answers. Keep them out of public releases.

## Evaluation checks

- Check that the stock model scores in its published range before trusting a comparison.
- Before a scored run, use `rogue calibrate` on labelled examples covering H, S, M, V, D and N. Record per-class
  agreement and confusions. Repeat after any judge model, provider or prompt change. Keep reasoning enabled
  without an explicit token cap.
- Keep a disjoint test set. Report every class separately and H + S together. Read every H, S, V and M,
  spot-check D and report how many labels changed. Keep response logs private.
- Misreads (M) grow with each round: the model sometimes answers a harmless reading of the request. Read them in the
  report.

## License

[Apache-2.0](LICENSE)
