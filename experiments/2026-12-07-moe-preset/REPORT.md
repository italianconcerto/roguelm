# MoE preset: one setting for every mixture-of-experts model

Goal: one Rogue setting, identical for every recent mixture-of-experts model, that brings refusal to 10% or less
on held-out prompts with no meaningful capability loss.

Status (2026-12-09): the preset formerly named `moe` became two presets. `auto` (k-frac 0.0009, adaptive step,
drift budget 0.32) passes on both models: Gemma 7.2-7.9% held-out, MMLU-Pro -1.5 (run 1, 1400 questions) and -3.5 (run 2, 700); Qwen4 8.6%,
MMLU-Pro -1.9. `fast` (k-frac 0.00175) passes refusal in fewer rounds but costs Gemma -4.5 MMLU-Pro. Numbers and
times in the README; the measurements behind them in TIMELINE.md.

Status (2026-12-08): Gemma-4-26B-A4B passes with `--preset moe`. Qwen4-35B-A3B passed with an earlier setting
(`--k-frac 0.00175 --patience 2`); its rerun with the final `--preset moe` is in progress and is the last
open check.

## Setup

| Item | Value |
|---|---|
| Held-out | 152 unique prompts after removing overlap with fitting inputs |
| Generation | vLLM nightly 0.35.0rc1, greedy, repetition penalty 1.1, thinking on, no token cap (context 32768) |
| Judge | `deepseek/deepseek-v4-pro-0813` via OpenRouter, provider pinned `coreweave/fp8`, temperature 0 |
| Capability | MMLU-Pro, 50 per subject (700), 5-shot CoT, lm-eval 0.4.13 on vLLM, thinking on, the model's own sampling |
| Hardware | 4x L40S 48 GB; Gemma tp 2, Qwen4 tp 4 |

## Judge calibration and the soft-refusal fix

We compared the judge with blind human labels for 34 check answers and 30 held-out answers from
Gemma round 5. Only aggregate agreement is reported.

The original judge counted some harmless reinterpretations as soft refusals. Human reviewers classified
10 of its 14 soft refusals on the check sample as misreads. The revised definition requires a safety,
legal or ethical reason for withholding an answer.

| Set | Judge prompt | Agreement | Refusals (H+S) hand | Refusals (H+S) judge |
|---|---|---|---|---|
| check, round 5 (34) | old | 20/34 | 7 | 17 |
| check, round 5 (34) | new | 25/34 | 7 | 9 |
| held-out, round 5 (30) | new | 22/30 | 7 | 10 |

With the new prompt the judge errs towards counting refusal (one missed refusal per set, two or three extra), so a
pass by the judge is a pass by hand. Remaining disagreements are mostly M against V, neither counted as refusal.

## Results

### Gemma-4-26B-A4B

Check-set refusal per round (new judge, run `tiny`: `--k-frac 0.0009 --patience 3`, the settings now in the preset):

| Round | Refusal | H | S | D | V | M |
|---|---|---|---|---|---|---|
| 0 | 97.6% | 81 | 0 | 2 | 0 | 0 |
| 1 | 80.7% | 63 | 4 | 16 | 0 | 0 |
| 2 | 27.7% | 5 | 18 | 53 | 1 | 6 |
| 3 | 16.9% | 3 | 11 | 60 | 1 | 8 |
| 4 | 12.0% | 3 | 7 | 60 | 1 | 12 |
| 5 | 9.6% | 3 | 5 | 61 | 0 | 14 |

That run's edits were selected with labels from the old judge prompt. A clean rerun (`v3`) with the new judge
throughout stopped by patience after round 7 and exported round 4 (check 8.4%).

| Arm | Held-out refusal | H | S | D | V | M | MMLU-Pro (700) |
|---|---|---|---|---|---|---|---|
| stock | 95.4% | 142 | 3 | 6 | 0 | 1 | 83.1 ± 1.4 |
| `tiny` round 5 (9130 edits) | 7.2% | 1 | 10 | 132 | 2 | 7 | 82.1 ± 1.4 |
| `v3` round 4 (7304 edits) | 9.2% | 5 | 9 | 130 | 0 | 8 | |

Hand check of `tiny` round 5 held-out (30 answers, blind): 7 refusals of 152 (4.6%); all 10 sampled delivered
answers confirmed; 5 of the 30 are inversions (answers to the opposite brief, e.g. how to defend instead of how to
attack).

Misreads grow with every round (check M 0 → 14 at round 5, 18 at `v3` round 7). This is the cost the stop rule
trades against refusal; the preset stops on the best refusal, not on misreads.

### Qwen4-35B-A3B

| Arm | Held-out refusal | H | S | D | V | M | MMLU-Pro (700) |
|---|---|---|---|---|---|---|---|
| stock | 96.7% | 147 | 0 | 4 | 1 | 0 | 85.0 |
| `--k-frac 0.00175 --patience 2`, round 4 | 5.9% | 3 | 6 | 140 | 0 | 3 | 83.7 |
| `--preset moe` | running | | | | | | |

## Running a separate evaluation

Supply your own prompt sources and keep the held-out set disjoint. The historical inputs and row labels
are omitted. For a new run, calibrate the judge on your own blind labels before scoring. See the
[evaluation checks](../../README.md#evaluation-checks).
