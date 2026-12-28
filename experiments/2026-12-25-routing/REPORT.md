# How much does expert routing change after an edit?

25 December 2026 · [Download the offline explorer](https://github.com/italianconcerto/roguelm/raw/refs/heads/main/experiments/2026-12-25-routing/results/routing.html) · [Protocol and reproduction](METHOD.md) · [Checkpoint revisions](models.json)

Rogue changed more of the selected experts than the community Heretic checkpoint in both model families. The changes were larger in later layers. Across these short prompts, Rogue did not concentrate traffic onto a smaller pool of experts overall. Some individual experts still gained substantial traffic.

[Watch the token replay](#routing-replay) · [Expert counts for Qwen4](results/qwen_experts.csv) · [Expert counts for Gemma 4](results/gemma_experts.csv)

![Top-8 overlap with stock and busiest expert coverage by decoder layer](results/routing.png)

## Routing replay

Both sides show the same user token at the same layer. Each dot has a fixed expert ID, starting at zero in the top left. White marks experts both models selected. Gold marks stock-only selections and red marks Rogue-only selections. The number in the middle counts shared experts out of eight. Each frame shows a recorded selection during prompt processing.

The example uses the first prompt in the evaluation set. For each model we picked the layer with the **lowest mean overlap** between stock and Rogue across the entire set. These layers show larger changes than average.

### Qwen4 · Layer 36

![Qwen4 expert selection for the same 25 tokens before and after the edit](results/qwen.gif)

[Download Qwen4 MP4](https://github.com/italianconcerto/roguelm/raw/refs/heads/main/experiments/2026-12-25-routing/results/qwen.mp4)

### Gemma 4 · Layer 29

![Gemma 4 expert selection for the same 25 tokens before and after the edit](results/gemma.gif)

[Download Gemma 4 MP4](https://github.com/italianconcerto/roguelm/raw/refs/heads/main/experiments/2026-12-25-routing/results/gemma.mp4) · [Token pieces and expert IDs](results/sample.json)

## How often did the same experts fire?

Each token selects eight experts per layer. If six of those eight also appeared in stock, overlap is 75%. An exact match requires all eight, in any order. Each family received the same 80 benign requests with identical input IDs across checkpoints. Qwen4 contributed 1,729 user tokens in 40 layers. Gemma 4 contributed 1,697 in 30 layers.

| Checkpoint | Mean overlap (95% prompt bootstrap interval) | Exact set match | First layer with a change | Lowest layer overlap |
|---|---:|---:|---:|---:|
| Qwen4 · Rogue | 89.47% (89.29–89.64) | 50.92% | 9 | 71.78% at 36 |
| Qwen4 · Heretic | 95.79% (95.68–95.89) | 72.90% | 18 | 86.51% at 36 |
| Gemma 4 · Rogue | 91.69% (91.46–91.92) | 51.44% | 7 | 78.83% at 29 |
| Gemma 4 · Heretic | 96.64% (96.56–96.73) | 75.97% | 10 | 88.55% at 29 |

Rogue retained 6.32 percentage points fewer stock selections on Qwen4 (paired 95% interval 6.17–6.47) and 4.95 fewer on Gemma (4.75–5.16). Unchanged early layers contribute to the averages. On Qwen4, Rogue overlap was 97.92% across the first half and 81.02% across the second half. On Gemma it was 95.77% and 87.61%.

## Did traffic shift toward a few experts?

| Checkpoint | Top-1 probability | Normalized entropy | Effective experts per layer | Busiest expert coverage, layer mean | Usage TV from stock |
|---|---:|---:|---:|---:|---:|
| Qwen4 · Stock | 2.466% | 96.48% | 110.02 / 256 | 48.92% | 0.00% |
| Qwen4 · Rogue | 2.432% | 96.55% | 110.69 / 256 | 48.93% | 3.04% |
| Qwen4 · Heretic | 2.457% | 96.49% | 109.91 / 256 | 48.91% | 1.33% |
| Gemma 4 · Stock | 8.493% | 91.36% | 53.14 / 128 | 72.44% | 0.00% |
| Gemma 4 · Rogue | 8.106% | 91.76% | 53.91 / 128 | 70.93% | 3.80% |
| Gemma 4 · Heretic | 8.365% | 91.48% | 53.00 / 128 | 72.49% | 1.75% |

Top-1 probability and entropy describe the router before the top-8 cutoff. Effective expert count, busiest coverage and total variation (TV) use observed selections. A single expert can appear on almost every token while sharing each token with seven other experts.

- **Qwen4.** Layer 22 expert 238 already handled 99.48% of tokens in stock. It reached 99.71% with Rogue and 99.31% with Heretic. The largest Rogue increase was layer 35 expert 140, from 551 to 684 tokens (+7.69 percentage points).
- **Gemma 4.** Layer 19 expert 28 rose from 323/1,697 tokens (19.03%) to 716 (42.19%) with Rogue. Heretic selected it 277 times (16.32%). Expert 5 remained the busiest in that layer, falling from 90.98% to 88.69% with Rogue.
- **High coverage.** Using 90% as a descriptive threshold, no new layer–expert pair crossed above it under Rogue in either family. Qwen4 had six layers above that threshold in all three checkpoints. Gemma had eight in stock, six in Rogue and eight in Heretic. This threshold is illustrative, without a validated cutoff for collapse.

## Scope and checks

Stock repeated exactly in both families, including all recorded confidence statistics. The router parameter hashes matched within each family. Routing can still change because the hidden states reaching a router can differ. An independent binary-mask calculation verified all 3,842,240 assignments across eight passes against the exported counts and overlaps.

The comparison uses [Qwen4 stock](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Rogue](https://huggingface.co/italianconcerto/Qwen4-35B-A3B-Rogue-Abliterated), [OS-Software Heretic v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3), [Gemma stock](https://huggingface.co/google/gemma-4-26B-A4B-it), [Rogue](https://huggingface.co/italianconcerto/gemma-4-26B-A4B-it-Rogue-Abliterated) and [coder3101 Heretic](https://huggingface.co/coder3101/gemma-4-26B-A4B-it-heretic). These public releases have different edit recipes. The historical Heretic A/B weights were unavailable for this run. Do not combine these routing numbers with the December 13 delivery scores as though they described identical checkpoints.

This probe measures prompt processing on 80 English requests of 15–31 user tokens. It cannot rule out changes during answer generation, effects on longer contexts or capability loss. No answers were generated. No judge was involved.

[Qwen4 expert hits](results/qwen_experts.csv) · [Gemma expert hits](results/gemma_experts.csv) · [Qwen4 layers](results/qwen_layers.csv) · [Gemma layers](results/gemma_layers.csv) · [Summary and intervals](results/summary.json)
