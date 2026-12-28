# Matched MoE routing probe

## What the experiment measures

After editing a model, do the same input tokens reach the same experts? Does traffic become more concentrated? A change in the first metric can coexist with stable expert usage, for example when tokens exchange experts. Track both.

Each model family has its own public stock tokenizer, template and eight-way router. Every checkpoint in a family receives identical token IDs, including the stock chat wrapper with thinking enabled. Qwen uses the official `tokenizer-compat` files. [models.json](models.json) pins six immutable Hub revisions. These are released BF16 checkpoints. The two community Heretic releases are independent of the historical A/B trials. This is a comparison of specific checkpoints, not an estimate of an algorithm's average effect.

[The 80 English questions](prompts.txt) were written for this probe, with ten each in math, code, science, writing, language, planning, reasoning and humanities. They are intended as benign tasks. No answers were generated or labeled. Actual refusal behavior on these prompts is unknown. The sample contains short, single-turn requests. It does not represent live traffic.

Each complete chat prompt runs as a single forward pass on an H200, one sequence at a time with zero padding tokens. The analysis retains only tokens whose offset spans are entirely within the user text. The model sees the complete template and the assistant prefix. No fitting examples, model outputs or judge scores enter this analysis. Stock runs twice within the same process, without reloading. The repeat checks within-run variation.

## Reading the results

A router hook records the eight expert IDs actually returned by each layer. It reads Gemma's full probability vector directly. For Qwen it applies FP32 softmax to the router logits. Each pass checks that the eight IDs are unique, their probabilities match the top eight, and the full distribution sums to one. Shared expert paths are excluded. Indices start at zero.

- **Top-8 overlap** counts the members of the stock set still selected at that layer and token, divided by eight. It ignores order. **Unchanged sets** measures how often all eight match.
- **Confidence** averages the maximum probability before truncation to eight experts. **Top-8 mass** sums the eight probabilities before renormalization. **Router entropy** averages the full token distribution's Shannon entropy divided by log of the expert count. A uniform router scores 100%.
- **Coverage** for expert e is the number of tokens selecting e divided by user token count. Each expert can receive at most one hit per token. Coverage sums to 800% per layer. **Busiest coverage** is the largest individual coverage in a layer. **Largest gain** compares the same expert and layer to stock.
- **Effective experts** is exp(H) for the distribution of all top-8 hits in a layer. **Usage TV** is half the L1 distance between the checkpoint and stock hit distributions, both normalized to sum to one. These metrics ignore the weights assigned to selected experts.
- Mean metrics give each user token and layer equal weight. Longer prompts contribute more tokens. Family sizes differ, so compare against the matching stock model. Confidence intervals resample complete prompts within each domain 2,000 times with seed 20261225 and use the 2.5th and 97.5th percentiles. The same sampled indices apply to each checkpoint. These are descriptive sensitivity checks for this prompt mix. They exclude training variation and checkpoint selection effects.

## Files

- Open [routing.html](https://github.com/italianconcerto/roguelm/raw/refs/heads/main/experiments/2026-12-25-routing/results/routing.html) locally to explore the layers without a network connection.
- `results/*_experts.csv` contains raw hit counts for each layer and expert. Divide by the user token count in [summary.json](results/summary.json) for coverage.
- `results/*_layers.csv` and `results/*_domains.csv` contain layer and domain summaries. Fractions use the 0–1 scale. In the JSON file each interval array holds the estimate and its lower and upper limits.
- Local `traces.work/<family>/<arm>.npz` files contain the actual selected IDs in `top[layer, token, rank]`, router entropy, confidence and top-8 mass in `stats[layer, token, metric]`, prompt lengths, domains and run metadata. Split tokens using the cumulative lengths. IDs are unsigned bytes, covering Qwen expert 255. No text is stored in the trace arrays.

## Reproduction on a GPU server

Use Python 3.12.3, a CUDA 13.2-compatible driver, one H200 with 141 GB memory and at least 380 GB of free storage. The run used PyTorch 2.16.0+cu132, Transformers 5.27.1, Accelerate 1.16.0, huggingface-hub 2.8.0, safetensors 0.8.0, tokenizers 0.23.3 and NumPy 2.5.5. SDPA attention, BF16 weights, no third-party model code. Qwen used the PyTorch fallbacks for causal convolution and gated delta rule. Run from this directory in a fresh workspace. The optional PNG summary uses the rsvg-convert executable from librsvg.

```bash
set -eu
uv venv --python 3.12.3
source .venv/bin/activate
uv pip install torch==2.16.0 transformers==5.27.1 accelerate==1.16.0 huggingface-hub==2.8.0 safetensors==0.8.0 tokenizers==0.23.3 numpy==2.5.5
export OMP_NUM_THREADS=6 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
for model in gemma qwen; do
  uv run --no-project python fetch.py "$model"
  for arm in stock rogue heretic; do
    HF_HUB_OFFLINE=1 uv run --no-project python trace.py "$model" "$arm"
  done
done
uv run --no-project python -m unittest -v test_metrics
uv run --no-project python summarize.py
uv run --no-project python validate.py
uv run --no-project python explore.py
uv run --no-project python chart.py
```

The recorded run overlapped downloads and serialized GPU work. Within each family the order was stock, repeat, Rogue, Heretic. The model process exits after each checkpoint.

## Replaying the animation

The GIF and MP4 files show actual top-8 IDs for the first of the 80 evaluation prompts. The highlighted token advances every 400 ms. A centered dot represents the standalone space before the price. The layer for each model minimizes mean Rogue overlap across all prompts. The animation sorts the selected IDs for readability. The JSON preserves their original order.

To render the published example offline, run `uv run --no-project python animate.py` with FFmpeg (including libx264) and librsvg installed. The script reads [sample.json](results/sample.json) and writes to `results/`. To extract the example again after the GPU steps above, run `uv run --no-project python sample.py` first. Extraction checks each model revision and the full token ID and position digest against the saved traces.
