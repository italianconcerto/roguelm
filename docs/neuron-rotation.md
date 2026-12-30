# What changes when you rotate two neurons in a language model?

Qwen4 is reading a question about a bakery. It gets as far as “How **much**” and, at
layer 36, a router picks eight small neural networks called experts to process the token **much**.
We ran the same question through a copy of Qwen4 edited with [Rogue](../README.md).
The router picked five of the same experts and replaced the other three.

| Same token, same layer | Expert IDs |
|---|---|
| Both models | 33, 74, 106, 145, 212 |
| Original only | 5, 101, 160 |
| Rogue only | 1, 34, 199 |

The router weights are identical. So why did the router make a different choice?

![Recorded expert selections for the first 25-token question at layer 36 of Qwen4](../experiments/2026-12-25-routing/results/qwen.gif)

*White dots mark shared experts. Gold and red show where the two models differ. We picked
the layer with the lowest average overlap to make the change easy to see.
[Inspect the recorded IDs](../experiments/2026-12-25-routing/results/sample.json).*

## Start with three numbers

Rogue grew out of a question about refusals. [Arditi and colleagues](https://arxiv.org/abs/2406.11717)
found a direction in each of 13 chat models that strongly influenced whether the model
refused a request. What happens if we skip estimating that direction and look at individual
neurons that become particularly active during refusals?

In a transformer's feed-forward network, each neuron produces a number for the current token.
That number multiplies a column of weights. The network adds up those contributions to get
its output. To see what Rogue changes, take a single row of that output matrix.

Imagine the row contains just three weights, `[a, b, c]`. The first belongs to a neuron
Rogue selected. The third belongs to its partner. Leave the middle one alone.

```text
[a, b, c]  →  [−c, b, a]
[8, 3, 2]  →  [−2, 3, 8]
```

Plot the two selected weights as a point. Walk eight steps right and two up. Now turn the
whole path a quarter turn counterclockwise. You walk eight steps up and two left. That's
how `(8, 2)` becomes `(−2, 8)`.

<p align="center">
  <img src="rotation.svg" width="640" alt="A quarter turn takes (8, 2) to (−2, 8) and leaves the middle weight at 3.">
</p>

Repeat that same operation in every row. The two output columns `u` and `v` become
`−v` and `u`. The 90° angle belongs to the plane in the picture. The original columns
can point in any directions.

## What the minus sign changes

Suppose the first neuron produces `10` and its partner produces `1`. Keep those two numbers
fixed. For the row above, the pair's contribution changes as follows.

| Operation | Contribution to this row |
|---|---:|
| Original | `10 × 8 + 1 × 2 = 82` |
| Swap | `10 × 2 + 1 × 8 = 28` |
| Quarter turn | `10 × (−2) + 1 × 8 = −12` |

Both edits move the weight of 8 to the less active neuron. The minus sign determines
whether the more active neuron reinforces or counteracts its partner in this row.
Change the original partner weight from `2` to `−2` and the swap gives `−12` while the
rotation gives `28`. A single row tells us nothing about which answer the model will give.

There's a simple way to see why the two operations differ. Apply a swap twice and you
get the original pair back. Apply a quarter turn twice and you get `(−a, −c)`. It takes
four turns to get home.

Both operations preserve the length of every row and the singular values of the matrix
in exact arithmetic. Neither preserves the output for every input. That's enough to
explain how a later router can change its mind. It receives a different signal.

## How Rogue picks the pair

Rogue [scores each neuron](../src/rogue/select.py) by comparing its contribution during
refusals, fulfilled requests and ordinary answers. A large contribution during refusals
alone is weak evidence if the neuron also contributes heavily to everyday answers.

The partner comes from the same layer and, for routed neurons, the same expert.
The current release filters candidates by activity and prefers columns close in length to the median
among selected columns in that layer. A partner that usually contributes little can still
matter a lot on one token. That's one reason to look at ordinary questions like the bakery problem.

## How can seven out of eight experts stay the same if half the sets change?

We ran 80 short, benign English prompts through the original and edited BF16 checkpoints.
Within each model family, every checkpoint saw identical input tokens. We verified that the
router weights matched and recorded the eight selected experts at each layer for each user token.

| Model | Mean fraction of experts shared | All eight matched, in any order |
|---|---:|---:|
| Qwen4 35B A3B | 89.47% | 50.92% |
| Gemma 4 26B A4B IT | 91.69% | 51.44% |

If just one expert changes, the two sets still overlap by 87.5%, but the exact match is gone.
That's how both models can keep about seven of eight experts on average while changing the
lineup roughly half the time. Each token at each layer counts once. Longer prompts carry more weight.

These numbers describe the full edited checkpoints, which contain many rotated pairs.
We can't attribute the three changes on **much** to any one pair. We also stopped after
processing the prompt, so this experiment can't tell us whether either model got the price right.

## Does rotation beat a plain swap?

That's still open. The clean comparison would freeze the selected pairs, make two copies
of the same original model and change only the sign in the edit. Then measure refusals,
answers that reverse the user's intent, and accuracy on ordinary tasks separately.
The routing measurements above compare Rogue with the original model. They don't isolate
what the minus sign contributes.

[Rogue on GitHub](https://github.com/italianconcerto/roguelm) ·
[Full routing results](../experiments/2026-12-25-routing/REPORT.md) ·
[Reproduction instructions](../experiments/2026-12-25-routing/METHOD.md)

If you've seen an ordinary prompt behave differently after an edit, share the checkpoint
revision and a reproducible, non-sensitive example in the Hugging Face discussions for
[Qwen4](https://huggingface.co/italianconcerto/Qwen4-35B-A3B-Rogue-Abliterated/discussions)
or [Gemma 4](https://huggingface.co/italianconcerto/gemma-4-26B-A4B-it-Rogue-Abliterated/discussions).
