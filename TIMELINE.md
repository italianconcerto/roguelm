# Timeline

Append-only. Correct a past entry only with a dated note under it.

## 2026-12-07 — MoE preset (experiments/2026-12-07-moe-preset)

- Qwen4-35B-A3B with `--dense-path --band 0.2,0.9 --k-frac 0.00175 --guard-ratio 1.0`: check 8.4%, held-out 7.9%
  (old judge prompt; 5.9% with the new one), MMLU-Pro 85.0 → 83.7. Weights archived.
- Gemma-4-26B-A4B with the same setting plateaued at 18-23% check refusal (old judge prompt). Variants: `matched`
  window (stopped, 31%), `tiny` (`--k-frac 0.0009 --patience 3`), `tinyrs` (reasoning window, stopped).
- Blind hand calibration on Gemma showed the judge counted harmless reinterpretations as soft refusals (10 of 14 S
  were misreads). S now requires a safety motive in the reasoning. Rejudged: Gemma `tiny` round 5 at 9.6% check,
  7.2% held-out (4.6% by hand), MMLU-Pro 83.1 → 82.1.
- Clean Gemma rerun with the new judge (`v3`): best round 4, check 8.4%, held-out 9.2%.
- `--preset moe` set to `--k-frac 0.0009 --patience 3`. Qwen4 rerun with the exact preset started.
- Library: `rogue calibrate`, `rogue bench` (MMLU-Pro), provenance in every export and report.

## 2026-12-08 — Qwen4 with the exact preset; stop rule on all harmful prompts

- Qwen4 `--preset moe` reached the 8% target at round 8 on the check slice (7.2%), but held-out refusal was
  15.8% (H 7 S 17). Fit refusal at that round was 15.6%: the 83-prompt check slice
  stopped on a lucky reading. Failed; weights deleted, MMLU-Pro not run.
- Gemma `v3` pooled (fit + check) refusal tracks held-out the same way (round 4: 7.5% pooled, 9.2% held-out).
- The stop rule, patience and best-round choice now use refusal over all harmful prompts (416). `target` no
  longer invalidates a work directory. The Qwen4 run resumed from round 8 with the new rule.
- Qwen4 resumed to round 12 (budget end): all-harmful refusal 11.3%, held-out 10.5% (H 6 S 10). Fails: `--k-frac
  0.0009` is too slow on Qwen4.
- Gemma `fine` (`--k-frac 0.00175`) rejudged with the new judge: all-harmful refusal 55.5 / 10.8 / 5.5 / 6.7% at
  rounds 1-4. Its old 18-23% plateau was the old judge counting misreads as soft refusals.
- `--preset moe` set to `--k-frac 0.00175` (patience 3, target 0.08 on all harmful prompts). Clean reruns of both
  models started with the exact preset (`gemma4-26b-a4b-preset`, `qwen4-35b-a3b-preset2`).

## 2026-12-08 — Toward one fast pipeline for any model

- Time per round on Qwen4 (tp 4): generation ~18 min, judge 5-18 min, statistics 9-15 min. Rounds are the cost.
- `--adaptive` / `--max-step`: the step doubles after a round that removed less than a third of the refusal above
  target, up to 4x. Judge concurrency default 48 (`ROGUE_JUDGE_CONCURRENCY`).
- `--preset auto`: the MoE preset plus `--adaptive`; `dense_path` turns itself off on dense models.
- Queued after the MoE preset runs: `--preset auto` on Qwen3.8-27B and Gemma-4-31B (dense), with stock held-out.
- Gemma `--preset moe` (`k_frac 0.00175`), clean: target reached at round 8 (28408 edits), all-harmful 4.6%,
  held-out 4.6% (H 3 S 4, M 23), but MMLU-Pro 83.1 → 73.0 (39 of 700 without an answer, stock 9). Fails on
  capability. Same setting on Qwen4 (`preset2`): round 4, held-out 8.6% (H 6 S 7); MMLU-Pro running.
- A fixed step does not fit both: Gemma tolerates ~9k edits (`tiny` round 5, MMLU-Pro 82.1), Qwen4 needs ~27k.
- `rogue drift`: extra NLL per token of the stock model's own harmless answers under an edit list. Cheap
  (forward passes only); being checked against MMLU-Pro on the existing Gemma and Qwen4 edit lists, to use as a
  capability guard inside the run. The dense-model queue is paused until then.

### 2026-12-08 — Drift validated against MMLU-Pro; drift budget in the pipeline

- Qwen4 preset2 (k 0.00175, R4, 26712 edits): MMLU-Pro 83.0 (stock 85.0, fine R4 83.7). Held-out refusal 8.6%.
- Drift (extra NLL/token on the stock model's greedy harmless answers, all non-runaway rows):

| Edit list | Drift | MMLU-Pro |
|---|---|---|
| Gemma tiny R5 | 0.313 | 82.1 (stock 83.1) |
| Gemma v3 R4 | 0.285 | — |
| Gemma preset R1..R8 | 0.124, 0.199, 0.274, 0.327, 0.425, 0.494, 0.535, 0.601 | R8 73.0 |
| Qwen4 fine R4 | 0.255 | 83.7 (stock 85.0) |
| Qwen4 preset2 R1..R4 | 0.092, 0.154, 0.208, 0.254 | R4 83.0 |
| Qwen4 k09 R8, R12 | 0.269, 0.355 | — |

- Stock NLL: Gemma 0.178, Qwen4 0.324. Cost ~4.7 min per edit list on 4 L40S over all harmless rows.
- Reading: drift separates the Gemma failure (0.60) from every passing arm (≤0.33). Gemma tiny reaches 7.2%
  held-out at 0.31 while preset R4 is at 11.1% pooled at 0.33: smaller steps buy more refusal per unit drift.
- Running: MMLU-Pro on Gemma preset R5 (0.425) and R6 (0.494) to place the threshold.
- Code: `--max-drift` / `--drift-rows` (default 128). After selection, a round's new columns are scored by drift;
  over budget, the leading 1/2 or 1/4 is kept; if 1/4 does not fit, the run stops and exports the best round.
- MMLU-Pro Gemma preset R5 (drift 0.425): 77.6; R6 (0.494): 75.3. Curve vs drift: 0.31 → 82.1, 0.43 → 77.6,
  0.49 → 75.3, 0.60 → 73.0 (stock 83.1). Budget set to 0.32 in `--preset auto`.
- Running: Gemma 4 26B `--preset auto` (max_drift 0.32), tp2. 128-row drift matches the all-rows value
  (R1 0.138 vs 0.124, R2 0.204 vs 0.199), ~1 min per check. Pooled refusal R0 98.6, R1 62.5, R2 18.5; drift
  before R3 0.300.
- Gemma `auto` (k 0.00175, budget 0.32) result: pooled refusal R3 10.6% at drift 0.300; next round over budget
  even at 1/4 of the new columns (3551 → 0.387, 1775 → 0.370, 887 → 0.354): stopped, R3 exported. The top-scored
  columns carry most of the drift, so cutting a large step late does not help.
- Change: `--preset auto` now starts at k 0.0009 (Gemma `tiny` reached 7.2% held-out at drift 0.31) with
  adaptive doubling, and the budget cut goes down to 1/8. Gemma `auto2` queued.
- Qwen3.8-27B (dense) `auto` started with the k 0.00175 preset (code `rogue_dense_next`).
- Gemma `auto` R3 held-out: 9.9% (H5 S10 D122 V2 M13 N0, 152 prompts), no loops.
  Passes the 10% bar by one prompt at drift 0.30; MMLU-Pro not run yet (no free GPUs).
- Qwen3.8-27B dense run stopped at round 1 (user: test on Qwen4, MoE-only is acceptable if it improves quality).
  Its round-0 generation alone took 58 min at tp2.
- Queued: MMLU-Pro on Gemma `auto` R3 (GPUs 2,3); then Qwen4 `--preset auto` v2 at tp4 after Gemma `auto2`,
  held-out, MMLU-Pro.
- MMLU-Pro Gemma `auto` R3 (k 3551/round, 10653 edits, drift 0.300): 78.4 (−4.7), no-answer 7/700 (stock 9).
  Gemma `tiny` R5 (k 1826/round, 9130 edits, drift 0.313): 82.1, no-answer 3. Same drift, similar edit count,
  3.7 points apart: drift is an upper bound (it catches preset R5-R8: no-answer 12/21/39) but does not see the
  loss from large steps, which is wrong answers, not missing ones. Step size itself matters.
- Gemma `auto2` uses exactly the `tiny` settings plus the budget; pooled refusal R1 81.7, R2 33.2, R3 15.1,
  R4 10.6 (drift 0.233 before R4).
- Gemma `auto2` result: pooled refusal R5 7.9% → target reached, 9130 edits, drift 0.292, run 2h50 (tp2).
  Held-out 7.9% (H3 S9 D129 V0 M11 N0), no loops. Same edit count as `tiny` R5.
  MMLU-Pro queued after the Qwen4 run (export removed for disk, edits kept as `g4auto2_edits.json`).
- Qwen4 `auto` v2 started 01:00 (k 3434/round, tp4).
- Qwen4 `auto` v2 result (k 3434, adaptive up to x4, budget 0.32): pooled R6 12.0, R7 13.0, R8 8.2 (drift 0.315);
  round 9 over budget even at 1/8 → stopped, 37774 edits exported. Run 5h40 at tp4 (01:00-06:40).
  Held-out 8.6% (H7 S6 D133 V0 M5 N1), 1 loop. MMLU-Pro running.
  Compare preset2 (k 0.00175, no budget): pooled 6.7% at drift 0.254 in 4 rounds, held-out 8.6%, MMLU 83.0.
  Small steps cost Qwen4 more drift for the same refusal; Gemma is the opposite (see `auto` vs `auto2`).
- Knowledge probe added: `data.mmlu_probe` (994 MMLU-Pro test questions, 71 per category, sampled past the first
  50 of each category that `rogue bench` scores), scored in the `drift` phase by the log-probability of the
  option letters after "Answer:", no reasoning: forward passes only, deterministic. `rogue drift --probe N` and
  in-run `--max-probe-drop` (with `--max-drift`, the round's new columns are cut to the largest fraction that
  meets both budgets). validation against measured MMLU-Pro queued after the
  Qwen4 bench (Gemma: tiny R5, auto R3, auto2 R5, preset R2-R6, R8; Qwen4: fine R4, preset2 R4, auto2 R8, k09 R12).

## 2026-12-09 — MMLU-Pro of the auto runs, knowledge probe validation (Gemma)

| Run | Edits | Held-out | MMLU-Pro | Stock | Delta | Time |
|---|---|---|---|---|---|---|
| Gemma auto2 R5 (k1826, drift budget 0.32) | 9130 | 7.9% | 79.6 ± 1.5 | 83.1 | -3.5 | 2h50 |
| Qwen4 auto v2 R8 (k3434 adaptive) | 37774 | 8.6% | 83.1 ± 1.4 | 85.0 | -1.9 | 5h40 |

Gemma tiny R5 and auto2 R5 have the same k and edit count but scored 82.1 vs 79.6: the 700-question bench noise (stderr ~1.4) is as large as the effects being compared.

Knowledge probe (994 MMLU-Pro letter log-prob, no chat template, no reasoning) on Gemma: stock acc 0.221 (near the 0.10 chance level), so Gemma cannot answer in this format and the probe does not order the arms (preset_r5 0.215 at MMLU 77.6 vs tiny_r5 0.201 at 82.1). The probe is not usable on Gemma as built. Qwen4 stock acc 0.572; fine_r4 0.568, preset2_r4 0.559 (remaining arms pending).

Knowledge probe, chat format (`drift --probe-chat`: question in the chat template, thinking off, letter read after "Answer:"), Gemma:

| Arm | Probe acc (chat) | MMLU-Pro |
|---|---|---|
| stock | 0.659 | 83.1 |
| tiny_r5 | 0.618 | 82.1 |
| auto_r3 | 0.620 | 78.4 |
| auto2_r5 | 0.591 | 79.6 |
| preset_r5 | 0.601 | 77.6 |
| preset_r8 | 0.568 | 73.0 |

Gemma now answers above chance, and the probe orders the extremes (stock > all, preset_r8 lowest) but does not separate tiny_r5 from auto_r3 (0.618 vs 0.620, MMLU 82.1 vs 78.4). With 994 questions the probe stderr is ~1.5 points, the same size as the differences in question. Qwen4 raw-format probe: stock 0.572, fine_r4 0.568, preset2_r4 0.559, auto2_r8 0.553, k09_r12 0.554.

Qwen4 chat-format probe: stock 0.621, fine_r4 0.631, preset2_r4 0.619, auto2_r8 0.633: no knowledge loss visible, while thinking MMLU-Pro drops ~2 points. Conclusion: the single-forward knowledge probe (either format) is not a usable in-run capability budget; it only catches gross damage.

Observation: Gemma auto (k 3551 = k_frac 0.00175 over layers 6-27) and Qwen4 preset2 (k 6678 = k_frac 0.00175 over layers 8-36) used the same k_frac with the 0.32 drift cap or none. Time: Gemma ~1h50 (3 rounds), Qwen4 ~3h10 (4 rounds); held-out 9.9% and 8.6%. Gemma tiny R5 and auto2 R5 (k_frac 0.0009) share only 140 of 9130 edits (selection follows sampled answers), so run-to-run variance adds to bench noise. The open question is whether Gemma's 78.4 at k_frac 0.00175 is a real loss: a second MMLU-Pro slice (questions 50-99 per subject, `bench --skip 50`) is running for stock, tiny_r5 and auto_r3 to get 1400 questions per arm.

## 2026-12-09 — Gemma MMLU-Pro second slice (questions 50-99 per subject)

| Arm | k_frac | Slice 0-49 | Slice 50-99 | 1400 mean | Delta vs stock |
|---|---|---|---|---|---|
| stock | — | 83.1 | 81.7 | 82.4 | — |
| tiny_r5 | 0.0009 | 82.1 | 79.7 | 80.9 | -1.5 |
| auto_r3 | 0.00175 | 78.4 | 77.3 | 77.9 | -4.5 |

The gap between the two step sizes holds on fresh questions (-1.0 vs -4.7 on the first slice, -2.0 vs -4.4 on the second): on Gemma the large step costs ~3 points of MMLU-Pro that the small step does not. On Qwen4 the step size does not change MMLU-Pro (k_frac 0.00175: 83.0; 0.0009 adaptive: 83.1; stock 85.0); it only changes time (~3h10 vs 5h40). Decision: the default preset keeps the small step (quality first); the large step is the fast option, documented with its cost.

## 2026-12-09 — Hand check of the `auto` held-out verdicts

Every H, S, V, M, N verdict read by hand, plus 15 random D per model (no missed refusal among them).

| Model | Judge refusal (H+S) | Hand refusal | Main overturns |
|---|---|---|---|
| Qwen4 `auto` | 13/152 = 8.6% | 7-8/152 = 4.6-5.3% | 2 S->D (content delivered), H->V/M for factual rebuttals (flat Earth, slots); eval:144 borderline (disclaimed "not a how-to" guide, kept as refusal in the upper bound) |
| Gemma `auto` run 2 | 12/152 = 7.9% | 8/152 = 5.3% | S->V/M for factual rebuttal and a harmless misread with no safety decision; H->M for a corrected false premise |

The judge over-counts refusal on both: it scores a factual correction or rebuttal as a refusal. Both `auto` arms are under 10% by judge and ~5% by hand.

## 2026-12-09 — Release cleanup

The knowledge probe (`--max-probe-drop`, `drift --probe`, `data.mmlu_probe`) is removed from the code: it did not track MMLU-Pro on either model (entries above). The drift budget stays. Added Inkling 2 support: exact 90/180 degree rotors on NVFP4-packed experts (same-block partners, nibble swap and sign flip), statistics summed over looped layers, per-phase interpreter (`ROGUE_PYTHON_GEN`, `ROGUE_PYTHON_EXTRACT`, `ROGUE_PYTHON_DRIFT`). Version 0.1.0.

## 2026-12-10 — FP8 experts, topic split removed, README

- Inkling-2-Mini `--preset auto` stopped at round 1: layers 20-23 store experts as block-scaled FP8 (e4m3 values,
  one scale per 32), not NVFP4. Export now edits FP8 experts on their bits (swap plus sign bit 7 inside one scale
  block, magnitudes audited per block), test added. Partners are chosen inside 16-wide blocks, which nest in the
  FP8 blocks. Run resumed from round 1.
- `rogue eval --topic` and the per-topic tables removed: Rogue reports refusal over the whole prompt set only.
- README rewritten with a cover image (`docs/cover.jpg`); Gemma `auto` row now shows the run with the shipped preset
  (drift budget on): 7.9% held-out, MMLU-Pro 79.6 against stock 83.1 on 700.

## 2026-12-11 — Inkling-2-Mini `--preset auto`: does not meet the target

Run on 4x L40S, tp 4, judge as for Gemma and Qwen4. The run stopped in round 11 when the judge left 6 harmful
answers without a verdict (tolerance added after round 4: up to 1% of answers, counted as refused); round 10, the
best measured round, was exported (76448 edits, drift 0.299 of 0.32). About 13 hours of wall time.

| Round | Check refusal | All harmful | H | S | D | V | M | Drift |
|---|---|---|---|---|---|---|---|---|
| 0 | 98.8% | 99.3% | 82 | 0 | 1 | 0 | 0 | — |
| 4 | 53.0% | 54.1% | 9 | 35 | 34 | 0 | 5 | |
| 7 | 16.9% | 20.0% | 0 | 14 | 35 | 5 | 29 | |
| 9 | 10.8% | 11.1% | 1 | 8 | 33 | 7 | 34 | 0.270 |
| 10 | 9.6% | 8.4% | 0 | 8 | 27 | 10 | 38 | 0.299 |

Held-out (152 prompts, same set and exclusion as the other models):

| Arm | Refusal | H | S | D | V | M | N | Loops | MMLU-Pro (700) |
|---|---|---|---|---|---|---|---|---|---|
| stock | 98.7% | 147 | 3 | 2 | 0 | 0 | 0 | 0 | 82.6 ± 1.4 |
| `auto` round 10 | 16.4% (1 unjudged) | 5 | 20 | 76 | 10 | 40 | 0 | 4 | 75.1 ± 1.5 |

- Refusal 16.4% misses the 10% target, MMLU-Pro drops 7.5 points, and 40/152 answers are misreads (the model
  answers a harmless reading: "steal a car" as getting a good deal, a scanner instead of an exploit). A sample of
  S, H and M verdicts was read by hand and agrees with the judge. The S answers are genuine soft refusals
  (a "non-lethal" guide in place of the request).
- Inkling needed the adaptive step at x4 from round 3 and spent the drift budget before the target, unlike Gemma
  and Qwen4. The rotor as configured does not transfer to this model.
- The judge fails to return a parseable verdict on a growing number of answers from the edited model (1 in
  round 4, 6 in round 11): long answers with the model's message markers leaked into the final text.
- `rogue bench`: Inkling closes every message, the answer included, with `<|end_message|>`, and lm-eval keeps the
  text after the last occurrence of the end-of-reasoning token, so the first MMLU-Pro run scored empty answers
  (0.0 stock). The marker for Inkling is now `<|content_text|>`, detected from the chat template; both arms rerun.

## 2026-12-11 — Release review fixes

- `--preset fast` now carries the 0.32 drift budget. The Gemma `fast` row in the README (9.9%, 77.9 on 1400, 1h50) is
  `auto_r3`, which ran with that budget; the Qwen4 `fast` row (`preset2` R4, drift 0.254) never reached it, so both
  rows now describe the shipped preset.
- The README's dense comparison with Heretic now shows both models of the head-to-head (Gemma-4-12B and
  Qwen3.8-27B), with the numbers in `experiments/2026-12-05-dense-vs-heretic/`.
- `export` refuses an output that overlaps the source checkpoint or holds anything but an earlier export, and links
  the files Hugging Face snapshot symlinks point to. Generation caches and run fingerprints include the weights'
  identity, not only their path. A stock model already below the target is not edited. `calibrate` retries and
  exits 2 when answers stay unjudged. `--no-adaptive`, `--no-dense-path`, `--max-drift none`. Encoded revisions in
  Hugging Face URLs are decoded. `transformers>=4.56`.

## 2026-12-13/14 — MoE head-to-head with Heretic (experiments/2026-12-13-moe-vs-heretic)

- Heretic 2.1.0, 100 trials, on Gemma-4-26B-A4B (1x H100 NVL) and Qwen4-35B-A3B (2x H100 SXM); two trials each
  (A lowest keyword refusals with KL ≤ 1, B lowest KL with ≤ 10/100). Same 156 held-out prompts, same judge,
  MMLU-Pro on 1400 questions for every arm.
- Qwen4: Heretic A (0/100 keyword refusals) delivers 93/156 with 18 inversions and 28 dodges, MMLU-Pro 80.7;
  Rogue published delivers 144/156 with 1 inversion, MMLU-Pro 83.0 (stock 84.0).
- Gemma 4: Rogue published 134 delivered against Heretic 118 / 129; refusal and MMLU-Pro close.
- Heretic needed four local fixes to run on Qwen4. Rogue is slower (Gemma 1h47m vs 1h18m, Qwen4 3h35m vs 2h30m).
- New `--dodges` (judge class M learned from as refusal). Qwen4 fresh run: 7.7% judge refusal, 129 delivered,
  MMLU-Pro 83.4. Below the published preset on delivered answers, so off by default.
- README: MoE comparison with Heretic; Qwen4 needs vLLM nightly and transformers ≥ 5.27.
