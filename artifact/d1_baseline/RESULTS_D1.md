# RESULTS D1 — Single-model confidence abstention vs CRC (matched coverage)

Protocol: `PROTOCOL_D1.md` (frozen before any result). Pipeline: `d1_baseline.py`.
Raw numbers: `d1_results.json`. Independent cross-check: `SELFCHECK_D1.txt`.
Zero API calls; deterministic (seed 20260628); 200 splits, 25/25/25, T=2, α=0.10,
4 models {deepseek, gemini, gpt, qwen}.

## Correctness gate (must pass before any baseline number)

Recomputed CRC at T=2 matched **both** `expected_results.json` (within stated
tolerances) **and** `reproduce.run_inductive_scheme` **bit-for-bit**:

| elicitation | coverage | mass | rate |
|---|---|---|---|
| pairwise (consistent-win) | 0.7538 | 0.03725 | 0.046185 |
| absolute | 0.6346 | 0.0221 | 0.025079 |

**GATE: PASS** (exact float equality vs the reference operators; within tolerance
vs the locked expected values).

## Baseline: single model abstains by its own T=2 confidence, at CRC's coverage

Coverage is matched to CRC per split by construction, so it is identical across
all four single models and equal to CRC (pairwise 0.7538, absolute 0.6346). The
informative comparison is **mass** and **rate** (cross-model LOMO disagreement
left in the selected set, measured with all 4 models — the same U as CRC).

### Pairwise (consistent-win)

| selector | coverage | mass | rate |
|---|---|---|---|
| **CRC (reference method)** | 0.7538 | **0.03725** | **0.046185** |
| single-model min | 0.7538 | 0.13180 | 0.175712 |
| single-model mean | 0.7538 | 0.14705 | 0.199597 |
| single-model max | 0.7538 | 0.15940 | 0.218908 |
| single-model post-hoc best (deepseek) | 0.7538 | 0.13180 | 0.175712 |

Per model: deepseek 0.13180/0.175712 · qwen 0.13875/0.187293 · gpt
0.15825/0.216472 · gemini 0.15940/0.218908 (mass/rate).

### Absolute

| selector | coverage | mass | rate |
|---|---|---|---|
| **CRC (reference method)** | 0.6346 | **0.0221** | **0.025079** |
| single-model min | 0.6346 | 0.12705 | 0.207265 |
| single-model mean | 0.6346 | 0.13398 | 0.220097 |
| single-model max | 0.6346 | 0.14775 | 0.238667 |
| single-model post-hoc best (gemini) | 0.6346 | 0.12810 | 0.207265 |

Per model: gpt 0.12705/0.208448 · gemini 0.12810/0.207265 · deepseek
0.13300/0.226009 · qwen 0.14775/0.238667 (mass/rate). Note the post-hoc "best"
is chosen by lowest **rate** (gemini); the lowest-**mass** model is gpt — the two
criteria disagree here, which is itself evidence there is no single dominant
single-model selector.

## Direction (one sentence)

At identical coverage, single-model confidence abstention leaves **~4x** (pairwise:
mean rate 0.1996 vs CRC 0.0462; mass 0.1471 vs 0.0373) to **~9x** (absolute: mean
rate 0.2201 vs CRC 0.0251; mass 0.1340 vs 0.0221) more cross-model disagreement in
the selected set than CRC, and even the **post-hoc best-luck** single model stays
~3.8x (pairwise) / ~8.3x (absolute) worse — confirming, on the data, that a model's
distance from its own decision boundary does **not** track cross-model agreement,
so single-model selective prediction cannot substitute for the cross-model CRC
certificate.

## Honest caveats

- Coverage equality is granted to the baseline by design (it is handed CRC's
  selected count for free); this is the *most favorable* setting for the single
  model, and it still loses on mass/rate by a wide margin.
- "Post-hoc best" is selected after seeing all 200-split results and is not a
  deployable a-priori rule; it is reported only to show the baseline loses even
  under hindsight-optimal model choice.
- Everything is descriptive over 200 seeded partitions, not a tail-probability
  guarantee, consistent with the manuscript's own framing.
