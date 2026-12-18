# PROTOCOL D1 — Single-model confidence abstention baseline (matched coverage)

**Status: written BEFORE any result is computed. This file is frozen; the
baseline is judged against it, results are reported regardless of direction.**

Timestamp discipline: this protocol file exists on disk before `d1_results.json`,
`d1_baseline.py`, and `RESULTS_D1.md` are created. The filesystem mtimes are the
evidence.

Zero API calls. Only frozen archived outputs under `anonymous_artifact/data/`.
Fully deterministic (seed 20260628, inherited unchanged from the reference
pipeline `scripts/reproduce.py`).

---

## 0. Purpose

The manuscript's CRC layer selects (certifies) a subset of firms whose
cross-model tier assignment is stable, and reports on the selected subset:

- `coverage` = fraction of test firms selected,
- `mass` = sum of leave-one-model-out (LOMO) instability over selected firms
  divided by the test-set size,
- `rate` = mean LOMO instability among selected firms.

Canonical CRC numbers to be reproduced first (T=2, 200 splits, 25/25/25):

| elicitation | coverage | mass    | rate     |
|-------------|----------|---------|----------|
| pairwise (consistent-win) | 0.7538 | 0.03725 | 0.046185 |
| absolute                  | 0.6346 | 0.0221  | 0.025079 |

(Reference: `expected_results.json`, keys `frontier.{pairwise,absolute}.0.*`.)

Two review panels asked for a **single-model selective-prediction** comparator.
This protocol defines that comparator: a deployer who owns exactly one scorer
`m` and abstains by that model's own confidence. The question: can one model's
self-confidence suppress *cross-model* disagreement as well as CRC does, at the
same coverage?

Expectation (NOT to be fitted to): single-model confidence measures the model's
distance from its own decision boundary, not agreement across models, so it
should leave more cross-model disagreement in the selected set (higher
mass/rate) than CRC. **The result is reported as computed, whatever direction.**

---

## 1. Frozen inheritance from `scripts/reproduce.py` (no re-invention)

The baseline reuses, unchanged, the reference implementation's exact operators.
`d1_baseline.py` imports them from `anonymous_artifact/scripts/reproduce.py`:

- Split generation: `three_way_split(FIRMS, repetition)` — seed `20260628 +
  repetition`, reference = first ⌊75/3⌋=25, calibration = next 25, test = last 25.
- Per-split scoring: `_score_inductive_split(scheme, reference, calibration,
  test)` for `scheme ∈ {"absolute", "consistent_win"}`. This produces, per model,
  the frozen `reference`/`calibration`/`test` score maps.
    - `absolute`: score `z_m(i) = ABS["{m}|{i}"]` (raw 0–10).
    - `consistent_win`: score `z_m(i)` = fraction of position-consistent wins of
      firm `i` against the 25 frozen reference anchors.
- Tier boundary: `tier_boundaries(reference_score_map_m, tiers=2)` → a 1-tuple
  `(b_m,)`. `b_m` is the single frozen T=2 decision boundary for model `m` on
  this split (learned from the reference set only).
- Tier maps: `_tier_maps_from_reference(score_sets, items_name, tiers=2)`.
- LOMO instability: `instability_from_tiers(tier_maps, items, models=all 4)`.
- CRC threshold: `crc_threshold(calibration_instability, candidates=
  lomo_instability_support(4, 2))`, α = 0.10.
- CRC evaluation: `evaluate_threshold(test_instability, threshold)`.

Nothing above is re-derived by hand; the baseline only *adds a different
selection rule* on top of the identical frozen objects.

---

## 2. CRC reference recomputation (correctness gate) — MUST pass first

For each of the 200 splits and each elicitation:
1. Build reference/calibration/test score maps via `_score_inductive_split`.
2. Build T=2 calibration and test tier maps; compute calibration and test LOMO
   instability over all 4 models.
3. `threshold = crc_threshold(calibration_instability, candidates=
   lomo_instability_support(4,2))`.
4. `crc_selected(split) = { i in test : U_test(i) <= threshold }`, or `∅` if
   `threshold is None`.
5. Per-split CRC metrics via `evaluate_threshold` (coverage = |selected|/25,
   mass = Σ_selected U / 25, rate = mean_selected U, 0 if empty).

Aggregate = arithmetic mean of the per-split metric over the 200 splits (this is
exactly `_summarize_metric_rows` / `run_inductive_scheme` behavior).

**GATE:** the aggregated CRC coverage/mass/rate at T=2 must equal the
`expected_results.json` values within their stated tolerances
(coverage/mass tol 1e-5, rate tol 1e-6) for BOTH elicitations. If any check
fails, STOP and report the discrepancy; the baseline is not computed. Because
the baseline reuses the identical reference operators, this gate is expected to
pass to full float precision.

Also recorded per split for the baseline: `k(split) = |crc_selected(split)|`
(the matched count) and the per-split test LOMO instability map `U_test`.

---

## 3. Baseline definition — single-model confidence abstention

For a single model `m`, a split, and T=2:

- **Confidence** of test firm `i`:
  `confidence_m(i) = | z_m(i) − b_m |`,
  where `z_m(i)` is model `m`'s test score on this split (§1 scheme) and `b_m`
  is model `m`'s single frozen T=2 reference decision boundary
  (`tier_boundaries(reference_score_map_m, 2)[0]`). Both `z` and `b` are
  reference-frozen products of this split. Confidence = distance from the model's
  own tier cutoff; larger = more confident about which tier firm `i` is in.

- **Matched-coverage retention.** Let `k = k(split)` be the CRC selected count
  for the SAME split, same elicitation, T=2 (§2). Retain the `k` test firms with
  the highest confidence. Ordering key for retention:
  `sort test firms by (−confidence_m(i), item_id_ascending)`, take the first `k`.
  Ties in confidence are broken by **firm id ascending** (item_ids are
  zero-padded `F###`, so ascending string order = ascending numeric id). If
  `k = 0` (CRC empty certificate on that split), the retained set is empty.

  By construction the baseline's per-split coverage `= k/25` equals CRC's
  per-split coverage exactly (matched coverage). Coverage is therefore identical
  to CRC by design; the informative comparison is mass and rate.

- **Quality of the retained set** is measured with the SAME 4-model LOMO
  instability `U_test` that CRC uses (all 4 models, T=2 reference-frozen tier
  maps — identical object as §2, NOT a single-model quantity):
  - `mass_m(split)   = ( Σ_{i in retained_m} U_test(i) ) / |test|`  (|test| = 25)
  - `rate_m(split)   = mean_{i in retained_m} U_test(i)`, or `0.0` if retained is
    empty (matches `evaluate_threshold`'s `st.mean(certified) if certified else
    0.0`).
  - `coverage_m(split) = |retained_m| / |test| = k/25`.

Run this for BOTH elicitations (`consistent_win` and `absolute`) and all 4
models `m ∈ {deepseek, gemini, gpt, qwen}`.

---

## 4. Aggregation and summary

Per model `m` and elicitation: mean over the 200 splits of `coverage_m`,
`mass_m`, `rate_m` (arithmetic mean, matching the CRC aggregation in §2).

Per elicitation, summarize across the 4 single models:
- `min`, `max`, `mean` of the per-model mean coverage / mass / rate (the min/max
  are taken independently per metric, i.e. min over models of mean-mass, etc.).
- `post_hoc_best_single_model`: the model with the **lowest per-model mean
  rate**. Reported with its coverage/mass/rate and **explicitly flagged as
  chosen post hoc** (selected after seeing the results; not an a-priori
  deployable rule). If several models tie on mean rate, the tie is broken by
  lowest mean mass, then by model name ascending.

Side-by-side table per elicitation: CRC vs single-model {min, max, mean,
post-hoc-best} for coverage / mass / rate.

---

## 5. Edge cases (fixed in advance)

- **Empty CRC certificate on a split** (`threshold is None`, `k = 0`): CRC and
  baseline both select 0 firms on that split → per-split coverage = mass = rate =
  0 for both. Handled identically, so the matched comparison stays valid.
- **Confidence ties** at the k-th position: broken deterministically by firm id
  ascending (§3). No randomness.
- **Firm id ordering**: `item_id` strings are zero-padded `F###`; lexicographic
  ascending equals numeric ascending.
- No abstention-threshold tuning of the single model is performed: the number
  retained is dictated entirely by CRC's matched count, so the single-model
  method is given CRC's coverage for free (a favorable setting for the baseline).

---

## 6. Outputs

- `d1_results.json` — CRC gate values (recomputed vs expected), per-model and
  summarized single-model baseline for both elicitations, and the CRC-vs-baseline
  comparison.
- `d1_baseline.py` — one-command rerun from the raw archived JSON/CSV.
- `RESULTS_D1.md` — data tables + two honest sentences of interpretation
  including the direction vs CRC and any surprise.
- `SELFCHECK_D1.txt` — independent-reimplementation cross-check of 3 splits × 1
  model (retained set + mass recomputed without importing `reproduce.py`).

## 7. Red lines

- No file in `anonymous_artifact/` is modified. No paper file is touched.
- This protocol precedes all results (mtime evidence).
- Results are reported exactly as computed, in whatever direction they fall.
