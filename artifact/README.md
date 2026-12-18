# Reproducibility package

This package reproduces the main quantitative results of the KDD 2027 paper
*Conformal Risk Control for Cross-Model Disagreement in LLM-Based Decisions*
from frozen model outputs. The core reproduction commands make
no network or model-API calls. Optional post-freeze scripts document a
live API repeat audit and require user-supplied provider keys.

## Quick start

Python 3.9 or newer is supported.

```bash
shasum -a 256 -c MANIFEST.sha256
python3 scripts/reproduce.py --quick
python3 scripts/reproduce.py
python3 scripts/extended_experiments.py
python3 scripts/sensitivity_analyses.py
python3 scripts/calibration_feasibility.py
python3 scripts/leakage_risk_simulation.py
python3 scripts/rewardbench2_gold.py \
  --panel eight \
  --derived-input data/rewardbench2_panel8_pairwise_votes.json.gz \
  --output outputs/rewardbench2_panel8_gold.json
python3 scripts/rewardbench2_panel_sensitivity.py
python3 -m pytest -q -p no:cacheprovider
```

`matplotlib` is optional. Without it, all numerical checks still run and only
the reproduced PDF figures are skipped.

The `--quick` command checks the packaged `outputs/results.json` and
`outputs/BT_COMPARISON.json` against the locked expected values in a few
seconds. The full 200-split analysis, including four Bradley--Terry ridge
settings, takes about 8--10 minutes on a recent laptop and prints progress
messages for the long Bradley--Terry stage.

The command writes:

- `outputs/results.json`: machine-readable results, including counts of seeded
  splits whose realized mass strictly exceeds the risk budget;
- `outputs/NUMERICAL_AUDIT.md`: manuscript-oriented comparison;
- `outputs/BT_COMPARISON.md`: consistent-win versus actual Bradley--Terry audit;
- `outputs/figures/`: independently regenerated figures.

The extension command writes:

- `outputs/extended_experiments.json`: machine-readable sparse-anchor,
  split-allocation, reference-only subsampling, sampling-stratum-balanced,
  order-aware, CRC-simulation, prompt/temperature, paired-split,
  test-leakage, and call-matched results;
- `outputs/EXTENDED_EXPERIMENTS.md`: compact tables for auditing those results.

The reference-only audit holds each 25-item calibration and test set fixed
while replacing the corresponding 25-item reference set with deterministic
nested subsets of 15 or 20 items. It reports boundary displacement and
selected-set overlap relative to the full reference set. This is a
within-panel sensitivity diagnostic, not evidence of stability under a shifted
reference population.

Sparse BT diagnostics fail closed: if any model retains no target-to-anchor
comparison, that item is forced to abstain, remains in the coverage denominator,
and contributes zero disagreement mass. The output reports unscorable fits,
forced-abstention items, and the scorable fraction at every anchor count.

The leakage-risk simulation compares the formally covered frozen map with
three batch-refitted diagnostics over six pre-specified exchangeable settings
and 5,000 repetitions per setting. All methods remain below the target in
these benign settings; this locked null result limits the paper's claim to a
sufficient inductive construction rather than asserting that refitting must
fail.

The sensitivity-analysis command reproduces the analyses in the manuscript's
"Additional Risk-Control Analyses" appendix and writes:

- `outputs/sensitivity_analyses.json`: machine-readable alternative-selection,
  selection-conditioned, consensus-operator, ensemble-simulation, and runtime
  results;
- `outputs/SENSITIVITY_ANALYSES.md`: compact tables for auditing those results.

All alternative-score CRC grids are frozen before calibration. LOMO, vote
entropy, and reference-fitted Dawid--Skene enumerate every tier-vote pattern;
score variance uses divisor `M` and a fixed finite candidate grid formed from
every unordered `M`-tuple on the universal mid-rank percentile grid. This grid
contains all variances attainable under the frozen design, but some enumerated
values need not occur for the realized per-model reference scores.
The selection-conditioned fixed sequence likewise uses the pre-specified LOMO
support rather than thresholds observed in the calibration split.

The calibration-feasibility command runs the pre-specified nested-prefix audit
over four even committee sizes, three ordinal tier counts, four calibration
sizes, and two shared-outcome conditions (96 configurations; 1,000 repetitions
each). It uses no gold labels and writes:

- `outputs/calibration_feasibility.json`: complete machine-readable curves;
- `outputs/CALIBRATION_FEASIBILITY.md`: compact configuration table;
- `outputs/figures/calibration_feasibility.pdf`: the manuscript figure.

The script validates its headline cells against
`expected_calibration_feasibility.json` and exits nonzero on a mismatch.

The RewardBench 2 command reproduces the primary eight-model independent
gold-label audit offline from derived votes. All prompts outside the official
`Ties` subset undergo one
globally seeded pseudorandom permutation before pair expansion; CRC is calibrated from one mean
disagreement loss per prompt, not from the three correlated pairs. It recovers
the locked 0.25 threshold, 75.2% pair coverage, and 93.9% held-out gold-label
accuracy. Unique-majority voting reaches 91.6% coverage and 89.5% accuracy;
the best-performing single model selected post hoc reaches 94.8% at full
coverage, which is not a
same-coverage comparison with CRC. The original four-model
sensitivity reduces exactly to unique-majority voting. Run it separately with:

```bash
python3 scripts/rewardbench2_gold.py \
  --panel four \
  --derived-input data/rewardbench2_pairwise_votes.json.gz \
  --output outputs/rewardbench2_gold.json
```

To rebuild the eight-model votes from the public upstream score files instead,
use a disposable directory:

```bash
python3 scripts/rewardbench2_gold.py \
  --panel eight \
  --input-dir /tmp/rewardbench2 \
  --download \
  --output outputs/rewardbench2_panel8_gold.json \
  --derived-output data/rewardbench2_panel8_pairwise_votes.json.gz
```

That optional command downloads eight SHA-256-locked score files from a pinned
RewardBench 2 revision; it does not call a model API.

`rewardbench2_panel_sensitivity.py` enumerates every 4-, 6-, and 8-model
subensemble of the frozen pool (99 subensembles), recalibrates each without gold
labels, and writes `outputs/rewardbench2_panel_sensitivity.json`. Every
subensemble uses the same retained prompt pairs.

The commands exit with a nonzero status if any locked manuscript value differs
from the relevant `expected_*.json` file beyond its declared tolerance.

The firm-level financial attributes derive from licensed CSMAR data and are
withheld from this release. `data/firm_panel.csv` therefore lists only the
pseudonymized identifiers and sampling strata, which every reported analysis
uses. Licensed users can reconstruct the 75-row selection from a compatible
derived pool:

```bash
python3 scripts/prepare_firm_panel.py \
  --pool-csv /path/to/licensed_derived_pool.csv \
  --output /tmp/reconstructed_panel.csv \
  --print-pool-sha256
```

The package does not redistribute the licensed 636-firm source pool. Exact
source-pool moments, industry weights, selection rules, and the author's frozen
derived-pool digest are recorded in `data/sampling_design.json`. Consequently,
checking the panel's proxy values, source-pool membership, or ranking requires
licensed access. With the attributes restored, `python3
scripts/prepare_firm_panel.py --verify-released` checks the rounded proxy values
against the published standardization constants.

Optional post-freeze checks:

```bash
python3 scripts/plan_c_frozen_claude.py --original-root /path/to/original_workspace
python3 scripts/plan_c_validity30.py
python3 scripts/budget_matched_comparator.py
python3 scripts/external_model_stress.py --model claude --original-root /path/to/original_workspace
python3 scripts/external_model_stress.py --model glm --original-root /path/to/original_workspace
python3 scripts/external_model_stress.py --model llama --original-root /path/to/original_workspace
python3 scripts/plan_c_api_smoke.py
python3 scripts/plan_c_api_repeat.py --providers deepseek,gpt,qwen --repeats 3 --pair-count 60 --budget-usd 30
```

The Claude script uses archived outputs from the original private workspace and
does not call APIs. The sparse-anchor acquisition-budget sweep uses only the frozen all-pairs
archive. The external-model stress script can reanalyze archived Claude, GLM, and
Llama outputs if the original private workspace is present. The validity-30
script is offline. The smoke/repeat scripts call hosted APIs and never print key
values. The smoke script makes at most one small call per selected provider but
has no dollar-denominated cap; inspect its provider list before running. The
repeat script must be run with an explicit `--budget-usd` cap. Both read
`~/.reference_frozen_keys` as one `KEY=VALUE` entry per line, using only the
variable names `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, and
`DASHSCOPE_API_KEY`. The repeat guard reserves cost from a frozen price table
with a 2x safety factor; it is a conservative execution bound, not a guarantee
of the provider's final bill, so current prices must be checked before a paid
run. This guard belongs to the current executor. The packaged Plan C summary
and compressed raw archive record an earlier completed run and do not provide
retrospective evidence that its calls were scheduled by this guard.

## Metric-name compatibility note

Several machine-readable result files retain the legacy field names
`certified_flip`, `panel_flip`, or `heldout_flip` for backward compatibility.
In the held-out-member analyses, these fields measure whether the excluded
model's tier disagrees with the strict-majority tier of the retained three
models. In external-model analyses, they analogously compare the external tier
with the frozen ensemble consensus. They do not denote a recomputed ensemble
decision flipping to the opposite tier. Human-readable reports use
*held-out-member disagreement* or *external-model disagreement* instead.

## Package structure

- `data/firm_panel.csv`: pseudonymized firm identifiers and sampling strata
  (financial attributes withheld);
- `data/sampling_design.json`: source-pool moments, industry weights, selection
  rule, and private derived-pool digest for the 636-to-75 sampling design;
- `data/firm_absolute_outputs.json`: 300 frozen absolute scores;
- `data/firm_pairwise_outputs.json`: 22,200 frozen counterbalanced choices;
- `data/synthetic_*`: frozen outputs for the constructed-truth check;
- `data/real_anchor_*`: pseudonymized real-adoption stress-test outputs;
- `data/validity30_*`: pseudonymized 30-firm observed-adoption side-audit
  identifiers, adoption labels, and frozen three-provider outputs (financial
  attributes withheld);
- `data/absolute_prompt_robustness.json`: frozen prompt-sensitivity outputs;
- `data/rewardbench2_pairwise_votes.json.gz`: compact globally prompt-split
  binary votes for the four-model sensitivity;
- `data/rewardbench2_panel8_pairwise_votes.json.gz`: compact globally prompt-split
  binary votes and human gold labels for the primary eight-model audit;
- `data/rewardbench2_split_protocol.json`: the once-frozen independent seed,
  global prompt-permutation rule, freeze time, no-screening commitment, and
  the distinction between the ideal uniform assignment and its seeded PRNG
  implementation;
- `prompts/PROMPTS.md`: verbatim elicitation instructions;
- `MODEL_CARD.md`: provider-facing model identifiers and scope;
- `ENVIRONMENT.md`: exact environment used for the locked rerun;
- `scripts/reproduce.py`: deterministic analysis and figure generation.
- `scripts/prepare_firm_panel.py`: released-panel proxy check and licensed-data
  reconstruction of the frozen 636-to-75 sampling design;
- `scripts/extended_experiments.py`: deterministic robustness analyses;
- `scripts/sensitivity_analyses.py`: deterministic alternative-score,
  selection-conditioned, consensus-operator, and ensemble-size analyses;
- `scripts/calibration_feasibility.py`: label-free finite-sample feasibility
  curves over committee size, tier count, and nested calibration size;
- `scripts/rewardbench2_gold.py`: download/checksum, prompt-level split and
  CRC calibration, gold-label audit, and full-pipeline prompt bootstrap;
- `scripts/rewardbench2_single_on_selected.py`: member accuracy on the CRC and
  unique-majority selected pairs (needs the pinned upstream score files);
- `scripts/rewardbench2_panel_sensitivity.py`: recalibration of 99 fixed-pool
  ensembles: all 70 four-model and 28 six-model subensembles, plus the full
  eight-model RewardBench ensemble;
- `scripts/leakage_risk_simulation.py`: pre-specified exchangeable simulation
  comparing the frozen construction with three batch-refitted diagnostics;
- `scripts/plan_c_frozen_claude.py`: optional out-of-family frozen Claude
  stress test;
- `scripts/budget_matched_comparator.py`: optional sparse-anchor pairwise
  acquisition-budget sweep (the filename is retained for compatibility);
- `scripts/external_model_stress.py`: optional archived external-model stress
  tests for Claude, GLM, and Llama;
- `scripts/plan_c_validity30.py`: optional 30-firm observed-adoption validity
  stress test;
- `scripts/plan_c_api_smoke.py` and `scripts/plan_c_api_repeat.py`: optional
  live API availability and repeatability audit scripts;
- `tests/test_inductive_crc.py`: leakage, consistent-win, and Bradley--Terry
  regression tests;
- `tests/test_sampling_design.py`: published proxy constants, plus a
  released-panel rounding check that is skipped while the attributes are withheld;
- `tests/test_extended_experiments.py`: sparse, reference-only, order-aware,
  split, and CRC simulation regression tests;
- `tests/test_sensitivity_analyses.py`: consensus-operator identity,
  entropy-order equivalence at `T=2,3,6`, exact-binomial conditional test, and
  locked-value regression tests for the appendix analyses;
- `tests/test_calibration_feasibility.py`: exact support equivalence,
  determinism, even-panel enforcement, and locked-design tests;
- `tests/test_rewardbench2_gold.py`: four- and eight-model tie, label-swap,
  fixed-support, globally seeded prompt split, split-provenance,
  prompt-level calibration-unit, and
  upstream-ID anomaly regression tests;
- `tests/test_rewardbench2_panel_sensitivity.py`: exhaustive subensemble-count,
  common-pair, label-blind calibration, and locked-result tests;
- `tests/test_leakage_risk_simulation.py`: deterministic-grid, risk-check, and
  locked null-result tests.

## Leakage-free protocol

Each firm repetition uses disjoint 25/25/25 reference, calibration, and test
sets. The primary pairwise score is the parameter-free fraction of
counterbalanced consistent wins against frozen reference anchors. Reference
firms fix score maps and tier boundaries; calibration firms select the CRC
threshold; test firms are evaluated only after both are frozen. Ridge
Bradley--Terry is a locked sensitivity analysis, not a method selected from
evaluation outcomes. The script asserts split disjointness, and the tests
verify that a test-only perturbation cannot alter calibration tiers or the CRC
threshold. A model--item pair with no position-consistent reference comparison
is unscorable: core and full-anchor analyses raise an error instead of silently
imputing a neutral score. Sparse diagnostics explicitly route the item to
abstention and report the event. An exhaustive regression test verifies that
the core fail-closed branch is never triggered in the 200 reported firm
partitions and that the minimum retained denominator is five.
`extended_experiments.py` also implements the prohibited
joint-refitting comparator and records how often an adversarial test-only
perturbation changes its threshold and selected set. The separate
`leakage_risk_simulation.py` asks a different question: under six benign
exchangeable Gaussian settings, do three batch-refitted diagnostics exhibit
empirical risk inflation? They do not. Consequently, the package treats
reference freezing as a transparent sufficient condition for the inductive
proof and exact test-batch independence of the fitted map and calibrated
threshold, not as a necessary condition for control.

## Scope

The package reproduces the analysis from frozen outputs. Repeating model
elicitation can differ because hosted models and API implementations change.
The original company identifiers are not included. Pseudonymization is one-way
within this package.

See `DATA_STATEMENT.md` for provenance, privacy, and redistribution limits.
Code is released under `LICENSE_CODE`; data and archived outputs remain subject
to `DATA_STATEMENT.md` and any upstream terms.

Large append-only audit records are gzip-compressed in the repository. The
RewardBench script reads its `.json.gz` derived input directly; rerunning the
optional live API repeat script creates an uncompressed
`outputs/plan_c_api_repeat_raw.json` in the local working copy.
