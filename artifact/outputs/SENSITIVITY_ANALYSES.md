# Sensitivity analyses

Deterministic recomputation over frozen outputs; seed 20260628; no API calls.

## 1. Alternative selection scores (firm panel)

All scores are compared under the SAME selected LOMO-disagreement mass budget (alpha = 0.10). Candidate grids are frozen before calibration: LOMO, vote entropy, and Dawid--Skene enumerate every tier-vote pattern. Score variance uses divisor M and a fixed finite candidate grid formed from every unordered M-tuple on the universal frozen reference-percentile grid; some values need not occur for the realized per-model references.

### pairwise

| T | Score | Coverage | Mass | Rate | Held-out-member disagreement (T=2 only) |
|---:|---|---:|---:|---:|---:|
| 2 | lomo | 0.776 | 0.041 | 0.051 | 0.079 |
| 2 | score_variance | 0.800 | 0.048 | 0.060 | 0.164 |
| 2 | vote_entropy | 0.776 | 0.041 | 0.051 | 0.079 |
| 2 | dawid_skene | 0.801 | 0.048 | 0.059 | 0.161 |
| 3 | lomo | 0.571 | 0.040 | 0.060 |  |
| 3 | score_variance | 0.645 | 0.061 | 0.094 |  |
| 3 | vote_entropy | 0.571 | 0.040 | 0.060 |  |
| 3 | dawid_skene | 0.632 | 0.060 | 0.093 |  |
| 6 | lomo | 0.324 | 0.039 | 0.083 |  |
| 6 | score_variance | 0.410 | 0.066 | 0.159 |  |
| 6 | vote_entropy | 0.324 | 0.039 | 0.083 |  |
| 6 | dawid_skene | 0.384 | 0.064 | 0.162 |  |

### absolute

| T | Score | Coverage | Mass | Rate | Held-out-member disagreement (T=2 only) |
|---:|---|---:|---:|---:|---:|
| 2 | lomo | 0.635 | 0.022 | 0.025 | 0.119 |
| 2 | score_variance | 0.689 | 0.057 | 0.089 | 0.179 |
| 2 | vote_entropy | 0.635 | 0.022 | 0.025 | 0.119 |
| 2 | dawid_skene | 0.710 | 0.041 | 0.052 | 0.162 |
| 3 | lomo | 0.264 | 0.004 | 0.005 |  |
| 3 | score_variance | 0.385 | 0.060 | 0.167 |  |
| 3 | vote_entropy | 0.264 | 0.004 | 0.005 |  |
| 3 | dawid_skene | 0.329 | 0.034 | 0.086 |  |
| 6 | lomo | 0.160 | 0.020 | 0.052 |  |
| 6 | score_variance | 0.279 | 0.061 | 0.218 |  |
| 6 | vote_entropy | 0.160 | 0.020 | 0.052 |  |
| 6 | dawid_skene | 0.274 | 0.056 | 0.197 |  |

Entropy-vs-LOMO selected sets identical at T=2,3,6 in 100%, 100%, 100% of pairwise splits and 100%, 100%, 100% of absolute-score splits, respectively.

## 2. Selection-conditioned risk control

| Task | Variant | Mean coverage | Mean conditional rate | Infeasible | lambda >= 0.25 |
|---|---|---:|---:|---:|---:|
| firm pairwise T=2 | deterministic | 0.611 | 0.000 | 0.000 | 0.000 |
| firm pairwise T=2 | ltt | 0.708 | 0.030 | 0.000 | 0.460 |
| firm absolute T=2 | deterministic | 0.546 | 0.000 | 0.000 | 0.000 |
| firm absolute T=2 | ltt | 0.582 | 0.013 | 0.045 | 0.145 |

## 3. Consensus operator

Mode consensus (round-median fallback) identical to round-median consensus on every split and tier count: {'absolute': True, 'pairwise': True}

## 4. Ensemble-size Monte Carlo

| M | Shared-error prob. | Coverage | Mass | Distinct calibration levels | Controlled |
|---:|---:|---:|---:|---:|---|
| 4 | 0.0 | 0.742 | 0.0314 | 2.94 | True |
| 4 | 0.3 | 0.790 | 0.0348 | 2.94 | True |
| 4 | 0.6 | 0.904 | 0.0388 | 2.78 | True |
| 4 | 0.9 | 0.994 | 0.0181 | 1.99 | True |
| 6 | 0.0 | 0.772 | 0.0435 | 3.88 | True |
| 6 | 0.3 | 0.806 | 0.0448 | 3.83 | True |
| 6 | 0.6 | 0.914 | 0.0471 | 3.47 | True |
| 6 | 0.9 | 0.999 | 0.0206 | 2.17 | True |
| 8 | 0.0 | 0.774 | 0.0487 | 4.75 | True |
| 8 | 0.3 | 0.811 | 0.0494 | 4.63 | True |
| 8 | 0.6 | 0.922 | 0.0520 | 4.05 | True |
| 8 | 0.9 | 1.000 | 0.0209 | 2.45 | True |
| 12 | 0.0 | 0.788 | 0.0568 | 6.23 | True |
| 12 | 0.3 | 0.818 | 0.0561 | 6.12 | True |
| 12 | 0.6 | 0.932 | 0.0582 | 5.18 | True |
| 12 | 0.9 | 1.000 | 0.0210 | 2.79 | True |

## 5. Runtime accounting

- Median BT reference fit (4 models): 0.07s
- Median BT target scoring (50 items, 4 models): 0.02s
- Median risk-control layer (all T): 0.015s
- Median Dawid--Skene reference fit: 0.001s
- Peak resident memory: 27 MB

## Integrity checks

- LOMO selection reproduces the locked pipeline exactly: {'absolute': True, 'pairwise': True}
- Simulation mass control (3 s.e.): True
