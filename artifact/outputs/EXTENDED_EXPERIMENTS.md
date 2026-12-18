# Extended frozen-data experiments

Seed: 20260628. API calls: none. Repeated-split intervals are descriptive, not population confidence intervals.

## Sparse target-to-anchor comparisons

| Anchors | Calls | x absolute | Coverage | Mass | Held-out-member disagreement | Scorable | Forced items | Zero fits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4000 | 13.3 | 0.655 | 0.031 | 0.111 | 0.980 | 211 | 214 |
| 8 | 5600 | 18.7 | 0.694 | 0.032 | 0.099 | 1.000 | 8 | 8 |
| 12 | 7200 | 24.0 | 0.731 | 0.035 | 0.088 | 1.000 | 0 | 0 |
| 16 | 8800 | 29.3 | 0.755 | 0.039 | 0.085 | 1.000 | 0 | 0 |
| 25 | 12400 | 41.3 | 0.776 | 0.041 | 0.079 | 1.000 | 0 | 0 |

A target missing every retained comparison for any model is forced to abstain; it remains in the coverage denominator and contributes zero mass. Held-out and full-panel disagreement rates use fully scorable items only, with the scorable fraction shown above.

## Split-allocation sensitivity

| R/C/T | Correction | Coverage | Mass | Rate | Empty |
|---|---:|---:|---:|---:|---:|
| 15/30/30 | 0.032 | 0.755 | 0.041 | 0.051 | 0.000 |
| 20/30/25 | 0.032 | 0.785 | 0.045 | 0.056 | 0.000 |
| 25/25/25 | 0.038 | 0.776 | 0.041 | 0.051 | 0.000 |
| 30/25/20 | 0.038 | 0.772 | 0.040 | 0.049 | 0.000 |
| 35/20/20 | 0.048 | 0.745 | 0.033 | 0.040 | 0.000 |

## Sampling-stratum-balanced splits

| Elicitation | Coverage | Mass | Rate | Empty |
|---|---:|---:|---:|---:|
| absolute | 0.689 | 0.030 | 0.034 | 0.000 |
| bradley_terry | 0.765 | 0.041 | 0.052 | 0.000 |

## Reference-only subsampling

Calibration and test items are fixed within each repetition; only a nested subset of the original 25 reference items changes.

| Elicitation | Reference | Coverage | Mass | Rate | Jaccard vs R=25 | Mean boundary shift |
|---|---:|---:|---:|---:|---:|---:|
| absolute | 15 | 0.612 | 0.022 | 0.025 | 0.844 | 0.127 |
| absolute | 20 | 0.579 | 0.020 | 0.023 | 0.872 | 0.083 |
| absolute | 25 | 0.635 | 0.022 | 0.025 | 1.000 | 0.000 |
| consistent_win | 15 | 0.732 | 0.037 | 0.046 | 0.803 | 0.047 |
| consistent_win | 20 | 0.762 | 0.039 | 0.048 | 0.863 | 0.038 |
| consistent_win | 25 | 0.754 | 0.037 | 0.046 | 1.000 | 0.000 |

## Order-aware Bradley--Terry

Coverage=0.759, mass=0.037, rate=0.046, held-out-member disagreement=0.078; all fits converged=True.

| Model | Retention | First-position wins | Position OR |
|---|---:|---:|---:|
| deepseek | 0.755 | 0.621 | 4.685 |
| gemini | 0.866 | 0.517 | 1.247 |
| gpt | 0.732 | 0.382 | 0.242 |
| qwen | 0.875 | 0.493 | 0.922 |

## CRC Monte Carlo

All mean-mass + 3SE checks below alpha: **True** (5000 repetitions/configuration).

## Prompt/temperature robustness

| Contrast | Mean Spearman | Mean top-half Jaccard |
|---|---:|---:|
| All configurations | 0.572 | 0.647 |
| Temperature only | 0.668 | 0.720 |
| Prompt only | 0.555 | 0.632 |

## Paired split contrasts

| Metric | Mean pairwise-absolute | Positive splits |
|---|---:|---:|
| coverage | 0.119 | 0.615 |
| mass | 0.015 | 0.570 |
| rate | 0.021 | 0.580 |

## Test-batch refitting stress

| Scorer | Frozen threshold change | Joint-rank threshold change | Joint-rank selected-set difference |
|---|---:|---:|---:|
| absolute | 0.000 | 0.193 | 0.072 |
| consistent_win | 0.000 | 0.591 | 0.358 |

## Call-matched low-reference stress

| Design | Calls | Coverage | Mass | Rate | Held-out-member disagreement |
|---|---:|---:|---:|---:|---:|
| absolute | 300 | 0.329 | 0.008 | 0.010 | 0.266 |
| pairwise_hash_orientation | 296 | 0.674 | 0.034 | 0.040 | 0.135 |
| pairwise_complement_orientation | 296 | 0.688 | 0.036 | 0.044 | 0.133 |
