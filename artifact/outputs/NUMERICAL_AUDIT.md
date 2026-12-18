# Numerical reproduction audit

Seed: 20260628. API calls: none.

## Firm-panel frontier

| T | abs coverage | abs mass | abs rate | pair coverage | pair mass | pair rate |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.635 | 0.022 | 0.025 | 0.754 | 0.037 | 0.046 |
| 3 | 0.264 | 0.004 | 0.005 | 0.575 | 0.040 | 0.057 |
| 4 | 0.170 | 0.007 | 0.014 | 0.414 | 0.029 | 0.049 |
| 5 | 0.145 | 0.016 | 0.041 | 0.324 | 0.028 | 0.053 |
| 6 | 0.160 | 0.020 | 0.052 | 0.296 | 0.032 | 0.069 |
| 7 | 0.161 | 0.026 | 0.073 | 0.281 | 0.038 | 0.097 |
| 8 | 0.160 | 0.025 | 0.071 | 0.280 | 0.043 | 0.120 |

## Headline uncertainty and robustness

- Coverage split intervals: absolute (0.16, 0.96); pairwise (0.48, 0.96).
- Realized mass strictly above 0.10: absolute 1/200; primary pairwise 0/200. These seeded-partition frequencies are descriptive, not tail-probability guarantees.
- Pairwise held-out-member disagreement: 0.079 (split interval (0, 0.28)); unfiltered panel 0.246.
- Synthetic validity: absolute 0.827; pairwise 0.960. Reliability: 0.808/0.953.
- Real-adoption AUC: absolute 0.530 (CI (0.41435185185185186, 0.662037037037037)); pairwise 0.604 (CI (0.40740740740740744, 0.7893518518518519)); gap CI (-0.060185185185185175, 0.21180555555555558).
- Primary pairwise method: consistent_win; locked BT sensitivity ridge 0.1.

## Expected-value checks

**PASS: every locked manuscript value matched.**
