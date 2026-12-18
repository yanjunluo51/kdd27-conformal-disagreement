# RewardBench 2, eight-model pool: every quorum level on the test split

Source: rb2_pool_analyses.py, recompute_quorum_purepy.py. Mass is prompt-weighted.

| Threshold | Quorum | Coverage | Mass | Gold accuracy |
|---|---|---|---|---|
| 0.0 | 8-of-8 | 29.6% | 0.000 | 97.8% |
| 0.125 | 7-of-8 | 56.8% | 0.034 | 96.8% |
| 0.25 | 6-of-8 | 75.2% | 0.080 | 93.9% |
| 0.375 | 5-of-8 | 91.6% | 0.141 | 89.5% |
| CRC (α=0.10) | threshold 0.25 | 75.2% | 0.080 | 93.9% |
