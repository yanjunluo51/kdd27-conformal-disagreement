# Selection-conditioned learn-then-test on RewardBench 2 (δ=0.10)

Prompt-level fixed-sequence test with a Hoeffding-Bentkus p-value; 500 random prompt re-splits.

| Target rate | Threshold | Coverage | Selected-set rate | Accuracy |
|---|---|---|---|---|
| 0.05 | 0.0 | 29.6% | 0.000 | 97.8% |
| 0.075 | 0.0 | 29.6% | 0.000 | 97.8% |
| 0.1 | 0.125 | 56.8% | 0.060 | 96.8% |
| re-splits: LTT rate > 0.10 |  | 55.5% | 0.000 |  |
| re-splits: mass rule rate > 0.10 |  | 74.8% | 1.000 |  |
