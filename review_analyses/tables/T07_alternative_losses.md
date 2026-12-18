# CRC with alternative disagreement losses on RewardBench 2 (eight models)

On binary votes all three losses rank items by minority size; they differ in what α means.

| Loss @ α | Quorum | Coverage | Accuracy | Own test mass | LOMO test mass |
|---|---|---|---|---|---|
| lomo@0.05 | 7-of-8 | 56.8% | 96.8% | 0.034 | 0.034 |
| pairwise@0.05 | 8-of-8 | 29.6% | 97.8% | 0.000 | 0.000 |
| entropy@0.05 | 8-of-8 | 29.6% | 97.8% | 0.000 | 0.000 |
| lomo@0.1 | 6-of-8 | 75.2% | 93.9% | 0.080 | 0.080 |
| pairwise@0.1 | 7-of-8 | 56.8% | 96.8% | 0.068 | 0.034 |
| entropy@0.1 | 8-of-8 | 29.6% | 97.8% | 0.000 | 0.000 |
| lomo@0.15 | 5-of-8 | 91.6% | 89.5% | 0.141 | 0.141 |
| pairwise@0.15 | 7-of-8 | 56.8% | 96.8% | 0.068 | 0.034 |
| entropy@0.15 | 7-of-8 | 56.8% | 96.8% | 0.148 | 0.034 |
