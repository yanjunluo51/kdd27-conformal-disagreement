# CRC versus naive calibration on RewardBench 2 (2,000 fresh prompt splits per n, α=0.10)

(a) = (1-α) quantile of instability; (b) = empirical mass ≤ α without the 1/(n+1) correction. (a) equals unique majority in 11,995 of 12,000 draws.

| n | CRC cov | CRC exceed | (b) cov | (b) exceed | (a) cov | (a) exceed |
|---|---|---|---|---|---|---|
| 25 | 56.9% | 0.0% | 73.6% | 0.5% | 91.4% | 99.8% |
| 50 | 65.1% | 0.0% | 74.5% | 0.1% | 91.5% | 100.0% |
| 100 | 73.8% | 0.0% | 74.9% | 0.0% | 91.5% | 100.0% |
| 200 | 74.9% | 0.0% | 74.9% | 0.0% | 91.5% | 100.0% |
| 400 | 74.9% | 0.0% | 74.9% | 0.0% | 91.5% | 100.0% |
| 881 | 74.9% | 0.0% | 74.9% | 0.0% | 91.5% | 100.0% |
