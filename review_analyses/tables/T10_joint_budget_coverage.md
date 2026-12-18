# Joint choice of budget and minimum coverage on RewardBench 2 (500 splits: 440 pilot, 441 final, 882 test; δ=0.10)

Coverage is prompt-weighted. Pop. = coverage over all 1,763 prompts.

| c_min | α chosen (counts) | Accepted | Accepted test cov | Accepted test mass | Accepted below c_min | Bound above pop. coverage |
|---|---|---|---|---|---|---|
| 0.5 | {'0.05': 500} | 155 | 55.1% | 0.034 | 0 | 0 |
| 0.7 | {'0.1': 499, '0.2': 1} | 50 | 74.6% | 0.083 | 0 | 0 |
| 0.8 | {'0.15': 434, '0.2': 66} | 420 | 91.5% | 0.145 | 0 | 0 |
