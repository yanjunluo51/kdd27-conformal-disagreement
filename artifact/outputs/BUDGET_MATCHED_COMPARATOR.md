# Sparse-anchor acquisition-budget sweep

This frozen-data experiment extends the sparse-anchor curve below the
manuscript grid. It uses no new API calls.

| Anchors | Calls | x absolute | Coverage | Mass | Held-out-member disagreement | Scorable | Forced items | Zero fits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,800 | 9.3 | 0.319 | 0.006 | 0.120 | 0.460 | 5410 | 7892 |
| 2 | 3,200 | 10.7 | 0.561 | 0.029 | 0.127 | 0.820 | 1885 | 2158 |
| 3 | 3,600 | 12.0 | 0.613 | 0.031 | 0.130 | 0.939 | 672 | 706 |
| 4 | 4,000 | 13.3 | 0.655 | 0.031 | 0.111 | 0.980 | 211 | 214 |
| 6 | 4,800 | 16.0 | 0.662 | 0.028 | 0.108 | 0.997 | 40 | 40 |
| 8 | 5,600 | 18.7 | 0.694 | 0.032 | 0.099 | 1.000 | 8 | 8 |
| 12 | 7,200 | 24.0 | 0.731 | 0.035 | 0.088 | 1.000 | 0 | 0 |
| 16 | 8,800 | 29.3 | 0.755 | 0.039 | 0.085 | 1.000 | 0 | 0 |
| 25 | 12,400 | 41.3 | 0.776 | 0.041 | 0.079 | 1.000 | 0 | 0 |

A target missing every retained comparison for any model is forced to abstain; it remains in the coverage denominator and contributes zero mass. Held-out and full-panel disagreement rates use fully scorable items only.

## Interpretation

The first sparse pairwise setting that matches or exceeds the absolute-elicitation coverage point estimate is 4 anchors (4,000 calls).
The first setting within two percentage points of coverage of the 25-anchor fixed deployment is 25 anchors (12,400 calls).
This is still not budget-matched to absolute scoring; it only shows how far the pairwise budget can be compressed before coverage degrades.
