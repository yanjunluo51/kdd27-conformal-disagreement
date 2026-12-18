# Model-version changes and pinned reruns (original template)

Version change: one member of the pinned pool replaced by a newer release of the same provider; refrozen and recalibrated.

| Item | Coverage before → after | Mean mass after | Exceed after | Jaccard |
|---|---|---|---|---|
| abs: llama33 → llama4 | 67.4% → 77.6% | 0.0364 | 0 | 0.765 |
| abs: qwen3 → qwen3next | 67.4% → 47.7% | 0.0111 | 12 | 0.679 |
| pw: llama33 → llama4 | 52.7% → 55.7% | 0.0102 | 5 | 0.933 |
| pw: qwen3 → qwen3next | 52.7% → 49.7% | 0.0025 | 3 | 0.915 |
| rerun exact match, pairwise gemini |  |  |  | 95.9% |
| rerun exact match, pairwise qwen3 |  |  |  | 98.6% |
| rerun exact match, pairwise llama33 |  |  |  | 98.5% |
| rerun exact match, pairwise dsv32 |  |  |  | 94.3% |
| rerun exact match, absolute gemini |  |  |  | 84.0% |
| rerun exact match, absolute qwen3 |  |  |  | 90.7% |
| rerun exact match, absolute llama33 |  |  |  | 98.7% |
| rerun exact match, absolute dsv32 |  |  |  | 65.3% |
| rerun selection Jaccard (absolute) |  |  |  | 0.833 |
