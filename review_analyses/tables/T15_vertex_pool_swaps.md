# Pool change: one paper model replaced by one pinned Vertex model (original template, T=2)

Jaccard against the original four-model selection.

| Protocol | Replaced | Added | Coverage | Mean mass | Exceed | Fail closed | Jaccard |
|---|---|---|---|---|---|---|---|
| abs | deepseek | gemini | 66.3% | 0.0259 | 2 | 0 | 0.782 |
| abs | deepseek | qwen3 | 68.3% | 0.0281 | 3 | 0 | 0.796 |
| abs | deepseek | llama33 | 52.9% | 0.0112 | 12 | 0 | 0.722 |
| abs | deepseek | dsv32 | 64.1% | 0.0176 | 3 | 0 | 0.908 |
| abs | gemini | gemini | 79.1% | 0.0377 | 0 | 0 | 0.755 |
| abs | gemini | qwen3 | 79.6% | 0.0251 | 0 | 0 | 0.753 |
| abs | gemini | llama33 | 80.2% | 0.0398 | 0 | 0 | 0.688 |
| abs | gemini | dsv32 | 90.0% | 0.0348 | 0 | 0 | 0.692 |
| abs | gpt | gemini | 58.2% | 0.0147 | 4 | 0 | 0.845 |
| abs | gpt | qwen3 | 59.4% | 0.0149 | 3 | 0 | 0.866 |
| abs | gpt | llama33 | 46.4% | 0.0041 | 5 | 0 | 0.747 |
| abs | gpt | dsv32 | 59.7% | 0.0128 | 2 | 0 | 0.936 |
| abs | qwen | gemini | 68.9% | 0.0290 | 0 | 0 | 0.793 |
| abs | qwen | qwen3 | 67.1% | 0.0323 | 3 | 0 | 0.885 |
| abs | qwen | llama33 | 45.6% | 0.0004 | 0 | 0 | 0.719 |
| abs | qwen | dsv32 | 68.8% | 0.0219 | 4 | 0 | 0.857 |
| pw | deepseek | gemini | 63.1% | 0.0138 | 8 | 3 | 0.759 |
| pw | deepseek | qwen3 | 66.0% | 0.0161 | 6 | 0 | 0.787 |
| pw | deepseek | llama33 | 68.1% | 0.0163 | 11 | 0 | 0.810 |
| pw | deepseek | dsv32 | 69.2% | 0.0389 | 1 | 0 | 0.859 |
| pw | gemini | gemini | 75.7% | 0.0288 | 5 | 3 | 0.770 |
| pw | gemini | qwen3 | 78.7% | 0.0298 | 5 | 0 | 0.779 |
| pw | gemini | llama33 | 82.2% | 0.0340 | 6 | 0 | 0.809 |
| pw | gemini | dsv32 | 71.3% | 0.0377 | 2 | 0 | 0.874 |
| pw | gpt | gemini | 71.3% | 0.0358 | 1 | 3 | 0.875 |
| pw | gpt | qwen3 | 74.7% | 0.0381 | 0 | 0 | 0.886 |
| pw | gpt | llama33 | 76.6% | 0.0377 | 2 | 0 | 0.912 |
| pw | gpt | dsv32 | 63.0% | 0.0163 | 8 | 0 | 0.731 |
| pw | qwen | gemini | 72.0% | 0.0367 | 0 | 3 | 0.879 |
| pw | qwen | qwen3 | 72.6% | 0.0367 | 1 | 0 | 0.919 |
| pw | qwen | llama33 | 77.9% | 0.0386 | 0 | 0 | 0.907 |
| pw | qwen | dsv32 | 63.5% | 0.0159 | 6 | 0 | 0.739 |
| abs | all four | pinned pool | 67.4% | 0.0291 | 3 | 0 | 0.623 |
| pw | all four | pinned pool | 52.7% | 0.0031 | 4 | 3 | 0.646 |
