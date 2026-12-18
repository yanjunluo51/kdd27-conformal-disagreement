# Post-freeze API repeat audit

This bounded audit reruns the same hosted APIs under the firm prompts. Gemini is excluded because the smoke test returned depleted prepayment credits.

- Completed calls: 1755
- Estimated spend from token usage: $0.3836
- Statuses: `{'ok': 1755}`

| Family | groups | repeat all-equal rate | frozen exact-match rate | extra |
|---|---:|---:|---:|---:|
| absolute | 225 | 0.942 | 0.929 | mean score range 0.071 |
| pairwise | 360 | 0.956 | 0.964 | sampled pairs |
