# Post-freeze frozen Claude stress test

API calls: none. Seed: 20260628. Splits: 200.

Claude outputs are remapped from raw firm codes to anonymous IDs by row order after financial-attribute consistency checks.

Claude pairwise position inconsistency: 0.228.

| Protocol | certified coverage | strict certified coverage | Claude disagreement on certified | Claude disagreement on full strict panel | panel-minus-certified gap | all fits converged |
|---|---:|---:|---:|---:|---:|---:|
| Absolute | 0.635 | 0.635 | 0.003 | 0.014 | 0.010 | True |
| Ridge BT pairwise | 0.776 | 0.776 | 0.092 | 0.103 | 0.011 | True |

Interpretation: this is an out-of-family frozen-output stress test. It checks whether tiers certified by the four-model ensemble are less likely to disagree with Claude than the uncertified/full strict panel. It does not extend the conformal guarantee to an unseen provider.
