# Pairwise scoring comparison

Both schemes use identical reference/calibration/test splits and the same inductive CRC evaluation.

| Method | T=2 coverage | Mass | Rate | Held-out-member disagreement |
|---|---:|---:|---:|---:|
| A: consistent-win | 0.7538 | 0.0372 | 0.0462 | 0.0787 |
| B: ridge Bradley--Terry | 0.7760 | 0.0413 | 0.0509 | 0.0790 |

Locked BT sensitivity ridge: `0.1`. Primary method: `consistent_win`. The method role is fixed without inspecting evaluation outcomes.

## Ridge sensitivity

| Ridge | T=2 coverage | Mass | All fits converged |
|---:|---:|---:|:---:|
| 0.0001 | 0.7644 | 0.0401 | False |
| 0.001 | 0.7676 | 0.0407 | False |
| 0.01 | 0.7706 | 0.0407 | False |
| 0.1 | 0.7760 | 0.0413 | True |

## Analysis roles

- primary: **counterbalanced_consistent_win_fraction**
- sensitivity: **ridge_bradley_terry_gamma_0.1**
- selection_uses_evaluation_outcomes: **False**
