# External CLAUDE frozen stress test

No API calls were made. The test uses archived external-model outputs
and the current reference-frozen protocol.

| Scheme | Position inconsistency | Selected disagreement | Panel disagreement | Gap | Fits converged |
|---|---:|---:|---:|---:|---|
| absolute | n/a | 0.003 | 0.014 | 0.010 | True |
| bradley_terry | 0.228 | 0.092 | 0.103 | 0.011 | True |

## Interface entry diagnostics

- First-position selection rate (both orders): 0.389 over 5550 judgments
- Absolute scores: 3 distinct values in [1.0, 3.0], s.d. 0.47

Interpretation: this is a stress test against archived outputs, not a
new theorem and not a live hosted-model repeat. When the entry
diagnostics fail (severe position dependence or score collapse), the
disagreement rates above measure interface noise rather than content
disagreement, and the deployment protocol excludes the instrument
before certification.
