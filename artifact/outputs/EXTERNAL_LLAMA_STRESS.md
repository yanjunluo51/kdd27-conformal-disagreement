# External LLAMA frozen stress test

No API calls were made. The test uses archived external-model outputs
and the current reference-frozen protocol.

| Scheme | Position inconsistency | Selected disagreement | Panel disagreement | Gap | Fits converged |
|---|---:|---:|---:|---:|---|
| absolute | n/a | 0.162 | 0.191 | 0.029 | True |
| bradley_terry | 0.330 | 0.053 | 0.060 | 0.006 | True |

## Interface entry diagnostics

- First-position selection rate (both orders): 0.663 over 5550 judgments
- Absolute scores: 3 distinct values in [2.0, 8.0], s.d. 2.45

Interpretation: this is a stress test against archived outputs, not a
new theorem and not a live hosted-model repeat. When the entry
diagnostics fail (severe position dependence or score collapse), the
disagreement rates above measure interface noise rather than content
disagreement, and the deployment protocol excludes the instrument
before certification.
