# Pinned-version acquisition on Vertex AI: protocols and templates (200 partitions, T=2, α=0.10)

Pairwise uses 12,400 calls per partition; call-matched absolute averages 14 samples per template at temperature 0.7 (12,600 calls). Token ratio pairwise/matched: T1 1.102, T2 1.107, T3 1.144. Fail closed = consistent-win score undefined (paper Section 3.1), counted as zero coverage.

| Cell | Coverage | Mean mass | Exceed | Fail closed | Coverage over scorable |
|---|---|---|---|---|---|
| T1|abs | 67.4% | 0.0291 | 3 | 0 | 67.4% |
| T1|pw | 52.7% | 0.0031 | 4 | 3 | 53.5% |
| T2|abs | 43.9% | 0.0111 | 3 | 0 | 43.9% |
| T2|pw | 67.5% | 0.0244 | 9 | 0 | 67.5% |
| T3|abs | 41.8% | 0.0184 | 2 | 0 | 41.8% |
| T3|pw | 56.6% | 0.0151 | 10 | 1 | 56.8% |
| matched|abs | 43.3% | 0.0063 | 4 | 0 | 43.3% |
| orig|abs | 63.5% | 0.0221 | 1 | 0 | 63.5% |
| orig|pw | 75.4% | 0.0372 | 0 | 0 | 75.4% |
