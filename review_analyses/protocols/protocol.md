<!-- Redacted copy. Only the cloud project ID and one licensed-source file name were replaced. SHA-256 of the unredacted frozen original: 3c8096acd3d8997d0515fae26b43a86929e02b577a2e22964384b11601fe5c31 -->
# jdnR Q3 / Q2: pinned-version, multi-template, cost-matched acquisition on Vertex AI

Frozen 2026-09-29 before any experimental call. Smoke tests (vertex_*smoke*.log) used one firm only and are not analysed.

## Pool (pinned model IDs, Vertex AI project [GCP project redacted], OpenAI-compatible endpoint)
- google/gemini-2.5-flash, thinking_budget 0 (global)
- qwen/qwen3-235b-a22b-instruct-2507-maas (global)
- meta/llama-3.3-70b-instruct-maas (us-central1)
- deepseek-ai/deepseek-v3.2-maas (global)
Every response stores the returned `model` field and usage tokens.

## Items
The same 75 firms and the same anonymised Chinese descriptions as the paper (firm_panel.csv attributes, same description format).

## Templates (absolute / pairwise share wording within a template)
- T1: original prompts, verbatim (0-10 integer; winner A/B).
- T2: Chinese paraphrase, different role and 1-7 scale.
- T3: English instructions, 0-100 scale.
Fixed rescaling to [0,1]: T1 s/10, T2 (s-1)/6, T3 s/100.

## Calls
1. Absolute, temperature 0: 3 templates x 75 firms x 4 models = 900.
2. Pairwise, temperature 0, all ordered pairs (both presentation orders): 3 x 5,550 x 4 = 66,600.
3. Cost-matched absolute: 14 samples per template at temperature 0.7, 3 templates, 75 x 4 = 12,600 calls (42 per firm-model, versus 41.3 = 12,400/300 for primary pairwise). Score = mean of rescaled samples.
4. Repeat run of T1 at temperature 0 after the first pass finishes: all 300 absolute calls and a seeded 20% sample of T1 ordered pairs per model (seed 20260929).
Parse failures are retried up to 3 times, then recorded as missing (never as a value). Throttling and server errors are retried with backoff and never cached as outcomes.

## Analyses (T=2, alpha=0.10, the paper's 200 seeded 25/25/25 partitions, reference freezing, LOMO, CRC exactly as in reproduce.py)
A1. Per template: CRC coverage, mean mass and exceedances (>0.10) for absolute (300 calls), pairwise consistent-win (12,400 calls per partition), and cost-matched absolute (12,600 calls). Also pooled over templates.
A2. Template sensitivity: per protocol, coverage range across T1-T3 and mean selected-set Jaccard between templates.
A3. Repeat: exact-match rate of repeated T1 outputs per model; selected-set Jaccard between run 1 and run 2 (absolute T1).
A4. Pool change with qualified pinned models: replace each original member with one Vertex member on T1 absolute (and pairwise where both exist); report coverage, mass, Jaccard vs original selection. Full original-to-Vertex pool swap reported as well.
All conditions are reported, favourable or not. No template, model or seed is dropped after seeing results. Missing outputs make a partition's affected items unscorable; such counts are reported.

## Budget
Hard stop at 150 USD estimated from logged usage and Vertex list prices. Expected cost below 15 USD.
