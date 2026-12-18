<!-- Redacted copy. Only the cloud project ID and one licensed-source file name were replaced. SHA-256 of the unredacted frozen original: 662bda30ae732cb234af8789d5b605502e89db157e14e4d22ea8d4855808146a -->
# Addendum: model-version change (jdnR Q3 "repeated model versions"), frozen 2026-09-30 before any call

Motivation: the coverage audit found Q3 only partly answered (same-version reruns only). Available successor versions on Vertex AI:
- meta/llama-3.3-70b-instruct-maas -> meta/llama-4-maverick-17b-128e-instruct-maas (us-east5)
- qwen/qwen3-235b-a22b-instruct-2507-maas -> qwen/qwen3-next-80b-a3b-instruct-maas (global)
(gemini-2.0-flash-001 not available; deepseek-v3.1-maas returns internal errors.)
Calls: template T1 only, temperature 0, absolute 75 firms and all 5,550 ordered pairs per new version (11,250 calls). Same prompts, parsing and retry rules as collect.py.
Analysis (T=2, alpha=0.10, the paper's 200 partitions, refreeze and recalibrate): pinned pool P = {gemini, qwen3, llama33, dsv32} at T1. Replace llama33 by llama4, and qwen3 by qwen3next, one at a time. Report coverage, mean mass, exceedances, fail-closed count and mean selected-set Jaccard against P, for absolute and pairwise. Report every result.
