# Single-Model Confidence Abstention Baseline (paper Table: firm-panel baselines; Appendix: alternative abstention scores)

Matched-coverage comparison between CRC selection and per-model confidence
abstention (retain items farthest from the model's own frozen decision
boundary, matching CRC's selected count split by split; ties broken by item
identifier). The protocol (PROTOCOL_D1.md) was frozen before any baseline
result was computed.

## Contents
- PROTOCOL_D1.md   frozen pre-specification (rule, tie policy, outputs)
- d1_baseline.py   one-command rerun; imports the artifact's own reproduce.py
                   operators, re-derives the CRC gate bit-exactly, then computes
                   the baseline (no LLM calls; deterministic)
- d1_results.json  archived outputs (all baseline numbers in the paper derive
                   from this file)
- RESULTS_D1.md    tables and interpretation

## Reproduce
From this directory: `python3 d1_baseline.py` (requires numpy; reads only
../data/ and ../expected_results.json). The script aborts unless the CRC
reproduction gate matches the archived expectations bit-for-bit.
