# RewardBench v1 Cross-Version Audit (paper Appendix: "RewardBench v1 Cross-Version Audit")

Pre-specified replication audit of the LOMO-CRC layer on the original RewardBench
core evaluation set, using the five pool members with public per-prompt scores.
The protocol (PROTOCOL_RB1.md) and the 64-bit split seed (FROZEN_SEED.txt) were
frozen before any outcome aggregation.

## Contents
- PROTOCOL_RB1.md       frozen pre-specification (design, exclusions, split, outputs)
- FROZEN_SEED.txt       64-bit split seed, generated before the protocol was run
- rb1_pipeline.py       analysis script (deterministic; no model calls)
- rb1_results.json      archived outputs (all numbers in the paper's rb1 appendix derive from this file)
- rb1_derived_votes.csv derived per-example votes (id, subset, one column per model;
                        1 = prefers chosen, 0 = prefers rejected, T = exact score tie)
- SOURCE_SHA256.txt     SHA-256 digests of the five upstream score files (not redistributed)
- test_rb1_pipeline.py  pytest suite: LOMO truth table, CRC edge cases, and a full
                        regression that re-derives every number in rb1_results.json
                        from rb1_derived_votes.csv with an independent implementation
                        (runs without the upstream files; `python3 -m pytest`)

## Reproduce from upstream files
1. Download the five files from
   https://huggingface.co/datasets/allenai/reward-bench-results
   (eval-set-scores/{org}/{model}.json) into rb1_audit/data/ using the
   local filenames listed in SOURCE_SHA256.txt.
2. Verify: `shasum -a 256 -c` against SOURCE_SHA256.txt (paths relative to data/).
3. Run: `python3 rb1_pipeline.py` (requires numpy). The output must equal
   rb1_results.json byte-for-byte.

## Lightweight check without the upstream files
rb1_derived_votes.csv contains the per-example votes derived from the upstream
scores; the LOMO/CRC computation in rb1_pipeline.py can be re-implemented
directly from this file (exclude rows containing T, apply the frozen seed split,
and follow PROTOCOL_RB1.md).
