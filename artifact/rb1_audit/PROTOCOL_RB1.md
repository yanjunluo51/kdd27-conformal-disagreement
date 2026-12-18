# RewardBench v1 Five-Member Audit — Pre-Specified Protocol (FROZEN)

Frozen: 2026-07-17, BEFORE any accuracy or outcome aggregation was computed.
Frozen seed: 5165537749458718088 (generated with secrets.randbits(63) and written
to FROZEN_SEED.txt before this file; no alternative seeds were generated or screened).

## Purpose
Second public-benchmark audit of the same LOMO–CRC layer, mirroring the paper's
RewardBench 2 protocol (§4.1/Appendix C) on the ORIGINAL RewardBench (v1) core
evaluation set, using only pre-existing public per-prompt scores (zero model calls).

## Data (already downloaded, schema inspected, NO outcome fields aggregated)
- Source: HF dataset allenai/reward-bench-results, eval-set-scores/{org}/{model}.json
- Five pool members: the subset of the paper's frozen eight-model pool with public
  v1 per-prompt scores. Availability-determined, fixed before any outcome inspection:
  1. nicolinho/QRM-Gemma-2-27B
  2. OpenAssistant/reward-model-deberta-v3-large-v2
  3. internlm/internlm2-20b-reward
  4. Nexusflow/Starling-RM-34B (results file lists berkeley-nest/Starling-RM-34B)
  5. openbmb/UltraRM-13b
  The other three pool members (allenai/Llama-3.1-Tulu-3-8B-RM, Qwen/WorldPM-72B,
  Skywork/Skywork-Reward-V2-Llama-3.1-8B) have no public v1 per-prompt scores and are
  excluded for data availability only.
- 2,985 examples, identical id ordering across the five files (verified).
- Scores stored as floats or singleton lists; singleton lists are unwrapped.

## Design (mirrors the paper's v2 audit; deviations noted)
- Unit: one v1 example = one chosen-vs-rejected pair (v1 has one pair per prompt,
  so prompt-level and pair-level units coincide; simpler than v2's up-to-3 pairs).
- Vote: model prefers chosen iff score_chosen > score_rejected.
- Exact-tie exclusion: examples with score_chosen == score_rejected under AT LEAST ONE
  of the five models are excluded before calibration (mirrors v2 rule; counts reported).
- Ensembles: all C(5,4) = 5 four-model subensembles (even M per §3.2). The five-model
  ensemble is NOT used (odd M lies outside the paper's reported construction).
- LOMO instability on binary tiers: attainable support {0, 1/4, 1}; candidate grid
  Λ = {0, 1/4} (û=1 = non-unique median → always abstain).
- Loss: ℓ_λ(i) = û(i)·1[û(i) ≤ λ]. CRC threshold per Eq. (3):
  λ̂ = max{λ ∈ Λ : (n/(n+1))·R̂_n(λ) + 1/(n+1) ≤ α}, α = 0.10; empty set → −∞.
- Split: retained examples sorted by file order (id order), one global permutation
  from the frozen seed (numpy default_rng(seed).permutation), first half calibration
  (floor(N/2)) and the rest test. Assignment uses positions only, never subsets,
  scores, or outcomes.
- Reported per subensemble: λ̂, calibration mass (raw and corrected), test coverage,
  test mass, selected-pair gold accuracy (majority vote == chosen among selected),
  unfiltered accuracy, unique-majority-voting comparison (coverage & accuracy),
  and the stratification table û ∈ {0, 1/4, 1} × share × gold accuracy (test side).
- Scope statement for the paper: finite-panel randomization only (Corollary 1);
  descriptive; no population inference; v1 prompts originate from public corpora
  (AlpacaEval, MT-Bench, LLMBar, XSTest, refusals, HEP, math-prm), a corpus distinct
  from the v2 human-written prompts, though formal prompt-disjointness across
  versions is not certified by us.

## Honesty commitments
- Results enter the paper regardless of direction (favorable or not).
- The 'results' field in the JSONs (per-example correctness) is used only inside the
  pipeline consistency check (vote == results), never for design choices.
- Any deviation from this protocol will be recorded in this file with a timestamp.
