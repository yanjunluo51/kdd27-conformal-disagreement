#!/usr/bin/env bash
# Reproduce every reported analysis from frozen outputs. No model or API calls.
# Usage: PYTHON=python3 ./run_all.sh
set -euo pipefail
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"

step() { echo; echo "== $*"; }

cd "$ROOT/artifact"
step "manifest";                   shasum -a 256 -c MANIFEST.sha256 --quiet
step "main firm-panel analyses";   "$PY" scripts/reproduce.py
step "extended experiments";       "$PY" scripts/extended_experiments.py
step "sensitivity analyses";       "$PY" scripts/sensitivity_analyses.py
step "calibration feasibility";    "$PY" scripts/calibration_feasibility.py
step "leakage-risk simulation";    "$PY" scripts/leakage_risk_simulation.py
step "RewardBench 2, eight models"
"$PY" scripts/rewardbench2_gold.py --panel eight \
  --derived-input data/rewardbench2_panel8_pairwise_votes.json.gz \
  --output outputs/rewardbench2_panel8_gold.json
step "RewardBench 2, four models"
"$PY" scripts/rewardbench2_gold.py --panel four \
  --derived-input data/rewardbench2_pairwise_votes.json.gz \
  --output outputs/rewardbench2_gold.json
step "RewardBench 2 subensembles"; "$PY" scripts/rewardbench2_panel_sensitivity.py
for s in consensus_sensitivity exp_flip_baseline hybrid_rb oddm rb_flip subgroup; do
  step "$s";                       "$PY" "scripts/$s.py"
done
step "single-model confidence baseline"; (cd d1_baseline && "$PY" d1_baseline.py)
step "unit and regression tests";  "$PY" -m pytest -q -p no:cacheprovider tests rb1_audit

cd "$ROOT/review_analyses"
step "review-period manifest";     shasum -a 256 -c MANIFEST.sha256 --quiet
cd scripts
for s in rb2_pool_analyses recompute_quorum_purepy recompute_ltt_purepy rb2_naive_sweep \
         firm_naive rb2_alt_losses identity magnitude tie_share rb2_swap_joint \
         firm_newref_multi firm_ref_pool analyze analyze_versions token_cost \
         verify_new_numbers unanimity_coverage; do
  step "$s";                       "$PY" "$s.py"
done
step "tables and figures";         "$PY" make_tables.py && "$PY" make_figures.py
echo; echo "All steps finished."
