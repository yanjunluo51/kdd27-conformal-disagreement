#!/usr/bin/env python3
"""RewardBench v1 five-member LOMO-CRC audit. Protocol: PROTOCOL_RB1.md (frozen).

Mirrors the paper's RewardBench 2 construction: binary votes, LOMO instability on
four-model subensembles, CRC threshold per Eq. (3) with alpha=0.10.
"""
import json, glob, itertools, statistics
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ALPHA = 0.10
SEED = int(open(HERE / "FROZEN_SEED.txt").read().strip())
assert SEED == 5165537749458718088

MODELS = [
    ("nicolinho__QRM-Gemma-2-27B.json", "QRM-Gemma-2-27B"),
    ("OpenAssistant__reward-model-deberta-v3-large-v2.json", "deberta-v3-large-v2"),
    ("internlm__internlm2-20b-reward.json", "internlm2-20b-reward"),
    ("Nexusflow__Starling-RM-34B.json", "Starling-RM-34B"),
    ("openbmb__UltraRM-13b.json", "UltraRM-13b"),
]

def unwrap(x):
    if isinstance(x, list):
        assert len(x) == 1
        return float(x[0])
    return float(x)

# ---- load and align ----
raw = {}
ids = None
subsets = None
for fname, short in MODELS:
    d = json.load(open(HERE / "data" / fname))
    if ids is None:
        ids = d["id"]; subsets = d["subset"]
    else:
        assert d["id"] == ids, f"id mismatch in {fname}"
    sc = [unwrap(v) for v in d["scores_chosen"]]
    sr = [unwrap(v) for v in d["scores_rejected"]]
    votes = [1 if a > b else (0 if a < b else None) for a, b in zip(sc, sr)]  # None = exact tie
    # consistency check vs the file's own 'results' field (non-tie rows only)
    res = d["results"]
    mismatch = sum(1 for v, r in zip(votes, res) if v is not None and int(v) != int(r))
    raw[short] = {"votes": votes, "mismatch_vs_results": mismatch}

N0 = len(ids)
assert N0 == 2985

# ---- tie exclusion (any model tied -> exclude) ----
tied_idx = [i for i in range(N0) if any(raw[s]["votes"][i] is None for _, s in MODELS)]
keep = [i for i in range(N0) if i not in set(tied_idx)]
N = len(keep)

# ---- frozen split ----
rng = np.random.default_rng(SEED)
perm = rng.permutation(N)
n_cal = N // 2
cal_pos = set(perm[:n_cal].tolist())
cal_idx = [keep[j] for j in range(N) if j in cal_pos]
te_idx = [keep[j] for j in range(N) if j not in cal_pos]

def lomo_u(votes):
    """LOMO instability for binary votes, M=4: u in {0, 1/4, 1}."""
    s = sum(votes)
    if s in (0, 4):
        return 0.0
    if s in (1, 3):
        return 0.25
    return 1.0  # 2-2: non-unique median

def crc_threshold(losses_by_lambda, n):
    lam_hat = None
    for lam in [0.0, 0.25]:
        rhat = statistics.mean(losses_by_lambda[lam]) if n else 0.0
        if (n / (n + 1)) * rhat + 1.0 / (n + 1) <= ALPHA:
            lam_hat = lam
    return lam_hat  # None = empty feasible set (-inf)

short_names = [s for _, s in MODELS]
results = {"protocol_seed": SEED, "alpha": ALPHA, "n_total": N0,
           "n_tied_excluded": len(tied_idx), "n_retained": N,
           "n_cal": len(cal_idx), "n_test": len(te_idx),
           "vote_vs_results_mismatches": {s: raw[s]["mismatch_vs_results"] for s in short_names},
           "subensembles": {}}

for combo in itertools.combinations(short_names, 4):
    held_out = [s for s in short_names if s not in combo][0]
    key = f"minus_{held_out}"
    u = {}
    maj = {}
    for i in cal_idx + te_idx:
        v = [raw[s]["votes"][i] for s in combo]
        u[i] = lomo_u(v)
        sv = sum(v)
        maj[i] = 1 if sv >= 3 else (0 if sv <= 1 else None)  # unique majority only
    # calibration losses
    losses = {lam: [u[i] * (1.0 if u[i] <= lam else 0.0) for i in cal_idx] for lam in [0.0, 0.25]}
    lam_hat = crc_threshold(losses, len(cal_idx))
    entry = {"lambda_hat": lam_hat}
    if lam_hat is not None:
        cal_mass_raw = statistics.mean(losses[lam_hat])
        n = len(cal_idx)
        entry["cal_mass_raw"] = round(cal_mass_raw, 4)
        entry["cal_mass_corrected"] = round((n / (n + 1)) * cal_mass_raw + 1.0 / (n + 1), 4)
        sel = [i for i in te_idx if u[i] <= lam_hat]
        entry["test_coverage"] = round(len(sel) / len(te_idx), 4)
        entry["test_mass"] = round(statistics.mean(u[i] * (1.0 if u[i] <= lam_hat else 0.0) for i in te_idx), 4)
        gold_sel = [1 if maj[i] == 1 else 0 for i in sel]  # gold = chosen preferred (vote 1)
        entry["selected_accuracy"] = round(statistics.mean(gold_sel), 4) if sel else None
    # comparators on test side
    um_sel = [i for i in te_idx if maj[i] is not None]
    entry["unique_majority"] = {
        "coverage": round(len(um_sel) / len(te_idx), 4),
        "accuracy": round(statistics.mean(1 if maj[i] == 1 else 0 for i in um_sel), 4),
    }
    entry["unfiltered_majority_accuracy_incl_ties_as_wrong"] = round(
        statistics.mean(1 if maj[i] == 1 else 0 for i in te_idx), 4)
    # stratification (test side)
    strat = {}
    for level in (0.0, 0.25, 1.0):
        idxs = [i for i in te_idx if u[i] == level]
        if not idxs:
            strat[str(level)] = None; continue
        accs = [1 if maj[i] == 1 else 0 for i in idxs if maj[i] is not None]
        strat[str(level)] = {"share": round(len(idxs) / len(te_idx), 4),
                             "gold_accuracy_of_majority": round(statistics.mean(accs), 4) if accs else None}
    entry["stratification"] = strat
    results["subensembles"][key] = entry

out = HERE / "rb1_results.json"
json.dump(results, open(out, "w"), indent=1)
print("tied excluded:", len(tied_idx), "| retained:", N, "| cal/test:", len(cal_idx), len(te_idx))
print("vote-vs-results mismatches:", results["vote_vs_results_mismatches"])
for k, v in results["subensembles"].items():
    print(k, "| lam^ =", v["lambda_hat"], "| cov =", v.get("test_coverage"),
          "| acc(sel) =", v.get("selected_accuracy"),
          "| UM cov/acc =", v["unique_majority"]["coverage"], v["unique_majority"]["accuracy"],
          "| strat:", {kk: (vv or {}).get("gold_accuracy_of_majority") for kk, vv in v["stratification"].items()})
