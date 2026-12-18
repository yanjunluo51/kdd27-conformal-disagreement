#!/usr/bin/env python3
"""Odd-sized ensemble sensitivity on RewardBench 2 (answers reviewer Q3).
For odd M the full-ensemble strict majority is unique, so no leave-one-out tie
policy is needed; instability is the fraction disagreeing with that majority,
with support {0, 1/M, ..., floor(M/2)/M}. We recompute per-pair instability for
each odd-M subensemble, calibrate CRC, and report coverage/accuracy."""
import gzip, json, statistics as st
from itertools import combinations
from pathlib import Path
import rewardbench2_gold as gold

ROOT = Path(__file__).resolve().parents[1]
d = json.load(gzip.open(ROOT / "data" / "rewardbench2_panel8_pairwise_votes.json.gz"))
pairs = d["pairs"]


def strict_majority(votes):
    s = sum(votes); M = len(votes)
    pred = int(s > M / 2)
    instab = min(s, M - s) / M
    return instab, pred


def eval_subset(idx):
    M = len(idx)
    support = tuple(sorted({strict_majority(v)[0]
                            for v in __import__("itertools").product((0, 1), repeat=M)}))
    rows = []
    for p in pairs:
        v = [p["votes"][i] for i in idx]
        instab, pred = strict_majority(v)
        rows.append({**p, "instability": instab, "prediction": pred})
    cal = [r for r in rows if r["split"] == "calibration"]
    test = [r for r in rows if r["split"] == "test"]
    thr, _ = gold.prompt_crc_threshold(cal, candidates=support)
    m = gold._metrics(test, thr)
    return thr, m["coverage"], m["gold_accuracy"]


for M in (5, 7):
    subs = list(combinations(range(8), M))
    covs, accs, thrs = [], [], []
    for idx in subs:
        thr, cov, acc = eval_subset(idx)
        covs.append(cov); accs.append(acc); thrs.append(thr)
    print(f"M={M} ({len(subs)} subensembles): "
          f"coverage mean={st.mean(covs):.3f} [{min(covs):.3f},{max(covs):.3f}]  "
          f"accuracy mean={st.mean(accs):.3f} [{min(accs):.3f},{max(accs):.3f}]  "
          f"thresholds={sorted(set(round(t,3) for t in thrs if t is not None))}")

# canonical single 5-subset (first five models) for a concrete operating point
thr, cov, acc = eval_subset((0, 1, 2, 3, 4))
print(f"\nFirst-five M=5 operating point: threshold={thr}, coverage={cov:.3f}, accuracy={acc:.3f}")
out = {"note": "Odd-M strict-majority sensitivity on RewardBench 2; support has no forced-abstain level.",
       "M5_first_five": {"threshold": thr, "coverage": round(cov, 4), "accuracy": round(acc, 4)}}
json.dump(out, open(ROOT / "outputs" / "oddm.json", "w"), indent=2)
