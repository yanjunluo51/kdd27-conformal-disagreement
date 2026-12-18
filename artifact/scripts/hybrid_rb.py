#!/usr/bin/env python3
"""Hybrid selection score on RewardBench 2 (reviewer Q4).
Compares selecting at matched coverage by (a) LOMO instability u-hat (the CRC
score = the disagreement loss), (b) vote margin |sum-M/2|, and (c) a hybrid that
tie-breaks u-hat by margin, on gold accuracy AND realized disagreement mass."""
import gzip, json, statistics as st
from pathlib import Path
import rewardbench2_gold as gold

ROOT = Path(__file__).resolve().parents[1]
d = json.load(gzip.open(ROOT / "data" / "rewardbench2_panel8_pairwise_votes.json.gz"))
test = [p for p in d["pairs"] if p["split"] == "test" and p["prediction"] is not None]
M = 8
for p in test:
    s = sum(p["votes"])
    p["margin"] = abs(s - M / 2) / (M / 2)          # 1 = unanimous, 0 = 4-4 (excluded)

K = sum(1 for p in test if p["instability"] <= 0.25)   # CRC operating count (1,980)


def acc_mass(sel):
    acc = st.mean(p["prediction"] == p["gold_label"] for p in sel)
    mass = sum(p["instability"] for p in sel) / len(test)
    return round(acc, 4), round(mass, 4)


# (a) LOMO: lowest instability first (= the CRC set at u<=0.25)
lomo = sorted(test, key=lambda p: (p["instability"], -p["margin"]))[:K]
# (b) margin: most lopsided first
margin = sorted(test, key=lambda p: -p["margin"])[:K]
# (c) hybrid: instability primary, margin tie-break (same order as lomo here) --
#     to actually differ, rank by a blended score that lets high-margin high-u pairs in
blend = sorted(test, key=lambda p: p["instability"] - 0.15 * p["margin"])[:K]

print(f"matched coverage K={K} of {len(test)} decidable test pairs")
for name, sel in [("LOMO (u-hat)", lomo), ("vote-margin", margin), ("hybrid u-0.15*margin", blend)]:
    a, m = acc_mass(sel)
    print(f"  {name:24s} accuracy={a:.4f}  realized-mass={m:.4f}  (budget alpha=0.10)")

# correlation of u-hat and margin
import statistics
us = [p["instability"] for p in test]; mg = [p["margin"] for p in test]
mu_u, mu_m = st.mean(us), st.mean(mg)
cov = sum((u - mu_u) * (m - mu_m) for u, m in zip(us, mg))
den = (sum((u - mu_u) ** 2 for u in us) * sum((m - mu_m) ** 2 for m in mg)) ** 0.5
print(f"\ncorr(u-hat, margin) = {cov/den:.3f}")
json.dump({"K": K, "LOMO": acc_mass(lomo), "margin": acc_mass(margin),
           "hybrid": acc_mass(blend), "corr_u_margin": round(cov/den, 3)},
          open(ROOT / "outputs" / "hybrid_rb.json", "w"), indent=2)
