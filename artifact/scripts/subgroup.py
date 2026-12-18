#!/usr/bin/env python3
"""Subgroup (proxy-stratum) selection-rate analysis, reusing reproduce.py.
Answers: does CRC selection disproportionately exclude any proxy stratum?"""
import csv, json, statistics as st
from collections import defaultdict
import reproduce as R

strata = {row["item_id"]: row["sampling_stratum"]
          for row in csv.DictReader(open(R.DATA / "firm_panel.csv"))}
ORDER = ["clear_yes", "contested", "clear_no"]


def subgroup(scheme, tiers=2, splits=R.SPLITS):
    seen = defaultdict(int); sel = defaultdict(int)
    for rep in range(splits):
        ref, cal, test = R.three_way_split(R.FIRMS, rep)
        ss, _ = R._score_inductive_split(scheme, ref, cal, test)
        cal_u = R.instability_from_tiers(R._tier_maps_from_reference(ss, "calibration", tiers), cal)
        test_u = R.instability_from_tiers(R._tier_maps_from_reference(ss, "test", tiers), test)
        thr = R.crc_threshold(cal_u, candidates=R.lomo_instability_support(len(R.MODELS), tiers))
        selected = set() if thr is None else {i for i in test if test_u[i] <= thr}
        for i in test:
            g = strata[i]; seen[g] += 1
            if i in selected:
                sel[g] += 1
    rate = {g: round(sel[g] / seen[g], 4) for g in seen}
    return rate, {g: seen[g] for g in seen}


out = {}
for sch in ("consistent_win", "absolute"):
    rate, n = subgroup(sch)
    out[sch] = {"selection_rate": {g: rate[g] for g in ORDER},
                "overall": round(sum(sel := [rate[g] for g in ORDER]) / len(sel), 4)}
    print(f"[{sch:14s}] selection rate by stratum: " +
          "  ".join(f"{g}={rate[g]:.3f}" for g in ORDER))
json.dump(out, open(R.ROOT / "outputs" / "subgroup.json", "w"), indent=2)
print("\nInterpretation: clear_yes/clear_no are near-unanimous (high selection); "
      "contested = close calls with high cross-model disagreement (low selection). "
      "Selection concentrates on the strata where models already agree.")
