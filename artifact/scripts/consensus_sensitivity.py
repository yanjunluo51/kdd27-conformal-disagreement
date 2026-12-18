#!/usr/bin/env python3
"""Consensus-operator sensitivity (reviewer Q1): does the LOMO median matter?
Compares the reported ordinal-median consensus with a rounded-arithmetic-mean
consensus (which imposes cardinal spacing) across tier counts on the firm panel."""
import json, statistics as st
from itertools import product
import reproduce as R


def cons_median(vals):
    return st.median(vals)          # exact for odd holdout (even M)


def cons_roundmean(vals):
    return round(sum(vals) / len(vals))


def support(M, T, fn):
    vals = set()
    for pat in product(range(1, T + 1), repeat=M):
        dev = sum(pat[i] != fn(list(pat[:i]) + list(pat[i + 1:])) for i in range(M))
        vals.add(dev / M)
    return tuple(sorted(vals))


def lomo(tier_maps, items, fn, models=R.MODELS):
    out = {}
    for i in items:
        out[i] = sum(tier_maps[m][i] != fn([tier_maps[o][i] for o in models if o != m])
                     for m in models) / len(models)
    return out


def run(fn, scheme="consistent_win", splits=R.SPLITS):
    by_T = {T: {"cov": [], "mass": []} for T in R.TGRID}
    for rep in range(splits):
        ref, cal, test = R.three_way_split(R.FIRMS, rep)
        ss, _ = R._score_inductive_split(scheme, ref, cal, test)
        for T in R.TGRID:
            ct = R._tier_maps_from_reference(ss, "calibration", T)
            tt = R._tier_maps_from_reference(ss, "test", T)
            cu = lomo(ct, cal, fn); tu = lomo(tt, test, fn)
            thr = R.crc_threshold(cu, candidates=support(len(R.MODELS), T, fn))
            m = R.evaluate_threshold(tu, thr)
            by_T[T]["cov"].append(m["coverage"]); by_T[T]["mass"].append(m["mass"])
    return {T: (round(st.mean(by_T[T]["cov"]), 3), round(st.mean(by_T[T]["mass"]), 3))
            for T in R.TGRID}


med = run(cons_median)
rmean = run(cons_roundmean)
print("T   median(cov,mass)   round-mean(cov,mass)")
for T in R.TGRID:
    print(f"{T}   {med[T]}        {rmean[T]}")
maxgap = max(abs(med[T][0] - rmean[T][0]) for T in R.TGRID)
print(f"\nmax coverage gap across T = {maxgap:.3f}")
json.dump({"median": {str(T): med[T] for T in R.TGRID},
           "round_mean": {str(T): rmean[T] for T in R.TGRID},
           "max_coverage_gap": round(maxgap, 4)},
          open(R.ROOT / "outputs" / "consensus_sensitivity.json", "w"), indent=2)
