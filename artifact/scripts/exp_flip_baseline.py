#!/usr/bin/env python3
"""Experiment 1 (model-swap decision flip) + Experiment 2 (bare-threshold
baseline), both reusing reproduce.py's frozen pipeline (no API calls)."""
import statistics as st
import reproduce as R

MODELS = R.MODELS
ALPHA = R.ALPHA
SPLITS = R.SPLITS


def maj_binary(labels):
    ones = labels.count(1)
    return 1 if ones > len(labels) - ones else 2


# ---------- SANITY: reproduce canonical RQ2 + RQ1 ----------
def sanity():
    vs = R.inductive_vendor_swap("consistent_win")
    fr = R.run_inductive_scheme("consistent_win")["frontier"]
    t2 = next(r for r in fr if r["T"] == 2)
    print(f"[sanity] RQ2 certified_flip={vs['certified_flip']:.4f} (paper .079) "
          f"panel_flip={vs['panel_flip']:.4f} (paper .246)")
    print(f"[sanity] RQ1 T2 coverage={t2['coverage']:.4f} (paper .754) "
          f"mass={t2['mass']:.4f} (paper .037)")


# ---------- EXPERIMENT 1: model-swap decision flip (firm, T=2) ----------
def exp1_firm(scheme="consistent_win", splits=SPLITS):
    """Deploy retained 3-model ensemble R; decision = binary majority.
    Replace one deployed model with the held-out model h; does the decision flip?
    Report on CRC-selected vs all test items (avg over 3 possible swaps, and
    worst-case over the 3 swaps). Also report the T=2 leave-one-out stability
    of the full 4-model decision (to expose the trivial-collapse case)."""
    sel_avg, all_avg, sel_wc, all_wc = [], [], [], []
    for rep in range(splits):
        ref, cal, test = R.three_way_split(R.FIRMS, rep)
        ss, _ = R._score_inductive_split(scheme, ref, cal, test)
        test_t = R._tier_maps_from_reference(ss, "test", 2)
        cal_t = R._tier_maps_from_reference(ss, "calibration", 2)
        for h in MODELS:
            Rset = [m for m in MODELS if m != h]
            cal_u, _ = R.binary_majority_instability(cal_t, cal, Rset)
            test_u, cons = R.binary_majority_instability(test_t, test, Rset)
            thr = R.crc_threshold(cal_u, candidates=(0.0, 1.0 / 3.0))
            selected = [] if thr is None else [i for i in test if test_u[i] <= thr]

            def flip(items):
                a, w = [], []
                for i in items:
                    d0 = cons[i]
                    fl = []
                    for r in Rset:
                        Rp = [m for m in Rset if m != r] + [h]
                        fl.append(maj_binary([test_t[m][i] for m in Rp]) != d0)
                    a.append(sum(fl) / len(fl))
                    w.append(1 if any(fl) else 0)
                return (st.mean(a), st.mean(w)) if items else (None, None)

            sa, sw = flip(selected)
            aa, aw = flip(test)
            if sa is not None:
                sel_avg.append(sa); sel_wc.append(sw)
            all_avg.append(aa); all_wc.append(aw)
    return dict(sel_avg=st.mean(sel_avg), all_avg=st.mean(all_avg),
                sel_wc=st.mean(sel_wc), all_wc=st.mean(all_wc),
                sel_avg_ci=R.percentile_interval(sel_avg),
                n_sel=len(sel_avg))


# ---------- EXPERIMENT 2: bare threshold (no CRC correction) ----------
def naive_threshold(cal_u, alpha=ALPHA, candidates=None):
    values = list(cal_u.values()); n = len(values)
    grid = (sorted({v for v in values if v < 1.0} | {0.0})
            if candidates is None else sorted(v for v in candidates if v < 1.0))
    thr = None
    for c in grid:
        emp = sum(v for v in values if v <= c) / n   # NO finite-sample correction
        if emp <= alpha:
            thr = c
    return thr


def exp2(scheme, splits=SPLITS, tiers=2):
    crc = dict(cov=[], mass=[], viol=[]); nav = dict(cov=[], mass=[], viol=[])
    cand = R.lomo_instability_support(len(MODELS), tiers)
    for rep in range(splits):
        ref, cal, test = R.three_way_split(R.FIRMS, rep)
        ss, _ = R._score_inductive_split(scheme, ref, cal, test)
        cal_u = R.instability_from_tiers(R._tier_maps_from_reference(ss, "calibration", tiers), cal)
        test_u = R.instability_from_tiers(R._tier_maps_from_reference(ss, "test", tiers), test)
        for name, fn, d in [("crc", R.crc_threshold, crc), ("naive", naive_threshold, nav)]:
            thr = fn(cal_u, candidates=cand)
            m = R.evaluate_threshold(test_u, thr)
            d["cov"].append(m["coverage"]); d["mass"].append(m["mass"])
            d["viol"].append(1 if m["mass"] > ALPHA else 0)
    def s(d):
        return dict(cov=st.mean(d["cov"]), mass=st.mean(d["mass"]),
                    viol_rate=st.mean(d["viol"]),
                    mass_p95=R.percentile_interval(d["mass"])[1])
    return dict(crc=s(crc), naive=s(nav))


if __name__ == "__main__":
    sanity()
    print("\n=== EXPERIMENT 1: model-swap decision flip (firm, T=2) ===")
    for sch in ("consistent_win", "absolute"):
        e = exp1_firm(sch)
        print(f"[{sch:14s}] avg-swap flip: selected={e['sel_avg']:.4f} "
              f"all={e['all_avg']:.4f} | worst-case flip: selected={e['sel_wc']:.4f} "
              f"all={e['all_wc']:.4f}  (sel CI {e['sel_avg_ci']})")
    print("\n=== EXPERIMENT 2: bare threshold (no CRC correction) vs CRC ===")
    for sch in ("consistent_win", "absolute"):
        e = exp2(sch)
        print(f"[{sch:14s}] CRC:   cov={e['crc']['cov']:.4f} mass={e['crc']['mass']:.4f} "
              f"alpha-violation={e['crc']['viol_rate']:.4f} mass_p95={e['crc']['mass_p95']:.4f}")
        print(f"[{sch:14s}] naive: cov={e['naive']['cov']:.4f} mass={e['naive']['mass']:.4f} "
              f"alpha-violation={e['naive']['viol_rate']:.4f} mass_p95={e['naive']['mass_p95']:.4f}")
