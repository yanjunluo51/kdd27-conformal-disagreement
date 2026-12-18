#!/usr/bin/env python3
"""RewardBench 2 model-swap decision flip, reusing rewardbench2_gold.py.
Decision = 8-model majority preference (prediction). Swap = leave one model out
(7-model majority). Reports flip on CRC-selected vs all decidable test pairs, and
gold accuracy of swap-stable vs swap-unstable decisions."""
import gzip, json, statistics as st
from pathlib import Path
import rewardbench2_gold as gold

ROOT = Path(__file__).resolve().parents[1]
d = json.load(gzip.open(ROOT / "data" / "rewardbench2_panel8_pairwise_votes.json.gz"))
pairs = d["pairs"]
cal = [p for p in pairs if p["split"] == "calibration"]
test = [p for p in pairs if p["split"] == "test"]

support = gold.binary_lomo_support(8)
thr, _ = gold.prompt_crc_threshold(cal, candidates=support)
m = gold._metrics(test, thr)
print(f"[sanity] threshold={thr} (paper .25) coverage={m['coverage']:.4f} "
      f"(paper .752) accuracy={m['gold_accuracy']:.4f} (paper .939)")


def loo_flip(votes, prediction):
    fl = []
    for i in range(len(votes)):
        others = votes[:i] + votes[i + 1:]
        maj = int(sum(others) > len(others) / 2)  # 7 models, unique majority
        fl.append(maj != prediction)
    return sum(fl) / len(fl), (1 if any(fl) else 0)


sel = [p for p in test if thr is not None and p["instability"] <= thr]
allp = [p for p in test if p["prediction"] is not None]


def agg(rows):
    a = [loo_flip(p["votes"], p["prediction"]) for p in rows]
    return st.mean(x[0] for x in a), st.mean(x[1] for x in a)


sa, sw = agg(sel)
aa, aw = agg(allp)
print(f"[flip] selected (n={len(sel)}): avg={sa:.4f} worst-case={sw:.4f}")
print(f"[flip] all decidable (n={len(allp)}): avg={aa:.4f} worst-case={aw:.4f}")


def acc(rows):
    return st.mean(p["prediction"] == p["gold_label"] for p in rows) if rows else None


def fmt(x):
    return "n/a (empty set)" if x is None else f"{x:.4f}"


def rnd(x):
    return None if x is None else round(x, 4)


stable = [p for p in allp if loo_flip(p["votes"], p["prediction"])[1] == 0]
unstable = [p for p in allp if loo_flip(p["votes"], p["prediction"])[1] == 1]
print(f"[gold] swap-STABLE decisions (n={len(stable)}): accuracy={fmt(acc(stable))}")
print(f"[gold] swap-UNSTABLE decisions (n={len(unstable)}): accuracy={fmt(acc(unstable))}")

out = {
    "note": "RewardBench 2, 8-model panel, frozen votes. Decision=majority preference; "
            "swap=leave-one-model-out 7-model majority; avg over 8 swaps / worst-case=any swap.",
    "sanity": {"threshold": thr, "coverage": round(m["coverage"], 4),
               "accuracy": round(m["gold_accuracy"], 4)},
    "selected": {"n": len(sel), "avg_flip": round(sa, 4), "worstcase_flip": round(sw, 4)},
    "all_decidable": {"n": len(allp), "avg_flip": round(aa, 4), "worstcase_flip": round(aw, 4)},
    "gold_accuracy": {"swap_stable_n": len(stable), "swap_stable_acc": rnd(acc(stable)),
                      "swap_unstable_n": len(unstable), "swap_unstable_acc": rnd(acc(unstable))},
}
json.dump(out, open(ROOT / "outputs" / "rb_flip.json", "w"), indent=2)
