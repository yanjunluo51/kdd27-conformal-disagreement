#!/usr/bin/env python3
"""D1 baseline: single-model confidence abstention at matched coverage.

Zero API calls. Deterministic (seed 20260628, inherited from the reference
pipeline). Reuses the EXACT frozen operators of
``anonymous_artifact/scripts/reproduce.py`` (split generation, scoring, tier
boundaries, LOMO instability, CRC calibration/evaluation); the baseline only
adds a different SELECTION rule (per-model confidence to the model's own T=2
decision boundary) at coverage matched to CRC's per-split selected count.

See PROTOCOL_D1.md (frozen before this script ran) for the full specification.

Usage:
    python3 d1_baseline.py            # runs gate + baseline, writes outputs
"""

from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

# --- locate the read-only artifact and import the reference implementation ----
# This script lives in <artifact_root>/d1_baseline/; the artifact root is its parent.
ARTIFACT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ARTIFACT / "scripts"))
import reproduce as R  # noqa: E402  (path set above)

OUTDIR = Path(__file__).resolve().parent
EXPECTED = ARTIFACT / "expected_results.json"

MODELS = R.MODELS            # ["deepseek", "gemini", "gpt", "qwen"]
FIRMS = R.FIRMS
SPLITS = R.SPLITS            # 200
TIERS = 2
TEST_SIZE = len(FIRMS) - 2 * (len(FIRMS) // 3)  # 25

# elicitation label -> reproduce.py scheme name
SCHEMES = {"pairwise": "consistent_win", "absolute": "absolute"}


def per_split_state(scheme):
    """Yield, for every split, the frozen objects both CRC and the baseline need.

    Returns per split:
      test items, per-model test score maps, per-model T=2 boundary,
      test LOMO instability U (all 4 models), and the CRC threshold/selected set.
    Every object is produced by reproduce.py's own operators, unchanged.
    """
    support = R.lomo_instability_support(len(MODELS), TIERS)
    for repetition in range(SPLITS):
        reference, calibration, test = R.three_way_split(FIRMS, repetition)
        score_sets, _ = R._score_inductive_split(
            scheme, reference, calibration, test
        )
        # frozen T=2 boundaries and test scores per model
        boundary = {}
        test_score = {}
        for model in MODELS:
            boundary[model] = R.tier_boundaries(
                score_sets["reference"][model], TIERS
            )[0]
            test_score[model] = dict(score_sets["test"][model])
        # CRC (all-4-model LOMO instability at T=2)
        cal_tiers = R._tier_maps_from_reference(score_sets, "calibration", TIERS)
        test_tiers = R._tier_maps_from_reference(score_sets, "test", TIERS)
        cal_u = R.instability_from_tiers(cal_tiers, calibration)
        test_u = R.instability_from_tiers(test_tiers, test)
        threshold = R.crc_threshold(cal_u, candidates=support)
        if threshold is None:
            crc_selected = []
        else:
            crc_selected = [i for i in test if test_u[i] <= threshold]
        yield {
            "test": list(test),
            "boundary": boundary,
            "test_score": test_score,
            "test_u": test_u,
            "threshold": threshold,
            "crc_selected": crc_selected,
            "k": len(crc_selected),
        }


def crc_metrics_for_split(state):
    """CRC per-split metrics, identical to reproduce.evaluate_threshold."""
    return R.evaluate_threshold(state["test_u"], state["threshold"])


def baseline_retained(state, model):
    """Top-k test firms by confidence to model m's own T=2 boundary.

    confidence(i) = |z_m(i) - b_m|. Sort by (-confidence, item_id ascending);
    take the first k = CRC selected count for this split.
    """
    b = state["boundary"][model]
    z = state["test_score"][model]
    k = state["k"]
    ordered = sorted(state["test"], key=lambda i: (-abs(z[i] - b), i))
    return ordered[:k]


def baseline_metrics_for_split(state, model):
    """Baseline per-split coverage/mass/rate on the retained set.

    Quality measured with the SAME all-4-model LOMO instability U as CRC.
    """
    retained = baseline_retained(state, model)
    u = state["test_u"]
    n = len(state["test"])
    covered = [u[i] for i in retained]
    return {
        "coverage": len(retained) / n,
        "mass": sum(covered) / n,
        "rate": st.mean(covered) if covered else 0.0,
    }


def mean_metrics(rows):
    return {
        key: st.mean(row[key] for row in rows)
        for key in ("coverage", "mass", "rate")
    }


def run_elicitation(elicitation):
    scheme = SCHEMES[elicitation]
    crc_rows = []
    baseline_rows = {model: [] for model in MODELS}
    for state in per_split_state(scheme):
        crc_rows.append(crc_metrics_for_split(state))
        for model in MODELS:
            baseline_rows[model].append(baseline_metrics_for_split(state, model))
    crc = mean_metrics(crc_rows)
    per_model = {model: mean_metrics(baseline_rows[model]) for model in MODELS}

    # summary across the 4 single models
    summary = {}
    for key in ("coverage", "mass", "rate"):
        values = {m: per_model[m][key] for m in MODELS}
        summary[key] = {
            "min": min(values.values()),
            "max": max(values.values()),
            "mean": st.mean(values.values()),
            "argmin_model": min(values, key=lambda m: (values[m], m)),
            "argmax_model": max(values, key=lambda m: (values[m], m)),
        }
    # post-hoc best single model = lowest mean rate (tie: lowest mass, then name)
    post_hoc_best = min(
        MODELS,
        key=lambda m: (per_model[m]["rate"], per_model[m]["mass"], m),
    )
    return {
        "scheme": scheme,
        "crc": crc,
        "per_model": per_model,
        "summary_across_models": summary,
        "post_hoc_best_single_model": {
            "model": post_hoc_best,
            "note": "chosen post hoc (lowest mean rate); NOT an a-priori rule",
            **per_model[post_hoc_best],
        },
    }


def gate_check(results):
    """Correctness gate: recomputed CRC must match expected_results.json AND
    reproduce.run_inductive_scheme bit-for-bit."""
    with EXPECTED.open(encoding="utf-8") as handle:
        expected = json.load(handle)
    want = {}  # (elic, metric) -> (expected, tol)
    for check in expected["checks"]:
        p = check["path"]
        if len(p) == 4 and p[0] == "frontier" and p[2] == "0" and p[3] in (
            "coverage",
            "mass",
            "rate",
        ):
            want[(p[1], p[3])] = (float(check["expected"]), float(check["tolerance"]))

    failures = []
    # (a) vs expected_results.json (tolerance)
    for (elic, metric), (exp_value, tol) in sorted(want.items()):
        got = results[elic]["crc"][metric]
        if not math.isclose(got, exp_value, rel_tol=0, abs_tol=tol):
            failures.append(
                f"[expected] {elic}.crc.{metric}: {got!r} != {exp_value!r} "
                f"(tol={tol})"
            )

    # (b) vs reproduce.run_inductive_scheme (bit-exact, T=2 frontier row 0)
    ref_checks = {}
    for elic, scheme in SCHEMES.items():
        row0 = R.run_inductive_scheme(scheme)["frontier"][0]
        ref_checks[elic] = {k: row0[k] for k in ("coverage", "mass", "rate")}
        for metric in ("coverage", "mass", "rate"):
            got = results[elic]["crc"][metric]
            ref = row0[metric]
            if got != ref:  # exact equality: identical operators, same order
                failures.append(
                    f"[bit-exact] {elic}.crc.{metric}: {got!r} != "
                    f"run_inductive_scheme {ref!r}"
                )
    return failures, want, ref_checks


def main():
    results = {elic: run_elicitation(elic) for elic in SCHEMES}
    failures, want, ref_checks = gate_check(results)

    gate = {
        "passed": not failures,
        "failures": failures,
        "expected_targets": {
            f"{elic}.{metric}": {"expected": v[0], "tolerance": v[1]}
            for (elic, metric), v in want.items()
        },
        "recomputed_crc": {
            elic: results[elic]["crc"] for elic in SCHEMES
        },
        "run_inductive_scheme_crc": ref_checks,
    }

    if failures:
        print("CORRECTNESS GATE FAILED — baseline NOT reported.")
        for f in failures:
            print("  -", f)
        # still persist the gate diagnostics, but no baseline numbers
        with (OUTDIR / "d1_results.json").open("w", encoding="utf-8") as handle:
            json.dump({"gate": gate}, handle, indent=2, sort_keys=True)
        raise SystemExit(1)

    print("CORRECTNESS GATE PASS (expected_results.json + bit-exact).")

    payload = {
        "meta": {
            "description": "Single-model confidence abstention baseline at "
            "coverage matched to CRC, per PROTOCOL_D1.md.",
            "seed": R.SEED,
            "splits": SPLITS,
            "test_size": TEST_SIZE,
            "models": MODELS,
            "alpha": R.ALPHA,
            "tiers": TIERS,
            "api_calls": 0,
        },
        "gate": gate,
        "results": results,
    }
    with (OUTDIR / "d1_results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    # console summary
    for elic in SCHEMES:
        r = results[elic]
        crc = r["crc"]
        s = r["summary_across_models"]
        ph = r["post_hoc_best_single_model"]
        print(f"\n=== {elic} ===")
        print(
            f"  CRC           cov={crc['coverage']:.4f} "
            f"mass={crc['mass']:.5f} rate={crc['rate']:.6f}"
        )
        print(
            f"  single min    cov={s['coverage']['min']:.4f} "
            f"mass={s['mass']['min']:.5f} rate={s['rate']['min']:.6f}"
        )
        print(
            f"  single mean   cov={s['coverage']['mean']:.4f} "
            f"mass={s['mass']['mean']:.5f} rate={s['rate']['mean']:.6f}"
        )
        print(
            f"  single max    cov={s['coverage']['max']:.4f} "
            f"mass={s['mass']['max']:.5f} rate={s['rate']['max']:.6f}"
        )
        print(
            f"  post-hoc best ({ph['model']}) cov={ph['coverage']:.4f} "
            f"mass={ph['mass']:.5f} rate={ph['rate']:.6f}"
        )
    print("\nwrote", OUTDIR / "d1_results.json")


if __name__ == "__main__":
    main()
