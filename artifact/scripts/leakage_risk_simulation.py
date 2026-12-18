#!/usr/bin/env python3
"""Empirical risk calibration for frozen and batch-refitted tier maps.

The data-generating process is exchangeable.  Four heterogeneous models score
the same latent items with correlated Gaussian noise.  The analysis compares:

* frozen: one reference-only boundary map for calibration and test;
* pooled_joint: one map fitted jointly on reference, calibration, and test;
* separate_batch: separate reference+calibration and reference+test maps;
* deployment_only: reference-only calibration map but reference+test deployment map.

Only ``frozen`` is covered by the paper's inductive proposition.  The other
rows are empirical anti-pattern diagnostics, not formal guarantees.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from collections import Counter
from pathlib import Path

import reproduce as base


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "leakage_risk_simulation.json"
DEFAULT_EXPECTED = ROOT / "expected_leakage_risk_simulation.json"
SEED = 20260713
REPETITIONS = 5000
REFERENCE_N = 25
CALIBRATION_N = 25
TEST_SIZES = (25, 100)
CORRELATIONS = (0.0, 0.5, 0.9)
MODEL_NOISE_SCALES = (0.40, 0.70, 1.00, 1.30)
METHODS = ("frozen", "pooled_joint", "separate_batch", "deployment_only")


def generate_scores(rng, total, correlation):
    scores = {model: {} for model in base.MODELS}
    for item_index in range(total):
        latent = rng.gauss(0.0, 1.0)
        shared_noise = rng.gauss(0.0, 1.0)
        for model, noise_scale in zip(base.MODELS, MODEL_NOISE_SCALES):
            independent = rng.gauss(0.0, 1.0)
            noise = (
                correlation * shared_noise
                + math.sqrt(1.0 - correlation**2) * independent
            )
            scores[model][item_index] = latent + noise_scale * noise
    return scores


def boundaries(scores, items):
    return {
        model: base.tier_boundaries(
            {item: scores[model][item] for item in items}, 2
        )
        for model in base.MODELS
    }


def instability(scores, items, boundary_map):
    tiers = {
        model: {
            item: base.assign_tier(scores[model][item], boundary_map[model])
            for item in items
        }
        for model in base.MODELS
    }
    return base.instability_from_tiers(tiers, items)


def one_repetition(rng, test_n, correlation, alpha=base.ALPHA):
    total = REFERENCE_N + CALIBRATION_N + test_n
    scores = generate_scores(rng, total, correlation)
    reference = list(range(REFERENCE_N))
    calibration = list(range(REFERENCE_N, REFERENCE_N + CALIBRATION_N))
    test = list(range(REFERENCE_N + CALIBRATION_N, total))

    reference_boundaries = boundaries(scores, reference)
    pooled_boundaries = boundaries(scores, reference + calibration + test)
    calibration_batch_boundaries = boundaries(scores, reference + calibration)
    test_batch_boundaries = boundaries(scores, reference + test)
    maps = {
        "frozen": (reference_boundaries, reference_boundaries),
        "pooled_joint": (pooled_boundaries, pooled_boundaries),
        "separate_batch": (
            calibration_batch_boundaries,
            test_batch_boundaries,
        ),
        "deployment_only": (reference_boundaries, test_batch_boundaries),
    }
    support = base.lomo_instability_support(len(base.MODELS), 2)
    output = {}
    for method, (calibration_map, test_map) in maps.items():
        calibration_u = instability(scores, calibration, calibration_map)
        test_u = instability(scores, test, test_map)
        threshold = base.crc_threshold(calibration_u, candidates=support)
        selected = [
            value
            for value in test_u.values()
            if threshold is not None and value <= threshold
        ]
        output[method] = {
            "threshold": threshold,
            "mass": sum(selected) / len(test),
            "coverage": len(selected) / len(test),
            "rate": st.mean(selected) if selected else 0.0,
        }
    return output


def summarize(rows, alpha):
    masses = [row["mass"] for row in rows]
    coverages = [row["coverage"] for row in rows]
    rates = [row["rate"] for row in rows]
    mass_se = st.stdev(masses) / math.sqrt(len(masses))
    threshold_counts = Counter(row["threshold"] for row in rows)
    return {
        "mean_test_mass": st.mean(masses),
        "mass_monte_carlo_se": mass_se,
        "mass_plus_three_se": st.mean(masses) + 3 * mass_se,
        "mean_test_coverage": st.mean(coverages),
        "mean_selected_rate": st.mean(rates),
        "fraction_realized_mass_above_alpha": st.mean(
            value > alpha for value in masses
        ),
        "threshold_frequency": {
            str(key): count / len(rows)
            for key, count in sorted(
                threshold_counts.items(), key=lambda item: (item[0] is None, item[0])
            )
        },
        "mean_controlled_under_three_se_check": st.mean(masses) + 3 * mass_se <= alpha,
    }


def run(repetitions=REPETITIONS, seed=SEED, alpha=base.ALPHA):
    settings = []
    for test_n in TEST_SIZES:
        for correlation in CORRELATIONS:
            rng = random.Random(seed + test_n * 1000 + int(correlation * 100))
            rows = {method: [] for method in METHODS}
            for _ in range(repetitions):
                result = one_repetition(rng, test_n, correlation, alpha=alpha)
                for method in METHODS:
                    rows[method].append(result[method])
            settings.append(
                {
                    "test_n": test_n,
                    "model_error_correlation_parameter": correlation,
                    "methods": {
                        method: summarize(rows[method], alpha) for method in METHODS
                    },
                }
            )
    deltas = []
    for setting in settings:
        frozen_mass = setting["methods"]["frozen"]["mean_test_mass"]
        for method in METHODS:
            if method != "frozen":
                deltas.append(
                    setting["methods"][method]["mean_test_mass"] - frozen_mass
                )
    return {
        "analysis": "exchangeable Gaussian latent-score risk calibration",
        "seed": seed,
        "repetitions_per_setting": repetitions,
        "reference_n": REFERENCE_N,
        "calibration_n": CALIBRATION_N,
        "test_sizes": list(TEST_SIZES),
        "correlation_parameters": list(CORRELATIONS),
        "model_noise_scales": list(MODEL_NOISE_SCALES),
        "alpha": alpha,
        "formal_guarantee_applies_to": "frozen",
        "realized_mass_exceedance_is_descriptive_not_a_guaranteed_tail_probability": True,
        "overall": {
            "all_method_setting_three_se_checks_pass": all(
                row["methods"][method]["mean_controlled_under_three_se_check"]
                for row in settings
                for method in METHODS
            ),
            "max_nonfrozen_minus_frozen_mean_mass": max(deltas),
            "min_nonfrozen_minus_frozen_mean_mass": min(deltas),
            "interpretation": (
                "no empirical risk inflation under the predeclared benign "
                "exchangeable settings; freezing remains the sufficient "
                "condition covered by the inductive proof"
            ),
        },
        "settings": settings,
    }


def verify_expected(result, path):
    if not path.exists():
        return [f"missing expected lock: {path}"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    failures = []
    for check in payload["checks"]:
        value = result
        for key in check["path"]:
            value = value[int(key)] if isinstance(value, list) else value[key]
        expected = check["expected"]
        tolerance = check.get("tolerance", 0)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            matched = math.isclose(
                float(value), float(expected), rel_tol=0, abs_tol=float(tolerance)
            )
        else:
            matched = value == expected
        if not matched:
            failures.append(
                f"{'.'.join(check['path'])}: {value!r} != {expected!r} "
                f"(tol={tolerance})"
            )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED)
    parser.add_argument("--skip-lock", action="store_true")
    args = parser.parse_args()
    result = run(repetitions=args.repetitions)
    if not args.skip_lock:
        failures = verify_expected(result, args.expected)
        if failures:
            raise RuntimeError("Leakage-risk lock failed:\n- " + "\n- ".join(failures))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
