#!/usr/bin/env python3
"""Finite-sample feasibility curves for reference-frozen CRC.

This simulation varies only quantities already present in the manuscript:
the even committee size, ordinal tier count, and calibration-set size.  It
uses no gold labels and never selects a configuration from outcome accuracy.
Calibration prefixes are nested within each Monte Carlo repetition so that
changes across ``n_cal`` isolate added calibration information.
"""

import argparse
import json
import math
import random
import statistics as st
from pathlib import Path

import reproduce as base


SEED = 20260713
ALPHA = 0.10
MODEL_COUNTS = (4, 6, 8, 12)
TIER_COUNTS = (2, 3, 4)
CALIBRATION_SIZES = (25, 50, 100, 200)
SHARED_OUTCOME_PROBABILITIES = (0.0, 0.6)
REPETITIONS = 1000
TEST_N = 200
HARD_SHARE = 0.30
EASY_ERROR = 0.05
HARD_ERROR = 0.40

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "calibration_feasibility.json"
DEFAULT_MARKDOWN = ROOT / "outputs" / "CALIBRATION_FEASIBILITY.md"
DEFAULT_FIGURE = ROOT / "outputs" / "figures" / "calibration_feasibility.pdf"
DEFAULT_EXPECTED = ROOT / "expected_calibration_feasibility.json"


def noisy_tier(rng, truth, tier_count, error_rate):
    """Draw the truth tier or a uniformly chosen incorrect ordinal tier."""

    if rng.random() >= error_rate:
        return truth
    wrong = rng.randrange(1, tier_count)
    return wrong if wrong < truth else wrong + 1


def lomo_instability_for_votes(votes):
    """Return ordinal LOMO instability for one even-sized vote vector."""

    if len(votes) < 4 or len(votes) % 2:
        raise ValueError("LOMO median requires an even panel of at least four")
    deviations = 0
    for index, vote in enumerate(votes):
        consensus = st.median(votes[:index] + votes[index + 1:])
        deviations += vote != consensus
    return deviations / len(votes)


def _count_compositions(total, parts):
    """Yield all ordered nonnegative ``parts``-tuples summing to ``total``."""

    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for remainder in _count_compositions(total - first, parts - 1):
            yield (first,) + remainder


def lomo_support_from_counts(model_count, tier_count):
    """Enumerate the exact support without expanding all ``T**M`` patterns."""

    if model_count < 4 or model_count % 2:
        raise ValueError("LOMO support requires an even panel of at least four")
    values = set()
    for counts in _count_compositions(model_count, tier_count):
        votes = [
            tier
            for tier, count in enumerate(counts, start=1)
            for _ in range(count)
        ]
        values.add(lomo_instability_for_votes(votes))
    return tuple(sorted(values))


def simulate_instabilities(
    rng,
    n_items,
    model_count,
    tier_count,
    shared_outcome_probability,
    hard_share=HARD_SHARE,
):
    """Simulate ordinal tier votes and return one LOMO value per item.

    An item is easy or hard.  A shared noisy outcome is drawn once; each model
    copies it with the declared probability and otherwise draws independently
    at the same item-level error rate.  At ``T=2`` this reduces to the common-
    shock construction used in the existing ensemble-size analysis.
    """

    cache = {}
    values = []
    for _ in range(n_items):
        truth = rng.randrange(1, tier_count + 1)
        error_rate = HARD_ERROR if rng.random() < hard_share else EASY_ERROR
        shared_outcome = noisy_tier(rng, truth, tier_count, error_rate)
        votes = [
            shared_outcome
            if rng.random() < shared_outcome_probability
            else noisy_tier(rng, truth, tier_count, error_rate)
            for _ in range(model_count)
        ]
        counts = tuple(votes.count(tier) for tier in range(1, tier_count + 1))
        if counts not in cache:
            canonical_votes = [
                tier
                for tier, count in enumerate(counts, start=1)
                for _ in range(count)
            ]
            cache[counts] = lomo_instability_for_votes(canonical_votes)
        values.append(cache[counts])
    return values


def _summarize(values):
    return {
        "mean": st.mean(values),
        "median": st.median(values),
        "min": min(values),
        "max": max(values),
    }


def run_feasibility(
    repetitions=REPETITIONS,
    test_n=TEST_N,
    model_counts=MODEL_COUNTS,
    tier_counts=TIER_COUNTS,
    calibration_sizes=CALIBRATION_SIZES,
    shared_probabilities=SHARED_OUTCOME_PROBABILITIES,
):
    """Run the predeclared nested-prefix feasibility simulation."""

    if not calibration_sizes or min(calibration_sizes) <= 0:
        raise ValueError("calibration sizes must be positive")
    if any(model_count < 4 or model_count % 2 for model_count in model_counts):
        raise ValueError("all model counts must be even and at least four")

    maximum_calibration = max(calibration_sizes)
    rows = []
    for model_count in model_counts:
        for tier_count in tier_counts:
            candidates = lomo_support_from_counts(model_count, tier_count)
            for shared_probability in shared_probabilities:
                seed = (
                    SEED
                    + 100000 * model_count
                    + 1000 * tier_count
                    + int(100 * shared_probability)
                )
                rng = random.Random(seed)
                accumulators = {
                    size: {
                        "coverage": [],
                        "mass": [],
                        "rate": [],
                        "thresholds": [],
                        "distinct": [],
                        "nonzero_test": [],
                    }
                    for size in calibration_sizes
                }
                for _ in range(repetitions):
                    instability = simulate_instabilities(
                        rng,
                        maximum_calibration + test_n,
                        model_count,
                        tier_count,
                        shared_probability,
                    )
                    test_values = instability[maximum_calibration:]
                    test_map = dict(enumerate(test_values))
                    for size in calibration_sizes:
                        calibration_values = instability[:size]
                        threshold = base.crc_threshold(
                            dict(enumerate(calibration_values)),
                            alpha=ALPHA,
                            candidates=candidates,
                        )
                        metrics = base.evaluate_threshold(test_map, threshold)
                        cell = accumulators[size]
                        cell["coverage"].append(metrics["coverage"])
                        cell["mass"].append(metrics["mass"])
                        cell["rate"].append(metrics["rate"])
                        cell["thresholds"].append(threshold)
                        cell["distinct"].append(len(set(calibration_values)))
                        cell["nonzero_test"].append(metrics["coverage"] > 0)

                for size in calibration_sizes:
                    cell = accumulators[size]
                    mean_mass = st.mean(cell["mass"])
                    mass_se = (
                        st.stdev(cell["mass"]) / math.sqrt(repetitions)
                        if repetitions > 1
                        else 0.0
                    )
                    threshold_frequency = {}
                    for threshold in cell["thresholds"]:
                        key = "none" if threshold is None else str(threshold)
                        threshold_frequency[key] = (
                            threshold_frequency.get(key, 0) + 1
                        )
                    threshold_frequency = {
                        key: count / repetitions
                        for key, count in sorted(threshold_frequency.items())
                    }
                    rows.append({
                        "M": model_count,
                        "T": tier_count,
                        "calibration_n": size,
                        "shared_outcome_probability": shared_probability,
                        "coverage": _summarize(cell["coverage"]),
                        "mass": _summarize(cell["mass"]),
                        "rate": _summarize(cell["rate"]),
                        "mass_monte_carlo_se": mass_se,
                        "mass_plus_three_se": mean_mass + 3 * mass_se,
                        "mass_controlled_three_se": (
                            mean_mass + 3 * mass_se <= ALPHA
                        ),
                        "feasible_threshold_frequency": sum(
                            threshold is not None
                            for threshold in cell["thresholds"]
                        ) / repetitions,
                        "nonzero_test_coverage_frequency": st.mean(
                            cell["nonzero_test"]
                        ),
                        "coverage_at_least_half_frequency": sum(
                            value >= 0.5 for value in cell["coverage"]
                        ) / repetitions,
                        "mean_distinct_calibration_levels": st.mean(
                            cell["distinct"]
                        ),
                        "threshold_frequency": threshold_frequency,
                    })

    return {
        "analysis": "finite-sample feasibility of reference-frozen CRC",
        "seed": SEED,
        "alpha": ALPHA,
        "selection_uses_gold": False,
        "calibration_sizes_are_nested_prefixes": True,
        "repetitions_per_configuration": repetitions,
        "test_n": test_n,
        "model_counts": list(model_counts),
        "tier_counts": list(tier_counts),
        "calibration_sizes": list(calibration_sizes),
        "shared_outcome_probabilities": list(shared_probabilities),
        "hard_share": HARD_SHARE,
        "easy_error": EASY_ERROR,
        "hard_error": HARD_ERROR,
        "rows": rows,
        "all_mass_controlled_three_se": all(
            row["mass_controlled_three_se"] for row in rows
        ),
    }


def write_markdown(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Calibration-size feasibility audit",
        "",
        "This audit varies only even committee size, ordinal tier count, and "
        "nested calibration-set size. It uses no gold labels.",
        "",
        "| M | T | Shared | n cal | Coverage | Mass | Nonzero | Distinct |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["rows"]:
        lines.append(
            f"| {row['M']} | {row['T']} | "
            f"{row['shared_outcome_probability']:.1f} | "
            f"{row['calibration_n']} | {row['coverage']['mean']:.3f} | "
            f"{row['mass']['mean']:.4f} | "
            f"{row['nonzero_test_coverage_frequency']:.3f} | "
            f"{row['mean_distinct_calibration_levels']:.2f} |"
        )
    lines.extend([
        "",
        "All mean mass plus three Monte Carlo standard errors are below "
        f"alpha: **{results['all_mass_controlled_three_se']}**.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_figure(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["pdf.fonttype"] = 42
        matplotlib.rcParams["ps.fonttype"] = 42
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    # Draw near the final single-column print size so labels remain legible
    # after the small LaTeX scaling applied in the manuscript.
    fig, axes = plt.subplots(2, 2, figsize=(4.2, 3.1), sharex=True, sharey=True)
    panels = [(2, 0.0), (2, 0.6), (4, 0.0), (4, 0.6)]
    for axis, (tier_count, shared_probability) in zip(axes.flat, panels):
        for model_count in results["model_counts"]:
            rows = [
                row for row in results["rows"]
                if row["M"] == model_count
                and row["T"] == tier_count
                and row["shared_outcome_probability"] == shared_probability
            ]
            rows.sort(key=lambda row: row["calibration_n"])
            axis.plot(
                [row["calibration_n"] for row in rows],
                [row["coverage"]["mean"] for row in rows],
                marker="o",
                linewidth=1.2,
                markersize=3.5,
                label=f"M={model_count}",
            )
        axis.set_title(f"T={tier_count}, shared={shared_probability:.1f}")
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25, linewidth=0.5)
    for axis in axes[-1, :]:
        axis.set_xlabel("Calibration items")
    fig.supylabel("Mean selected coverage", x=0.012, fontsize=9.5)
    axes[0, 0].legend(frameon=False, fontsize=9.5, ncol=2)
    fig.tight_layout(rect=(0.065, 0, 1, 1), pad=0.35)
    fig.savefig(
        path,
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return True


def _resolve_path(document, path):
    value = document
    for component in path:
        value = value[int(component)] if isinstance(value, list) else value[component]
    return value


def _load_expected(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"required calibration-feasibility lock is missing: {path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def validate_expected(results, path):
    expected = _load_expected(path)
    for check in expected["checks"]:
        actual = _resolve_path(results, check["path"])
        target = check["expected"]
        tolerance = check.get("tolerance", 0)
        if isinstance(target, (int, float)) and not isinstance(target, bool):
            if abs(actual - target) > tolerance:
                raise AssertionError(
                    f"locked value mismatch at {check['path']}: "
                    f"{actual} versus {target}"
                )
        elif actual != target:
            raise AssertionError(
                f"locked value mismatch at {check['path']}: "
                f"{actual!r} versus {target!r}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--test-n", type=int, default=TEST_N)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED)
    args = parser.parse_args()

    _load_expected(args.expected)
    results = run_feasibility(args.repetitions, args.test_n)
    validate_expected(results, args.expected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(results, args.markdown)
    write_figure(results, args.figure)
    print(json.dumps({
        "output": str(args.output),
        "rows": len(results["rows"]),
        "all_mass_controlled_three_se": results[
            "all_mass_controlled_three_se"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
