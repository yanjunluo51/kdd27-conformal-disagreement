#!/usr/bin/env python3
"""Cheaper sparse-anchor comparator for the pairwise elicitation cost concern.

This script extends the locked sparse-anchor experiment below the manuscript's
main grid. It performs no API calls; it uses the frozen all-pairs archive to
simulate fixed-deployment sparse target-to-anchor budgets.
"""

from __future__ import annotations

import json
import math
import random

import reproduce as base
import extended_experiments as ext


OUT_JSON = base.OUTPUTS / "budget_matched_comparator.json"
OUT_MD = base.OUTPUTS / "BUDGET_MATCHED_COMPARATOR.md"
RIDGE = 0.1
K_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 25]


def sparse_anchor_curve(splits=base.SPLITS):
    rows = {k: [] for k in K_GRID}
    vendor = {k: [] for k in K_GRID}
    failed_scorable_fits = {k: 0 for k in K_GRID}
    unscorable_fits = {k: 0 for k in K_GRID}

    for repetition in range(splits):
        reference, calibration, test = base.three_way_split(
            base.FIRMS, repetition
        )
        shuffled_anchors = list(reference)
        random.Random(base.SEED + 100000 + repetition).shuffle(shuffled_anchors)

        reference_fits = {}
        for model in base.MODELS:
            abilities, diagnostics = base.fit_bt_reference(
                model, reference, ridge=RIDGE
            )
            if not diagnostics["converged"]:
                raise RuntimeError("reference BT did not converge")
            reference_fits[model] = abilities

        for k in K_GRID:
            anchors = shuffled_anchors[:k]
            score_sets = {"reference": {}, "calibration": {}, "test": {}}
            for model in base.MODELS:
                abilities = reference_fits[model]
                anchor_abilities = {
                    anchor: abilities[anchor] for anchor in anchors
                }
                calibration_scores, calibration_diagnostics = (
                    base.score_bt_targets(
                        model,
                        anchor_abilities,
                        calibration,
                        ridge=RIDGE,
                        allow_unscorable=True,
                    )
                )
                test_scores, test_diagnostics = base.score_bt_targets(
                    model, anchor_abilities, test, ridge=RIDGE,
                    allow_unscorable=True,
                )
                score_sets["reference"][model] = abilities
                score_sets["calibration"][model] = calibration_scores
                score_sets["test"][model] = test_scores
                failed_scorable_fits[k] += (
                    calibration_diagnostics["failed_scorable_count"]
                    + test_diagnostics["failed_scorable_count"]
                )
                unscorable_fits[k] += (
                    calibration_diagnostics["unscorable_count"]
                    + test_diagnostics["unscorable_count"]
                )
            rows[k].append(ext.binary_metrics(
                score_sets,
                calibration,
                test,
                force_abstain_unscorable=True,
            ))
            vendor[k].extend(ext.vendor_observations(
                score_sets,
                calibration,
                test,
                force_abstain_unscorable=True,
            ))

    n_reference = len(base.FIRMS) // 3
    n_targets = len(base.FIRMS) - n_reference
    absolute_calls = len(base.ABS)
    reference_calls = 2 * len(base.MODELS) * math.comb(n_reference, 2)
    total_target_model_fits = splits * len(base.MODELS) * n_targets

    output = []
    for k in K_GRID:
        deployment_calls = reference_calls + 2 * len(base.MODELS) * n_targets * k
        output.append(
            {
                "anchors": k,
                "deployment_calls": deployment_calls,
                "multiplier_vs_absolute": deployment_calls / absolute_calls,
                **ext._summarize(rows[k]),
                "vendor_swap": ext.summarize_vendor(vendor[k]),
                "total_target_model_fits": total_target_model_fits,
                "unscorable_target_model_fits": unscorable_fits[k],
                "scorable_target_model_fits": (
                    total_target_model_fits - unscorable_fits[k]
                ),
                "all_scorable_target_fits_converged": (
                    failed_scorable_fits[k] == 0
                ),
                "failed_scorable_target_fits": failed_scorable_fits[k],
                "forced_abstention_calibration_items": sum(
                    row["calibration_forced_abstention_items"] for row in rows[k]
                ),
                "forced_abstention_test_items": sum(
                    row["test_forced_abstention_items"] for row in rows[k]
                ),
                "forced_abstention_item_fraction": (
                    sum(
                        row["calibration_forced_abstention_items"]
                        + row["test_forced_abstention_items"]
                        for row in rows[k]
                    )
                    / (splits * n_targets)
                ),
            }
        )
    return output


def write_report(curve):
    absolute_coverage = 0.6346
    full_coverage = next(r["coverage"] for r in curve if r["anchors"] == 25)
    first_above_absolute = next(
        (r for r in curve if r["coverage"] >= absolute_coverage),
        None,
    )
    first_within_two_points = next(
        (r for r in curve if full_coverage - r["coverage"] <= 0.02),
        None,
    )
    result = {
        "protocol": {
            "seed": base.SEED,
            "splits": base.SPLITS,
            "ridge": RIDGE,
            "api_calls": 0,
            "anchor_grid": K_GRID,
            "absolute_calls": len(base.ABS),
            "full_sparse_reference": "25 anchors corresponds to the manuscript fixed-split deployment.",
        },
        "curve": curve,
        "first_above_absolute": first_above_absolute,
        "first_within_two_coverage_points_of_25_anchors": first_within_two_points,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Sparse-anchor acquisition-budget sweep",
        "",
        "This frozen-data experiment extends the sparse-anchor curve below the",
        "manuscript grid. It uses no new API calls.",
        "",
        "| Anchors | Calls | x absolute | Coverage | Mass | Held-out-member disagreement | Scorable | Forced items | Zero fits |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in curve:
        lines.append(
            f"| {row['anchors']} | {row['deployment_calls']:,} | "
            f"{row['multiplier_vs_absolute']:.1f} | "
            f"{row['coverage']:.3f} | {row['mass']:.3f} | "
            f"{row['vendor_swap']['certified_flip']:.3f} | "
            f"{row['vendor_swap']['panel_scorable_fraction']:.3f} | "
            f"{row['forced_abstention_calibration_items'] + row['forced_abstention_test_items']} | "
            f"{row['unscorable_target_model_fits']} |"
        )
    lines.extend([
        "",
        "A target missing every retained comparison for any model is forced to "
        "abstain; it remains in the coverage denominator and contributes zero "
        "mass. Held-out and full-panel disagreement rates use fully scorable items only.",
    ])
    lines.extend(["", "## Interpretation", ""])
    if first_above_absolute is not None:
        lines.append(
            f"The first sparse pairwise setting that matches or exceeds the "
            f"absolute-elicitation coverage point estimate is "
            f"{first_above_absolute['anchors']} anchors "
            f"({first_above_absolute['deployment_calls']:,} calls)."
        )
    if first_within_two_points is not None:
        lines.append(
            f"The first setting within two percentage points of coverage of the 25-anchor "
            f"fixed deployment is {first_within_two_points['anchors']} anchors "
            f"({first_within_two_points['deployment_calls']:,} calls)."
        )
    lines.append(
        "This is still not budget-matched to absolute scoring; it only shows "
        "how far the pairwise budget can be compressed before coverage degrades."
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    write_report(sparse_anchor_curve())


if __name__ == "__main__":
    main()
