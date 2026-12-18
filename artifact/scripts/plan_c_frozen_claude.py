#!/usr/bin/env python3
"""Post-freeze frozen-data external-model stress test.

This script reanalyzes existing Claude outputs under the current KDD protocol:
reference/calibration/test splits, reference-frozen tier boundaries, and ridge
Bradley--Terry pairwise scoring. It performs no API calls.

The original Claude output files use non-anonymous firm codes. They are mapped
to the anonymous ``Fxxx`` identifiers by row order, after checking that the
anonymous and original financial attributes agree on the fields used in prompts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

import reproduce as base


RIDGE = 0.1
OUT_JSON = base.OUTPUTS / "plan_c_frozen_claude.json"
OUT_MD = base.OUTPUTS / "PLAN_C_FROZEN_CLAUDE.md"


def _read_csv(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float_close(left, right, tolerance=1e-9):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=tolerance)


def load_claude_outputs(original_root: Path):
    """Load Claude outputs and map raw firm codes to anonymous item IDs."""

    original_rows = _read_csv(original_root / "data" / "csmar_panel75.csv")
    anonymous_rows = _read_csv(base.DATA / "firm_panel.csv")
    if len(original_rows) != len(anonymous_rows):
        raise ValueError("original and anonymous firm panels differ in length")

    code_to_item = {}
    for original, anonymous in zip(original_rows, anonymous_rows):
        checks = [
            _float_close(original["assets_yuan"], anonymous["assets_yuan"]),
            _float_close(original["lev"], anonymous["leverage"]),
            _float_close(original["roa"], anonymous["return_on_assets"]),
            _float_close(original["emw"], anonymous["emissions_weight"]),
            _float_close(original["proxy"], anonymous["selection_proxy"]),
            original["indnme"] == anonymous["industry"],
            original["seg"] == anonymous["sampling_stratum"],
        ]
        if not all(checks):
            raise ValueError(
                "row-order mapping failed financial-attribute consistency check"
            )
        code_to_item[original["code"]] = anonymous["item_id"]

    discriminant = original_root / "discriminant"
    with (discriminant / "csmar_abs_claude.json").open(encoding="utf-8") as handle:
        absolute_raw = json.load(handle)
    with (discriminant / "csmar_pw_claude.json").open(encoding="utf-8") as handle:
        pairwise_raw = json.load(handle)

    absolute = {
        f"claude|{code_to_item[code]}": float(score)
        for code, score in absolute_raw.items()
    }
    pairwise = {}
    for key, winner in pairwise_raw.items():
        left, right, order = key.split("|")
        pairwise[
            f"claude|{code_to_item[left]}|{code_to_item[right]}|{order}"
        ] = code_to_item[winner]

    expected_pairwise = len(base.FIRMS) * (len(base.FIRMS) - 1)
    if len(absolute) != len(base.FIRMS):
        raise ValueError("Claude absolute output is incomplete")
    if len(pairwise) != expected_pairwise:
        raise ValueError("Claude pairwise output is incomplete")
    return absolute, pairwise


def position_inconsistency(pairwise):
    inconsistent = 0
    total = 0
    for i, left in enumerate(base.FIRMS):
        for right in base.FIRMS[i + 1 :]:
            first, second = base._ordered_pair(left, right, base.FIRMS)
            winner_one = pairwise[f"claude|{first}|{second}|o1"]
            winner_two = pairwise[f"claude|{first}|{second}|o2"]
            total += 1
            inconsistent += winner_one != winner_two
    return inconsistent / total


def claude_score_sets(scheme, reference, calibration, test, absolute, pairwise):
    if scheme == "absolute":
        return {
            "reference": {
                "claude": {item: absolute[f"claude|{item}"] for item in reference}
            },
            "calibration": {
                "claude": {item: absolute[f"claude|{item}"] for item in calibration}
            },
            "test": {
                "claude": {item: absolute[f"claude|{item}"] for item in test}
            },
        }, []

    if scheme != "bradley_terry":
        raise ValueError(f"unknown Claude scoring scheme: {scheme}")

    abilities, reference_diagnostics = base.fit_bt_reference(
        "claude", reference, ridge=RIDGE, pair_data=pairwise, item_order=base.FIRMS
    )
    calibration_scores, calibration_diagnostics = base.score_bt_targets(
        "claude", abilities, calibration, ridge=RIDGE,
        pair_data=pairwise, item_order=base.FIRMS
    )
    test_scores, test_diagnostics = base.score_bt_targets(
        "claude", abilities, test, ridge=RIDGE,
        pair_data=pairwise, item_order=base.FIRMS
    )
    return {
        "reference": {"claude": abilities},
        "calibration": {"claude": calibration_scores},
        "test": {"claude": test_scores},
    }, [reference_diagnostics, calibration_diagnostics, test_diagnostics]


def strict_four_model_consensus(tier_maps, item):
    top_votes = sum(tier_maps[model][item] == 1 for model in base.MODELS)
    if top_votes >= 3:
        return 1
    if top_votes <= 1:
        return 2
    return None


def _mean_or_none(values):
    values = [value for value in values if value is not None]
    return st.mean(values) if values else None


def _interval_or_none(values):
    values = [value for value in values if value is not None]
    return base.percentile_interval(values) if values else None


def summarize_rows(rows):
    out = {}
    for key in [
        "coverage",
        "mass",
        "rate",
        "strict_coverage",
        "tie_fraction_panel",
        "tie_fraction_certified",
        "claude_flip_panel",
        "claude_flip_certified",
        "flip_gap_panel_minus_certified",
    ]:
        values = [row[key] for row in rows if row[key] is not None]
        out[key] = st.mean(values) if values else None
        out[f"{key}_split_interval"] = (
            base.percentile_interval(values) if values else None
        )
    out["empty_certificate_frequency"] = st.mean(
        row["threshold"] is None for row in rows
    )
    thresholds = [row["threshold"] for row in rows if row["threshold"] is not None]
    out["threshold"] = st.mean(thresholds) if thresholds else None
    return out


def external_claude_stress(scheme, absolute, pairwise, splits=base.SPLITS):
    rows = []
    diagnostics = []
    for repetition in range(splits):
        reference, calibration, test = base.three_way_split(base.FIRMS, repetition)
        score_sets, base_diagnostics = base._score_inductive_split(
            scheme, reference, calibration, test, ridge=RIDGE
        )
        diagnostics.extend(base_diagnostics)

        calibration_tiers = base._tier_maps_from_reference(
            score_sets, "calibration", 2
        )
        test_tiers = base._tier_maps_from_reference(score_sets, "test", 2)
        calibration_instability = base.instability_from_tiers(
            calibration_tiers, calibration
        )
        test_instability = base.instability_from_tiers(test_tiers, test)
        threshold = base.crc_threshold(
            calibration_instability,
            candidates=base.lomo_instability_support(4, 2),
        )
        metrics = base.evaluate_threshold(test_instability, threshold)
        certified = (
            []
            if threshold is None
            else [item for item in test if test_instability[item] <= threshold]
        )

        claude_sets, claude_diagnostics = claude_score_sets(
            scheme, reference, calibration, test, absolute, pairwise
        )
        diagnostics.extend(claude_diagnostics)
        claude_test_tiers = base._tier_maps_from_reference(
            claude_sets, "test", 2, models=["claude"]
        )["claude"]

        consensus = {
            item: strict_four_model_consensus(test_tiers, item)
            for item in test
        }
        strict_panel = [item for item in test if consensus[item] is not None]
        strict_certified = [item for item in certified if consensus[item] is not None]

        def flip(items):
            if not items:
                return None
            return st.mean(claude_test_tiers[item] != consensus[item] for item in items)

        panel_flip = flip(strict_panel)
        certified_flip = flip(strict_certified)
        rows.append({
            **metrics,
            "threshold": threshold,
            "strict_coverage": len(strict_certified) / len(test),
            "tie_fraction_panel": 1 - len(strict_panel) / len(test),
            "tie_fraction_certified": (
                None if not certified else 1 - len(strict_certified) / len(certified)
            ),
            "claude_flip_panel": panel_flip,
            "claude_flip_certified": certified_flip,
            "flip_gap_panel_minus_certified": (
                None
                if panel_flip is None or certified_flip is None
                else panel_flip - certified_flip
            ),
        })

    convergence = [row["converged"] for row in diagnostics]
    return {
        "summary": summarize_rows(rows),
        "diagnostics": {
            "fits": len(diagnostics),
            "all_converged": all(convergence) if convergence else True,
            "failed_fits": sum(not value for value in convergence),
        },
    }


def round_nested(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: round_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_nested(item) for item in value]
    if isinstance(value, tuple):
        return [round_nested(item) for item in value]
    return value


def write_markdown(results):
    with OUT_MD.open("w", encoding="utf-8") as handle:
        handle.write("# Post-freeze frozen Claude stress test\n\n")
        handle.write("API calls: none. Seed: 20260628. Splits: 200.\n\n")
        handle.write(
            "Claude outputs are remapped from raw firm codes to anonymous IDs "
            "by row order after financial-attribute consistency checks.\n\n"
        )
        handle.write(
            f"Claude pairwise position inconsistency: "
            f"{results['claude_position_inconsistency']:.3f}.\n\n"
        )
        handle.write(
            "| Protocol | certified coverage | strict certified coverage | "
            "Claude disagreement on certified | Claude disagreement on full strict panel | "
            "panel-minus-certified gap | all fits converged |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for label, key in [
            ("Absolute", "absolute"),
            ("Ridge BT pairwise", "bradley_terry"),
        ]:
            row = results[key]["summary"]
            diag = results[key]["diagnostics"]
            handle.write(
                f"| {label} | {row['coverage']:.3f} | "
                f"{row['strict_coverage']:.3f} | "
                f"{row['claude_flip_certified']:.3f} | "
                f"{row['claude_flip_panel']:.3f} | "
                f"{row['flip_gap_panel_minus_certified']:.3f} | "
                f"{diag['all_converged']} |\n"
            )
        handle.write("\n")
        handle.write(
            "Interpretation: this is an out-of-family frozen-output stress test. "
            "It checks whether tiers certified by the four-model ensemble "
            "are less likely to disagree with Claude than the uncertified/full "
            "strict panel. It does not extend the conformal guarantee to an "
            "unseen provider.\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original-root",
        type=Path,
        default=Path.cwd(),
        help="Directory containing data/csmar_panel75.csv and discriminant Claude outputs.",
    )
    args = parser.parse_args()

    absolute, pairwise = load_claude_outputs(args.original_root)
    results = {
        "protocol": {
            "seed": base.SEED,
            "splits": base.SPLITS,
            "ridge": RIDGE,
            "api_calls": 0,
            "external_model": "claude",
            "consensus_rule": "strict four-model majority; 2-2 ties excluded from disagreement rates",
        },
        "claude_position_inconsistency": position_inconsistency(pairwise),
        "absolute": external_claude_stress("absolute", absolute, pairwise),
        "bradley_terry": external_claude_stress("bradley_terry", absolute, pairwise),
    }
    rounded = round_nested(results)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(rounded, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    write_markdown(rounded)
    print(json.dumps(rounded, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
