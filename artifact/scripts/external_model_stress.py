#!/usr/bin/env python3
"""Reference-frozen stress test for archived external-model outputs.

The script currently supports the archived Claude and GLM files in the private
workspace. It maps raw firm codes to anonymous IDs by row order and financial
attribute checks, then evaluates whether the external model's tier disagrees
with the frozen ensemble consensus under the current leakage-free protocol.

No API calls are made.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st
from pathlib import Path

import reproduce as base


RIDGE = 0.1
MODEL_RELATIVE_FILES = {
    "claude": (
        Path("discriminant") / "csmar_abs_claude.json",
        Path("discriminant") / "csmar_pw_claude.json",
    ),
    "glm": (
        Path("_discarded_glm") / "csmar_abs_glm.json",
        Path("_discarded_glm") / "csmar_pw_glm.json",
    ),
    "llama": (
        Path("discriminant") / "csmar_abs_llama.json",
        Path("discriminant") / "csmar_pw_llama.json",
    ),
}


def _read_csv(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float_close(left, right, tolerance=1e-9):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=tolerance)


def code_map(original_root: Path):
    original_rows = _read_csv(original_root / "data" / "csmar_panel75.csv")
    anonymous_rows = _read_csv(base.DATA / "firm_panel.csv")
    if len(original_rows) != len(anonymous_rows):
        raise ValueError("original and anonymous firm panels differ in length")
    out = {}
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
            raise ValueError("row-order mapping failed attribute consistency check")
        out[original["code"]] = anonymous["item_id"]
    return out


def load_external_outputs(name: str, original_root: Path):
    if name not in MODEL_RELATIVE_FILES:
        raise ValueError(
            f"unknown external model {name!r}; choose {sorted(MODEL_RELATIVE_FILES)}"
        )
    abs_rel, pair_rel = MODEL_RELATIVE_FILES[name]
    abs_path = original_root / abs_rel
    pair_path = original_root / pair_rel
    mapping = code_map(original_root)
    absolute_raw = json.loads(abs_path.read_text(encoding="utf-8"))
    pairwise_raw = json.loads(pair_path.read_text(encoding="utf-8"))
    absolute = {
        f"{name}|{mapping[code]}": float(score)
        for code, score in absolute_raw.items()
    }
    pairwise = {}
    for key, winner in pairwise_raw.items():
        left, right, order = key.split("|")
        pairwise[f"{name}|{mapping[left]}|{mapping[right]}|{order}"] = mapping[winner]
    expected_pairwise = len(base.FIRMS) * (len(base.FIRMS) - 1)
    if len(absolute) != len(base.FIRMS):
        raise ValueError(f"{name} absolute output is incomplete")
    if len(pairwise) != expected_pairwise:
        raise ValueError(f"{name} pairwise output is incomplete")
    return absolute, pairwise


def position_inconsistency(name: str, pairwise: dict[str, str]) -> float:
    inconsistent = 0
    total = 0
    for i, left in enumerate(base.FIRMS):
        for right in base.FIRMS[i + 1 :]:
            first, second = base._ordered_pair(left, right, base.FIRMS)
            winner_one = pairwise[f"{name}|{first}|{second}|o1"]
            winner_two = pairwise[f"{name}|{first}|{second}|o2"]
            total += 1
            inconsistent += winner_one != winner_two
    return inconsistent / total


def interface_diagnostics(name: str, absolute, pairwise):
    """Entry diagnostics for an external instrument before certification.

    ``first_position_rate`` is the fraction of all judgments (both orders)
    selecting the displayed-first item; the absolute block summarizes score
    dispersion. Both are cited in the manuscript's external-probe discussion.
    """

    first_chosen = 0
    total = 0
    for i, left in enumerate(base.FIRMS):
        for right in base.FIRMS[i + 1 :]:
            first, second = base._ordered_pair(left, right, base.FIRMS)
            for order, displayed_first in [("o1", first), ("o2", second)]:
                winner = pairwise[f"{name}|{first}|{second}|{order}"]
                total += 1
                first_chosen += winner == displayed_first
    scores = [absolute[f"{name}|{item}"] for item in base.FIRMS]
    return {
        "first_position_rate": first_chosen / total,
        "pairwise_judgments": total,
        "absolute_distinct_values": len(set(scores)),
        "absolute_min": min(scores),
        "absolute_max": max(scores),
        "absolute_sd": st.pstdev(scores),
    }


def external_score_sets(name, scheme, reference, calibration, test, absolute, pairwise):
    if scheme == "absolute":
        return {
            "reference": {name: {item: absolute[f"{name}|{item}"] for item in reference}},
            "calibration": {name: {item: absolute[f"{name}|{item}"] for item in calibration}},
            "test": {name: {item: absolute[f"{name}|{item}"] for item in test}},
        }, []

    abilities, ref_diag = base.fit_bt_reference(
        name, reference, ridge=RIDGE, pair_data=pairwise, item_order=base.FIRMS
    )
    cal_scores, cal_diag = base.score_bt_targets(
        name, abilities, calibration, ridge=RIDGE,
        pair_data=pairwise, item_order=base.FIRMS
    )
    test_scores, test_diag = base.score_bt_targets(
        name, abilities, test, ridge=RIDGE,
        pair_data=pairwise, item_order=base.FIRMS
    )
    return {
        "reference": {name: abilities},
        "calibration": {name: cal_scores},
        "test": {name: test_scores},
    }, [ref_diag, cal_diag, test_diag]


def strict_consensus(tier_maps, item):
    top_votes = sum(tier_maps[model][item] == 1 for model in base.MODELS)
    if top_votes >= 3:
        return 1
    if top_votes <= 1:
        return 2
    return None


def summarize(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return st.mean(vals), base.percentile_interval(vals)


def stress(name: str, scheme: str, original_root: Path):
    absolute, pairwise = load_external_outputs(name, original_root)
    rows = []
    diagnostics = []
    for repetition in range(base.SPLITS):
        reference, calibration, test = base.three_way_split(base.FIRMS, repetition)
        score_sets, base_diags = base._score_inductive_split(
            scheme, reference, calibration, test, ridge=RIDGE
        )
        diagnostics.extend(base_diags)
        cal_tiers = base._tier_maps_from_reference(score_sets, "calibration", 2)
        test_tiers = base._tier_maps_from_reference(score_sets, "test", 2)
        cal_u = base.instability_from_tiers(cal_tiers, calibration)
        test_u = base.instability_from_tiers(test_tiers, test)
        threshold = base.crc_threshold(
            cal_u, candidates=base.lomo_instability_support(4, 2)
        )
        metrics = base.evaluate_threshold(test_u, threshold)
        certified = [] if threshold is None else [
            item for item in test if test_u[item] <= threshold
        ]

        ext_sets, ext_diags = external_score_sets(
            name, scheme, reference, calibration, test, absolute, pairwise
        )
        diagnostics.extend(ext_diags)
        ext_tiers = base._tier_maps_from_reference(
            ext_sets, "test", 2, models=[name]
        )[name]
        consensus = {item: strict_consensus(test_tiers, item) for item in test}
        strict_panel = [item for item in test if consensus[item] is not None]
        strict_cert = [item for item in certified if consensus[item] is not None]

        def flip(items):
            if not items:
                return None
            return st.mean(ext_tiers[item] != consensus[item] for item in items)

        panel_flip = flip(strict_panel)
        certified_flip = flip(strict_cert)
        rows.append({
            **metrics,
            "threshold": threshold,
            "strict_coverage": len(strict_cert) / len(test),
            "tie_fraction_panel": 1 - len(strict_panel) / len(test),
            "tie_fraction_certified": (
                None if not certified else 1 - len(strict_cert) / len(certified)
            ),
            "external_flip_panel": panel_flip,
            "external_flip_certified": certified_flip,
            "flip_gap_panel_minus_certified": (
                None if panel_flip is None or certified_flip is None
                else panel_flip - certified_flip
            ),
        })

    out = {}
    for key in [
        "coverage", "mass", "rate", "strict_coverage", "tie_fraction_panel",
        "tie_fraction_certified", "external_flip_panel",
        "external_flip_certified", "flip_gap_panel_minus_certified",
    ]:
        mean, interval = summarize([row[key] for row in rows])
        out[key] = mean
        out[f"{key}_split_interval"] = interval
    convergence = [row["converged"] for row in diagnostics]
    return {
        "external_model": name,
        "scheme": scheme,
        "position_inconsistency": position_inconsistency(name, pairwise)
        if scheme == "bradley_terry" else None,
        "summary": out,
        "diagnostics": {
            "fits": len(diagnostics),
            "all_converged": all(convergence) if convergence else True,
            "failed_fits": sum(not value for value in convergence),
        },
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def write_report(name: str, results, interface):
    out_json = base.OUTPUTS / f"external_{name}_stress.json"
    out_md = base.OUTPUTS / f"EXTERNAL_{name.upper()}_STRESS.md"
    payload = {"interface_diagnostics": rounded(interface), "schemes": rounded(results)}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        f"# External {name.upper()} frozen stress test",
        "",
        "No API calls were made. The test uses archived external-model outputs",
        "and the current reference-frozen protocol.",
        "",
        "| Scheme | Position inconsistency | Selected disagreement | Panel disagreement | Gap | Fits converged |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for result in results:
        s = result["summary"]
        pos = (
            "n/a"
            if result["position_inconsistency"] is None
            else f"{result['position_inconsistency']:.3f}"
        )
        lines.append(
            f"| {result['scheme']} | "
            f"{pos} | "
            f"{s['external_flip_certified']:.3f} | "
            f"{s['external_flip_panel']:.3f} | "
            f"{s['flip_gap_panel_minus_certified']:.3f} | "
            f"{result['diagnostics']['all_converged']} |"
        )
    lines.extend(
        [
            "",
            "## Interface entry diagnostics",
            "",
            f"- First-position selection rate (both orders): "
            f"{interface['first_position_rate']:.3f} over "
            f"{interface['pairwise_judgments']} judgments",
            f"- Absolute scores: {interface['absolute_distinct_values']} distinct "
            f"values in [{interface['absolute_min']:.1f}, "
            f"{interface['absolute_max']:.1f}], s.d. {interface['absolute_sd']:.2f}",
            "",
            "Interpretation: this is a stress test against archived outputs, not a",
            "new theorem and not a live hosted-model repeat. When the entry",
            "diagnostics fail (severe position dependence or score collapse), the",
            "disagreement rates above measure interface noise rather than content",
            "disagreement, and the deployment protocol excludes the instrument",
            "before certification.",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rounded(results), indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_RELATIVE_FILES), required=True)
    parser.add_argument(
        "--original-root",
        type=Path,
        default=Path(os.environ["REFERENCE_FROZEN_ORIGINAL_ROOT"])
        if "REFERENCE_FROZEN_ORIGINAL_ROOT" in os.environ else None,
        help=(
            "Path to the private original workspace containing data/csmar_panel75.csv "
            "and the archived external-model JSON files. May also be supplied via "
            "REFERENCE_FROZEN_ORIGINAL_ROOT."
        ),
    )
    args = parser.parse_args()
    if args.original_root is None:
        raise SystemExit(
            "external_model_stress.py requires --original-root or "
            "REFERENCE_FROZEN_ORIGINAL_ROOT; the anonymous package intentionally does not "
            "store private raw firm identifiers."
        )
    results = [
        stress(args.model, "absolute", args.original_root),
        stress(args.model, "bradley_terry", args.original_root),
    ]
    absolute, pairwise = load_external_outputs(args.model, args.original_root)
    interface = interface_diagnostics(args.model, absolute, pairwise)
    write_report(args.model, results, interface)


if __name__ == "__main__":
    main()
