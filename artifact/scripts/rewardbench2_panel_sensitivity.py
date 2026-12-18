#!/usr/bin/env python3
"""Enumerate all even subensembles of the frozen eight-model RewardBench 2 pool.

The analysis holds the prompt split, pair orientation, alpha, and common
pair set fixed.  It enumerates every 4-, 6-, and 8-model committee and
recalibrates CRC from prompt-level disagreement without reading gold labels.
Gold is used only after threshold selection to evaluate the selected set.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

import rewardbench2_gold as gold


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "rewardbench2_panel8_pairwise_votes.json.gz"
DEFAULT_OUTPUT = ROOT / "outputs" / "rewardbench2_panel_sensitivity.json"
DEFAULT_EXPECTED = ROOT / "expected_rewardbench2_panel_sensitivity.json"
PANEL_SIZES = (4, 6, 8)


def validate_derived_payload(payload):
    """Validate the frozen pool and every prompt-level split assignment."""

    protocol = gold.load_split_protocol()
    expected_models = [spec["model"] for spec in gold.MODEL_FILES_8]
    if (
        payload.get("models") != expected_models
        or payload.get("split_protocol_version")
        != protocol["protocol_version"]
        or payload.get("split_seed_integer") != protocol["seed_integer"]
        or payload.get("split_rule") != gold.SPLIT_RULE
        or payload.get("split_assignment_digest_format")
        != gold.SPLIT_ASSIGNMENT_DIGEST_FORMAT
    ):
        raise ValueError(
            "panel-sensitivity input must use the locked pool and split provenance"
        )
    observed_digest = gold.validate_pair_splits(payload["pairs"])
    if payload.get("split_assignment_sha256") != observed_digest:
        raise ValueError("panel-sensitivity split assignment digest does not match")
    return payload


def load_derived(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    return validate_derived_payload(payload)


def panel_rows(rows, indices):
    projected = []
    for row in rows:
        votes = tuple(row["votes"][index] for index in indices)
        instability, prediction = gold._lomo_binary_instability(votes)
        projected.append(
            {
                **row,
                "votes": list(votes),
                "instability": instability,
                "prediction": prediction,
            }
        )
    return projected


def full_accuracy(rows, vote_index):
    return st.mean(row["votes"][vote_index] == row["gold_label"] for row in rows)


def summarize(values):
    return {
        "mean": st.mean(values),
        "min": min(values),
        "q05": gold._quantile(values, 0.05),
        "median": gold._quantile(values, 0.50),
        "q95": gold._quantile(values, 0.95),
        "max": max(values),
    }


def evaluate_panel(rows, models, indices, alpha=gold.ALPHA):
    projected = panel_rows(rows, indices)
    calibration = [row for row in projected if row["split"] == "calibration"]
    test = [row for row in projected if row["split"] == "test"]
    support = gold.binary_lomo_support(len(indices))
    threshold, diagnostics = gold.prompt_crc_threshold(
        calibration,
        alpha=alpha,
        candidates=support,
    )
    crc = gold._metrics(test, threshold)
    majority_threshold = max(value for value in support if value < 1.0)
    majority = gold._metrics(test, majority_threshold)
    single_accuracies = {
        models[global_index]: full_accuracy(test, local_index)
        for local_index, global_index in enumerate(indices)
    }
    return {
        "panel_size": len(indices),
        "model_indices": list(indices),
        "models": [models[index] for index in indices],
        "fixed_support": list(support),
        "crc_threshold": threshold,
        "calibration_corrected_mass": (
            diagnostics[str(threshold)]["corrected_prompt_mass"]
            if threshold is not None
            else None
        ),
        "crc": crc,
        "unique_majority": majority,
        "crc_minus_majority_accuracy": (
            crc["gold_accuracy"] - majority["gold_accuracy"]
            if crc["gold_accuracy"] is not None
            and majority["gold_accuracy"] is not None
            else None
        ),
        "crc_minus_majority_coverage": crc["coverage"] - majority["coverage"],
        "single_model_gold_accuracy": single_accuracies,
        "best_single_gold_accuracy": max(single_accuracies.values()),
        "crc_minus_best_single_accuracy": (
            crc["gold_accuracy"] - max(single_accuracies.values())
            if crc["gold_accuracy"] is not None
            else None
        ),
        "crc_equals_unique_majority": math.isclose(
            crc["coverage"], majority["coverage"], rel_tol=0, abs_tol=0
        ),
    }


def inclusion_effects(panel_rows_output, models, panel_size, metric_path):
    rows = [row for row in panel_rows_output if row["panel_size"] == panel_size]

    def value_at(row):
        value = row
        for key in metric_path:
            value = value[key]
        return value

    output = {}
    for model in models:
        included = [value_at(row) for row in rows if model in row["models"]]
        excluded = [value_at(row) for row in rows if model not in row["models"]]
        output[model] = {
            "included_panels": len(included),
            "excluded_panels": len(excluded),
            "included_mean": st.mean(included) if included else None,
            "excluded_mean": st.mean(excluded) if excluded else None,
            "included_minus_excluded": (
                st.mean(included) - st.mean(excluded)
                if included and excluded
                else None
            ),
        }
    return output


def run(payload, alpha=gold.ALPHA):
    payload = validate_derived_payload(payload)
    models = payload["models"]
    rows = payload["pairs"]
    panels = []
    for size in PANEL_SIZES:
        for indices in itertools.combinations(range(len(models)), size):
            panels.append(evaluate_panel(rows, models, indices, alpha=alpha))

    summaries = {}
    for size in PANEL_SIZES:
        subset = [row for row in panels if row["panel_size"] == size]
        summaries[str(size)] = {
            "panels": len(subset),
            "threshold_frequency": {
                str(key): value / len(subset)
                for key, value in sorted(
                    Counter(row["crc_threshold"] for row in subset).items(),
                    key=lambda item: (item[0] is None, item[0]),
                )
            },
            "crc_coverage": summarize([row["crc"]["coverage"] for row in subset]),
            "crc_gold_accuracy": summarize(
                [row["crc"]["gold_accuracy"] for row in subset]
            ),
            "crc_prompt_mass": summarize(
                [row["crc"]["prompt_instability_mass"] for row in subset]
            ),
            "unique_majority_coverage": summarize(
                [row["unique_majority"]["coverage"] for row in subset]
            ),
            "unique_majority_gold_accuracy": summarize(
                [row["unique_majority"]["gold_accuracy"] for row in subset]
            ),
            "crc_minus_majority_accuracy": summarize(
                [row["crc_minus_majority_accuracy"] for row in subset]
            ),
            "crc_minus_best_single_accuracy": summarize(
                [row["crc_minus_best_single_accuracy"] for row in subset]
            ),
            "fraction_crc_differs_from_majority": st.mean(
                not row["crc_equals_unique_majority"] for row in subset
            ),
            "fraction_crc_more_accurate_than_majority": st.mean(
                row["crc_minus_majority_accuracy"] > 0 for row in subset
            ),
            "fraction_crc_more_accurate_than_best_single": st.mean(
                row["crc_minus_best_single_accuracy"] > 0 for row in subset
            ),
        }

    inclusion = {
        str(size): {
            "crc_coverage": inclusion_effects(
                panels, models, size, ("crc", "coverage")
            ),
            "crc_gold_accuracy": inclusion_effects(
                panels, models, size, ("crc", "gold_accuracy")
            ),
        }
        for size in (4, 6)
    }
    return {
        "analysis": "all even subensembles of the frozen eight-model pool",
        "alpha": alpha,
        "selection_uses_gold": False,
        "common_pair_set": True,
        "models": models,
        "split_protocol_version": payload["split_protocol_version"],
        "split_seed_integer": payload["split_seed_integer"],
        "split_rule": payload["split_rule"],
        "split_assignment_sha256": payload["split_assignment_sha256"],
        "panel_sizes": list(PANEL_SIZES),
        "total_panels": len(panels),
        "calibration_pairs": sum(row["split"] == "calibration" for row in rows),
        "test_pairs": sum(row["split"] == "test" for row in rows),
        "panels": panels,
        "summary_by_panel_size": summaries,
        "model_inclusion_effects": inclusion,
    }


def verify_expected(result, path: Path):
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
    parser.add_argument("--derived-input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED)
    parser.add_argument("--skip-lock", action="store_true")
    args = parser.parse_args()

    result = run(load_derived(args.derived_input))
    if not args.skip_lock:
        failures = verify_expected(result, args.expected)
        if failures:
            raise RuntimeError("Panel-sensitivity lock failed:\n- " + "\n- ".join(failures))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary_by_panel_size"], indent=2))


if __name__ == "__main__":
    main()
