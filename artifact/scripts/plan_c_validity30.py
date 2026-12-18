#!/usr/bin/env python3
"""Optional post-freeze validity stress test on a 30-firm observed-adoption panel.

The data files used here are anonymized derivatives of a private workspace:
10 observed CCUS adopters and 20 controls with financial attributes and frozen
outputs from the three providers that were available for this side audit.

This script intentionally treats the result as a validity stress test, not as
evidence that the construct is externally valid.
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics as st
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUT_JSON = OUTPUTS / "plan_c_validity30.json"
OUT_MD = OUTPUTS / "PLAN_C_VALIDITY30.md"
SEED = 20260628
MODELS = ["deepseek", "gpt", "qwen"]


def load_items():
    with (DATA / "validity30_items.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_json(name):
    with (DATA / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def auc(scores, labels, items):
    pos = [scores[item] for item in items if labels[item] == 1]
    neg = [scores[item] for item in items if labels[item] == 0]
    return sum(
        1 if p > n else 0.5 if p == n else 0
        for p in pos
        for n in neg
    ) / (len(pos) * len(neg))


def stratified_auc_ci(scores, labels, items, repetitions=10000):
    rng = random.Random(SEED)
    pos = [item for item in items if labels[item] == 1]
    neg = [item for item in items if labels[item] == 0]
    values = []
    for _ in range(repetitions):
        sampled_pos = [rng.choice(pos) for _ in pos]
        sampled_neg = [rng.choice(neg) for _ in neg]
        values.append(auc(scores, labels, sampled_pos + sampled_neg))
    values.sort()
    return values[int(0.025 * repetitions)], values[int(0.975 * repetitions)]


def residualize_size(scores, assets, items):
    """Return residual scores after ordinary least squares on log assets."""

    xs = [[1.0, math.log(float(assets[item]))] for item in items]
    ys = [scores[item] for item in items]
    x00 = sum(row[0] * row[0] for row in xs)
    x01 = sum(row[0] * row[1] for row in xs)
    x11 = sum(row[1] * row[1] for row in xs)
    y0 = sum(row[0] * y for row, y in zip(xs, ys))
    y1 = sum(row[1] * y for row, y in zip(xs, ys))
    det = x00 * x11 - x01 * x01
    if abs(det) < 1e-12:
        return scores
    beta0 = (y0 * x11 - y1 * x01) / det
    beta1 = (x00 * y1 - x01 * y0) / det
    return {
        item: scores[item] - (beta0 + beta1 * math.log(float(assets[item])))
        for item in items
    }


def pairwise_consistent_wins(model, items, pairwise):
    wins = {item: 0 for item in items}
    retained = {item: 0 for item in items}
    for left, right in combinations(items, 2):
        winner_one = pairwise.get(f"{model}|{left}|{right}|o1")
        winner_two = pairwise.get(f"{model}|{left}|{right}|o2")
        if winner_one == winner_two and winner_one is not None:
            wins[winner_one] += 1
            retained[left] += 1
            retained[right] += 1
    return {
        item: wins[item] / retained[item] if retained[item] else 0.5
        for item in items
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
        handle.write("# Post-freeze validity-30 stress test\n\n")
        handle.write(
            "This side audit uses 10 observed CCUS adopters and 20 controls. "
            "Gemini is absent from this side audit, so it is not part of the "
            "four-model certificate. The result is a validity stress test, not "
            "evidence of external validity.\n\n"
        )
        handle.write(
            "| Score family | AUC | 95% stratified bootstrap interval | "
            "size-adjusted AUC |\n"
        )
        handle.write("|---|---:|---:|---:|\n")
        for key, label in [
            ("absolute", "Absolute mean score"),
            ("pairwise", "Pairwise consistent-win score"),
        ]:
            row = results[key]
            handle.write(
                f"| {label} | {row['auc']:.3f} | "
                f"[{row['auc_ci'][0]:.3f}, {row['auc_ci'][1]:.3f}] | "
                f"{row['size_adjusted_auc']:.3f} |\n"
            )
        handle.write("\nInterpretation: the observed-adoption anchor remains weak.\n")


def main():
    rows = load_items()
    items = [row["item_id"] for row in rows]
    labels = {row["item_id"]: int(row["observed_adopter"]) for row in rows}
    assets = {row["item_id"]: float(row["assets_yuan"]) for row in rows}
    absolute = load_json("validity30_absolute_outputs.json")
    pairwise = load_json("validity30_pairwise_outputs.json")

    absolute_scores = {
        item: st.mean(absolute[f"{model}|{item}"] for model in MODELS)
        for item in items
    }
    pairwise_by_model = {
        model: pairwise_consistent_wins(model, items, pairwise)
        for model in MODELS
    }
    pairwise_scores = {
        item: st.mean(pairwise_by_model[model][item] for model in MODELS)
        for item in items
    }

    results = {
        "protocol": {
            "seed": SEED,
            "models": MODELS,
            "n_items": len(items),
            "n_observed_adopters": sum(labels.values()),
            "n_controls": len(items) - sum(labels.values()),
            "gemini": "not available for this side audit",
        },
        "absolute": {
            "auc": auc(absolute_scores, labels, items),
            "auc_ci": stratified_auc_ci(absolute_scores, labels, items),
            "size_adjusted_auc": auc(
                residualize_size(absolute_scores, assets, items), labels, items
            ),
        },
        "pairwise": {
            "auc": auc(pairwise_scores, labels, items),
            "auc_ci": stratified_auc_ci(pairwise_scores, labels, items),
            "size_adjusted_auc": auc(
                residualize_size(pairwise_scores, assets, items), labels, items
            ),
        },
    }
    rounded = round_nested(results)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(rounded, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    write_markdown(rounded)
    print(json.dumps(rounded, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
