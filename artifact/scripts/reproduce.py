#!/usr/bin/env python3
"""Reproduce every quantitative claim in the KDD manuscript.

The script uses only frozen, pseudonymized model outputs. It performs no API
calls. Results are deterministic under seed 20260628.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
import time
from itertools import combinations, product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

MODELS = ["deepseek", "gemini", "gpt", "qwen"]
ALPHA = 0.10
SPLITS = 200
SEED = 20260628
TGRID = list(range(2, 9))
EXPECTED_RESULTS = ROOT / "expected_results.json"
BT_COMPARISON_LOCK = OUTPUTS / "BT_COMPARISON.json"


def log(message: str) -> None:
    """Print a timestamped progress message for long reproduction runs."""
    print(f"[reproduce] {message}", flush=True)


def load_json(name: str):
    with (DATA / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def percentile_interval(values, lower=0.025, upper=0.975):
    values = sorted(values)
    return (
        values[int(lower * len(values))],
        values[int(upper * len(values))],
    )


def spearman(rank_a, rank_b):
    ids = sorted(rank_a)
    a = [rank_a[i] for i in ids]
    b = [rank_b[i] for i in ids]
    ma, mb = st.mean(a), st.mean(b)
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(len(ids)))
    den = (
        sum((x - ma) ** 2 for x in a)
        * sum((y - mb) ** 2 for y in b)
    ) ** 0.5
    return num / den if den else 0.0


with (DATA / "firm_panel.csv").open(encoding="utf-8") as handle:
    firm_rows = list(csv.DictReader(handle))
FIRMS = [row["item_id"] for row in firm_rows]
N = len(FIRMS)

ABS = load_json("firm_absolute_outputs.json")
PAIR = load_json("firm_pairwise_outputs.json")


def three_way_split(items, repetition, seed=SEED):
    """Return disjoint reference/calibration/test partitions.

    The reference set fixes score maps and tier boundaries. The calibration
    set selects the CRC threshold. The test set is used only for evaluation.
    """

    shuffled = list(items)
    random.Random(seed + repetition).shuffle(shuffled)
    one_third = len(shuffled) // 3
    reference = shuffled[:one_third]
    calibration = shuffled[one_third : 2 * one_third]
    test = shuffled[2 * one_third :]
    assert not (set(reference) & set(calibration))
    assert not (set(reference) & set(test))
    assert not (set(calibration) & set(test))
    assert set(shuffled) == set(reference) | set(calibration) | set(test)
    return reference, calibration, test


def tier_boundaries(reference_scores, tiers):
    """Learn descending score cut points from reference items only.

    Adjacent equal reference scores produce an equal-valued boundary. The
    assignment rule keeps scores equal to a boundary in the higher tier, so
    tied scores are never separated by item identifiers.
    """

    values = sorted(reference_scores.values(), reverse=True)
    if not values:
        raise ValueError("reference_scores must be nonempty")
    if tiers < 2:
        raise ValueError("tiers must be at least two")
    boundaries = []
    for group in range(1, tiers):
        cut = math.ceil(group * len(values) / tiers)
        cut = min(max(cut, 1), len(values) - 1)
        boundaries.append((values[cut - 1] + values[cut]) / 2)
    return tuple(boundaries)


def assign_tier(score, boundaries):
    """Assign tier 1 to the highest scores using frozen boundaries."""

    return 1 + sum(score < boundary for boundary in boundaries)


def _ordered_pair(left, right, item_order):
    positions = {item: index for index, item in enumerate(item_order)}
    if left not in positions or right not in positions:
        raise KeyError(f"unknown pair item: {left}, {right}")
    return (left, right) if positions[left] < positions[right] else (right, left)


def _consistent_winner(
    model, left, right, pair_data=PAIR, item_order=FIRMS
):
    first, second = _ordered_pair(left, right, item_order)
    winner_one = pair_data.get(f"{model}|{first}|{second}|o1")
    winner_two = pair_data.get(f"{model}|{first}|{second}|o2")
    return winner_one if winner_one == winner_two else None


def consistent_win_scores(
    model, reference, targets, pair_data=PAIR, item_order=FIRMS
):
    """Score targets only against frozen reference anchors.

    Reference items may be scored against the other reference items. A mixed
    reference/non-reference target list is rejected because it would give
    incomparable denominators.
    """

    reference = list(reference)
    targets = list(targets)
    reference_set = set(reference)
    target_set = set(targets)
    reference_mode = target_set.issubset(reference_set)
    if target_set & reference_set and not reference_mode:
        raise ValueError("targets must be all-reference or disjoint from reference")
    scores = {}
    for target in targets:
        opponents = [item for item in reference if item != target]
        wins = 0
        retained = 0
        for opponent in opponents:
            winner = _consistent_winner(
                model, target, opponent, pair_data, item_order
            )
            if winner is None:
                continue
            retained += 1
            wins += winner == target
        if retained == 0:
            raise ValueError(
                "unscorable consistent-win item: no position-consistent "
                f"reference comparison remains for model={model}, item={target}"
            )
        scores[target] = wins / retained
    return scores


def _sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _bt_item_objective(theta, observations, ridge):
    value = -0.5 * ridge * theta * theta
    for opponent_theta, won in observations:
        difference = theta - opponent_theta
        value += won * difference
        value -= max(difference, 0) + math.log1p(math.exp(-abs(difference)))
    return value


def fit_bt_reference(
    model,
    reference,
    ridge=0.01,
    pair_data=PAIR,
    item_order=FIRMS,
    tolerance=1e-6,
    max_iterations=200,
):
    """Fit ridge Bradley--Terry abilities on reference/reference comparisons."""

    reference = list(reference)
    abilities = {item: 0.0 for item in reference}
    comparisons = []
    for left, right in combinations(reference, 2):
        winner = _consistent_winner(
            model, left, right, pair_data, item_order
        )
        if winner is not None:
            comparisons.append((left, right, winner))
    if not comparisons:
        return abilities, {
            "converged": True,
            "iterations": 0,
            "max_step": 0.0,
            "comparisons": 0,
        }

    converged = False
    max_step = math.inf
    for iteration in range(1, max_iterations + 1):
        max_step = 0.0
        for item in reference:
            observations = []
            for left, right, winner in comparisons:
                if item == left:
                    observations.append((abilities[right], winner == left))
                elif item == right:
                    observations.append((abilities[left], winner == right))
            gradient = -ridge * abilities[item]
            information = ridge
            for opponent_theta, won in observations:
                probability = _sigmoid(abilities[item] - opponent_theta)
                gradient += won - probability
                information += probability * (1 - probability)
            if information <= 0:
                continue
            step = gradient / information
            old_value = _bt_item_objective(
                abilities[item], observations, ridge
            )
            candidate = abilities[item] + step
            while (
                _bt_item_objective(candidate, observations, ridge)
                < old_value - 1e-12
                and abs(step) > tolerance
            ):
                step /= 2
                candidate = abilities[item] + step
            abilities[item] = candidate
            max_step = max(max_step, abs(step))
        mean_ability = st.mean(abilities.values())
        abilities = {
            item: value - mean_ability for item, value in abilities.items()
        }
        if max_step < tolerance:
            converged = True
            break
    return abilities, {
        "converged": converged,
        "iterations": iteration,
        "max_step": max_step,
        "comparisons": len(comparisons),
    }


def score_bt_targets(
    model,
    reference_abilities,
    targets,
    ridge=0.01,
    pair_data=PAIR,
    item_order=FIRMS,
    tolerance=1e-7,
    max_iterations=50,
    allow_unscorable=False,
):
    """Estimate target abilities conditionally on frozen reference anchors.

    A target with no retained comparison has no data likelihood.  The default
    therefore fails closed instead of returning the ridge-only optimum of zero.
    Sparse-design diagnostics may set ``allow_unscorable=True``; such targets
    are returned as ``None`` and must be routed to abstention by the caller.
    """

    reference = list(reference_abilities)
    if set(reference) & set(targets):
        raise ValueError("BT targets must be disjoint from reference anchors")
    scores = {}
    all_converged = True
    maximum_iterations = 0
    retained_counts = []
    unscorable_targets = []
    failed_scorable_count = 0
    for target in targets:
        observations = []
        for anchor in reference:
            winner = _consistent_winner(
                model, target, anchor, pair_data, item_order
            )
            if winner is not None:
                observations.append((reference_abilities[anchor], winner == target))
        retained_counts.append(len(observations))
        if not observations:
            if not allow_unscorable:
                raise ValueError(
                    "unscorable BT target: no position-consistent reference "
                    f"comparison remains for model={model}, item={target}"
                )
            scores[target] = None
            unscorable_targets.append(target)
            continue
        theta = 0.0
        converged = False
        for iteration in range(1, max_iterations + 1):
            gradient = -ridge * theta
            information = ridge
            for anchor_theta, won in observations:
                probability = _sigmoid(theta - anchor_theta)
                gradient += won - probability
                information += probability * (1 - probability)
            step = gradient / information if information else 0.0
            step = max(-5.0, min(5.0, step))
            theta += step
            if abs(step) < tolerance:
                converged = True
                break
        scores[target] = theta
        all_converged &= converged
        failed_scorable_count += not converged
        maximum_iterations = max(maximum_iterations, iteration)
    scorable_counts = [count for count in retained_counts if count > 0]
    return scores, {
        "converged": all_converged and not unscorable_targets,
        "scorable_converged": all_converged,
        "max_iterations": maximum_iterations,
        "min_comparisons": min(retained_counts) if retained_counts else 0,
        "min_scorable_comparisons": (
            min(scorable_counts) if scorable_counts else None
        ),
        "scorable_count": len(scorable_counts),
        "failed_scorable_count": failed_scorable_count,
        "unscorable_count": len(unscorable_targets),
        "unscorable_targets": unscorable_targets,
    }


def lomo_instability_support(model_count, tiers):
    """Enumerate the fixed LOMO-instability support before calibration."""

    if model_count < 4 or model_count % 2:
        raise ValueError("LOMO support requires an even panel of at least four models")
    values = set()
    for pattern in product(range(1, tiers + 1), repeat=model_count):
        deviations = 0
        for index, tier in enumerate(pattern):
            others = pattern[:index] + pattern[index + 1 :]
            deviations += tier != st.median(others)
        values.add(deviations / model_count)
    return tuple(sorted(values))


def crc_threshold(calibration_instability, alpha=ALPHA, candidates=None):
    """Calibrate the largest admissible instability below complete conflict.

    Instability 1 means that the four-model ordinal median is not unique.  Such
    items are forced to abstain, so 1 is intentionally excluded from the
    candidate grid even if a very large risk budget would make it feasible.
    """

    values = list(calibration_instability.values())
    if not values:
        raise ValueError("calibration_instability must be nonempty")
    sample_size = len(values)
    threshold = None
    grid = (
        sorted({value for value in values if value < 1.0} | {0.0})
        if candidates is None
        else sorted(value for value in candidates if value < 1.0)
    )
    for candidate in grid:
        empirical_mass = (
            sum(value for value in values if value <= candidate) / sample_size
        )
        corrected = (
            sample_size / (sample_size + 1) * empirical_mass
            + 1 / (sample_size + 1)
        )
        if corrected <= alpha:
            threshold = candidate
    return threshold


def evaluate_threshold(test_instability, threshold):
    values = list(test_instability.values())
    if threshold is None:
        return {"coverage": 0.0, "mass": 0.0, "rate": 0.0}
    certified = [value for value in values if value <= threshold]
    return {
        "coverage": len(certified) / len(values),
        "mass": sum(certified) / len(values),
        "rate": st.mean(certified) if certified else 0.0,
    }


def instability_from_tiers(tier_maps, items, models=MODELS):
    """Leave-one-model-out ordinal disagreement for an even-sized ensemble.

    With an even number of models, every leave-one-out consensus is the median
    of an odd number of integer tiers, so no tie-breaking or numeric rounding
    is needed.  Three-model held-out stress tests use
    :func:`binary_majority_instability` instead of taking the median of two
    votes; this keeps the binary rule invariant to swapping tier labels.
    """

    if len(models) % 2 != 0:
        raise ValueError(
            "LOMO median consensus requires an even-sized ensemble; "
            "use binary_majority_instability for the three-model binary test"
        )
    out = {}
    for item in items:
        deviations = 0
        for model in models:
            others = [
                tier_maps[other][item] for other in models if other != model
            ]
            consensus = st.median(others)
            deviations += tier_maps[model][item] != consensus
        out[item] = deviations / len(models)
    return out


def binary_majority_instability(tier_maps, items, models):
    """Return binary majority disagreement and consensus for an odd ensemble.

    The only accepted tier labels are 1 and 2.  Because the model count is odd,
    the majority is unique.  Complementing every tier label complements the
    consensus without changing disagreement, which rules out the asymmetric
    half-to-even behavior of a two-vote leave-one-out median.
    """

    if len(models) < 3 or len(models) % 2 != 1:
        raise ValueError("binary majority requires an odd ensemble of size >= 3")
    instability, consensus = {}, {}
    for item in items:
        votes = [tier_maps[model][item] for model in models]
        if any(vote not in {1, 2} for vote in votes):
            raise ValueError("binary majority accepts only tier labels 1 and 2")
        ones = votes.count(1)
        chosen = 1 if ones > len(votes) - ones else 2
        consensus[item] = chosen
        instability[item] = sum(vote != chosen for vote in votes) / len(votes)
    return instability, consensus


def _score_inductive_split(
    scheme, reference, calibration, test, ridge=0.01, models=MODELS
):
    score_sets = {"reference": {}, "calibration": {}, "test": {}}
    diagnostics = []
    for model in models:
        if scheme == "absolute":
            score_sets["reference"][model] = {
                item: ABS[f"{model}|{item}"] for item in reference
            }
            score_sets["calibration"][model] = {
                item: ABS[f"{model}|{item}"] for item in calibration
            }
            score_sets["test"][model] = {
                item: ABS[f"{model}|{item}"] for item in test
            }
        elif scheme == "consistent_win":
            score_sets["reference"][model] = consistent_win_scores(
                model, reference, reference
            )
            score_sets["calibration"][model] = consistent_win_scores(
                model, reference, calibration
            )
            score_sets["test"][model] = consistent_win_scores(
                model, reference, test
            )
        elif scheme == "bradley_terry":
            abilities, reference_diagnostics = fit_bt_reference(
                model, reference, ridge=ridge
            )
            calibration_scores, calibration_diagnostics = score_bt_targets(
                model, abilities, calibration, ridge=ridge
            )
            test_scores, test_diagnostics = score_bt_targets(
                model, abilities, test, ridge=ridge
            )
            score_sets["reference"][model] = abilities
            score_sets["calibration"][model] = calibration_scores
            score_sets["test"][model] = test_scores
            diagnostics.extend(
                [
                    reference_diagnostics,
                    calibration_diagnostics,
                    test_diagnostics,
                ]
            )
        else:
            raise ValueError(f"unknown inductive scoring scheme: {scheme}")
    return score_sets, diagnostics


def _tier_maps_from_reference(score_sets, items_name, tiers, models=MODELS):
    maps = {}
    for model in models:
        boundaries = tier_boundaries(
            score_sets["reference"][model], tiers
        )
        maps[model] = {
            item: assign_tier(score, boundaries)
            for item, score in score_sets[items_name][model].items()
        }
    return maps


def _summarize_metric_rows(rows):
    summary = {}
    for key in ["coverage", "mass", "rate"]:
        values = [row[key] for row in rows]
        summary[key] = st.mean(values)
        summary[f"{key}_split_interval"] = percentile_interval(values)
    mass_values = [row["mass"] for row in rows]
    summary["mass_above_alpha_count"] = sum(
        value > ALPHA for value in mass_values
    )
    summary["mass_above_alpha_frequency"] = (
        summary["mass_above_alpha_count"] / len(mass_values)
    )
    thresholds = [row["threshold"] for row in rows if row["threshold"] is not None]
    summary["threshold"] = st.mean(thresholds) if thresholds else -1.0
    summary["empty_certificate_frequency"] = (
        sum(row["threshold"] is None for row in rows) / len(rows)
    )
    return summary


def run_inductive_scheme(
    scheme, ridge=0.01, splits=SPLITS, models=MODELS
):
    """Run leakage-free reference/calibration/test evaluation."""

    by_tier = {tiers: [] for tiers in TGRID}
    unanimity = []
    no_certification = []
    risk_points = {
        threshold: {"coverage": [], "mass": [], "rate": []}
        for threshold in [0.0, 0.25, 0.5, 0.75, 1.0]
    }
    diagnostics = []
    for repetition in range(splits):
        reference, calibration, test = three_way_split(FIRMS, repetition)
        score_sets, split_diagnostics = _score_inductive_split(
            scheme, reference, calibration, test, ridge=ridge, models=models
        )
        diagnostics.extend(split_diagnostics)
        for tiers in TGRID:
            calibration_tiers = _tier_maps_from_reference(
                score_sets, "calibration", tiers, models=models
            )
            test_tiers = _tier_maps_from_reference(
                score_sets, "test", tiers, models=models
            )
            calibration_instability = instability_from_tiers(
                calibration_tiers, calibration, models=models
            )
            test_instability = instability_from_tiers(
                test_tiers, test, models=models
            )
            threshold = crc_threshold(
                calibration_instability,
                candidates=lomo_instability_support(len(models), tiers),
            )
            metrics = evaluate_threshold(test_instability, threshold)
            metrics["threshold"] = threshold
            by_tier[tiers].append(metrics)
            if tiers == 2:
                unanimity.append(
                    sum(
                        len(
                            {
                                test_tiers[model][item]
                                for model in models
                            }
                        )
                        == 1
                        for item in test
                    )
                    / len(test)
                )
                no_certification.append(st.mean(test_instability.values()))
                for risk_threshold in risk_points:
                    point = evaluate_threshold(
                        test_instability, risk_threshold
                    )
                    risk_points[risk_threshold]["coverage"].append(
                        point["coverage"]
                    )
                    risk_points[risk_threshold]["mass"].append(point["mass"])
                    risk_points[risk_threshold]["rate"].append(point["rate"])
    frontier = []
    for tiers in TGRID:
        frontier.append({"T": tiers, **_summarize_metric_rows(by_tier[tiers])})
    coverage = [
        st.mean(risk_points[threshold]["coverage"])
        for threshold in risk_points
    ]
    risk = [
        st.mean(risk_points[threshold]["rate"])
        for threshold in risk_points
    ]
    area = sum(
        (coverage[index] - coverage[index - 1])
        * (risk[index] + risk[index - 1])
        / 2
        for index in range(1, len(coverage))
    )
    convergence = [row["converged"] for row in diagnostics]
    return {
        "frontier": frontier,
        "unanimity": st.mean(unanimity),
        "no_certification_rate": st.mean(no_certification),
        "risk_coverage": {
            "thresholds": list(risk_points),
            "coverage": coverage,
            "risk": risk,
            "AuRC": area,
        },
        "unique_majority": {
            key: st.mean(risk_points[0.25][key])
            for key in ("coverage", "mass", "rate")
        },
        "diagnostics": {
            "fits": len(diagnostics),
            "all_converged": all(convergence) if convergence else True,
            "failed_fits": sum(not value for value in convergence),
        },
    }


def inductive_vendor_swap(
    scheme, ridge=0.01, splits=SPLITS
):
    """Measure disagreement between a held-out tier and retained majority.

    Legacy JSON keys retain ``*_flip`` for backward compatibility; no
    recomputed ensemble decision flip is implied.
    """
    certified_flips = []
    panel_flips = []
    coverages = []
    empty = []
    for repetition in range(splits):
        reference, calibration, test = three_way_split(FIRMS, repetition)
        score_sets, _ = _score_inductive_split(
            scheme, reference, calibration, test, ridge=ridge
        )
        calibration_tiers = _tier_maps_from_reference(
            score_sets, "calibration", 2
        )
        test_tiers = _tier_maps_from_reference(score_sets, "test", 2)
        for held_out in MODELS:
            retained_models = [model for model in MODELS if model != held_out]

            calibration_u, _ = binary_majority_instability(
                calibration_tiers, calibration, retained_models
            )
            test_u, test_consensus = binary_majority_instability(
                test_tiers, test, retained_models
            )
            threshold = crc_threshold(
                calibration_u, candidates=(0.0, 1.0 / 3.0)
            )
            empty.append(threshold is None)
            certified = (
                []
                if threshold is None
                else [item for item in test if test_u[item] <= threshold]
            )
            coverages.append(len(certified) / len(test))
            panel_flips.append(
                st.mean(
                    test_tiers[held_out][item] != test_consensus[item]
                    for item in test
                )
            )
            if certified:
                certified_flips.append(
                    st.mean(
                        test_tiers[held_out][item] != test_consensus[item]
                        for item in certified
                    )
                )
    return {
        "certified_flip": st.mean(certified_flips) if certified_flips else 0.0,
        "panel_flip": st.mean(panel_flips),
        "certified_coverage": st.mean(coverages),
        "empty_certificate_frequency": st.mean(empty),
        "certified_flip_split_interval": (
            percentile_interval(certified_flips)
            if certified_flips
            else (0.0, 0.0)
        ),
    }


def compare_pairwise_schemes():
    """Compare the locked primary scorer with a BT sensitivity analysis.

    The counterbalanced consistent-win fraction is the submission's primary
    scorer because it has no fitted hyperparameter. The executable pipeline
    makes no method choice based on evaluation outcomes.
    Ridge BT with gamma=0.1 is retained only as a pre-declared sensitivity
    because it is the strongest regularization value on the locked grid and the
    only value for which every archived fit converges.
    """

    scheme_a = run_inductive_scheme("consistent_win")
    vendor_a = inductive_vendor_swap("consistent_win")
    ridges = [0.0001, 0.001, 0.01, 0.1]
    bt_runs = {
        str(ridge): run_inductive_scheme("bradley_terry", ridge=ridge)
        for ridge in ridges
    }
    selected_ridge = 0.1
    scheme_b = bt_runs[str(selected_ridge)]
    vendor_b = inductive_vendor_swap("bradley_terry", ridge=selected_ridge)
    return {
        "scheme_a": scheme_a,
        "scheme_b": scheme_b,
        "vendor_a": vendor_a,
        "vendor_b": vendor_b,
        "bt_ridge_sensitivity": {
            str(ridge): {
                "coverage_T2": bt_runs[str(ridge)]["frontier"][0]["coverage"],
                "mass_T2": bt_runs[str(ridge)]["frontier"][0]["mass"],
                "all_converged": bt_runs[str(ridge)]["diagnostics"][
                    "all_converged"
                ],
            }
            for ridge in ridges
        },
        "selected_bt_ridge": selected_ridge,
        "analysis_roles": {
            "primary": "counterbalanced_consistent_win_fraction",
            "sensitivity": "ridge_bradley_terry_gamma_0.1",
            "selection_uses_evaluation_outcomes": False,
        },
        "primary_pairwise_method": "consistent_win",
    }


def synthetic_check():
    absolute = load_json("synthetic_absolute_outputs.json")
    pairwise = load_json("synthetic_pairwise_outputs.json")
    items = list(range(20))
    rng = random.Random(SEED)
    firms = []
    for item in items:
        emissions = rng.randint(1, 10)
        finance = rng.randint(1, 10)
        policy = rng.randint(1, 10)
        truth = 0.40 * emissions + 0.35 * finance + 0.25 * policy
        firms.append((item, truth))
    true_order = [item for item, _ in sorted(firms, key=lambda row: -row[1])]
    true_rank = {item: rank for rank, item in enumerate(true_order)}

    abs_ranks, pair_ranks = {}, {}
    validity_absolute, validity_pairwise = [], []
    for model in MODELS:
        abs_order = sorted(
            items, key=lambda item: -absolute[f"{model}|{item}"]
        )
        abs_ranks[model] = {
            item: rank for rank, item in enumerate(abs_order)
        }
        bt_scores, diagnostics = fit_bt_reference(
            model,
            items,
            ridge=0.1,
            pair_data=pairwise,
            item_order=items,
        )
        if not diagnostics["converged"]:
            raise RuntimeError("synthetic Bradley--Terry fit did not converge")
        pair_order = sorted(items, key=lambda item: -bt_scores[item])
        pair_ranks[model] = {
            item: rank for rank, item in enumerate(pair_order)
        }
        validity_absolute.append(spearman(abs_ranks[model], true_rank))
        validity_pairwise.append(spearman(pair_ranks[model], true_rank))

    reliability_absolute = st.mean(
        spearman(abs_ranks[left], abs_ranks[right])
        for left, right in combinations(MODELS, 2)
    )
    reliability_pairwise = st.mean(
        spearman(pair_ranks[left], pair_ranks[right])
        for left, right in combinations(MODELS, 2)
    )
    return {
        "validity_absolute": st.mean(validity_absolute),
        "validity_pairwise": st.mean(validity_pairwise),
        "reliability_absolute": reliability_absolute,
        "reliability_pairwise": reliability_pairwise,
    }


def real_anchor_check():
    with (DATA / "real_anchor_items.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    items = [row["item_id"] for row in rows]
    positives = [row["item_id"] for row in rows if row["observed_adopter"] == "1"]
    negatives = [row["item_id"] for row in rows if row["observed_adopter"] == "0"]
    absolute = load_json("real_anchor_absolute_outputs.json")
    pairwise = load_json("real_anchor_pairwise_outputs.json")

    def abs_scores(model):
        return {item: absolute[f"{model}|{item}"] for item in items}

    def pair_scores(model):
        scores, diagnostics = fit_bt_reference(
            model,
            items,
            ridge=0.1,
            pair_data=pairwise,
            item_order=items,
        )
        if not diagnostics["converged"]:
            raise RuntimeError("real-anchor Bradley--Terry fit did not converge")
        return scores

    abs_by_model = {model: abs_scores(model) for model in MODELS}
    pair_by_model = {model: pair_scores(model) for model in MODELS}

    def auc(scores, pos, neg):
        return sum(
            1 if scores[p] > scores[n] else 0.5 if scores[p] == scores[n] else 0
            for p in pos
            for n in neg
        ) / (len(pos) * len(neg))

    def mean_auc(score_family, pos, neg):
        return st.mean(auc(score_family[model], pos, neg) for model in MODELS)

    absolute_auc = mean_auc(abs_by_model, positives, negatives)
    pairwise_auc = mean_auc(pair_by_model, positives, negatives)
    rng = random.Random(SEED)
    absolute_bs, pairwise_bs, gap_bs = [], [], []
    for _ in range(10000):
        pos = [rng.choice(positives) for _ in positives]
        neg = [rng.choice(negatives) for _ in negatives]
        abs_auc = mean_auc(abs_by_model, pos, neg)
        pair_auc = mean_auc(pair_by_model, pos, neg)
        absolute_bs.append(abs_auc)
        pairwise_bs.append(pair_auc)
        gap_bs.append(pair_auc - abs_auc)
    return {
        "n_items": len(items),
        "n_positive": len(positives),
        "absolute_auc": absolute_auc,
        "pairwise_auc": pairwise_auc,
        "absolute_auc_ci": percentile_interval(absolute_bs),
        "pairwise_auc_ci": percentile_interval(pairwise_bs),
        "gap_ci": percentile_interval(gap_bs),
    }


def draw_figures(frontier, risk_coverage):
    try:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams["pdf.fonttype"] = 42
        matplotlib.rcParams["ps.fonttype"] = 42
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable: numerical results reproduced; figures skipped")
        return

    figure_dir = OUTPUTS / "figures"
    figure_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for elicitation, color, marker in [
        ("pairwise", "#1a6fdf", "^"),
        ("absolute", "#e8590c", "s"),
    ]:
        ax.plot(
            [row["T"] for row in frontier[elicitation]],
            [row["coverage"] for row in frontier[elicitation]],
            marker=marker,
            color=color,
            label=elicitation,
        )
    ax.axhline(0.7, color="#666666", linestyle="--", linewidth=1)
    ax.set_xlabel("Decision granularity T")
    ax.set_ylabel("Selected coverage")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figure_dir / "frontier_reproduced.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for elicitation, color, marker in [
        ("pairwise", "#1a6fdf", "o"),
        ("absolute", "#e8590c", "s"),
    ]:
        row = risk_coverage[elicitation]
        ax.plot(
            row["coverage"],
            row["risk"],
            marker=marker,
            color=color,
            label=f"{elicitation} (AuRC={row['AuRC']:.3f})",
        )
    ax.axhline(ALPHA, color="#777777", linestyle="--", linewidth=1)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Disagreement among selected items")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figure_dir / "risk_coverage_reproduced.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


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


def _load_required_json(path, description):
    """Load a required integrity lock, failing closed when it is absent."""

    if not path.is_file():
        raise FileNotFoundError(
            f"required {description} is missing: {path}"
        )
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def audit_expected(results, expected_path=EXPECTED_RESULTS):
    expected = _load_required_json(expected_path, "expected-results lock")
    failures = []
    for check in expected["checks"]:
        value = results
        try:
            for key in check["path"]:
                value = (
                    value[int(key)]
                    if isinstance(value, (list, tuple))
                    else value[key]
                )
        except (KeyError, IndexError, TypeError):
            failures.append(f"{'.'.join(check['path'])}: path missing")
            continue
        if not math.isclose(
            float(value),
            float(check["expected"]),
            rel_tol=0,
            abs_tol=float(check["tolerance"]),
        ):
            failures.append(
                f"{'.'.join(check['path'])}: {value} != {check['expected']} "
                f"(tol={check['tolerance']})"
            )
    return failures


def audit_bt_comparison(results, bt_path=BT_COMPARISON_LOCK):
    """Cross-check the required BT comparison lock against main results."""

    bt = _load_required_json(bt_path, "BT comparison lock/output")
    failures = []
    if bt.get("primary_pairwise_method") != results.get(
        "primary_pairwise_method"
    ):
        failures.append(
            "BT_COMPARISON.json primary_pairwise_method does not match "
            "outputs/results.json"
        )
    if bt.get("selected_bt_ridge") != results.get("selected_bt_ridge"):
        failures.append(
            "BT_COMPARISON.json selected_bt_ridge does not match "
            "outputs/results.json"
        )
    method_key = (
        "consistent_win"
        if results.get("primary_pairwise_method") == "consistent_win"
        else "ridge_bradley_terry"
    )
    method = bt.get("methods", {}).get(method_key)
    if not isinstance(method, dict):
        failures.append(
            f"BT_COMPARISON.json required method block is missing: {method_key}"
        )
        return failures
    for key in ("coverage", "mass", "rate"):
        if key not in method:
            failures.append(
                f"BT_COMPARISON.json {method_key}.{key} is missing"
            )
            continue
        result_value = results["frontier"]["pairwise"][0][key]
        if not math.isclose(
            float(method[key]),
            float(result_value),
            rel_tol=0,
            abs_tol=1e-6,
        ):
            failures.append(
                f"BT_COMPARISON.json {method_key} {key} does not "
                "match outputs/results.json"
            )
    return failures


def quick_check() -> None:
    """Fast audit of packaged outputs against the locked expected values.

    This mode does not recompute the 200-split Bradley--Terry grid. It is meant
    for readers who want a seconds-level integrity check before running the
    full deterministic reproduction.
    """
    results_path = OUTPUTS / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"{results_path} is missing; run scripts/reproduce.py first."
        )
    with results_path.open(encoding="utf-8") as handle:
        results = json.load(handle)
    failures = audit_expected(results)
    failures.extend(audit_bt_comparison(results))

    if failures:
        print("QUICK CHECK FAILED")
        for failure in failures:
            print(" -", failure)
        raise SystemExit(1)
    print("QUICK CHECK PASS")
    print("results:", results_path)


def write_markdown(results, failures):
    frontier = results["frontier"]
    with (OUTPUTS / "NUMERICAL_AUDIT.md").open("w", encoding="utf-8") as handle:
        handle.write("# Numerical reproduction audit\n\n")
        handle.write("Seed: 20260628. API calls: none.\n\n")
        handle.write("## Firm-panel frontier\n\n")
        handle.write(
            "| T | abs coverage | abs mass | abs rate | "
            "pair coverage | pair mass | pair rate |\n"
        )
        handle.write("|---:|---:|---:|---:|---:|---:|---:|\n")
        for i, tiers in enumerate(TGRID):
            a, p = frontier["absolute"][i], frontier["pairwise"][i]
            handle.write(
                f"| {tiers} | {a['coverage']:.3f} | {a['mass']:.3f} | "
                f"{a['rate']:.3f} | {p['coverage']:.3f} | "
                f"{p['mass']:.3f} | {p['rate']:.3f} |\n"
            )
        handle.write("\n## Headline uncertainty and robustness\n\n")
        handle.write(
            f"- Coverage split intervals: absolute "
            f"{frontier['absolute'][0]['coverage_split_interval']}; "
            f"pairwise {frontier['pairwise'][0]['coverage_split_interval']}.\n"
        )
        handle.write(
            f"- Realized mass strictly above {ALPHA:.2f}: absolute "
            f"{frontier['absolute'][0]['mass_above_alpha_count']}/{SPLITS}; "
            f"primary pairwise "
            f"{frontier['pairwise'][0]['mass_above_alpha_count']}/{SPLITS}. "
            "These seeded-partition frequencies are descriptive, not "
            "tail-probability guarantees.\n"
        )
        vendor = results["vendor_swap"]
        handle.write(
            f"- Pairwise held-out-member disagreement: "
            f"{vendor['pairwise']['certified_flip']:.3f} "
            f"(split interval "
            f"{vendor['pairwise']['certified_flip_split_interval']}); "
            f"unfiltered panel {vendor['pairwise']['panel_flip']:.3f}.\n"
        )
        synthetic = results["synthetic"]
        handle.write(
            f"- Synthetic validity: absolute "
            f"{synthetic['validity_absolute']:.3f}; pairwise "
            f"{synthetic['validity_pairwise']:.3f}. Reliability: "
            f"{synthetic['reliability_absolute']:.3f}/"
            f"{synthetic['reliability_pairwise']:.3f}.\n"
        )
        real = results["real_anchor"]
        handle.write(
            f"- Real-adoption AUC: absolute {real['absolute_auc']:.3f} "
            f"(CI {real['absolute_auc_ci']}); pairwise "
            f"{real['pairwise_auc']:.3f} "
            f"(CI {real['pairwise_auc_ci']}); gap CI {real['gap_ci']}.\n"
        )
        handle.write(
            f"- Primary pairwise method: "
            f"{results['primary_pairwise_method']}; locked BT sensitivity ridge "
            f"{results['selected_bt_ridge']}.\n"
        )
        handle.write("\n## Expected-value checks\n\n")
        if failures:
            handle.write("**FAIL**\n\n")
            for failure in failures:
                handle.write(f"- {failure}\n")
        else:
            handle.write("**PASS: every locked manuscript value matched.**\n")


def write_bt_comparison(comparison):
    path = OUTPUTS / "BT_COMPARISON.md"
    a = comparison["scheme_a"]["frontier"][0]
    b = comparison["scheme_b"]["frontier"][0]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Pairwise scoring comparison\n\n")
        handle.write(
            "Both schemes use identical reference/calibration/test splits and "
            "the same inductive CRC evaluation.\n\n"
        )
        handle.write(
            "| Method | T=2 coverage | Mass | Rate | "
            "Held-out-member disagreement |\n"
        )
        handle.write("|---|---:|---:|---:|---:|\n")
        handle.write(
            f"| A: consistent-win | {a['coverage']:.4f} | {a['mass']:.4f} | "
            f"{a['rate']:.4f} | {comparison['vendor_a']['certified_flip']:.4f} |\n"
        )
        handle.write(
            f"| B: ridge Bradley--Terry | {b['coverage']:.4f} | "
            f"{b['mass']:.4f} | {b['rate']:.4f} | "
            f"{comparison['vendor_b']['certified_flip']:.4f} |\n\n"
        )
        handle.write(
            f"Locked BT sensitivity ridge: `{comparison['selected_bt_ridge']}`. "
            f"Primary method: `{comparison['primary_pairwise_method']}`. "
            "The method role is fixed without inspecting evaluation outcomes.\n\n"
        )
        handle.write("## Ridge sensitivity\n\n")
        handle.write("| Ridge | T=2 coverage | Mass | All fits converged |\n")
        handle.write("|---:|---:|---:|:---:|\n")
        for ridge, row in comparison["bt_ridge_sensitivity"].items():
            handle.write(
                f"| {ridge} | {row['coverage_T2']:.4f} | "
                f"{row['mass_T2']:.4f} | {row['all_converged']} |\n"
            )
        handle.write("\n## Analysis roles\n\n")
        for name, value in comparison["analysis_roles"].items():
            handle.write(f"- {name}: **{value}**\n")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Reproduce or quickly audit the anonymous KDD results."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Skip expensive recomputation and verify packaged outputs against "
            "locked expected values."
        ),
    )
    args = parser.parse_args(argv)
    # Check immutable locks before either the quick audit or the expensive
    # full recomputation. Missing locks are an integrity failure, not a reason
    # to skip validation.
    _load_required_json(EXPECTED_RESULTS, "expected-results lock")
    _load_required_json(BT_COMPARISON_LOCK, "BT comparison lock/output")
    if args.quick:
        quick_check()
        return

    started = time.time()
    log("starting full deterministic reproduction")
    log("absolute-scoring CRC grid")
    absolute = run_inductive_scheme("absolute")
    log("pairwise scoring comparison and Bradley--Terry ridge grid")
    comparison = compare_pairwise_schemes()
    primary_pairwise = (
        comparison["scheme_b"]
        if comparison["primary_pairwise_method"] == "bradley_terry"
        else comparison["scheme_a"]
    )
    frontier = {
        "absolute": absolute["frontier"],
        "pairwise": primary_pairwise["frontier"],
    }
    risk_coverage = {
        "absolute": absolute["risk_coverage"],
        "pairwise": primary_pairwise["risk_coverage"],
    }
    selected_ridge = comparison["selected_bt_ridge"]
    vendor_pairwise = (
        comparison["vendor_b"]
        if comparison["primary_pairwise_method"] == "bradley_terry"
        else comparison["vendor_a"]
    )
    results = {
        "input_counts": {
            "firms": N,
            "models": len(MODELS),
            "absolute_calls": len(ABS),
            "pairwise_calls": len(PAIR),
        },
        "protocol": {
            "splits": SPLITS,
            "reference_items": N // 3,
            "calibration_items": N // 3,
            "test_items": N - 2 * (N // 3),
        },
        "primary_pairwise_method": comparison["primary_pairwise_method"],
        "selected_bt_ridge": selected_ridge,
        "pairwise_comparison": comparison,
        "frontier": frontier,
        "unanimity": {
            "absolute": absolute["unanimity"],
            "pairwise": primary_pairwise["unanimity"],
        },
        "unique_majority": {
            "absolute": absolute["unique_majority"],
            "pairwise": primary_pairwise["unique_majority"],
        },
        "no_certification_rate": {
            "absolute": absolute["no_certification_rate"],
            "pairwise": primary_pairwise["no_certification_rate"],
        },
        "vendor_swap": {
            "absolute": inductive_vendor_swap("absolute"),
            "pairwise": vendor_pairwise,
        },
        "risk_coverage": risk_coverage,
        "synthetic": synthetic_check(),
        "real_anchor": real_anchor_check(),
    }
    log("writing outputs and figures")
    rounded = round_nested(results)
    with (OUTPUTS / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(rounded, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    failures = audit_expected(results)
    failures.extend(audit_bt_comparison(results))
    write_markdown(results, failures)
    write_bt_comparison(comparison)
    # Render from the same rounded payload that is archived in results.json so
    # the PDF figures are byte-reproducible from the packaged numerical record.
    draw_figures(rounded["frontier"], rounded["risk_coverage"])
    if failures:
        print("REPRODUCTION FAILED")
        for failure in failures:
            print(" -", failure)
        raise SystemExit(1)
    print("REPRODUCTION PASS")
    print("results:", OUTPUTS / "results.json")
    print("audit:", OUTPUTS / "NUMERICAL_AUDIT.md")
    print(f"elapsed_seconds: {time.time() - started:.1f}")


if __name__ == "__main__":
    main()
