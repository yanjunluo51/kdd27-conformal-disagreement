#!/usr/bin/env python3
"""Run the frozen-data extensions and robustness analyses.

This module imports the locked reproduction implementation but writes only to
``outputs/extended_experiments.*``. It performs no API calls.
"""

from __future__ import annotations

import json
import hashlib
import math
import random
import statistics as st
from itertools import combinations

import reproduce as base


OUT_JSON = base.OUTPUTS / "extended_experiments.json"
OUT_MD = base.OUTPUTS / "EXTENDED_EXPERIMENTS.md"
EXPECTED = base.ROOT / "expected_extended_results.json"
RIDGE = 0.1
K_GRID = [4, 8, 12, 16, 25]
ALLOCATIONS = [(15, 30, 30), (20, 30, 25), (25, 25, 25),
               (30, 25, 20), (35, 20, 20)]
REFERENCE_ONLY_SIZES = [15, 20, 25]
FIRM_STRATA = {
    row["item_id"]: row["sampling_stratum"] for row in base.firm_rows
}


def custom_split(items, repetition, sizes, seed=base.SEED):
    """Create a deterministic disjoint reference/calibration/test split."""

    if len(sizes) != 3 or sum(sizes) != len(items) or min(sizes) <= 0:
        raise ValueError("sizes must be three positive integers summing to N")
    shuffled = list(items)
    random.Random(seed + repetition).shuffle(shuffled)
    n_reference, n_calibration, _ = sizes
    reference = shuffled[:n_reference]
    calibration = shuffled[n_reference:n_reference + n_calibration]
    test = shuffled[n_reference + n_calibration:]
    assert not (set(reference) & set(calibration))
    assert not (set(reference) & set(test))
    assert not (set(calibration) & set(test))
    return reference, calibration, test


def stratum_balanced_split(items, repetition, strata=FIRM_STRATA,
                            seed=base.SEED):
    """Return a deterministic 25/25/25 split balanced over three strata.

    Each sampling stratum contains 25 firms.  The indivisible remainder is
    rotated across reference, calibration, and test, so every set receives
    8 or 9 firms per stratum and exactly 25 firms in total.  This split is a
    design-sensitivity diagnostic, not a replacement population assumption.
    """

    groups = {}
    for item in items:
        groups.setdefault(strata[item], []).append(item)
    if len(groups) != 3 or any(len(group) != 25 for group in groups.values()):
        raise ValueError("balanced split requires three strata of 25 items")

    partitions = [[], [], []]
    offset = repetition % 3
    for stratum_index, label in enumerate(sorted(groups)):
        group = list(groups[label])
        random.Random(seed + 1000 * (stratum_index + 1) + repetition).shuffle(
            group
        )
        extra_partition = (stratum_index + offset) % 3
        sizes = [8, 8, 8]
        sizes[extra_partition] = 9
        start = 0
        for partition_index, size in enumerate(sizes):
            partitions[partition_index].extend(group[start:start + size])
            start += size

    reference, calibration, test = partitions
    assert (len(reference), len(calibration), len(test)) == (25, 25, 25)
    assert not (set(reference) & set(calibration))
    assert not (set(reference) & set(test))
    assert not (set(calibration) & set(test))
    assert set(items) == set(reference) | set(calibration) | set(test)
    return reference, calibration, test


def _scorable_tier_maps(score_sets, items_name, items, models):
    """Return tiers only for items scored by every model in the panel."""

    forced_abstention = {
        item
        for item in items
        if any(score_sets[items_name][model].get(item) is None for model in models)
    }
    scorable = [item for item in items if item not in forced_abstention]
    maps = {}
    for model in models:
        boundaries = base.tier_boundaries(score_sets["reference"][model], 2)
        maps[model] = {
            item: base.assign_tier(score_sets[items_name][model][item], boundaries)
            for item in scorable
        }
    return maps, scorable, forced_abstention


def binary_metrics(
    score_sets,
    calibration,
    test,
    models=base.MODELS,
    force_abstain_unscorable=False,
):
    """Apply binary CRC, optionally forcing unscorable sparse items to abstain."""

    calibration_tiers, scorable_calibration, forced_calibration = (
        _scorable_tier_maps(score_sets, "calibration", calibration, models)
    )
    test_tiers, scorable_test, forced_test = _scorable_tier_maps(
        score_sets, "test", test, models
    )
    if (forced_calibration or forced_test) and not force_abstain_unscorable:
        raise ValueError(
            "unscorable target encountered outside an explicit forced-abstention "
            "diagnostic"
        )
    calibration_u = base.instability_from_tiers(
        calibration_tiers, scorable_calibration, models=models
    )
    test_u = base.instability_from_tiers(
        test_tiers, scorable_test, models=models
    )
    # Instability one is outside every candidate grid and is therefore a
    # fail-closed sentinel: the item is never selected and contributes zero
    # disagreement mass while remaining in the coverage denominator.
    calibration_u.update({item: 1.0 for item in forced_calibration})
    test_u.update({item: 1.0 for item in forced_test})
    threshold = base.crc_threshold(
        calibration_u,
        candidates=base.lomo_instability_support(len(models), 2),
    )
    metrics = base.evaluate_threshold(test_u, threshold)
    metrics["threshold"] = threshold
    metrics["calibration_forced_abstention_items"] = len(forced_calibration)
    metrics["test_forced_abstention_items"] = len(forced_test)
    metrics["test_scorable_fraction"] = len(scorable_test) / len(test)
    return metrics


def _summarize(rows):
    result = base._summarize_metric_rows(rows)
    result["splits"] = len(rows)
    return result


def vendor_observations(
    score_sets,
    calibration,
    test,
    models=base.MODELS,
    force_abstain_unscorable=False,
):
    """Return held-out-model disagreement observations for one fitted split.

    The statistic compares the held-out tier with the retained committee's
    strict-majority tier. Sparse items missing any model score are therefore
    forced to abstain. The unfiltered disagreement is computed only over fully
    scorable items and is accompanied by its scorable fraction. Legacy JSON
    keys retain ``*_flip`` for backward compatibility.
    """

    calibration_tiers, scorable_calibration, forced_calibration = (
        _scorable_tier_maps(score_sets, "calibration", calibration, models)
    )
    test_tiers, scorable_test, forced_test = _scorable_tier_maps(
        score_sets, "test", test, models
    )
    if (forced_calibration or forced_test) and not force_abstain_unscorable:
        raise ValueError(
            "unscorable target encountered outside an explicit forced-abstention "
            "diagnostic"
        )
    observations = []
    for held_out in models:
        retained = [model for model in models if model != held_out]
        calibration_u, _ = base.binary_majority_instability(
            calibration_tiers, scorable_calibration, retained
        )
        test_u, test_consensus = base.binary_majority_instability(
            test_tiers, scorable_test, retained
        )
        calibration_u.update({item: 1.0 for item in forced_calibration})
        test_u.update({item: 1.0 for item in forced_test})
        threshold = base.crc_threshold(
            calibration_u, candidates=(0.0, 1.0 / 3.0)
        )
        certified = (
            []
            if threshold is None
            else [item for item in scorable_test if test_u[item] <= threshold]
        )
        observations.append({
            "certified_flip": (
                st.mean(
                    test_tiers[held_out][item] != test_consensus[item]
                    for item in certified
                )
                if certified else None
            ),
            "panel_flip": (
                st.mean(
                    test_tiers[held_out][item] != test_consensus[item]
                    for item in scorable_test
                )
                if scorable_test else None
            ),
            "panel_scorable_fraction": len(scorable_test) / len(test),
            "certified_coverage": len(certified) / len(test),
            "empty": threshold is None,
        })
    return observations


def summarize_vendor(observations):
    certified_flips = [
        row["certified_flip"]
        for row in observations
        if row["certified_flip"] is not None
    ]
    panel_flips = [
        row["panel_flip"] for row in observations if row["panel_flip"] is not None
    ]
    return {
        "certified_flip": (
            st.mean(certified_flips) if certified_flips else 0.0
        ),
        "panel_flip": st.mean(panel_flips) if panel_flips else None,
        "panel_scorable_fraction": st.mean(
            row["panel_scorable_fraction"] for row in observations
        ),
        "certified_coverage": st.mean(
            row["certified_coverage"] for row in observations
        ),
        "empty_certificate_frequency": st.mean(
            row["empty"] for row in observations
        ),
        "certified_flip_split_interval": (
            base.percentile_interval(certified_flips)
            if certified_flips else (0.0, 0.0)
        ),
    }


def sparse_anchor_experiment(splits=base.SPLITS):
    """Vary only target-to-reference anchors, keeping reference fit fixed."""

    rows = {k: [] for k in K_GRID}
    failed_scorable_fits = {k: 0 for k in K_GRID}
    unscorable_fits = {k: 0 for k in K_GRID}
    vendor = {k: [] for k in K_GRID}
    for repetition in range(splits):
        reference, calibration, test = base.three_way_split(
            base.FIRMS, repetition
        )
        shuffled_anchors = list(reference)
        random.Random(base.SEED + 100000 + repetition).shuffle(
            shuffled_anchors
        )
        reference_fits = {}
        for model in base.MODELS:
            abilities, diagnostics = base.fit_bt_reference(
                model, reference, ridge=RIDGE
            )
            reference_fits[model] = abilities
            if not diagnostics["converged"]:
                raise RuntimeError("reference BT did not converge")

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
            rows[k].append(binary_metrics(
                score_sets,
                calibration,
                test,
                force_abstain_unscorable=True,
            ))
            vendor[k].extend(
                vendor_observations(
                    score_sets,
                    calibration,
                    test,
                    force_abstain_unscorable=True,
                )
            )

    output = []
    n_reference = len(base.FIRMS) // 3
    n_targets = len(base.FIRMS) - n_reference
    total_target_model_fits = splits * len(base.MODELS) * n_targets
    for k in K_GRID:
        reference_calls = (
            2 * len(base.MODELS) * math.comb(n_reference, 2)
        )
        target_calls = 2 * len(base.MODELS) * n_targets * k
        output.append({
            "anchors": k,
            "deployment_calls": reference_calls + target_calls,
            "multiplier_vs_absolute": (
                (reference_calls + target_calls) / len(base.ABS)
            ),
            **_summarize(rows[k]),
            "vendor_swap": summarize_vendor(vendor[k]),
            "total_target_model_fits": total_target_model_fits,
            "unscorable_target_model_fits": unscorable_fits[k],
            "scorable_target_model_fits": (
                total_target_model_fits - unscorable_fits[k]
            ),
            "all_scorable_target_fits_converged": failed_scorable_fits[k] == 0,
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
        })
    return output


def allocation_sensitivity(splits=base.SPLITS):
    output = []
    for sizes in ALLOCATIONS:
        rows = []
        fit_flags = []
        for repetition in range(splits):
            reference, calibration, test = custom_split(
                base.FIRMS, repetition, sizes
            )
            score_sets, diagnostics = base._score_inductive_split(
                "bradley_terry", reference, calibration, test, ridge=RIDGE
            )
            rows.append(binary_metrics(score_sets, calibration, test))
            fit_flags.extend(row["converged"] for row in diagnostics)
        output.append({
            "reference": sizes[0],
            "calibration": sizes[1],
            "test": sizes[2],
            "finite_sample_correction": 1 / (sizes[1] + 1),
            **_summarize(rows),
            "all_fits_converged": all(fit_flags),
            "failed_fits": sum(not flag for flag in fit_flags),
        })
    return output


def nested_reference_subsets(reference, repetition,
                             sizes=REFERENCE_ONLY_SIZES):
    """Return deterministic nested subsets of one frozen reference split."""

    if not sizes or min(sizes) <= 0 or max(sizes) > len(reference):
        raise ValueError("reference subset sizes must lie within the split")
    shuffled = list(reference)
    random.Random(base.SEED + 300000 + repetition).shuffle(shuffled)
    return {size: shuffled[:size] for size in sorted(set(sizes))}


def _binary_selection_signature(score_sets, calibration, test):
    """Return binary CRC metrics, selected items, and frozen boundaries."""

    calibration_tiers = base._tier_maps_from_reference(
        score_sets, "calibration", 2
    )
    test_tiers = base._tier_maps_from_reference(score_sets, "test", 2)
    calibration_u = base.instability_from_tiers(
        calibration_tiers, calibration
    )
    test_u = base.instability_from_tiers(test_tiers, test)
    threshold = base.crc_threshold(
        calibration_u,
        candidates=base.lomo_instability_support(len(base.MODELS), 2),
    )
    metrics = base.evaluate_threshold(test_u, threshold)
    metrics["threshold"] = threshold
    selected = {
        item for item in test
        if threshold is not None and test_u[item] <= threshold
    }
    boundaries = {
        model: base.tier_boundaries(score_sets["reference"][model], 2)[0]
        for model in base.MODELS
    }
    return metrics, selected, boundaries


def reference_only_sensitivity(splits=base.SPLITS):
    """Vary only the reference subset while holding calibration/test fixed.

    For each archived 25/25/25 partition, the 15- and 20-item reference sets
    are nested deterministic subsets of the original 25 reference items.
    Calibration and test membership never changes within a repetition.
    """

    results = {}
    for scheme in ("absolute", "consistent_win"):
        rows = {size: [] for size in REFERENCE_ONLY_SIZES}
        jaccards = {size: [] for size in REFERENCE_ONLY_SIZES}
        boundary_shifts = {size: [] for size in REFERENCE_ONLY_SIZES}
        for repetition in range(splits):
            reference, calibration, test = base.three_way_split(
                base.FIRMS, repetition
            )
            subsets = nested_reference_subsets(reference, repetition)
            signatures = {}
            for size, subset in subsets.items():
                score_sets, _ = base._score_inductive_split(
                    scheme, subset, calibration, test
                )
                signatures[size] = _binary_selection_signature(
                    score_sets, calibration, test
                )

            _, full_selected, full_boundaries = signatures[max(subsets)]
            for size in REFERENCE_ONLY_SIZES:
                metrics, selected, boundaries = signatures[size]
                rows[size].append(metrics)
                union = selected | full_selected
                jaccards[size].append(
                    len(selected & full_selected) / len(union) if union else 1.0
                )
                boundary_shifts[size].append(st.mean(
                    abs(boundaries[model] - full_boundaries[model])
                    for model in base.MODELS
                ))

        results[scheme] = []
        for size in REFERENCE_ONLY_SIZES:
            results[scheme].append({
                "reference": size,
                "calibration": 25,
                "test": 25,
                **_summarize(rows[size]),
                "selected_set_jaccard_vs_R25": st.mean(jaccards[size]),
                "selected_set_jaccard_interval": base.percentile_interval(
                    jaccards[size]
                ),
                "mean_abs_boundary_shift_vs_R25": st.mean(
                    boundary_shifts[size]
                ),
                "boundary_shift_interval": base.percentile_interval(
                    boundary_shifts[size]
                ),
            })
    return results


def stratum_balanced_sensitivity(splits=base.SPLITS):
    """Compare primary random splits with sampling-stratum-balanced splits."""

    results = {}
    for scheme, ridge in [("absolute", 0.01), ("bradley_terry", RIDGE)]:
        rows = []
        fit_flags = []
        compositions = []
        for repetition in range(splits):
            reference, calibration, test = stratum_balanced_split(
                base.FIRMS, repetition
            )
            score_sets, diagnostics = base._score_inductive_split(
                scheme, reference, calibration, test, ridge=ridge
            )
            rows.append(binary_metrics(score_sets, calibration, test))
            fit_flags.extend(row["converged"] for row in diagnostics)
            compositions.append([
                {
                    label: sum(FIRM_STRATA[item] == label for item in part)
                    for label in sorted(set(FIRM_STRATA.values()))
                }
                for part in (reference, calibration, test)
            ])
        results[scheme] = {
            **_summarize(rows),
            "all_fits_converged": all(fit_flags) if fit_flags else True,
            "failed_fits": sum(not flag for flag in fit_flags),
            "all_cells_between_8_and_9": all(
                count in {8, 9}
                for split in compositions
                for partition in split
                for count in partition.values()
            ),
        }
    return results


def _raw_pair_observations(model, items, pair_data=base.PAIR,
                           item_order=base.FIRMS):
    """Return (canonical-left, right, left-won, position-sign) observations."""

    observations = []
    for item_a, item_b in combinations(items, 2):
        left, right = base._ordered_pair(item_a, item_b, item_order)
        for order, position_sign in [("o1", 1.0), ("o2", -1.0)]:
            winner = pair_data[f"{model}|{left}|{right}|{order}"]
            observations.append(
                (left, right, winner == left, position_sign)
            )
    return observations


def fit_order_aware_reference(
    model,
    reference,
    ridge=RIDGE,
    position_ridge=RIDGE,
    pair_data=base.PAIR,
    item_order=base.FIRMS,
    tolerance=1e-6,
    max_iterations=400,
):
    """Fit BT abilities and a displayed-first position coefficient."""

    reference = list(reference)
    observations = _raw_pair_observations(
        model, reference, pair_data=pair_data, item_order=item_order
    )
    abilities = {item: 0.0 for item in reference}
    delta = 0.0
    converged = False
    max_step = math.inf
    for iteration in range(1, max_iterations + 1):
        max_step = 0.0
        for item in reference:
            gradient = -ridge * abilities[item]
            information = ridge
            for left, right, left_won, sign in observations:
                if item not in (left, right):
                    continue
                eta = abilities[left] - abilities[right] + sign * delta
                probability = base._sigmoid(eta)
                derivative = 1.0 if item == left else -1.0
                gradient += derivative * (left_won - probability)
                information += probability * (1 - probability)
            step = max(-2.0, min(2.0, gradient / information))
            abilities[item] += step
            max_step = max(max_step, abs(step))

        gradient = -position_ridge * delta
        information = position_ridge
        for left, right, left_won, sign in observations:
            eta = abilities[left] - abilities[right] + sign * delta
            probability = base._sigmoid(eta)
            gradient += sign * (left_won - probability)
            information += probability * (1 - probability)
        delta_step = max(-2.0, min(2.0, gradient / information))
        delta += delta_step
        max_step = max(max_step, abs(delta_step))
        mean_ability = st.mean(abilities.values())
        abilities = {
            item: value - mean_ability
            for item, value in abilities.items()
        }
        if max_step < tolerance:
            converged = True
            break
    return abilities, delta, {
        "converged": converged,
        "iterations": iteration,
        "max_step": max_step,
        "observations": len(observations),
    }


def score_order_aware_targets(
    model,
    reference_abilities,
    position_effect,
    targets,
    ridge=RIDGE,
    pair_data=base.PAIR,
    item_order=base.FIRMS,
    tolerance=1e-7,
    max_iterations=100,
):
    """Score targets using both orders and a frozen position coefficient."""

    scores = {}
    converged_flags = []
    for target in targets:
        observations = []
        for anchor, anchor_theta in reference_abilities.items():
            left, right = base._ordered_pair(target, anchor, item_order)
            for order in ("o1", "o2"):
                winner = pair_data[f"{model}|{left}|{right}|{order}"]
                target_first = (
                    (order == "o1" and target == left)
                    or (order == "o2" and target == right)
                )
                observations.append(
                    (anchor_theta, winner == target, 1.0 if target_first else -1.0)
                )
        theta = 0.0
        converged = False
        for iteration in range(1, max_iterations + 1):
            gradient = -ridge * theta
            information = ridge
            for anchor_theta, target_won, position_sign in observations:
                eta = theta - anchor_theta + position_sign * position_effect
                probability = base._sigmoid(eta)
                gradient += target_won - probability
                information += probability * (1 - probability)
            step = max(-5.0, min(5.0, gradient / information))
            theta += step
            if abs(step) < tolerance:
                converged = True
                break
        scores[target] = theta
        converged_flags.append(converged)
    return scores, {
        "converged": all(converged_flags),
        "failed_targets": sum(not flag for flag in converged_flags),
    }


def pair_consistency_diagnostics():
    rows = {}
    for model in base.MODELS:
        total = 0
        consistent = 0
        first_position_wins = 0
        for left, right in combinations(base.FIRMS, 2):
            left, right = base._ordered_pair(left, right, base.FIRMS)
            winner_one = base.PAIR[f"{model}|{left}|{right}|o1"]
            winner_two = base.PAIR[f"{model}|{left}|{right}|o2"]
            total += 1
            consistent += winner_one == winner_two
            first_position_wins += winner_one == left
            first_position_wins += winner_two == right
        rows[model] = {
            "unordered_pairs": total,
            "consistent_pairs": consistent,
            "retention_rate": consistent / total,
            "displayed_first_win_rate": first_position_wins / (2 * total),
        }
    return rows


def order_aware_experiment(splits=base.SPLITS):
    rows = []
    vendor = []
    reference_deltas = {model: [] for model in base.MODELS}
    fit_flags = []
    for repetition in range(splits):
        reference, calibration, test = base.three_way_split(
            base.FIRMS, repetition
        )
        score_sets = {"reference": {}, "calibration": {}, "test": {}}
        for model in base.MODELS:
            abilities, delta, reference_diagnostics = (
                fit_order_aware_reference(model, reference)
            )
            calibration_scores, calibration_diagnostics = (
                score_order_aware_targets(
                    model, abilities, delta, calibration
                )
            )
            test_scores, test_diagnostics = score_order_aware_targets(
                model, abilities, delta, test
            )
            score_sets["reference"][model] = abilities
            score_sets["calibration"][model] = calibration_scores
            score_sets["test"][model] = test_scores
            reference_deltas[model].append(delta)
            fit_flags.extend([
                reference_diagnostics["converged"],
                calibration_diagnostics["converged"],
                test_diagnostics["converged"],
            ])
        rows.append(binary_metrics(score_sets, calibration, test))
        vendor.extend(vendor_observations(score_sets, calibration, test))
    return {
        **_summarize(rows),
        "vendor_swap": summarize_vendor(vendor),
        "position_effect_by_model": {
            model: {
                "mean_log_odds": st.mean(values),
                "split_interval": base.percentile_interval(values),
                "mean_first_position_odds_ratio": math.exp(st.mean(values)),
            }
            for model, values in reference_deltas.items()
        },
        "pair_consistency": pair_consistency_diagnostics(),
        "all_fits_converged": all(fit_flags),
        "failed_fits": sum(not flag for flag in fit_flags),
    }


def crc_monte_carlo(repetitions=5000, test_size=200):
    """Empirically check expected certified mass under exchangeability."""

    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    distributions = {
        "low_instability": [0.55, 0.25, 0.12, 0.06, 0.02],
        "uniform": [0.20] * 5,
        "high_instability": [0.10, 0.15, 0.20, 0.25, 0.30],
    }
    rows = []
    for distribution_index, (name, probabilities) in enumerate(
        distributions.items()
    ):
        for n_calibration in [25, 50]:
            for alpha in [0.05, 0.10, 0.20]:
                rng = random.Random(
                    base.SEED + 1000 * distribution_index
                    + 100 * n_calibration + int(alpha * 100)
                )
                masses = []
                coverages = []
                for _ in range(repetitions):
                    calibration = rng.choices(
                        grid, weights=probabilities, k=n_calibration
                    )
                    test = rng.choices(
                        grid, weights=probabilities, k=test_size
                    )
                    threshold = base.crc_threshold(
                        dict(enumerate(calibration)),
                        alpha=alpha,
                        candidates=grid,
                    )
                    metrics = base.evaluate_threshold(
                        dict(enumerate(test)), threshold
                    )
                    masses.append(metrics["mass"])
                    coverages.append(metrics["coverage"])
                mean_mass = st.mean(masses)
                standard_error = st.stdev(masses) / math.sqrt(repetitions)
                rows.append({
                    "distribution": name,
                    "calibration_n": n_calibration,
                    "test_n": test_size,
                    "alpha": alpha,
                    "mean_test_mass": mean_mass,
                    "mc_standard_error": standard_error,
                    "upper_three_se": mean_mass + 3 * standard_error,
                    "mean_coverage": st.mean(coverages),
                    "three_se_below_alpha": (
                        mean_mass + 3 * standard_error <= alpha
                    ),
                })
    return {
        "repetitions": repetitions,
        "rows": rows,
        "all_three_se_checks_pass": all(
            row["three_se_below_alpha"] for row in rows
        ),
    }


def _average_ranks(scores):
    ordered = sorted(scores, key=scores.get, reverse=True)
    ranks = {}
    position = 0
    while position < len(ordered):
        end = position + 1
        while (
            end < len(ordered)
            and scores[ordered[end]] == scores[ordered[position]]
        ):
            end += 1
        average_rank = (position + end - 1) / 2
        for item in ordered[position:end]:
            ranks[item] = average_rank
        position = end
    return ranks


def _rank_correlation(scores_a, scores_b):
    ranks_a = _average_ranks(scores_a)
    ranks_b = _average_ranks(scores_b)
    return base.spearman(ranks_a, ranks_b)


def _top_half(scores):
    count = math.ceil(len(scores) / 2)
    return set(sorted(scores, key=lambda item: (-scores[item], item))[:count])


def _jaccard(left, right):
    return len(left & right) / len(left | right)


def prompt_temperature_robustness():
    raw = base.load_json("absolute_prompt_robustness.json")
    prompts = ["V1_0to10", "V2_0to100", "V3_rubric"]
    temperatures = ["0.0", "0.7"]
    items = sorted(
        {key.split("|")[1] for key in raw},
        key=lambda value: int(value),
    )
    configurations = [
        (prompt, temperature)
        for prompt in prompts
        for temperature in temperatures
    ]
    by_model = {}
    for model in base.MODELS:
        score_maps = {
            (prompt, temperature): {
                item: raw[f"{model}|{item}|{prompt}|{temperature}"]
                for item in items
            }
            for prompt, temperature in configurations
        }

        def compare(config_pairs):
            correlations = []
            overlaps = []
            for left, right in config_pairs:
                correlations.append(
                    _rank_correlation(score_maps[left], score_maps[right])
                )
                overlaps.append(
                    _jaccard(
                        _top_half(score_maps[left]),
                        _top_half(score_maps[right]),
                    )
                )
            return {
                "mean_spearman": st.mean(correlations),
                "min_spearman": min(correlations),
                "mean_top_half_jaccard": st.mean(overlaps),
                "min_top_half_jaccard": min(overlaps),
            }

        all_pairs = list(combinations(configurations, 2))
        temperature_pairs = [
            ((prompt, "0.0"), (prompt, "0.7")) for prompt in prompts
        ]
        prompt_pairs = [
            ((left, temperature), (right, temperature))
            for temperature in temperatures
            for left, right in combinations(prompts, 2)
        ]
        by_model[model] = {
            "all_configuration_pairs": compare(all_pairs),
            "temperature_only": compare(temperature_pairs),
            "prompt_only": compare(prompt_pairs),
        }

    categories = [
        "all_configuration_pairs", "temperature_only", "prompt_only"
    ]
    aggregate = {
        category: {
            metric: st.mean(
                by_model[model][category][metric] for model in base.MODELS
            )
            for metric in [
                "mean_spearman", "min_spearman",
                "mean_top_half_jaccard", "min_top_half_jaccard",
            ]
        }
        for category in categories
    }
    return {
        "items": len(items),
        "outputs": len(raw),
        "by_model": by_model,
        "aggregate_across_models": aggregate,
    }


def paired_split_contrasts(splits=base.SPLITS):
    differences = {key: [] for key in ["coverage", "mass", "rate"]}
    for repetition in range(splits):
        reference, calibration, test = base.three_way_split(
            base.FIRMS, repetition
        )
        absolute_scores, _ = base._score_inductive_split(
            "absolute", reference, calibration, test
        )
        pairwise_scores, _ = base._score_inductive_split(
            "consistent_win", reference, calibration, test
        )
        absolute = binary_metrics(
            absolute_scores, calibration, test
        )
        pairwise = binary_metrics(
            pairwise_scores, calibration, test
        )
        for key in differences:
            differences[key].append(pairwise[key] - absolute[key])
    return {
        key: {
            "mean_pairwise_minus_absolute": st.mean(values),
            "split_interval": base.percentile_interval(values),
            "fraction_positive": sum(value > 0 for value in values) / len(values),
            "fraction_zero": sum(value == 0 for value in values) / len(values),
        }
        for key, values in differences.items()
    }


def leakage_stress_test(splits=base.SPLITS):
    """Test whether a test-batch score shift can alter calibration decisions.

    The frozen reference map and calibrated threshold are independent of test
    scores by construction; selections for the perturbed test items themselves
    need not be invariant.  The comparator instead learns tier boundaries from
    reference, calibration, and test scores jointly, then applies a large shift
    to one test-side model at a time.  This is an adversarial batch-dependence
    check, not a deployment-distribution simulation.
    """

    def tier_maps(scores, items, boundaries):
        return {
            model: {
                item: base.assign_tier(scores[model][item], boundaries[model])
                for item in items
            }
            for model in base.MODELS
        }

    output = {}
    support = base.lomo_instability_support(len(base.MODELS), 2)
    for scheme in ("absolute", "consistent_win"):
        changed_tiers = 0
        changed_thresholds = 0
        selected_differences = []
        comparisons = 0
        for repetition in range(splits):
            reference, calibration, test = base.three_way_split(
                base.FIRMS, repetition
            )
            score_sets, _ = base._score_inductive_split(
                scheme, reference, calibration, test
            )
            combined = {
                model: {
                    **score_sets["reference"][model],
                    **score_sets["calibration"][model],
                    **score_sets["test"][model],
                }
                for model in base.MODELS
            }
            boundaries = {
                model: base.tier_boundaries(combined[model], 2)
                for model in base.MODELS
            }
            calibration_tiers = tier_maps(
                score_sets["calibration"], calibration, boundaries
            )
            test_tiers = tier_maps(score_sets["test"], test, boundaries)
            calibration_u = base.instability_from_tiers(
                calibration_tiers, calibration
            )
            test_u = base.instability_from_tiers(test_tiers, test)
            threshold = base.crc_threshold(
                calibration_u, candidates=support
            )
            selected = {item for item in test if test_u[item] <= threshold}

            for shifted_model in base.MODELS:
                shifted = {model: dict(values) for model, values in combined.items()}
                values = list(shifted[shifted_model].values())
                shift = 10.0 * (max(values) - min(values) + 1.0)
                for item in test:
                    shifted[shifted_model][item] += shift
                shifted_boundaries = {
                    model: base.tier_boundaries(shifted[model], 2)
                    for model in base.MODELS
                }
                shifted_calibration_tiers = tier_maps(
                    score_sets["calibration"], calibration, shifted_boundaries
                )
                shifted_test_scores = {
                    model: dict(score_sets["test"][model])
                    for model in base.MODELS
                }
                for item in test:
                    shifted_test_scores[shifted_model][item] += shift
                shifted_test_tiers = tier_maps(
                    shifted_test_scores, test, shifted_boundaries
                )
                shifted_calibration_u = base.instability_from_tiers(
                    shifted_calibration_tiers, calibration
                )
                shifted_test_u = base.instability_from_tiers(
                    shifted_test_tiers, test
                )
                shifted_threshold = base.crc_threshold(
                    shifted_calibration_u, candidates=support
                )
                shifted_selected = {
                    item
                    for item in test
                    if shifted_test_u[item] <= shifted_threshold
                }
                comparisons += 1
                changed_tiers += shifted_calibration_tiers != calibration_tiers
                changed_thresholds += shifted_threshold != threshold
                selected_differences.append(
                    len(selected ^ shifted_selected) / len(test)
                )
        output[scheme] = {
            "split_model_perturbations": comparisons,
            "frozen_threshold_change_rate": 0.0,
            "joint_rank_calibration_tier_change_rate": changed_tiers / comparisons,
            "joint_rank_threshold_change_rate": changed_thresholds / comparisons,
            "joint_rank_selected_symmetric_difference": st.mean(
                selected_differences
            ),
        }
    return output


def call_matched_experiment(splits=base.SPLITS):
    """Compare 300 absolute calls with a 296-call pairwise design.

    The pairwise design uses two reference items and one hash-randomized,
    single-presentation target-to-anchor comparison per model.  Its complement
    orientation is reported as a position sensitivity.  This intentionally
    austere design isolates the call-budget boundary; it is not the primary
    counterbalanced protocol.
    """

    def split(repetition):
        items = list(base.FIRMS)
        random.Random(base.SEED + 700000 + repetition).shuffle(items)
        return items[:2], items[2:38], items[38:]

    def single_winner(model, left, right, complement=False):
        first, second = base._ordered_pair(left, right, base.FIRMS)
        digest = hashlib.sha256(
            f"budget-v1|{first}|{second}".encode()
        ).digest()
        first_order = bool(digest[0] & 1) ^ complement
        order = "o1" if first_order else "o2"
        return base.PAIR[f"{model}|{first}|{second}|{order}"]

    rows = {
        "absolute": [],
        "pairwise_hash_orientation": [],
        "pairwise_complement_orientation": [],
    }
    flips = {name: [] for name in rows}
    for repetition in range(splits):
        reference, calibration, test = split(repetition)
        score_sets = {
            "absolute": {"reference": {}, "calibration": {}, "test": {}},
            "pairwise_hash_orientation": {
                "reference": {}, "calibration": {}, "test": {}
            },
            "pairwise_complement_orientation": {
                "reference": {}, "calibration": {}, "test": {}
            },
        }
        for model in base.MODELS:
            for group, items in (
                ("reference", reference),
                ("calibration", calibration),
                ("test", test),
            ):
                score_sets["absolute"][group][model] = {
                    item: base.ABS[f"{model}|{item}"] for item in items
                }
            for label, complement in (
                ("pairwise_hash_orientation", False),
                ("pairwise_complement_orientation", True),
            ):
                reference_winner = single_winner(
                    model, reference[0], reference[1], complement
                )
                score_sets[label]["reference"][model] = {
                    reference[0]: float(reference_winner == reference[0]),
                    reference[1]: float(reference_winner == reference[1]),
                }
                anchor = reference[0]
                score_sets[label]["calibration"][model] = {
                    item: float(single_winner(model, item, anchor, complement) == item)
                    for item in calibration
                }
                score_sets[label]["test"][model] = {
                    item: float(single_winner(model, item, anchor, complement) == item)
                    for item in test
                }

        for label, scores in score_sets.items():
            calibration_tiers = base._tier_maps_from_reference(
                scores, "calibration", 2
            )
            test_tiers = base._tier_maps_from_reference(scores, "test", 2)
            calibration_u = base.instability_from_tiers(
                calibration_tiers, calibration
            )
            test_u = base.instability_from_tiers(test_tiers, test)
            threshold = base.crc_threshold(
                calibration_u,
                candidates=base.lomo_instability_support(4, 2),
            )
            metrics = base.evaluate_threshold(test_u, threshold)
            metrics["threshold"] = threshold
            rows[label].append(metrics)
            for held_out in base.MODELS:
                retained = [model for model in base.MODELS if model != held_out]
                calibration_three, _ = base.binary_majority_instability(
                    calibration_tiers, calibration, retained
                )
                test_three, consensus = base.binary_majority_instability(
                    test_tiers, test, retained
                )
                threshold_three = base.crc_threshold(
                    calibration_three, candidates=(0.0, 1.0 / 3.0)
                )
                selected = [
                    item for item in test if test_three[item] <= threshold_three
                ]
                if selected:
                    flips[label].append(
                        st.mean(
                            test_tiers[held_out][item] != consensus[item]
                            for item in selected
                        )
                    )

    calls = {
        "absolute": len(base.MODELS) * len(base.FIRMS),
        "pairwise_hash_orientation": len(base.MODELS)
        * (math.comb(2, 2) + len(base.FIRMS) - 2),
        "pairwise_complement_orientation": len(base.MODELS)
        * (math.comb(2, 2) + len(base.FIRMS) - 2),
    }
    return {
        label: {
            "calls": calls[label],
            **base._summarize_metric_rows(values),
            "heldout_flip": st.mean(flips[label]),
            "heldout_flip_split_interval": base.percentile_interval(
                flips[label]
            ),
        }
        for label, values in rows.items()
    }


def write_markdown(results):
    with OUT_MD.open("w", encoding="utf-8") as handle:
        handle.write("# Extended frozen-data experiments\n\n")
        handle.write(
            "Seed: 20260628. API calls: none. Repeated-split intervals are "
            "descriptive, not population confidence intervals.\n\n"
        )
        handle.write("## Sparse target-to-anchor comparisons\n\n")
        handle.write(
            "| Anchors | Calls | x absolute | Coverage | Mass | "
            "Held-out-member disagreement | "
            "Scorable | Forced items | Zero fits |\n"
        )
        handle.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in results["sparse_anchor"]:
            handle.write(
                f"| {row['anchors']} | {row['deployment_calls']} | "
                f"{row['multiplier_vs_absolute']:.1f} | "
                f"{row['coverage']:.3f} | {row['mass']:.3f} | "
                f"{row['vendor_swap']['certified_flip']:.3f} | "
                f"{row['vendor_swap']['panel_scorable_fraction']:.3f} | "
                f"{row['forced_abstention_calibration_items'] + row['forced_abstention_test_items']} | "
                f"{row['unscorable_target_model_fits']} |\n"
            )
        handle.write(
            "\nA target missing every retained comparison for any model is forced "
            "to abstain; it remains in the coverage denominator and contributes "
            "zero mass. Held-out and full-panel disagreement rates use fully scorable items "
            "only, with the scorable fraction shown above.\n"
        )

        handle.write("\n## Split-allocation sensitivity\n\n")
        handle.write("| R/C/T | Correction | Coverage | Mass | Rate | Empty |\n")
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for row in results["allocation_sensitivity"]:
            handle.write(
                f"| {row['reference']}/{row['calibration']}/{row['test']} | "
                f"{row['finite_sample_correction']:.3f} | "
                f"{row['coverage']:.3f} | {row['mass']:.3f} | "
                f"{row['rate']:.3f} | "
                f"{row['empty_certificate_frequency']:.3f} |\n"
            )

        handle.write("\n## Sampling-stratum-balanced splits\n\n")
        handle.write("| Elicitation | Coverage | Mass | Rate | Empty |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        for scheme in ["absolute", "bradley_terry"]:
            row = results["stratum_balanced_sensitivity"][scheme]
            handle.write(
                f"| {scheme} | {row['coverage']:.3f} | "
                f"{row['mass']:.3f} | {row['rate']:.3f} | "
                f"{row['empty_certificate_frequency']:.3f} |\n"
            )

        handle.write("\n## Reference-only subsampling\n\n")
        handle.write(
            "Calibration and test items are fixed within each repetition; "
            "only a nested subset of the original 25 reference items changes.\n\n"
        )
        handle.write(
            "| Elicitation | Reference | Coverage | Mass | Rate | "
            "Jaccard vs R=25 | Mean boundary shift |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for scheme in ("absolute", "consistent_win"):
            for row in results["reference_only_sensitivity"][scheme]:
                handle.write(
                    f"| {scheme} | {row['reference']} | "
                    f"{row['coverage']:.3f} | {row['mass']:.3f} | "
                    f"{row['rate']:.3f} | "
                    f"{row['selected_set_jaccard_vs_R25']:.3f} | "
                    f"{row['mean_abs_boundary_shift_vs_R25']:.3f} |\n"
                )

        order = results["order_aware"]
        handle.write("\n## Order-aware Bradley--Terry\n\n")
        handle.write(
            f"Coverage={order['coverage']:.3f}, mass={order['mass']:.3f}, "
            f"rate={order['rate']:.3f}, held-out-member disagreement="
            f"{order['vendor_swap']['certified_flip']:.3f}; all fits converged="
            f"{order['all_fits_converged']}.\n\n"
        )
        handle.write("| Model | Retention | First-position wins | Position OR |\n")
        handle.write("|---|---:|---:|---:|\n")
        for model in base.MODELS:
            consistency = order["pair_consistency"][model]
            effect = order["position_effect_by_model"][model]
            handle.write(
                f"| {model} | {consistency['retention_rate']:.3f} | "
                f"{consistency['displayed_first_win_rate']:.3f} | "
                f"{effect['mean_first_position_odds_ratio']:.3f} |\n"
            )

        monte_carlo = results["crc_monte_carlo"]
        handle.write("\n## CRC Monte Carlo\n\n")
        handle.write(
            f"All mean-mass + 3SE checks below alpha: "
            f"**{monte_carlo['all_three_se_checks_pass']}** "
            f"({monte_carlo['repetitions']} repetitions/configuration).\n"
        )

        robust = results["prompt_temperature_robustness"][
            "aggregate_across_models"
        ]
        handle.write("\n## Prompt/temperature robustness\n\n")
        handle.write("| Contrast | Mean Spearman | Mean top-half Jaccard |\n")
        handle.write("|---|---:|---:|\n")
        for label, key in [
            ("All configurations", "all_configuration_pairs"),
            ("Temperature only", "temperature_only"),
            ("Prompt only", "prompt_only"),
        ]:
            row = robust[key]
            handle.write(
                f"| {label} | {row['mean_spearman']:.3f} | "
                f"{row['mean_top_half_jaccard']:.3f} |\n"
            )

        handle.write("\n## Paired split contrasts\n\n")
        handle.write("| Metric | Mean pairwise-absolute | Positive splits |\n")
        handle.write("|---|---:|---:|\n")
        for metric, row in results["paired_split_contrasts"].items():
            handle.write(
                f"| {metric} | "
                f"{row['mean_pairwise_minus_absolute']:.3f} | "
                f"{row['fraction_positive']:.3f} |\n"
            )

        handle.write("\n## Test-batch refitting stress\n\n")
        handle.write(
            "| Scorer | Frozen threshold change | Joint-rank threshold change | "
            "Joint-rank selected-set difference |\n"
        )
        handle.write("|---|---:|---:|---:|\n")
        for scorer, row in results["leakage_stress_test"].items():
            handle.write(
                f"| {scorer} | {row['frozen_threshold_change_rate']:.3f} | "
                f"{row['joint_rank_threshold_change_rate']:.3f} | "
                f"{row['joint_rank_selected_symmetric_difference']:.3f} |\n"
            )

        handle.write("\n## Call-matched low-reference stress\n\n")
        handle.write(
            "| Design | Calls | Coverage | Mass | Rate | "
            "Held-out-member disagreement |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for design, row in results["call_matched_experiment"].items():
            handle.write(
                f"| {design} | {row['calls']} | {row['coverage']:.3f} | "
                f"{row['mass']:.3f} | {row['rate']:.3f} | "
                f"{row['heldout_flip']:.3f} |\n"
            )


def audit_expected(results):
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    failures = []
    for check in expected["checks"]:
        value = results
        try:
            for key in check["path"]:
                value = value[int(key)] if isinstance(value, list) else value[key]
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
                f"{'.'.join(check['path'])}: {value} != "
                f"{check['expected']} (tol={check['tolerance']})"
            )
    return failures


def main():
    results = {
        "protocol": {
            "seed": base.SEED,
            "splits": base.SPLITS,
            "ridge": RIDGE,
            "api_calls": 0,
        },
        "sparse_anchor": sparse_anchor_experiment(),
        "allocation_sensitivity": allocation_sensitivity(),
        "reference_only_sensitivity": reference_only_sensitivity(),
        "stratum_balanced_sensitivity": stratum_balanced_sensitivity(),
        "order_aware": order_aware_experiment(),
        "crc_monte_carlo": crc_monte_carlo(),
        "prompt_temperature_robustness": prompt_temperature_robustness(),
        "paired_split_contrasts": paired_split_contrasts(),
        "leakage_stress_test": leakage_stress_test(),
        "call_matched_experiment": call_matched_experiment(),
    }
    rounded = base.round_nested(results)
    failures = audit_expected(rounded)
    if failures:
        raise RuntimeError(
            "Extended expected-value audit failed:\n- "
            + "\n- ".join(failures)
        )
    OUT_JSON.write_text(
        json.dumps(rounded, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(results)
    print("PASS: every locked extended-experiment value matched.")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
