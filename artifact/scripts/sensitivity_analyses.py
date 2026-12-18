#!/usr/bin/env python3
"""Frozen-data sensitivity analyses for the reported decision layer.

This module imports the locked reproduction implementation and writes only
``outputs/sensitivity_analyses.*``. It performs no API calls; every analysis
below is a deterministic recomputation over the archived frozen outputs under
seed 20260628.

Analyses:

1. ``alternative_selection``: compare the leave-one-model-out (LOMO) tier
   instability score against three alternative abstention scores (normalized
   reference-percentile score variance, tier-vote entropy, and a
   reference-frozen Dawid--Skene posterior-uncertainty score). Every score is
   used only to ORDER items for selection; conformal risk control always
   calibrates the SAME loss (selected LOMO tier-disagreement mass), so all
   methods are compared at one guarantee target.
2. ``selection_conditioned``: a selection-conditioned risk-control variant.
   (a) the deterministic truncation rule lambda = alpha, under which every
   selected item has instability at most alpha almost surely; and (b) a
   fixed-sequence Learn-then-Test style procedure that bounds the conditional
   mean disagreement among selected items, using an exact scaled-binomial
   test on the two-point support {0, 0.25} and a Hoeffding--Bentkus fallback.
3. ``consensus_operator``: verifies computationally that mode-based and
   round-median leave-one-out consensus are identical for the M = 4 ensemble
   (a two-vote majority equals the median of three votes; with three distinct
   votes the mode is undefined and the median is the declared fallback).
4. ``ensemble_simulation``: Monte Carlo varying the ensemble size M and an
   inter-model shared-error probability, to show how larger ensembles sharpen
   the instability grid and how correlation caps the gain.
5. ``runtime``: measured wall-clock accounting for Bradley--Terry fitting,
   target scoring, and the risk-control layer at the reported scales.
"""

from __future__ import annotations

import json
import math
import random
import resource
import statistics as st
import time
from functools import lru_cache
from itertools import combinations_with_replacement, product

import reproduce as base


OUT_JSON = base.OUTPUTS / "sensitivity_analyses.json"
OUT_MD = base.OUTPUTS / "SENSITIVITY_ANALYSES.md"
EXPECTED_LOCK = base.ROOT / "expected_sensitivity_analyses.json"

ALPHA = base.ALPHA
SPLITS = base.SPLITS
SELECTION_TIERS = [2, 3, 6]
SCORE_NAMES = ["lomo", "score_variance", "vote_entropy", "dawid_skene"]


def _resolve_path(document, path):
    value = document
    for component in path:
        value = value[int(component)] if isinstance(value, list) else value[component]
    return value


def _load_expected(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"required sensitivity-analysis lock is missing: {path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def validate_expected(results, path=EXPECTED_LOCK):
    """Validate deterministic headline cells against a required lock file."""

    expected = _load_expected(path)
    for check in expected["checks"]:
        try:
            actual = _resolve_path(results, check["path"])
        except (KeyError, IndexError, TypeError) as error:
            raise AssertionError(
                f"locked path is missing: {check['path']}"
            ) from error
        target = check["expected"]
        tolerance = check.get("tolerance", 0)
        if isinstance(target, (int, float)) and not isinstance(target, bool):
            if not math.isclose(
                float(actual), float(target), rel_tol=0, abs_tol=tolerance
            ):
                raise AssertionError(
                    f"locked value mismatch at {check['path']}: "
                    f"{actual} versus {target}"
                )
        elif actual != target:
            raise AssertionError(
                f"locked value mismatch at {check['path']}: "
                f"{actual!r} versus {target!r}"
            )


# ---------------------------------------------------------------------------
# Alternative selection scores (reference-frozen, leakage-free)
# ---------------------------------------------------------------------------


def reference_percentile(value, reference_values):
    """Mid-rank percentile of ``value`` against frozen reference scores."""

    return reference_percentile_numerator(value, reference_values) / (
        2 * len(reference_values)
    )


def reference_percentile_numerator(value, reference_values):
    """Integer numerator of a mid-rank percentile on the ``2R`` grid."""

    below = sum(other < value for other in reference_values)
    equal = sum(other == value for other in reference_values)
    return 2 * below + equal


def score_variance_scores(score_sets, items_name, models):
    """Cross-model variance (divisor ``M``) of reference percentiles.

    Raw scores are incommensurable across models, so each model's score is
    first converted to its percentile against that model's frozen reference
    scores. Only the reference set enters the normalization, and ``M`` is the
    number of models in the fixed ensemble.
    """

    out = {}
    items = list(score_sets[items_name][models[0]])
    reference_size = len(score_sets["reference"][models[0]])
    denominator = len(models) ** 2 * (2 * reference_size) ** 2
    for item in items:
        numerators = [
            reference_percentile_numerator(
                score_sets[items_name][model][item],
                list(score_sets["reference"][model].values()),
            )
            for model in models
        ]
        total = sum(numerators)
        total_squares = sum(value * value for value in numerators)
        out[item] = (
            len(models) * total_squares - total * total
        ) / denominator
    return out


@lru_cache(maxsize=None)
def fixed_score_variance_support(reference_size, model_count):
    """Fixed candidate grid of cross-model reference-percentile variances.

    Against ``R`` frozen references, every mid-rank percentile is on the
    universal grid ``{0, 1/(2R), ..., 1}``, including values induced by ties.
    We enumerate every unordered ``M``-tuple on that grid because cross-model
    variance (using divisor ``M``) is invariant to model order.  The resulting
    finite grid contains every variance attainable under the frozen design,
    but some enumerated values need not occur for
    the realized per-model reference-score multisets.  It depends only on the
    pre-specified reference and ensemble sizes, never on calibration or test
    observations.
    """

    if reference_size <= 0 or model_count <= 0:
        raise ValueError("reference_size and model_count must be positive")
    scale = 2 * reference_size
    denominator = model_count * model_count * scale * scale
    numerators = set()
    for values in combinations_with_replacement(
        range(scale + 1), model_count
    ):
        total = sum(values)
        total_squares = sum(value * value for value in values)
        numerators.add(model_count * total_squares - total * total)
    return tuple(sorted(value / denominator for value in numerators))


def vote_entropy_scores(tier_maps, items, tiers, models):
    """Normalized entropy of the tier-vote distribution across models."""

    maximum = math.log(min(len(models), tiers))
    out = {}
    for item in items:
        votes = [tier_maps[model][item] for model in models]
        entropy = 0.0
        for vote in set(votes):
            share = votes.count(vote) / len(votes)
            entropy -= share * math.log(share)
        out[item] = entropy / maximum if maximum > 0 else 0.0
    return out


def _vote_entropy(pattern, tiers):
    maximum = math.log(min(len(pattern), tiers))
    entropy = 0.0
    for vote in set(pattern):
        share = pattern.count(vote) / len(pattern)
        entropy -= share * math.log(share)
    return entropy / maximum if maximum > 0 else 0.0


@lru_cache(maxsize=None)
def fixed_vote_entropy_support(model_count, tiers):
    """Enumerate entropy scores for all pre-calibration tier-vote patterns."""

    return tuple(sorted({
        _vote_entropy(pattern, tiers)
        for pattern in product(range(1, tiers + 1), repeat=model_count)
    }))


def fit_dawid_skene(reference_votes, tiers, models, iterations=200, tol=1e-8):
    """Fit Dawid--Skene class prior and confusion matrices on reference votes.

    ``reference_votes`` maps item -> {model -> tier in 1..tiers}. The fit uses
    reference items only, so downstream posteriors are reference-frozen. The
    posterior depends only on the vote pattern, so the EM iteration is grouped
    by pattern for speed; this is mathematically identical to a per-item EM.
    """

    classes = list(range(1, tiers + 1))
    pattern_counts = {}
    for item in reference_votes:
        pattern = tuple(reference_votes[item][model] for model in models)
        pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
    total_items = sum(pattern_counts.values())
    weights = {}
    for pattern in pattern_counts:
        counts = {cls: pattern.count(cls) for cls in classes}
        top = max(counts.values())
        modal = [cls for cls, count in counts.items() if count == top]
        weights[pattern] = {
            cls: 1.0 / len(modal) if cls in modal else 0.0 for cls in classes
        }
    prior = {cls: 1.0 / tiers for cls in classes}
    confusion = {
        model: {
            cls: {vote: 1.0 / tiers for vote in classes} for cls in classes
        }
        for model in models
    }
    for _ in range(iterations):
        # M step with Laplace smoothing against zero counts.
        class_mass = {
            cls: sum(
                pattern_counts[pattern] * weights[pattern][cls]
                for pattern in pattern_counts
            )
            for cls in classes
        }
        new_prior = {
            cls: (0.5 + class_mass[cls]) / (0.5 * tiers + total_items)
            for cls in classes
        }
        new_confusion = {}
        for index, model in enumerate(models):
            new_confusion[model] = {}
            for cls in classes:
                counts = {vote: 0.0 for vote in classes}
                for pattern, count in pattern_counts.items():
                    counts[pattern[index]] += count * weights[pattern][cls]
                total = 0.5 * tiers + class_mass[cls]
                new_confusion[model][cls] = {
                    vote: (0.5 + counts[vote]) / total for vote in classes
                }
        # E step.
        delta = 0.0
        for pattern in pattern_counts:
            joint = {}
            for cls in classes:
                value = new_prior[cls]
                for index in range(len(models)):
                    value *= new_confusion[models[index]][cls][pattern[index]]
                joint[cls] = value
            normalizer = sum(joint.values())
            for cls in classes:
                updated = joint[cls] / normalizer if normalizer else 1.0 / tiers
                delta = max(delta, abs(updated - weights[pattern][cls]))
                weights[pattern][cls] = updated
        prior, confusion = new_prior, new_confusion
        if delta < tol:
            break
    return prior, confusion


def dawid_skene_scores(prior, confusion, tier_maps, items, tiers, models):
    """One minus the maximum Dawid--Skene posterior class probability."""

    classes = list(range(1, tiers + 1))
    cache = {}
    out = {}
    for item in items:
        pattern = tuple(tier_maps[model][item] for model in models)
        if pattern not in cache:
            joint = {}
            for cls in classes:
                value = prior[cls]
                for index in range(len(models)):
                    value *= confusion[models[index]][cls][pattern[index]]
                joint[cls] = value
            normalizer = sum(joint.values())
            posterior = [
                joint[cls] / normalizer if normalizer else 1.0 / tiers
                for cls in classes
            ]
            cache[pattern] = 1.0 - max(posterior)
        out[item] = cache[pattern]
    return out


def dawid_skene_pattern_score(prior, confusion, pattern, tiers, models):
    """Posterior uncertainty for one tier-vote pattern."""

    classes = list(range(1, tiers + 1))
    joint = {}
    for cls in classes:
        value = prior[cls]
        for index, model in enumerate(models):
            value *= confusion[model][cls][pattern[index]]
        joint[cls] = value
    normalizer = sum(joint.values())
    posterior = [
        joint[cls] / normalizer if normalizer else 1.0 / tiers
        for cls in classes
    ]
    return 1.0 - max(posterior)


def fixed_dawid_skene_support(prior, confusion, tiers, models):
    """Reference-conditional support over every possible tier-vote pattern."""

    return tuple(sorted({
        dawid_skene_pattern_score(
            prior, confusion, pattern, tiers, models
        )
        for pattern in product(range(1, tiers + 1), repeat=len(models))
    }))


def binary_majority_instability_support(model_count):
    """Fixed support of minority-share instability for an odd binary panel."""

    if model_count < 3 or model_count % 2 == 0:
        raise ValueError("binary majority support requires an odd panel >= 3")
    values = set()
    for pattern in product((1, 2), repeat=model_count):
        majority = 1 if pattern.count(1) > pattern.count(2) else 2
        values.add(sum(vote != majority for vote in pattern) / model_count)
    return tuple(sorted(values))


def selection_reference_state(score_sets, tiers, models, heldout_binary=False):
    """Freeze alternative-score states and candidate grids before calibration."""

    reference_tiers = base._tier_maps_from_reference(
        score_sets, "reference", tiers, models=models
    )
    reference_items = list(score_sets["reference"][models[0]])
    reference_votes = {
        item: {model: reference_tiers[model][item] for model in models}
        for item in reference_items
    }
    prior, confusion = fit_dawid_skene(reference_votes, tiers, models)
    lomo_support = (
        binary_majority_instability_support(len(models))
        if heldout_binary
        else tuple(
            value
            for value in base.lomo_instability_support(len(models), tiers)
            if value < 1.0
        )
    )
    return {
        "prior": prior,
        "confusion": confusion,
        "supports": {
            "lomo": lomo_support,
            "score_variance": fixed_score_variance_support(
                len(reference_items), len(models)
            ),
            "vote_entropy": fixed_vote_entropy_support(len(models), tiers),
            "dawid_skene": fixed_dawid_skene_support(
                prior, confusion, tiers, models
            ),
        },
    }


def selection_scores(score_sets, items_name, tiers, models, reference_state=None):
    """All four selection scores for one item set under frozen maps."""

    tier_maps = base._tier_maps_from_reference(
        score_sets, items_name, tiers, models=models
    )
    items = list(score_sets[items_name][models[0]])
    state = reference_state or selection_reference_state(
        score_sets, tiers, models
    )
    return {
        "lomo": base.instability_from_tiers(tier_maps, items, models=models),
        "score_variance": score_variance_scores(
            score_sets, items_name, models
        ),
        "vote_entropy": vote_entropy_scores(tier_maps, items, tiers, models),
        "dawid_skene": dawid_skene_scores(
            state["prior"], state["confusion"], tier_maps, items, tiers, models
        ),
    }, tier_maps


def crc_threshold_for_selection(selection, losses, candidates, alpha=ALPHA):
    """CRC threshold on a generic selection score, controlling LOMO mass.

    The loss family ``loss(i) * 1[selection(i) <= lam]`` is bounded and
    non-decreasing in ``lam``. ``candidates`` must be frozen before calibration,
    so the finite-grid argument in the manuscript applies without a
    sample-dependent support.
    """

    n = len(selection)
    eligible = {item for item, loss in losses.items() if loss < 1.0}
    threshold = None
    for candidate in sorted(set(candidates)):
        mass = sum(
            losses[item]
            for item, value in selection.items()
            if item in eligible and value <= candidate
        ) / n
        if n / (n + 1) * mass + 1 / (n + 1) <= alpha:
            threshold = candidate
    return threshold


def evaluate_selection(selection, losses, threshold):
    """Coverage, certified LOMO mass, and rate for a generic selection."""

    n = len(selection)
    if threshold is None:
        return {"coverage": 0.0, "mass": 0.0, "rate": 0.0}
    certified = [
        item
        for item, value in selection.items()
        if losses[item] < 1.0 and value <= threshold
    ]
    mass = sum(losses[item] for item in certified) / n
    return {
        "coverage": len(certified) / n,
        "mass": mass,
        "rate": (
            sum(losses[item] for item in certified) / len(certified)
            if certified
            else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Selection-conditioned certification (Learn-then-Test style)
# ---------------------------------------------------------------------------


def _h1(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def _binomial_cdf(k, n, p):
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * p**i * (1 - p) ** (n - i)
    return min(total, 1.0)


def hoeffding_bentkus_p_value(mean_observed, n, alpha):
    """HB p-value for H0: population mean >= alpha, loss bounded in [0, 1]."""

    if n == 0:
        return 1.0
    hoeffding = math.exp(-n * _h1(min(mean_observed, alpha), alpha))
    bentkus = math.e * _binomial_cdf(
        math.ceil(n * mean_observed), n, alpha
    )
    return min(1.0, hoeffding, bentkus)


def conditional_p_value(certified_values, lam, alpha):
    """P-value for H0: E[u | u <= lam] >= alpha among certified items.

    On the leave-one-model-out grid the certified support at ``lam`` = 0.25 is
    {0, 0.25}, so the conditional mean is 0.25 times a Bernoulli rate and an
    exact binomial test applies. Other thresholds use the Hoeffding--Bentkus
    bound on [0, lam]-valued losses rescaled to [0, 1].
    """

    n = len(certified_values)
    if n == 0:
        return 1.0
    values = sorted(set(certified_values))
    if lam <= 0:
        # Certified losses are identically zero; H0 requires mean >= alpha,
        # attainable on the enclosing grid support {0, 0.25} only with a
        # nonzero count, so the exact binomial test applies with p = alpha/0.25.
        implied = min(1.0, alpha / 0.25)
        return _binomial_cdf(0, n, implied)
    if values and max(values) <= 0.25 and lam <= 0.25:
        implied = min(1.0, alpha / 0.25)
        successes = sum(1 for value in certified_values if value > 0)
        return _binomial_cdf(successes, n, implied)
    rescaled = [value / lam for value in certified_values]
    return hoeffding_bentkus_p_value(st.mean(rescaled), n, alpha / lam)


def selection_conditioned_certificate(
    calibration_u, test_u, candidates, alpha=ALPHA, delta=ALPHA
):
    """Fixed-sequence selection-conditioned certification on the LOMO grid.

    Tests candidate thresholds in increasing order and keeps the last
    candidate whose conditional-mean hypothesis is rejected at level
    ``delta``. The candidate sequence is fixed before calibration. The
    deterministic rule ``lam = alpha`` is reported alongside.
    """

    grid = sorted({value for value in candidates if value < 1.0})
    lam = None
    for candidate in grid:
        certified = [
            value for value in calibration_u.values() if value <= candidate
        ]
        # Fixed-sequence testing: stop at the first non-rejection; an empty
        # certified calibration set cannot reject and therefore also stops.
        if not certified:
            break
        p_value = conditional_p_value(certified, candidate, alpha)
        if p_value <= delta:
            lam = candidate
        else:
            break
    deterministic = max(
        [value for value in grid if value <= alpha], default=None
    )
    result = {}
    for name, threshold in [("ltt", lam), ("deterministic", deterministic)]:
        if threshold is None:
            result[name] = {
                "threshold": None,
                "coverage": 0.0,
                "conditional_rate": 0.0,
            }
            continue
        certified = [
            value for value in test_u.values() if value <= threshold
        ]
        result[name] = {
            "threshold": threshold,
            "coverage": len(certified) / len(test_u),
            "conditional_rate": st.mean(certified) if certified else 0.0,
        }
    return result


# ---------------------------------------------------------------------------
# Consensus operator identity check (mode versus round-median)
# ---------------------------------------------------------------------------


def mode_consensus_instability(tier_maps, items, models):
    """LOMO instability with mode consensus and round-median fallback."""

    out = {}
    for item in items:
        deviations = 0
        for model in models:
            others = [
                tier_maps[other][item] for other in models if other != model
            ]
            counts = {vote: others.count(vote) for vote in set(others)}
            top = max(counts.values())
            modal = [vote for vote, count in counts.items() if count == top]
            consensus = (
                modal[0] if len(modal) == 1 else st.median(others)
            )
            deviations += tier_maps[model][item] != consensus
        out[item] = deviations / len(models)
    return out


# ---------------------------------------------------------------------------
# Firm-panel pass over 200 splits (shared scoring, all analyses)
# ---------------------------------------------------------------------------


def vendor_selection_observations(score_sets, calibration, test, models):
    """Held-out-tier disagreement when a generic score drives selection.

    Legacy result keys retain ``certified_flip`` for backward compatibility.
    """

    calibration_tiers = base._tier_maps_from_reference(
        score_sets, "calibration", 2, models=models
    )
    test_tiers = base._tier_maps_from_reference(
        score_sets, "test", 2, models=models
    )
    rows = {name: [] for name in SCORE_NAMES}
    for held_out in models:
        retained = [model for model in models if model != held_out]
        reference_state = selection_reference_state(
            score_sets, 2, retained, heldout_binary=True
        )
        calibration_u, _ = base.binary_majority_instability(
            calibration_tiers, calibration, retained
        )
        test_u, test_consensus = base.binary_majority_instability(
            test_tiers, test, retained
        )
        selections = {
            "lomo": (calibration_u, test_u),
            "score_variance": (
                score_variance_scores(score_sets, "calibration", retained),
                score_variance_scores(score_sets, "test", retained),
            ),
            "vote_entropy": (
                vote_entropy_scores(
                    calibration_tiers, calibration, 2, retained
                ),
                vote_entropy_scores(test_tiers, test, 2, retained),
            ),
            "dawid_skene": (
                dawid_skene_scores(
                    reference_state["prior"], reference_state["confusion"],
                    calibration_tiers, calibration, 2, retained,
                ),
                dawid_skene_scores(
                    reference_state["prior"], reference_state["confusion"],
                    test_tiers, test, 2, retained
                ),
            ),
        }
        for name, (calibration_s, test_s) in selections.items():
            threshold = crc_threshold_for_selection(
                calibration_s,
                calibration_u,
                reference_state["supports"][name],
            )
            certified = (
                []
                if threshold is None
                else [
                    item for item in test if test_s[item] <= threshold
                ]
            )
            rows[name].append({
                "certified_flip": (
                    st.mean(
                        test_tiers[held_out][item] != test_consensus[item]
                        for item in certified
                    )
                    if certified
                    else None
                ),
                "coverage": len(certified) / len(test),
            })
    return rows


def firm_panel_pass(splits=SPLITS, models=base.MODELS):
    """One pass over the 200 frozen splits computing every firm analysis."""

    schemes = {"absolute": {}, "pairwise": {"ridge": 0.1}}
    selection_rows = {
        scheme: {
            tiers: {name: [] for name in SCORE_NAMES}
            for tiers in SELECTION_TIERS
        }
        for scheme in schemes
    }
    conditioned_rows = {scheme: [] for scheme in schemes}
    vendor_rows = {
        scheme: {name: [] for name in SCORE_NAMES} for scheme in schemes
    }
    entropy_identical = {scheme: 0 for scheme in schemes}
    entropy_identical_by_tier = {
        scheme: {str(tiers): 0 for tiers in SELECTION_TIERS}
        for scheme in schemes
    }
    consensus_identical = {scheme: True for scheme in schemes}
    lomo_matches_base = {scheme: True for scheme in schemes}
    for repetition in range(splits):
        reference, calibration, test = base.three_way_split(
            base.FIRMS, repetition
        )
        for scheme, options in schemes.items():
            inductive_scheme = (
                "bradley_terry" if scheme == "pairwise" else "absolute"
            )
            score_sets, _ = base._score_inductive_split(
                inductive_scheme,
                reference,
                calibration,
                test,
                ridge=options.get("ridge", 0.01),
                models=models,
            )
            for tiers in SELECTION_TIERS:
                reference_state = selection_reference_state(
                    score_sets, tiers, models
                )
                calibration_scores, calibration_tiers = selection_scores(
                    score_sets, "calibration", tiers, models, reference_state
                )
                test_scores, test_tiers = selection_scores(
                    score_sets, "test", tiers, models, reference_state
                )
                calibration_u = calibration_scores["lomo"]
                test_u = test_scores["lomo"]
                certified_sets = {}
                for name in SCORE_NAMES:
                    threshold = crc_threshold_for_selection(
                        calibration_scores[name],
                        calibration_u,
                        reference_state["supports"][name],
                    )
                    metrics = evaluate_selection(
                        test_scores[name], test_u, threshold
                    )
                    metrics["threshold"] = threshold
                    selection_rows[scheme][tiers][name].append(metrics)
                    certified_sets[name] = (
                        frozenset(
                            item
                            for item, value in test_scores[name].items()
                            if test_u[item] < 1.0 and value <= threshold
                        )
                        if threshold is not None
                        else frozenset()
                    )
                entropy_identical_by_tier[scheme][str(tiers)] += (
                    certified_sets["vote_entropy"]
                    == certified_sets["lomo"]
                )
                if tiers == 2:
                    entropy_identical[scheme] += (
                        certified_sets["vote_entropy"]
                        == certified_sets["lomo"]
                    )
                    baseline_threshold = base.crc_threshold(
                        calibration_u,
                        candidates=base.lomo_instability_support(
                            len(base.MODELS), 2
                        ),
                    )
                    baseline = base.evaluate_threshold(
                        test_u, baseline_threshold
                    )
                    ours = selection_rows[scheme][tiers]["lomo"][-1]
                    if any(
                        abs(baseline[key] - ours[key]) > 1e-12
                        for key in ["coverage", "mass", "rate"]
                    ):
                        lomo_matches_base[scheme] = False
                    conditioned_rows[scheme].append(
                        selection_conditioned_certificate(
                            calibration_u,
                            test_u,
                            base.lomo_instability_support(len(models), 2),
                        )
                    )
                for item_set, tier_maps, items in [
                    ("calibration", calibration_tiers, calibration),
                    ("test", test_tiers, test),
                ]:
                    del item_set
                    mode_u = mode_consensus_instability(
                        tier_maps, items, models
                    )
                    median_u = base.instability_from_tiers(
                        tier_maps, items, models=models
                    )
                    if any(
                        abs(mode_u[item] - median_u[item]) > 1e-12
                        for item in items
                    ):
                        consensus_identical[scheme] = False
            for name, rows in vendor_selection_observations(
                score_sets, calibration, test, models
            ).items():
                vendor_rows[scheme][name].extend(rows)
    return {
        "selection_rows": selection_rows,
        "conditioned_rows": conditioned_rows,
        "vendor_rows": vendor_rows,
        "entropy_identical_fraction": {
            scheme: entropy_identical[scheme] / splits for scheme in schemes
        },
        "entropy_identical_fraction_by_tier": {
            scheme: {
                tiers: count / splits
                for tiers, count in entropy_identical_by_tier[scheme].items()
            }
            for scheme in schemes
        },
        "consensus_operator_identical": consensus_identical,
        "lomo_matches_locked_pipeline": lomo_matches_base,
    }


# ---------------------------------------------------------------------------
# Ensemble-size and correlation Monte Carlo
# ---------------------------------------------------------------------------


def simulate_votes(rng, n_items, n_models, shared_probability, hard_share):
    """Binary tier votes with common-shock error correlation.

    Each item has an error rate of 0.05 (easy) or 0.40 (hard). Each model
    copies a shared error indicator with the given probability and otherwise
    draws an independent error, so the pairwise error correlation equals the
    square of the shared probability.
    """

    tier_maps = {model: {} for model in range(n_models)}
    for item in range(n_items):
        error_rate = 0.40 if rng.random() < hard_share else 0.05
        truth = 1 + (rng.random() < 0.5)
        shared_error = rng.random() < error_rate
        for model in range(n_models):
            if rng.random() < shared_probability:
                error = shared_error
            else:
                error = rng.random() < error_rate
            tier_maps[model][item] = (
                truth if not error else 3 - truth
            )
    return tier_maps


def binary_lomo_instability(tier_maps, items, models):
    """Fast leave-one-model-out instability for binary tiers.

    With binary tiers the round-median consensus over the other M - 1 votes
    (M - 1 odd) is the majority vote, so the deviation count follows from the
    panel's tier-one count in O(M). Equivalence with the generic
    implementation is asserted in ``ensemble_simulation``.
    """

    half = (len(models) - 1) / 2
    out = {}
    for item in items:
        ones = sum(tier_maps[model][item] == 1 for model in models)
        deviations = 0
        for model in models:
            vote = tier_maps[model][item]
            others_ones = ones - (vote == 1)
            consensus = 1 if others_ones > half else 2
            deviations += vote != consensus
        out[item] = deviations / len(models)
    return out


def ensemble_simulation(
    repetitions=1000, calibration_n=25, test_n=100, hard_share=0.3
):
    rows = []
    for n_models in [4, 6, 8, 12]:
        equivalence_checked = False
        for shared_probability in [0.0, 0.3, 0.6, 0.9]:
            rng = random.Random(
                base.SEED + 17 * n_models + int(100 * shared_probability)
            )
            coverages, masses, thresholds, distinct = [], [], [], []
            for _ in range(repetitions):
                tier_maps = simulate_votes(
                    rng,
                    calibration_n + test_n,
                    n_models,
                    shared_probability,
                    hard_share,
                )
                models = list(range(n_models))
                items = list(range(calibration_n + test_n))
                instability = binary_lomo_instability(
                    tier_maps, items, models
                )
                if not equivalence_checked:
                    generic = base.instability_from_tiers(
                        tier_maps, items, models=models
                    )
                    assert all(
                        abs(instability[item] - generic[item]) < 1e-12
                        for item in items
                    ), "binary fast path disagrees with generic LOMO"
                    equivalence_checked = True
                calibration_u = {
                    item: instability[item]
                    for item in items[:calibration_n]
                }
                test_u = {
                    item: instability[item] for item in items[calibration_n:]
                }
                threshold = base.crc_threshold(
                    calibration_u,
                    candidates=base.lomo_instability_support(n_models, 2),
                )
                metrics = base.evaluate_threshold(test_u, threshold)
                coverages.append(metrics["coverage"])
                masses.append(metrics["mass"])
                thresholds.append(-1.0 if threshold is None else threshold)
                distinct.append(len(set(calibration_u.values())))
            mean_mass = st.mean(masses)
            standard_error = st.stdev(masses) / math.sqrt(repetitions)
            rows.append({
                "M": n_models,
                "shared_error_probability": shared_probability,
                "mean_coverage": st.mean(coverages),
                "mean_mass": mean_mass,
                "mass_plus_three_se": mean_mass + 3 * standard_error,
                "mass_controlled": mean_mass + 3 * standard_error <= ALPHA,
                "mean_threshold": st.mean(thresholds),
                "mean_distinct_calibration_levels": st.mean(distinct),
            })
    return {
        "repetitions": repetitions,
        "calibration_n": calibration_n,
        "test_n": test_n,
        "hard_share": hard_share,
        "rows": rows,
        "all_mass_controlled": all(row["mass_controlled"] for row in rows),
    }


# ---------------------------------------------------------------------------
# Runtime accounting
# ---------------------------------------------------------------------------


def runtime_accounting(sample_splits=5):
    bt_fit, bt_score, certify, ds_fit = [], [], [], []
    for repetition in range(sample_splits):
        reference, calibration, test = base.three_way_split(
            base.FIRMS, repetition
        )
        started = time.perf_counter()
        abilities = {}
        for model in base.MODELS:
            abilities[model], _ = base.fit_bt_reference(
                model, reference, ridge=0.1
            )
        bt_fit.append(time.perf_counter() - started)
        started = time.perf_counter()
        score_sets = {"reference": abilities, "calibration": {}, "test": {}}
        for model in base.MODELS:
            score_sets["calibration"][model], _ = base.score_bt_targets(
                model, abilities[model], calibration, ridge=0.1
            )
            score_sets["test"][model], _ = base.score_bt_targets(
                model, abilities[model], test, ridge=0.1
            )
        bt_score.append(time.perf_counter() - started)
        started = time.perf_counter()
        for tiers in base.TGRID:
            calibration_tiers = base._tier_maps_from_reference(
                score_sets, "calibration", tiers
            )
            test_tiers = base._tier_maps_from_reference(
                score_sets, "test", tiers
            )
            calibration_u = base.instability_from_tiers(
                calibration_tiers, calibration
            )
            test_u = base.instability_from_tiers(test_tiers, test)
            base.evaluate_threshold(
                test_u,
                base.crc_threshold(
                    calibration_u,
                    candidates=base.lomo_instability_support(
                        len(base.MODELS), tiers
                    ),
                ),
            )
        certify.append(time.perf_counter() - started)
        started = time.perf_counter()
        reference_tiers = base._tier_maps_from_reference(
            score_sets, "reference", 2
        )
        reference_votes = {
            item: {
                model: reference_tiers[model][item]
                for model in base.MODELS
            }
            for item in reference
        }
        fit_dawid_skene(reference_votes, 2, base.MODELS)
        ds_fit.append(time.perf_counter() - started)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024 * 1024
    )
    return {
        "sample_splits": sample_splits,
        "median_bt_reference_fit_seconds": st.median(bt_fit),
        "median_bt_target_scoring_seconds": st.median(bt_score),
        "median_certification_all_T_seconds": st.median(certify),
        "median_dawid_skene_fit_seconds": st.median(ds_fit),
        "peak_rss_mb": peak_rss_mb,
    }


# ---------------------------------------------------------------------------
# Summaries and reporting
# ---------------------------------------------------------------------------


def summarize_metric_rows(rows):
    summary = {}
    for key in ["coverage", "mass", "rate"]:
        values = [row[key] for row in rows]
        summary[key] = st.mean(values)
        summary[f"{key}_split_interval"] = base.percentile_interval(values)
    summary["empty_certificate_frequency"] = st.mean(
        row["threshold"] is None for row in rows
    )
    return summary


def summarize_conditioned(rows):
    out = {}
    for variant in ["ltt", "deterministic"]:
        thresholds = [row[variant]["threshold"] for row in rows]
        feasible = [value for value in thresholds if value is not None]
        out[variant] = {
            "mean_coverage": st.mean(
                row[variant]["coverage"] for row in rows
            ),
            "mean_conditional_rate": st.mean(
                row[variant]["conditional_rate"] for row in rows
            ),
            "infeasible_fraction": st.mean(
                value is None for value in thresholds
            ),
            "mean_threshold": st.mean(feasible) if feasible else -1.0,
            "threshold_at_least_0.25_fraction": st.mean(
                value is not None and value >= 0.25 for value in thresholds
            ),
        }
    return out


def summarize_vendor_rows(rows):
    flips = [
        row["certified_flip"]
        for row in rows
        if row["certified_flip"] is not None
    ]
    return {
        "certified_flip": st.mean(flips) if flips else 0.0,
        "certified_flip_split_interval": (
            base.percentile_interval(flips) if flips else (0.0, 0.0)
        ),
        "coverage": st.mean(row["coverage"] for row in rows),
    }


def write_markdown(results):
    with OUT_MD.open("w", encoding="utf-8") as handle:
        handle.write("# Sensitivity analyses\n\n")
        handle.write(
            "Deterministic recomputation over frozen outputs; seed "
            f"{base.SEED}; no API calls.\n\n"
        )
        handle.write("## 1. Alternative selection scores (firm panel)\n\n")
        handle.write(
            "All scores are compared under the SAME selected LOMO-disagreement "
            "mass budget (alpha = 0.10). Candidate grids are frozen before "
            "calibration: LOMO, vote entropy, and Dawid--Skene enumerate every "
            "tier-vote pattern. Score variance uses divisor M and a fixed "
            "finite candidate grid formed from every unordered M-tuple on the "
            "universal frozen reference-percentile grid; some values need not "
            "occur for the realized per-model references.\n\n"
        )
        for scheme in ["pairwise", "absolute"]:
            handle.write(f"### {scheme}\n\n")
            handle.write(
                "| T | Score | Coverage | Mass | Rate | Held-out-member disagreement "
                "(T=2 only) |\n|---:|---|---:|---:|---:|---:|\n"
            )
            for tiers in SELECTION_TIERS:
                for name in SCORE_NAMES:
                    row = results["firm"]["selection"][scheme][str(tiers)][
                        name
                    ]
                    flip = (
                        f"{results['firm']['vendor'][scheme][name]['certified_flip']:.3f}"
                        if tiers == 2
                        else ""
                    )
                    handle.write(
                        f"| {tiers} | {name} | {row['coverage']:.3f} | "
                        f"{row['mass']:.3f} | {row['rate']:.3f} | {flip} |\n"
                    )
            handle.write("\n")
        pairwise_identity = results["firm"][
            "entropy_identical_fraction_by_tier"
        ]["pairwise"]
        absolute_identity = results["firm"][
            "entropy_identical_fraction_by_tier"
        ]["absolute"]
        pairwise_summary = ", ".join(
            f"{pairwise_identity[str(tiers)]:.0%}"
            for tiers in SELECTION_TIERS
        )
        absolute_summary = ", ".join(
            f"{absolute_identity[str(tiers)]:.0%}"
            for tiers in SELECTION_TIERS
        )
        handle.write(
            "Entropy-vs-LOMO selected sets identical at T=2,3,6 in "
            f"{pairwise_summary} of pairwise splits and "
            f"{absolute_summary} "
            "of absolute-score splits, respectively.\n\n"
        )
        handle.write("## 2. Selection-conditioned risk control\n\n")
        handle.write(
            "| Task | Variant | Mean coverage | Mean conditional rate | "
            "Infeasible | lambda >= 0.25 |\n|---|---|---:|---:|---:|---:|\n"
        )
        for task, block in [
            (
                "firm pairwise T=2",
                results["firm"]["selection_conditioned"]["pairwise"],
            ),
            (
                "firm absolute T=2",
                results["firm"]["selection_conditioned"]["absolute"],
            ),
        ]:
            for variant in ["deterministic", "ltt"]:
                row = block[variant]
                handle.write(
                    f"| {task} | {variant} | {row['mean_coverage']:.3f} | "
                    f"{row['mean_conditional_rate']:.3f} | "
                    f"{row['infeasible_fraction']:.3f} | "
                    f"{row['threshold_at_least_0.25_fraction']:.3f} |\n"
                )
        handle.write("\n## 3. Consensus operator\n\n")
        handle.write(
            "Mode consensus (round-median fallback) identical to "
            "round-median consensus on every split and tier count: "
            f"{results['firm']['consensus_operator_identical']}\n\n"
        )
        handle.write("## 4. Ensemble-size Monte Carlo\n\n")
        handle.write(
            "| M | Shared-error prob. | Coverage | Mass | Distinct "
            "calibration levels | Controlled |\n|---:|---:|---:|---:|---:|"
            "---|\n"
        )
        for row in results["ensemble_simulation"]["rows"]:
            handle.write(
                f"| {row['M']} | {row['shared_error_probability']:.1f} | "
                f"{row['mean_coverage']:.3f} | {row['mean_mass']:.4f} | "
                f"{row['mean_distinct_calibration_levels']:.2f} | "
                f"{row['mass_controlled']} |\n"
            )
        handle.write("\n## 5. Runtime accounting\n\n")
        runtime = results["runtime"]
        handle.write(
            f"- Median BT reference fit (4 models): "
            f"{runtime['median_bt_reference_fit_seconds']:.2f}s\n"
            f"- Median BT target scoring (50 items, 4 models): "
            f"{runtime['median_bt_target_scoring_seconds']:.2f}s\n"
            f"- Median risk-control layer (all T): "
            f"{runtime['median_certification_all_T_seconds']:.3f}s\n"
            f"- Median Dawid--Skene reference fit: "
            f"{runtime['median_dawid_skene_fit_seconds']:.3f}s\n"
            f"- Peak resident memory: {runtime['peak_rss_mb']:.0f} MB\n"
        )
        handle.write("\n## Integrity checks\n\n")
        handle.write(
            "- LOMO selection reproduces the locked pipeline exactly: "
            f"{results['firm']['lomo_matches_locked_pipeline']}\n"
        )
        handle.write(
            "- Simulation mass control (3 s.e.): "
            f"{results['ensemble_simulation']['all_mass_controlled']}\n"
        )


def main():
    _load_expected(EXPECTED_LOCK)
    started = time.time()
    base.log("sensitivity analyses: firm-panel pass (BT refits, ~minutes)")
    firm_raw = firm_panel_pass()
    firm = {
        "selection": {
            scheme: {
                str(tiers): {
                    name: summarize_metric_rows(
                        firm_raw["selection_rows"][scheme][tiers][name]
                    )
                    for name in SCORE_NAMES
                }
                for tiers in SELECTION_TIERS
            }
            for scheme in ["absolute", "pairwise"]
        },
        "selection_conditioned": {
            scheme: summarize_conditioned(
                firm_raw["conditioned_rows"][scheme]
            )
            for scheme in ["absolute", "pairwise"]
        },
        "vendor": {
            scheme: {
                name: summarize_vendor_rows(
                    firm_raw["vendor_rows"][scheme][name]
                )
                for name in SCORE_NAMES
            }
            for scheme in ["absolute", "pairwise"]
        },
        "entropy_identical_fraction": firm_raw[
            "entropy_identical_fraction"
        ],
        "entropy_identical_fraction_by_tier": firm_raw[
            "entropy_identical_fraction_by_tier"
        ],
        "consensus_operator_identical": firm_raw[
            "consensus_operator_identical"
        ],
        "lomo_matches_locked_pipeline": firm_raw[
            "lomo_matches_locked_pipeline"
        ],
    }
    base.log("sensitivity analyses: ensemble simulation")
    simulation = ensemble_simulation()
    base.log("sensitivity analyses: runtime accounting")
    runtime = runtime_accounting()
    results = {
        "candidate_grid_policy": {
            "calibration_observed_values_used": False,
            "lomo": "all T^M tier-vote patterns below complete disagreement",
            "vote_entropy": "all T^M tier-vote patterns",
            "dawid_skene": (
                "all T^M tier-vote patterns under reference-fitted parameters"
            ),
            "score_variance": (
                "fixed finite candidate grid of cross-model variances using "
                "divisor M over every unordered M-tuple on the universal "
                "mid-rank grid {0, 1/(2R), ..., 1} for frozen R and M; some "
                "values need not occur for the realized per-model "
                "references"
            ),
        },
        "firm": firm,
        "ensemble_simulation": simulation,
        "runtime": runtime,
    }
    rounded = base.round_nested(results)
    validate_expected(rounded)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(
            rounded, handle, ensure_ascii=False, indent=2, sort_keys=True
        )
        handle.write("\n")
    write_markdown(rounded)
    print("SENSITIVITY ANALYSES PASS")
    print("results:", OUT_JSON)
    print(f"elapsed_seconds: {time.time() - started:.1f}")


if __name__ == "__main__":
    main()
