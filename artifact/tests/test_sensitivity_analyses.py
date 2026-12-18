"""Tests for the sensitivity analyses (fast subsets only)."""

import json
import math
import random
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reproduce as base  # noqa: E402
import sensitivity_analyses as rx  # noqa: E402


def test_firm_pass_invariants_on_three_splits():
    firm = rx.firm_panel_pass(splits=3)
    # The LOMO selection score must reproduce the locked pipeline exactly.
    assert firm["lomo_matches_locked_pipeline"] == {
        "absolute": True,
        "pairwise": True,
    }
    # At T=2 vote entropy is a monotone transform of LOMO instability, so the
    # certified sets coincide split by split.
    assert firm["entropy_identical_fraction"] == {
        "absolute": 1.0,
        "pairwise": 1.0,
    }
    assert firm["entropy_identical_fraction_by_tier"] == {
        "absolute": {"2": 1.0, "3": 1.0, "6": 1.0},
        "pairwise": {"2": 1.0, "3": 1.0, "6": 1.0},
    }
    # For M=4 the mode consensus with median fallback equals round-median.
    assert firm["consensus_operator_identical"] == {
        "absolute": True,
        "pairwise": True,
    }


def test_conditional_p_value_exact_binomial_at_quarter():
    values = [0.25] * 4 + [0.0] * 15
    p_value = rx.conditional_p_value(values, 0.25, 0.10)
    expected = sum(
        math.comb(19, i) * 0.4**i * 0.6 ** (19 - i) for i in range(5)
    )
    assert abs(p_value - expected) < 1e-12


def test_deterministic_variant_has_zero_conditional_rate():
    calibration = {
        index: value
        for index, value in enumerate(
            [0.0] * 15 + [0.25] * 6 + [0.5] * 2 + [1.0] * 2
        )
    }
    out = rx.selection_conditioned_certificate(
        calibration, calibration, base.lomo_instability_support(4, 2)
    )
    assert out["deterministic"]["threshold"] == 0.0
    assert out["deterministic"]["conditional_rate"] == 0.0
    assert out["deterministic"]["coverage"] == 0.6


def test_candidate_grids_are_fixed_and_cover_attainable_values():
    variance_support = rx.fixed_score_variance_support(25, 4)
    assert 0.0 in variance_support
    assert 0.25 in variance_support
    entropy_support = rx.fixed_vote_entropy_support(4, 3)
    assert rx._vote_entropy((1, 1, 2, 3), 3) in entropy_support
    assert rx.binary_majority_instability_support(3) == (0.0, 1 / 3)


@pytest.mark.parametrize("tiers", rx.SELECTION_TIERS)
def test_entropy_strictly_increases_with_eligible_m4_lomo(tiers):
    """For M=4, entropy and LOMO induce one ordering below u=1."""

    models = tuple(range(4))
    entropy_by_lomo = {}
    for pattern in product(range(1, tiers + 1), repeat=4):
        tier_maps = {
            model: {"item": pattern[model]} for model in models
        }
        lomo = base.instability_from_tiers(
            tier_maps, ["item"], models=models
        )["item"]
        if lomo < 1.0:
            entropy_by_lomo.setdefault(lomo, set()).add(
                rx._vote_entropy(pattern, tiers)
            )

    ordered = []
    for lomo in sorted(entropy_by_lomo):
        entropies = entropy_by_lomo[lomo]
        assert len(entropies) == 1
        ordered.append(next(iter(entropies)))
    assert all(left < right for left, right in zip(ordered, ordered[1:]))


def test_score_variance_values_lie_exactly_on_fixed_support():
    score_sets = {
        "reference": {
            "a": {"r1": 0.0, "r2": 1.0},
            "b": {"r1": 0.0, "r2": 1.0},
        },
        "calibration": {
            "a": {"x": 0.5, "y": 1.0},
            "b": {"x": 1.0, "y": 0.5},
        },
    }
    support = set(rx.fixed_score_variance_support(2, 2))
    scores = rx.score_variance_scores(
        score_sets, "calibration", ["a", "b"]
    )
    assert all(value in support for value in scores.values())
    # Both items have percentiles 0.50 and 0.75. Dividing the squared
    # deviations by M=2 gives 1/64; the sample-variance divisor would not.
    assert scores == {"x": 1 / 64, "y": 1 / 64}


def test_crc_uses_predeclared_candidate_absent_from_calibration_scores():
    selection = {index: 0.0 for index in range(25)}
    losses = {index: 0.0 for index in range(25)}
    threshold = rx.crc_threshold_for_selection(
        selection, losses, candidates=(0.0, 0.25)
    )
    assert threshold == 0.25


def test_ltt_uses_fixed_binary_lomo_support():
    calibration = {index: 0.0 for index in range(25)}
    test = {0: 0.0, 1: 0.25}
    out = rx.selection_conditioned_certificate(
        calibration, test, base.lomo_instability_support(4, 2)
    )
    assert out["ltt"]["threshold"] == 0.25
    assert out["ltt"]["coverage"] == 1.0


def test_binary_fast_lomo_matches_generic():
    rng = random.Random(0)
    for n_models in [4, 6]:
        tier_maps = rx.simulate_votes(rng, 40, n_models, 0.5, 0.3)
        models = list(range(n_models))
        items = list(range(40))
        fast = rx.binary_lomo_instability(tier_maps, items, models)
        generic = base.instability_from_tiers(tier_maps, items, models=models)
        assert all(
            abs(fast[item] - generic[item]) < 1e-12 for item in items
        )


def test_expected_lock_is_required(tmp_path):
    with pytest.raises(FileNotFoundError, match="sensitivity-analysis lock"):
        rx.validate_expected({}, tmp_path / "missing.json")


def test_expected_lock_mismatch_fails(tmp_path):
    lock = tmp_path / "expected.json"
    lock.write_text(
        json.dumps({
            "checks": [{
                "path": ["headline"],
                "expected": 0.5,
                "tolerance": 0,
            }]
        }),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="locked value mismatch"):
        rx.validate_expected({"headline": 0.4}, lock)


def test_packaged_sensitivity_results_match_expected_lock():
    results = json.loads(rx.OUT_JSON.read_text(encoding="utf-8"))
    rx.validate_expected(results, rx.EXPECTED_LOCK)


def test_packaged_results_match_locked_values():
    path = base.OUTPUTS / "sensitivity_analyses.json"
    if not path.exists():
        return  # full run not yet executed in this checkout
    with path.open(encoding="utf-8") as handle:
        results = json.load(handle)
    firm = results["firm"]
    locked = [
        (firm["selection"]["pairwise"]["2"]["lomo"]["coverage"], 0.776),
        (firm["selection"]["pairwise"]["2"]["score_variance"]["coverage"], 0.8002),
        (firm["selection"]["pairwise"]["2"]["dawid_skene"]["coverage"], 0.8008),
        (firm["vendor"]["pairwise"]["lomo"]["certified_flip"], 0.079049),
        (firm["vendor"]["pairwise"]["score_variance"]["certified_flip"], 0.163885),
        (firm["vendor"]["pairwise"]["dawid_skene"]["certified_flip"], 0.161028),
        (
            firm["selection_conditioned"]["pairwise"]["deterministic"][
                "mean_coverage"
            ],
            0.6108,
        ),
        (firm["selection_conditioned"]["pairwise"]["ltt"]["mean_coverage"], 0.708),
    ]
    for value, expected in locked:
        assert math.isclose(value, expected, rel_tol=0, abs_tol=1e-6)
