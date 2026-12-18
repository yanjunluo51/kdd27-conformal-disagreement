"""Regression tests for the finite-sample feasibility audit."""

import json
import random
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import calibration_feasibility as feasibility  # noqa: E402
import reproduce as base  # noqa: E402


def test_ordinal_lomo_fast_pattern_matches_generic_implementation():
    rng = random.Random(11)
    for model_count in (4, 6, 8):
        for tier_count in (2, 3, 4):
            votes = [rng.randrange(1, tier_count + 1) for _ in range(model_count)]
            tier_maps = {
                model: {"item": vote}
                for model, vote in enumerate(votes)
            }
            generic = base.instability_from_tiers(
                tier_maps, ["item"], models=list(range(model_count))
            )["item"]
            assert feasibility.lomo_instability_for_votes(votes) == generic
    for model_count in (4, 6):
        for tier_count in (2, 3, 4):
            assert feasibility.lomo_support_from_counts(
                model_count, tier_count
            ) == base.lomo_instability_support(model_count, tier_count)


def test_small_feasibility_run_is_deterministic_and_uses_full_grid():
    first = feasibility.run_feasibility(repetitions=3, test_n=8)
    second = feasibility.run_feasibility(repetitions=3, test_n=8)
    assert first == second
    assert len(first["rows"]) == 96
    assert first["selection_uses_gold"] is False
    assert first["calibration_sizes_are_nested_prefixes"] is True


def test_odd_model_panel_is_rejected():
    with pytest.raises(ValueError, match="even"):
        feasibility.run_feasibility(
            repetitions=1, test_n=4, model_counts=(5,),
            tier_counts=(2,), calibration_sizes=(3,),
            shared_probabilities=(0.0,),
        )


def test_expected_lock_is_required(tmp_path):
    with pytest.raises(FileNotFoundError, match="feasibility lock"):
        feasibility.validate_expected({}, tmp_path / "missing.json")


def test_packaged_results_match_expected_lock():
    results = json.loads(
        feasibility.DEFAULT_OUTPUT.read_text(encoding="utf-8")
    )
    feasibility.validate_expected(results, feasibility.DEFAULT_EXPECTED)


def test_packaged_feasibility_results_match_locked_design():
    path = base.OUTPUTS / "calibration_feasibility.json"
    if not path.exists():
        return
    results = json.loads(path.read_text(encoding="utf-8"))
    assert results["repetitions_per_configuration"] == 1000
    assert results["test_n"] == 200
    assert results["model_counts"] == [4, 6, 8, 12]
    assert results["tier_counts"] == [2, 3, 4]
    assert results["calibration_sizes"] == [25, 50, 100, 200]
    assert len(results["rows"]) == 96
    assert results["selection_uses_gold"] is False
    assert results["all_mass_controlled_three_se"] is True


def test_lock_mismatch_does_not_write_outputs(tmp_path, monkeypatch):
    expected = tmp_path / "expected.json"
    expected.write_text(
        json.dumps({
            "checks": [{
                "path": ["sentinel"],
                "expected": 1,
                "tolerance": 0,
            }]
        }),
        encoding="utf-8",
    )
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    figure = tmp_path / "results.pdf"
    monkeypatch.setattr(
        feasibility,
        "run_feasibility",
        lambda repetitions, test_n: {"sentinel": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibration_feasibility.py",
            "--output", str(output),
            "--markdown", str(markdown),
            "--figure", str(figure),
            "--expected", str(expected),
        ],
    )
    with pytest.raises(AssertionError, match="locked value mismatch"):
        feasibility.main()
    assert not output.exists()
    assert not markdown.exists()
    assert not figure.exists()
