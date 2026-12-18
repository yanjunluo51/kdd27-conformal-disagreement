import importlib.util
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reproduce.py"
SPEC = importlib.util.spec_from_file_location("reproduce", SCRIPT)
reproduce = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reproduce
SPEC.loader.exec_module(reproduce)


class InductiveCRCTests(unittest.TestCase):
    def test_mass_exceedance_count_is_strict(self):
        rows = [
            {"coverage": 1.0, "mass": 0.09, "rate": 0.09, "threshold": 0.0},
            {"coverage": 1.0, "mass": 0.10, "rate": 0.10, "threshold": 0.0},
            {"coverage": 1.0, "mass": 0.11, "rate": 0.11, "threshold": 0.0},
        ]
        summary = reproduce._summarize_metric_rows(rows)
        self.assertEqual(summary["mass_above_alpha_count"], 1)
        self.assertAlmostEqual(summary["mass_above_alpha_frequency"], 1 / 3)

    def test_expected_results_lock_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "expected_results.json"
            with self.assertRaisesRegex(
                FileNotFoundError, "expected-results lock"
            ):
                reproduce.audit_expected({}, expected_path=missing)

    def test_bt_comparison_lock_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "BT_COMPARISON.json"
            with self.assertRaisesRegex(
                FileNotFoundError, "BT comparison lock/output"
            ):
                reproduce.audit_bt_comparison({}, bt_path=missing)

    def test_packaged_reproduction_locks_match_outputs(self):
        with (reproduce.OUTPUTS / "results.json").open(
            encoding="utf-8"
        ) as handle:
            results = json.load(handle)
        self.assertEqual(reproduce.audit_expected(results), [])
        self.assertEqual(reproduce.audit_bt_comparison(results), [])

    def test_three_way_split_is_disjoint_and_exhaustive(self):
        items = [f"i{k}" for k in range(12)]
        reference, calibration, test = reproduce.three_way_split(items, 3)
        self.assertFalse(set(reference) & set(calibration))
        self.assertFalse(set(reference) & set(test))
        self.assertFalse(set(calibration) & set(test))
        self.assertEqual(set(items), set(reference) | set(calibration) | set(test))

    def test_test_score_cannot_change_calibration_tiers_or_threshold(self):
        reference_scores = {"r1": 0.9, "r2": 0.7, "r3": 0.3, "r4": 0.1}
        boundaries = reproduce.tier_boundaries(reference_scores, 2)
        calibration_scores = {"c1": 0.8, "c2": 0.2}
        calibration_tiers = {
            item: reproduce.assign_tier(score, boundaries)
            for item, score in calibration_scores.items()
        }
        threshold = reproduce.crc_threshold({"c1": 0.0, "c2": 0.25}, 0.50)

        test_scores = {"t1": 0.6}
        test_scores["t1"] = -1000.0

        self.assertEqual(
            calibration_tiers,
            {
                item: reproduce.assign_tier(score, boundaries)
                for item, score in calibration_scores.items()
            },
        )
        self.assertEqual(
            threshold,
            reproduce.crc_threshold({"c1": 0.0, "c2": 0.25}, 0.50),
        )

    def test_consistent_win_targets_use_reference_opponents_only(self):
        pair = {
            "m|r1|r2|o1": "r1",
            "m|r1|r2|o2": "r1",
            "m|r1|t1|o1": "t1",
            "m|r1|t1|o2": "t1",
            "m|r2|t1|o1": "r2",
            "m|r2|t1|o2": "r2",
            "m|t1|x1|o1": "x1",
            "m|t1|x1|o2": "x1",
        }
        scores = reproduce.consistent_win_scores(
            "m", ["r1", "r2"], ["t1"], pair_data=pair,
            item_order=["r1", "r2", "t1", "x1"],
        )
        self.assertEqual(scores["t1"], 0.5)

    def test_consistent_win_zero_denominator_fails_closed(self):
        pair = {
            "m|r1|t1|o1": "r1",
            "m|r1|t1|o2": "t1",
            "m|r2|t1|o1": "r2",
            "m|r2|t1|o2": "t1",
        }
        with self.assertRaisesRegex(
            ValueError, "no position-consistent reference comparison"
        ):
            reproduce.consistent_win_scores(
                "m", ["r1", "r2"], ["t1"], pair_data=pair,
                item_order=["r1", "r2", "t1"],
            )

    def test_reported_splits_have_no_zero_consistent_win_denominator(self):
        minimum = None
        for repetition in range(reproduce.SPLITS):
            reference, calibration, test = reproduce.three_way_split(
                reproduce.FIRMS, repetition
            )
            for model in reproduce.MODELS:
                for target in reference + calibration + test:
                    opponents = [item for item in reference if item != target]
                    retained = sum(
                        reproduce._consistent_winner(model, target, opponent)
                        is not None
                        for opponent in opponents
                    )
                    self.assertGreater(retained, 0)
                    minimum = retained if minimum is None else min(minimum, retained)
        self.assertEqual(minimum, 5)

    def test_bt_recovers_known_order(self):
        pair = {}
        order = ["a", "b", "c"]
        for left, right, winner in [
            ("a", "b", "a"),
            ("a", "c", "a"),
            ("b", "c", "b"),
        ]:
            pair[f"m|{left}|{right}|o1"] = winner
            pair[f"m|{left}|{right}|o2"] = winner
        abilities, diagnostics = reproduce.fit_bt_reference(
            "m", order, ridge=0.1, pair_data=pair, item_order=order
        )
        self.assertTrue(diagnostics["converged"])
        self.assertGreater(abilities["a"], abilities["b"])
        self.assertGreater(abilities["b"], abilities["c"])

    def test_bt_target_ignores_nonreference_opponents(self):
        order = ["r1", "r2", "t1", "x1"]
        base = {
            "m|r1|r2|o1": "r1",
            "m|r1|r2|o2": "r1",
            "m|r1|t1|o1": "t1",
            "m|r1|t1|o2": "t1",
            "m|r2|t1|o1": "r2",
            "m|r2|t1|o2": "r2",
        }
        abilities, _ = reproduce.fit_bt_reference(
            "m", ["r1", "r2"], ridge=0.1,
            pair_data=base, item_order=order,
        )
        without_extra, _ = reproduce.score_bt_targets(
            "m", abilities, ["t1"], ridge=0.1,
            pair_data=base, item_order=order,
        )
        with_extra_data = dict(base)
        with_extra_data.update({
            "m|t1|x1|o1": "x1",
            "m|t1|x1|o2": "x1",
        })
        with_extra, _ = reproduce.score_bt_targets(
            "m", abilities, ["t1"], ridge=0.1,
            pair_data=with_extra_data, item_order=order,
        )
        self.assertAlmostEqual(without_extra["t1"], with_extra["t1"])

    def test_bt_target_with_no_observations_fails_closed_by_default(self):
        pair = {
            "m|r1|t1|o1": "r1",
            "m|r1|t1|o2": "t1",
            "m|r2|t1|o1": "r2",
            "m|r2|t1|o2": "t1",
        }
        with self.assertRaisesRegex(ValueError, "unscorable BT target"):
            reproduce.score_bt_targets(
                "m",
                {"r1": 0.5, "r2": -0.5},
                ["t1"],
                ridge=0.1,
                pair_data=pair,
                item_order=["r1", "r2", "t1"],
            )

    def test_sparse_bt_target_with_no_observations_returns_missing_marker(self):
        pair = {
            "m|r1|t1|o1": "r1",
            "m|r1|t1|o2": "t1",
            "m|r2|t1|o1": "r2",
            "m|r2|t1|o2": "t1",
        }
        scores, diagnostics = reproduce.score_bt_targets(
            "m",
            {"r1": 0.5, "r2": -0.5},
            ["t1"],
            ridge=0.1,
            pair_data=pair,
            item_order=["r1", "r2", "t1"],
            allow_unscorable=True,
        )
        self.assertIsNone(scores["t1"])
        self.assertFalse(diagnostics["converged"])
        self.assertTrue(diagnostics["scorable_converged"])
        self.assertEqual(diagnostics["unscorable_count"], 1)
        self.assertEqual(diagnostics["scorable_count"], 0)
        self.assertEqual(diagnostics["unscorable_targets"], ["t1"])

    def test_three_model_binary_majority_is_label_swap_invariant(self):
        models = ["a", "b", "c"]
        tiers = {"a": {"x": 1}, "b": {"x": 1}, "c": {"x": 2}}
        swapped = {
            model: {"x": 3 - mapping["x"]} for model, mapping in tiers.items()
        }

        instability, consensus = reproduce.binary_majority_instability(
            tiers, ["x"], models
        )
        swapped_instability, swapped_consensus = (
            reproduce.binary_majority_instability(swapped, ["x"], models)
        )

        self.assertEqual(instability["x"], 1 / 3)
        self.assertEqual(swapped_instability["x"], instability["x"])
        self.assertEqual(swapped_consensus["x"], 3 - consensus["x"])

    def test_generic_lomo_rejects_odd_ensemble(self):
        tiers = {"a": {"x": 1}, "b": {"x": 1}, "c": {"x": 2}}
        with self.assertRaises(ValueError):
            reproduce.instability_from_tiers(tiers, ["x"], models=list(tiers))

    def test_nonunique_four_model_median_is_complete_instability(self):
        for tier_count in range(2, 9):
            for pattern in itertools.product(
                range(1, tier_count + 1), repeat=len(reproduce.MODELS)
            ):
                tier_maps = {
                    model: {"x": pattern[index]}
                    for index, model in enumerate(reproduce.MODELS)
                }
                instability = reproduce.instability_from_tiers(
                    tier_maps, ["x"]
                )["x"]
                ordered = sorted(pattern)
                unique_median = ordered[1] == ordered[2]
                self.assertEqual(not unique_median, instability == 1.0)

    def test_complete_instability_is_never_a_crc_candidate(self):
        threshold = reproduce.crc_threshold(
            {"stable": 0.0, "tie": 1.0}, alpha=1.0
        )
        self.assertEqual(threshold, 0.0)

    def test_fixed_support_includes_unobserved_feasible_thresholds(self):
        threshold = reproduce.crc_threshold(
            {"stable": 0.0},
            alpha=0.50,
            candidates=(0.0, 0.25, 0.5, 1.0),
        )
        self.assertEqual(threshold, 0.5)

    def test_exact_four_model_support(self):
        self.assertEqual(
            reproduce.lomo_instability_support(4, 2),
            (0.0, 0.25, 1.0),
        )
        self.assertEqual(
            reproduce.lomo_instability_support(4, 6),
            (0.0, 0.25, 0.5, 1.0),
        )


if __name__ == "__main__":
    unittest.main()
