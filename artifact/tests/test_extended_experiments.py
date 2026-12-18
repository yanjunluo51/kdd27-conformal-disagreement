import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "extended_experiments.py"
SPEC = importlib.util.spec_from_file_location("extended_experiments", SCRIPT)
extended = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extended
SPEC.loader.exec_module(extended)


class ExtendedExperimentTests(unittest.TestCase):
    def test_custom_split_is_disjoint_and_respects_sizes(self):
        items = [f"i{k}" for k in range(15)]
        reference, calibration, test = extended.custom_split(
            items, repetition=7, sizes=(4, 5, 6)
        )
        self.assertEqual((len(reference), len(calibration), len(test)), (4, 5, 6))
        self.assertFalse(set(reference) & set(calibration))
        self.assertFalse(set(reference) & set(test))
        self.assertFalse(set(calibration) & set(test))
        self.assertEqual(set(items), set(reference) | set(calibration) | set(test))

    def test_stratum_balanced_split_has_8_or_9_per_cell(self):
        reference, calibration, test = extended.stratum_balanced_split(
            extended.base.FIRMS, repetition=5
        )
        self.assertEqual((len(reference), len(calibration), len(test)), (25, 25, 25))
        for partition in (reference, calibration, test):
            counts = {
                label: sum(
                    extended.FIRM_STRATA[item] == label for item in partition
                )
                for label in set(extended.FIRM_STRATA.values())
            }
            self.assertEqual(sorted(counts.values()), [8, 8, 9])
        self.assertEqual(
            set(extended.base.FIRMS),
            set(reference) | set(calibration) | set(test),
        )

    def test_reference_only_subsets_are_nested_and_deterministic(self):
        reference, _, _ = extended.base.three_way_split(
            extended.base.FIRMS, repetition=3
        )
        first = extended.nested_reference_subsets(reference, repetition=3)
        second = extended.nested_reference_subsets(reference, repetition=3)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), [15, 20, 25])
        self.assertEqual(set(first[15]) & set(first[20]), set(first[15]))
        self.assertEqual(set(first[20]) & set(first[25]), set(first[20]))
        self.assertEqual(set(first[25]), set(reference))

    def test_reference_only_full_size_matches_primary_split(self):
        results = extended.reference_only_sensitivity(splits=2)
        for scheme in ("absolute", "consistent_win"):
            full = results[scheme][-1]
            self.assertEqual(full["reference"], 25)
            self.assertAlmostEqual(full["selected_set_jaccard_vs_R25"], 1.0)
            self.assertAlmostEqual(full["mean_abs_boundary_shift_vs_R25"], 0.0)

    def test_sparse_target_scoring_ignores_unselected_anchor(self):
        pair = {
            "m|r1|r2|o1": "r1",
            "m|r1|r2|o2": "r1",
            "m|r1|t1|o1": "t1",
            "m|r1|t1|o2": "t1",
            "m|r2|t1|o1": "r2",
            "m|r2|t1|o2": "r2",
        }
        order = ["r1", "r2", "t1"]
        selected = {"r1": 0.0}
        before, _ = extended.base.score_bt_targets(
            "m", selected, ["t1"], ridge=0.1,
            pair_data=pair, item_order=order,
        )
        changed = dict(pair)
        changed["m|r2|t1|o1"] = "t1"
        changed["m|r2|t1|o2"] = "t1"
        after, _ = extended.base.score_bt_targets(
            "m", selected, ["t1"], ridge=0.1,
            pair_data=changed, item_order=order,
        )
        self.assertAlmostEqual(before["t1"], after["t1"])

    def test_order_aware_bt_recovers_order_with_position_effect(self):
        items = ["a", "b", "c", "d", "e", "f"]
        truth = {item: 1.25 - 0.5 * index for index, item in enumerate(items)}
        delta = 0.8
        pair = {}
        for left_index, left in enumerate(items):
            for right in items[left_index + 1:]:
                for order, sign in [("o1", 1.0), ("o2", -1.0)]:
                    eta = truth[left] - truth[right] + sign * delta
                    pair[f"m|{left}|{right}|{order}"] = left if eta > 0 else right
        abilities, fitted_delta, diagnostics = (
            extended.fit_order_aware_reference(
                "m", items, pair_data=pair, item_order=items
            )
        )
        self.assertTrue(diagnostics["converged"])
        self.assertGreater(fitted_delta, 0)
        for better, worse in zip(items, items[1:]):
            self.assertGreater(abilities[better], abilities[worse])

    def test_crc_monte_carlo_is_deterministic(self):
        first = extended.crc_monte_carlo(repetitions=30, test_size=20)
        second = extended.crc_monte_carlo(repetitions=30, test_size=20)
        self.assertEqual(first, second)

    def test_vendor_summary_excludes_empty_certified_sets(self):
        rows = [
            {
                "certified_flip": 0.1, "panel_flip": 0.3,
                "panel_scorable_fraction": 0.8,
                "certified_coverage": 0.5, "empty": False,
            },
            {
                "certified_flip": None, "panel_flip": 0.2,
                "panel_scorable_fraction": 0.6,
                "certified_coverage": 0.0, "empty": True,
            },
        ]
        summary = extended.summarize_vendor(rows)
        self.assertAlmostEqual(summary["certified_flip"], 0.1)
        self.assertAlmostEqual(summary["panel_flip"], 0.25)
        self.assertAlmostEqual(summary["panel_scorable_fraction"], 0.7)
        self.assertAlmostEqual(summary["certified_coverage"], 0.25)
        self.assertAlmostEqual(summary["empty_certificate_frequency"], 0.5)

    def test_unscorable_sparse_item_is_forced_to_abstain(self):
        models = ["a", "b", "c", "d"]
        calibration = [f"c{index}" for index in range(25)]
        test = ["scorable", "unscorable"]
        score_sets = {
            "reference": {
                model: {"r_low": 0.0, "r_high": 1.0} for model in models
            },
            "calibration": {
                model: {item: 0.8 for item in calibration} for model in models
            },
            "test": {
                model: {item: 0.8 for item in test} for model in models
            },
        }
        score_sets["calibration"]["d"][calibration[-1]] = None
        score_sets["test"]["d"]["unscorable"] = None

        with self.assertRaisesRegex(ValueError, "unscorable target"):
            extended.binary_metrics(
                score_sets, calibration, test, models=models
            )

        metrics = extended.binary_metrics(
            score_sets,
            calibration,
            test,
            models=models,
            force_abstain_unscorable=True,
        )
        self.assertEqual(metrics["calibration_forced_abstention_items"], 1)
        self.assertEqual(metrics["test_forced_abstention_items"], 1)
        self.assertAlmostEqual(metrics["test_scorable_fraction"], 0.5)
        self.assertAlmostEqual(metrics["coverage"], 0.5)
        self.assertAlmostEqual(metrics["mass"], 0.0)

        vendor_rows = extended.vendor_observations(
            score_sets,
            calibration,
            test,
            models=models,
            force_abstain_unscorable=True,
        )
        self.assertEqual(len(vendor_rows), len(models))
        for row in vendor_rows:
            self.assertAlmostEqual(row["certified_coverage"], 0.5)
            self.assertAlmostEqual(row["certified_flip"], 0.0)
            self.assertAlmostEqual(row["panel_flip"], 0.0)
            self.assertAlmostEqual(row["panel_scorable_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
