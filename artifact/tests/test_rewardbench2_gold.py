import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rewardbench2_gold.py"
SPEC = importlib.util.spec_from_file_location("rewardbench2_gold", SCRIPT)
gold = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gold
SPEC.loader.exec_module(gold)


class RewardBenchGoldTests(unittest.TestCase):
    def test_four_model_binary_tie_forces_abstention(self):
        instability, prediction = gold._lomo_binary_instability((1, 1, 0, 0))
        self.assertEqual(instability, 1.0)
        self.assertIsNone(prediction)

    def test_binary_rule_is_label_swap_invariant(self):
        instability, prediction = gold._lomo_binary_instability((1, 1, 1, 0))
        swapped_instability, swapped_prediction = gold._lomo_binary_instability(
            (0, 0, 0, 1)
        )
        self.assertEqual(instability, 0.25)
        self.assertEqual(instability, swapped_instability)
        self.assertEqual(prediction, 1 - swapped_prediction)

    def test_eight_model_support_and_tie_rule(self):
        self.assertEqual(
            gold.binary_lomo_support(8),
            (0.0, 0.125, 0.25, 0.375, 1.0),
        )
        instability, prediction = gold._lomo_binary_instability(
            (1, 1, 1, 1, 0, 0, 0, 0)
        )
        self.assertEqual(instability, 1.0)
        self.assertIsNone(prediction)

    def test_prompt_crc_searches_fixed_support(self):
        rows = [{"prompt_id": "a", "instability": 0.0}]
        threshold, _ = gold.prompt_crc_threshold(
            rows, alpha=0.50, candidates=(0.0, 0.125, 0.25, 0.375, 1.0)
        )
        self.assertEqual(threshold, 0.375)

    def test_prompt_split_precedes_pair_expansion(self):
        source_rows = [str(index) for index in range(6)]
        split = gold.prompt_splits(source_rows)
        self.assertEqual(set(split), set(source_rows))
        self.assertEqual(list(split.values()).count("calibration"), 3)
        self.assertEqual(list(split.values()).count("test"), 3)

    def test_prompt_split_uses_only_source_row_and_frozen_seed(self):
        source_rows = [str(index) for index in range(6)]
        split = gold.prompt_splits(source_rows)
        calibration = {
            key for key, label in split.items() if label == "calibration"
        }
        self.assertEqual(calibration, {"1", "2", "5"})
        self.assertEqual(len(calibration), len(source_rows) // 2)

    def test_frozen_split_protocol_is_loaded_and_validated(self):
        protocol = gold.load_split_protocol()
        self.assertEqual(
            protocol["protocol_version"], "rewardbench2-global-uniform-v1"
        )
        self.assertEqual(protocol["seed_integer"], 873826021084676092)

    def test_derived_split_validation_rejects_stale_assignment(self):
        source_rows = [str(index) for index in range(6)]
        split = gold.prompt_splits(source_rows)
        rows = [
            {
                "source_row": int(source_row),
                "subset": "A" if int(source_row) % 2 else "B",
                "split": split[source_row],
            }
            for source_row in source_rows
        ]
        gold.validate_pair_splits(rows, require_frozen_universe=False)
        rows[0]["split"] = (
            "test" if rows[0]["split"] == "calibration" else "calibration"
        )
        with self.assertRaisesRegex(ValueError, "locked global prompt split"):
            gold.validate_pair_splits(rows, require_frozen_universe=False)

    def test_assignment_is_invariant_to_subset_and_gold_metadata(self):
        source_rows = [str(index) for index in range(6)]
        split = gold.prompt_splits(source_rows)
        first = [
            {
                "source_row": int(source_row),
                "subset": "A",
                "gold_label": 0,
                "split": split[source_row],
            }
            for source_row in source_rows
        ]
        second = [
            {
                **row,
                "subset": "B" if row["source_row"] % 2 else "C",
                "gold_label": 1,
            }
            for row in first
        ]
        self.assertEqual(
            gold.validate_pair_splits(first, require_frozen_universe=False),
            gold.validate_pair_splits(second, require_frozen_universe=False),
        )

    def test_prompt_crc_uses_prompt_level_losses(self):
        rows = []
        for prompt, values in (("a", (0.25, 0.25, 0.25)), ("b", (0.0,))):
            for value in values:
                rows.append({"prompt_id": prompt, "instability": value})
        threshold, diagnostics = gold.prompt_crc_threshold(rows, alpha=0.50)
        self.assertEqual(threshold, 0.25)
        self.assertEqual(diagnostics["0.25"]["prompt_mass"], 0.125)

    def test_pair_duplication_within_prompt_does_not_change_prompt_mass(self):
        base = [
            {"prompt_id": "a", "instability": 0.25},
            {"prompt_id": "b", "instability": 0.0},
        ]
        duplicated = base + [
            {"prompt_id": "a", "instability": 0.25},
            {"prompt_id": "a", "instability": 0.25},
        ]
        _, base_diagnostics = gold.prompt_crc_threshold(base, alpha=0.50)
        _, duplicated_diagnostics = gold.prompt_crc_threshold(
            duplicated, alpha=0.50
        )
        self.assertEqual(
            base_diagnostics["0.25"]["prompt_mass"],
            duplicated_diagnostics["0.25"]["prompt_mass"],
        )

    def test_build_pairs_records_source_id_mismatch(self):
        model_names = [spec["model"] for spec in gold.MODEL_FILES]
        models = {}
        for model_index, model in enumerate(model_names):
            models[model] = [
                {
                    "source_id": "wrong" if model_index == 0 else "0",
                    "subset": "Factuality",
                    "num_correct": 1,
                    "scores": (4.0, 3.0, 2.0, 1.0),
                },
                {
                    "source_id": "1",
                    "subset": "Factuality",
                    "num_correct": 1,
                    "scores": (4.0, 3.0, 2.0, 1.0),
                },
            ]
        pairs, excluded, mismatches = gold.build_pairs(
            models, require_frozen_split=False
        )
        self.assertEqual(len(pairs), 6)
        self.assertEqual(excluded, 0)
        self.assertEqual(mismatches, 1)
        self.assertEqual(
            {row["split"] for row in pairs}, {"calibration", "test"}
        )


if __name__ == "__main__":
    unittest.main()
