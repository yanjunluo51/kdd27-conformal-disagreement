import copy
import gzip
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rewardbench2_panel_sensitivity as panels


class RewardBenchPanelSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(
            ROOT / "data" / "rewardbench2_panel8_pairwise_votes.json.gz",
            "rt",
            encoding="utf-8",
        ) as handle:
            cls.payload = json.load(handle)

    def test_enumerates_every_even_subpanel(self):
        result = panels.run(self.payload)
        self.assertEqual(result["total_panels"], 99)
        self.assertEqual(result["summary_by_panel_size"]["4"]["panels"], 70)
        self.assertEqual(result["summary_by_panel_size"]["6"]["panels"], 28)
        self.assertEqual(result["summary_by_panel_size"]["8"]["panels"], 1)

    def test_derived_input_carries_locked_global_split(self):
        protocol = panels.gold.load_split_protocol()
        self.assertEqual(
            self.payload["split_protocol_version"],
            protocol["protocol_version"],
        )
        self.assertEqual(
            self.payload["split_seed_integer"], protocol["seed_integer"]
        )
        self.assertEqual(self.payload["split_rule"], panels.gold.SPLIT_RULE)
        digest = panels.gold.validate_pair_splits(self.payload["pairs"])
        self.assertEqual(self.payload["split_assignment_sha256"], digest)

    def test_run_rejects_tampered_split_assignment(self):
        tampered = copy.deepcopy(self.payload)
        first = tampered["pairs"][0]
        first["split"] = (
            "test" if first["split"] == "calibration" else "calibration"
        )
        with self.assertRaisesRegex(ValueError, "split labels|locked global"):
            panels.run(tampered)

    def test_gold_labels_cannot_change_threshold(self):
        rows = self.payload["pairs"]
        indices = (0, 1, 2, 3, 4, 5)
        baseline = panels.evaluate_panel(rows, self.payload["models"], indices)
        flipped = copy.deepcopy(rows)
        for row in flipped:
            row["gold_label"] = 1 - row["gold_label"]
        changed = panels.evaluate_panel(flipped, self.payload["models"], indices)
        self.assertEqual(baseline["crc_threshold"], changed["crc_threshold"])
        self.assertEqual(
            baseline["calibration_corrected_mass"],
            changed["calibration_corrected_mass"],
        )

    def test_every_panel_uses_the_common_test_pair_count(self):
        result = panels.run(self.payload)
        counts = {row["crc"]["pairs"] for row in result["panels"]}
        self.assertEqual(counts, {2632})


if __name__ == "__main__":
    unittest.main()
