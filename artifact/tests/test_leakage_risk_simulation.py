import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import leakage_risk_simulation as simulation


class LeakageRiskSimulationTests(unittest.TestCase):
    def test_repetition_is_deterministic(self):
        first = simulation.one_repetition(random.Random(17), 25, 0.5)
        second = simulation.one_repetition(random.Random(17), 25, 0.5)
        self.assertEqual(first, second)

    def test_all_predeclared_methods_return_bounded_metrics(self):
        result = simulation.one_repetition(random.Random(31), 25, 0.0)
        self.assertEqual(set(result), set(simulation.METHODS))
        for row in result.values():
            self.assertGreaterEqual(row["mass"], 0.0)
            self.assertLessEqual(row["mass"], 1.0)
            self.assertGreaterEqual(row["coverage"], 0.0)
            self.assertLessEqual(row["coverage"], 1.0)

    def test_small_run_covers_all_settings(self):
        result = simulation.run(repetitions=3, seed=19)
        self.assertEqual(len(result["settings"]), 6)
        for setting in result["settings"]:
            self.assertEqual(set(setting["methods"]), set(simulation.METHODS))


if __name__ == "__main__":
    unittest.main()
