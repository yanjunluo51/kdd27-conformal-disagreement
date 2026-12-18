import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_firm_panel.py"
SPEC = importlib.util.spec_from_file_location("prepare_firm_panel", SCRIPT)
prepare = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare
SPEC.loader.exec_module(prepare)


class SamplingDesignTests(unittest.TestCase):
    def test_released_panel_matches_published_proxy_constants(self):
        import csv
        with open(prepare.PANEL_PATH, encoding="utf-8") as handle:
            columns = next(csv.reader(handle))
        if "selection_proxy" not in columns:
            self.skipTest("firm-level financial attributes are withheld from the public release")
        result = prepare.verify_released_panel()
        self.assertEqual(result["rows"], 75)
        self.assertLessEqual(result["maximum_rounding_error"], 0.004)

    def test_declared_industry_weights_are_complete(self):
        design = prepare.load_design()
        self.assertEqual(
            design["proxy"]["industry_weights"],
            {"B06": 0.9, "C25": 0.85, "C26": 0.7,
             "C30": 0.8, "C31": 0.9, "D44": 1.0},
        )


if __name__ == "__main__":
    unittest.main()
