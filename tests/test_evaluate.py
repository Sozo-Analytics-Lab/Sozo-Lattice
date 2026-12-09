import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import Table  # noqa: E402


class EvaluateTableTests(unittest.TestCase):
    def test_tolerances(self):
        t = Table()
        t.add("x", "rel ok", 100.05, 100.0, "rel")
        t.add("x", "rel bad", 100.2, 100.0, "rel")
        t.add("x", "cov ok", 0.9015, 0.9, "cov")
        t.add("x", "cov bad", 0.903, 0.9, "cov")
        t.add("x", "rho ok", 0.684, 0.685, "rho")
        t.add("x", "exact bad", 8183, 8184, "exact")
        t.add("x", "both empty", None, None, "rel")
        self.assertEqual([r["status"] for r in t.rows], ["OK", "MISMATCH", "OK", "MISMATCH", "OK", "MISMATCH", "OK"])

    def test_skips_do_not_fail(self):
        t = Table()
        t.add("x", "ok", 1, 1, "exact")
        t.skip("y", "input absent")
        self.assertTrue(t.print())

    def test_published_quantiles_agree(self):
        q = json.loads((ROOT / "weights" / "conformal_quantiles.json").read_text())["quantiles"]
        g2 = json.loads((ROOT / "eval" / "g2_results.json").read_text())["R2"]["quantiles"]
        self.assertEqual(q, g2)


if __name__ == "__main__":
    unittest.main()
