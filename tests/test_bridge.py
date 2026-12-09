import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattice import sozograph_bridge as B  # noqa: E402

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


class BridgeTests(unittest.TestCase):
    def test_markings_map_to_families(self):
        cases = {">PP<": "PP", ">PP-GF30<": "PP", "triangle 2 HDPE": "PE", ">PE-LD<": "PE", "PETE 1": "PET",
                 ">ABS<": "ABS", ">PA66-GF30<": "PA", "5": "PP", "none found": None, ">PC<": "PC", "HIPS": "PS"}
        for text, fam in cases.items():
            self.assertEqual(B.family_for_marking(text), fam, text)

    def test_first_timer_sits_at_the_prior(self):
        c = B.competence({}, "bonding", NOW)
        self.assertAlmostEqual(c.mean, 0.5)
        self.assertEqual(c.freshness, 0.0)

    def test_outcomes_move_competence_and_fade_with_time(self):
        p = {}
        for _ in range(6):
            p = B.record_outcome(p, "bonding", True, "2026-12-01")
        fresh = B.competence(p, "bonding", NOW)
        stale = B.competence(p, "bonding", datetime(2029, 12, 1, tzinfo=timezone.utc))
        self.assertGreater(fresh.mean, 0.75)
        self.assertLess(stale.mean, fresh.mean)
        self.assertGreater(stale.mean, 0.5)

    def test_physics_blocks_glue_on_polyolefin_for_everyone(self):
        expert = {}
        for _ in range(30):
            expert = B.record_outcome(expert, "bonding", True, "2026-12-08")
        rec = B.recommend("PP", expert, NOW)
        glue = [m for m in rec["methods"] if m["method"] == "cyanoacrylate"][0]
        self.assertLess(glue["p_hold"], 0.2)
        self.assertEqual(rec["methods"][0]["method"], "mechanical")
        self.assertIn("field-unvalidated", rec["label"])

    def test_novice_gets_extra_steps_and_expert_does_not(self):
        novice = B.recommend("PS", {}, NOW)
        weld = [m for m in novice["methods"] if m["method"] == "solvent_weld"][0]
        self.assertTrue(weld["extra_steps"])
        expert = {}
        for _ in range(20):
            expert = B.record_outcome(expert, "solvent_welding", True, "2026-12-08")
        weld_e = [m for m in B.recommend("PS", expert, NOW)["methods"] if m["method"] == "solvent_weld"][0]
        self.assertFalse(weld_e["extra_steps"])
        self.assertGreater(weld_e["p_hold"], weld["p_hold"])

    def test_semicrystalline_never_solvent_welded(self):
        for fam in ("PE", "PP", "PET", "PA", "POM"):
            self.assertLess(B.physics_prior(fam, "solvent_weld")[0], 0.1)

    def test_unknown_domain_rejected(self):
        with self.assertRaises(ValueError):
            B.record_outcome({}, "juggling", True, "2026-12-01")


if __name__ == "__main__":
    unittest.main()
