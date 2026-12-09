import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattice import sozograph_bridge as B  # noqa: E402

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


class MarkingTests(unittest.TestCase):
    def test_single_families(self):
        cases = {">PP<": "PP", ">PP-GF30<": "PP", "triangle 2 HDPE": "PE", ">PE-LD<": "PE", ">PE-HD<": "PE",
                 "PETE 1": "PET", "PET 1": "PET", ">ABS<": "ABS", ">PA66-GF30<": "PA", ">PA6-GF30<": "PA",
                 "5": "PP", "05": "PP", "05 PP": "PP", ">PC<": "PC", "HIPS": "PS", "PS 6": "PS", "LDPE 4": "PE",
                 ">PMMA<": "PMMA", ">POM<": "POM", ">PVC-U<": "PVC", "(PP)": "PP", "#5": "PP"}
        for text, fam in cases.items():
            self.assertEqual(B.family_for_marking(text), fam, text)

    def test_blends_and_outside_polymers_are_other(self):
        for text in (">PC/ABS<", ">PC-ABS<", ">ABS+PC<", ">PP+EPDM<", ">PP-EPDM<", "7 OTHER", "7", ">TPE<", ">PBT-GF30<", "PET-G", "(PC/ABS)"):
            self.assertEqual(B.family_for_marking(text), "Other", text)

    def test_nothing_readable_is_none(self):
        for text in ("none found", "", "CAV 2", "1/4", "MADE IN CHINA"):
            self.assertIsNone(B.family_for_marking(text), text)


class CompetenceTests(unittest.TestCase):
    def test_first_timer_sits_at_the_prior(self):
        c = B.competence({}, "bonding", NOW)
        self.assertAlmostEqual(c.mean, 0.5)
        self.assertEqual(c.freshness, 0.0)

    def test_outcomes_move_competence_and_fade(self):
        p = {}
        for _ in range(6):
            p = B.record_outcome(p, "bonding", True, "2026-12-01")
        fresh = B.competence(p, "bonding", NOW)
        stale = B.competence(p, "bonding", datetime(2029, 12, 1, tzinfo=timezone.utc))
        self.assertGreater(fresh.mean, 0.75)
        self.assertLess(stale.mean, fresh.mean)

    def test_new_outcome_cannot_revive_old_evidence(self):
        p = {}
        for _ in range(20):
            p = B.record_outcome(p, "bonding", True, "2021-12-01")
        p = B.record_outcome(p, "bonding", False, "2026-12-09")
        self.assertLess(B.competence(p, "bonding", NOW).mean, 0.5)

    def test_legacy_aggregate_record_still_reads(self):
        p = {"skills": {"repair.bonding": {"held": 3, "failed": 0, "last_practised": "2026-12-01"}}}
        self.assertGreater(B.competence(p, "bonding", NOW).mean, 0.6)

    def test_lower_bound_is_exact_beta_quantile(self):
        c = B.Competence("bonding", 2.0, 2.0, 1.0)
        self.assertAlmostEqual(c.lower, 0.1958, places=3)

    def test_unknown_domain_rejected(self):
        with self.assertRaises(ValueError):
            B.record_outcome({}, "juggling", True, "2026-12-01")


class RecommendTests(unittest.TestCase):
    def test_physics_blocks_glue_on_polyolefin_for_everyone(self):
        expert = {}
        for _ in range(30):
            expert = B.record_outcome(expert, "bonding", True, "2026-12-08")
        rec = B.recommend("PP", expert, NOW)
        glue = [m for m in rec["methods"] if m["method"] == "cyanoacrylate"][0]
        self.assertLess(glue["ranking_score"], 0.2)
        self.assertEqual(rec["methods"][0]["method"], "mechanical")
        self.assertIn("field-unvalidated", rec["label"])
        self.assertIn("not a success rate", rec["score_note"])

    def test_novice_gets_method_specific_steps_and_expert_does_not(self):
        weld = [m for m in B.recommend("PS", {}, NOW)["methods"] if m["method"] == "solvent_weld"][0]
        self.assertTrue(any("open window" in s for s in weld["extra_steps"]))
        expert = {}
        for _ in range(20):
            expert = B.record_outcome(expert, "solvent_welding", True, "2026-12-08")
        weld_e = [m for m in B.recommend("PS", expert, NOW)["methods"] if m["method"] == "solvent_weld"][0]
        self.assertFalse(weld_e["extra_steps"])
        self.assertGreater(weld_e["ranking_score"], weld["ranking_score"])

    def test_safety_rules(self):
        for fam in ("PE", "PP", "PET", "PA", "POM"):
            self.assertLess(B.physics_prior(fam, "solvent_weld")[0], 0.1)
        p, why = B.physics_prior("PVC", "heat_weld")
        self.assertEqual(p, 0.0)
        self.assertIn("hydrogen chloride", why)

    def test_unknown_plastic_favours_mechanical_without_crashing(self):
        for fam in ("Other", "None", "XYZ"):
            rec = B.recommend(fam, {}, NOW)
            self.assertEqual(rec["methods"][0]["method"], "mechanical")


if __name__ == "__main__":
    unittest.main()
