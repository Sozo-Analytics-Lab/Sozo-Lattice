import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lattice import polymer as P  # noqa: E402


class PolymerTests(unittest.TestCase):
    def test_polyethylene_lengths_share_one_oligomer(self):
        self.assertEqual(P.oligomer("*C*"), P.oligomer("*CC*"))
        self.assertEqual(P.oligomer("*CC*"), P.oligomer("*CCCC*"))

    def test_ptfe_forms_match(self):
        self.assertEqual(P.oligomer("*C(F)(F)*"), P.oligomer("*C(F)(F)C(*)(F)F"))

    def test_canonical_ignores_stereo_and_writing_order(self):
        self.assertEqual(P.canonical("*C[C@H](*)C"), P.canonical("*CC(*)C"))
        self.assertEqual(P.canonical("C(*)C*"), P.canonical("*CC*"))

    def test_aromatic_oligomer_sanitises(self):
        self.assertIn("c", P.oligomer("*c1ccc(*)cc1"))

    def test_invalid_units_are_rejected(self):
        for bad in ("CC", "*CC", "*C(*)C*", "not a smiles", "**"):
            with self.assertRaises(Exception):
                P.periodic_graph(bad)

    def test_periodic_graph_closes_the_chain(self):
        g = P.periodic_graph("*CC(*)c1ccccc1")   # polystyrene
        self.assertEqual(g.x.shape, (8, P.ATOM_DIM))
        periodic = g.edge_attr[:, -1] == 1
        self.assertEqual(int(periodic.sum()), 2)          # one bond, both directions
        self.assertEqual(g.edge_attr.shape[1], P.BOND_DIM)

    def test_one_atom_backbone_uses_self_loop(self):
        g = P.periodic_graph("*C*")
        self.assertEqual(g.x.shape[0], 1)
        self.assertEqual(int((g.edge_attr[:, -1] == 1).sum()), 2)

    def test_para_phenylene_backbone_marks_both_ring_sides(self):
        g = P.periodic_graph("*c1ccc(*)cc1")
        self.assertEqual(int(g.x[:, -1].sum()), 6)        # all six ring atoms lie on a shortest path

    def test_disconnected_unit_rejected(self):
        with self.assertRaises(P.InvalidUnit):
            P.periodic_graph("*CC.CC*")

    def test_backbone_length(self):
        self.assertEqual(P.backbone_length("*CC*"), 2)
        self.assertEqual(P.backbone_length("*CC(*)c1ccccc1"), 2)


if __name__ == "__main__":
    unittest.main()
