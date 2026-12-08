"""Polymer repeat units: canonical PSMILES, length-normalised oligomers, fingerprints and periodic graphs.

Rules follow PREREGISTRATION.md (Data preparation). A repeat unit is a SMILES with exactly two `*`
attachment points. The graph closes the ring: the atom bonded to the first `*` gets a periodic bond to
the atom bonded to the second `*`, so the network sees an infinite chain instead of two dangling ends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

OLIGOMER_BACKBONE = 12
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class InvalidUnit(ValueError):
    """The SMILES is not a valid repeat unit with exactly two attachment points."""


def _parse(psmiles: str) -> tuple[Chem.Mol, list[int]]:
    mol = Chem.MolFromSmiles(psmiles)
    if mol is None:
        raise InvalidUnit("unparseable")
    stars = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        raise InvalidUnit(f"{len(stars)} attachment points")
    for s in stars:
        atom = mol.GetAtomWithIdx(s)
        if atom.GetDegree() != 1 or atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE:
            raise InvalidUnit("attachment point is not a single terminal bond")
    if mol.GetAtomWithIdx(stars[0]).GetNeighbors()[0].GetIdx() == stars[1]:
        raise InvalidUnit("attachment points bonded to each other")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise InvalidUnit("disconnected fragments")
    return mol, stars


def canonical(psmiles: str) -> str:
    """Canonical PSMILES without stereochemistry (the model ignores tacticity)."""
    mol, _ = _parse(psmiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def backbone_length(psmiles: str) -> int:
    """Backbone atoms on the shortest path between the two `*`, not counting the `*` atoms."""
    mol, stars = _parse(psmiles)
    return len(Chem.GetShortestPath(mol, stars[0], stars[1])) - 2


def oligomer(psmiles: str) -> str:
    """Head-to-tail oligomer with about 12 backbone atoms, capped with hydrogen, canonical, no stereo.

    Copy count k = ceil(12 / L). Copy i's second `*` neighbour bonds to copy i+1's first `*` neighbour,
    in the canonical atom order of the unit."""
    mol, _ = _parse(canonical(psmiles))
    mol = Chem.RWMol(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)   # explicit bonds so joined copies re-aromatise cleanly
    mol = mol.GetMol()
    stars = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    length = max(len(Chem.GetShortestPath(mol, stars[0], stars[1])) - 2, 1)
    copies = math.ceil(OLIGOMER_BACKBONE / length)
    head_nbr = mol.GetAtomWithIdx(stars[0]).GetNeighbors()[0].GetIdx()
    tail_nbr = mol.GetAtomWithIdx(stars[1]).GetNeighbors()[0].GetIdx()
    n = mol.GetNumAtoms()
    rw = Chem.RWMol()
    for i in range(copies):
        rw.InsertMol(mol)
        if i:
            rw.AddBond((i - 1) * n + tail_nbr, i * n + head_nbr, Chem.BondType.SINGLE)
    remove = sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0), reverse=True)
    for idx in remove:
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out, isomericSmiles=False)


def fingerprint(psmiles: str):
    """Morgan fingerprint (radius 2, 2,048 bits) of the length-normalised oligomer."""
    return _MORGAN.GetFingerprint(Chem.MolFromSmiles(oligomer(psmiles)))


def fingerprint_array(fp) -> np.ndarray:
    arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# --- Periodic graph ----------------------------------------------------------------------------

ATOMS = [6, 7, 8, 9, 14, 15, 16, 17, 35, 53]          # C N O F Si P S Cl Br I; anything else maps to "other"
HYBRID = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def _one_hot(value, choices):
    return [float(value == c) for c in choices] + [float(value not in choices)]


def atom_features(atom: Chem.Atom, on_backbone: bool) -> list[float]:
    return (_one_hot(atom.GetAtomicNum(), ATOMS)
            + _one_hot(atom.GetHybridization(), HYBRID)
            + _one_hot(atom.GetDegree(), [1, 2, 3, 4, 5, 6])
            + [float(atom.GetTotalNumHs()) / 4.0, float(atom.GetFormalCharge()),
               float(atom.GetIsAromatic()), float(atom.IsInRing()), float(on_backbone)])


def bond_features(bond_type, conjugated: bool, in_ring: bool, periodic: bool) -> list[float]:
    return _one_hot(bond_type, BONDS) + [float(conjugated), float(in_ring), float(periodic)]


ATOM_DIM = len(ATOMS) + 1 + len(HYBRID) + 1 + 6 + 1 + 5
BOND_DIM = len(BONDS) + 1 + 3


@dataclass
class PolymerGraph:
    x: np.ndarray            # [atoms, ATOM_DIM]
    edge_index: np.ndarray   # [2, 2 * bonds], both directions
    edge_attr: np.ndarray    # [2 * bonds, BOND_DIM]


def periodic_graph(psmiles: str) -> PolymerGraph:
    """Atoms of one repeat unit, with the two `*` removed and a periodic bond closing the chain."""
    mol, stars = _parse(canonical(psmiles))
    head = mol.GetAtomWithIdx(stars[0]).GetNeighbors()[0].GetIdx()
    tail = mol.GetAtomWithIdx(stars[1]).GetNeighbors()[0].GetIdx()
    # Backbone = atoms on any shortest path between the two `*` (both sides of a para-phenylene ring).
    dist = Chem.GetDistanceMatrix(mol)
    span = dist[stars[0], stars[1]]
    backbone = {a for a in range(mol.GetNumAtoms())
                if a not in stars and dist[stars[0], a] + dist[a, stars[1]] == span}
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    index = {old: new for new, old in enumerate(keep)}
    x = [atom_features(mol.GetAtomWithIdx(i), i in backbone) for i in keep]
    src, dst, attr = [], [], []
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a in index and c in index:
            f = bond_features(b.GetBondType(), b.GetIsConjugated(), b.IsInRing(), False)
            src += [index[a], index[c]]; dst += [index[c], index[a]]; attr += [f, f]
    # The periodic bond inherits conjugation from the bonds it replaces, so *CC* and its dimer match.
    conj = any(b.GetIsConjugated() for s in stars for b in mol.GetAtomWithIdx(s).GetBonds())
    f = bond_features(Chem.BondType.SINGLE, conj, False, True)
    if head == tail:   # one-atom backbone, e.g. *C* or *O*: two directed self-loops, so the degree matches the dimer
        src += [index[head], index[head]]; dst += [index[head], index[head]]; attr += [f, f]
    else:
        src += [index[head], index[tail]]; dst += [index[tail], index[head]]; attr += [f, f]
    return PolymerGraph(np.asarray(x, np.float32), np.asarray([src, dst], np.int64), np.asarray(attr, np.float32))
