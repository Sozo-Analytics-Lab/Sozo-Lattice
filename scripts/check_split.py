"""G1 leakage checks on data/split_manifest.csv.gz. Writes eval/g1_leakage.json.

1. No cluster spans two splits; every canonical unit appears once.
2. No held-out commodity unit, exact or similar (oligomer Tanimoto >= 0.5), survives in any split.
3. Nearest-neighbour similarity from each test, calibration and validation unit to the training split,
   so cross-split near-duplicates are measured, not assumed away.
4. Overlap of the LAMALAB experimental Tg set with each split (for the Sim2Real check).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice import polymer as P  # noqa: E402

_TRAIN = None


def _init(blobs):
    global _TRAIN
    from rdkit import DataStructs
    _TRAIN = [DataStructs.ExplicitBitVect(b) for b in blobs]


def _nearest(blob):
    from rdkit import DataStructs
    return max(DataStructs.BulkTanimotoSimilarity(DataStructs.ExplicitBitVect(blob), _TRAIN))


def main(lamalab_csv: str | None = None) -> None:
    m = pd.read_csv(ROOT / "data" / "split_manifest.csv.gz")
    out: dict = {}
    out["units"] = len(m)
    out["duplicate_canonical"] = int(m["canonical"].duplicated().sum())
    out["clusters_spanning_splits"] = int((m.groupby("cluster")["split"].nunique() > 1).sum())

    fps = [P._MORGAN.GetFingerprint(P.Chem.MolFromSmiles(o)) for o in m["oligomer"]]
    held = pd.read_csv(ROOT / "data" / "heldout.csv")
    from rdkit import DataStructs
    held_fps = [P.fingerprint(s) for s in held["psmiles"]]
    held_olig = {P.oligomer(s) for s in held["psmiles"]}
    max_held = [max(DataStructs.BulkTanimotoSimilarity(f, held_fps)) for f in fps]
    out["heldout_exact_in_splits"] = int(m["oligomer"].isin(held_olig).sum())
    out["heldout_max_similarity_in_splits"] = round(float(max(max_held)), 4)

    train_blobs = [f.ToBinary() for f, s in zip(fps, m["split"]) if s == "train"]
    rng = np.random.default_rng(20261208)
    with mp.Pool(max(1, mp.cpu_count() - 1), initializer=_init, initargs=(train_blobs,)) as pool:
        for split in ("validation", "calibration", "test"):
            idx = np.nonzero((m["split"] == split).to_numpy())[0]
            sample = rng.choice(idx, size=min(2000, len(idx)), replace=False)
            near = np.asarray(pool.map(_nearest, [fps[i].ToBinary() for i in sample], chunksize=50))
            out[f"{split}_nearest_train_similarity"] = {
                "sampled": int(len(sample)),
                "median": round(float(np.median(near)), 4),
                "p90": round(float(np.quantile(near, 0.9)), 4),
                "share_at_or_above_0.6": round(float((near >= 0.6).mean()), 4),
                "share_exact_1.0": round(float((near >= 0.9999).mean()), 4),
            }

    if lamalab_csv:
        lab = pd.read_csv(lamalab_csv)
        rel = [c for c in lab.columns if "reliab" in c.lower()][0]
        ps = [c for c in lab.columns if c.lower().endswith("psmiles")][0]
        lab = lab[lab[rel].isin(["gold", "yellow"])]
        olig = {}
        for s in lab[ps]:
            try:
                olig[s] = P.oligomer(s)
            except Exception:  # noqa: BLE001
                olig[s] = None
        by_olig = dict(zip(m["oligomer"], m["split"]))
        hits = [by_olig.get(o) for o in olig.values()]
        out["lamalab_gold_yellow"] = {"rows": len(lab), "parsed": sum(o is not None for o in olig.values()),
                                      "matched_by_split": {k: hits.count(k) for k in ("train", "validation", "calibration", "test")},
                                      "unmatched": hits.count(None)}

    (ROOT / "eval" / "g1_leakage.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
