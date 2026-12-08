"""G1: clean PolyOmics homopolymers, exclude held-out families, Butina-cluster and split 70/10/10/10.

Usage: python scripts/make_split.py <all_data.parquet> [--workers N]
Writes data/split_manifest.csv.gz, data/heldout_removed.csv, eval/g1_report.json and eval/environment.json.
Rules: PREREGISTRATION.md, "Data preparation".
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice import polymer as P  # noqa: E402

TARGETS = ["tg", "density", "bulk_modulus", "thermal_conductivity", "sp_total"]
SEED = 20261208
CUTOFF_DIST = 0.4          # Butina distance cutoff: neighbours have Tanimoto >= 0.6
HELDOUT_SIM = 0.5          # held-out family exclusion threshold
FRACTIONS = {"train": 0.70, "validation": 0.10, "calibration": 0.10, "test": 0.10}


def _prepare(unit: str):
    try:
        can = P.canonical(unit)
        P.periodic_graph(can)
        olig = P.oligomer(can)
        return can, olig, None
    except Exception as exc:  # noqa: BLE001 - every failure is counted by reason
        return None, None, str(exc).split(".")[0][:60]


_FPS = None


def _init(fp_bytes):
    global _FPS
    from rdkit import DataStructs
    _FPS = [DataStructs.ExplicitBitVect(b) for b in fp_bytes]


def _neighbours(rng):
    from rdkit import DataStructs
    out = []
    for i in range(*rng):
        sims = DataStructs.BulkTanimotoSimilarity(_FPS[i], _FPS[i + 1:])
        js = np.nonzero(np.asarray(sims) >= 1.0 - CUTOFF_DIST)[0] + i + 1
        out.append((i, js.astype(np.int32)))
    return out


def _nearest_train(blob):
    from rdkit import DataStructs
    return max(DataStructs.BulkTanimotoSimilarity(DataStructs.ExplicitBitVect(blob), _FPS))


def butina(fps, workers: int) -> np.ndarray:
    """Exact Butina clustering from sparse neighbour lists (distance <= CUTOFF_DIST)."""
    n = len(fps)
    blobs = [fp.ToBinary() for fp in fps]
    # Balanced row blocks: row i costs n - i comparisons.
    bounds = sorted(set(int(n - n * np.sqrt(1 - f)) for f in np.linspace(0, 1, workers * 8 + 1)))
    blocks = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1) if bounds[k] < bounds[k + 1]]
    nbrs = [[] for _ in range(n)]
    with mp.Pool(workers, initializer=_init, initargs=(blobs,)) as pool:
        for chunk in pool.imap_unordered(_neighbours, blocks):
            for i, js in chunk:
                for j in js:
                    nbrs[i].append(j); nbrs[j].append(i)
    order = sorted(range(n), key=lambda i: (-len(nbrs[i]), i))
    cluster = np.full(n, -1, dtype=np.int64)
    cid = 0
    for i in order:
        if cluster[i] >= 0:
            continue
        cluster[i] = cid
        for j in nbrs[i]:
            if cluster[j] < 0:
                cluster[j] = cid
        cid += 1
    return cluster


def assign(cluster: np.ndarray) -> np.ndarray:
    ids, sizes = np.unique(cluster, return_counts=True)
    order = list(range(len(ids)))
    random.Random(SEED).shuffle(order)
    total = len(cluster)
    target = {k: v * total for k, v in FRACTIONS.items()}
    filled = dict.fromkeys(FRACTIONS, 0)
    split_of = {}
    for k in order:
        # greedy: the split furthest below its target share takes the next cluster
        name = max(FRACTIONS, key=lambda s: (target[s] - filled[s]) / target[s])
        split_of[ids[k]] = name
        filled[name] += sizes[k]
    return np.asarray([split_of[c] for c in cluster])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()
    t0 = time.time()
    report: dict = {"seed": SEED}

    cols = ["UUID", "smiles_list", "smiles_1", "smiles_2"] + TARGETS
    raw = pd.read_parquet(args.parquet, columns=cols)
    report["rows_total"] = len(raw)
    homo = raw[raw["smiles_2"].isna()]
    report["rows_smiles_2_empty"] = len(homo)
    homo = homo[~homo["smiles_list"].astype(str).str.contains(",")]
    report["rows_single_unit"] = len(homo)

    units = homo["smiles_1"].astype(str).tolist()
    uniq = sorted(set(units))
    with mp.Pool(args.workers) as pool:
        prepared = dict(zip(uniq, pool.map(_prepare, uniq, chunksize=500)))
    reasons = Counter(r for _, _, r in prepared.values() if r)
    row_reasons = Counter(prepared[u][2] for u in units if prepared[u][2])
    homo = homo.assign(canonical=[prepared[u][0] for u in units], oligomer=[prepared[u][1] for u in units])
    valid = homo[homo["canonical"].notna()]
    report["rows_valid_graph"] = len(valid)
    report["valid_graph_fraction"] = round(len(valid) / len(homo), 5)
    report["invalid_reasons_unique_units"] = dict(reasons.most_common())
    report["invalid_reasons_rows"] = dict(row_reasons.most_common())

    agg = valid.groupby("canonical").agg(oligomer=("oligomer", "first"), records=("UUID", "size"),
                                         **{t: (t, "median") for t in TARGETS})
    report["unique_units"] = len(agg)
    report["target_counts"] = {t: int(agg[t].notna().sum()) for t in TARGETS}

    # Held-out commodity families.
    from rdkit import DataStructs
    held = pd.read_csv(ROOT / "data" / "heldout.csv")
    held_olig = {P.oligomer(s): n for n, s in zip(held["name"], held["psmiles"])}
    held_fps = {n: P.fingerprint(s) for n, s in zip(held["name"], held["psmiles"])}
    fps = [P._MORGAN.GetFingerprint(P.Chem.MolFromSmiles(o)) for o in agg["oligomer"]]
    removed = []
    keep = np.ones(len(agg), dtype=bool)
    for i, (can, olig) in enumerate(zip(agg.index, agg["oligomer"])):
        sims = {n: DataStructs.TanimotoSimilarity(fps[i], f) for n, f in held_fps.items()}
        best = max(sims, key=sims.get)
        if olig in held_olig or sims[best] >= HELDOUT_SIM:
            keep[i] = False
            removed.append({"canonical": can, "nearest_heldout": held_olig.get(olig, best),
                            "tanimoto": round(sims[best], 4), "exact_oligomer": olig in held_olig})
    report["removed_heldout_family"] = len(removed)
    pd.DataFrame(removed).to_csv(ROOT / "data" / "heldout_removed.csv", index=False)
    agg = agg[keep]
    fps = [f for f, k in zip(fps, keep) if k]

    t1 = time.time()
    cluster = butina(fps, args.workers)
    report["butina_seconds"] = round(time.time() - t1, 1)
    report["clusters"] = int(cluster.max() + 1)
    sizes = np.bincount(cluster)
    report["largest_cluster"] = int(sizes.max())
    report["singleton_clusters"] = int((sizes == 1).sum())
    split = assign(cluster)

    # Exact nearest-training similarity for every calibration and test unit (hard-test subset: < 0.6).
    from rdkit import DataStructs as DS
    train_fps = [f for f, sp in zip(fps, split) if sp == "train"]
    nearest = np.full(len(fps), np.nan)
    eval_idx = [i for i, sp in enumerate(split) if sp in ("calibration", "test")]
    with mp.Pool(args.workers, initializer=_init, initargs=([f.ToBinary() for f in train_fps],)) as pool:
        vals = pool.map(_nearest_train, [fps[i].ToBinary() for i in eval_idx], chunksize=50)
    nearest[eval_idx] = vals
    manifest = pd.DataFrame({"canonical": agg.index, "oligomer": agg["oligomer"].values,
                             "records": agg["records"].values, "cluster": cluster, "split": split,
                             "nearest_train_sim": np.round(nearest, 4)})
    report["hard_subset"] = {sp: {"units": int((split == sp).sum()),
                                  "nearest_train_below_0.6": int(((split == sp) & (nearest < 0.6)).sum())}
                             for sp in ("calibration", "test")}
    # Targets after the same median aggregation, so training cannot drift from G1 (PolyOmics, CC BY 4.0; see NOTICE.md).
    agg[TARGETS].round(6).to_csv(ROOT / "data" / "targets.csv.gz", compression="gzip")
    manifest.to_csv(ROOT / "data" / "split_manifest.csv.gz", index=False, compression="gzip")
    agg_split = agg.assign(split=split)
    report["split_units"] = {k: int((split == k).sum()) for k in FRACTIONS}
    report["split_target_counts"] = {k: {t: int(agg_split.loc[agg_split.split == k, t].notna().sum()) for t in TARGETS}
                                     for k in FRACTIONS}
    report["seconds"] = round(time.time() - t0, 1)
    (ROOT / "eval" / "g1_report.json").write_text(json.dumps(report, indent=2))

    import rdkit
    env = {"python": platform.python_version(), "rdkit": rdkit.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "platform": platform.platform()}
    (ROOT / "eval" / "environment.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
