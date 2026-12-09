"""Write data/targets.csv.gz: QC'd, median-aggregated targets for every unit in the committed manifest.

Usage: python scripts/make_targets.py <all_data.parquet>
The split manifest is not changed. Report: eval/targets_report.json.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice import polymer as P  # noqa: E402
from lattice.targets import QC_COLUMNS, TARGETS, aggregate, apply_qc  # noqa: E402


def _canon(u):
    try:
        return P.canonical(u)
    except Exception:  # noqa: BLE001
        return None


def main(parquet: str) -> None:
    raw = pd.read_parquet(parquet, columns=["smiles_list", "smiles_1", "smiles_2"] + TARGETS + QC_COLUMNS)
    homo = raw[raw["smiles_2"].isna() & ~raw["smiles_list"].astype(str).str.contains(",")]
    uniq = sorted(set(homo["smiles_1"].astype(str)))
    with mp.Pool(max(1, mp.cpu_count() - 1)) as pool:
        canon = dict(zip(uniq, pool.map(_canon, uniq, chunksize=500)))
    homo = homo.assign(canonical=homo["smiles_1"].astype(str).map(canon)).dropna(subset=["canonical"])
    qc, dropped = apply_qc(homo)
    agg = aggregate(qc)
    manifest = pd.read_csv(ROOT / "data" / "split_manifest.csv.gz")
    out = agg.reindex(manifest["canonical"])
    out.index.name = "canonical"
    out.round(6).to_csv(ROOT / "data" / "targets.csv.gz", compression="gzip")
    report = {"rows_dropped_by_rule": dropped,
              "units": len(out), "units_with_any_target": int(out.notna().any(axis=1).sum()),
              "target_counts_by_split": {s: {t: int(out.loc[manifest.loc[manifest.split == s, "canonical"], t].notna().sum())
                                             for t in TARGETS} for s in ("train", "validation", "calibration", "test")}}
    (ROOT / "eval" / "targets_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
