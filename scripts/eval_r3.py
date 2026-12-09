"""R3: does the encoder recover the solubility parameters of plastics it never saw? (PREREGISTRATION.md)

Usage: python scripts/eval_r3.py <all_data.parquet> <lgbm_sp_total.txt>
Writes eval/r3_results.json. Run once; every number is reported whatever it shows.
`compute()` returns the same result without writing anything; scripts/evaluate.py uses it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice import polymer as P  # noqa: E402
from lattice.model import LatticeEncoder  # noqa: E402
from scripts.train_g2 import TARGETS, fingerprints, gnn_predict  # noqa: E402

SOLVENTS = {"acetone": 20.0, "chloroform": 19.0, "THF": 19.4, "toluene": 18.2}   # Hansen handbook, MPa^0.5
WELD_WINDOW = 2.0


def compute(parquet: str | None, lgbm_path: str | None, device: str = "cpu") -> dict:
    """R3 result dict. Without `lgbm_path` the LightGBM row is empty; without `parquet` the MD row is."""
    held = pd.read_csv(ROOT / "data" / "heldout.csv")
    lit = pd.read_csv(ROOT / "data" / "solubility_literature.csv")
    ev = held.merge(lit, on="name")
    ev["canonical"] = ev["psmiles"].map(P.canonical)
    ev["oligomer"] = ev["psmiles"].map(P.oligomer)

    ck = torch.load(ROOT / "weights" / "lattice_v1_2_encoder.pt", map_location="cpu", weights_only=True)
    model = LatticeEncoder(len(TARGETS), **ck["config"])
    model.load_state_dict(ck["state_dict"]); model.eval()
    mu, sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
    j = TARGETS.index("sp_total")
    model.to(device)
    ev["delta_gnn"] = gnn_predict(model, ev, mu, sd, torch.device(device))[:, j]

    if lgbm_path:
        import lightgbm as lgb
        booster = lgb.Booster(model_file=lgbm_path)
        ev["delta_lgbm"] = booster.predict(fingerprints(ev["oligomer"]))
    else:
        ev["delta_lgbm"] = np.nan

    manifest = pd.read_csv(ROOT / "data" / "split_manifest.csv.gz")
    targets = pd.read_csv(ROOT / "data" / "targets.csv.gz", index_col=0)
    train_mean = float(targets.loc[manifest.loc[manifest.split == "train", "canonical"], "sp_total"].mean())
    ev["delta_mean"] = train_mean

    # PolyOmics' own MD sp_total for these units, where the database holds them (simulation ceiling).
    olig_md = {}
    raw = (pd.read_parquet(parquet, columns=["smiles_1", "smiles_2", "smiles_list", "sp_total"]) if parquet
           else pd.DataFrame({"smiles_1": [], "smiles_2": [], "sp_total": []}))
    raw = raw[raw["smiles_2"].isna() & raw["sp_total"].notna()]
    for s, v in zip(raw["smiles_1"].astype(str), raw["sp_total"]):
        try:
            o = P.oligomer(s)
        except Exception:  # noqa: BLE001
            continue
        if o in set(ev["oligomer"]):
            olig_md.setdefault(o, []).append(float(v))
    ev["delta_md"] = ev["oligomer"].map(lambda o: float(np.median(olig_md[o])) if o in olig_md else np.nan)

    lit_d = ev["delta_mpa05"].to_numpy()

    def score(col):
        p = ev[col].to_numpy()
        ok = ~np.isnan(p)
        rho = spearmanr(p[ok], lit_d[ok]).correlation if ok.sum() > 2 and np.ptp(p[ok]) > 0 else float("nan")
        return {"n": int(ok.sum()), "spearman_rho": None if np.isnan(rho) else float(rho),
                "mae": float(np.mean(np.abs(p[ok] - lit_d[ok]))) if ok.any() else None,
                "in_literature_range": int(((p >= ev["range_low"]) & (p <= ev["range_high"]))[ok].sum())}

    res = {name: score(col) for name, col in (("gnn", "delta_gnn"), ("lgbm", "delta_lgbm"),
                                              ("train_mean", "delta_mean"), ("polyomics_md", "delta_md"))}
    r31 = res["gnn"]["spearman_rho"] is not None and res["gnn"]["spearman_rho"] >= 0.6
    r32 = res["gnn"]["mae"] < res["train_mean"]["mae"]
    weld = {}
    for _, row in ev.iterrows():
        semi = row["crystallinity"] == "semicrystalline"
        weld[row["name"]] = [] if semi else [s for s, d in SOLVENTS.items() if abs(row["delta_gnn"] - d) <= WELD_WINDOW]
    out = {"claims": {"R3.1_spearman_ge_0.6": r31, "R3.2_mae_below_train_mean": r32, "R3_met": r31 and r32},
           "scores": res, "train_mean_sp_total": train_mean,
           "per_polymer": ev[["name", "crystallinity", "delta_mpa05", "range_low", "range_high", "delta_gnn",
                              "delta_lgbm", "delta_md"]].round(3).to_dict(orient="records"),
           "demo_weld_rule": {"rule": f"|delta_pred - delta_solvent| <= {WELD_WINDOW} and not semicrystalline",
                              "suggested_solvents": weld}}
    return out


def main(parquet: str, lgbm_path: str) -> None:
    out = compute(parquet, lgbm_path)
    (ROOT / "eval" / "r3_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
