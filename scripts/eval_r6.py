"""R6: do plastics carry repair signal across product types? (PREREGISTRATION.md, change 9)

Usage: python scripts/eval_r6.py <OpenRepairData_v0.3_aggregate_eee.csv>
Writes eval/r6_results.json and eval/r6_material_features.csv. Run once.

Leave one category out over the 11 product categories with cited composition. Baseline: age band only.
Material model: age band + composition-weighted Lattice-predicted Tg and sp_total. Claim: lower
record-weighted Brier across held-out categories, 95% bootstrap CI over categories excluding zero.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice.model import LatticeEncoder  # noqa: E402
from scripts.eval_r4 import age_band  # noqa: E402
from scripts.train_g2 import TARGETS, gnn_predict  # noqa: E402

SEED = 20261208
UNITS = {"PS": "*CC(*)c1ccccc1", "PAN": "*CC(*)C#N", "PB": "*CC=CC*", "PC": "*Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(*)=O",
         "PA6": "*NCCCCCC(*)=O", "PE": "*CC*", "PP": "*CC(*)C", "POM": "*CO*"}
FAMILY = {"HIPS_PS": {"PS": 1.0}, "PA": {"PA6": 1.0}, "PE": {"PE": 1.0}, "PP": {"PP": 1.0}, "PC": {"PC": 1.0},
          "POM": {"POM": 1.0}, "ABS": {"PS": 0.55, "PAN": 0.25, "PB": 0.20}}
FAMILY["PC_ABS"] = {"PC": 0.5, **{k: 0.5 * v for k, v in FAMILY["ABS"].items()}}
PRIMARY = ["tg", "sp_total"]


def unit_properties() -> pd.DataFrame:
    from lattice import polymer as P
    ck = torch.load(ROOT / "weights" / "lattice_v1_2_encoder.pt", map_location="cpu", weights_only=True)
    model = LatticeEncoder(len(TARGETS)); model.load_state_dict(ck["state_dict"]); model.eval()
    mu, sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
    df = pd.DataFrame({"unit": list(UNITS), "canonical": [P.canonical(s) for s in UNITS.values()]})
    pred = gnn_predict(model, df, mu, sd, torch.device("cpu"))
    return pd.DataFrame(pred, index=df["unit"], columns=TARGETS)


def category_features(props: pd.DataFrame) -> pd.DataFrame:
    comp = pd.read_csv(ROOT / "data" / "product_materials.csv")
    rows = []
    for (cat, src, row), g in comp.groupby(["category", "source", "source_row"]):
        w = g.set_index("polymer")["percent"].astype(float)
        w = w / w.sum()                                   # renormalise over identified polymers
        vec = sum(wf * sum(fu * props.loc[u] for u, fu in FAMILY[fam].items()) for fam, wf in w.items())
        rows.append({"category": cat, **vec.to_dict()})
    return pd.DataFrame(rows).groupby("category").mean()     # equal weight per source row


def loco(d: pd.DataFrame, feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = []
    for held in sorted(d["category"].unique()):
        tr, te = d[d["category"] != held], d[d["category"] == held]
        enc = OneHotEncoder(handle_unknown="ignore").fit(tr[["band"]])
        base = LogisticRegression(max_iter=2000, random_state=SEED).fit(enc.transform(tr[["band"]]), tr["y"])
        p_base = base.predict_proba(enc.transform(te[["band"]]))[:, 1]
        f_tr = feats.loc[tr["category"], cols].to_numpy(); f_te = feats.loc[te["category"], cols].to_numpy()
        train_cats = feats.loc[sorted(tr["category"].unique()), cols]
        mu, sd = train_cats.mean().to_numpy(), train_cats.std(ddof=0).replace(0, 1).to_numpy()
        x_tr = np.hstack([enc.transform(tr[["band"]]).toarray(), (f_tr - mu) / sd])
        x_te = np.hstack([enc.transform(te[["band"]]).toarray(), (f_te - mu) / sd])
        mat = LogisticRegression(max_iter=2000, random_state=SEED).fit(x_tr, tr["y"])
        p_mat = mat.predict_proba(x_te)[:, 1]
        y = te["y"].to_numpy()
        out.append({"category": held, "n": len(te), "fix_rate": float(y.mean()),
                    "brier_base": float(np.mean((p_base - y) ** 2)), "brier_material": float(np.mean((p_mat - y) ** 2))})
    return pd.DataFrame(out)


def summarise(per: pd.DataFrame, rng) -> dict:
    def wdiff(t):
        return float(np.average(t["brier_base"] - t["brier_material"], weights=t["n"]))
    boots = [wdiff(per.iloc[rng.integers(0, len(per), len(per))]) for _ in range(2000)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"brier_base_weighted": float(np.average(per["brier_base"], weights=per["n"])),
            "brier_material_weighted": float(np.average(per["brier_material"], weights=per["n"])),
            "improvement_weighted": wdiff(per), "improvement_ci95": [float(lo), float(hi)],
            "improvement_unweighted_mean": float((per["brier_base"] - per["brier_material"]).mean()),
            "categories_improved": int((per["brier_material"] < per["brier_base"]).sum()), "categories": len(per),
            "claim_met": bool(lo > 0), "per_category": per.round(5).to_dict(orient="records")}


def main(path: str) -> None:
    rng = np.random.default_rng(SEED)
    props = unit_properties()
    feats = category_features(props)
    feats.round(4).to_csv(ROOT / "eval" / "r6_material_features.csv")
    d = pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")
    d = d[d["repair_status"].isin(["Fixed", "Repairable", "End of life"])].copy()
    d["year"] = pd.to_datetime(d["event_date"], errors="coerce").dt.year
    d = d[d["year"].notna() & (d["year"] <= 2025) & d["product_category"].isin(feats.index)]
    d["y"] = (d["repair_status"] == "Fixed").astype(int)
    d["band"] = d["product_age"].map(age_band)
    d["category"] = d["product_category"]

    result = {"categories": sorted(feats.index), "records": len(d), "unit_properties": props.round(4).to_dict(orient="index")}
    primary = loco(d, feats, PRIMARY)
    result["R6_primary"] = summarise(primary, rng)

    # Permutation control: shuffle material vectors across categories.
    perm = []
    for _ in range(200):
        shuffled = feats.copy()
        shuffled[:] = feats.to_numpy()[rng.permutation(len(feats))]
        p = loco(d, shuffled, PRIMARY)
        perm.append(float(np.average(p["brier_base"] - p["brier_material"], weights=p["n"])))
    obs = result["R6_primary"]["improvement_weighted"]
    result["permutation_control"] = {"runs": 200, "share_at_or_above_observed": float(np.mean(np.asarray(perm) >= obs)),
                                     "mean_improvement": float(np.mean(perm))}

    result["all_five_properties"] = summarise(loco(d, feats, TARGETS), rng)
    words = [w.strip().lower() for w in (ROOT / "eval" / "structural_fault_words.txt").read_text(encoding="utf-8").splitlines()
             if w.strip() and not w.startswith("#")]
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    sub = d[d["problem"].fillna("").astype(str).str.contains(pat)]
    result["structural_subset"] = {"records": len(sub), **summarise(loco(sub, feats, PRIMARY), rng)}
    (ROOT / "eval" / "r6_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("unit_properties",)}, indent=2)[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
