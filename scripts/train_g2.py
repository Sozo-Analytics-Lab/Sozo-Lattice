"""G2: R1 (encoder against LightGBM) and R2 (conformal coverage), as pre-registered.

Usage:
  python scripts/train_g2.py --out OUT [--lamalab lamalab_tg.csv] [--smoke]

Discipline: every model choice uses the validation split. Calibration is read only to compute conformal
quantiles. Test is read once, at the end, for the reported numbers. --smoke trains on a small slice and
reports on validation only, so it never reads test.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lattice import polymer as P  # noqa: E402

TARGETS = ["tg", "density", "bulk_modulus", "thermal_conductivity", "sp_total"]
SEED = 20261208
ALPHA = 0.10


def set_seed(seed: int) -> None:
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load():
    m = pd.read_csv(ROOT / "data" / "split_manifest.csv.gz")
    t = pd.read_csv(ROOT / "data" / "targets.csv.gz", index_col=0)
    df = m.join(t, on="canonical")
    assert len(df) == len(m) and df[TARGETS].notna().any(axis=1).all()
    return df


def graphs(units):
    from torch_geometric.data import Data
    out = []
    for u in units:
        g = P.periodic_graph(u)
        out.append(Data(x=torch.from_numpy(g.x), edge_index=torch.from_numpy(g.edge_index),
                        edge_attr=torch.from_numpy(g.edge_attr)))
    return out


def fingerprints(oligomers) -> np.ndarray:
    from rdkit import Chem
    return np.stack([P.fingerprint_array(P._MORGAN.GetFingerprint(Chem.MolFromSmiles(o))) for o in oligomers])


def conformal_q(residuals: np.ndarray) -> float:
    """Split conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest absolute residual."""
    r = np.sort(np.abs(residuals))
    n = len(r)
    k = min(n, math.ceil((n + 1) * (1 - ALPHA)))
    return float(r[k - 1])


def mae(y, p):
    ok = ~np.isnan(y)
    return float(np.mean(np.abs(y[ok] - p[ok]))) if ok.any() else float("nan")


# --- GNN --------------------------------------------------------------------------------------

def train_gnn(df, dev, out: Path, smoke: bool):
    from torch_geometric.loader import DataLoader
    from lattice.model import LatticeEncoder
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    mu = tr[TARGETS].mean().to_numpy(np.float32)
    sd = tr[TARGETS].std().to_numpy(np.float32)

    def batchify(part, shuffle):
        gs = graphs(part["canonical"])
        y = ((part[TARGETS].to_numpy(np.float32) - mu) / sd)
        for g, row in zip(gs, y):
            g.y = torch.from_numpy(row).unsqueeze(0)
        return DataLoader(gs, batch_size=256, shuffle=shuffle)

    t0 = time.time()
    train_loader, val_loader = batchify(tr, True), batchify(va, False)
    build_s = time.time() - t0
    model = LatticeEncoder(len(TARGETS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    epochs = 3 if smoke else 80
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, patience, history = float("inf"), None, 0, []

    def masked_loss(pred, y):
        ok = ~torch.isnan(y)
        return ((pred - torch.nan_to_num(y)) ** 2 * ok).sum() / ok.sum().clamp(min=1)

    for epoch in range(epochs):
        model.train()
        total = 0.0
        for b in train_loader:
            b = b.to(dev)
            opt.zero_grad()
            loss = masked_loss(model(b), b.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * b.num_graphs
        sched.step()
        pv, yv = predict_std(model, val_loader, dev)
        ok = ~np.isnan(yv)
        val = float(np.mean([np.mean(np.abs(pv[ok[:, j], j] - yv[ok[:, j], j])) for j in range(len(TARGETS))]))
        history.append({"epoch": epoch, "train_loss": total / len(train_loader.dataset), "val_mean_std_mae": val})
        print(f"epoch {epoch} train {history[-1]['train_loss']:.4f} val {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, patience = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 10:
                break
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "targets": TARGETS, "mu": mu.tolist(), "sd": sd.tolist(),
                "config": {"hidden": 256, "heads": 4, "layers": 4, "dropout": 0.1, "embed": 512}},
               out / "lattice_v1_2_encoder.pt")
    return model, mu, sd, {"history": history, "best_val_mean_std_mae": best, "graph_build_seconds": build_s}


@torch.no_grad()
def predict_std(model, loader, dev, mc: bool = False):
    model.train(mc)
    if mc:
        # MC dropout: dropout layers on, LayerNorm has no batch statistics, so train mode is safe.
        pass
    ps, ys = [], []
    for b in loader:
        b = b.to(dev)
        ps.append(model(b).cpu().numpy()); ys.append(b.y.cpu().numpy())
    model.eval()
    return np.concatenate(ps), np.concatenate(ys)


def gnn_predict(model, part, mu, sd, dev, mc_passes: int = 0):
    from torch_geometric.loader import DataLoader
    gs = graphs(part["canonical"])
    for g in gs:
        g.y = torch.zeros(1, len(TARGETS))
    loader = DataLoader(gs, batch_size=512, shuffle=False)
    if mc_passes:
        runs = np.stack([predict_std(model, loader, dev, mc=True)[0] for _ in range(mc_passes)])
        return runs.mean(0) * sd + mu, runs.std(0) * sd
    return predict_std(model, loader, dev)[0] * sd + mu


# --- LightGBM ---------------------------------------------------------------------------------

def train_lgbm(df, out: Path, smoke: bool):
    import lightgbm as lgb
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    xtr, xva = fingerprints(tr["oligomer"]), fingerprints(va["oligomer"])
    models = {}
    for t in TARGETS:
        mtr, mva = tr[t].notna().to_numpy(), va[t].notna().to_numpy()
        reg = lgb.LGBMRegressor(n_estimators=50 if smoke else 5000, random_state=SEED, verbose=-1)
        reg.fit(xtr[mtr], tr[t].to_numpy()[mtr], eval_set=[(xva[mva], va[t].to_numpy()[mva])],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        reg.booster_.save_model(str(out / f"lgbm_{t}.txt"))
        models[t] = reg
    return models


def lgbm_predict(models, part):
    x = fingerprints(part["oligomer"])
    return np.stack([models[t].predict(x) for t in TARGETS], axis=1)


# --- Evaluation -------------------------------------------------------------------------------

def evaluate(df, report_split: str, gnn, lgbm, mu, sd, dev, lamalab: str | None, out: Path):
    tr, cal = df[df.split == "train"], df[df.split == "calibration"]
    rep = df[df.split == report_split]
    hard = rep[rep["nearest_train_sim"] < 0.6] if report_split == "test" else rep.iloc[0:0]
    y_rep, y_cal = rep[TARGETS].to_numpy(), cal[TARGETS].to_numpy()

    preds = {"mean": np.tile(tr[TARGETS].mean().to_numpy(), (len(rep), 1)),
             "lgbm": lgbm_predict(lgbm, rep), "gnn": gnn_predict(gnn, rep, mu, sd, dev)}
    r1 = {name: {t: mae(y_rep[:, j], p[:, j]) for j, t in enumerate(TARGETS)} for name, p in preds.items()}
    wins = [t for t in TARGETS if r1["gnn"][t] < r1["lgbm"][t]]
    result = {"report_split": report_split, "n_report": len(rep),
              "R1": {"mae": r1, "gnn_beats_lgbm_on": wins, "claim_met": len(wins) >= 3}}
    if len(hard):
        hp = {"mean": np.tile(tr[TARGETS].mean().to_numpy(), (len(hard), 1)), "lgbm": lgbm_predict(lgbm, hard),
              "gnn": gnn_predict(gnn, hard, mu, sd, dev)}
        result["R1"]["hard_subset"] = {"n": len(hard), "mae": {name: {t: mae(hard[TARGETS].to_numpy()[:, j], p[:, j])
                                       for j, t in enumerate(TARGETS)} for name, p in hp.items()}}

    shipped = "gnn" if result["R1"]["claim_met"] else "lgbm"
    result["shipped_property_model"] = shipped
    cal_pred = gnn_predict(gnn, cal, mu, sd, dev) if shipped == "gnn" else lgbm_predict(lgbm, cal)
    q = {t: conformal_q((y_cal[:, j] - cal_pred[:, j])[~np.isnan(y_cal[:, j])]) for j, t in enumerate(TARGETS)}

    def coverage(y, p):
        return {t: float(np.mean(np.abs(y[:, j] - p[:, j])[~np.isnan(y[:, j])] <= q[t])) for j, t in enumerate(TARGETS)}
    cov = coverage(y_rep, preds[shipped])
    mc_mean, mc_std = gnn_predict(gnn, rep, mu, sd, dev, mc_passes=20)
    mc_cov = {t: float(np.mean((np.abs(y_rep[:, j] - mc_mean[:, j]) <= 1.645 * mc_std[:, j])[~np.isnan(y_rep[:, j])]))
              for j, t in enumerate(TARGETS)}
    result["R2"] = {"model": shipped, "quantiles": q, "coverage": cov,
                    "claim_met": all(0.87 <= c <= 0.93 for c in cov.values()),
                    "mc_dropout_coverage": mc_cov}
    if len(hard):
        hard_pred = gnn_predict(gnn, hard, mu, sd, dev) if shipped == "gnn" else lgbm_predict(lgbm, hard)
        result["R2"]["hard_subset_coverage"] = coverage(hard[TARGETS].to_numpy(), hard_pred)
    (out / "conformal_quantiles.json").write_text(json.dumps({"alpha": ALPHA, "model": shipped, "quantiles": q}, indent=2))

    if lamalab:
        result["sim2real_tg"] = sim2real(df, lamalab, gnn if shipped == "gnn" else None, lgbm, mu, sd, dev)
    return result


def sim2real(df, lamalab_csv, gnn, lgbm, mu, sd, dev):
    from scipy.stats import spearmanr
    lab = pd.read_csv(lamalab_csv)
    rel = [c for c in lab.columns if "reliab" in c.lower()][0]
    ps = [c for c in lab.columns if c.lower().endswith("psmiles")][0]
    tgc = [c for c in lab.columns if "exp_tg" in c.lower()][0]
    lab = lab[lab[rel].isin(["gold", "yellow"])]
    seen = set(df.loc[df.split.isin(["train", "validation", "calibration"]), "oligomer"])
    rows = []
    for s, y in zip(lab[ps], lab[tgc]):
        try:
            can, olig = P.canonical(s), P.oligomer(s)
        except Exception:  # noqa: BLE001
            continue
        if olig not in seen:
            rows.append({"canonical": can, "oligomer": olig, "exp_tg": float(y)})
    ev = pd.DataFrame(rows).drop_duplicates("canonical")
    j = TARGETS.index("tg")
    pred = (gnn_predict(gnn, ev, mu, sd, dev)[:, j] if gnn is not None else lgbm_predict(lgbm, ev)[:, j])
    rho = float(spearmanr(pred, ev["exp_tg"]).correlation)
    resid = pred - ev["exp_tg"].to_numpy()   # unmapped: MD-scale prediction against measured Tg
    # Linear map on a 50/50 split of Butina clusters (seed 20261208).
    from rdkit import DataStructs
    from rdkit.ML.Cluster import Butina
    fps = [P._MORGAN.GetFingerprint(P.Chem.MolFromSmiles(o)) for o in ev["oligomer"]]
    dists = [1 - s for i in range(1, len(fps)) for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    clusters = Butina.ClusterData(dists, len(fps), 0.4, isDistData=True)
    order = list(range(len(clusters))); np.random.default_rng(SEED).shuffle(order)
    half, fit_idx = len(ev) / 2, []
    for k in order:
        if len(fit_idx) < half:
            fit_idx += list(clusters[k])
    fit = np.zeros(len(ev), bool); fit[fit_idx] = True
    a, b = np.polyfit(pred[fit], ev["exp_tg"].to_numpy()[fit], 1)
    mapped_mae = float(np.mean(np.abs(a * pred[~fit] + b - ev["exp_tg"].to_numpy()[~fit])))
    return {"n": int(len(ev)), "spearman_rho": rho, "linear_map": {"slope": float(a), "intercept": float(b)},
            "mapped_mae_K": mapped_mae, "n_fit": int(fit.sum()), "n_eval": int((~fit).sum()),
            "mean_bias_K": float(np.mean(resid)), "unmapped_mae_K": float(np.mean(np.abs(resid)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lamalab")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.zeros(1, device=dev) + 1   # probe: fails here, not mid-training, on an unsupported GPU
    df = load()
    if args.smoke:
        df = pd.concat([df[df.split == s].sample(n, random_state=SEED) for s, n in
                        (("train", 3000), ("validation", 500), ("calibration", 500))])
    t0 = time.time()
    gnn, mu, sd, info = train_gnn(df, dev, out, args.smoke)
    lgbm = train_lgbm(df, out, args.smoke)
    report_split = "validation" if args.smoke else "test"
    result = evaluate(df, report_split, gnn, lgbm, mu, sd, dev, args.lamalab, out)
    result.update({"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                   "smoke": args.smoke, "train_info": info, "seconds": round(time.time() - t0, 1),
                   "torch": torch.__version__})
    (out / "g2_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("R1", "R2", "shipped_property_model")}, indent=2))


if __name__ == "__main__":
    main()
