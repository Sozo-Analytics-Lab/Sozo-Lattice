"""Recompute the published Sozo Lattice v1.2 numbers and compare them with eval/*.json.

Usage (from a fresh clone, CPU is enough):

  python scripts/evaluate.py [--device cpu] [--lgbm-dir DIR] [--lamalab CSV] [--ords CSV]
                             [--polyomics PARQUET] [--skip-text] [--json-out FILE] [--smoke]

What runs with the clone alone:
  R1  GNN and train-mean MAE on the test split and the hard subset (weights/lattice_v1_2_encoder.pt,
      data/split_manifest.csv.gz, data/targets.csv.gz).
  R2  Conformal quantiles recomputed on the calibration split, checked against
      weights/conformal_quantiles.json, then test and hard-subset coverage.
  R3  GNN and train-mean scores on the ten held-out plastics.

What needs a download (each row is skipped, with a note, when its input is absent):
  --lgbm-dir   folder holding lgbm_<target>.txt (the v1.2 release asset): R1 LightGBM rows, R3 LightGBM row.
  --lamalab    LAMALAB curated Tg CSV (Zenodo 10.5281/zenodo.15210035): Sim2Real Spearman and mapped MAE.
  --ords       ORDS v0.3 aggregate eee CSV, July 2026 export (Open Repair Alliance): R4.
  --polyomics  PolyOmics all_data.parquet (DOI 10.57967/hf/7475): R3 MD row only, which is empty by design.

Not recomputed: MC dropout coverage (stochastic, a reported baseline only), R5 (not run yet), R6 (paused).

Tolerances are fixed here, before comparison, and are not tunable from the command line:
  MAE, conformal quantiles, Brier scores, R3 MAE: relative 1e-3 (CPU against the Kaggle T4 run).
  Coverage: absolute 0.002 (about 16 of 8,184 test units may flip at the interval edge across devices).
  Spearman rho: absolute 0.005.  Counts: exact.
Exit code 0 when every computed row matches, 1 when any row mismatches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_g2 import TARGETS, conformal_q, gnn_predict, load, mae  # noqa: E402

REL_TOL = 1e-3
COV_TOL = 0.002
RHO_TOL = 0.005
KNOWN_SHA256 = {   # inputs the published run used; a different file is flagged, not refused
    "lamalab": "c25972ae5de51fd574564eefbffdaf1a5190ccb095cb4d612735bacb722fdc5c",
    "ords": "c1362071b53405619e1fa89f8a0b6d0c6ebdfec71b6002e3458223654a29a157",
    "polyomics": "08d1a1dc39a8d37d47cf03b0073d8e89d7c34c183171a793992cc5783f05b77e",
}


class Table:
    def __init__(self):
        self.rows, self.notes = [], []

    def add(self, claim, metric, got, want, kind):
        if want is None or got is None:
            ok = got is None and want is None
        elif kind == "rel":
            ok = abs(got - want) <= REL_TOL * max(abs(want), 1e-12)
        elif kind == "cov":
            ok = abs(got - want) <= COV_TOL
        elif kind == "rho":
            ok = abs(got - want) <= RHO_TOL
        else:
            ok = got == want
        self.rows.append({"claim": claim, "metric": metric, "recomputed": got, "published": want,
                          "tolerance": kind, "status": "OK" if ok else "MISMATCH"})

    def skip(self, claim, why):
        self.rows.append({"claim": claim, "metric": "(skipped)", "recomputed": None, "published": None,
                          "tolerance": "", "status": "SKIPPED"})
        self.notes.append(f"{claim}: {why}")

    def print(self):
        def fmt(v):
            if v is None:
                return "-"
            if isinstance(v, (bool, np.bool_)):
                return str(bool(v))
            if isinstance(v, (int, np.integer)):
                return str(int(v))
            return f"{v:.6g}"
        head = f"{'claim':<16} {'metric':<40} {'recomputed':>14} {'published':>14} {'tol':>5}  status"
        print(head); print("-" * len(head))
        for r in self.rows:
            print(f"{r['claim']:<16} {r['metric']:<40} {fmt(r['recomputed']):>14} {fmt(r['published']):>14} "
                  f"{r['tolerance']:>5}  {r['status']}")
        for n in self.notes:
            print("note:", n)
        bad = [r for r in self.rows if r["status"] == "MISMATCH"]
        done = [r for r in self.rows if r["status"] == "OK"]
        skipped = [r for r in self.rows if r["status"] == "SKIPPED"]
        print(f"\n{len(done)} match, {len(bad)} mismatch, {len(skipped)} skipped.")
        return not bad


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_input(t: Table, name: str, path: str) -> None:
    digest = sha256(path)
    if digest != KNOWN_SHA256[name]:
        t.notes.append(f"--{name} sha256 {digest[:12]}... differs from the published run's "
                       f"{KNOWN_SHA256[name][:12]}...; a mismatch below may come from the input file.")


def load_encoder(device):
    from lattice.model import LatticeEncoder
    ck = torch.load(ROOT / "weights" / "lattice_v1_2_encoder.pt", map_location="cpu")
    assert ck["targets"] == TARGETS
    model = LatticeEncoder(len(TARGETS), **ck["config"])
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    return model, np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)


def load_lgbm(lgbm_dir):
    import lightgbm as lgb
    return {t: lgb.Booster(model_file=str(Path(lgbm_dir) / f"lgbm_{t}.txt")) for t in TARGETS}


def lgbm_predict(boosters, part):
    from scripts.train_g2 import fingerprints
    x = fingerprints(part["oligomer"])
    return np.stack([boosters[t].predict(x) for t in TARGETS], axis=1)


def r1_r2(t: Table, args, dev, smoke: bool) -> None:
    pub = json.loads((ROOT / "eval" / "g2_results.json").read_text())
    q_pub = json.loads((ROOT / "weights" / "conformal_quantiles.json").read_text())["quantiles"]
    df = load()
    tr, cal, rep = df[df.split == "train"], df[df.split == "calibration"], df[df.split == "test"]
    if smoke:
        cal, rep = cal.sample(200, random_state=0), rep.sample(200, random_state=0)
    hard = rep[rep["nearest_train_sim"] < 0.6]
    model, mu, sd = load_encoder(dev)
    t0 = time.time()
    p_rep = gnn_predict(model, rep, mu, sd, dev)
    p_cal = gnn_predict(model, cal, mu, sd, dev)
    print(f"GNN inference on {len(rep) + len(cal)} units: {time.time() - t0:.0f} s", flush=True)
    p_hard = p_rep[(rep["nearest_train_sim"] < 0.6).to_numpy()]
    y_rep, y_cal, y_hard = rep[TARGETS].to_numpy(), cal[TARGETS].to_numpy(), hard[TARGETS].to_numpy()
    mean = tr[TARGETS].mean().to_numpy()

    boosters = None
    if args.lgbm_dir:
        boosters = load_lgbm(args.lgbm_dir)
        l_rep = lgbm_predict(boosters, rep)
        l_hard = l_rep[(rep["nearest_train_sim"] < 0.6).to_numpy()]

    if smoke:   # pipeline check only: nothing here is comparable with the published numbers
        print("smoke: GNN test MAE on 200 units", {k: round(mae(y_rep[:, j], p_rep[:, j]), 4)
                                                   for j, k in enumerate(TARGETS)})
        return

    R1 = pub["R1"]
    t.add("R1 test", "n test units", len(rep), pub["n_report"], "exact")
    t.add("R1 hard", "n hard-subset units", len(hard), R1["hard_subset"]["n"], "exact")
    for scope, y, p, l, ref in (("R1 test", y_rep, p_rep, "rep", R1["mae"]),
                                ("R1 hard", y_hard, p_hard, "hard", R1["hard_subset"]["mae"])):
        for j, k in enumerate(TARGETS):
            t.add(scope, f"MAE gnn {k}", mae(y[:, j], p[:, j]), ref["gnn"][k], "rel")
        for j, k in enumerate(TARGETS):
            t.add(scope, f"MAE train-mean {k}", mae(y[:, j], np.full(len(y), mean[j])), ref["mean"][k], "rel")
        if boosters is not None:
            lp = l_rep if l == "rep" else l_hard
            for j, k in enumerate(TARGETS):
                t.add(scope, f"MAE lgbm {k}", mae(y[:, j], lp[:, j]), ref["lgbm"][k], "rel")
    if boosters is not None:
        wins = [k for j, k in enumerate(TARGETS) if mae(y_rep[:, j], p_rep[:, j]) < mae(y_rep[:, j], l_rep[:, j])]
        t.add("R1 claim", "GNN beats LightGBM on (count of 5)", len(wins), len(R1["gnn_beats_lgbm_on"]), "exact")
        t.add("R1 claim", "claim met (>= 3 of 5)", len(wins) >= 3, R1["claim_met"], "exact")
    else:
        t.skip("R1 lgbm", "LightGBM rows need --lgbm-dir (release asset with lgbm_<target>.txt).")

    q = {k: conformal_q((y_cal[:, j] - p_cal[:, j])[~np.isnan(y_cal[:, j])]) for j, k in enumerate(TARGETS)}
    for k in TARGETS:
        t.add("R2 quantile", f"90% quantile {k}", q[k], q_pub[k], "rel")

    def coverage(y, p):
        return {k: float(np.mean(np.abs(y[:, j] - p[:, j])[~np.isnan(y[:, j])] <= q[k])) for j, k in enumerate(TARGETS)}
    cov, hcov = coverage(y_rep, p_rep), coverage(y_hard, p_hard)
    for k in TARGETS:
        t.add("R2 test", f"coverage {k}", cov[k], pub["R2"]["coverage"][k], "cov")
    for k in TARGETS:
        t.add("R2 hard", f"coverage {k}", hcov[k], pub["R2"]["hard_subset_coverage"][k], "cov")
    t.add("R2 claim", "claim met (87-93% on all 5)", all(0.87 <= c <= 0.93 for c in cov.values()),
          pub["R2"]["claim_met"], "exact")
    t.notes.append("R2 MC dropout coverage is stochastic and a reported baseline only; it is not recomputed.")

    if args.lamalab:
        check_input(t, "lamalab", args.lamalab)
        from scripts.train_g2 import sim2real
        s = sim2real(df, args.lamalab, model, None, mu, sd, dev)
        ref = pub["sim2real_tg"]
        t.add("Sim2Real Tg", "n polymers", s["n"], ref["n"], "exact")
        t.add("Sim2Real Tg", "Spearman rho", s["spearman_rho"], ref["spearman_rho"], "rho")
        t.add("Sim2Real Tg", "mapped MAE (K)", s["mapped_mae_K"], ref["mapped_mae_K"], "rel")
    else:
        t.skip("Sim2Real Tg", "needs --lamalab (LAMALAB curated Tg CSV, Zenodo 10.5281/zenodo.15210035).")


def r3(t: Table, args, dev) -> None:
    from scripts.eval_r3 import compute
    pub = json.loads((ROOT / "eval" / "r3_results.json").read_text())
    lgbm_path = str(Path(args.lgbm_dir) / "lgbm_sp_total.txt") if args.lgbm_dir else None
    if args.polyomics:
        check_input(t, "polyomics", args.polyomics)
    got = compute(args.polyomics, lgbm_path, device=str(dev))
    rows = ["gnn", "train_mean"] + (["lgbm"] if lgbm_path else []) + (["polyomics_md"] if args.polyomics else [])
    for name in rows:
        g, p = got["scores"][name], pub["scores"][name]
        t.add("R3", f"{name} n", g["n"], p["n"], "exact")
        if p["spearman_rho"] is not None or g["spearman_rho"] is not None:
            t.add("R3", f"{name} Spearman rho", g["spearman_rho"], p["spearman_rho"], "rho")
        t.add("R3", f"{name} MAE (MPa^0.5)", g["mae"], p["mae"], "rel")
        t.add("R3", f"{name} in literature range", g["in_literature_range"], p["in_literature_range"], "exact")
    t.add("R3 claim", "R3 met", got["claims"]["R3_met"], pub["claims"]["R3_met"], "exact")
    if not lgbm_path:
        t.skip("R3 lgbm", "LightGBM row needs --lgbm-dir.")
    if not args.polyomics:
        t.notes.append("R3 polyomics_md row needs --polyomics; it is empty in the published run (n = 0).")


def r4(t: Table, args) -> None:
    if not args.ords:
        t.skip("R4", "needs --ords (ORDS v0.3 aggregate eee CSV, July 2026 export).")
        return
    check_input(t, "ords", args.ords)
    from scripts.eval_r4 import compute
    pub = json.loads((ROOT / "eval" / "r4_results.json").read_text())
    t0 = time.time()
    got, grid = compute(args.ords, text_model=not args.skip_text)
    print(f"R4 fitted in {time.time() - t0:.0f} s", flush=True)
    for k in ("rows_total", "rows_known_status", "rows_train", "rows_test"):
        t.add("R4 data", k, got["report"][k], pub["report"][k], "exact")
    g, p = got["R4_primary"], pub["R4_primary"]
    for k in ("brier_base_rate", "brier_metadata", "improvement"):
        t.add("R4 primary", k, g[k], p[k], "rel")
    t.add("R4 primary", "improvement CI95 low", g["improvement_ci95"][0], p["improvement_ci95"][0], "rel")
    t.add("R4 primary", "improvement CI95 high", g["improvement_ci95"][1], p["improvement_ci95"][1], "rel")
    t.add("R4 claim", "claim met", g["claim_met"], p["claim_met"], "exact")
    if got["R4_secondary"] is not None:
        t.add("R4 secondary", "Brier metadata + text", got["R4_secondary"]["brier_metadata_plus_text"],
              pub["R4_secondary"]["brier_metadata_plus_text"], "rel")
    else:
        t.notes.append("R4 secondary text model skipped (--skip-text).")
    prior = pd.read_csv(ROOT / "ords_prior" / "fix_rate_prior.csv")
    same = (len(prior) == len(grid) and (prior["category"].astype(str).values == grid["category"].astype(str).values).all()
            and np.allclose(prior["p_fixed"].to_numpy(), grid["p_fixed"].to_numpy(), atol=1e-4))
    t.add("R4 prior", "ords_prior/fix_rate_prior.csv reproduced", bool(same), True, "exact")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cpu", help="torch device, default cpu")
    ap.add_argument("--lgbm-dir", help="folder with lgbm_<target>.txt from the v1.2 release")
    ap.add_argument("--lamalab", help="LAMALAB curated Tg CSV")
    ap.add_argument("--ords", help="ORDS v0.3 aggregate eee CSV (July 2026 export)")
    ap.add_argument("--polyomics", help="PolyOmics all_data.parquet (optional)")
    ap.add_argument("--skip-text", action="store_true", help="skip the R4 secondary text model (slowest step)")
    ap.add_argument("--json-out", help="write the comparison table as JSON here")
    ap.add_argument("--smoke", action="store_true", help="200 test units, no comparison: checks the pipeline runs")
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    torch.set_grad_enabled(False)
    print(f"Sozo Lattice v1.2 evaluate.py | torch {torch.__version__} | device {dev}", flush=True)
    t = Table()
    r1_r2(t, args, dev, args.smoke)
    if args.smoke:
        print("smoke run complete; no numbers compared.")
        return 0
    r3(t, args, dev)
    r4(t, args)
    print()
    ok = t.print()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"rows": t.rows, "notes": t.notes}, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
