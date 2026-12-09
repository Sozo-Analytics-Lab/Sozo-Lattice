"""Recompute the published Sozo Lattice v1.2 numbers and compare them with eval/*.json.

Usage (from a fresh clone, CPU is enough):

  python scripts/evaluate.py [--device cpu] [--lgbm-dir DIR] [--lamalab CSV] [--ords CSV]
                             [--polyomics PARQUET] [--skip-text] [--json-out FILE] [--smoke]

What runs with the clone alone:
  R1  GNN and train-mean MAE on the test split and the hard subset, and non-missing counts per target
      (weights/lattice_v1_2_encoder.pt, data/split_manifest.csv.gz, data/targets.csv.gz).
  R2  Conformal quantiles recomputed on the calibration split, checked against both
      weights/conformal_quantiles.json and eval/g2_results.json, then test and hard-subset coverage.
  R3  GNN and train-mean scores, per-polymer predictions, both sub-claims and the weld-rule output.

What needs a download (each row is skipped, with a note, when its input is absent):
  --lgbm-dir   folder holding the five lgbm_<target>.txt release assets: R1 LightGBM rows, the R1 claim,
               tree counts, and the R3 LightGBM row. Each file's SHA-256 is checked.
  --lamalab    LAMALAB_CURATED_Tg_structured_polymerclass.csv (Zenodo 10.5281/zenodo.15210035): Sim2Real.
  --ords       OpenRepairData_v0.3_aggregate_202607_eee.csv (Open Repair Alliance): R4 and the prior table.
  --polyomics  PolyOmics all_data.parquet (DOI 10.57967/hf/7475): confirms the R3 MD row is empty.

Not recomputed: MC dropout coverage (stochastic, a reported baseline only), R5 (not run yet), R6 (paused).

Tolerances are fixed here, before comparison, and are not tunable from the command line:
  rel    relative 1e-3: MAE, conformal quantiles, Sim2Real map and MAE, R3 MAE, R4 fix rates.
  brier  absolute 1e-6: R4 Brier scores, their difference and its bootstrap interval (the effect is 1.7e-4).
  cov    absolute 0.002: coverage (about 16 of 8,184 units may flip at the interval edge across devices).
  rho    absolute 0.005: Spearman rho (below one rank swap at n = 10).
  delta  absolute 0.002: R3 per-polymer predictions, published rounded to 3 decimals.
  p4     absolute 1e-4: ords_prior/fix_rate_prior.csv p_fixed, published rounded to 4 decimals.
  exact  counts, sets, booleans and labels.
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

ABS_TOL = {"brier": 1e-6, "cov": 0.002, "rho": 0.005, "delta": 0.002, "p4": 1e-4}
REL_TOL = 1e-3
# Hashes of the files the published run used. A differing CSV or parquet adds a note; a differing
# lgbm_<target>.txt is a table row checked exactly, so it fails the run.
KNOWN_SHA256 = {
    "lamalab": "c25972ae5de51fd574564eefbffdaf1a5190ccb095cb4d612735bacb722fdc5c",
    "ords": "c1362071b53405619e1fa89f8a0b6d0c6ebdfec71b6002e3458223654a29a157",
    "polyomics": "08d1a1dc39a8d37d47cf03b0073d8e89d7c34c183171a793992cc5783f05b77e",
    "lgbm_tg.txt": "5cf492eb8d4be4153c4f7fd91021418731449949029e8ec10fd3662f7b3e8726",
    "lgbm_density.txt": "ab1ab007856a0251c1db31aa95cb623b04592d68162aa6c8ef236ec06632cb95",
    "lgbm_bulk_modulus.txt": "df15326ebd0e3b3613c865a3abcdf0ccfdb0023f4deef19b2f6fb11e33d3b7aa",
    "lgbm_thermal_conductivity.txt": "61c69821b4b2b44d7f49d738f3d007214c1b5da6325185688473e353156d411e",
    "lgbm_sp_total.txt": "608b10446a0220bf60390c98775182942837b4846a3601bd614003ef08514088",
}


class Table:
    def __init__(self):
        self.rows, self.notes = [], []

    def add(self, claim, metric, got, want, kind):
        if want is None or got is None:
            ok = got is None and want is None
        elif kind == "rel":
            ok = abs(got - want) <= REL_TOL * max(abs(want), 1e-12)
        elif kind in ABS_TOL:
            ok = abs(got - want) <= ABS_TOL[kind]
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
            if isinstance(v, float):
                return f"{v:.6g}"
            return str(v)[:14]
        head = f"{'claim':<16} {'metric':<44} {'recomputed':>14} {'published':>14} {'tol':>5}  status"
        print(head); print("-" * len(head))
        for r in self.rows:
            print(f"{r['claim']:<16} {r['metric']:<44} {fmt(r['recomputed']):>14} {fmt(r['published']):>14} "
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
        t.notes.append(f"{name} sha256 {digest[:12]}... differs from the published run's "
                       f"{KNOWN_SHA256[name][:12]}...; a mismatch below may come from the input file.")


def load_encoder(device):
    from lattice.model import LatticeEncoder
    ck = torch.load(ROOT / "weights" / "lattice_v1_2_encoder.pt", map_location="cpu", weights_only=True)
    assert ck["targets"] == TARGETS
    model = LatticeEncoder(len(TARGETS), **ck["config"])
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    return model, np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)


def load_lgbm(t: Table, lgbm_dir):
    import lightgbm as lgb
    boosters = {}
    for k in TARGETS:
        path = Path(lgbm_dir) / f"lgbm_{k}.txt"
        t.add("R1 lgbm file", f"{path.name} sha256", sha256(path), KNOWN_SHA256[path.name], "exact")
        boosters[k] = lgb.Booster(model_file=str(path))
    return boosters


def lgbm_predict(boosters, part):
    from scripts.train_g2 import fingerprints
    x = fingerprints(part["oligomer"])
    return np.stack([boosters[k].predict(x) for k in TARGETS], axis=1)


def r1_r2(t: Table, args, dev, smoke: bool) -> None:
    pub = json.loads((ROOT / "eval" / "g2_results.json").read_text())
    q_file = json.loads((ROOT / "weights" / "conformal_quantiles.json").read_text())["quantiles"]
    df = load()
    tr, cal, rep = df[df.split == "train"], df[df.split == "calibration"], df[df.split == "test"]
    model, mu, sd = load_encoder(dev)
    if smoke:   # pipeline check only: nothing here is comparable with the published numbers
        rep = rep.sample(200, random_state=0)
        p = gnn_predict(model, rep, mu, sd, dev)
        y = rep[TARGETS].to_numpy()
        print("smoke: GNN test MAE on 200 units", {k: round(mae(y[:, j], p[:, j]), 4) for j, k in enumerate(TARGETS)})
        return
    hard_mask = (rep["nearest_train_sim"] < 0.6).to_numpy()
    hard = rep[hard_mask]
    t0 = time.time()
    p_rep = gnn_predict(model, rep, mu, sd, dev)
    p_cal = gnn_predict(model, cal, mu, sd, dev)
    print(f"GNN inference on {len(rep) + len(cal)} units: {time.time() - t0:.0f} s", flush=True)
    p_hard = p_rep[hard_mask]
    y_rep, y_cal, y_hard = rep[TARGETS].to_numpy(), cal[TARGETS].to_numpy(), hard[TARGETS].to_numpy()
    mean = tr[TARGETS].mean().to_numpy()

    R1 = pub["R1"]
    t.add("R1 test", "n test units", len(rep), pub["n_report"], "exact")
    t.add("R1 hard", "n hard-subset units", len(hard), R1["hard_subset"]["n"], "exact")
    for scope, part in (("test", rep), ("hard_subset", hard), ("calibration", cal)):
        for k in TARGETS:
            t.add("R1 counts", f"{scope} non-missing {k}", int(part[k].notna().sum()), pub["n_per_target"][scope][k],
                  "exact")

    boosters = None
    if args.lgbm_dir:
        boosters = load_lgbm(t, args.lgbm_dir)
        extra = json.loads((ROOT / "eval" / "g2_extra.json").read_text())["lightgbm_trees_after_early_stopping"]
        for k in TARGETS:
            t.add("R1 lgbm trees", f"trees {k}", boosters[k].num_trees(), extra[k], "exact")
        l_rep = lgbm_predict(boosters, rep)
        l_hard = l_rep[hard_mask]

    for scope, y, p, lp, ref in (("R1 test", y_rep, p_rep, "rep", R1["mae"]),
                                 ("R1 hard", y_hard, p_hard, "hard", R1["hard_subset"]["mae"])):
        for j, k in enumerate(TARGETS):
            t.add(scope, f"MAE gnn {k}", mae(y[:, j], p[:, j]), ref["gnn"][k], "rel")
        for j, k in enumerate(TARGETS):
            t.add(scope, f"MAE train-mean {k}", mae(y[:, j], np.full(len(y), mean[j])), ref["mean"][k], "rel")
        if boosters is not None:
            lpred = l_rep if lp == "rep" else l_hard
            for j, k in enumerate(TARGETS):
                t.add(scope, f"MAE lgbm {k}", mae(y[:, j], lpred[:, j]), ref["lgbm"][k], "rel")
    if boosters is not None:
        wins = sorted(k for j, k in enumerate(TARGETS)
                      if mae(y_rep[:, j], p_rep[:, j]) < mae(y_rep[:, j], l_rep[:, j]))
        t.add("R1 claim", "targets where GNN beats LightGBM (set)", ",".join(wins),
              ",".join(sorted(R1["gnn_beats_lgbm_on"])), "exact")
        t.add("R1 claim", "claim met (>= 3 of 5, full test split)", len(wins) >= 3, R1["claim_met"], "exact")
    else:
        t.skip("R1 lgbm", "LightGBM rows and the R1 claim need --lgbm-dir (the five lgbm_<target>.txt release assets).")

    q = {k: conformal_q((y_cal[:, j] - p_cal[:, j])[~np.isnan(y_cal[:, j])]) for j, k in enumerate(TARGETS)}
    for k in TARGETS:
        t.add("R2 quantile", f"{k} vs weights/conformal_quantiles.json", q[k], q_file[k], "rel")
    for k in TARGETS:
        t.add("R2 quantile", f"{k} vs eval/g2_results.json", q[k], pub["R2"]["quantiles"][k], "rel")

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
        for k in ("n", "n_fit", "n_eval"):
            t.add("Sim2Real Tg", k, s[k], ref[k], "exact")
        t.add("Sim2Real Tg", "Spearman rho", s["spearman_rho"], ref["spearman_rho"], "rho")
        t.add("Sim2Real Tg", "mean bias (K)", s["mean_bias_K"], ref["mean_bias_K"], "rel")
        t.add("Sim2Real Tg", "unmapped MAE (K)", s["unmapped_mae_K"], ref["unmapped_mae_K"], "rel")
        t.add("Sim2Real Tg", "linear map slope", s["linear_map"]["slope"], ref["linear_map"]["slope"], "rel")
        t.add("Sim2Real Tg", "linear map intercept (K)", s["linear_map"]["intercept"], ref["linear_map"]["intercept"],
              "rel")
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
    for name in ["gnn", "train_mean"] + (["lgbm"] if lgbm_path else []):
        g, p = got["scores"][name], pub["scores"][name]
        t.add("R3", f"{name} n", g["n"], p["n"], "exact")
        if p["spearman_rho"] is not None or g["spearman_rho"] is not None:
            t.add("R3", f"{name} Spearman rho", g["spearman_rho"], p["spearman_rho"], "rho")
        t.add("R3", f"{name} MAE (MPa^0.5)", g["mae"], p["mae"], "rel")
        t.add("R3", f"{name} in literature range", g["in_literature_range"], p["in_literature_range"], "exact")
    t.add("R3", "train-split mean sp_total", got["train_mean_sp_total"], pub["train_mean_sp_total"], "rel")
    pub_rows = {r["name"]: r for r in pub["per_polymer"]}
    for row in got["per_polymer"]:
        t.add("R3 per polymer", f"{row['name']} delta gnn", row["delta_gnn"], pub_rows[row["name"]]["delta_gnn"], "delta")
        if lgbm_path:
            t.add("R3 per polymer", f"{row['name']} delta lgbm", row["delta_lgbm"],
                  pub_rows[row["name"]]["delta_lgbm"], "delta")
    for k in ("R3.1_spearman_ge_0.6", "R3.2_mae_below_train_mean", "R3_met"):
        t.add("R3 claim", k, got["claims"][k], pub["claims"][k], "exact")
    t.add("R3 weld rule", "suggested solvents (all ten)", json.dumps(got["demo_weld_rule"]["suggested_solvents"],
          sort_keys=True), json.dumps(pub["demo_weld_rule"]["suggested_solvents"], sort_keys=True), "exact")
    if not lgbm_path:
        t.skip("R3 lgbm", "LightGBM row needs --lgbm-dir.")
    if args.polyomics:
        md, pmd = got["scores"]["polyomics_md"], pub["scores"]["polyomics_md"]
        t.add("R3 MD row", "confirmed empty (no sp_total in PolyOmics)", md["n"] == 0 and pmd["n"] == 0, True, "exact")
    else:
        t.notes.append("R3 MD row needs --polyomics; the published row is empty (n = 0).")


def r4(t: Table, args) -> None:
    if not args.ords:
        t.skip("R4", "needs --ords (OpenRepairData_v0.3_aggregate_202607_eee.csv).")
        return
    check_input(t, "ords", args.ords)
    from scripts.eval_r4 import compute
    pub = json.loads((ROOT / "eval" / "r4_results.json").read_text())
    t0 = time.time()
    got, grid = compute(args.ords, text_model=not args.skip_text)
    print(f"R4 fitted in {time.time() - t0:.0f} s", flush=True)
    for k in ("rows_total", "rows_known_status", "rows_train", "rows_test"):
        t.add("R4 data", k, got["report"][k], pub["report"][k], "exact")
    for k in ("train_fix_rate", "test_fix_rate", "age_missing_share_test"):
        t.add("R4 data", k, got["report"][k], pub["report"][k], "rel")
    g, p = got["R4_primary"], pub["R4_primary"]
    for k in ("brier_base_rate", "brier_metadata", "improvement"):
        t.add("R4 primary", k, g[k], p[k], "brier")
    t.add("R4 primary", "improvement CI95 low", g["improvement_ci95"][0], p["improvement_ci95"][0], "brier")
    t.add("R4 primary", "improvement CI95 high", g["improvement_ci95"][1], p["improvement_ci95"][1], "brier")
    t.add("R4 claim", "claim met", g["claim_met"], p["claim_met"], "exact")
    if got["R4_secondary"] is not None:
        t.add("R4 secondary", "Brier metadata + text", got["R4_secondary"]["brier_metadata_plus_text"],
              pub["R4_secondary"]["brier_metadata_plus_text"], "brier")
    else:
        t.notes.append("R4 secondary text model skipped (--skip-text).")
    prior = pd.read_csv(ROOT / "ords_prior" / "fix_rate_prior.csv")
    t.add("R4 prior", "rows", len(grid), len(prior), "exact")
    t.add("R4 prior", "columns", ",".join(grid.columns), ",".join(prior.columns), "exact")
    if len(grid) == len(prior):
        for col in ("category", "band"):
            t.add("R4 prior", f"{col} column identical", bool((grid[col].astype(str).values ==
                                                               prior[col].astype(str).values).all()), True, "exact")
        t.add("R4 prior", "train_records column identical",
              bool((grid["train_records"].astype(int).values == prior["train_records"].astype(int).values).all()),
              True, "exact")
        t.add("R4 prior", "p_fixed max abs difference",
              float(np.max(np.abs(grid["p_fixed"].to_numpy() - prior["p_fixed"].to_numpy()))), 0.0, "p4")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cpu", help="torch device, default cpu")
    ap.add_argument("--lgbm-dir", help="folder with the five lgbm_<target>.txt release assets")
    ap.add_argument("--lamalab", help="LAMALAB_CURATED_Tg_structured_polymerclass.csv")
    ap.add_argument("--ords", help="OpenRepairData_v0.3_aggregate_202607_eee.csv")
    ap.add_argument("--polyomics", help="PolyOmics all_data.parquet (optional)")
    ap.add_argument("--skip-text", action="store_true", help="skip the R4 secondary text model")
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
