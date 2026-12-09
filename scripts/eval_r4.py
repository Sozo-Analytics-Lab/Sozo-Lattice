"""R4: is there outcome signal in public repair data? (PREREGISTRATION.md)

Usage: python scripts/eval_r4.py <OpenRepairData_v0.3_aggregate_eee.csv>
Writes eval/r4_results.json and ords_prior/fix_rate_prior.csv (CC BY-SA 4.0).
The text model's vocabulary and weights are not written anywhere.
`compute()` returns the result and the prior table without writing anything; scripts/evaluate.py uses it.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261208
BANDS = [(0, 3, "0-2"), (3, 6, "3-5"), (6, 11, "6-10"), (11, 21, "11-20"), (21, np.inf, "21+")]


def age_band(a):
    if pd.isna(a) or a < 0:
        return "missing"
    for lo, hi, name in BANDS:
        if lo <= a < hi:
            return name
    return "missing"


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def compute(path: str, text_model: bool = True) -> tuple[dict, pd.DataFrame]:
    """R4 result dict and the fix-rate prior table. `text_model=False` skips the secondary model."""
    d = pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")
    report = {"rows_total": len(d)}
    d = d[d["repair_status"].isin(["Fixed", "Repairable", "End of life"])].copy()
    report["rows_known_status"] = len(d)
    d["year"] = pd.to_datetime(d["event_date"], errors="coerce").dt.year
    d = d[d["year"].notna() & (d["year"] <= 2025)]
    d["y"] = (d["repair_status"] == "Fixed").astype(int)
    d["band"] = d["product_age"].map(age_band)
    d["category"] = d["product_category"].fillna("missing")
    tr, te = d[d["year"] <= 2024], d[d["year"] == 2025]
    report.update({"rows_train": len(tr), "rows_test": len(te), "train_fix_rate": float(tr["y"].mean()),
                   "test_fix_rate": float(te["y"].mean()),
                   "age_missing_share_test": float((te["band"] == "missing").mean())})

    # Baseline: category base rate from training (unseen categories get the global rate).
    rate = tr.groupby("category")["y"].mean()
    p_base = te["category"].map(rate).fillna(tr["y"].mean()).to_numpy()

    # Primary: logistic regression on category + age band.
    enc = OneHotEncoder(handle_unknown="ignore")
    xtr = enc.fit_transform(tr[["category", "band"]]); xte = enc.transform(te[["category", "band"]])
    meta = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED).fit(xtr, tr["y"])
    p_meta = meta.predict_proba(xte)[:, 1]

    y = te["y"].to_numpy()
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        diffs.append(brier(y[i], p_base[i]) - brier(y[i], p_meta[i]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    primary = {"brier_base_rate": brier(y, p_base), "brier_metadata": brier(y, p_meta),
               "improvement": brier(y, p_base) - brier(y, p_meta),
               "improvement_ci95": [float(lo), float(hi)], "claim_met": bool(lo > 0)}

    # Secondary (reported, not claimed): + TF-IDF of problem text with outcome words removed.
    secondary = None
    if text_model:
        secondary = _text_model(tr, te, xtr, xte, y)

    # Published prior: fitted fix probability by category and age band (CC BY-SA 4.0).
    grid = pd.MultiIndex.from_product([sorted(tr["category"].unique()), [b[2] for b in BANDS] + ["missing"]],
                                      names=["category", "band"]).to_frame(index=False)
    grid["p_fixed"] = meta.predict_proba(enc.transform(grid[["category", "band"]]))[:, 1].round(4)
    counts = tr.groupby(["category", "band"]).size().rename("train_records").reset_index()
    grid = grid.merge(counts, on=["category", "band"], how="left").fillna({"train_records": 0})

    out = {"report": report, "R4_primary": primary, "R4_secondary": secondary,
           "prior_rows": len(grid), "source": "Open Repair Alliance ORDS v0.3, aggregate 202607 eee, CC BY-SA 4.0"}
    return out, grid


def _text_model(tr, te, xtr, xte, y) -> dict:
    words = [w.strip() for w in (ROOT / "eval" / "ords_outcome_words.txt").read_text().splitlines()
             if w.strip() and not w.startswith("#")]
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    clean = lambda s: s.fillna("").astype(str).str.replace(pattern, " ", regex=True)  # noqa: E731
    tf = TfidfVectorizer(min_df=5, max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    ttr = tf.fit_transform(clean(tr["problem"])); tte = tf.transform(clean(te["problem"]))
    text = LogisticRegression(max_iter=3000, C=1.0, random_state=SEED).fit(sparse.hstack([xtr, ttr]).tocsr(), tr["y"])
    p_text = text.predict_proba(sparse.hstack([xte, tte]).tocsr())[:, 1]
    return {"brier_metadata_plus_text": brier(y, p_text),
            "note": "Outcome-word list is English; non-English notes can still carry outcome words. Not a claim."}


def main(path: str) -> None:
    out, grid = compute(path)
    grid.to_csv(ROOT / "ords_prior" / "fix_rate_prior.csv", index=False)
    (ROOT / "eval" / "r4_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
