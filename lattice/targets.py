"""Target quality control and aggregation, shared by every script that reads PolyOmics targets.

Physical rules (PREREGISTRATION.md, change 6), fixed before any full training run and before the test
split was read. A value that breaks a rule is set to missing; the unit stays in its split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS = ["tg", "density", "bulk_modulus", "thermal_conductivity", "sp_total"]
QC_COLUMNS = ["tg_min_temp", "tg_max_temp"]


def apply_qc(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = rows.copy()
    dropped = {}
    rules = {
        # A glass transition fitted outside the simulated cooling window is an extrapolation failure.
        "tg": ~((rows["tg"] > rows["tg_min_temp"]) & (rows["tg"] < rows["tg_max_temp"])),
        # A polymer cell below 0.5 g/cm3 did not equilibrate.
        "density": rows["density"] < 0.5,
        # Below 0.1 GPa the cell is not a condensed polymer.
        "bulk_modulus": rows["bulk_modulus"] < 1e8,
        # Amorphous polymers conduct about 0.1 to 0.5 W/m/K; above 2 the calculation failed.
        "thermal_conductivity": rows["thermal_conductivity"] > 2.0,
    }
    for col, bad in rules.items():
        bad = bad & rows[col].notna()
        dropped[col] = int(bad.sum())
        rows.loc[bad, col] = np.nan
    return rows, dropped


def aggregate(rows: pd.DataFrame, key: str = "canonical") -> pd.DataFrame:
    """Median of each target over duplicate records of one canonical unit."""
    return rows.groupby(key)[TARGETS].median()
