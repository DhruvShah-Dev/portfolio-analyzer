"""Fama-French factor exposure (free data from Ken French's library)."""
from __future__ import annotations

import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import requests

from .data import CACHE_DIR

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
         "mom": "F-F_Momentum_Factor_daily_CSV.zip"}
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
LABELS = {"Mkt-RF": "Market", "SMB": "Size (small-big)", "HML": "Value (high-low B/M)",
          "RMW": "Profitability", "CMA": "Investment (conservative)", "Mom": "Momentum"}


def _parse(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    first = next(i for i, l in enumerate(lines) if l.split(",")[0].strip().isdigit()
                 and len(l.split(",")[0].strip()) == 8)
    cols = [c.strip() for c in lines[first - 1].split(",")][1:]
    rows = []
    for l in lines[first:]:
        p = [x.strip() for x in l.split(",")]
        if not (p[0].isdigit() and len(p[0]) == 8):
            break
        rows.append(p)
    df = pd.DataFrame(rows).set_index(0)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.iloc[:, :len(cols)].astype(float)
    df.columns = cols
    return df / 100


def load_factors() -> pd.DataFrame:
    """Daily factor returns (decimals): Mkt-RF, SMB, HML, RMW, CMA, Mom, RF."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"ff_factors_{date.today():%Y%m}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    parts = {}
    for k, fn in FILES.items():
        r = requests.get(BASE + fn, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        parts[k] = _parse(z.read(z.namelist()[0]).decode("latin-1"))
    mom = parts["mom"]
    mom.columns = ["Mom"]
    df = parts["ff5"].join(mom, how="inner")
    df.to_csv(path)
    return df


def exposure(port_ret: pd.Series, factors: pd.DataFrame | None = None) -> dict:
    """OLS of excess portfolio return on the six factors."""
    f = load_factors() if factors is None else factors
    d = pd.concat([port_ret.rename("p"), f], axis=1, join="inner").dropna()
    if len(d) < 120:
        raise ValueError("Need at least ~120 overlapping days with the factor data.")
    y = d["p"] - d["RF"]
    X = np.column_stack([np.ones(len(d)), d[FACTORS].values])
    beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ beta
    dof = len(d) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    table = pd.DataFrame({"Loading": beta[1:], "t-stat": beta[1:] / se[1:]},
                         index=[LABELS[c] for c in FACTORS])
    return {"table": table, "alpha_annual": beta[0] * 252, "alpha_t": beta[0] / se[0],
            "r2": float(r2), "n": len(d), "start": d.index[0], "end": d.index[-1]}
