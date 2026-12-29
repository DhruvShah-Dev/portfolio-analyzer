"""Company health from Yahoo's free company data: shown next to a signal, never used to make one.
There are only 4 to 5 years of it, too few to test whether it improves returns."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import config as C
from . import extra as X

FILE = C.RAW / "health.parquet"
MAX_AGE_DAYS = 7
MIN_BACK = 0.6                                  # fewer answers than this means Yahoo is having a bad day: keep the old file
NUMBERS = {"pe": "trailingPE", "margin": "profitMargins", "sales_growth": "revenueGrowth", "debt_equity": "debtToEquity", "op_cash": "operatingCashflow",
           "roe": "returnOnEquity", "book": "bookValue"}
CHECKS = {"profit": "Makes a profit", "sales": "Sales growing", "debt": "Debt under control", "cash": "Cash coming in", "roe": "Good use of money"}


def parse(info: dict) -> dict | None:
    """One stock's numbers from Yahoo's `info`. None when it has no company data (funds, unknown symbols)."""
    def num(k):
        v = info.get(k)
        return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else np.nan
    r = {k: num(v) for k, v in NUMBERS.items()}
    if np.isnan(r["margin"]) and np.isnan(r["roe"]) and np.isnan(r["sales_growth"]):
        return None
    if np.isnan(r["debt_equity"]) and info.get("totalDebt") == 0:
        r["debt_equity"] = 0.0
    r["debt_equity"] /= 100                                                    # Yahoo gives percent
    if not r["pe"] > 0 or (info.get("financialCurrency") or "USD") != (info.get("currency") or "USD"):
        r["pe"] = np.nan                                                       # losses, or a dollar price over earnings in another currency
    q = info.get("mostRecentQuarter")
    return r | {"sector": info.get("sector") or "", "financial": info.get("sector") == "Financial Services",
                "quarter": pd.Timestamp(q, unit="s").normalize() if isinstance(q, (int, float)) else pd.NaT, "ts": time.time()}


def checks(r) -> dict[str, bool | None]:
    """True = passes, False = fails, None = not known or not meaningful for this kind of company."""
    ok = lambda v, f: None if v != v else bool(f(v))
    fin = bool(r["financial"])
    return {"profit": ok(r["margin"], lambda v: v > 0), "sales": ok(r["sales_growth"], lambda v: v > 0), "debt": None if fin else ok(r["debt_equity"], lambda v: v <= 1),
            "cash": None if fin else ok(r["op_cash"], lambda v: v > 0), "roe": ok(r["roe"], lambda v: v >= .12)}


def verdict(r) -> tuple[str, str]:
    """(Strong / Mixed / Weak / '', the main reason when weak)."""
    c = checks(r)
    known = [v for v in c.values() if v is not None]
    if r["book"] < 0:
        return "Weak", "owes more than it owns"
    if c["profit"] is False:
        return "Weak", "loses money"
    if not r["financial"] and r["debt_equity"] > 2:
        return "Weak", "heavy debt"
    if len(known) < 3:
        return "", ""
    return ("Strong" if all(known) else "Mixed"), ""


def load() -> pd.DataFrame:
    """Every stock with its verdict and the middle P/E of its sector. Empty when nothing was downloaded yet."""
    try:
        d = pd.read_parquet(FILE)
    except (OSError, ValueError):
        return pd.DataFrame()
    v = [verdict(r) for r in d.to_dict("records")]
    d["health"], d["reason"] = [a for a, _ in v], [b for _, b in v]
    g = d[d["sector"] != ""].groupby("sector")["pe"]
    d["sector_pe"] = d["sector"].map(g.median().where(g.count() >= 5))
    return d


def _one(t: str) -> dict | None:
    import yfinance as yf
    try:
        return parse(yf.Ticker(t).info or {})
    except Exception:
        return None


def update(tickers, force: bool = False) -> str:
    """Download what is missing or older than a week. A failed stock keeps its old numbers."""
    tickers = list(dict.fromkeys(tickers))
    try:
        old = pd.read_parquet(FILE)
    except (OSError, ValueError):
        old = pd.DataFrame()
    now = time.time()
    fresh = set() if force or old.empty else set(old.index[now - old["ts"] < MAX_AGE_DAYS * 86400])
    need = [t for t in tickers if t not in fresh]
    if not need:
        return "company health is up to date"
    with ThreadPoolExecutor(8) as pool:
        got = {t: r for t, r in zip(need, pool.map(_one, need)) if r}
    if len(need) > 20 and len(got) < MIN_BACK * len(need):
        return f"only {len(got)} of {len(need)} companies answered: kept the old numbers"
    if got:
        new = pd.DataFrame.from_dict(got, orient="index")
        both = pd.concat([old.drop(index=[t for t in new.index if t in old.index]), new]) if len(old) else new
        FILE.parent.mkdir(parents=True, exist_ok=True)
        X._replace(FILE, both.to_parquet)
    return f"company health: {len(got)} of {len(need)} updated"
