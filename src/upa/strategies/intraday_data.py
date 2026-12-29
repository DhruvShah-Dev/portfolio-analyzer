"""Free intraday data (Yahoo): 1-hour bars ~2 years, 15-minute bars 60 days. Stored as long parquet in New York wall-clock time."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from .. import config as C
from ..data import closed

F1H = C.RAW / "intraday_1h.parquet"
F15 = C.RAW / "intraday_15m.parquet"
UNIVERSE_N = 50


def liquid_universe(n: int = UNIVERSE_N) -> list[str]:
    """Most liquid names by median turnover on the latest panel day (stable proxy for the most traded large caps)."""
    p = pd.read_parquet(C.RAW / "panel.parquet", columns=["log_turnover"])
    last = p.index.get_level_values("date").max()
    s = p.xs(last, level="date")["log_turnover"].dropna().sort_values(ascending=False)
    return s.index[:n].tolist()


def _tidy(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    out = []
    for t in tickers:
        try:
            d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        d = d.dropna(subset=["Close"]).copy()
        if d.empty:
            continue
        d.index = pd.DatetimeIndex(d.index).tz_convert("America/New_York").tz_localize(None)
        d.columns = [c.lower() for c in d.columns]
        d["ticker"] = t
        out.append(d[["open", "high", "low", "close", "volume", "ticker"]].reset_index(names="dt"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def download(interval: str, period: str, tickers: list[str], batch: int = 25) -> pd.DataFrame:
    parts = []
    for i in range(0, len(tickers), batch):
        b = tickers[i:i + batch]
        raw = yf.download(b, period=period, interval=interval, auto_adjust=True, group_by="ticker", progress=False, threads=True)
        parts.append(_tidy(raw, b))
    return pd.concat(parts, ignore_index=True)


def update(n: int = UNIVERSE_N) -> dict:
    tk = liquid_universe(n)
    a = download("1h", "730d", tk)
    b = download("15m", "60d", tk)
    a, b = a[closed(a["dt"])], b[closed(b["dt"])]                # never half a day
    a.to_parquet(F1H)
    b.to_parquet(F15)
    return {"tickers": len(tk), "rows_1h": len(a), "rows_15m": len(b), "from_1h": str(a["dt"].min()), "to": str(a["dt"].max())}


def load(interval: str = "1h") -> pd.DataFrame:
    return pd.read_parquet(F1H if interval == "1h" else F15)


def ready() -> bool:
    return F1H.exists()
