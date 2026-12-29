"""Price loading via yfinance with a simple on-disk cache."""
from __future__ import annotations

import hashlib
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache"


def _cache_path(tickers, start, end) -> Path:
    key = f"{sorted(tickers)}|{start}|{end}|{date.today()}"
    return CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".csv")


def load_prices(tickers, start, end=None) -> pd.DataFrame:
    """Return a DataFrame of adjusted close prices (columns = tickers).

    Raises ValueError for unknown tickers or empty results.
    """
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not tickers:
        raise ValueError("No tickers provided.")
    end = end or datetime.today().date()

    CACHE_DIR.mkdir(exist_ok=True)
    path = _cache_path(tickers, start, end)
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False)
    if raw is None or raw.empty:
        raise ValueError("No data returned. Check the tickers and date range.")
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])

    prices = prices.dropna(axis=1, how="all")
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"No data for ticker(s): {', '.join(missing)}")

    prices = prices.dropna()
    if prices.empty:
        raise ValueError("No overlapping dates across the given tickers.")
    prices.to_csv(path)
    return prices


def load_universe_prices(tickers, start, end=None, max_missing=0.05) -> pd.DataFrame:
    """Prices for a large universe (e.g. S&P 500).

    Unlike load_prices, tickers with more than `max_missing` missing days
    (recent IPOs, delistings) are dropped instead of truncating everyone's
    history; remaining gaps are forward-filled.
    """
    tickers = sorted({t.strip().upper() for t in tickers if t.strip()})
    end = end or datetime.today().date()
    CACHE_DIR.mkdir(exist_ok=True)
    path = _cache_path(tickers, start, end)
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError("No data returned for the universe.")
    prices = raw["Close"].dropna(axis=1, how="all")
    keep = prices.columns[prices.isna().mean() <= max_missing]
    prices = prices[keep].ffill().dropna()
    if prices.empty or prices.shape[1] < 2:
        raise ValueError("Not enough usable tickers/history in the universe.")
    prices.to_csv(path)
    return prices


def load_raw_prices(tickers, start, end=None) -> pd.DataFrame:
    """Adjusted closes with gaps preserved (NaN where a ticker did not trade).

    Used for historical stress tests, where some tickers did not yet exist.
    """
    tickers = sorted({t.strip().upper() for t in tickers if t.strip()})
    end = end or datetime.today().date()
    CACHE_DIR.mkdir(exist_ok=True)
    path = _cache_path(tickers, f"raw{start}", end)
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError("No data returned.")
    px = raw["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.dropna(axis=1, how="all")
    px.to_csv(path)
    return px
