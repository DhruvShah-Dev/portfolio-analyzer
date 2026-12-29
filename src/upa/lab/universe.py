"""S&P 100 / S&P 500 constituent lists (from Wikipedia), cached daily."""
from __future__ import annotations

from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache"
HEADERS = {"User-Agent": "Mozilla/5.0 (PortfolioAnalyzer research tool)"}

SOURCES = {
    "S&P 500": ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                {"Symbol": "Ticker", "Security": "Name", "GICS Sector": "Sector"}),
    "S&P 100": ("https://en.wikipedia.org/wiki/S%26P_100",
                {"Symbol": "Ticker", "Name": "Name", "Sector": "Sector"}),
}


def _fetch(index: str) -> pd.DataFrame:
    url, rename = SOURCES[index]
    html = requests.get(url, headers=HEADERS, timeout=30).text
    for t in pd.read_html(StringIO(html)):
        if {"Symbol", next(k for k in rename if k != "Symbol")} <= set(t.columns):
            df = t.rename(columns=rename)[["Ticker", "Name", "Sector"]]
            # Yahoo uses '-' for share classes (BRK.B -> BRK-B)
            df["Ticker"] = df["Ticker"].astype(str).str.replace(".", "-", regex=False).str.strip()
            return df.drop_duplicates("Ticker").reset_index(drop=True)
    raise ValueError(f"Could not find constituents table for {index}.")


def get_constituents(index: str) -> pd.DataFrame:
    """Return DataFrame[Ticker, Name, Sector] for 'S&P 100' or 'S&P 500'."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{index.replace('&', '').replace(' ', '')}_{date.today()}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = _fetch(index)
    df.to_csv(path, index=False)
    return df
