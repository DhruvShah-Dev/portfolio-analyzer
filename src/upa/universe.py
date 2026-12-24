"""S&P 500 constituents (symbol, name, sector, date added) from Wikipedia."""
from io import StringIO

import pandas as pd
import requests

from .config import SP500_LIST_URL, UNIVERSE_CSV


def refresh_universe() -> pd.DataFrame:
    r = requests.get(SP500_LIST_URL, headers={"User-Agent": "Mozilla/5.0 (portfolio research tool)"}, timeout=30)
    r.raise_for_status()
    t = next(t for t in pd.read_html(StringIO(r.text)) if {"Symbol", "Security", "GICS Sector"} <= set(t.columns))
    out = pd.DataFrame({"symbol": t["Symbol"].astype(str).str.strip(), "name": t["Security"], "sector": t["GICS Sector"],
                        "added": pd.to_datetime(t["Date added"].astype(str).str[:10], errors="coerce")})
    if len(out) < 450:
        raise ValueError(f"S&P 500 list looks wrong: only {len(out)} rows")
    UNIVERSE_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(UNIVERSE_CSV, index=False)
    return load_universe()


def load_universe() -> pd.DataFrame:
    df = pd.read_csv(UNIVERSE_CSV, parse_dates=["added"])
    df["ticker"] = df["symbol"].map(symbol_to_ticker)
    df["symbol"] = df["ticker"]
    return df[["symbol", "ticker", "name", "sector", "added"]].drop_duplicates("symbol").reset_index(drop=True)


def symbol_to_ticker(symbol: str) -> str:
    """Yahoo writes share classes with a dash: BRK.B and BRK/B become BRK-B."""
    return str(symbol).strip().upper().replace(".", "-").replace("/", "-")


def membership(index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    """True from the day a stock joined the index. Without this, a backtest could buy today's members years before they
    were good enough to be added. Stocks that LEFT the index are still missing (free data has no clean source)."""
    added = load_universe().set_index("ticker")["added"].reindex(columns).fillna(pd.Timestamp("1900-01-01"))
    return pd.DataFrame(index.values[:, None] >= added.values[None, :], index=index, columns=columns)
