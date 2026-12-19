"""Import a portfolio from a broker CSV."""
from __future__ import annotations

import pandas as pd
import yfinance as yf

ALIASES = {"ticker": "Ticker", "symbol": "Ticker", "weight": "Weight", "weight %": "Weight",
           "allocation": "Weight", "shares": "Shares", "quantity": "Shares", "qty": "Shares",
           "value": "Value", "market value": "Value", "mkt value": "Value"}


def parse_portfolio_csv(file) -> pd.DataFrame:
    """CSV with a ticker column plus Weight, Shares or Value -> DataFrame[Ticker, Weight(%)]."""
    df = pd.read_csv(file)
    df.columns = [ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    if "Ticker" not in df:
        raise ValueError("CSV needs a Ticker (or Symbol) column.")
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df = df[df["Ticker"].str.fullmatch(r"[A-Z0-9\-]{1,8}")]
    if "Weight" in df:
        amt = pd.to_numeric(df["Weight"].astype(str).str.rstrip("%"), errors="coerce")
    elif "Value" in df:
        amt = pd.to_numeric(df["Value"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    elif "Shares" in df:
        sh = pd.to_numeric(df["Shares"].astype(str).str.replace(",", ""), errors="coerce")
        px = yf.download(list(df["Ticker"]), period="5d", auto_adjust=True, progress=False)["Close"]
        last = px.ffill().iloc[-1] if hasattr(px, "ffill") else px
        amt = sh * df["Ticker"].map(last)
    else:
        raise ValueError("CSV needs a Weight, Value or Shares column.")
    out = pd.DataFrame({"Ticker": df["Ticker"], "amt": amt}).dropna()
    out = out.groupby("Ticker", as_index=False)["amt"].sum()
    out = out[out["amt"] > 0]
    if out.empty:
        raise ValueError("No usable rows found in the CSV.")
    out["Weight"] = (100 * out["amt"] / out["amt"].sum()).round(2)
    return out[["Ticker", "Weight"]]
