"""Hedge-fund holdings from SEC EDGAR 13F-HR filings (free, official).

Caveats: 13F covers long US-listed equity positions only, and is filed up to
45 days after quarter end, so it is always stale. It is not a full portfolio.
"""
from __future__ import annotations

import difflib
import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# SEC requires an identifying User-Agent. Set SEC_USER_AGENT to
# "Your Name your@email" if you hit rate limits; the default is generic.
UA = os.environ.get("SEC_USER_AGENT", "PortfolioAnalyzer research tool")
HEADERS = {"User-Agent": UA}

FUNDS = {
    "Berkshire Hathaway (Buffett)": "0001067983",
    "Bridgewater Associates": "0001350694",
    "Pershing Square (Ackman)": "0001336528",
    "Scion Asset Mgmt (Burry)": "0001649339",
    "Renaissance Technologies": "0001037389",
    "Citadel Advisors": "0001423053",
    "Two Sigma Investments": "0001179392",
    "Appaloosa (Tepper)": "0001656456",
}


def _get(url: str) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code == 403:
        raise PermissionError(
            "SEC data is not enabled here: the SEC requires a contact in SEC_USER_AGENT "
            "('Your Name your@email.com'). See the README.")
    r.raise_for_status()
    return r


_ABBR = {"AMER": "AMERICA", "PETE": "PETROLEUM", "FINL": "FINANCIAL", "WHSL": "WHOLESALE",
         "INTL": "INTERNATIONAL", "NATL": "NATIONAL", "MFG": "MANUFACTURING", "TECH": "TECHNOLOGIES",
         "TECHNOLOGY": "TECHNOLOGIES", "COS": "", "CORP": "", "INC": "", "CO": "", "LTD": "",
         "PLC": "", "THE": "", "CL": "", "CLASS": "", "COM": "", "NEW": "", "DEL": "", "OF": "",
         "HLDGS": "", "HOLDINGS": "", "GROUP": "", "SHS": "", "ORD": "", "CORPORATION": "",
         "COMPANY": "", "LIMITED": "", "A": "", "B": "", "C": "", "AND": "", "N": "V"}


def _norm(name: str) -> str:
    """Normalize an issuer/security name to a space-free comparison key."""
    n = re.sub(r"[\'\u2019]", "", str(name).upper())  # Moody's -> MOODYS
    n = re.sub(r"[^A-Z0-9 ]", " ", n)
    words = [_ABBR.get(w, w) for w in n.split() if w != "&"]
    return "".join(words)


CACHE = Path(__file__).resolve().parents[3] / ".cache" / "13f"


def list_13f(cik: str, n: int = 8) -> pd.DataFrame:
    """Newest `n` 13F-HR filings: columns acc, filed, period (one per quarter)."""
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    blocks = [sub["filings"]["recent"]]
    older = [f["name"] for f in sub["filings"].get("files", [])]

    def rows(rec):
        return [dict(acc=rec["accessionNumber"][i], filed=rec["filingDate"][i],
                     period=rec["reportDate"][i])
                for i, form in enumerate(rec["form"]) if form == "13F-HR"]

    found = rows(blocks[0])
    while len({r["period"] for r in found}) < n and older:
        found += rows(_get(f"https://data.sec.gov/submissions/{older.pop(0)}").json())
    df = pd.DataFrame(found)
    if df.empty:
        raise ValueError("No 13F-HR filing found for this fund.")
    df = df.sort_values("filed").drop_duplicates("period", keep="last")
    return df.sort_values("period", ascending=False).head(n).reset_index(drop=True)


def fetch_13f(cik: str, acc: str) -> pd.DataFrame:
    """Holdings table of one filing (long equity only), cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{acc}.csv"
    if path.exists():
        return pd.read_csv(path, keep_default_na=False).astype({"Value": float, "Shares": float})

    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"
    items = _get(f"{base}/index.json").json()["directory"]["item"]
    size = {it["name"]: int(it.get("size") or 0) for it in items}
    xmls = [n for n in size if n.lower().endswith(".xml") and "primary_doc" not in n.lower()]
    if not xmls:
        raise ValueError("Could not locate the 13F information table.")
    root = ET.fromstring(_get(f"{base}/{max(xmls, key=lambda n: size[n])}").content)

    rows = []
    for el in root.iter():
        if el.tag.endswith("infoTable"):
            d = {c.tag.split("}")[-1]: (c.text or "") for c in el}
            sh = next((c for c in el if c.tag.endswith("shrsOrPrnAmt")), None)
            shares = next((c.text for c in sh if c.tag.endswith("sshPrnamt")), "0") if sh is not None else "0"
            rows.append({"Issuer": d.get("nameOfIssuer", ""), "Class": d.get("titleOfClass", ""),
                         "Cusip": d.get("cusip", ""), "Value": float(d.get("value", 0) or 0),
                         "Shares": float(shares or 0), "PutCall": d.get("putCall", "")})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("13F table was empty.")
    df = df[df["PutCall"] == ""].drop(columns="PutCall")          # drop options
    df = df.groupby(["Cusip", "Issuer", "Class"], as_index=False)[["Value", "Shares"]].sum()
    df["Weight"] = df["Value"] / df["Value"].sum()
    df = df.sort_values("Value", ascending=False).reset_index(drop=True)
    df.to_csv(path, index=False)
    return df


@lru_cache(maxsize=32)
def latest_13f(cik: str) -> tuple[pd.DataFrame, str, str]:
    """Return (holdings, filing_date, report_period) for a fund's newest 13F-HR."""
    f = list_13f(cik, 1).iloc[0]
    return fetch_13f(cik, f["acc"]), f["filed"], f["period"]


def quarter_changes(cur: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    """Position changes between two filings, keyed by CUSIP."""
    a = cur.set_index("Cusip")[["Issuer", "Shares", "Value", "Weight"]]
    b = prev.set_index("Cusip")[["Issuer", "Shares", "Weight"]].add_prefix("Prev ")
    j = a.join(b, how="outer")
    j["Issuer"] = j["Issuer"].fillna(j["Prev Issuer"])
    j[["Shares", "Prev Shares", "Weight", "Prev Weight"]] = j[["Shares", "Prev Shares", "Weight", "Prev Weight"]].fillna(0)
    j["Share change %"] = (j["Shares"] - j["Prev Shares"]) / j["Prev Shares"].where(j["Prev Shares"] > 0)
    j["Weight change (pp)"] = (j["Weight"] - j["Prev Weight"]) * 100
    j["Action"] = np.select(
        [j["Prev Shares"] == 0, j["Shares"] == 0, j["Share change %"] > 0.05, j["Share change %"] < -0.05],
        ["NEW", "EXITED", "ADDED", "TRIMMED"], "HELD")
    return (j.drop(columns="Prev Issuer").reset_index()
             .sort_values("Weight change (pp)", key=abs, ascending=False).reset_index(drop=True))


def sec_ticker_table() -> pd.DataFrame:
    """All SEC-listed companies as DataFrame[Ticker, Name] (for wider name matching)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "company_tickers.csv"
    if path.exists():
        return pd.read_csv(path)
    raw = _get("https://www.sec.gov/files/company_tickers.json").json()
    df = pd.DataFrame(raw.values()).rename(columns={"ticker": "Ticker", "title": "Name"})
    df["Ticker"] = df["Ticker"].str.replace(".", "-", regex=False)
    df = df[["Ticker", "Name", "cik_str"]]
    df.to_csv(path, index=False)
    return df


def map_to_tickers(holdings: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Attach tickers by matching 13F issuer names to a constituents table.

    13F has no tickers, so only names matching `universe` (e.g. the S&P 500)
    are mapped; the rest get Ticker = NaN.
    """
    lookup = {_norm(n): t for n, t in zip(universe["Name"], universe["Ticker"])}
    keys = list(lookup)

    def match(issuer: str):
        k = _norm(issuer)
        if k in lookup:
            return lookup[k]
        hits = [c for c in keys if len(k) >= 5 and len(c) >= 5 and (c.startswith(k) or k.startswith(c))]
        if len(hits) == 1:
            return lookup[hits[0]]
        close = difflib.get_close_matches(k, keys, n=1, cutoff=0.88)
        return lookup[close[0]] if close else None

    out = holdings.copy()
    out["Ticker"] = out["Issuer"].map(match)
    return out


def mapping_universe() -> pd.DataFrame:
    """Name->ticker universe: all SEC-listed companies, with S&P 500 names taking priority.

    Falls back to the S&P 500 alone if the SEC list cannot be fetched.
    """
    from . import universe as uni
    sp = uni.get_constituents("S&P 500")[["Ticker", "Name"]]
    try:
        sec = sec_ticker_table()[["Ticker", "Name"]]
        return pd.concat([sec, sp], ignore_index=True)   # later rows win in map_to_tickers
    except Exception:  # noqa: BLE001
        return sp
