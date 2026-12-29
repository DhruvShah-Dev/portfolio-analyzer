"""Insider buying/selling from SEC Form 4 filings (free, official).

Form 4 is filed by officers, directors AND holders of 10%+ of a company, so
trades are split by the reporter's role: the big dollar amounts are often a
large investor building a stake, which is a different signal from executives.

Only open-market purchases (code P) and sales (code S) are counted; grants,
option exercises and tax withholding are ignored because they are not signals.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import pandas as pd

from . import hedgefunds as hf

CACHE = hf.CACHE.parent / "form4v2"   # v2: rows carry the reporter's role


def _ticker_cik() -> dict:
    t = hf.sec_ticker_table()
    return {r.Ticker: int(r.cik_str) for r in t.itertuples()}


def _parse_form4(xml: bytes) -> list[dict]:
    root = ET.fromstring(xml)
    flags = {"isDirector": False, "isOfficer": False, "isTenPercentOwner": False}
    for rel in root.iter("reportingOwnerRelationship"):
        for k in flags:
            e = rel.find(k)
            if e is not None and (e.text or "").strip().lower() in ("1", "true"):
                flags[k] = True
    # officers and directors are "insiders"; a pure 10% holder is a large investor
    role = "insider" if (flags["isOfficer"] or flags["isDirector"]) else "holder"
    out = []
    for tx in root.iter("nonDerivativeTransaction"):
        def val(path):
            e = tx.find(path)
            return e.text if e is not None and e.text else None
        code = val("transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        try:
            sh = float(val("transactionAmounts/transactionShares/value") or 0)
            px = float(val("transactionAmounts/transactionPricePerShare/value") or 0)
        except ValueError:
            continue
        out.append({"date": val("transactionDate/value"), "code": code, "value": sh * px, "role": role})
    return out


def insider_activity(tickers, days: int = 90, max_filings: int = 40) -> pd.DataFrame:
    """Net open-market insider $ per ticker over the last `days`."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cik_of = _ticker_cik()
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    rows = []
    for tk in tickers:
        cik = cik_of.get(tk.upper())
        if cik is None:
            continue
        sub = hf._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
        rec = sub["filings"]["recent"]
        todo = [(rec["accessionNumber"][i], rec["primaryDocument"][i])
                for i, f in enumerate(rec["form"])
                if f == "4" and rec["filingDate"][i] >= cutoff][:max_filings]
        agg = {("insider", "P"): 0.0, ("insider", "S"): 0.0, ("holder", "P"): 0.0, ("holder", "S"): 0.0}
        n_buy = 0
        for acc, doc in todo:
            cp = CACHE / f"{acc}.csv"
            if cp.exists():
                tx = pd.read_csv(cp).to_dict("records")
            else:
                raw_doc = doc.split("/")[-1]            # strip the xsl rendering folder
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{raw_doc}"
                try:
                    tx = _parse_form4(hf._get(url).content)
                except PermissionError:
                    raise
                except Exception:                      # one bad filing should not sink the run
                    tx = []
                pd.DataFrame(tx, columns=["date", "code", "value", "role"]).to_csv(cp, index=False)
                time.sleep(0.12)                        # stay well under SEC's 10 req/s
            for t in tx:
                if t["date"] and str(t["date"]) >= cutoff:
                    agg[(t["role"], t["code"])] += t["value"]
                    if t["code"] == "P" and t["role"] == "insider":
                        n_buy += 1
        rows.append({"Ticker": tk.upper(),
                     "Officer/director buys ($)": agg[("insider", "P")],
                     "Officer/director sells ($)": agg[("insider", "S")],
                     "Net officer/director ($)": agg[("insider", "P")] - agg[("insider", "S")],
                     "10%-holder buys ($)": agg[("holder", "P")],
                     "10%-holder sells ($)": agg[("holder", "S")],
                     "Officer/director buy txns": n_buy})
    return pd.DataFrame(rows)
