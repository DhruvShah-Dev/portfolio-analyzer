"""Prices from before 2016, back to a company's first day on Yahoo (1962 at the earliest). Downloaded once per stock and kept apart from the
daily files, so the daily update stays quick. The models and backtests do not use them."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import config as C
from . import extra as X

FIELDS = X.FIELDS
CUT = pd.Timestamp(C.START_DATE)
OVERLAP_END = CUT + pd.Timedelta(days=45)                       # a few shared weeks, to join old and new prices at the same level


def _file(field: str):
    return C.RAW / f"old_{field}.parquet"


def _done_file():
    return C.RAW / "old_done.json"


def done() -> dict:
    """ticker -> its first day, or "" when it has nothing before 2016."""
    try:
        return json.loads(_done_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def clean(h: pd.DataFrame) -> pd.DataFrame:
    """One stock, lower-case columns. Drops wrong days and everything before a split Yahoo missed. Old days without an opening price get the close of the day before."""
    h = h[h["close"] > 0]
    if h.empty:
        return h
    c = X.after_last_jump(X.drop_spikes(h["close"]))
    h = h.loc[c.index].copy()
    h["open"] = h["open"].where(h["open"] > 0).fillna(h["close"].shift()).fillna(h["close"])
    top, low = h[["open", "close"]].max(axis=1), h[["open", "close"]].min(axis=1)
    h["high"] = h["high"].where(h["high"] > 0).fillna(top).clip(lower=top)
    h["low"] = h["low"].where(h["low"] > 0).fillna(low).clip(upper=low)
    return h


def update(tickers, batch: int = 40, pause: float = 1.0) -> int:
    """Download the old prices of stocks we have none for yet. Returns how many were added. A failed request is tried again next time."""
    import yfinance as yf
    known = done()
    need = [t for t in dict.fromkeys(tickers) if t not in known]
    new: dict[str, pd.DataFrame] = {}
    none = {}
    for i in range(0, len(need), batch):
        part = need[i:i + batch]
        try:
            d = yf.download(part, start="1950-01-01", end=OVERLAP_END, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        except Exception:
            continue
        if d is None or d.empty:
            continue
        d.index = pd.to_datetime(d.index).tz_localize(None)
        for t in part:
            if t in d.columns.get_level_values(0):
                h = d[t].rename(columns=str.lower).reindex(columns=list(FIELDS)).dropna(subset=["close"]).astype(float)
                h = clean(h) if len(h) else h
                if len(h) and h.index[0] < CUT and h.index[-1] >= CUT:
                    new[t] = h
                elif len(h):
                    none[t] = ""
        print(f"old prices {min(i + batch, len(need))}/{len(need)}", flush=True)
        time.sleep(pause)
    if new:
        for f in FIELDS:
            add = pd.DataFrame({t: h[f] for t, h in new.items()})
            try:
                add = pd.concat([pd.read_parquet(_file(f)).drop(columns=list(new), errors="ignore"), add], axis=1).sort_index()
            except (OSError, ValueError):
                pass
            X._replace(_file(f), add.astype("float32" if f != "volume" else "float64").to_parquet)
    if new or none:
        known |= none | {t: str(h.index[0].date()) for t, h in new.items()}
        X._replace(_done_file(), lambda p: p.write_text(json.dumps(known, indent=1), encoding="utf-8"))
    return len(new)


def mark_young(first_days: pd.Series) -> None:
    """Stocks whose first price is after the overlap were not listed before 2016: never ask for them again."""
    known = done()
    known |= {t: "" for t, d in first_days.items() if t not in known and pd.notna(d) and d > OVERLAP_END}
    X._replace(_done_file(), lambda p: p.write_text(json.dumps(known, indent=1), encoding="utf-8"))


def extend(recent: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """recent: field -> prices since 2016 of a few stocks ("close" is required). Puts the old prices in front, scaled to today's level: dividends
    and splits since the download move every older price by the same factor."""
    now, known = recent["close"], done()
    have = [t for t in now if known.get(t)]
    try:
        old = {f: pd.read_parquet(_file(f), columns=have).astype(float) for f in recent} if have else {}
    except (OSError, ValueError, KeyError):
        old = {}
    if not old or now.empty:
        return recent
    def scale(f):
        both = recent[f].index.intersection(old[f].index)
        return (recent[f].loc[both, have] / old[f].loc[both]).replace([np.inf, 0], np.nan).median()
    price, out = scale("close"), {}                             # no shared days (prices cut at a missed split): no old prices either
    for f in recent:
        k = scale(f).fillna(1.0) if f == "volume" else price
        front = (old[f].loc[old[f].index < now.index[0]] * k).reindex(columns=now.columns)
        out[f] = pd.concat([front, recent[f]])
    days = out["close"].index[out["close"].notna().any(axis=1) | (out["close"].index >= now.index[0])]
    return {f: x.reindex(days) for f, x in out.items()}
