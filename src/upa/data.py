"""Price data: download (yfinance, adjusted), validate, cache as parquet, load."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yfinance as yf

from . import config as C
from .universe import load_universe

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def _download(tickers: list[str], start: str, retries: int = 3) -> pd.DataFrame:
    for i in range(retries):
        try:
            d = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                            group_by="column", threads=True)
            if d is not None and len(d):
                return d
        except Exception:
            pass
        time.sleep(2 * (i + 1))
    return pd.DataFrame()


def clean_prices(close: pd.DataFrame, max_abs_ret: float = 0.6) -> pd.DataFrame:
    """Drop empty rows, forward-fill short gaps, null out split-glitch jumps (|1d ret| > 60%)."""
    close = close.dropna(how="all").sort_index()
    close = close[~close.index.duplicated()]
    r = close.pct_change(fill_method=None)
    glitch = (r.abs() > max_abs_ret) & (close.shift(-1).div(close.shift(1)).sub(1).abs() < 0.3)
    close = close.mask(glitch)  # one-day spikes that revert
    return close.ffill(limit=5)


def drop_unfinished_day(d: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Before 16:15 New York time today's daily bar is still moving, so leave it out."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    if now.hour * 60 + now.minute < 16 * 60 + 15:
        return d[d.index.normalize() < now.tz_localize(None).normalize()]
    return d


def _hourly_days(tickers: list[str], days: list[pd.Timestamp]) -> dict[str, pd.DataFrame]:
    """Daily open, high, low, close and volume built from hourly bars (Yahoo keeps about two years of them)."""
    parts = []
    for i in range(0, len(tickers), 40):
        h = yf.download(tickers[i:i + 40], start=min(days), end=max(days) + pd.Timedelta(days=1), interval="1h", auto_adjust=True, progress=False, threads=True)
        if h is not None and len(h):
            parts.append(h)
    if not parts:
        return {}
    h = pd.concat(parts, axis=1)
    h.index = pd.DatetimeIndex(h.index).tz_convert("America/New_York").tz_localize(None).normalize()
    g = h.groupby(level=0)
    how = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return {f: getattr(g[[c for c in h.columns if c[0] == f]], a)().droplevel(0, axis=1) for f, a in how.items()}


def repair_days(wide: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex, hourly=_hourly_days) -> dict[str, pd.DataFrame]:
    """Yahoo sometimes loses a whole day of daily bars. Rebuild such days from hourly bars, scaled per stock to the day before,
    and drop a day that cannot be rebuilt: carrying the old price forward would look like a day without any move."""
    close = wide["Close"]
    alive = close.iloc[-60:].notna().any()
    have = close.loc[:, alive].notna().mean(axis=1)
    bad = [d for d in sessions if have.get(d, 0.0) < 0.5 and d > close.index[0]]
    if bad:
        prev = {d: max(x for x in close.index if x < d and have[x] >= 0.5) for d in bad}
        h = hourly(list(close.columns), sorted(set(bad) | set(prev.values())))
        for f in wide:
            wide[f] = wide[f].reindex(wide[f].index.union(bad))
        for d in bad:
            if not h or d not in h["Close"].index or prev[d] not in h["Close"].index:
                continue
            ref = "Volume", "Close"
            k = {r: (wide[r].loc[prev[d]] / h[r].loc[prev[d]].reindex(wide[r].columns)).replace([np.inf, -np.inf], np.nan) for r in ref}
            for f in wide:
                new = h[f].loc[d].reindex(wide[f].columns) * k["Volume" if f == "Volume" else "Close"]
                wide[f].loc[d] = wide[f].loc[d].fillna(new)
            print("rebuilt from hourly bars:", d.date(), int(wide["Close"].loc[d].notna().sum()), "stocks", flush=True)
    ok = wide["Close"].loc[:, alive].notna().mean(axis=1)
    drop = [d for d in bad if ok.get(d, 0.0) < 0.5]
    if drop:
        print("no data, left out:", [str(d.date()) for d in drop], flush=True)
    return {f: x.drop(index=drop, errors="ignore") for f, x in wide.items()}


def recent_sessions() -> pd.DatetimeIndex:
    """Days on which SPY traded in the last month, according to hourly bars."""
    h = yf.download(C.BENCHMARK, period="1mo", interval="1h", auto_adjust=True, progress=False)
    d = pd.DatetimeIndex(h.index).tz_convert("America/New_York").tz_localize(None).normalize().unique()
    return drop_unfinished_day(pd.DataFrame(index=d)).index


def update_prices(batch: int = 40, start: str = C.START_DATE, universe_limit: int | None = None) -> None:
    C.RAW.mkdir(parents=True, exist_ok=True)
    uni = load_universe()
    tickers = uni["ticker"].tolist()[:universe_limit]
    frames: dict[str, list[pd.DataFrame]] = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), batch):
        d = _download(tickers[i:i + batch], start)
        if d.empty:
            continue
        for f in FIELDS:
            if f in d.columns.get_level_values(0):
                frames[f].append(d[f])
        print(f"downloaded {min(i + batch, len(tickers))}/{len(tickers)}", flush=True)
    got = {t for d in frames["Close"] for t in d.columns[d.notna().any()]}
    for t in [t for t in tickers if t not in got]:               # one failed request must not remove a stock
        d = _download([t], start)
        if len(d) and d["Close"].notna().any().any():
            for f in FIELDS:
                frames[f] = [x.drop(columns=t, errors="ignore") for x in frames[f]] + [d[f]]
            print("second try worked:", t, flush=True)
        else:
            print("NO PRICES, left out today:", t, flush=True)
    raw = {}
    for f in FIELDS:
        wide = pd.concat(frames[f], axis=1)
        wide = wide.loc[:, ~wide.columns.duplicated()]
        wide.index = pd.to_datetime(wide.index).tz_localize(None)
        raw[f] = drop_unfinished_day(wide).sort_index()
    sessions = recent_sessions()
    raw = repair_days(raw, sessions)
    for f, wide in raw.items():
        if f == "Close":
            wide = clean_prices(wide)
        wide.to_parquet(C.RAW / f"{f.lower()}.parquet")
    # market series
    series = {"SPY": C.BENCHMARK, "VIX": C.VIX, **C.EXTRA_SERIES}
    d = _download(list(series.values()), start)
    d.index = pd.to_datetime(d.index).tz_localize(None)
    one = {f: drop_unfinished_day(d[f]).dropna(subset=[C.BENCHMARK]).sort_index() for f in FIELDS}
    m = repair_days(one, sessions)["Close"].rename(columns={v: k for k, v in series.items()})
    m.dropna(subset=["SPY"]).ffill(limit=5).to_parquet(C.RAW / "market.parquet")
    print("saved", C.RAW)


def load(field: str = "close") -> pd.DataFrame:
    return pd.read_parquet(C.RAW / f"{field}.parquet")


def load_market() -> pd.DataFrame:
    m = pd.read_parquet(C.RAW / "market.parquet")
    return m.loc[m.index.isin(load("close").index)]  # only real US trading days


def data_ready() -> bool:
    return (C.RAW / "close.parquet").exists() and (C.RAW / "market.parquet").exists()


def last_data_date() -> pd.Timestamp:
    return load("close").index.max()


EXTRA_FILE = C.RAW / "extra_close.parquet"


def extra_close(tickers: list[str]) -> pd.DataFrame:
    """Price history for holdings outside the S&P 500 (ETFs, small caps, ADRs), downloaded once and kept on disk.
    Refreshed when it is older than the main price file. Tickers Yahoo does not know are left out."""
    base = load("close").index
    have = pd.read_parquet(EXTRA_FILE) if EXTRA_FILE.exists() else pd.DataFrame()
    fresh = [t for t in tickers if t in have and have[t].last_valid_index() is not None and have[t].last_valid_index() >= base[-1]]
    need = [t for t in tickers if t not in fresh]
    if need:
        d = _download(need, C.START_DATE, retries=1)
        if len(d):
            c = d["Close"]
            c = c.to_frame(need[0]) if isinstance(c, pd.Series) else c
            c.index = pd.to_datetime(c.index).tz_localize(None)
            c = clean_prices(c.dropna(axis=1, how="all")).reindex(base).ffill(limit=5)
            have = c.combine_first(have.drop(columns=[t for t in c.columns if t in have], errors="ignore")) if len(have) else c
            have.to_parquet(EXTRA_FILE)
    return have.reindex(index=base, columns=[t for t in tickers if t in have.columns])


def live_quotes(tickers: list[str], cached: pd.DataFrame | None = None) -> pd.DataFrame:
    """Latest and previous close per ticker (delayed). Both come from the same download, so "today" is one day's move
    even when the stored prices are old. Falls back to stored prices."""
    c = (load("close") if cached is None else cached).reindex(columns=tickers).ffill().iloc[-2:]
    old = pd.DataFrame({"last": c.iloc[-1], "prev": c.iloc[-2]})
    try:
        d = yf.download(tickers, period="5d", auto_adjust=True, progress=False)["Close"]
        if isinstance(d, pd.Series):
            d = d.to_frame(tickers[0])
        d = d.dropna(how="all").ffill()
        d.index = pd.to_datetime(d.index).tz_localize(None)
        last, prev = d.iloc[-1], d.iloc[-2]
        kept = (load("close") if cached is None else cached).reindex(columns=tickers)
        kept = kept[kept.index < d.index[-1]]
        if len(kept) and kept.index[-1] > d.index[-2]:           # Yahoo lost a day that the stored prices have
            prev = kept.iloc[-1].combine_first(prev)
        return pd.DataFrame({"last": last, "prev": prev}).reindex(tickers).combine_first(old)
    except Exception:
        return old
