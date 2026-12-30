"""Price data: download (yfinance, adjusted), validate, cache as parquet, load."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

from . import config as C
from . import extra as X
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


def closed(days, now: pd.Timestamp | None = None) -> np.ndarray:
    """True for each day whose trading is over (16:15 New York time, as above)."""
    now = now or pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    done = now.hour * 60 + now.minute >= 16 * 60 + 15
    return np.asarray(pd.DatetimeIndex(days).normalize() <= now.normalize() - pd.Timedelta(days=0 if done else 1))


def complete_days(close: pd.DataFrame, min_share: float = 0.8) -> pd.DatetimeIndex:
    """Trading days to keep. Yahoo often adds the newest day hours before its closing prices arrive; such a half-empty last day is
    left out, because carrying old prices into it would look like a day on which nothing moved."""
    n = close.notna().sum(axis=1)
    n = n[n > 0]
    while len(n) > 1 and n.iloc[-1] < min_share * n.iloc[-2]:
        n = n.iloc[:-1]
    return n.index


def fill_late(raw: dict[str, pd.DataFrame], batch: int = 40) -> int:
    """Fill recent gaps in the daily prices from hourly ones, in place. Returns how many stocks were filled."""
    recent = raw["Close"].tail(5)
    late = [t for t in recent if recent[t].isna().any() and recent[t].notna().any()]
    done = 0
    for i in range(0, len(late), batch):
        try:
            hours = yf.download(late[i:i + batch], period="5d", interval="1h", auto_adjust=True, progress=False, group_by="ticker", threads=True)
        except Exception:
            continue
        for t in late[i:i + batch]:
            if hours is None or hours.empty or t not in hours.columns.get_level_values(0):
                continue
            h = pd.DataFrame({f.lower(): raw[f][t] for f in FIELDS}).dropna(subset=["close"])
            new = X.from_hours(h, hours[t])
            new = new[~new.index.isin(h.index) & new.index.isin(recent.index)]
            for f in FIELDS:
                raw[f].loc[new.index, t] = new[f.lower()]
            done += len(new) > 0
    return done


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


def keep_saved(raw: dict[str, pd.DataFrame], days: int = 10) -> int:
    """Yahoo sometimes takes back prices it already published. Put the saved ones back, in place, at today's price level (dividends and splits move
    older prices). Only days on which a stock really traded count, not prices carried forward. Returns how many prices were put back."""
    try:
        old = {f: pd.read_parquet(C.RAW / f"{f.lower()}.parquet") for f in FIELDS}
    except (OSError, ValueError):
        return 0
    cols = raw["Close"].columns.intersection(old["Close"].columns)
    traded = old["Open"].reindex(old["Close"].index)[cols].notna() & old["Volume"].reindex(old["Close"].index)[cols].gt(0)
    was, done = old["Close"][cols].where(traded), 0
    for d in was.index[-days:]:
        if d <= raw["Close"].index[0]:
            continue
        now = raw["Close"].loc[d, cols] if d in raw["Close"].index else pd.Series(np.nan, index=cols)
        level = (raw["Close"][cols].reindex(was.index) / was).loc[:d].iloc[-11:-1].ffill()
        if level.empty:
            continue
        k = level.iloc[-1]
        lost = cols[now.isna() & was.loc[d].notna() & k.notna()]
        if not len(lost):
            continue
        for f in FIELDS:
            x = raw[f].reindex(raw[f].index.union([d]))
            x = x.astype({t: float for t in lost})
            x.loc[d, lost] = old[f].loc[d, lost].astype(float) * (1.0 if f == "Volume" else k[lost])
            raw[f] = x
        done += len(lost)
    return done


def save_all(files: dict[str, pd.DataFrame]) -> None:
    """Write every file first, then swap them in, so a crash never leaves old and new prices mixed. Refuses when many stocks are missing."""
    try:
        before = pd.read_parquet(C.RAW / "close.parquet").shape[1]
    except (OSError, ValueError):
        before = 0
    got = int(files["close"].tail(5).notna().any().sum())
    if got < 0.95 * before:
        raise SystemExit(f"Yahoo returned only {got} of {before} stocks. The saved prices were kept; try again later.")
    for name, x in files.items():
        x.to_parquet(C.RAW / f"{name}.tmp")
    for name in files:
        (C.RAW / f"{name}.tmp").replace(C.RAW / f"{name}.parquet")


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
    n = keep_saved(raw)
    if n:
        print(f"{n} prices Yahoo no longer shows were kept")
    sessions = recent_sessions()
    raw = repair_days(raw, sessions)
    n = fill_late(raw)
    if n:
        print(f"{n} late daily prices filled from hourly prices")
    keep, files = complete_days(raw["Close"]), {}
    for f, wide in raw.items():
        wide = wide[wide.index.isin(keep)]
        if f == "Close":
            wide = clean_prices(wide)
        files[f.lower()] = wide
    # market series
    series = {"SPY": C.BENCHMARK, "VIX": C.VIX, **C.EXTRA_SERIES}
    d = _download(list(series.values()), start)
    d.index = pd.to_datetime(d.index).tz_localize(None)
    one = {f: drop_unfinished_day(d[f]).dropna(subset=[C.BENCHMARK]).sort_index() for f in FIELDS}
    m = repair_days(one, sessions)["Close"].rename(columns={v: k for k, v in series.items()})
    files["market"] = m.dropna(subset=["SPY"]).ffill(limit=5)
    save_all(files)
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


def _quote(ticker: str) -> tuple | None:
    """(price, its day, the close before that day, the day of that close). Yahoo's quote has the latest close hours before its daily history does."""
    try:
        y = yf.Ticker(ticker)
        h = y.history(period="10d", auto_adjust=True)["Close"].dropna()
        m = y.history_metadata
        when = m["regularMarketTime"]
        when = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when)
        day = when.tz_convert("America/New_York").tz_localize(None).normalize()
        price = float(m["regularMarketPrice"])
        if not price > 0 or (pd.Timestamp.now() - day).days > X.FRESH_DAYS:
            return None
        h.index = h.index.tz_localize(None).normalize()
        before = h[h.index < day]
        return (price, day, float(before.iloc[-1]), before.index[-1]) if len(before) else (price, day, np.nan, pd.NaT)
    except Exception:
        return None


def live_table(tickers: list[str]) -> pd.DataFrame:
    """Latest price per ticker (delayed), its day and the previous close. Falls back to the saved prices."""
    cached = X.add_to(load("close")).reindex(columns=tickers)
    last = cached.ffill().tail(2)
    out = pd.DataFrame({"price": last.iloc[-1], "day": cached.index[-1], "prev": last.iloc[0]}, index=tickers)
    with ThreadPoolExecutor(8) as pool:
        for t, q in zip(tickers, pool.map(_quote, tickers)):
            if not q or not q[1] >= cached.index[-1]:
                continue
            price, day, prev, prev_day = q
            kept = cached.loc[cached.index < day, t].dropna()
            if len(kept) and (pd.isna(prev_day) or kept.index[-1] > prev_day):          # Yahoo lost a day that the saved prices have
                prev = kept.iloc[-1]
            out.loc[t, ["price", "day", "prev"]] = price, day, prev
    return out.astype({"price": float, "prev": float})


def live_quotes(tickers: list[str]) -> pd.Series:
    return live_table(tickers)["price"]
