"""Prices for holdings outside the S&P 500 (funds, smaller companies, foreign shares). Kept apart from close.parquet, so the models never see them."""
from __future__ import annotations

import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config as C

CLOSE_FILE = C.RAW / "extra_close.parquet"
INFO_FILE = C.RAW / "extra.json"
FIELDS = ("close", "open", "high", "low", "volume")
FUNDS = ["SPY", "VOO", "VTI", "QQQ", "IWM", "DIA", "VXUS", "VEA", "VWO", "SCHD", "VNQ", "BND", "TLT", "GLD", "SLV"]      # well-known, heavily traded: always offered in Simulation
SYMBOL_OK = re.compile(r"^[A-Z][A-Z0-9\-]{0,9}$")                # a real ticker: company names with spaces are never sent
FRESH_DAYS = 15                                                  # an older last trade means delisted or suspended
RETRY_SECONDS = 3600                                             # how long "not found" is believed
MAX_LOOKUPS = 60                                                 # per page view, for uploaded files; the scripts have no limit
LIST_FILE = C.DATA / "us_list.csv"
PICKS_FILE = C.DATA / "extra_picks.csv"                          # made by scripts/pick_stocks.py
LIST_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/"
NOT_SHARES = re.compile(r"\b(?:warrants?|rights?|units?|preferred|preference|notes?|debentures?|bonds?|acquisition|test)\b|%", re.I)      # listed, but not an ordinary company share


def info() -> dict:
    try:
        d = json.loads(INFO_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _file(field: str):
    return CLOSE_FILE if field == "close" else CLOSE_FILE.with_name(f"extra_{field}.parquet")


def load(field: str = "close") -> pd.DataFrame:
    try:
        return pd.read_parquet(_file(field))
    except (OSError, ValueError):
        return pd.DataFrame()


def drop_spikes(c: pd.Series) -> pd.Series:
    """Remove a few days at a wrong level, such as a split Yahoo applied late."""
    usual = c.rolling(11, center=True, min_periods=6).median()
    return c[~((c / usual > 2.5) | (c / usual < 0.4))]


def after_last_jump(c: pd.Series) -> pd.Series:
    """Prices since the last one-day move that looks like a split Yahoo missed. A simulation across one would show a loss nobody had.
    US stocks have no daily price limit, so only moves of the size of a 3-for-1 split or a 1-for-3 reverse split count."""
    r = c.pct_change()
    jumps = r.index[(r < -0.65) | (r > 1.9)]
    return c.loc[jumps[-1]:] if len(jumps) else c


def refresh_directory() -> pd.DataFrame:
    """Every company and fund listed on a US exchange, from NASDAQ's own two public lists (they cover NYSE, Arca and Cboe too)."""
    import requests

    from .universe import symbol_to_ticker

    def get(f):
        r = requests.get(LIST_URL + f, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        d = pd.read_csv(io.BytesIO(r.content), sep="|", encoding_errors="replace", dtype=str, keep_default_na=False)
        return d[d["Test Issue"] == "N"]
    a, b = get("nasdaqlisted.txt"), get("otherlisted.txt")
    d = pd.concat([pd.DataFrame({"ticker": x[k], "name": x["Security Name"], "fund": x["ETF"] == "Y"}) for x, k in ((a, "Symbol"), (b, "ACT Symbol"))])
    d["ticker"] = d["ticker"].map(symbol_to_ticker)
    d["share"] = ~d["fund"] & ~d["name"].str.contains(NOT_SHARES)
    d["name"] = d["name"].str.split(" - ").str[0].str.replace(r"\s+(New )?(Class [A-Z] )?(Common|Ordinary|Capital) (Stock|Shares?).*$", "", regex=True).str.replace(r"\s+(Sponsored )?(American Depos[ia]tary.*|ADSs?|ADRs?)$", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip().str.slice(0, 60)
    d = d[(d["fund"] | d["share"]) & d["ticker"].str.match(SYMBOL_OK)].drop_duplicates("ticker").sort_values("fund", ascending=False, kind="stable")
    if len(d) < 3000:
        raise ValueError("US listings look incomplete")
    LIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    _replace(LIST_FILE, lambda p: d.to_csv(p, index=False))
    return d


def directory() -> pd.DataFrame:
    """The saved list, downloaded the first time. Empty when there is none and NASDAQ cannot be reached."""
    try:
        return pd.read_csv(LIST_FILE, keep_default_na=False).astype({"fund": bool, "share": bool})
    except (OSError, ValueError, KeyError):
        pass
    try:
        return refresh_directory()
    except Exception:
        return pd.DataFrame({"ticker": pd.Series(dtype=str), "name": pd.Series(dtype=str), "fund": pd.Series(dtype=bool), "share": pd.Series(dtype=bool)})


def measure(close: pd.Series, high: pd.Series, low: pd.Series, volume: pd.Series) -> dict:
    """How dependable a stock's data is, over the last year of clean prices. Past gains are left out on purpose."""
    c = close.dropna()
    c = after_last_jump(drop_spikes(c)) if len(c) else c
    y = c.index[-250:]
    money = (c * volume.reindex(c.index)).loc[y] / 1e6
    return {"days": len(c), "last": c.index[-1] if len(c) else pd.NaT, "price": c.iloc[-1] if len(c) else float("nan"), "traded_m": money.median(),
            "slow_day_m": money.quantile(.1), "open_days": (high.reindex(y) > low.reindex(y)).mean(), "jumpy_days": c.pct_change().loc[y].abs().ge(.05).mean()}


def choose(m: pd.DataFrame, n: int) -> pd.DataFrame:
    """The n most traded stocks that pass every check: still trading, 3 years of clean prices, not a penny stock, $20 million traded even on
    a slow day, and 5% moves on at most 1 day in 10."""
    ok = ((m["last"] >= m["last"].max() - pd.Timedelta(days=6)) & (m["days"] >= 740) & (m["price"] >= 5) & (m["slow_day_m"] >= 20)
          & (m["open_days"] >= .98) & (m["jumpy_days"] <= .10))
    return m[ok].sort_values("traded_m", ascending=False).head(n)


def picks() -> list[str]:
    try:
        return pd.read_csv(PICKS_FILE, keep_default_na=False)["ticker"].tolist()
    except (OSError, ValueError, KeyError):
        return []


def from_hours(h: pd.DataFrame, hours: pd.DataFrame) -> pd.DataFrame:
    """Add recent days without a daily price from hourly prices: Yahoo can publish a day's daily price many hours late, or lose it for a while.
    The next update replaces them with the real daily figures."""
    if hours.empty or h.empty:
        return h
    hours = hours.rename(columns=str.lower).dropna(subset=["close"])
    when = pd.DatetimeIndex(hours.index)
    day = (when.tz_convert("America/New_York").tz_localize(None) if when.tz is not None else when).normalize()
    d = hours.groupby(day).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).reindex(columns=h.columns)
    return pd.concat([h, d[~d.index.isin(h.index) & (d.index > h.index[-min(len(h), 6)])]]).sort_index()


def _fetch(ticker: str) -> tuple[pd.DataFrame | None, dict]:
    """Only a listing that traded in the last days counts."""
    import yfinance as yf

    from .data import closed
    try:
        newest = pd.read_parquet(C.RAW / "close.parquet", columns=[]).index[-5:]                # the last full days of the S&P 500
    except (OSError, ValueError, IndexError):
        newest = pd.DatetimeIndex([])
    try:
        y = yf.Ticker(ticker)
        h = y.history(start=C.START_DATE, auto_adjust=True)
        m = y.history_metadata or {}
        when = pd.Timestamp(m["regularMarketTime"], unit="s") if isinstance(m.get("regularMarketTime"), (int, float)) else pd.Timestamp(m.get("regularMarketTime"))
        when = when.tz_convert("America/New_York").tz_localize(None) if when.tzinfo else when
        if (m.get("regularMarketPrice") or 0) > 0 and pd.notna(when) and (pd.Timestamp.now() - when).days <= FRESH_DAYS and m.get("currency", "USD") == "USD":
            h = h.rename(columns=str.lower).reindex(columns=list(FIELDS)).dropna(subset=["close"])
            full = h
            if len(h):
                h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
                h = h[closed(h.index)]
                if len(h) and len(newest.difference(h.index)):
                    h = from_hours(h, y.history(period="5d", interval="1h"))
                    h = h[closed(h.index)]
                h, full = h.loc[after_last_jump(drop_spikes(h["close"])).index], h
            cut = str(h.index[0].date()) if len(h) and h.index[0] > drop_spikes(full["close"]).index[0] else ""
            name = str(m.get("longName") or m.get("shortName") or "")
            return h, {"source": ticker, "name": name, "from": cut, "fund": m.get("instrumentType") in ("ETF", "MUTUALFUND") or bool(re.search(r"\bETF\b", name)), "ts": time.time()}
    except Exception:
        pass
    return None, {"source": None, "ts": time.time()}


def _replace(path, write) -> None:
    tmp = path.with_suffix(".tmp")
    write(tmp)
    os.replace(tmp, path)


def update(tickers) -> list[str]:
    """Download these tickers again and keep the rest as they are. Returns the ones that were found."""
    from .data import clean_prices, closed
    tickers = [t for t in dict.fromkeys(tickers) if SYMBOL_OK.match(t)]
    if not tickers:
        return []
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(tickers, pool.map(_fetch, tickers)))
    known = info()
    fresh = {}
    for t, (h, i) in got.items():
        if i["source"]:
            known[t] = i
            fresh[t] = h
        elif not (known.get(t) or {}).get("source"):             # one failed download must not forget a holding we had
            known[t] = i
        else:
            known[t] = known[t] | {"tried": i["ts"]}
    C.RAW.mkdir(parents=True, exist_ok=True)
    if fresh:
        for f in FIELDS:
            new, old = pd.DataFrame({t: h[f].astype(float) for t, h in fresh.items()}), load(f)
            if f == "close" and len(new):
                new = clean_prices(new)
            _replace(_file(f), pd.concat([old.drop(columns=[t for t in new if t in old]), new], axis=1).sort_index().loc[lambda d: closed(d.index)].to_parquet)
    _replace(INFO_FILE, lambda p: p.write_text(json.dumps(known, indent=1), encoding="utf-8"))
    return list(fresh)


def ensure(tickers, since: float = 0) -> bool:
    """Look up tickers we have never seen, or last downloaded before `since`. True when new prices arrived."""
    known, now = info(), time.time()
    def wanted(t):
        k = known.get(t)
        old = k is None or not k.get("source") or k.get("ts", 0) < since
        return old and (k is None or now - max(k.get("tried", 0), 0 if k.get("source") else k.get("ts", 0)) > RETRY_SECONDS)
    need = [t for t in tickers if wanted(t)]
    return bool(update(need[:MAX_LOOKUPS])) if need else False


def add_to(wide: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """The S&P 500 prices plus these, on the same trading days."""
    found = [t for t, i in info().items() if i.get("source") and t not in wide]
    if not found:
        return wide
    ex = load(field).reindex(index=wide.index, columns=found)
    return wide.join(ex.ffill(limit=5) if field == "close" else ex)
