"""Holdings/transactions parsing, positions, valuation, XIRR, portfolio return series."""
from __future__ import annotations

import io
import re
import zipfile
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config as C
from .universe import load_universe, symbol_to_ticker

ALIASES = {
    "symbol": ["symbol", "ticker", "instrument", "stock", "security", "name"],
    "qty": ["qty", "qty.", "quantity", "qty (quantity)", "shares", "units"],
    # cost columns first: many brokers also export "Price", which is today's price, not what you paid
    "price": ["average cost basis", "cost basis per share", "cost/share", "unit cost", "average cost", "avg cost", "avg. cost", "avg_cost",
              "avg_price", "average price", "purchase price", "buy price", "buy_price", "trade price", "cost", "price", "price ($)"],
    "cost_total": ["cost basis total", "cost basis", "total cost", "cost basis ($)"],
    "value": ["market value", "mkt value", "mkt val (market value)", "current value", "value"],
    "weight": ["weight", "weight %", "weight (%)", "allocation", "% of account", "percent of account"],
    "date": ["date", "trade_date", "trade date", "run date", "buy_date", "buy date", "purchase date", "date acquired", "activity date"],
    "side": ["side", "action", "trade_type", "trade type", "trans code", "transaction type", "buy/sell", "type"],
}
MODEL_BOOK = 100_000        # USD: a file with only weights becomes a book of this size at today's prices
TXN_COLS = ["date", "symbol", "side", "qty", "price", "basis"]

MAX_UPLOAD_BYTES = 5_000_000
MAX_ROWS = 50_000
MAX_QTY, MAX_PRICE = 1e9, 1e7
MAX_UNZIPPED_BYTES = 100_000_000
HEADER_SCAN_ROWS, MAX_COLS = 50, 100
SYMBOL_OK = re.compile(r"^[A-Z0-9][A-Z0-9 &.,'/\-]{0,59}$")     # tickers and company names; nothing that can carry markup or a formula
TICKER_OK = re.compile(r"^[A-Z][A-Z0-9-]{0,9}$")
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralise spreadsheet formula injection in text cells before a CSV is exported (Excel runs cells that start with = + - @)."""
    out = df.copy()
    for c in out.columns:
        if not (pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_datetime64_any_dtype(out[c])):       # text is `object` in pandas 2, `str` in pandas 3
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(FORMULA_START) else v)
    return out


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO dates (2024-03-12) are read as year-month-day, everything else month-first (03/12/2024 is March 12), the US way."""
    s = s.astype(str).str.strip().str.split(" as of ").str[0]                 # Schwab writes "03/12/2024 as of 03/11/2024"
    iso = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    if (~iso).any():
        out[~iso] = pd.to_datetime(s[~iso], errors="coerce", dayfirst=False, format="mixed")
    return out.dt.normalize()


def _norm(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip().lower())


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[$,%\s]", "", regex=True), errors="coerce")


def _read_file(raw: bytes | str) -> pd.DataFrame:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("File is too large (limit 5 MB). Export only your holdings or trades.")
    if isinstance(raw, bytes) and raw.startswith(b"PK\x03\x04"):               # .xlsx is a zip archive
        return _read_excel(raw)
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    lines = text.splitlines()
    head = 0                                                                   # Schwab and others put an account line above the header
    for i, ln in enumerate(lines[:15]):
        if {_norm(c.strip('"')) for c in ln.split(",")} & set(ALIASES["symbol"]):
            head = i
            break
    try:
        return pd.read_csv(io.StringIO("\n".join(lines[head:])), nrows=MAX_ROWS + 1, dtype=str, index_col=False)
    except Exception:
        raise ValueError("Could not read this file as a CSV.") from None


def _read_excel(raw: bytes) -> pd.DataFrame:
    """First sheet that has a holdings table. Brokers put title and summary rows above it,
    and some repeat the same holdings on a second sheet, so sheets are never added together."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            size = sum(i.file_size for i in z.infolist())
        if size > MAX_UNZIPPED_BYTES:
            raise ValueError("too large")
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=str, engine="openpyxl", nrows=MAX_ROWS + HEADER_SCAN_ROWS)
    except Exception:
        raise ValueError("Could not read this Excel file. Save it as .xlsx or CSV and try again.") from None
    for df in sheets.values():
        df = df.iloc[:, :MAX_COLS]
        for i in range(min(HEADER_SCAN_ROWS, len(df))):
            cols = [_norm(c) for c in df.iloc[i]]
            has = lambda k: any(n in cols for n in ALIASES[k])
            if has("symbol") and (has("qty") or has("weight") or has("value")):
                out = df.iloc[i + 1:].reset_index(drop=True)
                out.columns = cols
                return out.loc[:, ~out.columns.duplicated()]
    raise ValueError("No holdings table found in this Excel file. Need a symbol column plus shares, value or weight.")


def _market_prices(tickers: list[str]) -> pd.Series:
    from .data import live_quotes
    return live_quotes(tickers)


def parse_upload(raw: pd.DataFrame | bytes | str, default_date: date | None = None, quote=_market_prices) -> pd.DataFrame:
    """Accepts a holdings export, a trade history, or a plain ticker + weight list.
    Returns transactions: date, symbol, side (+1/-1), qty, price, basis, ticker. `basis` is "cost" when the file says what was
    paid, "market" when it does not (then profit is counted from today). Symbols that could not be used are in .attrs["skipped"]."""
    df = (_read_file(raw) if isinstance(raw, (bytes, str)) else raw).copy()
    if len(df) > MAX_ROWS:
        raise ValueError(f"Too many rows (limit {MAX_ROWS:,}).")
    df.columns = [_norm(c) for c in df.columns]
    pick = {k: next((n for n in names if n in df.columns), None) for k, names in ALIASES.items()}
    if not pick["symbol"] or not (pick["qty"] or pick["weight"] or pick["value"]):
        raise ValueError("Need a symbol column plus shares, value or weight.")
    out = pd.DataFrame({"symbol": df[pick["symbol"]].astype(str).str.strip().str.upper()})
    col = lambda k: _num(df[pick[k]]) if pick[k] else pd.Series(np.nan, index=df.index)
    out["qty"], out["price"] = col("qty"), col("price")
    out["date"] = parse_dates(df[pick["date"]]) if pick["date"] else pd.NaT
    out["side"] = 1
    if pick["side"]:
        s = df[pick["side"]].astype(str).str.lower()
        sell, buy = s.str.contains(r"\bsell|\bsold|^s$"), s.str.contains(r"\bbuy|\bbought|reinvest|^b$")
        if (sell | buy).any():                                                 # a trade history: dividends, fees and transfers are not trades
            out["side"] = np.where(sell, -1, 1)
            out["qty"] = out["qty"].abs()
            out = out[sell | buy]
    asked = out.loc[out["symbol"].str.len().between(1, 60) & ~out["symbol"].isin(["NAN", ""]), "symbol"].unique()
    out = out[out["symbol"].str.match(SYMBOL_OK)]                               # drops rows with markup, formulas or junk in the symbol
    uni = load_universe()
    known, by_name = set(uni["symbol"]), {n.upper(): s for n, s in zip(uni["name"], uni["symbol"])}
    given = out["symbol"].copy()
    out["ticker"] = out["symbol"].map(lambda s: symbol_to_ticker(s) if symbol_to_ticker(s) in known else by_name.get(s, symbol_to_ticker(s)))
    out["symbol"] = out["ticker"]
    out = out[out["ticker"].str.match(TICKER_OK)]
    total = col("cost_total").reindex(out.index)
    out["price"] = out["price"].fillna(total / out["qty"])
    out["basis"] = np.where(out["price"].notna(), "cost", "market")
    m = out["price"].isna()
    if m.any():                                                                # no cost in the file: value the position at today's price
        px = out.loc[m, "ticker"].map(quote(sorted(out.loc[m, "ticker"].unique())))
        usd = col("value").reindex(px.index)
        w = col("weight").reindex(px.index)
        if out.loc[m, "qty"].isna().all() and usd.isna().all() and w.sum() > 0:
            usd = MODEL_BOOK * w / w.sum()
        out.loc[m, "price"] = px
        out.loc[m, "qty"] = out.loc[m, "qty"].fillna(usd / px)
    if default_date is not None:
        d = out["date"].isna() & (out["basis"] == "cost")
        out.loc[d, "date"] = pd.Timestamp(default_date)
    out.loc[out["basis"] == "market", "date"] = pd.NaT
    out = out.dropna(subset=["qty", "price"])
    out = out[(out["qty"] > 0) & (out["price"] > 0) & (out["qty"] <= MAX_QTY) & (out["price"] <= MAX_PRICE)]
    if out.empty:
        raise ValueError("No valid rows found. Check the symbol, shares and price columns.")
    used = set(given.reindex(out.index))
    res = out[TXN_COLS + ["ticker"]].reset_index(drop=True)
    res.attrs["skipped"] = sorted(str(a)[:20] for a in asked if a not in used)
    return res


def unknown_symbols(txns: pd.DataFrame, close: pd.DataFrame) -> list[str]:
    return sorted(set(txns["ticker"]) - set(close.columns))


def positions(txns: pd.DataFrame) -> pd.DataFrame:
    """Average-cost positions from transactions (chronological)."""
    rows = {}
    for t in txns.sort_values("date", na_position="first").itertuples():
        p = rows.setdefault(t.ticker, {"symbol": t.symbol, "qty": 0.0, "cost": 0.0, "first_buy": pd.NaT, "realized": 0.0})
        if t.side > 0:
            p["qty"] += t.qty
            p["cost"] += t.qty * t.price
            if pd.isna(p["first_buy"]):
                p["first_buy"] = t.date
        else:
            q = min(t.qty, p["qty"])
            avg = p["cost"] / p["qty"] if p["qty"] else t.price
            p["realized"] += q * (t.price - avg)
            p["qty"] -= q
            p["cost"] -= q * avg
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "ticker"
    df = df[df["qty"] > 1e-9].copy()
    df["avg_price"] = df["cost"] / df["qty"]
    return df.reset_index()


def valuation(pos: pd.DataFrame, prices: pd.Series, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    v = pos.copy()
    v["ltp"] = v["ticker"].map(prices)
    v["value"] = v["qty"] * v["ltp"]
    v["invested"] = v["cost"]
    v["pnl"] = v["value"] - v["invested"]
    v["pnl_pct"] = v["pnl"] / v["invested"]
    v["weight"] = v["value"] / v["value"].sum()
    if meta is not None:
        v = v.merge(meta[["ticker", "name", "sector"]], on="ticker", how="left")
        v["sector"] = v["sector"].fillna("ETF / other")
    return v


def xirr(cashflows: pd.Series) -> float:
    """cashflows indexed by date; negative = invested, positive = received/terminal value."""
    cf = cashflows.groupby(level=0).sum().sort_index()
    if len(cf) < 2 or not ((cf < 0).any() and (cf > 0).any()):
        return float("nan")
    t = (cf.index - cf.index[0]).days.values / 365.0
    v = cf.values

    def f(r):
        return np.sum(v / (1 + r) ** t)

    try:
        return brentq(f, -0.99, 100, maxiter=500)
    except ValueError:
        return float("nan")


def portfolio_xirr(txns: pd.DataFrame, current_value: float, asof: pd.Timestamp) -> float:
    """NaN unless every row has a date: leaving undated buys out would make the return look far better than it is."""
    t = txns.dropna(subset=["date"])
    if t.empty or len(t) < len(txns):
        return float("nan")
    flows = pd.Series((-t["side"] * t["qty"] * t["price"]).values, index=pd.DatetimeIndex(t["date"]))
    flows.loc[asof] = flows.get(asof, 0) + current_value
    return xirr(flows)


def daily_values(txns: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Quantity held per ticker per day (shares), aligned to trading days."""
    t = txns.dropna(subset=["date"]).copy()
    t["signed"] = t["side"] * t["qty"]
    idx = close.index[close.index >= t["date"].min()]
    q = (t.pivot_table(index="date", columns="ticker", values="signed", aggfunc="sum")
          .reindex(idx.union(t["date"].unique())).fillna(0).cumsum().reindex(idx))
    return q


def portfolio_returns(txns: pd.DataFrame, close: pd.DataFrame) -> pd.Series:
    """Daily time-weighted return: yesterday's holdings × today's price move / yesterday's value."""
    q = daily_values(txns, close)
    px = close[q.columns].reindex(q.index).ffill()
    val = (q * px).sum(axis=1)
    pnl = (q.shift(1) * px.diff()).sum(axis=1)
    r = (pnl / val.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    return r


def value_history(txns: pd.DataFrame, close: pd.DataFrame, bench: pd.Series) -> pd.DataFrame:
    """Per trading day: value of the holdings, net money put in, and what the same cash flows in the benchmark would be worth.
    Empty unless every row has a date, because undated buys would distort all three."""
    t = txns.dropna(subset=["date"])
    if t.empty or len(t) < len(txns):
        return pd.DataFrame(columns=["value", "put_in", "bench"])
    q = daily_values(t, close)
    b = bench.reindex(q.index).ffill().bfill()
    pos = q.index.searchsorted(pd.DatetimeIndex(t["date"]))                    # weekend trades count from the next trading day
    ok = pos < len(q.index)
    flow = pd.Series((t["side"] * t["qty"] * t["price"]).values[ok], index=q.index[pos[ok]]).groupby(level=0).sum().reindex(q.index).fillna(0)
    px = close[q.columns].reindex(q.index).ffill()
    return pd.DataFrame({"value": (q * px).sum(axis=1), "put_in": flow.cumsum(), "bench": (flow / b).cumsum() * b})


def current_weights_returns(weights: pd.Series, close: pd.DataFrame, lookback: int = 756) -> pd.Series:
    """Hypothetical return history if today's weights had been held (daily rebalanced)."""
    r = close[weights.index].pct_change(fill_method=None).tail(lookback)
    w = weights.reindex(r.columns)
    avail = r.notna()
    wn = avail.mul(w, axis=1)
    wn = wn.div(wn.sum(axis=1), axis=0)
    return (r.fillna(0) * wn).sum(axis=1)


def fetch_splits(tickers: list[str]) -> dict[str, pd.Series]:
    """Split events from Yahoo. Empty on failure."""
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            sp = yf.Ticker(t).splits
            if sp is not None and len(sp):
                sp.index = pd.to_datetime(sp.index).tz_localize(None).normalize()
                out[t] = sp
        except Exception:
            pass
    return out


SPLIT_CACHE = C.DATA / "cache" / "splits.json"
SPLIT_TTL_DAYS = 7


def splits_for(tickers: list[str]) -> dict[str, pd.Series]:
    """Split events, cached on disk for a week so the page does not hit Yahoo on every run."""
    import json
    import time
    cache = {}
    if SPLIT_CACHE.exists():
        try:
            cache = json.loads(SPLIT_CACHE.read_text())
        except Exception:
            cache = {}
    now = time.time()
    need = [t for t in tickers if t not in cache or now - cache[t].get("ts", 0) > SPLIT_TTL_DAYS * 86400]
    if need:
        got = fetch_splits(need)
        for t in need:
            sp = got.get(t)
            cache[t] = {"ts": now, "events": {str(d.date()): float(r) for d, r in (sp.items() if sp is not None else [])}}
        SPLIT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_CACHE.write_text(json.dumps(cache))
    out = {}
    for t in tickers:
        ev = cache.get(t, {}).get("events", {})
        if ev:
            out[t] = pd.Series(ev, dtype=float).rename_axis("date")
            out[t].index = pd.to_datetime(out[t].index)
    return out


def adjust_for_splits(txns: pd.DataFrame, splits: dict[str, pd.Series]) -> pd.DataFrame:
    """Restate pre-split trades in today's share terms so quantity matches adjusted prices."""
    t = txns.copy()
    for tk, sp in splits.items():
        m = (t["ticker"] == tk) & t["date"].notna()
        for d, ratio in sp.items():
            mm = m & (t["date"] < d)
            t.loc[mm, "qty"] *= ratio
            t.loc[mm, "price"] /= ratio
    return t
