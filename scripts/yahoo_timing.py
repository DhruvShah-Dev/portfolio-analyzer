"""When does Yahoo publish the day's closing prices? A small check that GitHub runs every half hour (.github/workflows/yahoo-timing.yml).
It writes down how many of 40 stocks per market have the day, never a price. The 40 run from the most to the least traded, because Yahoo
loses the smaller ones more often: python scripts/yahoo_timing.py FOLDER"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

MARKETS = {
    "US": ("America/New_York", "SPY", "AAPL TSLA PANW MA CRM UBER WFC PFE SCHW PSX BMY CMI TT MO ORLY OXY TWLO NOC CTAS FSLR HPQ IQV BDX ITW MET HBAN CRL AWK MTD CHRW XYL LUV DOV RL GPN EXR DTE KIM APTV AOS".split()),
    "India": ("Asia/Kolkata", "^NSEI", [t + ".NS" for t in "RELIANCE INFY CUPID APOLLOHOSP IDEA CANBK JIOFIN PFC SAIL AUROPHARMA BAJAJFINSV SYRMA IIFL GMRAIRPORT PIDILITIND LTF CAMS UNITDSPR CARTRADE M&MFIN SHREECEM BALRAMCHIN TATACOMM GODFRYPHLP GMDCLTD INTELLECT SCHAEFFLER BAJAJHFL STARHEALTH CEATLTD SUNDARMFIN ABSLAMC EIDPARRY DEVYANI LINDEINDIA GILLETTE RHIM DOMS ITC TITAN".split()]),
}
COLS = ["checked_utc", "market", "day", "hours_after_close", "asked", "have", "final"]
ENOUGH_DAYS, SURE = 15, 0.95


def look(ticker: str) -> tuple:
    """(daily closing prices, time of the last trade, last price)"""
    y = yf.Ticker(ticker)
    h = y.history(period="5d", auto_adjust=False)["Close"].dropna()
    m = y.history_metadata or {}
    when = m.get("regularMarketTime")
    when = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when)
    return h, when.tz_convert("UTC") if when.tzinfo else when.tz_localize("UTC"), m.get("regularMarketPrice")


def check(market: str, now: pd.Timestamp) -> dict | None:
    """One row for the log, or None while the market is open or when Yahoo does not answer."""
    zone, index, stocks = MARKETS[market]
    try:
        close = look(index)[1]
    except Exception:
        return None
    hours = (now - close).total_seconds() / 3600
    if pd.isna(close) or hours < 0.4 or hours > 24:              # still trading, or a weekend or holiday long after the close
        return None
    day, asked, have, final = close.tz_convert(zone).date(), 0, 0, 0
    for t in stocks:
        try:
            h, _, price = look(t)
        except Exception:
            continue
        asked += 1
        got = h[[d.date() == day for d in h.index]]
        have += len(got) > 0
        final += bool(len(got) and price and abs(got.iloc[-1] / price - 1) < 1e-4)
    return {"checked_utc": f"{now:%Y-%m-%d %H:%M}", "market": market, "day": str(day), "hours_after_close": round(hours, 1), "asked": asked, "have": have, "final": final} if asked >= 20 else None


def best_time(d: pd.DataFrame) -> tuple[float | None, pd.Series]:
    """Hours after the close by which the day was there on 95% of days (None if never), and that share for every half hour."""
    d = d.assign(ok=(d["have"] >= .95 * d["asked"]) & (d["final"] >= .95 * d["asked"]), slot=(d["hours_after_close"] * 2).round() / 2)
    grid = d.pivot_table(index="day", columns="slot", values="ok", aggfunc="last").astype(float)
    slots = grid.notna().sum()
    part = grid.mean()[slots >= max(ENOUGH_DAYS * .6, 1)]
    good = part[part >= SURE]
    return (float(good.index[0]) if len(good) else None), part


def summary(log: pd.DataFrame) -> str:
    out = ["# When Yahoo has the day's closing prices", "", f"Checked every half hour on 40 stocks per market. Last check: {log['checked_utc'].max()} UTC.", ""]
    for m, (zone, _, _) in MARKETS.items():
        d = log[log["market"] == m]
        days = d["day"].nunique()
        out += [f"## {m}", ""]
        if days < ENOUGH_DAYS:
            out += [f"{days} of {ENOUGH_DAYS} trading days collected. No suggestion yet.", ""]
            continue
        best, part = best_time(d)
        a_day = (d["have"] / d["asked"]).groupby(d["day"])
        lost = int((a_day.apply(lambda x: (x.cummax() - x).max()) >= .1).sum())
        out += [f"**Suggestion: {best:g} hours after the close.**" if best is not None else "**No half hour was ready on 95% of days.** Keep the check before the opening.", "",
                f"{days} trading days. Prices appeared and then vanished on {lost} of them.", "", "| Hours after close | Ready on |", "|---|---|"]
        out += [f"| {h:g} | {p:.0%} of days |" for h, p in part.items()] + [""]
    return "\n".join(out)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    f, now = folder / "log.csv", pd.Timestamp.now(tz="UTC")
    rows = [r for m in MARKETS if (r := check(m, now))]
    print(rows or "nothing to write down: markets open, closed for long, or Yahoo did not answer")
    if rows:
        log = pd.concat(([pd.read_csv(f)] if f.exists() else []) + [pd.DataFrame(rows, columns=COLS)], ignore_index=True)
        log.to_csv(f, index=False)
        (folder / "README.md").write_text(summary(log), encoding="utf-8")
