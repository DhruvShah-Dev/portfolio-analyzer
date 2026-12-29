"""Choose the US-listed companies outside the S&P 500 with the most dependable data and keep them downloaded: python scripts/pick_stocks.py 50
This judges data and trading, not whether a stock is worth buying. Takes a few minutes; daily.py then keeps them up to date."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import yfinance as yf
from upa import extra as X
from upa.universe import load_universe


def prices(tickers, size, **k):
    for i in range(0, len(tickers), size):
        yield yf.download(tickers[i:i + size], auto_adjust=True, progress=False, threads=True, **k)
        print(f"  {min(i + size, len(tickers))}/{len(tickers)}", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    d = X.refresh_directory()
    d = d[d["share"] & ~d["ticker"].isin(load_universe()["ticker"])].set_index("ticker")
    print("last month, to find the ones that trade enough")
    traded = pd.concat([(p["Close"] * p["Volume"]).median() for p in prices(list(d.index), 500, period="1mo")]).dropna()
    if len(traded) < 0.6 * len(d):
        sys.exit(f"Yahoo returned only {len(traded)} of {len(d)} companies. Nothing changed; try again later.")
    busy = list(traded.index[traded >= 1e7])                 # half of what choose() asks for on a slow day, so nobody is dropped too early
    print("four years, to judge how dependable they are")
    rows, start = {}, pd.Timestamp.today().normalize() - pd.DateOffset(years=4)
    for p in prices(busy, 200, start=start):
        for t in p["Close"]:
            if p["Close"][t].notna().sum() > 60:
                rows[t] = X.measure(*(p[f][t] for f in ("Close", "High", "Low", "Volume")))
    if len(rows) < 0.6 * len(busy):
        sys.exit(f"Yahoo returned only {len(rows)} of {len(busy)} companies. Nothing changed; try again later.")
    m = pd.DataFrame.from_dict(rows, orient="index")
    best = X.choose(m, n).join(d["name"])
    got = X.update(best.index)
    best.loc[got].rename_axis("ticker").reset_index()[["ticker", "name", "traded_m", "slow_day_m", "jumpy_days", "days", "price"]].round(3).to_csv(X.PICKS_FILE, index=False)
    print(f"{len(got)} of {len(best)} downloaded; {len(X.choose(m, len(m)))} companies pass every check")
