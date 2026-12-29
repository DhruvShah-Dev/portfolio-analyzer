"""Stock list and prices: the S&P 500 for the models, then your other holdings, common funds and picked companies."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, extra as X
from upa.data import load, update_prices
from upa.universe import refresh_universe

if __name__ == "__main__":
    refresh_universe()
    update_prices()
    try:
        print(f"US listings: {len(X.refresh_directory())} companies and funds")
    except Exception as e:
        print(f"US listings not updated, keeping the old list ({type(e).__name__})")
    held = C.DATA / "portfolio.csv"
    mine = sorted(set(pd.read_csv(held)["ticker"]) - set(load("close").columns)) if held.exists() else []
    other = list(dict.fromkeys(mine + X.FUNDS + X.picks()))
    print(f"{len(X.update(other))} of {len(other)} other holdings, funds and picked companies updated")
