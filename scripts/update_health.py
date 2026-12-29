"""Company health (profit, sales, debt, cash) for every stock with a signal and everything you hold. Refreshed weekly."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, extra as X, health as H
from upa.universe import load_universe

if __name__ == "__main__":
    held = C.DATA / "portfolio.csv"
    mine = pd.read_csv(held)["ticker"].tolist() if held.exists() else []
    print(H.update([t for t in mine + load_universe()["ticker"].tolist() + X.picks() if not X.info().get(t, {}).get("fund")], force="--force" in sys.argv))
