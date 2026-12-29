"""Prices from before 2016 for every stock and fund we have, downloaded once each. Part of daily.py, which then only asks for new ones."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from upa import data as D, extra as X, history as HI

if __name__ == "__main__":
    c = X.add_to(D.load("close"))
    HI.mark_young(c.apply(lambda s: s.first_valid_index()))
    n = HI.update(c.columns)
    have = sum(1 for v in HI.done().values() if v)
    print(f"old prices: {n} added, {have} of {c.shape[1]} stocks and funds go back before 2016")
