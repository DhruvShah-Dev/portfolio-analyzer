"""Fill in what actually happened for logged predictions whose horizon has passed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from upa import data as D, evaluate as E

if __name__ == "__main__":
    new, total = E.score_log(D.load("close"))
    print(f"scored {new} outcomes; log has {total} rows")
    for h in E.H_LIST:
        print(h, E.live_summary(h))
