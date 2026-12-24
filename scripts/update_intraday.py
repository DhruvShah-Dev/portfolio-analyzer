"""Download hourly (2y) and 15-minute (60d) bars for the 50 most liquid S&P 500 stocks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from upa.strategies import intraday_data as ID

if __name__ == "__main__":
    print(ID.update())
