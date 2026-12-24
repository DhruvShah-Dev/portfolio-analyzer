"""Append today's predictions to data/log/predictions.parquet (run after train.py / update_data.py)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, evaluate as E, signals as S

if __name__ == "__main__":
    final = C.MODELS / "latest_final.parquet"           # blend + trade plan when built (make_plan.py), else LightGBM only
    latest = pd.read_parquet(final if final.exists() else C.MODELS / "latest.parquet")
    sig = S.build_signals(latest)
    version = json.load(open(C.MODELS / "metrics.json")).get("trained_at", "unknown") + ("+dl" if final.exists() else "")
    n = E.log_predictions(latest, sig, version)
    print(f"logged {n} new rows (as of {latest['asof'].iloc[0].date()}, model {version})")
