"""Fresh predictions for the newest day from the saved models. No training. Run build_panel.py first."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, models as M, safeio

if __name__ == "__main__":
    panel, feats = M.load_panel()
    saved = safeio.load(C.MODELS / "models.joblib")
    if saved["feats"] != feats:
        sys.exit("The features changed since training. Run train.py and train_dl.py --final.")
    m = json.load(open(C.MODELS / "metrics.json"))
    latest = M.predict_latest(panel, feats, saved["models"], m["conformal_delta"])
    latest.to_parquet(C.MODELS / "latest.parquet")
    m["asof"] = str(latest["asof"].iloc[0].date())
    json.dump(m, open(C.MODELS / "metrics.json", "w"), indent=1, default=float)
    if list((C.MODELS / "dl").glob("*.pt")):
        from upa.dl import dataset as DS, train as TR
        days = panel.index.get_level_values("date").unique().sort_values()[-700:]          # enough history for every rolling input
        d = DS.build(panel[panel.index.get_level_values("date") >= days[0]], feats, TR.DEV)
        TR.predict_latest(d, C.MODELS / "dl").to_parquet(C.MODELS / "latest_dl.parquet")
        why = TR.explain(d, TR.load_models(d, C.MODELS / "dl"))
        why.join(panel.xs(days[-1], level="date")[TR.FACTS]).assign(asof=days[-1]).to_parquet(C.MODELS / "why.parquet")
    print("predictions as of", m["asof"], len(latest), "stocks")
