"""LightGBM: walk-forward evaluation, then final models and today's predictions. Builds the features itself."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from upa import config as C, features as F, models as M

if __name__ == "__main__":
    t = time.time()
    C.MODELS.mkdir(parents=True, exist_ok=True)
    panel, feats = F.build_panel()
    panel.to_parquet(C.RAW / "panel.parquet"); json.dump(feats, open(C.RAW / "features.json", "w"))
    print("panel", panel.shape, round(time.time() - t), "s", flush=True)
    metrics, oos = M.walk_forward(panel, feats)
    oos.to_parquet(C.MODELS / "oos_preds.parquet")
    models = M.train_final(panel, feats)
    latest = M.predict_latest(panel, feats, models, metrics["conformal_delta"])
    latest.to_parquet(C.MODELS / "latest.parquet")
    metrics["feature_importance"] = M.feature_importance(models, feats).head(15).to_dict()
    metrics["trained_at"] = time.strftime("%Y-%m-%d %H:%M")
    metrics["asof"] = str(latest["asof"].iloc[0].date())
    json.dump(metrics, open(C.MODELS / "metrics.json", "w"), indent=1, default=float)
    print("done", round(time.time() - t), "s")
