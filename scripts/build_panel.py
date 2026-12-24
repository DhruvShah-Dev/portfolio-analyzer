"""Build the feature panel (one row per stock and day) that every model trains on."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from upa import config as C, features as F

if __name__ == "__main__":
    t = time.time()
    panel, feats = F.build_panel()
    panel.to_parquet(C.RAW / "panel.parquet"); json.dump(feats, open(C.RAW / "features.json", "w"))
    print("panel", panel.shape, len(feats), "features", round(time.time() - t), "s")
