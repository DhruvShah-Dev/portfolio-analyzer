"""Deep models: walk-forward (out-of-sample) and final training.
  python scripts/train_dl.py --wf [--seeds 3 --epochs 12 --steps 120]
  python scripts/train_dl.py --final
  python scripts/train_dl.py --years 2024,2025,2026   (a second process can do some years at the same time; then run --wf to join them)
Each walk-forward year is cached in data/models/dl_wf/ so an interrupted run resumes."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, models as M
from upa.dl import dataset as DS, train as TR

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wf", action="store_true"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=120); ap.add_argument("--models", default="gru,tft")
    ap.add_argument("--first-year", type=int, default=2020)
    ap.add_argument("--years", default="")
    a = ap.parse_args()
    t0 = time.time()
    panel = pd.read_parquet(C.RAW / "panel.parquet"); feats = json.load(open(C.RAW / "features.json"))
    d = DS.build(panel, feats, TR.DEV)
    panel = panel[["close"]]                                    # free memory
    print("data", tuple(d.X.shape), TR.DEV, round(time.time() - t0), "s", flush=True)
    kw = dict(names=tuple(a.models.split(",")), seeds=tuple(range(a.seeds)), epochs=a.epochs, steps=a.steps)
    if a.wf or a.years:
        idx = M._sample(panel[["close"]]).index                  # same rows as the LightGBM file, so both can train at the same time
        idx = idx[idx.get_level_values("date").year >= a.first_year]
        oos = TR.walk_forward(d, index=idx, first_year=a.first_year, cache_dir=C.MODELS / "dl_wf", only_years=[int(y) for y in a.years.split(",") if y], **kw)
        if not a.years:
            oos.to_parquet(C.MODELS / "oos_dl.parquet")
        print("walk-forward saved", oos.shape, round(time.time() - t0), "s")
    if a.final:
        lat = TR.train_final(d, out_dir=C.MODELS / "dl", **kw)
        lat.to_parquet(C.MODELS / "latest_dl.parquet")
        print("final saved", lat.shape, round(time.time() - t0), "s")
