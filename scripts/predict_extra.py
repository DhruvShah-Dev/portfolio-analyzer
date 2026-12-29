"""Signals for the picked companies outside the S&P 500 (pick_stocks.py), from the same saved models. Nothing is trained on them:
they were chosen because they trade a lot today, which would teach the models the future. They are ranked together with the S&P 500,
but only their own rows are saved, so the S&P 500 signals and the prediction log stay as they are."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, data as D, extra as X, features as F, models as M, safeio
from make_plan import make

DAYS = 1300                                          # enough history for every feature; much faster than all ten years

if __name__ == "__main__":
    out, picks = C.MODELS / "latest_extra.parquet", X.picks()
    dl_dir = C.MODELS / "dl"
    if not picks or not list(dl_dir.glob("*.pt")):
        out.unlink(missing_ok=True)
        sys.exit(print("no signals outside the S&P 500: run pick_stocks.py and train the deep models first"))
    wide = [X.add_to(D.load(f), f).tail(DAYS) for f in ("close", "high", "low", "volume", "open")]
    keep = [t for t in wide[0] if t in set(D.load("close").columns) | set(picks)]
    panel, feats = F.panel_from(*(w[keep] for w in wide))
    saved = safeio.load(C.MODELS / "models.joblib")
    if saved["feats"] != feats:
        sys.exit("The features changed since training. Run train.py and train_dl.py --final.")
    latest = M.predict_latest(panel, feats, saved["models"], json.load(open(C.MODELS / "metrics.json"))["conformal_delta"])
    from upa.dl import dataset as DS, train as TR
    dates = panel.index.get_level_values("date")
    d = DS.build(panel[dates >= dates.unique().sort_values()[-700]], feats, TR.DEV)
    dl = TR.predict_latest(d, dl_dir)
    final, rank, _ = make(latest, dl, panel.xs(dates.max(), level="date"), wide[0][keep])
    final = final[final.index.isin(picks) & final.index.isin(dl.index)].assign(rank_score=rank)
    final.to_parquet(out)
    why = TR.explain(d, TR.load_models(d, dl_dir)).join(panel.xs(dates.max(), level="date")[TR.FACTS]).assign(asof=dates.max())
    f = C.MODELS / "why.parquet"
    why = why[why.index.isin(final.index)]
    old = pd.read_parquet(f) if f.exists() else why.iloc[:0]
    pd.concat([old[~old.index.isin(why.index)], why]).to_parquet(f)
    print(f"{len(final)} of {len(picks)} companies outside the S&P 500:", final["plan_signal"].value_counts().to_dict())
