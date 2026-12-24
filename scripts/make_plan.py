"""Build today's trade plan: blend LightGBM + deep models (weights from compare_models.py), meta-model probabilities,
entry zone / stop / target / size, regime scaling. Writes data/models/latest_final.parquet used by the app."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from upa import config as C, data as D, ensemble as EN, evaluate as E, safeio, timing as T

if __name__ == "__main__":
    latest = pd.read_parquet(C.MODELS / "latest.parquet")
    asof = pd.Timestamp(latest["asof"].iloc[0])
    cmp_f, dl_f = C.MODELS / "model_compare.json", C.MODELS / "latest_dl.parquet"
    cmp = json.load(open(cmp_f)) if cmp_f.exists() else None
    out = latest.copy()
    widened = json.load(open(C.MODELS / "metrics.json"))["conformal_delta"]
    if cmp and dl_f.exists():
        dl = pd.read_parquet(dl_f)
        # q10/q90 in latest.parquet are already widened; undo with the LightGBM delta so blending is on raw quantiles
        m = json.load(open(C.MODELS / "metrics.json"))["conformal_delta"]
        raw = latest.copy()
        for h in EN.H:
            raw[f"q10_{h}"] += m[str(h)]; raw[f"q90_{h}"] -= m[str(h)]
        lg = raw[EN.STD_COLS]
        lg.index = pd.MultiIndex.from_product([[asof], lg.index], names=["date", "ticker"])
        dl.index = pd.MultiIndex.from_product([[asof], dl.index], names=["date", "ticker"])
        models = EN.split_models(lg.reindex(dl.index.intersection(lg.index)), dl.reindex(dl.index.intersection(lg.index)))
        w = cmp["weights"]
        bl = EN.combine(models, w["score"], w["q"], w["vol"]).droplevel("date")
        delta = widened = cmp.get("conformal_delta_blend", m)
        for h in EN.H:
            out.loc[bl.index, f"score_{h}"] = bl[f"score_{h}"]
            out.loc[bl.index, f"q10_{h}"] = bl[f"q10_{h}"] - delta[str(h)]
            out.loc[bl.index, f"q50_{h}"] = bl[f"q50_{h}"]
            out.loc[bl.index, f"q90_{h}"] = bl[f"q90_{h}"] + delta[str(h)]
        out.loc[bl.index, "vol_pred_21"] = bl["vol_pred_21"]
        print("blended with weights", w)
    # state columns for the meta model
    panel = pd.read_parquet(C.RAW / "panel.parquet", columns=list(dict.fromkeys([c for c in T.META_FEATS if c not in out.columns and c not in ("rank_score", "w21", "w63")] + ["atr_pct", "vol_surge"])))
    last = panel.xs(panel.index.get_level_values("date").max(), level="date")
    st = out.join(last[[c for c in last.columns if c not in out.columns]], how="left")
    st["rank_score"] = 0.5 * st["score_21"].rank(pct=True) + 0.5 * st["score_63"].rank(pct=True)
    st["w21"], st["w63"] = (st[f"q90_{h}"] - st[f"q10_{h}"] - 2 * widened[str(h)] for h in (21, 63))      # the meta-model learned on ranges before widening
    st["liquid"] = st["log_turnover"] >= T.MIN_LOG_TURNOVER
    meta = safeio.load(C.MODELS / "meta.joblib")
    probs = T._probs(meta["model"], st)
    mk = D.load_market()
    cl = D.load("close")
    spy, vix = mk["SPY"].reindex(cl.index).ffill(), mk["VIX"].reindex(cl.index).ffill()
    dist = float((spy / spy.rolling(200, min_periods=150).mean() - 1).iloc[-1])
    vp = float(T.vix_percentile(vix).iloc[-1])
    mult = T.regime_mult(dist, vp)
    plan = T.trade_plan(st, probs, T.ewma_daily_vol(cl).iloc[-1], meta["threshold"], mult)
    plan["plan_signal"] = T.decide(plan, meta["threshold"])
    cols = ["plan_signal", "p_success", "p_dn", "p_to", "edge", "stop", "target", "entry_low", "entry_high", "size_pct", "hold_days", "style", "stop_pct", "target_pct"]
    final = out.join(plan[cols])
    final["regime_mult"], final["regime_market_gap"], final["regime_vix_pct"] = mult, dist, vp
    final.to_parquet(C.MODELS / "latest_final.parquet")
    print(f"as of {asof.date()}  regime x{mult} (SPY vs 200d {dist:+.1%}, VIX pct {vp:.0%})  threshold {meta['threshold']:.3f}")
    print(plan["plan_signal"].value_counts().to_dict())
