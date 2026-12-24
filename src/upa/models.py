"""Walk-forward training/evaluation and final models (LightGBM panel across S&P 500)."""
from __future__ import annotations

import json
import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from . import config as C, safeio

warnings.filterwarnings("ignore")
H_LIST = (5, 21, 63)
QUANTS = (0.1, 0.5, 0.9)
STEP = 5          # sample every 5th trading day
SEED = 7
N_JOBS = max(1, (os.cpu_count() or 4) - 4)      # leave room for the rest of the machine

BASE = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=300,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
            random_state=SEED, n_jobs=N_JOBS, verbose=-1)


def load_panel() -> tuple[pd.DataFrame, list[str]]:
    panel = pd.read_parquet(C.RAW / "panel.parquet")
    feats = json.load(open(C.RAW / "features.json"))
    return panel, feats


MARKET_FEATS = ("vix", "vix_chg_5", "usd_ret_21", "crude_ret_21", "tnx_chg_21", "dow")


def qfeats(feats: list[str]) -> list[str]:
    """Quantile (absolute return) models use stock-specific features only. With ~10y of data the market-level
    features let trees memorise date effects: tested out of sample, they scored WORSE than unconditional quantiles."""
    return [f for f in feats if not (f.startswith("mkt_") or f in MARKET_FEATS)]


def _sample(panel: pd.DataFrame, step: int = STEP) -> pd.DataFrame:
    dates = panel.index.get_level_values("date").unique().sort_values()
    keep = set(dates[::step])
    return panel[panel.index.get_level_values("date").isin(keep)]


def _fit(kind: str, X, y, q: float | None = None):
    if kind == "q":
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, **BASE)
    else:
        m = lgb.LGBMRegressor(objective="regression", **BASE)
    return m.fit(X, y)


def pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def daily_ic(df: pd.DataFrame, pred: str, tgt: str) -> pd.Series:
    out = {}
    for d, g in df.groupby(level="date"):
        if len(g) > 30:
            out[d] = spearmanr(g[pred], g[tgt])[0]
    return pd.Series(out)


def decile_spread(df: pd.DataFrame, pred: str, tgt: str) -> float:
    def f(g):
        if len(g) < 50:
            return np.nan
        r = g[pred].rank(pct=True)
        return g.loc[r >= 0.9, tgt].mean() - g.loc[r <= 0.1, tgt].mean()
    return float(df.groupby(level="date").apply(f).mean())


def walk_forward(panel: pd.DataFrame, feats: list[str], first_test_year: int = 2020, verbose=True):
    """Expanding-window, purged (gap = horizon). Returns (metrics, oos_predictions)."""
    s = _sample(panel)
    dates = s.index.get_level_values("date")
    years = sorted(set(dates.year[dates.year >= first_test_year]))
    metrics: dict = {"folds": []}
    oos = []
    for y in years:
        te_start, te_end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        te = s[(dates >= te_start) & (dates <= te_end)]
        row = {"year": int(y), "n_test": int(len(te))}
        preds = pd.DataFrame(index=te.index)
        qf = qfeats(feats)
        for h in H_LIST:
            cutoff = te_start - pd.tseries.offsets.BDay(h + 2)    # purge + embargo
            tr = s[dates < cutoff].dropna(subset=[f"fwdrank_{h}", f"fwd_{h}"])
            tre = te.dropna(subset=[f"fwdrank_{h}", f"fwd_{h}"])
            # rank model
            m = _fit("r", tr[feats], tr[f"fwdrank_{h}"])
            preds[f"score_{h}"] = m.predict(te[feats])             # every row, so recent dates without an outcome yet still get picks
            ev = tre[[f"fwdcs_{h}", f"fwd_{h}"]].copy()
            ev["score"] = preds.loc[tre.index, f"score_{h}"]
            ic = daily_ic(ev, "score", f"fwdcs_{h}")
            row[f"ic_{h}"] = float(ic.mean())
            row[f"icir_{h}"] = float(ic.mean() / ic.std()) if ic.std() else np.nan
            row[f"spread_{h}"] = decile_spread(ev, "score", f"fwdcs_{h}")
            # quantile models
            qp = {}
            for q in QUANTS:
                mq = _fit("q", tr[qf], tr[f"fwd_{h}"], q)
                preds[f"q{int(q*100)}_{h}"] = mq.predict(te[qf])
                qp[q] = preds.loc[tre.index, f"q{int(q*100)}_{h}"].values
            yv = tre[f"fwd_{h}"].values
            row[f"cov80_{h}"] = float(np.mean((yv >= qp[0.1]) & (yv <= qp[0.9])))
            naive = {q: tr[f"fwd_{h}"].quantile(q) for q in QUANTS}
            row[f"pinball_gain_{h}"] = float(1 - np.mean([pinball(yv, qp[q], q) / pinball(yv, naive[q], q) for q in QUANTS]))
            up = (yv > 0)
            row[f"dir_acc_{h}"] = float(np.mean((qp[0.5] > 0) == up))
            row[f"dir_acc_naive_{h}"] = float(max(up.mean(), 1 - up.mean()))
            try:
                row[f"auc_{h}"] = float(roc_auc_score(up, qp[0.5]))
            except ValueError:
                row[f"auc_{h}"] = np.nan
        # volatility model (21d forward realised vol)
        cutoff = te_start - pd.tseries.offsets.BDay(25)
        trv = s[dates < cutoff].dropna(subset=["fwd_vol_21"])
        trv = trv[trv["fwd_vol_21"] > 0]
        tev = te.dropna(subset=["fwd_vol_21"])
        tev = tev[tev["fwd_vol_21"] > 0]
        mv = _fit("v", trv[feats], np.log(trv["fwd_vol_21"]))
        preds["vol_pred_21"] = np.exp(mv.predict(te[feats]))
        pv = preds.loc[tev.index, "vol_pred_21"].values
        a = tev["fwd_vol_21"].values
        row["vol_mae_model"] = float(np.mean(np.abs(np.log(pv) - np.log(a))))
        row["vol_mae_persist21"] = float(np.nanmean(np.abs(np.log(tev["vol_21"].clip(lower=1e-3)) - np.log(a))))
        row["vol_mae_persist63"] = float(np.nanmean(np.abs(np.log(tev["vol_63"].clip(lower=1e-3)) - np.log(a))))
        metrics["folds"].append(row)
        oos.append(preds)
        if verbose:
            print(y, {k: round(v, 3) for k, v in row.items() if k in ("ic_21", "ic_63", "cov80_21", "vol_mae_model", "vol_mae_persist21")}, flush=True)
    oos = pd.concat(oos)
    f = pd.DataFrame(metrics["folds"])
    metrics["summary"] = f.drop(columns=["year", "n_test"]).mean().to_dict()
    # conformal widening so the 10-90 band covers 80% out of sample
    delta = {}
    joined = oos.join(s[[f"fwd_{h}" for h in H_LIST]])
    for h in H_LIST:
        d = joined.dropna(subset=[f"q10_{h}", f"q90_{h}", f"fwd_{h}"])
        score = np.maximum(d[f"q10_{h}"] - d[f"fwd_{h}"], d[f"fwd_{h}"] - d[f"q90_{h}"])
        delta[h] = float(np.quantile(score, 0.8))
    metrics["conformal_delta"] = delta
    return metrics, oos


def train_final(panel: pd.DataFrame, feats: list[str]) -> dict:
    s = _sample(panel, step=3)
    C.MODELS.mkdir(parents=True, exist_ok=True)
    models = {}
    for h in H_LIST:
        tr = s.dropna(subset=[f"fwdrank_{h}", f"fwd_{h}"])
        models[f"rank_{h}"] = _fit("r", tr[feats], tr[f"fwdrank_{h}"])
        for q in QUANTS:
            models[f"q{int(q*100)}_{h}"] = _fit("q", tr[qfeats(feats)], tr[f"fwd_{h}"], q)
    trv = s.dropna(subset=["fwd_vol_21"])
    trv = trv[trv["fwd_vol_21"] > 0]
    models["vol_21"] = _fit("v", trv[feats], np.log(trv["fwd_vol_21"]))
    safeio.dump({"models": models, "feats": feats}, C.MODELS / "models.joblib", compress=3)
    return models


def predict_latest(panel: pd.DataFrame, feats: list[str], models: dict, delta: dict) -> pd.DataFrame:
    last = panel.index.get_level_values("date").max()
    x = panel.xs(last, level="date")
    x = x[x["close"].notna()]
    out = pd.DataFrame(index=x.index)
    out["close"] = x["close"]
    out["asof"] = last
    for h in H_LIST:
        out[f"score_{h}"] = models[f"rank_{h}"].predict(x[feats])
        lo, md, hi = (models[f"q{p}_{h}"].predict(x[qfeats(feats)]) for p in (10, 50, 90))
        lo, hi = np.minimum(lo, md), np.maximum(hi, md)
        out[f"q10_{h}"], out[f"q50_{h}"], out[f"q90_{h}"] = lo - delta[str(h) if str(h) in delta else h], md, hi + delta[str(h) if str(h) in delta else h]
    out["vol_pred_21"] = np.exp(models["vol_21"].predict(x[feats]))
    for k in ("vol_21", "vol_63", "ret_21", "ret_63", "rsi_14", "sma50_gap", "sma200_gap", "dist_52w_high", "log_turnover", "beta_126"):
        out[k] = x[k]
    return out


def feature_importance(models: dict, feats: list[str]) -> pd.Series:
    imp = models["rank_21"].booster_.feature_importance("gain")
    return pd.Series(imp / imp.sum(), index=feats).sort_values(ascending=False)
