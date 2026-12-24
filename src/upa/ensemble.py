"""Compare LightGBM vs deep models out of sample, and blend them. Weights are chosen on the tuning period only;
the frozen holdout (last ~12 months) is reported but never used to pick anything."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import evaluate as E

H = E.H_LIST
STD_COLS = [f"{k}_{h}" for h in H for k in ("score", "q10", "q50", "q90")] + ["vol_pred_21"]


def split_models(lgbm: pd.DataFrame, dl: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{'lgbm': .., 'gru': .., 'tft': ..} each with the standard column names, on a shared index."""
    out = {"lgbm": lgbm[STD_COLS]}
    for name in sorted({c.split("_")[0] for c in dl.columns if c.split("_")[0] in ("gru", "tft")}):
        out[name] = dl[[f"{name}_{c}" for c in STD_COLS]].rename(columns=lambda c: c[len(name) + 1:])
    idx = out["lgbm"].index
    for k in out:
        idx = idx.intersection(out[k].dropna(how="all").index)
    return {k: v.loc[idx] for k, v in out.items()}


def combine(models: dict[str, pd.DataFrame], w_score: dict, w_q: dict, w_vol: dict) -> pd.DataFrame:
    """Scores: weighted per-date rank average. Quantiles: weighted average (sorted so q10<=q50<=q90). Vol: weighted geometric mean."""
    idx = next(iter(models.values())).index
    out = pd.DataFrame(index=idx)
    for h in H:
        s = 0
        for m, w in w_score.items():
            if w:
                s = s + w * models[m][f"score_{h}"].groupby(level="date").rank(pct=True)
        out[f"score_{h}"] = s
        qs = {q: sum(w * models[m][f"q{q}_{h}"] for m, w in w_q.items() if w) for q in (10, 50, 90)}
        stack = np.sort(np.column_stack([qs[10], qs[50], qs[90]]), axis=1)
        out[f"q10_{h}"], out[f"q50_{h}"], out[f"q90_{h}"] = stack[:, 0], stack[:, 1], stack[:, 2]
    out["vol_pred_21"] = np.exp(sum(w * np.log(models[m]["vol_pred_21"]) for m, w in w_vol.items() if w))
    return out


def _grid(names: list[str], step: float = 0.25):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=len(names)):
        if sum(c) == n:
            yield {k: v / n for k, v in zip(names, c)}


def _mean_ic(df: pd.DataFrame, hs=(21, 63)) -> float:
    return float(np.mean([E.daily_ic(df, f"score_{h}", f"fwdcs_{h}").mean() for h in hs]))


def _pinball(df: pd.DataFrame, hs=H) -> float:
    return float(np.mean([E.pinball_by_date(df, h).mean() for h in hs]))


def _vol_mae(df: pd.DataFrame) -> float:
    d = df.dropna(subset=["vol_pred_21", "fwd_vol_21"])
    d = d[d["fwd_vol_21"] > 0]
    return float((np.log(d["vol_pred_21"]) - np.log(d["fwd_vol_21"])).abs().mean())


def choose_weights(models: dict[str, pd.DataFrame], actual: pd.DataFrame, tune_end: pd.Timestamp, step: float = 0.25) -> dict:
    """Grid search on dates <= tune_end. Each component (score, quantile, vol) gets its own weights.
    A component moves away from pure LightGBM only if the gain on the tuning period is clearly positive."""
    names = list(models)
    dates = actual.index.get_level_values("date")
    tune = dates <= tune_end
    res = {}
    for comp, fn, better in (("score", _mean_ic, 1), ("q", _pinball, -1), ("vol", _vol_mae, -1)):
        best_w, best_v = {"lgbm": 1.0}, None
        scored = []
        for w in _grid(names, step):
            kw = {"w_score": w if comp == "score" else {"lgbm": 1.0}, "w_q": w if comp == "q" else {"lgbm": 1.0},
                  "w_vol": w if comp == "vol" else {"lgbm": 1.0}}
            c = combine({k: v[tune] for k, v in models.items()}, **kw)
            v = fn(c.join(actual[tune][[x for x in actual.columns if x not in c.columns]]))
            scored.append((w, v))
            if np.isclose(w.get("lgbm", 0), 1.0):
                base = v
        best_w, best_v = max(scored, key=lambda x: better * x[1])
        gain = better * (best_v - base)
        thresh = {"score": 0.002, "q": 0.0, "vol": 0.0}[comp]
        res[comp] = {"weights": best_w if gain > thresh else {"lgbm": 1.0}, "lgbm_tune": base, "best_tune": best_v, "gain": gain}
    return res


def compare_table(models: dict[str, pd.DataFrame], blend: pd.DataFrame, actual: pd.DataFrame, tune_end: pd.Timestamp) -> pd.DataFrame:
    """One row per (model, period): IC / ICIR / pinball / 80% coverage / vol MAE, plus DM p-value vs LightGBM (pinball)."""
    rows = []
    allm = {**models, "blend": blend}
    dates = actual.index.get_level_values("date")
    periods = {"2020–2025 (tuning)": dates <= tune_end, "2023+ (recent)": dates >= pd.Timestamp("2023-01-01"),
               "last 12 months (holdout)": dates >= E.HOLDOUT_START}
    for pname, msk in periods.items():
        for mname, m in allm.items():
            df = m.loc[actual.index[msk].intersection(m.index)].join(actual[[c for c in actual.columns if c not in m.columns]])
            r = {"period": pname, "model": mname}
            for h in (5, 21, 63):
                ic = E.daily_ic(df, f"score_{h}", f"fwdcs_{h}")
                r[f"IC {h}d"] = ic.mean()
                r[f"ICIR {h}d"] = ic.mean() / ic.std() if ic.std() else np.nan
            r["pinball"] = _pinball(df)
            r["80% band"] = float(np.mean([E.band_reliability(df, h)["coverage_80"] for h in H]))
            r["vol MAE"] = _vol_mae(df)
            if mname != "lgbm":
                base = models["lgbm"].loc[df.index].join(actual[[c for c in actual.columns if c not in models["lgbm"].columns]])
                ps = []
                for h in H:
                    a, b = E.pinball_by_date(df, h), E.pinball_by_date(base, h)
                    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
                    ps.append(E.diebold_mariano(j["a"].values, j["b"].values, h=int(np.ceil(h / 5)) + 1)[1])
                r["DM p vs lgbm"] = float(np.nanmean(ps))
            rows.append(r)
    return pd.DataFrame(rows)
