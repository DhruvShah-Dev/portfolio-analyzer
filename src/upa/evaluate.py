"""Predicted vs actual: calibration, significance tests, and the live prediction log."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import config as C
from . import signals as S

H_LIST = (5, 21, 63)
HOLDOUT_START = pd.Timestamp("2025-12-17")      # last ~12 months, never used for tuning or model choice
TUNE_END = HOLDOUT_START - pd.tseries.offsets.BDay(66)      # 63-day outcomes of tuning rows must end before the holdout starts
LOG_FILE = C.LOG / "predictions.parquet"


# ---------------------------------------------------------------- historical joins
def join_actuals(oos: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample predictions + realised outcomes + a few state columns for signal reconstruction."""
    cols = [f"{k}_{h}" for h in H_LIST for k in ("fwd", "fwdcs", "fwdrank")] + ["fwd_vol_21", "vol_21", "log_turnover", "sma200_gap"]
    df = oos.join(panel[cols], how="left")
    df["year"] = df.index.get_level_values("date").year
    return df


def load_joined(oos_file=None) -> pd.DataFrame:
    """Out-of-sample predictions joined to outcomes, reading only the panel columns needed."""
    cols = [f"{k}_{h}" for h in H_LIST for k in ("fwd", "fwdcs", "fwdrank")] + ["fwd_vol_21", "vol_21", "log_turnover", "sma200_gap"]
    oos = pd.read_parquet(oos_file or C.MODELS / "oos_preds.parquet")
    return join_actuals(oos, pd.read_parquet(C.RAW / "panel.parquet", columns=cols))


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the BUY/HOLD/SELL rule per date (same rule as the app)."""
    d = df.copy()
    g = d.groupby(level="date")
    d["rank_score"] = 0.5 * g["score_21"].rank(pct=True) + 0.5 * g["score_63"].rank(pct=True)
    d["liquid"] = d["log_turnover"] >= S.MIN_LOG_TURNOVER
    d["signal"] = S.rule_signal(d)
    return d


# ---------------------------------------------------------------- calibration
def decile_table(df: pd.DataFrame, h: int, by_year: bool = False) -> pd.DataFrame:
    """Score decile (1 = lowest) vs realised market-relative return and hit rate."""
    d = df.dropna(subset=[f"score_{h}", f"fwdcs_{h}"]).copy()
    d["decile"] = d.groupby(level="date")[f"score_{h}"].rank(pct=True).mul(10).apply(np.ceil).clip(1, 10).astype(int)
    keys = ["year", "decile"] if by_year else ["decile"]
    out = d.groupby(keys).agg(n=(f"fwd_{h}", "size"), mean_ret=(f"fwd_{h}", "mean"), mean_rel=(f"fwdcs_{h}", "mean"),
                              hit=(f"fwdcs_{h}", lambda x: float((x > 0).mean())))
    return out.reset_index()


def band_reliability(df: pd.DataFrame, h: int, delta: float = 0.0) -> dict:
    """Do the 10/50/90% quantiles hold? Frequencies of actual outcomes below each line."""
    d = df.dropna(subset=[f"q10_{h}", f"q50_{h}", f"q90_{h}", f"fwd_{h}"])
    y = d[f"fwd_{h}"].values
    lo, md, hi = d[f"q10_{h}"].values - delta, d[f"q50_{h}"].values, d[f"q90_{h}"].values + delta
    return {"n": int(len(d)), "below_q10": float((y < lo).mean()), "below_q50": float((y < md).mean()),
            "below_q90": float((y < hi).mean()), "coverage_80": float(((y >= lo) & (y <= hi)).mean()),
            "mean_width": float((hi - lo).mean())}


def reliability_curve(df: pd.DataFrame, h: int, delta: float = 0.0) -> pd.DataFrame:
    """Nominal vs observed frequency for the three quantiles, per year."""
    rows = []
    for y, g in df.groupby("year"):
        r = band_reliability(g, h, delta)
        if r["n"]:
            rows.append({"year": int(y), **r})
    return pd.DataFrame(rows)


def pit_values(df: pd.DataFrame, h: int) -> np.ndarray:
    """Approximate probability-integral transform from three quantiles (piecewise-linear CDF, tails extended by width)."""
    d = df.dropna(subset=[f"q10_{h}", f"q50_{h}", f"q90_{h}", f"fwd_{h}"])
    y, lo, md, hi = d[f"fwd_{h}"].values, d[f"q10_{h}"].values, d[f"q50_{h}"].values, d[f"q90_{h}"].values
    w = np.maximum(hi - lo, 1e-6)
    left, right = lo - 1.5 * w, hi + 1.5 * w
    out = np.empty(len(y))
    for i, (a, b, c, e, f, v) in enumerate(zip(left, lo, md, hi, right, y)):
        out[i] = np.interp(v, [a, b, c, e, f], [0.0, .1, .5, .9, 1.0])
    return out


def pit_histogram(df: pd.DataFrame, h: int, bins: int = 10) -> pd.DataFrame:
    p = pit_values(df, h)
    cnt, edges = np.histogram(p, bins=bins, range=(0, 1))
    return pd.DataFrame({"bin": (edges[:-1] + edges[1:]) / 2, "freq": cnt / max(cnt.sum(), 1)})


def vol_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["vol_pred_21", "fwd_vol_21"])
    d = d[d["fwd_vol_21"] > 0]
    return pd.DataFrame({"pred": d["vol_pred_21"], "actual": d["fwd_vol_21"], "persist": d["vol_21"], "year": d["year"]})


def vol_summary(df: pd.DataFrame) -> dict:
    v = vol_table(df).dropna()
    lp, la, lh = np.log(v["pred"]), np.log(v["actual"]), np.log(v["persist"].clip(lower=1e-3))
    return {"mae_model": float((lp - la).abs().mean()), "mae_persist": float((lh - la).abs().mean()),
            "corr": float(np.corrcoef(lp, la)[0, 1]), "bias": float((lp - la).mean())}


def signal_check(df: pd.DataFrame, h: int = 63) -> pd.DataFrame:
    """Realised forward return after each rule signal, plus whether it beat the same-day median stock."""
    d = add_signals(df.dropna(subset=["score_21", "score_63", "q50_63", "q90_21", f"fwd_{h}", f"fwdcs_{h}"]))
    return d.groupby("signal").agg(n=(f"fwd_{h}", "size"), mean_ret=(f"fwd_{h}", "mean"), mean_rel=(f"fwdcs_{h}", "mean"),
                                   hit_vs_market=(f"fwdcs_{h}", lambda x: float((x > 0).mean()))).reset_index()


def error_by_group(df: pd.DataFrame, meta: pd.DataFrame, h: int = 21) -> dict[str, pd.DataFrame]:
    """Rank IC per sector and per liquidity bucket (market cap is not in free data; turnover is the proxy)."""
    d = df.dropna(subset=[f"score_{h}", f"fwdcs_{h}"]).reset_index()
    d = d.merge(meta[["ticker", "sector"]], on="ticker", how="left")
    d["bucket"] = pd.qcut(d["log_turnover"], 3, labels=["low liquidity", "mid", "high liquidity"])

    def ic(g):
        return stats.spearmanr(g[f"score_{h}"], g[f"fwdcs_{h}"])[0] if len(g) > 200 else np.nan
    sec = d.groupby("sector").apply(ic, include_groups=False).dropna().rename("ic").reset_index()
    buc = d.groupby("bucket", observed=True).apply(ic, include_groups=False).rename("ic").reset_index()
    return {"sector": sec.sort_values("ic"), "bucket": buc}


# ---------------------------------------------------------------- significance
def daily_ic(df: pd.DataFrame, pred: str, tgt: str) -> pd.Series:
    out = {}
    for d, g in df.dropna(subset=[pred, tgt]).groupby(level="date"):
        if len(g) > 30:
            out[d] = stats.spearmanr(g[pred], g[tgt])[0]
    return pd.Series(out).sort_index()


def newey_west_t(x: pd.Series, lags: int) -> tuple[float, float]:
    """Mean and HAC t-stat of a series (IC series overlap when horizon > sampling step)."""
    x = x.dropna()
    if len(x) < 10:
        return np.nan, np.nan
    r = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    return float(r.params[0]), float(r.tvalues[0])


def ic_stats(df: pd.DataFrame, h: int, pred: str | None = None) -> dict:
    pred = pred or f"score_{h}"
    ic = daily_ic(df, pred, f"fwdcs_{h}")
    m, t = newey_west_t(ic, lags=int(np.ceil(h / 5)) + 1)
    return {"ic": m, "t_nw": t, "icir": float(ic.mean() / ic.std()) if ic.std() else np.nan, "pct_pos": float((ic > 0).mean()), "n_days": int(len(ic))}


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM test on a loss differential series (one entry per date). H0: equal accuracy. Negative stat => A better."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return np.nan, np.nan
    r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": max(h - 1, 1)})
    return float(r.tvalues[0]), float(r.pvalues[0])


def pinball_by_date(df: pd.DataFrame, h: int, cols: tuple[str, str, str] | None = None) -> pd.Series:
    cols = cols or (f"q10_{h}", f"q50_{h}", f"q90_{h}")
    d = df.dropna(subset=[*cols, f"fwd_{h}"])
    y = d[f"fwd_{h}"]
    loss = 0
    for q, c in zip((0.1, 0.5, 0.9), cols):
        e = y - d[c]
        loss = loss + np.maximum(q * e, (q - 1) * e)
    return (loss / 3).groupby(level="date").mean()


def dm_vs_naive(df: pd.DataFrame, h: int, train_quantiles: dict[float, float]) -> tuple[float, float]:
    """Model quantiles vs unconditional (training-sample) quantiles, pinball loss, DM across dates."""
    d = df.dropna(subset=[f"q10_{h}", f"q50_{h}", f"q90_{h}", f"fwd_{h}"])
    y = d[f"fwd_{h}"]
    naive = 0
    for q in (0.1, 0.5, 0.9):
        e = y - train_quantiles[q]
        naive = naive + np.maximum(q * e, (q - 1) * e)
    nv = (naive / 3).groupby(level="date").mean()
    md = pinball_by_date(df, h)
    j = pd.concat([md, nv], axis=1, keys=["m", "n"]).dropna()
    return diebold_mariano(j["m"].values, j["n"].values, h=int(np.ceil(h / 5)) + 1)


def sharpe_stat(r: pd.Series, periods: int = 252) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(periods)) if r.std() else np.nan


def deflated_sharpe(r: pd.Series, n_trials: int, periods: int = 252) -> float:
    """Probability the true Sharpe > 0 after selecting the best of n_trials strategies (Bailey & Lopez de Prado)."""
    r = r.dropna()
    n = len(r)
    if n < 30 or r.std() == 0:
        return np.nan
    sr = r.mean() / r.std()                                   # per-period
    skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
    emc = 0.5772156649
    z = stats.norm.ppf
    sr0 = np.sqrt(1.0 / n) * ((1 - emc) * z(1 - 1 / max(n_trials, 2)) + emc * z(1 - 1 / (max(n_trials, 2) * np.e)))
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-9))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / denom))


def summary_table(df: pd.DataFrame, delta: dict | None = None) -> pd.DataFrame:
    """One row per horizon: the headline predicted-vs-actual numbers."""
    rows = []
    for h in H_LIST:
        ics = ic_stats(df, h)
        br = band_reliability(df, h, (delta or {}).get(str(h), 0.0))
        d = df.dropna(subset=[f"q50_{h}", f"fwd_{h}"])
        rows.append({"horizon": f"{h}d", "IC": ics["ic"], "IC t-stat": ics["t_nw"], "IC>0 days": ics["pct_pos"],
                     "80% band hit": br["coverage_80"], "up/down correct": float(((d[f"q50_{h}"] > 0) == (d[f"fwd_{h}"] > 0)).mean()),
                     "always-up": float(max((d[f"fwd_{h}"] > 0).mean(), 1 - (d[f"fwd_{h}"] > 0).mean())), "n": br["n"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- live prediction log
LOG_COLS = ["asof", "ticker", "model_version", "close", "signal"] + [f"{k}_{h}" for h in H_LIST for k in ("score", "q10", "q50", "q90")] + ["vol_pred_21"]
OUT_COLS = [f"act_{h}" for h in H_LIST] + [f"actrel_{h}" for h in H_LIST] + ["act_vol_21", "scored_at"]


def log_predictions(latest: pd.DataFrame, signals: pd.DataFrame, version: str) -> int:
    """Append today's predictions. Idempotent per (asof, ticker, version). Extra columns on `signals` (stop, target...) are kept."""
    C.LOG.mkdir(parents=True, exist_ok=True)
    s = signals.copy()
    d = latest.copy()
    for c in s.columns.difference(d.columns):
        if c in ("signal", "stop", "target", "size_pct", "p_success", "hold_days", "action"):
            d[c] = s[c]
    d = d.reset_index().rename(columns={d.index.name or "index": "ticker"})
    d["model_version"] = version
    d["asof"] = pd.to_datetime(d["asof"])
    keep = [c for c in d.columns if c in LOG_COLS or c in ("stop", "target", "size_pct", "p_success", "hold_days", "action")]
    d = d[keep]
    if LOG_FILE.exists():
        old = pd.read_parquet(LOG_FILE)
        key = set(zip(old["asof"], old["ticker"], old["model_version"]))
        d = d[[k not in key for k in zip(d["asof"], d["ticker"], d["model_version"])]]
        out = pd.concat([old, d], ignore_index=True)
    else:
        out = d
    out.to_parquet(LOG_FILE)
    return int(len(d))


def score_log(close: pd.DataFrame) -> tuple[int, int]:
    """Fill realised outcomes for every logged row whose horizon has elapsed. Returns (rows_scored_now, rows_total)."""
    if not LOG_FILE.exists():
        return 0, 0
    log = pd.read_parquet(LOG_FILE)
    for c in OUT_COLS:
        if c not in log.columns:
            log[c] = np.nan if c != "scored_at" else pd.NaT
    idx = close.index
    pos = idx.searchsorted(pd.to_datetime(log["asof"]))
    ok_day = (pos < len(idx)) & (idx[np.minimum(pos, len(idx) - 1)] == pd.to_datetime(log["asof"]).values)
    arr = close.values
    col = {t: i for i, t in enumerate(close.columns)}
    cj = log["ticker"].map(col)
    valid = ok_day & cj.notna().values
    n_new = 0
    for h in H_LIST:
        need = valid & log[f"act_{h}"].isna().values & (pos + h < len(idx))
        if need.any():
            r, c = pos[need], cj[need].astype(int).values
            log.loc[need, f"act_{h}"] = arr[r + h, c] / arr[r, c] - 1
            n_new += int(need.sum())
    for h in H_LIST:                                         # market-relative = minus same-day cross-sectional median
        m = log[f"act_{h}"].notna() & log[f"actrel_{h}"].isna()
        if m.any():
            med = log.loc[log[f"act_{h}"].notna()].groupby("asof")[f"act_{h}"].transform("median")
            log.loc[m, f"actrel_{h}"] = log.loc[m, f"act_{h}"] - med[m]
    lr = np.log(close).diff().values
    need = valid & log["act_vol_21"].isna().values & (pos + 21 < len(idx))
    if need.any():
        for i in np.where(need)[0]:
            r, c = pos[i], int(cj.iloc[i])
            w = lr[r + 1:r + 22, c]
            if np.isfinite(w).sum() >= 15:
                log.iloc[i, log.columns.get_loc("act_vol_21")] = np.nanstd(w, ddof=1) * np.sqrt(252)
    if n_new:
        log.loc[log[[f"act_{h}" for h in H_LIST]].notna().any(axis=1), "scored_at"] = pd.Timestamp.now().normalize()
    log.to_parquet(LOG_FILE)
    return n_new, int(len(log))


def live_summary(h: int = 21) -> dict | None:
    """Predicted vs actual for the matured live predictions only."""
    if not LOG_FILE.exists():
        return None
    log = pd.read_parquet(LOG_FILE)
    if f"act_{h}" not in log.columns:
        return None
    log = log[log["model_version"] == log["model_version"].max()]       # only the current model; older versions stay in the file
    d = log.dropna(subset=[f"act_{h}", f"q50_{h}"])
    if len(d) < 30:
        return {"n": int(len(d)), "pending": int(len(log)), "h": h}
    ic = d.groupby("asof").apply(lambda g: stats.spearmanr(g[f"score_{h}"], g[f"actrel_{h}"])[0] if len(g) > 30 else np.nan, include_groups=False).dropna()
    return {"n": int(len(d)), "pending": int(len(log) - len(d)), "h": h, "ic": float(ic.mean()) if len(ic) else np.nan,
            "days": int(len(ic)), "band": float(((d[f"act_{h}"] >= d[f"q10_{h}"]) & (d[f"act_{h}"] <= d[f"q90_{h}"])).mean()),
            "dir": float(((d[f"q50_{h}"] > 0) == (d[f"act_{h}"] > 0)).mean())}
