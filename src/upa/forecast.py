"""Volatility (EWMA/GARCH), regime detection, and Monte Carlo portfolio forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from .config import TRADING_DAYS

TD = TRADING_DAYS


def ewma_vol(r: pd.Series, lam: float = 0.94) -> float:
    r = r.dropna().tail(500)
    v = r.var()
    for x in r.values:
        v = lam * v + (1 - lam) * x * x
    return float(np.sqrt(v * TD))


def garch_forecast(r: pd.Series, horizon: int = 21) -> dict:
    """GJR-GARCH(1,1,1) with Student-t. Returns annualised vol path summary. Falls back to EWMA."""
    r = r.dropna().tail(1500) * 100
    try:
        res = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off", show_warning=False)
        f = res.forecast(horizon=horizon, reindex=False).variance.values[-1]
        path = np.sqrt(f) / 100
        return {"vol_1d": float(path[0]), "vol_h_ann": float(np.sqrt(f.mean()) / 100 * np.sqrt(TD)),
                "path": path, "nu": float(res.params.get("nu", np.nan)), "model": "GJR-GARCH-t"}
    except Exception:
        v = ewma_vol(r / 100)
        return {"vol_1d": v / np.sqrt(TD), "vol_h_ann": v, "path": np.full(horizon, v / np.sqrt(TD)),
                "nu": np.nan, "model": "EWMA"}


def regime(spy_ret: pd.Series) -> dict:
    """2-state Markov switching on SPY returns: calm vs turbulent. Returns current probabilities."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    r = spy_ret.dropna().tail(1500) * 100
    try:
        m = MarkovRegression(r, k_regimes=2, switching_variance=True).fit(disp=False)
        sig = np.sqrt([m.params[f"sigma2[{i}]"] for i in range(2)])
        mu = [m.params[f"const[{i}]"] for i in range(2)]
        hi = int(np.argmax(sig))
        p_hi = float(m.smoothed_marginal_probabilities[hi].iloc[-1])
        return {"p_turbulent": p_hi, "vol_calm": float(sig[1 - hi] * np.sqrt(TD) / 100),
                "vol_turbulent": float(sig[hi] * np.sqrt(TD) / 100),
                "label": "Turbulent" if p_hi > 0.5 else "Calm",
                "series": m.smoothed_marginal_probabilities[hi]}
    except Exception:
        return {"p_turbulent": np.nan, "label": "n/a", "series": None}


def simulate(weights: pd.Series, returns: pd.DataFrame, horizon: int = 63, n: int = 10000,
             mu_ann: pd.Series | None = None, vol_ann: pd.Series | None = None,
             df_t: float = 5.0, seed: int = 11) -> np.ndarray:
    """Monte Carlo of portfolio cumulative return paths (n x horizon).
    Correlation from history (Ledoit-Wolf-free: shrunk sample), fat tails via multivariate Student-t,
    per-stock vol from forecasts if given, drift from `mu_ann` (default: small shrunk drift)."""
    rng = np.random.default_rng(seed)
    cols = list(weights.index)
    r = returns[cols].dropna(how="all").fillna(0).tail(756)
    corr = r.corr().values
    corr = 0.9 * corr + 0.1 * np.eye(len(cols))          # shrink
    vol_d = (vol_ann.reindex(cols).values if vol_ann is not None else r.std().values * np.sqrt(TD)) / np.sqrt(TD)
    mu_d = (mu_ann.reindex(cols).fillna(0).values if mu_ann is not None else np.full(len(cols), 0.10)) / TD
    L = np.linalg.cholesky(corr + 1e-9 * np.eye(len(cols)))
    z = rng.standard_normal((n, horizon, len(cols))) @ L.T
    g = rng.chisquare(df_t, size=(n, horizon, 1)) / df_t
    t = z / np.sqrt(g) * np.sqrt((df_t - 2) / df_t)       # unit-variance Student-t
    sim = mu_d + t * vol_d
    port = np.log1p(np.clip(sim, -0.99, None)) @ weights.values
    return np.expm1(np.cumsum(port, axis=1))


def fan(paths: np.ndarray, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> pd.DataFrame:
    return pd.DataFrame(np.quantile(paths, qs, axis=0).T, columns=[f"p{int(q*100)}" for q in qs])


def sim_stats(paths: np.ndarray, target: float | None = None) -> dict:
    final = paths[:, -1]
    q5 = np.quantile(final, 0.05)
    out = {"median": float(np.median(final)), "p5": float(q5), "p95": float(np.quantile(final, .95)),
           "prob_loss": float((final < 0).mean()), "var95": float(-q5), "cvar95": float(-final[final <= q5].mean()),
           "worst_dd_median": float(np.median((1 + paths).__truediv__(np.maximum.accumulate(1 + paths, axis=1)).min(axis=1) - 1))}
    if target is not None:
        out["prob_target"] = float((final >= target).mean())
    return out


def stress(weights: pd.Series, betas: pd.Series, spy_shock: float) -> float:
    """Portfolio move for a given SPY move using stock betas."""
    return float((weights * betas.reindex(weights.index).fillna(1.0)).sum() * spy_shock)


def historical_replay(weights: pd.Series, close: pd.DataFrame, start: str, end: str) -> float:
    c = close.reindex(columns=weights.index).loc[start:end].ffill().bfill()
    w = weights[c.notna().all()]
    if len(c) < 2 or w.empty:
        return float("nan")
    w = w / w.sum()
    return float(((c.iloc[-1] / c.iloc[0] - 1)[w.index] * w).sum())


def model_view(sig: pd.DataFrame, returns: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(yearly drift, yearly volatility) per stock for simulate(): the model's 3-month median, halved to stay careful."""
    vol = sig["vol_pred_21"].fillna(sig["vol_63"]).fillna(returns.tail(756).std() * np.sqrt(TD))
    return (sig["q50_63"] * TD / 63 * 0.5).fillna(0.08), vol


def model_mu(sig: pd.DataFrame, shrink: float = 0.5) -> pd.Series:
    """Annual expected return from the model's 63d median: median -> mean (+sigma^2/2), shrunk toward zero."""
    vol = sig["vol_pred_21"].fillna(sig["vol_63"])
    mean_63 = sig["q50_63"] + 0.5 * vol ** 2 * 63 / TD
    return (mean_63 * TD / 63 * shrink).fillna(0.08)
