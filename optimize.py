"""Mean-variance optimization (long-only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def _stats(returns: pd.DataFrame):
    return returns.mean().values * TRADING_DAYS, returns.cov().values * TRADING_DAYS


def _perf(w, mu, cov, rf):
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return ret, vol, (ret - rf) / vol if vol else np.nan


def _solve(objective, n, max_weight=1.0):
    max_weight = max(max_weight, 1 / n)  # cap must allow weights to sum to 1
    res = minimize(
        objective,
        x0=np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )
    return res.x


def min_variance(returns: pd.DataFrame, max_weight: float = 1.0) -> np.ndarray:
    _, cov = _stats(returns)
    return _solve(lambda w: w @ cov @ w, len(cov), max_weight)


def max_sharpe(returns: pd.DataFrame, rf: float = 0.04, max_weight: float = 1.0) -> np.ndarray:
    mu, cov = _stats(returns)
    return _solve(lambda w: -_perf(w, mu, cov, rf)[2], len(mu), max_weight)


def random_portfolios(returns: pd.DataFrame, n: int = 5000, rf: float = 0.04,
                      seed: int = 0) -> pd.DataFrame:
    """Random long-only portfolios for plotting an efficient-frontier cloud."""
    mu, cov = _stats(returns)
    rng = np.random.default_rng(seed)
    rows = []
    for w in rng.dirichlet(np.ones(len(mu)), size=n):
        r, v, s = _perf(w, mu, cov, rf)
        rows.append((r, v, s))
    return pd.DataFrame(rows, columns=["Return", "Volatility", "Sharpe"])


def point(returns: pd.DataFrame, w, rf: float = 0.04):
    mu, cov = _stats(returns)
    return _perf(np.asarray(w, dtype=float), mu, cov, rf)
