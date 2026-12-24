"""Portfolio optimisation: min-variance, max-Sharpe, risk parity, HRP, frontier, rebalance trades."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from .config import RISK_FREE, TRADING_DAYS


def estimate(returns: pd.DataFrame, mu_override: pd.Series | None = None, mu_shrink: float = 0.5):
    """Annualised (mu, cov). Cov: Ledoit-Wolf. mu: historical mean shrunk toward the cross-sectional mean."""
    r = returns.dropna(how="all").fillna(0)
    cov = pd.DataFrame(LedoitWolf().fit(r.values).covariance_ * TRADING_DAYS, index=r.columns, columns=r.columns)
    if mu_override is not None:
        mu = mu_override.reindex(r.columns).fillna(0)
    else:
        hist = r.mean() * TRADING_DAYS
        mu = mu_shrink * hist + (1 - mu_shrink) * hist.mean()
    return mu, cov


def _solve(obj, n, max_w, min_w=0.0):
    x0 = np.full(n, 1 / n)
    res = minimize(obj, x0, method="SLSQP", bounds=[(min_w, max_w)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(cov: pd.DataFrame, max_w: float = 0.2) -> pd.Series:
    max_w = max(max_w, 1 / len(cov))
    w = _solve(lambda w: w @ cov.values @ w, len(cov), max_w)
    return pd.Series(w, index=cov.index)


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, max_w: float = 0.2, rf: float = RISK_FREE) -> pd.Series:
    max_w = max(max_w, 1 / len(cov))
    m, c = mu.values, cov.values
    w = _solve(lambda w: -(w @ m - rf) / np.sqrt(w @ c @ w), len(cov), max_w)
    return pd.Series(w, index=cov.index)


def risk_parity(cov: pd.DataFrame) -> pd.Series:
    c = cov.values
    n = len(c)

    def obj(w):
        rc = w * (c @ w)
        return ((rc[:, None] - rc[None, :]) ** 2).sum()

    w = _solve(obj, n, 1.0, 1e-4)
    return pd.Series(w, index=cov.index)


def hrp(returns: pd.DataFrame) -> pd.Series:
    """Hierarchical Risk Parity (Lopez de Prado)."""
    r = returns.fillna(0)
    cov, corr = r.cov().values, r.corr().fillna(0).values
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), "single"))
    w = pd.Series(1.0, index=order)

    def cluster_var(items):
        sub = cov[np.ix_(items, items)]
        iv = 1 / np.diag(sub)
        iv /= iv.sum()
        return iv @ sub @ iv

    clusters = [list(order)]
    while clusters:
        clusters = [c[i:j] for c in clusters if len(c) > 1
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for k in range(0, len(clusters), 2):
            a, b = clusters[k], clusters[k + 1]
            va, vb = cluster_var(a), cluster_var(b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
    out = pd.Series(w.values, index=returns.columns[w.index])
    return out / out.sum()


def frontier(mu: pd.Series, cov: pd.DataFrame, max_w: float = 0.2, points: int = 25) -> pd.DataFrame:
    n = len(mu)
    max_w = max(max_w, 1 / n)
    m, c = mu.values, cov.values
    lo = (min_variance(cov, max_w).values @ m)
    hi = min(m.max(), np.sort(m)[::-1][: max(int(np.ceil(1 / max_w)), 1)].mean())
    rows = []
    for tgt in np.linspace(lo, hi, points):
        res = minimize(lambda w: w @ c @ w, np.full(n, 1 / n), method="SLSQP", bounds=[(0, max_w)] * n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1},
                                    {"type": "ineq", "fun": lambda w, t=tgt: w @ m - t}],
                       options={"maxiter": 300})
        if res.success:
            rows.append({"ret": float(res.x @ m), "vol": float(np.sqrt(res.x @ c @ res.x))})
    return pd.DataFrame(rows)


def rebalance_trades(current: pd.DataFrame, target_w: pd.Series, prices: pd.Series,
                     new_cash: float = 0.0, min_trade_value: float = 50.0) -> pd.DataFrame:
    """current: ticker, qty. Returns whole-share BUY/SELL list to reach target weights."""
    total = float((current.set_index("ticker")["qty"] * prices.reindex(current["ticker"]).values).sum()) + new_cash
    cur_q = current.set_index("ticker")["qty"].reindex(target_w.index.union(current["ticker"])).fillna(0)
    px = prices.reindex(cur_q.index)
    tgt_q = (target_w.reindex(cur_q.index).fillna(0) * total / px).round()
    d = (tgt_q - cur_q)
    out = pd.DataFrame({"ticker": cur_q.index, "current_qty": cur_q.values, "target_qty": tgt_q.values,
                        "trade_qty": d.values, "price": px.values})
    out["trade_value"] = out["trade_qty"] * out["price"]
    out["action"] = np.where(out["trade_qty"] > 0, "BUY", np.where(out["trade_qty"] < 0, "SELL", "HOLD"))
    out.loc[out["trade_value"].abs() < min_trade_value, ["action"]] = "HOLD"
    return out[out["action"] != "HOLD"].sort_values("trade_value").reset_index(drop=True)
