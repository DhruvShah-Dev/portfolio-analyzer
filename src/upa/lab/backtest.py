"""Walk-forward backtest engine.

Every strategy sees only data *before* each rebalance date (no look-ahead),
pays optional transaction costs on turnover, and lets weights drift between
rebalances. Used by the Strategy Lab page for the strategy grid and the
hedge-fund "clone" backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from . import metrics as m
from . import optimize as opt

METHODS = ["Equal weight", "Inverse volatility", "HRP", "Momentum (top third)",
           "Min variance", "Max Sharpe"]
OPTIMIZER_METHODS = {"Min variance", "Max Sharpe"}
REBALANCES = {"Monthly": "M", "Quarterly": "Q", "Yearly": "Y", "Never": None}


# --------------------------------------------------------------- weighting
def cap_weights(w: np.ndarray, cap: float) -> np.ndarray:
    """Clip weights at `cap` and redistribute the excess pro-rata (iterative)."""
    w = np.asarray(w, float)
    n = len(w)
    cap = max(cap, 1 / n)
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        room = ~over
        if not room.any() or w[room].sum() <= 0:
            break
        w[room] += excess * w[room] / w[room].sum()
    return w / w.sum()


def _cluster_var(cov: np.ndarray, idx) -> float:
    sub = cov[np.ix_(idx, idx)]
    ivp = 1 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(hist: pd.DataFrame) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado)."""
    n = hist.shape[1]
    if n == 1:
        return np.array([1.0])
    cov, corr = hist.cov().values, hist.corr().values
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[i:j] for c in clusters
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for k in range(0, len(clusters), 2):
            c0, c1 = clusters[k], clusters[k + 1]
            v0, v1 = _cluster_var(cov, c0), _cluster_var(cov, c1)
            a = 1 - v0 / (v0 + v1)
            w[c0] *= a
            w[c1] *= 1 - a
    return w.sort_index().values


def target_weights(method: str, hist: pd.DataFrame, rf: float = 0.04,
                   max_weight: float = 1.0) -> np.ndarray:
    """Weights for `method` using only the history in `hist` (daily returns)."""
    n = hist.shape[1]
    if method == "Equal weight":
        w = np.full(n, 1 / n)
    elif method == "Inverse volatility":
        w = 1 / hist.std().replace(0, np.nan).fillna(hist.std().max()).values
        w = w / w.sum()
    elif method == "HRP":
        w = hrp_weights(hist)
    elif method == "Momentum (top third)":
        # 12-1 style: total return over the window, skipping the latest month
        skip = 21 if len(hist) > 60 else 0
        score = (1 + hist.iloc[:len(hist) - skip]).prod() - 1
        k = max(1, n // 3)
        w = np.zeros(n)
        w[np.argsort(-score.values)[:k]] = 1 / k
    elif method == "Min variance":
        return opt.min_variance(hist, max_weight)
    elif method == "Max Sharpe":
        return opt.max_sharpe(hist, rf, max_weight)
    else:
        raise ValueError(f"Unknown method: {method}")
    return cap_weights(w, max_weight) if max_weight < 1 else w


# ------------------------------------------------------------------ engine
def rebalance_indices(index: pd.DatetimeIndex, start: int, freq: str | None) -> list[int]:
    """Integer positions to rebalance on: `start`, then first day of each period."""
    idx = [start]
    if freq is None:
        return idx
    per = index.to_period(freq)
    changes = np.flatnonzero(per[1:] != per[:-1]) + 1
    return idx + [int(i) for i in changes if i > start]


def simulate(returns: pd.DataFrame, rebal_idx: list[int], weight_fn,
             cost_bps: float = 0.0) -> tuple[pd.Series, float]:
    """Run a rebalanced portfolio. `weight_fn(i)` -> weights using data < i.

    Returns (daily portfolio returns from the first rebalance, annual turnover).
    """
    vals = returns.values
    n = len(vals)
    out = np.zeros(n)
    prev_w, turnover = None, 0.0
    bounds = list(rebal_idx) + [n]
    for a, b in zip(bounds[:-1], bounds[1:]):
        w = np.asarray(weight_fn(a), float)
        grown = np.cumprod(1 + vals[a:b], axis=0) * w
        val = grown.sum(axis=1)
        seg = val / np.concatenate([[1.0], val[:-1]]) - 1
        traded = np.abs(w - (prev_w if prev_w is not None else 0)).sum()
        seg[0] -= traded * cost_bps / 1e4
        turnover += traded
        out[a:b] = seg
        prev_w = grown[-1] / grown[-1].sum()
    res = pd.Series(out[rebal_idx[0]:], index=returns.index[rebal_idx[0]:])
    years = max(len(res) / m.TRADING_DAYS, 1e-9)
    return res, turnover / years


def run_strategy(prices: pd.DataFrame, method: str, rebalance: str = "Quarterly",
                 lookback: int = 252, cost_bps: float = 0.0, max_weight: float = 1.0,
                 rf: float = 0.04) -> tuple[pd.Series, float]:
    """Walk-forward backtest of one weighting method on `prices`."""
    rets = m.daily_returns(prices)
    if len(rets) <= lookback + 20:
        raise ValueError("Not enough history for the chosen lookback.")
    idx = rebalance_indices(rets.index, lookback, REBALANCES[rebalance])

    def fn(i):
        return target_weights(method, rets.iloc[max(0, i - lookback):i], rf, max_weight)

    return simulate(rets, idx, fn, cost_bps)


def run_schedule(prices: pd.DataFrame, schedule: list[tuple[pd.Timestamp, pd.Series]],
                 cost_bps: float = 0.0) -> tuple[pd.Series, float]:
    """Backtest an explicit weight schedule [(effective_date, weights by ticker)].

    Each entry is applied on the first trading day on/after its date. Tickers
    with no price data are dropped and the remaining weights renormalized.
    """
    rets = m.daily_returns(prices)
    sched = sorted(schedule, key=lambda s: s[0])
    pos, kept = [], []
    for d, w in sched:
        i = int(rets.index.searchsorted(pd.Timestamp(d)))
        if i >= len(rets) - 1:
            continue
        if pos and i == pos[-1]:           # two entries same day: keep the later
            kept[-1] = w
            continue
        pos.append(i)
        kept.append(w)
    if not pos:
        raise ValueError("No schedule entries fall inside the price history.")

    def fn(k):
        w = kept[pos.index(k)].reindex(rets.columns).fillna(0.0).values.astype(float)
        if w.sum() <= 0:
            raise ValueError("None of the scheduled tickers have price data.")
        return w / w.sum()

    return simulate(rets, pos, fn, cost_bps)


def stats_row(r: pd.Series, bench: pd.Series | None, rf: float, turnover: float = np.nan) -> dict:
    b = bench.reindex(r.index).dropna() if bench is not None else None
    return {"Return": m.cumulative(r).iloc[-1] - 1, "CAGR": m.cagr(r),
            "Volatility": m.ann_vol(r), "Sharpe": m.sharpe(r, rf),
            "Max drawdown": m.max_drawdown(r), "Turnover/yr": turnover,
            "Beta": m.beta(r.loc[b.index], b) if b is not None and len(b) > 30 else np.nan}


# -------------------------------------------------------------------- grid
def run_grid(universes: dict[str, pd.DataFrame], methods, rebalances, caps, costs,
             rf: float = 0.04, lookback: int = 252, bench: pd.Series | None = None,
             progress=None, max_optimizer_assets: int = 60) -> pd.DataFrame:
    """Evaluate every universe x method x rebalance x cap x cost combination."""
    combos = [(u, me, rb, cp, co) for u in universes for me in methods
              for rb in rebalances for cp in caps for co in costs]
    rows = []
    for k, (u, me, rb, cp, co) in enumerate(combos):
        if progress:
            progress(k / len(combos), f"{u} | {me} | {rb} | cap {cp:.0%} | {co} bps")
        px = universes[u]
        if cp < 1 / px.shape[1] - 1e-9:
            continue                                  # cap infeasible: weights cannot sum to 1
        if me in OPTIMIZER_METHODS and px.shape[1] > max_optimizer_assets:
            continue                                  # too slow / meaningless
        try:
            r, to = run_strategy(px, me, rb, lookback, co, cp, rf)
        except Exception:
            continue
        rows.append({"Universe": u, "Method": me, "Rebalance": rb, "Cap": cp,
                     "Cost (bps)": co, "Assets": px.shape[1],
                     **stats_row(r, bench, rf, to)})
    if progress:
        progress(1.0, "done")
    return pd.DataFrame(rows)
