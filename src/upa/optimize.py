"""Portfolio optimisation: min-variance, max-Sharpe, risk parity, HRP, frontier, rebalance trades."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from . import costs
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


# ------------------------------------------------------------------ the Optimize page: limits, step size, whole-share plan
def _cap(w: pd.Series, limits: pd.Series) -> pd.Series:
    """Cut weights to their limits and hand the excess to the stocks that still have room."""
    w = np.minimum(w / w.sum(), limits)
    for _ in range(len(w) + 1):
        short, room = 1 - w.sum(), limits - w
        if short < 1e-9 or room.sum() < 1e-12:
            break
        base = (w if w[room > 1e-12].sum() > 1e-12 else room).where(room > 1e-12, 0)
        w = np.minimum(w + short * base / base.sum(), limits)
    return w


def target_weights(goal: str, mu: pd.Series, cov: pd.DataFrame, limits: pd.Series, invest: float = 1.0, rf: float = RISK_FREE, floors: pd.Series | None = None) -> pd.Series:
    """Best mix for goal 'return', 'calm' or 'balanced'. No stock goes over its limit. When the limits add up to less than
    `invest`, every stock sits at its limit and the rest is left out (it stays cash).
    floors: the least each stock may have (a winner that must not be sold); a floor above the limit wins."""
    lim = limits.reindex(cov.index).fillna(0).clip(lower=0).astype(float)
    low = pd.Series(0.0, index=cov.index) if floors is None else floors.reindex(cov.index).fillna(0).clip(lower=0).astype(float)
    lim = np.maximum(lim, low)
    if lim.sum() <= invest + 1e-9:
        return lim
    if invest < 1e-9:                                  # all the money is in things we do not trade
        return low
    base = low.values / invest
    free = 1 - base.sum()                              # only the money above the floors is up for choosing
    if free < 1e-9:
        return low
    cap = ((lim - low) / invest / free).clip(upper=1)
    m, c, x0 = mu.reindex(cov.index).fillna(0).values, cov.values, (cap / cap.sum()).values

    def solve(obj):
        res = minimize(lambda x: obj(base + free * x), x0, method="SLSQP", bounds=[(0, u) for u in cap], constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 500, "ftol": 1e-10})
        return _cap(pd.Series(np.clip(res.x if np.isfinite(res.x).all() else x0, 0, None), index=cov.index), cap)

    calm = lambda w: (w @ c @ w) * 100
    if goal == "calm":
        w = solve(calm)
    elif goal == "balanced":
        w = (risk_parity(cov) - base).clip(lower=0)
        w = _cap(w if w.sum() > 1e-12 else cap, cap)
    elif goal == "return":
        for floor in (rf, 0.0):                        # if nothing beats a deposit, "return above a deposit per unit of risk" would reward the wildest stocks
            w = solve(lambda x: -(x @ m - floor) / np.sqrt(x @ c @ x))
            if (base + free * w.values) @ m - floor > 1e-9:
                break
        else:
            w = solve(calm)
    else:
        raise ValueError(f"unknown goal {goal!r}")
    big = w.where(w * free > 0.005, 0)                 # drop crumbs
    return low + _cap(big if big.sum() > 0 else w, cap) * free * invest


def step_towards(cur: pd.Series, target: pd.Series, step: float, cash: float = 0.0) -> pd.Series:
    """Go part of the way: `step` of every sale, and buys paid for by those sales plus `cash` (a weight, always usable in full)."""
    gap = target - cur
    sell, buy = (-gap).clip(lower=0) * step, gap.clip(lower=0)
    scale = min(1.0, (sell.sum() + cash) / buy.sum()) if buy.sum() > 1e-12 else 0.0
    return cur - sell + buy * scale


def spend(money: float, cur: pd.Series, target: pd.Series, limits: pd.Series, first: list, new: list, price: pd.Series, min_trade: float = 50.0) -> pd.Series:
    """Dollars to buy of each stock. `first` (yours, marked BUY, best first) are filled to their limit, then the stocks in `new` (best first), then whatever
    else the target wants more of. cur, target and limits are in dollars. Uses fewer stocks when the money is small, so every buy is worth its charges."""
    out = pd.Series(0.0, index=cur.index)
    room = (limits - cur).clip(lower=0)
    lot = np.ceil(min_trade / price) * price * 1.001                             # the smallest buy: whole shares worth at least min_trade
    for t in first:
        give = min(money, room[t])
        if give >= lot[t]:
            out[t] = give
            money -= give
    for names, most in (([t for t in new if target[t] > cur[t]], room), ([t for t in cur.index if t not in first and t not in new and target[t] > cur[t]], target - cur)):
        names = [t for t in names if most[t] >= lot[t]]
        while names and money > 0:
            cap = most[names] / money
            part = cap if cap.sum() <= 1 else _cap((target - cur)[names], cap)
            short = [t for t in names if part[t] * money < lot[t]]
            if not short:
                out[names] = part * money
                money -= float(out[names].sum())
                break
            names.remove(short[-1])                                              # the weakest one that would get too little
    return out


def action_plan(stocks: pd.DataFrame, want: pd.Series, total: float, cash: float = 0.0, limits: pd.Series | None = None, min_trade: float = 50.0,
                exits: dict | None = None) -> tuple[pd.DataFrame, float]:
    """Whole-share plan. stocks: index ticker, columns qty, price, avg. want: weights of `total` (holdings + cash).
    Returns (one row per stock, cash left). action is SELL, BUY, HOLD or SKIP (a new stock that could not be bought); note is '', 'small' or 'pricey'.
    exits: stock -> the least it must be worth to be sold off. A sale under min_trade is raised to it, and if less than that would be left, all of it is sold.
    Buys are rounded down and charges are paid out of the same money, so cash never goes below zero."""
    d = stocks.copy()
    d["trade"], d["note"], d["charges"] = 0.0, "", 0.0
    gap = want.reindex(d.index).fillna(0) * total - d["qty"] * d["price"]
    for t in d.index[gap < 0]:
        q, p = d.at[t, "qty"], d.at[t, "price"]
        n = q if want.get(t, 0) <= 1e-9 else min(q, float(round(-gap[t] / p)))
        if t in (exits or {}) and q * p >= exits[t]:
            n = min(q, max(n, float(np.ceil(min_trade / p))))
            if (q - n) * p < min_trade:
                n = q
        elif n * p < min_trade:
            d.at[t, "note"] = "small" if -gap[t] > 1 else ""
            continue
        if n <= 0:
            continue
        d.at[t, "trade"], d.at[t, "charges"] = -n, costs.trade_cost(n * p, "SELL", n)
    money = cash - float((d["trade"] * d["price"]).sum()) - float(d["charges"].sum())
    rate = costs.trade_cost(1.0, "BUY")
    buys = gap[gap > 1].sort_values(ascending=False)
    share = min(1.0, max(money, 0) / (buys.sum() * (1 + rate))) if len(buys) else 0.0
    for t in buys.index:
        p = d.at[t, "price"]
        n = float(np.floor(buys[t] * share / p + 1e-9))
        if n * p < min_trade:
            d.at[t, "note"] = "pricey" if n == 0 and buys[t] * share >= min_trade else "small"
        else:
            d.at[t, "trade"] = n
            money -= n * p * (1 + rate)
    for t in buys.index:                                # rounding leaves change: use it for one more share where that still fits the plan
        p = d.at[t, "price"]
        fits = limits is None or (d.at[t, "qty"] + d.at[t, "trade"] + 1) * p <= limits.get(t, 1.0) * total + 1e-6
        if fits and d.at[t, "note"] != "small" and p >= min_trade * (d.at[t, "trade"] == 0) and buys[t] - d.at[t, "trade"] * p > p * .5 and money >= p * (1 + rate):
            d.at[t, "trade"] += 1
            d.at[t, "note"] = ""
            money -= p * (1 + rate)
    bought = d["trade"] > 0
    d.loc[bought, "charges"] = [costs.trade_cost(v, "BUY") for v in d.loc[bought, "trade"] * d.loc[bought, "price"]]
    d["action"] = np.where(d["trade"] < 0, "SELL", np.where(bought, "BUY", np.where(d["qty"] > 0, "HOLD", "SKIP")))
    d["value"], d["qty_after"] = d["trade"].abs() * d["price"], d["qty"] + d["trade"]
    d["locked"] = np.where(d["trade"] < 0, -d["trade"] * (d["price"] - d["avg"]), 0.0)
    return d, max(money, 0.0)
