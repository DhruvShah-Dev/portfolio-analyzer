"""Tail-risk metrics, Monte Carlo projections and historical stress tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

import metrics as m
from data import load_raw_prices

SCENARIOS = {
    "2008 financial crisis": ("2008-09-02", "2009-03-09"),
    "2018 Q4 sell-off": ("2018-10-01", "2018-12-24"),
    "2020 COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
}


def var_cvar(r: pd.Series, level: float = 0.95) -> dict:
    """Historical 1-day Value-at-Risk and Expected Shortfall (as positive losses)."""
    q = np.quantile(r, 1 - level)
    return {"VaR": float(-q), "CVaR": float(-r[r <= q].mean())}


def monte_carlo(r: pd.Series, horizon: int = 252, n: int = 2000, block: int = 5,
                seed: int = 0) -> dict:
    """Block-bootstrap `n` future paths of `horizon` days from historical returns."""
    rng = np.random.default_rng(seed)
    x = r.values
    nb = int(np.ceil(horizon / block))
    starts = rng.integers(0, len(x) - block, size=(n, nb))
    paths = np.concatenate([x[starts + k][..., None] for k in range(block)], axis=2)
    paths = paths.reshape(n, nb * block)[:, :horizon]
    growth = np.cumprod(1 + paths, axis=1)
    pct = pd.DataFrame({f"p{q}": np.percentile(growth, q, axis=0) for q in (5, 25, 50, 75, 95)})
    end = growth[:, -1]
    return {"percentiles": pct, "end": end, "prob_loss": float((end < 1).mean()),
            "median": float(np.median(end) - 1),
            "worst5": float(np.percentile(end, 5) - 1)}


def stress_test(tickers, weights, scenarios=SCENARIOS) -> pd.DataFrame:
    """Replay each historical window; holdings with no data then are dropped
    and the rest renormalized (the coverage column says how much was usable)."""
    w = pd.Series(np.asarray(weights, float), index=[t.upper() for t in tickers])
    start = min(pd.Timestamp(a) for a, _ in scenarios.values()) - pd.Timedelta(days=7)
    px = load_raw_prices(list(w.index) + ["SPY"], start.date())
    rows = []
    for name, (a, b) in scenarios.items():
        win = px.loc[a:b]
        if len(win) < 5:
            rows.append({"Scenario": name, "Coverage": 0.0}); continue
        ok = [t for t in w.index if t in win and win[t].notna().all()]
        cov = float(w[ok].sum()) if ok else 0.0
        row = {"Scenario": name, "Coverage": cov}
        if cov >= 0.2:
            ww = w[ok] / w[ok].sum()
            r = m.daily_returns(win[ok]).values @ ww.values
            cum = np.cumprod(1 + r)
            row["Portfolio"] = cum[-1] - 1
            row["Max drawdown"] = float((cum / np.maximum.accumulate(cum) - 1).min())
        if "SPY" in win and win["SPY"].notna().all():
            row["SPY"] = float(win["SPY"].iloc[-1] / win["SPY"].iloc[0] - 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Scenario")
