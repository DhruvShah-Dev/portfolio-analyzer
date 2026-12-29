import numpy as np
import pandas as pd
import pytest

from upa.lab import backtest as bt
from upa.lab import metrics as m


def make_prices(n=800, k=6, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    r = rng.normal(0.0004, 0.01, (n, k)) * np.linspace(0.6, 1.6, k)
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx,
                        columns=[f"S{i}" for i in range(k)])


@pytest.mark.parametrize("method", bt.METHODS)
def test_weights_valid(method):
    hist = m.daily_returns(make_prices())
    w = bt.target_weights(method, hist)
    assert np.isclose(w.sum(), 1, atol=1e-6) and (w >= -1e-9).all()


def test_cap_respected():
    w = bt.cap_weights(np.array([.7, .1, .1, .05, .05]), 0.3)
    assert np.isclose(w.sum(), 1) and w.max() <= 0.3 + 1e-9


def test_equal_weight_no_lookahead():
    """Changing FUTURE prices must not change earlier strategy returns."""
    p = make_prices()
    r1, _ = bt.run_strategy(p, "Min variance", "Quarterly")
    p2 = p.copy()
    p2.iloc[-100:] *= np.linspace(1, 3, 100)[:, None]
    r2, _ = bt.run_strategy(p2, "Min variance", "Quarterly")
    cut = r1.index[-101]
    assert np.allclose(r1.loc[:cut], r2.loc[:cut])


def test_costs_reduce_return():
    p = make_prices()
    free, _ = bt.run_strategy(p, "Equal weight", "Monthly", cost_bps=0)
    costly, _ = bt.run_strategy(p, "Equal weight", "Monthly", cost_bps=50)
    assert m.cumulative(costly).iloc[-1] < m.cumulative(free).iloc[-1]


def test_never_rebalance_matches_buy_and_hold():
    p = make_prices(k=3)
    r, _ = bt.run_strategy(p, "Equal weight", "Never", lookback=252)
    start = 252
    held = p.iloc[start + 1:] / p.iloc[start]            # growth of 1 per asset
    expected = held.mean(axis=1).iloc[-1] - 1
    assert np.isclose(m.cumulative(r).iloc[-1] - 1, expected, atol=1e-9)


def test_schedule_switches_on_date():
    p = make_prices(k=2)
    d = p.index[300]
    sched = [(p.index[260], pd.Series({"S0": 1.0})), (d, pd.Series({"S1": 1.0}))]
    r, _ = bt.run_schedule(p, sched)
    rets = m.daily_returns(p)
    assert np.isclose(r.loc[p.index[270]], rets.loc[p.index[270], "S0"])
    assert np.isclose(r.loc[p.index[320]], rets.loc[p.index[320], "S1"])


def test_schedule_drops_missing_tickers():
    p = make_prices(k=2)
    r, _ = bt.run_schedule(p, [(p.index[260], pd.Series({"S0": .5, "NOPE": .5}))])
    assert np.isfinite(r).all()


def test_grid_skips_infeasible_caps():
    p = make_prices(k=5)
    res = bt.run_grid({"U": p}, ["Equal weight"], ["Quarterly"], [0.10, 1.0], [0])
    assert list(res["Cap"]) == [1.0]            # 10% cap is impossible with 5 stocks
