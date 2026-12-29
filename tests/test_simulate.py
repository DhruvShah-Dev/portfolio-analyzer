"""Simulator: hand-worked cases, money always adds up, no peeking at future prices."""
import json

import numpy as np
import pandas as pd
import pytest

from upa import config as C
from upa import simulate as S
from upa.simulate import Rule

HAS_DATA = (C.RAW / "close.parquet").exists()


@pytest.fixture
def free(monkeypatch):
    """No charges or slippage, so results can be worked out by hand."""
    monkeypatch.setattr(S, "BUY_RATE", 0.0)
    monkeypatch.setattr(S.costs, "trade_cost", lambda v, s, *a: 0.0)
    monkeypatch.setattr(S, "SLIPPAGE", 0.0)


def mk(paths: dict, locked=(), novol=()):
    """Open equals close on each day (so fills are easy to read). `locked` / `novol` are day numbers."""
    n = max(len(v) for v in paths.values())
    ix = pd.bdate_range("2024-01-01", periods=n)
    c = pd.DataFrame({k: pd.Series(v, dtype=float).reindex(range(n)).values for k, v in paths.items()}, index=ix)
    h, l, v = c * 1.001, c * 0.999, c * 0 + 1000
    for d in locked:
        h.iloc[d] = l.iloc[d] = c.iloc[d]
    for d in novol:
        v.iloc[d] = 0
    return S.Prices(c.copy(), h, l, c, v)


def pad(x, n=30):
    return list(x) + [x[-1]] * (n - len(x))


def run(p, rules, amount=10_000, pct=50, **k):
    ix = p.close.index
    return S.run_rules(p, list(p.close.columns), amount, ix[0], ix[-1], rules, pct, **k)


def money_adds_up(r):
    assert r.final == pytest.approx(r.amount + r.booked + r.paper - r.charges, abs=0.01)
    assert (r.cash >= -1e-6).all() and (r.trades["shares"] >= 0).all() and (r.trades["qty"] >= 1).all()
    assert (r.trades["qty"] == r.trades["qty"].astype(int)).all()
    later = r.trades[r.trades["why"] != "Start"]
    assert (later["date"] > later["signal"]).all()


def test_profit_steps_fill_next_day(free):
    p = mk({"A": pad([100, 100, 106, 107, 111, 112])})
    r = run(p, [Rule("sell", 25, "profit", 5), Rule("sell", 100, "profit", 10)])
    t = r.trades
    assert list(t["side"]) == ["BUY", "SELL", "SELL"] and list(t["qty"]) == [50, 12, 38]
    assert list(t["price"]) == [100, 107, 112]                       # crossed at 106 and 111, filled the next day
    assert r.booked == pytest.approx(12 * 7 + 38 * 12) and r.paper == 0
    money_adds_up(r)


def test_buy_the_dip_moves_the_average_and_rearms(free):
    p = mk({"A": pad([100, 95, 95, 95, 92, 92])})
    r = run(p, [Rule("buy", 20, "loss", 5)])
    assert list(r.trades["qty"]) == [50, 21, 21, 11]                 # 2000/95, 2000/92, then only $1,073 of cash is left
    avg = (50 * 100 + 21 * 95) / 71
    assert r.trades["avg"].iloc[1] == pytest.approx(avg) and 92 / avg - 1 < -0.05     # measured from the new average
    money_adds_up(r)


def test_rule_fires_once_until_average_changes(free):
    r = run(mk({"A": pad([100, 110, 90, 110, 90, 110])}), [Rule("sell", 10, "profit", 5)])
    assert (r.trades["side"] == "SELL").sum() == 1


def test_gap_past_two_levels_and_never_oversells(free):
    r = run(mk({"A": pad([100, 130, 130])}), [Rule("sell", 80, "profit", 5), Rule("sell", 80, "profit", 10)])
    assert list(r.trades["qty"]) == [50, 40, 10] and r.holdings.empty
    money_adds_up(r)


def test_sells_before_buys_same_day(free):
    r = run(mk({"A": pad([100, 90, 90])}), [Rule("buy", 50, "loss", 5), Rule("sell", 50, "loss", 5)])
    assert list(r.trades["side"])[:3] == ["BUY", "SELL", "BUY"]


def test_trailing_and_days(free):
    r = run(mk({"A": pad([100, 150, 134, 134])}), [Rule("sell", 100, "fall", 10)])
    assert r.trades["pnl"].iloc[-1] == pytest.approx(50 * 34)
    r = run(mk({"A": pad([100])}), [Rule("sell", 100, "days", 7)])
    s = r.trades[r.trades["side"] == "SELL"].iloc[0]
    assert (s["signal"] - r.trades["date"].iloc[0]).days == 7


def test_one_share_minimum(free):
    r = run(mk({"A": pad([4000, 4400, 4400])}), [Rule("sell", 10, "profit", 5)], amount=10_000)
    assert list(r.trades["qty"]) == [1, 1]


def test_no_cash_too_dear_and_pending(free):
    r = run(mk({"A": pad([100, 90, 90])}), [Rule("buy", 50, "loss", 5)], pct=100)
    assert r.skipped_no_cash == 1 and any("not enough cash" in n for n in r.notes)
    r = run(mk({"A": pad([50_000])}), [])
    assert r.trades.empty and r.final == 10_000 and "Too expensive" in r.notes[0]
    r = run(mk({"A": [100] * 29 + [120]}), [Rule("sell", 100, "profit", 10)])
    assert len(r.trades) == 1 and r.pending == ["SELL A (+10% profit)"] and r.paper == pytest.approx(1000)


def test_locked_and_untraded_days_wait(free):
    p = mk({"A": pad([100, 110, 115, 116, 117])}, locked=[2], novol=[3])
    r = run(p, [Rule("sell", 100, "profit", 10)])
    assert r.trades["price"].iloc[-1] == 117 and r.trades["signal"].iloc[-1] == p.close.index[1]


def test_late_listing_waits_in_cash(free):
    p = mk({"A": pad([100]), "B": [np.nan] * 10 + [50] * 20})
    r = run(p, [], pct=100)
    b = r.trades[r.trades["ticker"] == "B"].iloc[0]
    assert b["date"] == p.close.index[10] and r.final == pytest.approx(10_000) and any("listed on" in n for n in r.notes)
    money_adds_up(r)


def test_reentry(free):
    path = pad([100, 111, 111, 111, 99, 99, 99])
    sell = [Rule("sell", 100, "profit", 10)]
    assert len(run(mk({"A": path}), sell).trades) == 2
    r = run(mk({"A": path}), sell, reentry="fall", reentry_value=10)
    assert list(r.trades["why"]) == ["Start", "+10% profit", "Bought again"] and r.trades["price"].iloc[-1] == 99
    r = run(mk({"A": pad([100, 111, 111])}), sell, reentry="days", reentry_value=5)
    assert r.trades["why"].iloc[-1] == "Bought again"


def test_bad_inputs():
    p = mk({"A": pad([100])})
    ix = p.close.index
    for bad in [("sell", 0, "profit", 5), ("sell", 101, "profit", 5), ("buy", 10, "loss", 100), ("buy", 10, "loss", -5), ("x", 10, "loss", 5), ("buy", float("nan"), "loss", 5)]:
        with pytest.raises(ValueError):
            Rule(*bad)
    for tk, amt, a, b in [([], 1e4, ix[0], ix[-1]), (["A"], 0, ix[0], ix[-1]), (["A"], 1e4, ix[-1], ix[0]), (["A"], 1e4, ix[0], ix[3]), (["A", "A"], 1e4, ix[0], ix[-1]), (["ZZZ"], 1e4, ix[0], ix[-1])]:
        with pytest.raises(ValueError):
            S.run_rules(p, tk, amt, a, b, [], 50)


def test_check_rules():
    w = " ".join(S.check_rules([Rule("sell", 100, "loss", 5), Rule("buy", 10, "loss", 5), Rule("buy", 10, "loss", 8), Rule("buy", 10, "loss", 8)], 100))
    assert all(x in w for x in ("identical", "same level", "no cash", "bigger loss"))
    assert S.check_rules([Rule("sell", 50, "profit", 10)], 60) == []


def test_weights_whole_shares_and_exit(free):
    p = mk({"A": pad([100]), "B": pad([300])})
    ix = p.close.index
    w = pd.DataFrame({"A": [0.5] * 10 + [0.0] * 20, "B": [0.5] * 30}, index=ix)
    r = S.run_weights(p, w, 10_000, ix[1], ix[-1])
    assert list(r.trades["ticker"]) == ["A", "B", "A"] and list(r.trades["qty"]) == [50, 16, 50]
    assert r.trades["date"].iloc[-1] == ix[11]                       # list changed at the close of day 10, sold on day 11
    money_adds_up(r)
    r = S.run_weights(p, w * 0, 10_000, ix[1], ix[-1])
    assert r.trades.empty and r.final == 10_000


def test_saved_file(tmp_path):
    f = tmp_path / "s.json"
    spec = {"rules": [{"side": "sell", "pct": 50, "trigger": "profit", "value": 10}], "start_pct": 60, "reentry": "stay", "reentry_value": 10}
    S.write_saved({"Mine": spec, "Broken": {"rules": "x"}}, f)
    got, bad = S.load_saved(f)
    assert list(got) == ["Mine"] and not bad
    f.write_text("{oops")
    assert S.load_saved(f) == ({}, True)
    S.write_saved({"New": spec}, f)
    assert list(S.load_saved(f)[0]) == ["New"] and (tmp_path / "s.damaged1.json").read_text() == "{oops"
    f.write_text(json.dumps([1]))
    assert S.load_saved(f)[1]
    assert S.clean_name("<script>alert(1)</script>") == "scriptalert(1)script"


# ---------------------------------------------------------------- real prices
@pytest.fixture(scope="module")
def real():
    if not HAS_DATA:
        pytest.skip("no price data")
    from upa import data as D
    c = D.load("close")
    return S.Prices(*(D.load(k).reindex(index=c.index, columns=c.columns) for k in ("open", "high", "low", "close", "volume")))


def _random_plan(rng):
    rules = [Rule(str(rng.choice(["sell", "buy"])), float(rng.integers(1, 101)), str(rng.choice(list(S.TRIGGERS))), float(rng.integers(1, 60))) for _ in range(rng.integers(0, 8))]
    return rules, float(rng.integers(5, 101)), str(rng.choice(S.REENTRY)), float(rng.integers(1, 40))


def test_random_plans_always_add_up(real):
    rng = np.random.default_rng(5)
    cols = [c for c in real.close if real.close[c].notna().any()]
    for _ in range(60):
        rules, pct, re_, rv = _random_plan(rng)
        tk = list(rng.choice(cols, rng.integers(1, 6), replace=False))
        a = real.close.index[rng.integers(0, 2400)]
        if real.close.loc[a:a + pd.Timedelta(days=30), tk].isna().all().all():       # nothing listed yet: a clear error, tested above
            continue
        r = S.run_rules(real, tk, float(rng.choice([3000, 1e5, 1e7])), a, a + pd.Timedelta(days=int(rng.integers(60, 1500))), rules, pct, re_, rv)
        money_adds_up(r)


def test_future_prices_never_change_past_trades(real):
    rng = np.random.default_rng(9)
    cut = pd.Timestamp("2024-06-03")
    fut = S.Prices(*(d.copy() for d in (real.open, real.high, real.low, real.close, real.volume)))
    for d in (fut.open, fut.high, fut.low, fut.close):
        d.loc[d.index > cut] *= 1.7
    for _ in range(10):
        rules, pct, re_, rv = _random_plan(rng)
        a, b = (S.run_rules(x, ["AAPL", "MSFT"], 1e5, "2022-01-03", "2025-06-30", rules, pct, re_, rv).trades for x in (real, fut))
        pd.testing.assert_frame_equal(a[a["date"] <= cut], b[b["date"] <= cut])


def test_start_month_luck_matches_a_full_run(real):
    rules, tk = [Rule("sell", 25, "profit", 5), Rule("buy", 20, "loss", 5)], ["MSFT", "INTC"]
    x = S.start_month_luck(real, tk, 1e5, rules, 60, "fall", 5)
    row = x.iloc[len(x) // 2]
    r = S.run_rules(real, tk, 1e5, row["start"], row["start"] + pd.DateOffset(years=1), rules, 60, "fall", 5)
    assert row["ret"] == pytest.approx(r.final / 1e5 - 1) and len(x) > 60


def test_total_cost_per_trade_matches_strategy_page():
    from upa.strategies import longterm as LT
    assert S.SLIPPAGE + S.BUY_RATE == pytest.approx(LT.COST, abs=2e-4)


def test_big_move_is_flagged_only_while_held(free):
    path = mk({"A": pad([100, 111, 111, 111, 40, 40])})
    assert any("spin-off" in n for n in run(path, []).notes)
    assert not any("spin-off" in n for n in run(path, [Rule("sell", 100, "profit", 10)]).notes)
