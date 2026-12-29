"""Following the Screener's calls: every rule on hand-made prices, then money must add up on random ones."""
import numpy as np
import pandas as pd
import pytest

from upa import costs
from upa import track as K

DAYS = pd.bdate_range("2026-01-01", periods=40)
SLIP = K.SLIPPAGE


def world(rows: dict):
    """rows: day number -> (open, high, low, close); other days repeat the last close."""
    out, last = [], 100.0
    for i in range(len(DAYS)):
        o, h, l, c = rows.get(i, (last,) * 4)
        out.append((o, h, l, c)); last = c
    d = pd.DataFrame(out, index=DAYS, columns=["open", "high", "low", "close"], dtype=float)
    return {k: d[[k]].set_axis(["A"], axis=1) for k in d}


def call(day=0, signal="BUY", made=None, **k):
    return {"asof": DAYS[day], "ticker": "A", "made_at": made or DAYS[day] + pd.Timedelta(hours=20), "signal": signal, "close": 100.0, "entry_high": 102.0, "stop": 90.0, "target": 110.0, "size_pct": 5.0, "rank_score": .9, "sp500": True} | k


def run(rows, *calls, **k):
    r = K.follow(pd.DataFrame(calls or [call()]), world(rows), pd.Series(np.linspace(100, 120, 40), DAYS), **k)
    return r, r["trades"].iloc[0] if len(r["trades"]) else None


def test_target_pays_the_target_price_after_charges():
    r, t = run({5: (101, 115, 100, 112)})
    assert t["why"] == "Target" and t["bought"] == DAYS[1] and t["sold"] == DAYS[5] and t["sell_price"] == 110
    unit = 100 * (1 + SLIP); unit += costs.trade_cost(unit, "BUY")
    got = t["qty"] * 110 * (1 - SLIP)
    assert t["qty"] == .05 * K.ACCOUNT // unit and t["profit"] == pytest.approx(got - costs.trade_cost(got, "SELL", t["qty"]) - t["qty"] * unit)
    assert run({5: (113, 115, 112, 114)})[1]["sell_price"] == 113                             # opened above the target


def test_stop_needs_a_close_below_and_sells_the_next_morning():
    assert run({5: (95, 95, 80, 91)})[1]["why"] != "Stop"                                      # dipped, but closed above
    t = run({5: (95, 95, 80, 85), 6: (82, 84, 81, 83)})[1]
    assert t["why"] == "Stop" and t["sold"] == DAYS[6] and t["sell_price"] == 82


def test_not_bought_when_the_price_ran_away_and_bought_when_it_came_back():
    r, t = run({1: (105, 108, 103, 106)})
    assert t["why"] == "Too expensive" and K.summary(r)["n"] == 0 and K.summary(r)["missed"] == 1
    t = run({1: (105, 111, 101, 103)})[1]
    assert t["buy_price"] == 102 and t["sold"] != DAYS[1]                                      # that day's high may have come before the buy


def test_sell_call_hold_and_time():
    assert run({}, call(), call(4, "HOLD"), call(6, "SELL"))[1][["why", "sold"]].tolist() == ["SELL call", DAYS[7]]
    t = run({}, call(), call(3), call(6))
    assert len(t[0]["trades"]) == 1 and t[1]["why"] == "Time" and t[1]["days"] == 21           # a stock already held is not bought again


def test_a_call_counts_only_from_the_first_opening_after_it_was_made():
    late = DAYS[3] + pd.Timedelta(hours=9, minutes=37)                                         # made for day 0, but only after day 3 had opened
    assert run({}, call(made=late))[1]["bought"] == DAYS[4]
    assert run({}, call(made=DAYS[3] + pd.Timedelta(hours=9)))[1]["bought"] == DAYS[3]
    assert run({}, call(made=late), call(2, "HOLD", made=late - pd.Timedelta(hours=1)))[0]["trades"].empty      # the newest day's calls win
    assert K.follow(pd.DataFrame([call(39)]), world({}), pd.Series(1.0, DAYS))["trades"].empty


def test_levels_move_with_a_later_split():
    w = {k: v / 2 for k, v in world({5: (101, 115, 100, 112)}).items()}                        # prices restated after a 1:2 split
    t = K.follow(pd.DataFrame([call()]), w, pd.Series(1.0, DAYS))["trades"].iloc[0]
    assert t["why"] == "Target" and t["sell_price"] == 55


@pytest.mark.parametrize("limited", [False, True])
def test_money_adds_up_on_random_prices(limited):
    rng = np.random.default_rng(3)
    names = [f"S{i}" for i in range(30)]
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .025, (40, 30)), 0)), DAYS, names)
    o = c.shift(1).fillna(100) * (1 + rng.normal(0, .008, c.shape))
    w = {"open": o, "close": c, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * .99}
    calls = pd.DataFrame([call(d, rng.choice(["BUY", "HOLD", "SELL"], p=[.5, .3, .2]), ticker=n, close=c.at[DAYS[d], n], entry_high=c.at[DAYS[d], n] * 1.01, stop=c.at[DAYS[d], n] * .93, target=c.at[DAYS[d], n] * 1.07, size_pct=rng.uniform(2, 9), rank_score=rng.random())
                          for d in range(0, 38, 3) for n in names])
    r = K.follow(calls, w, pd.Series(100.0, DAYS), limited=limited)
    t, m = r["trades"], K.summary(r)
    b = t[t["paid"].notna()]
    assert r["days"]["profit"].iloc[-1] == pytest.approx(b["profit"].sum()) and (b["buy_price"] <= b["top"] + 1e-9).all() and m["spy"] == pytest.approx(0)
    assert b["profit"].sum() == pytest.approx((b["qty"] * (b["sell_price"] - b["buy_price"]) - b["charges"]).sum())
    if limited:
        flow = [(x.bought, 0 if x.why else 0, -x.paid) for x in b.itertuples()] + [(x.sold, 1, x.worth) for x in b.itertuples() if x.why != "Holding"]
        assert K.ACCOUNT + sum(f for *_, f in flow) >= -.01 and (t["why"] == "No cash left").any()


def test_the_record_is_only_added_to(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "FILE", tmp_path / "calls.parquet"); monkeypatch.setattr(K.C, "LOG", tmp_path)
    s = pd.DataFrame([call(), call(ticker="B", signal="SELL")]).set_index("ticker")
    assert K.log_calls(s, pd.Timestamp("2026-01-01 20:00")) == 2 and K.log_calls(s, pd.Timestamp("2026-01-01 21:00")) == 0
    assert K.log_calls(s.assign(signal="HOLD"), pd.Timestamp("2026-01-01 22:00")) == 2
    d = pd.read_parquet(K.FILE)
    assert len(d) == 4 and d["signal"].tolist() == ["BUY", "SELL", "HOLD", "HOLD"] and d["made_at"].nunique() == 2
