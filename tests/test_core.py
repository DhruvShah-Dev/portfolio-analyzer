import io

import numpy as np
import pandas as pd
import pytest

from upa import costs, features, forecast, optimize, portfolio, risk


def test_xirr_known_value():
    cf = pd.Series([-1000.0, 1100.0], index=pd.to_datetime(["2024-01-01", "2025-01-01"]))
    assert portfolio.xirr(cf) == pytest.approx(0.10, abs=0.002)   # 366 days (leap year)


def test_xirr_needs_both_signs():
    assert np.isnan(portfolio.xirr(pd.Series([-1.0, -2.0], index=pd.to_datetime(["2024-01-01", "2024-06-01"]))))


def test_parse_us_holdings_uses_cost_not_todays_price():
    csv = b'"Positions for account ...123"\n\n"Symbol","Quantity","Price","Cost Basis"\n"BRK.B","10","$600.00","$4,000.00"\n"VOO","2.5","$700.00","$1,000.00"\n'
    t = portfolio.parse_upload(csv, default_date=pd.Timestamp("2024-01-02"))
    assert list(t["ticker"]) == ["BRK-B", "VOO"]                      # a preamble line, a share class and an ETF
    assert t["qty"].tolist() == [10, 2.5]
    t2 = portfolio.parse_upload(b"Symbol,Quantity,Price,Average Cost\nAAPL,10,600,400\n")
    assert t2["price"].iloc[0] == 400                                # what was paid, not today's price


def test_total_cost_becomes_cost_per_share():
    t = portfolio.parse_upload(b"Symbol,Shares,Cost Basis Total\nAAPL,10,\"$1,500.00\"\n")
    assert t["price"].iloc[0] == 150 and t["basis"].iloc[0] == "cost"


def test_parse_trade_history_ignores_dividends():
    df = pd.DataFrame({"Symbol": ["MSFT"] * 4, "Run Date": ["01/02/2024", "03/15/2024", "06/03/2024", "06/04/2024"],
                       "Action": ["YOU BOUGHT", "DIVIDEND RECEIVED", "YOU SOLD", "REINVESTMENT"], "Quantity": [10, 1, -4, 1], "Price": ["$370", "$1", "$420", "$400"]})
    t = portfolio.parse_upload(df)
    assert list(t["side"]) == [1, -1, 1] and list(t["qty"]) == [10, 4, 1]
    pos = portfolio.positions(t)
    assert pos["qty"].iloc[0] == 7 and pos["realized"].iloc[0] == pytest.approx(4 * 50)


def test_weights_only_file_becomes_a_model_book():
    quote = lambda tk: pd.Series({"AAPL": 200.0, "VOO": 500.0})
    t = portfolio.parse_upload(b"Ticker,Weight\nAAPL,60%\nVOO,40%\n", default_date=pd.Timestamp("2024-01-02"), quote=quote)
    assert (t["qty"] * t["price"]).tolist() == pytest.approx([60_000, 40_000])
    assert t["date"].isna().all() and (t["basis"] == "market").all()   # no invented buy date


def test_skipped_rows_are_reported():
    t = portfolio.parse_upload(b"Symbol,Shares,Average Cost\nAAPL,1,100\nSPAXX**,500,1\n")
    assert t["ticker"].tolist() == ["AAPL"] and t.attrs["skipped"] == ["SPAXX**"]


def test_parse_missing_columns():
    with pytest.raises(ValueError):
        portfolio.parse_upload(pd.DataFrame({"foo": [1]}))


def test_costs_and_tax():
    buy, sell = costs.trade_cost(100_000, "BUY", 500), costs.trade_cost(100_000, "SELL", 500)
    assert buy == pytest.approx(50)                                     # slippage only
    assert sell == pytest.approx(50 + 2.06 + 0.0975)                    # plus SEC and FINRA fees
    assert costs.trade_cost(1e6, "SELL", 1e6) == pytest.approx(500 + 20.6 + 9.79)      # FINRA fee is capped
    assert costs.capital_gains_tax(10_000, 0) == pytest.approx(2_400)
    assert costs.capital_gains_tax(0, 10_000) == pytest.approx(1_500)
    assert costs.capital_gains_tax(-4_000, 10_000) == pytest.approx(900)       # short-term loss offsets the long-term gain
    assert costs.capital_gains_tax(10_000, -4_000) == pytest.approx(1_440)
    assert costs.capital_gains_tax(-5, -5) == 0


def test_risk_metrics():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.01, 1000))
    v, cv = risk.var_cvar(r, 0.95)
    assert 0 < v < cv
    assert risk.max_drawdown(r) < 0
    assert risk.ann_vol(r) == pytest.approx(0.01 * np.sqrt(252), rel=0.1)
    b, _ = risk.beta_alpha(r * 2, r)
    assert b == pytest.approx(2.0, rel=0.01)


def test_kupiec_calibrated_passes():
    assert risk.kupiec_pof(50, 1000, 0.95) > 0.9
    assert risk.kupiec_pof(120, 1000, 0.95) < 0.01


@pytest.fixture
def rets():
    rng = np.random.default_rng(1)
    f = rng.normal(0, 0.01, (800, 1))
    return pd.DataFrame(f * rng.uniform(.5, 1.5, 6) + rng.normal(0, 0.008, (800, 6)), columns=list("ABCDEF"))


@pytest.mark.parametrize("fn", ["min_variance", "risk_parity"])
def test_optimizers_valid(rets, fn):
    mu, cov = optimize.estimate(rets)
    w = getattr(optimize, fn)(cov) if fn == "risk_parity" else optimize.min_variance(cov, 0.4)
    assert w.sum() == pytest.approx(1) and (w >= -1e-9).all()


def test_max_weight_respected(rets):
    mu, cov = optimize.estimate(rets)
    w = optimize.max_sharpe(mu, cov, 0.25)
    assert w.max() <= 0.25 + 1e-6 and w.sum() == pytest.approx(1)


def test_hrp_sums_to_one(rets):
    w = optimize.hrp(rets)
    assert w.sum() == pytest.approx(1) and (w > 0).all() and set(w.index) == set(rets.columns)


def test_rebalance_trades():
    cur = pd.DataFrame({"ticker": ["A", "B"], "qty": [100, 0]})
    px = pd.Series({"A": 100.0, "B": 50.0})
    t = optimize.rebalance_trades(cur, pd.Series({"A": .5, "B": .5}), px)
    assert set(t["action"]) == {"BUY", "SELL"}
    assert t.loc[t["ticker"] == "B", "trade_qty"].iloc[0] == 100


def test_simulation_shapes_and_calibration(rets):
    w = pd.Series(1 / 6, index=rets.columns)
    p = forecast.simulate(w, rets, horizon=21, n=4000)
    assert p.shape == (4000, 21)
    st = forecast.sim_stats(p)
    assert 0 < st["prob_loss"] < 1 and st["p5"] < st["median"] < st["p95"]


def test_features_have_no_lookahead():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(2)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .01, (400, 4)), 0)), index=idx, columns=list("ABCD"))
    vol = pd.DataFrame(rng.integers(1e5, 1e6, (400, 4)).astype(float), index=idx, columns=close.columns)
    mk = pd.DataFrame({k: 100 + np.cumsum(rng.normal(0, 1, 400)) for k in ["SPY", "VIX", "USD", "CRUDE", "TNX"]}, index=idx)
    sector = {"A": "x", "B": "x", "C": "y", "D": "y"}
    base = features.build_wide(close, close * 1.01, close * .99, vol, mk, open_=close * 1.002, sector=sector)
    assert {"kalman_slope", "fracdiff_04", "gk_vol_21", "hurst_vr", "resmom_126", "sec_rel_21"} <= set(base)    # new features are covered
    cut = 300
    c2, v2, m2 = close.copy(), vol.copy(), mk.copy()
    c2.iloc[cut + 1:] *= 3       # corrupt the future
    v2.iloc[cut + 1:] *= 5
    m2.iloc[cut + 1:] += 50
    alt = features.build_wide(c2, c2 * 1.01, c2 * .99, v2, m2, open_=c2 * 1.002, sector=sector)
    for k, v in base.items():
        a, b = v.iloc[:cut + 1].fillna(-9e9), alt[k].iloc[:cut + 1].fillna(-9e9)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, obj=k)


def test_index_membership_gates_peers_and_targets():
    idx = pd.bdate_range("2024-01-01", periods=60)
    close = pd.DataFrame(np.outer(np.arange(100, 160), [1, 1.1, 1.2]), index=idx, columns=list("ABC")) + np.arange(60)[:, None] % 7
    member = pd.DataFrame(True, index=idx, columns=close.columns)
    member.loc[idx[:40], "C"] = False                                   # C joins the index on day 40
    t = features.targets_wide(close, horizons=(5,), member=member)
    assert t["fwd_5"]["C"].iloc[:40].isna().all() and t["fwd_5"]["C"].iloc[40:55].notna().all()
    assert t["fwdrank_5"].iloc[10].max() == 1.0 and t["fwdrank_5"].iloc[10].count() == 2


def test_membership_uses_the_date_added(monkeypatch):
    from upa import universe
    monkeypatch.setattr(universe, "load_universe", lambda: pd.DataFrame({"ticker": ["A", "B"], "added": pd.to_datetime(["2024-01-03", None])}))
    m = universe.membership(pd.bdate_range("2024-01-01", periods=4), pd.Index(["A", "B"]))
    assert m["A"].tolist() == [False, False, True, True] and m["B"].all()


def test_unfinished_day_is_dropped():
    from upa.data import drop_unfinished_day
    d = pd.DataFrame({"x": [1, 2]}, index=pd.to_datetime(["2026-12-22", "2026-12-23"]))
    assert len(drop_unfinished_day(d, pd.Timestamp("2026-12-23 11:00", tz="America/New_York"))) == 1
    assert len(drop_unfinished_day(d, pd.Timestamp("2026-12-23 17:00", tz="America/New_York"))) == 2


def test_lost_day_is_rebuilt_from_hourly_bars_or_left_out():
    from upa.data import FIELDS, repair_days
    days = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"])
    base = pd.DataFrame({"A": [10.0, 11, np.nan, 12], "B": [20.0, 21, np.nan, 23]}, index=days)
    wide = lambda: {f: (base * 100 if f == "Volume" else base).copy() for f in FIELDS}
    hourly = lambda t, d: {f: pd.DataFrame({"A": [5.5, 6.0], "B": [21.0, 22.0]}, index=days[1:3]) for f in FIELDS}
    r = repair_days(wide(), days, hourly)
    assert r["Close"].loc["2026-12-22"].tolist() == [12.0, 22.0]              # A is on another price scale: 11 / 5.5 = 2
    assert r["High"].notna().all().all() and len(r["Close"]) == 4
    gone = repair_days(wide(), days, lambda t, d: {})
    assert len(gone["Close"]) == 3 and pd.Timestamp("2026-12-22") not in gone["Close"].index


def test_one_failed_download_does_not_remove_a_stock(tmp_path, monkeypatch):
    from upa import config as C, data as D
    days = pd.bdate_range("2026-11-02", periods=30)
    calls = []

    def fake(tickers, start, retries=3):
        calls.append(list(tickers))
        cols = pd.MultiIndex.from_product([D.FIELDS, tickers])
        d = pd.DataFrame(np.tile(100.0 + np.arange(30)[:, None], (1, len(cols))), index=days, columns=cols)
        if "CAT" in tickers and len(tickers) > 1:
            d.loc[:, (slice(None), "CAT")] = np.nan                    # the batch request fails for one stock
        return d

    monkeypatch.setattr(C, "RAW", tmp_path)
    monkeypatch.setattr(D, "_download", fake)
    monkeypatch.setattr(D, "recent_sessions", lambda: days)
    monkeypatch.setattr(D, "load_universe", lambda: pd.DataFrame({"ticker": ["AAPL", "CAT"]}))
    D.update_prices()
    assert ["CAT"] in calls
    for f in ("close", "high", "volume"):
        d = pd.read_parquet(tmp_path / f"{f}.parquet")
        assert sorted(d.columns) == ["AAPL", "CAT"] and d["CAT"].notna().all()


def _xlsx(sheets):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, rows in sheets.items():
            pd.DataFrame(rows).to_excel(w, sheet_name=name, header=False, index=False, startrow=6, startcol=1)
    return buf.getvalue()


def test_parse_excel_with_rows_above_the_table_and_a_repeated_sheet():
    head = ["Symbol", "Quantity", "Average Cost Basis", "Price"]
    rows = [["Account", "XX1234"], ["Summary"], head, ["AAPL", 10, 120.5, 300], ["BRK.B", 5, 300, 500]]
    t = portfolio.parse_upload(_xlsx({"Positions": rows, "Combined": rows}), default_date=pd.Timestamp("2024-01-02"))
    assert list(t["ticker"]) == ["AAPL", "BRK-B"] and list(t["qty"]) == [10, 5] and list(t["price"]) == [120.5, 300]


def test_bad_excel_is_a_clear_error():
    with pytest.raises(ValueError, match="No holdings table"):
        portfolio.parse_upload(_xlsx({"A": [["foo", "bar"], [1, 2]]}))
    with pytest.raises(ValueError, match="Could not read this Excel"):
        portfolio.parse_upload(b"PK\x03\x04 broken")


def test_value_history_follows_cash_flows():
    """Buy 10 at 100, buy 10 more at 110 on a Saturday, sell 5 at 130: hand-worked."""
    from upa import portfolio as P
    idx = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])          # Thu, Fri, Mon, Tue
    close = pd.DataFrame({"A": [100.0, 110.0, 120.0, 130.0]}, index=idx)
    spy = pd.Series([1000.0, 1000.0, 1100.0, 1100.0], index=idx)
    tx = pd.DataFrame({"date": pd.to_datetime(["2024-01-04", "2024-01-06", "2024-01-09"]), "ticker": "A", "side": [1, 1, -1], "qty": [10, 10, 5], "price": [100.0, 110.0, 130.0]})
    h = P.value_history(tx, close, spy)
    assert h["value"].tolist() == [1000, 1100, 2400, 1950]
    assert h["put_in"].tolist() == [1000, 1000, 2100, 1450]
    assert np.allclose(h["bench"], [1000, 1000, 2200, 1550])
    assert P.value_history(tx.assign(date=[tx["date"][0], pd.NaT, tx["date"][2]]), close, spy).empty      # one undated row: no misleading line


# ------------------------------------------------------------------ Optimize page
@pytest.mark.parametrize("goal", ["return", "calm", "balanced"])
@pytest.mark.parametrize("cap", [0.2, 0.3, 0.5])
def test_target_weights_never_pass_a_limit(rets, goal, cap):
    mu, cov = optimize.estimate(rets)
    lim = pd.Series(cap, index=cov.index)
    lim["A"] = 0.03                                                        # a stock marked SELL that is 3% of the money today
    w = optimize.target_weights(goal, mu, cov, lim)
    assert (w <= lim + 1e-6).all() and (w >= 0).all() and w.sum() == pytest.approx(1, abs=1e-6)
    w = optimize.target_weights(goal, mu, cov, lim, invest=0.7)            # 30% is stuck in stocks that cannot be judged
    assert (w <= lim + 1e-6).all() and w.sum() == pytest.approx(0.7, abs=1e-6)


def test_target_weights_leave_cash_when_limits_are_tight(rets):
    mu, cov = optimize.estimate(rets[["A", "B"]])
    w = optimize.target_weights("return", mu, cov, pd.Series({"A": .2, "B": .05}))
    assert w.to_dict() == {"A": .2, "B": .05}


def test_best_return_does_not_chase_wild_stocks_when_nothing_beats_a_deposit():
    cov = pd.DataFrame(np.diag([.1 ** 2, .6 ** 2]), index=["CALM", "WILD"], columns=["CALM", "WILD"])
    for m in (.03, -.03):
        w = optimize.target_weights("return", pd.Series({"CALM": m, "WILD": m}), cov, pd.Series({"CALM": 1.0, "WILD": 1.0}))
        assert w["CALM"] > .9


def test_step_towards():
    cur, tgt = pd.Series({"A": .9, "B": .1, "C": 0.0}), pd.Series({"A": .2, "B": .1, "C": .6})
    for step in (.25, .5, 1):
        w = optimize.step_towards(cur, tgt, step)
        assert w["A"] == pytest.approx(.9 - .7 * step) and w["B"] == .1 and w["C"] == pytest.approx(min(.6, .7 * step))
    w = optimize.step_towards(cur * .8, pd.Series({"A": .72, "B": .08, "C": .2}), .25, cash=.2)       # extra money only: nothing sold, all of it used
    assert w.to_dict() == pytest.approx({"A": .72, "B": .08, "C": .2})


def test_action_plan_by_hand():
    st = pd.DataFrame({"qty": [100, 10, 0, 0], "price": [100.0, 50.0, 300.0, 9000.0], "avg": [120.0, 40.0, np.nan, np.nan]}, index=["A", "B", "C", "D"])
    p, left = optimize.action_plan(st, pd.Series({"A": .4, "B": 500 / 10500, "C": .3, "D": .25}), 10500, min_trade=2000)
    assert p["action"].to_dict() == {"A": "SELL", "B": "HOLD", "C": "BUY", "D": "SKIP"}
    assert p.at["A", "trade"] == -58 and p.at["A", "locked"] == pytest.approx(58 * -20) and p.at["A", "qty_after"] == 42
    assert p.at["C", "trade"] == 10 and p.at["D", "note"] == "pricey"
    assert left == pytest.approx(5800 - 3000 - p["charges"].sum())


def test_action_plan_always_adds_up():
    """100 random portfolios: money in = money out + charges + cash left; nothing oversold; SELL-marked stocks never grow."""
    rng = np.random.default_rng(4)
    for _ in range(100):
        n = int(rng.integers(1, 12))
        idx = [f"S{i}" for i in range(n)]
        s = pd.DataFrame({"qty": rng.integers(0, 200, n) * (rng.random(n) > .3), "price": np.exp(rng.uniform(1, 9, n)).round(2), "avg": np.exp(rng.uniform(1, 9, n))}, index=idx)
        cash = float(rng.choice([0, 1500, 50_000]))
        total = float((s["qty"] * s["price"]).sum()) + cash
        if total <= 0:
            continue
        cur = s["qty"] * s["price"] / total
        marked = rng.random(n) < .3
        lim = pd.Series(np.where(marked, np.minimum(cur, .25), .25), index=idx)
        r = pd.DataFrame(rng.normal(0, .02, (300, n)), columns=idx)
        mu, cov = optimize.estimate(r)
        for goal in ("return", "calm", "balanced"):
            for step in (.25, .5, 1):
                want = optimize.step_towards(cur, optimize.target_weights(goal, mu, cov, lim), step, cash / total)
                p, left = optimize.action_plan(s, want, total, cash, lim)
                assert left >= 0 and (p["qty_after"] >= 0).all() and (p["trade"] % 1 == 0).all() and len(p) == n
                got, spent = p.loc[p["trade"] < 0, "value"].sum(), p.loc[p["trade"] > 0, "value"].sum()
                assert cash + got == pytest.approx(spent + p["charges"].sum() + left, abs=.01)
                assert (p.loc[marked, "trade"] <= 0).all()
                assert (p["value"][p["trade"] != 0] >= 50).all()
                assert set(p["action"]) <= {"SELL", "BUY", "HOLD", "SKIP"} and (p.loc[p["action"] == "SKIP", "qty"] == 0).all()


def test_target_weights_keep_the_floors(rets):
    mu, cov = optimize.estimate(rets)
    lim, low = pd.Series(.3, index=cov.index), pd.Series({"A": .4, "B": .1})                # A is a winner already above its limit
    for goal in ("return", "calm", "balanced"):
        w = optimize.target_weights(goal, mu, cov, lim, floors=low)
        assert w["A"] == pytest.approx(.4, abs=1e-6) and w["B"] >= .1 - 1e-9 and (w.drop("A") <= .3 + 1e-6).all() and w.sum() == pytest.approx(1, abs=1e-6)
    assert optimize.target_weights("return", mu, cov, lim, invest=0).eq(0).all()              # a portfolio of funds only
    every = pd.Series(1 / len(cov), index=cov.index)                                       # everything is a winner: nothing to change
    assert np.allclose(optimize.target_weights("return", mu, cov, lim, floors=every), every)


def test_exits_sell_everything_unless_it_is_not_worth_it():
    st = pd.DataFrame({"qty": [11.0, 4.0, 100.0, 1.0], "price": [100.0, 100.0, 100.0, 10.0], "avg": 100.0}, index=["WEAK", "TINY", "BIG", "CHOSEN"])
    total = float((st["qty"] * st["price"]).sum())
    want = pd.Series({"WEAK": 550, "TINY": 200, "BIG": 9500, "CHOSEN": 0}) / total
    p, _ = optimize.action_plan(st, want, total, min_trade=2000, exits={"WEAK": 500, "TINY": 500, "BIG": 500, "CHOSEN": 0})
    assert p["trade"].to_dict() == {"WEAK": -11, "TINY": 0, "BIG": -20, "CHOSEN": -1} and p.at["TINY", "note"] == "small"


def test_spend_goes_to_your_good_stocks_first():
    i = ["MINE", "NEW1", "NEW2", "OTHER"]
    cur, tgt = pd.Series([1000.0, 0, 0, 5000], i), pd.Series([1000.0, 4000, 4000, 9000], i)
    lim, px = pd.Series([6000.0, 6000, 6000, 20000], i), pd.Series([100.0, 100, 100, 100], i)
    go = lambda m: optimize.spend(m, cur, tgt, lim, ["MINE"], ["NEW1", "NEW2"], px, 2000).round().to_dict()
    assert go(4000) == {"MINE": 4000, "NEW1": 0, "NEW2": 0, "OTHER": 0}
    assert go(8000) == {"MINE": 5000, "NEW1": 3000, "NEW2": 0, "OTHER": 0}                   # too little for two new ones
    assert go(11000) == {"MINE": 5000, "NEW1": 3000, "NEW2": 3000, "OTHER": 0}
    assert go(30000) == {"MINE": 5000, "NEW1": 6000, "NEW2": 6000, "OTHER": 4000}            # the rest stays cash
    assert sum(go(1500).values()) == 0


def test_keeping_winners_always_adds_up():
    """200 random portfolios through the same steps as the Optimize page."""
    rng = np.random.default_rng(7)
    for k in range(200):
        n = int(rng.integers(2, 14))
        idx = [f"S{i}" for i in range(n)]
        s = pd.DataFrame({"qty": np.where(rng.random(n) > .3, rng.integers(1, 200, n), 0).astype(float), "price": np.exp(rng.uniform(1, 8, n)).round(2), "avg": 100.0}, index=idx)
        cash = float(rng.choice([0, 1500, 50_000]))
        total = float((s["qty"] * s["price"]).sum()) + cash
        if total <= 0:
            continue
        worth, kind = s["qty"] * s["price"], rng.random(n)
        win = pd.Series(kind < .4, idx) & (worth > 0)
        weak, good, chosen = pd.Series((kind > .4) & (kind < .6), idx), pd.Series(rng.random(n) < .5, idx), pd.Series(kind > .95, idx)
        lim = pd.Series(np.where(weak | chosen, 0, .25), index=idx)
        lim[win] = np.maximum(lim[win], worth[win] / total)
        mu, cov = optimize.estimate(pd.DataFrame(rng.normal(0, .02, (300, n)), columns=idx))
        cur, step = worth / total, float(rng.choice([.25, .5, 1]))
        target = optimize.target_weights(["return", "calm", "balanced"][k % 3], mu, cov, lim, floors=cur.where(win, 0))
        want = np.minimum(cur, optimize.step_towards(cur, target, step)).where(~chosen, 0)
        exits = {t: 0 if chosen[t] else 500 for t in idx if weak[t] or chosen[t]}
        _, money = optimize.action_plan(s, want, total, cash, lim, exits=exits)
        first = [t for t in idx if good[t] and worth[t] > 0 and lim[t] > 0]
        buy = optimize.spend(money / (1 + optimize.costs.trade_cost(1.0, "BUY")), worth, target * total, lim * total, first, [t for t in idx if worth[t] == 0], s["price"])
        p, left = optimize.action_plan(s, want + buy / total, total, cash, lim, exits=exits)
        assert len(p) == n and left >= 0 and (p["qty_after"] >= 0).all() and (p["trade"] % 1 == 0).all()
        got, spent = p.loc[p["trade"] < 0, "value"].sum(), p.loc[p["trade"] > 0, "value"].sum()
        assert cash + got == pytest.approx(spent + p["charges"].sum() + left, abs=.01)
        assert (p.loc[win, "trade"] >= 0).all() and (p.loc[weak | chosen, "trade"] <= 0).all() and (p.loc[chosen, "qty_after"] == 0).all()
        up = p["trade"] > 0
        assert (p.loc[up, "qty_after"] * p.loc[up, "price"] <= lim[up] * total + .01).all() and (p.loc[up, "value"] >= 50).all()
