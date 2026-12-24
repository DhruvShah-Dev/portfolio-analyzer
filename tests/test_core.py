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
