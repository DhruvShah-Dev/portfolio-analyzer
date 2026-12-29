"""Strategy-layer tests: indicators, intraday engine, long-term engine."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from upa.strategies import indicators as I  # noqa: E402


def _ohlc(n=300, seed=0):
    rng = np.random.default_rng(seed)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, n))), index=pd.bdate_range("2022-01-03", periods=n))
    h, l = c * (1 + abs(rng.normal(0, .004, n))), c * (1 - abs(rng.normal(0, .004, n)))
    o = c.shift().fillna(c.iloc[0])
    return o, h, l, c


def test_rsi_bounds_and_direction():
    _, _, _, c = _ohlc()
    r = I.rsi(c).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert I.rsi(up).iloc[-1] > 99                       # monotone rise -> RSI ~100


def test_donchian_uses_prior_bars_only():
    _, h, l, _ = _ohlc()
    d = I.donchian(h, l, 20)
    assert d["upper"].iloc[25] == h.iloc[5:25].max()      # excludes the current bar


def test_supertrend_flips_with_trend():
    n = 200
    c = pd.Series(np.r_[np.linspace(100, 160, n // 2), np.linspace(160, 90, n // 2)])
    st = I.supertrend(c * 1.005, c * .995, c, 10, 3.0)
    assert st["dir"].iloc[60] == 1 and st["dir"].iloc[-1] == -1


def test_no_lookahead_in_indicators():
    o, h, l, c = _ohlc()
    a = {"atr": I.atr(h, l, c), "st": I.supertrend(h, l, c)["line"], "rsi": I.rsi(c), "bb": I.bollinger(c)["upper"], "macd": I.macd(c)["hist"]}
    c2, h2, l2 = c.copy(), h.copy(), l.copy()
    c2.iloc[201:] *= 2; h2.iloc[201:] *= 2; l2.iloc[201:] *= 2
    b = {"atr": I.atr(h2, l2, c2), "st": I.supertrend(h2, l2, c2)["line"], "rsi": I.rsi(c2), "bb": I.bollinger(c2)["upper"], "macd": I.macd(c2)["hist"]}
    for k in a:
        pd.testing.assert_series_equal(a[k].iloc[:201], b[k].iloc[:201], check_exact=False, rtol=1e-9, obj=k)


def test_vwap_resets_daily_and_pivots():
    dt = pd.to_datetime(["2025-01-01 09:30", "2025-01-01 10:30", "2025-01-02 09:30"])
    df = pd.DataFrame({"dt": dt, "high": [11, 13, 20], "low": [9, 11, 18], "close": [10, 12, 19], "volume": [100, 100, 50]})
    v = I.vwap(df)
    assert v.iloc[0] == pytest.approx(10) and v.iloc[1] == pytest.approx(11) and v.iloc[2] == pytest.approx(19)
    p = I.pivots(110, 90, 100)
    assert p["P"] == pytest.approx(100) and p["R1"] == pytest.approx(110) and p["S1"] == pytest.approx(90) and p["BC"] <= p["TC"]


def test_heikin_ashi_shapes():
    o, h, l, c = _ohlc(50)
    ha = I.heikin_ashi(o, h, l, c)
    assert (ha["high"] >= ha[["open", "close"]].max(axis=1) - 1e-9).all() and (ha["low"] <= ha[["open", "close"]].min(axis=1) + 1e-9).all()


# ---------------- intraday engine
def _fake_ctx(S=3, D=60, seed=1):
    from upa.strategies import intraday as IN
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-01", periods=D)
    base = 100 * np.exp(np.cumsum(rng.normal(0, .004, (S, D * IN.NB)), axis=1)).reshape(S, D, IN.NB)
    O = base * (1 + rng.normal(0, .001, base.shape)); C = base.copy()
    H, L = np.maximum(O, C) * 1.002, np.minimum(O, C) * .998
    V = rng.integers(1e4, 1e5, base.shape).astype(float)
    dc = C[:, :, -1]
    prevC = np.full((S, D), np.nan); prevC[:, 1:] = dc[:, :-1]
    tr = np.nanmax(H, 2) - np.nanmin(L, 2)
    atr = np.full((S, D), np.nan); avgV = np.full((S, D, IN.NB), np.nan)
    for d in range(14, D):
        atr[:, d] = tr[:, d - 14:d].mean(1)
    for d in range(20, D):
        avgV[:, d] = V[:, d - 20:d].mean(1)
    return IN.Ctx([f"T{i}" for i in range(S)], days, O, H, L, C, V, prevC, atr, atr / prevC, avgV)


def test_simulator_stop_target_and_exit():
    import pandas as pd
    from upa.strategies import intraday as IN
    ctx = _fake_ctx(1, 30)
    s, d = 0, 20
    ctx.O[s, d, :] = 100.0; ctx.H[s, d, :] = 100.5; ctx.L[s, d, :] = 99.5; ctx.C[s, d, :] = 100.0
    # long, entry at open of bar 2, target 101 hit on bar 4
    ctx.H[s, d, 4] = 101.2
    e = pd.DataFrame({"s": [s], "d": [d], "e": [2], "side": [1], "stop": [99.0], "tgt": [101.0], "R": [np.nan]})
    t = IN.simulate(ctx, e, cost=0.0)
    assert t["why"].iloc[0] == "target" and t["xb"].iloc[0] == 4 and t["gross"].iloc[0] == pytest.approx(0.01)
    # both stop and target in the same bar -> stop first
    ctx.L[s, d, 4] = 98.0
    t = IN.simulate(ctx, e, cost=0.0)
    assert t["why"].iloc[0] == "stop" and t["gross"].iloc[0] == pytest.approx(-0.01)
    # short, no stop/target: exits at the close; cost deducted
    ctx.H[s, d, 4], ctx.L[s, d, 4] = 100.5, 99.5
    ctx.C[s, d, -1] = 99.0
    e2 = pd.DataFrame({"s": [s], "d": [d], "e": [2], "side": [-1], "stop": [np.nan], "tgt": [np.nan], "R": [np.nan]})
    t = IN.simulate(ctx, e2, cost=0.001)
    assert t["why"].iloc[0] == "close" and t["gross"].iloc[0] == pytest.approx(0.01) and t["net"].iloc[0] == pytest.approx(0.009)
    # entry already through the stop -> no trade
    e3 = pd.DataFrame({"s": [s], "d": [d], "e": [2], "side": [1], "stop": [100.5], "tgt": [np.nan], "R": [np.nan]})
    assert IN.simulate(ctx, e3).empty


def test_ml_features_use_only_the_first_two_hours():
    from upa.strategies import intraday as IN
    ctx = _fake_ctx(4, 60)
    base = IN.ml_frame(ctx, None)
    d0 = 40
    for a in (ctx.O, ctx.H, ctx.L, ctx.C, ctx.V):        # corrupt bar 2 onward on day d0, and every later day entirely
        a[:, d0, 2:] *= 3
        a[:, d0 + 1:, :] *= 3
    alt = IN.ml_frame(ctx, None)
    cols = [c for c in IN.ML_FEATS if c not in IN.DAILY_FEATS and c not in ("mkt_r01", "mkt_gap", "rel_r01")]
    for c in cols:
        a = base.xs(base.index.levels[1][d0], level="date")[c]; b = alt.xs(base.index.levels[1][d0], level="date")[c]
        pd.testing.assert_series_equal(a, b, check_exact=False, rtol=1e-9, obj=c)
    # features of earlier days are unaffected by later days
    early = base.index.get_level_values("date") < base.index.levels[1][d0]
    pd.testing.assert_frame_equal(base.loc[early, cols], alt.loc[early, cols], check_exact=False, rtol=1e-9)


def test_growth_final_and_worst_fall():
    from upa.strategies import summary as SM
    r = pd.Series([9.0, 0.5, -0.5, 0.2], index=pd.to_datetime(["2021-12-31", "2022-01-03", "2022-01-04", "2022-01-05"]))
    g = SM.growth(r, "2022-01-01")                       # the +900% day before the start must not count
    assert g["final"] == pytest.approx(9_000)
    assert g["fall"] == pytest.approx(-0.5) and g["peak"] == pytest.approx(15_000) and g["trough"] == pytest.approx(7_500)
    assert SM.growth(pd.Series([-0.1], index=pd.to_datetime(["2022-01-03"])), "2022-01-01")["fall"] == pytest.approx(-0.1)   # a loss from day one is a fall


@pytest.mark.parametrize("key,final,recent,want", [
    ("momentum", 9_000, 20_000, "Lost money"), ("momentum", 30_000, 13_000, "Beat the market"), ("momentum", 30_000, 11_000, "Faded since 2025"),
    ("momentum", 15_000, 13_000, "Behind the market"), ("alpha_top25", 90_000, 90_000, "Not a fair test")])
def test_verdict(key, final, recent, want):
    from upa.strategies import summary as SM
    assert SM.verdict(key, final, recent, base_final=20_000, base_recent=12_000) == want


def test_intraday_verdict_needs_evidence():
    from upa.strategies import summary as SM
    span = ("2025-12-09", "2026-12-24")
    assert SM.intraday_verdict(-0.001, -1, *span) == "Lost money"
    assert SM.intraday_verdict(0.0006, 0.5, *span) == "Could be luck"
    assert SM.intraday_verdict(0.002, 2.5, *span) == "Made money"


def test_high52_ties_do_not_depend_on_float_noise():
    from types import SimpleNamespace
    from upa.strategies import longterm as LT
    rng = np.random.default_rng(1)
    ix, cols = pd.bdate_range("2020-01-01", periods=400), [f"S{i}" for i in range(30)]
    close = pd.DataFrame(np.cumprod(1 + np.full((400, 30), .001), axis=0) * 100, index=ix, columns=cols)       # every stock at its high: all tied
    vol = pd.DataFrame(np.tile(rng.permutation(30) + 1.0, (400, 1)), index=ix, columns=cols)
    def picks(c):
        return LT.s_high52(SimpleNamespace(close=c, hi252=c.rolling(252, min_periods=200).max() * (1 + rng.normal(0, 1e-8, c.shape)), liquid=c > 0, turnover=vol), n=5)
    a, b = picks(close), picks(close * (1 + rng.normal(0, 1e-8, close.shape)))
    pd.testing.assert_frame_equal(a, b)
    assert set(a.columns[a.iloc[-1] > 0]) == set(vol.iloc[-1].nlargest(5).index)
