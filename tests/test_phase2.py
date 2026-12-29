"""Phase 2 tests: labels, features, losses, DL windows, timing maths, prediction log."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from upa import evaluate as E, features as F, timing as T  # noqa: E402


def _frame(vals, name="A"):
    idx = pd.bdate_range("2024-01-01", periods=len(vals))
    return pd.DataFrame({name: vals}, index=idx, dtype=float)


# ---------- labels
def test_triple_barrier_known_paths():
    n = 30
    close = _frame([100.0] * n)
    high, low = close.copy(), close.copy()
    vol = _frame([0.01] * n)                      # barrier = 1 * 0.01 * sqrt(21) = 4.58%
    high.iloc[3, 0] = 106.0                      # day 3 touches +6%  -> target first for t=0
    out = F.triple_barrier(close, high, low, vol, h=21)
    assert out["tb_21"].iloc[0, 0] == 1 and out["tbdays_21"].iloc[0, 0] == 3
    assert out["tbret_21"].iloc[0, 0] == pytest.approx(100 * 1.0458257569 / 100 - 1, abs=1e-6)
    low2, high2 = close.copy(), close.copy()
    low2.iloc[2, 0] = 90.0
    high2.iloc[2, 0] = 110.0                     # both touched same day: stop assumed first
    o2 = F.triple_barrier(close, high2, low2, vol, h=21)
    assert o2["tb_21"].iloc[0, 0] == -1
    flat = F.triple_barrier(close, close, close, vol, h=21)
    assert flat["tb_21"].iloc[0, 0] == 0 and flat["tbdays_21"].iloc[0, 0] == 21
    assert np.isnan(flat["tb_21"].iloc[-1, 0])    # window not fully observed yet


def test_avg_uniqueness():
    u = F.avg_uniqueness(np.array([0, 5]), np.array([9, 14]), 15)
    assert u[0] == pytest.approx((5 * 1 + 5 * 0.5) / 10) and u[1] == pytest.approx(u[0])
    assert F.avg_uniqueness(np.array([0]), np.array([4]), 5)[0] == 1.0


def test_fracdiff_weights():
    w = F.fracdiff_weights(1.0)
    assert w.tolist() == [1.0, -1.0]
    w4 = F.fracdiff_weights(0.4)
    assert w4[0] == 1 and (np.diff(np.abs(w4[1:])) < 0).all()


def test_kalman_no_lookahead_and_direction():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=300)
    up = pd.DataFrame({"A": 100 * np.exp(np.cumsum(0.002 + 0.005 * rng.standard_normal(300)))}, index=idx)
    vol = pd.DataFrame({"A": 0.01}, index=idx)
    s1, _ = F.kalman_trend(up, vol)
    assert s1["A"].iloc[100:].mean() > 0
    up2 = up.copy(); up2.iloc[200:] *= 3                      # corrupt the future
    s2, _ = F.kalman_trend(up2, vol)
    assert np.allclose(s1.iloc[:200].values, s2.iloc[:200].values, equal_nan=True)


# ---------- timing maths
def test_kelly_and_sizing():
    assert T.kelly_weight(0.3, 0.4, 1.0, 0.08) == 0                       # negative edge -> no bet
    w = float(T.kelly_weight(0.5, 0.2, 1.0, 0.08))
    assert w > float(T.kelly_weight(0.4, 0.3, 1.0, 0.08)) > 0
    assert float(T.position_size(0.9, 0.05, 0.3, 0.05, mult=1.0)) <= 0.10   # cap
    assert float(T.position_size(0.6, 0.1, 0.3, 0.08, mult=0.5)) == pytest.approx(0.5 * float(T.position_size(0.6, 0.1, 0.3, 0.08, mult=1.0)))
    assert T.vol_target_weight(0.6) < T.vol_target_weight(0.2)             # riskier stock -> smaller weight


def test_regime_mult():
    assert T.regime_mult(0.05, 0.3) == 1.0 and T.regime_mult(-0.02, 0.3) == 0.5 and T.regime_mult(-0.02, 0.9) == 0.25


# ---------- losses / networks
torch = pytest.importorskip("torch")


def test_losses():
    from upa.dl import losses as L
    y = torch.randn(4, 50)
    m = torch.ones(4, 50, dtype=torch.bool)
    assert L.corr_loss(y.clone(), y, m).item() < 1e-5
    assert L.corr_loss(-y, y, m).item() > 1.9
    p = torch.randn(4, 50, requires_grad=True)
    l = L.listnet(p, y.sigmoid() - .5, m)
    l.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    good = L.listnet((y.sigmoid() - .5) * 4.0, y.sigmoid() - .5, m).item()    # optimum: pred = temp * target
    assert good < L.listnet(torch.randn(4, 50), y.sigmoid() - .5, m).item()
    q = torch.zeros(10, 3, requires_grad=True)
    yy = torch.randn(10)
    L.pinball(q, yy, torch.ones(10, dtype=torch.bool)).backward()
    assert torch.isfinite(q.grad).all()
    # pinball is minimised at the true quantile
    big = torch.randn(20000)
    qs = [torch.full((20000, 1), float(torch.quantile(big, a))) for a in (0.1, 0.5, 0.9)]
    mk = torch.ones(20000, dtype=torch.bool)
    at = [L.pinball(qv, big, mk, qs=(a,)).item() for qv, a in zip(qs, (0.1, 0.5, 0.9))]
    off = [L.pinball(qv + 0.5, big, mk, qs=(a,)).item() for qv, a in zip(qs, (0.1, 0.5, 0.9))]
    assert all(a < b for a, b in zip(at, off))
    assert L.student_t_nll(torch.zeros(5), torch.zeros(5), torch.zeros(5), torch.ones(5, dtype=torch.bool)).item() < \
        L.student_t_nll(torch.ones(5) * 4, torch.zeros(5), torch.zeros(5), torch.ones(5, dtype=torch.bool)).item()


def test_nets_shapes_and_quantile_order():
    from upa.dl import nets
    for name in ("gru", "tft"):
        m = nets.make(name, 20)
        assert sum(p.numel() for p in m.parameters()) < 1_000_000
        o = nets.split(m(torch.randn(8, 60, 20)))
        assert o["rank"].shape == (8, 3) and o["q"].shape == (8, 3, 3)
        assert (o["q"][..., 0] < o["q"][..., 1]).all() and (o["q"][..., 1] < o["q"][..., 2]).all()


def test_dl_windows_no_lookahead():
    from upa.dl import dataset as DS
    T_, N_, F_ = 100, 5, 4
    X = torch.randn(T_, N_, F_).half()
    d = DS.Data(pd.bdate_range("2020-01-01", periods=T_), pd.Index(list("abcde")), list("wxyz"), X, torch.ones(T_, N_, dtype=torch.bool),
                {}, torch.ones(T_, N_), "cpu")
    t, i = torch.tensor([70, 80]), torch.tensor([1, 3])
    w1 = DS.windows(d, t, i)
    d.X[71:] = 99.0                                            # corrupt everything after row 70 for stock-day (70, .)
    w2 = DS.windows(d, torch.tensor([70]), torch.tensor([1]))
    assert torch.equal(w1[0], w2[0])
    assert w1.shape == (2, DS.WINDOW, F_)


# ---------- prediction log
def test_log_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "LOG_FILE", tmp_path / "p.parquet")
    monkeypatch.setattr(E.C, "LOG", tmp_path)
    idx = pd.bdate_range("2025-01-01", periods=120)
    close = pd.DataFrame({"A": np.linspace(100, 200, 120), "B": np.linspace(100, 110, 120)}, index=idx)
    asof = idx[10]
    latest = pd.DataFrame({"close": [close.loc[asof, "A"], close.loc[asof, "B"]], "asof": asof,
                           **{f"{k}_{h}": [.5, .4] for h in E.H_LIST for k in ("score", "q10", "q50", "q90")}, "vol_pred_21": [.3, .2]},
                          index=pd.Index(["A", "B"], name="ticker"))
    sig = pd.DataFrame({"signal": ["BUY", "HOLD"]}, index=latest.index)
    assert E.log_predictions(latest, sig, "v1") == 2
    assert E.log_predictions(latest, sig, "v1") == 0                    # idempotent
    new, total = E.score_log(close)
    assert total == 2 and new == 6
    log = pd.read_parquet(E.LOG_FILE)
    a = log[log.ticker == "A"].iloc[0]
    assert a["act_5"] == pytest.approx(close["A"].iloc[15] / close["A"].iloc[10] - 1)
    assert a["act_63"] == pytest.approx(close["A"].iloc[73] / close["A"].iloc[10] - 1)
    assert np.isfinite(a["act_vol_21"]) is np.True_ or np.isfinite(a["act_vol_21"])
    assert a["actrel_5"] == pytest.approx(-log[log.ticker == "B"].iloc[0]["actrel_5"])   # relative to median of two


def test_stats_helpers():
    rng = np.random.default_rng(1)
    good = pd.Series(0.001 + 0.01 * rng.standard_normal(1000))
    assert E.deflated_sharpe(good, 1) > E.deflated_sharpe(good, 500)       # more trials -> less credit
    a, b = rng.random(300), rng.random(300) + 0.3
    stat, p = E.diebold_mariano(a, b)
    assert stat < 0 and p < 0.01                                          # A has clearly lower loss
    m, t = E.newey_west_t(pd.Series(0.05 + 0.1 * rng.standard_normal(400)), 3)
    assert t > 3


def test_timing_simulator_sells_when_the_rank_falls():
    from upa import timing as T
    days = pd.bdate_range("2022-01-03", periods=12)
    px = pd.DataFrame({"A": 100.0, "B": 100.0}, index=days)
    wide = {"open": px, "high": px * 1.001, "low": px * 0.999, "close": px * (1 + 0.001 * np.arange(12)[:, None] % 0.002)}
    def rows(d, ra, rb):
        return pd.DataFrame({"rank_score": [ra, rb], "p_up": [0.9, np.nan], "p_dn": [0.05, np.nan], "sma200_gap": 0.1, "liquid": True, "atr_pct": 0.02,
                             "vol_21": 0.3, "style": "Trend", "close": 100.0}, index=pd.MultiIndex.from_product([[d], ["A", "B"]], names=["date", "ticker"]))
    sig = pd.concat([rows(days[1], 0.95, 0.10), rows(days[6], 0.40, 0.90)])
    t = T.simulate(sig, wide, 0.0, pd.Series(1.0, index=days), start="2022-01-01")["trades"]
    assert t["why"].tolist() == ["signal"] and t["exit"].iloc[0] == days[7]
    with pytest.raises(ValueError):                                    # the old mistake: only top-ranked rows handed in
        T.simulate(sig[sig["rank_score"] >= 0.7], wide, 0.0, pd.Series(1.0, index=days), start="2022-01-01")


def test_tuning_outcomes_end_before_the_holdout():
    from upa import config as C, data as D
    if not (C.RAW / "close.parquet").exists():
        pytest.skip("no price data")
    days = D.load("close").index
    last = days[days <= E.TUNE_END][-1]
    assert days[days.get_loc(last) + 63] < E.HOLDOUT_START


def test_saved_backtest_predictions_reach_the_newest_date():
    from upa import config as C
    for f in ("oos_preds.parquet", "oos_blend.parquet"):
        if not (C.MODELS / f).exists():
            pytest.skip("no trained models")
        d = pd.read_parquet(C.MODELS / f)
        last = d.xs(d.index.get_level_values("date").max(), level="date")
        assert last.notna().all().all(), f
