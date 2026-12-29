"""Holdings outside the S&P 500: lookup, storage, and how the pages show them. No internet needed."""
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from upa import data as D
from upa import extra as X

ROOT = Path(__file__).resolve().parents[1]
DAYS = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=400)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(X.C, "RAW", tmp_path)
    monkeypatch.setattr(X, "CLOSE_FILE", tmp_path / "extra_close.parquet")
    monkeypatch.setattr(X, "INFO_FILE", tmp_path / "extra.json")
    return tmp_path


def _yahoo(monkeypatch, listings, asked=None):
    """listings: Yahoo ticker -> (price, days since the last trade, name)."""
    class Ticker:
        def __init__(self, t):
            self.t = t
            if asked is not None:
                asked.append(t)

        def history(self, **k):
            if self.t not in listings:
                self.history_metadata = {}
                return pd.DataFrame()
            p, old, name, cur = (*listings[self.t], "USD")[:4]
            when = pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=old)
            self.history_metadata = {"regularMarketPrice": p, "regularMarketTime": when, "longName": name, "instrumentType": "EQUITY", "currency": cur}
            return pd.DataFrame({"Open": p, "High": p * 1.01, "Low": p * .99, "Close": p, "Volume": 1000}, index=DAYS.tz_localize("America/New_York"))
    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", Ticker)


def test_only_live_dollar_listings_count(store, monkeypatch):
    _yahoo(monkeypatch, {"GLDX": (100, 0, "Some Gold ETF"), "SMALL": (0.3, 0, "Small Inc"), "DEAD": (5, 400, "Dead Inc"), "EURO": (5, 0, "Euro SA", "EUR")})
    assert X.ensure(["GLDX", "SMALL", "DEAD", "EURO", "NOPE"])
    assert X.info()["GLDX"]["fund"] and not X.info()["SMALL"]["fund"]
    base = pd.DataFrame({"AAPL": 1.0}, index=DAYS)
    full = X.add_to(base)
    assert set(full) == {"AAPL", "GLDX", "SMALL"} and full.index.equals(base.index) and full["SMALL"].iloc[-1] == .3


def test_lookups_are_remembered_and_failures_keep_old_prices(store, monkeypatch):
    asked = []
    _yahoo(monkeypatch, {"SMALL": (2, 0, "Small")}, asked)
    X.ensure(["SMALL", "NOPE"])
    n = len(asked)
    assert not X.ensure(["SMALL", "NOPE"]) and len(asked) == n               # nothing asked twice
    _yahoo(monkeypatch, {})
    assert X.update(["SMALL"]) == []                                            # Yahoo is down
    assert X.info()["SMALL"]["source"] == "SMALL" and X.load()["SMALL"].iloc[-1] == 2
    monkeypatch.setattr(time, "time", lambda t=time.time(): t + X.RETRY_SECONDS + 5)
    _yahoo(monkeypatch, {"NOPE": (3, 0, "Now listed")})
    assert X.ensure(["NOPE"])


def test_only_real_symbols_are_sent(store, monkeypatch):
    asked = []
    _yahoo(monkeypatch, {}, asked)
    X.ensure(["OK-B", "SOME COMPANY LTD", "../X"] + [f"S{i}" for i in range(500)])
    assert "OK-B" in asked and not any(" " in a or "/" in a for a in asked)
    assert len(set(asked)) <= X.MAX_LOOKUPS
    asked.clear()
    X.update([f"S{i}" for i in range(100)])                                     # the daily update must not drop any
    assert len(set(asked)) == 100


def test_damaged_files_are_ignored(store):
    X.INFO_FILE.write_text("{broken")
    X.CLOSE_FILE.write_text("not parquet")
    base = pd.DataFrame({"MSFT": 1.0}, index=DAYS)
    assert X.add_to(base).equals(base)


def test_half_empty_newest_days_are_left_out():
    c = pd.DataFrame(1.0, index=DAYS[-6:], columns=list("abcdefghij"))
    c.iloc[0, 5:] = np.nan                                                         # fewer stocks long ago is normal
    c.iloc[-2, 1:] = np.nan
    c.iloc[-1, :] = np.nan
    assert list(D.complete_days(c)) == list(DAYS[-6:-2])
    assert len(D.complete_days(c.iloc[:4])) == 4


def test_a_late_daily_price_is_filled_from_hourly_prices():
    from upa import extra as X
    h = pd.DataFrame({"close": [10.0], "open": [9.0], "high": [11.0], "low": [8.0], "volume": [100.0]}, index=pd.to_datetime(["2026-12-24"]))
    t = pd.to_datetime(["2026-12-24 15:30", "2026-12-28 09:30", "2026-12-28 10:30"]).tz_localize("America/New_York")
    hours = pd.DataFrame({"Open": [1, 12, 13], "High": [1, 14, 15], "Low": [1, 11, 12], "Close": [1, 13, 14.5], "Volume": [1, 5, 6]}, index=t, dtype=float)
    d = X.from_hours(h, hours)
    assert len(d) == 2 and d.iloc[0].equals(h.iloc[0]) and d.iloc[-1].to_dict() == {"close": 14.5, "open": 12, "high": 15, "low": 11, "volume": 11}
    assert X.from_hours(h, hours.iloc[:0]).equals(h)


def test_late_prices_of_the_main_stocks_are_filled(monkeypatch):
    days = pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28"])
    raw = {f: pd.DataFrame({"A": [1.0, 2, 3], "B": [5.0, 6, np.nan]}, index=days) for f in D.FIELDS}
    t = pd.to_datetime(["2026-12-28 09:30", "2026-12-28 15:30", "2026-12-29 09:30"]).tz_localize("America/New_York")
    monkeypatch.setattr(D.yf, "download", lambda names, **k: pd.concat({"B": pd.DataFrame({f: [7.0, 8, 99] for f in D.FIELDS}, index=t)}, axis=1))
    assert D.fill_late(raw) == 1
    assert raw["Close"]["B"].tolist() == [5, 6, 8] and raw["Volume"]["B"].tolist() == [5, 6, 15] and raw["Close"]["A"].tolist() == [1, 2, 3]
    monkeypatch.setattr(D.yf, "download", lambda *a, **k: pd.DataFrame())
    raw["Close"].iloc[-1, 1] = np.nan
    assert D.fill_late(raw) == 0                                             # nothing to fill with: complete_days then decides


def test_a_day_counts_only_after_the_market_has_closed():
    days = pd.to_datetime(["2026-12-28 00:00", "2026-12-29 09:30"])
    assert D.closed(days, pd.Timestamp("2026-12-29 09:22")).tolist() == [True, False]
    assert D.closed(days, pd.Timestamp("2026-12-29 16:05")).tolist() == [True, False]
    assert D.closed(days, pd.Timestamp("2026-12-29 16:20")).tolist() == [True, True]


def test_latest_price_day_and_previous_close(monkeypatch, store):
    base = pd.DataFrame({"A": np.arange(400.0), "B": 7.0}, index=DAYS - pd.Timedelta(days=7))
    monkeypatch.setattr(D, "load", lambda f="close": base)
    today = DAYS[-1]
    monkeypatch.setattr(D, "_quote", lambda t: (500.0, today, 480.0, DAYS[-2]) if t == "A" else None)
    q = D.live_table(["A", "B"])
    assert tuple(q.loc["A", ["price", "day", "prev"]]) == (500.0, today, 480.0)
    assert q.at["B", "price"] == 7.0 and q.at["B", "day"] == base.index[-1]     # Yahoo down: saved price


@pytest.mark.skipif(not (ROOT / "data/models/latest.parquet").exists(), reason="data/models not built")
@pytest.mark.parametrize("page", ["0_Portfolio", "1_Risk", "2_Forecast", "3_Optimize", "8_Simulation"])
@pytest.mark.parametrize("held", [["MSFT", "ZZFUND", "ZZNEW"], ["ZZFUND"], ["ZZNEW"], ["ZZGONE"]])
def test_pages_with_other_holdings(page, held, monkeypatch, tmp_path):
    at_mod = pytest.importorskip("streamlit.testing.v1")
    sys.path.insert(0, str(ROOT / "app"))
    import common as K
    base = D.load("close")
    ix = base.index[-900:]
    walk = pd.Series(100 * np.exp(np.random.default_rng(1).normal(0, .01, len(ix)).cumsum()), index=ix)
    pd.DataFrame({"ZZFUND": walk, "ZZNEW": pd.Series(5.0, index=ix[-1:])}).to_parquet(tmp_path / "e.parquet")
    (tmp_path / "e.json").write_text('{"ZZFUND":{"source":"ZZFUND","fund":true,"ts":9e9},"ZZNEW":{"source":"ZZNEW","fund":false,"ts":9e9},"ZZGONE":{"source":null,"ts":9e9}}')
    monkeypatch.setattr(X, "CLOSE_FILE", tmp_path / "e.parquet")
    monkeypatch.setattr(X, "INFO_FILE", tmp_path / "e.json")
    monkeypatch.setattr(D, "_quote", lambda t: None)
    monkeypatch.setattr(K, "PORTFOLIO_FILE", tmp_path / "p.csv")
    K.st.cache_data.clear()
    K.st.cache_resource.clear()
    at = at_mod.AppTest.from_file(str(ROOT / f"app/views/{page}.py"), default_timeout=180)
    at.session_state["txns"] = pd.DataFrame({"date": pd.Timestamp("2025-06-02"), "symbol": held, "ticker": held, "side": 1, "qty": 10.0, "price": 90.0})
    at.run()
    K.st.cache_data.clear()
    K.st.cache_resource.clear()
    assert not at.exception, [e.value for e in at.exception]
    if page == "0_Portfolio" and "MSFT" in held:
        t = at.dataframe[0].value
        assert set(t["Stock"]) == set(held)
        assert set(t.loc[t["Stock"] != "MSFT", "Action"]) == {"– No signal"}
    if page in ("1_Risk", "2_Forecast") and "MSFT" in held:
        assert any("ZZNEW" in c.value for c in at.caption)
    if page == "3_Optimize" and "MSFT" in held:
        text = " ".join(m.value for m in at.markdown)
        assert text.count("no view on it") == 2 and "ZZFUND" in text


def test_false_spikes_go_but_real_moves_stay():
    c = pd.Series(100.0, index=DAYS)
    c.iloc[200:] = 45.0                                                            # a real crash that lasts
    c.iloc[100:102] = 1.0                                                          # two days at a wrong level
    out = X.drop_spikes(c)
    assert list(c.index.difference(out.index)) == list(DAYS[100:102])


def test_old_glitches_do_not_ruin_the_forecast():
    from upa import forecast as F
    r = pd.DataFrame({"G": np.random.default_rng(2).normal(0, .01, 1500)})
    r.iloc[10] = 99.0
    sig = pd.DataFrame({"vol_pred_21": np.nan, "vol_63": np.nan, "q50_63": np.nan}, index=["G"])
    assert F.model_view(sig, r)[1]["G"] < .3


def test_every_price_field_is_kept_for_the_simulation(store, monkeypatch):
    _yahoo(monkeypatch, {"GOLD": (100, 0, "Gold ETF")})
    X.update(["GOLD"])
    base = pd.DataFrame({"MSFT": 1.0}, index=DAYS)
    got = {f: X.add_to(base, f)["GOLD"].dropna().iloc[-1] for f in X.FIELDS}
    assert got == pytest.approx({"close": 100, "open": 100, "high": 101, "low": 99, "volume": 1000})


@pytest.mark.skipif(not (ROOT / "data/raw/extra_open.parquet").exists(), reason="run daily.py first")
@pytest.mark.parametrize("mine", [False, True])
def test_simulation_with_funds(mine, monkeypatch, tmp_path):
    at_mod = pytest.importorskip("streamlit.testing.v1")
    sys.path.insert(0, str(ROOT / "app"))
    import common as K
    monkeypatch.setattr(K, "PORTFOLIO_FILE", tmp_path / "p.csv")
    at = at_mod.AppTest.from_file(str(ROOT / "app/views/8_Simulation.py"), default_timeout=180)
    at.session_state["txns"] = pd.DataFrame({"date": pd.Timestamp("2025-06-02"), "symbol": ["GLD", "MSFT"], "ticker": ["GLD", "MSFT"], "side": 1, "qty": 10.0, "price": 90.0})
    at.session_state["sim_mode"] = "Build your own"
    at.session_state["_sim_mode"] = "Build your own"
    at.session_state["sim_mine"] = mine
    at.session_state["sim_stocks"] = X.FUNDS[-3:]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if mine:
        assert any("GLD" in c.value and "MSFT" in c.value for c in at.caption)
    else:
        assert at.multiselect(key="sim_stocks").options[0].startswith("SPY")


def test_history_starts_after_a_split_yahoo_missed():
    c = pd.Series(100.0, index=DAYS)
    c.iloc[250:] = 10.0
    assert X.after_last_jump(c).index[0] == DAYS[250]
    c = pd.Series(100.0, index=DAYS)
    c.iloc[250:] = 50.0                                                            # a bad day, not an error
    assert len(X.after_last_jump(c)) == len(c)


def test_picked_stocks_refresh_once_after_new_prices(store, monkeypatch):
    asked = []
    _yahoo(monkeypatch, {"ZED": (2, 0, "Zed")}, asked)
    X.ensure(["ZED"])
    n = len(asked)
    assert not X.ensure(["ZED"], since=time.time() - 60) and len(asked) == n
    assert X.ensure(["ZED"], since=time.time() + 60) and len(asked) == n + 1
    _yahoo(monkeypatch, {}, asked)
    assert not X.ensure(["ZED"], since=time.time() + 60)                         # down: keeps the old prices, and does not ask on every click
    n = len(asked)
    assert not X.ensure(["ZED"], since=time.time() + 60) and len(asked) == n
    assert X.info()["ZED"]["source"] == "ZED"


def test_us_list(store, monkeypatch):
    import requests
    monkeypatch.setattr(X, "LIST_FILE", store / "us.csv")

    class R:
        def __init__(self, t): self.content = t.encode()
        def raise_for_status(self): pass
    nasdaq = "Symbol|Security Name|Test Issue|ETF\n" + "\n".join(f"A{i}|Company {i} Inc. - Class A Common Stock|N|N" for i in range(3100)) + "\nZTEST|Test|Y|N\nQQQX|Nasdaq ETF|N|Y\nABCW|Abc Inc. - Warrants|N|N\nFile Creation Time: 1|||\n"
    other = "ACT Symbol|Security Name|Test Issue|ETF\nBRK.B|Berkshire Hathaway Inc. Class B Common Stock|N|N\nNA|Na Ltd|N|N\n=BAD()|x|N|N\n"
    monkeypatch.setattr(requests, "get", lambda u, **k: R(nasdaq if "nasdaqlisted" in u else other))
    d = X.directory().set_index("ticker")
    assert d.index[0] == "QQQX" and d["fund"].sum() == 1 and d.at["A1", "name"] == "Company 1 Inc." and d.at["BRK-B", "name"] == "Berkshire Hathaway Inc."
    assert "NA" in d.index and not {"ZTEST", "ABCW", "=BAD()"} & set(d.index)
    monkeypatch.setattr(requests, "get", lambda u, **k: R("<html>blocked</html>"))
    with pytest.raises(Exception):
        X.refresh_directory()
    assert len(X.directory()) == len(d)                                              # the old list stays
    X.LIST_FILE.unlink()
    assert X.directory().empty


def test_choosing_dependable_stocks():
    def m(price=100.0, vol=2e6, days=400, wild=False, locked=False):
        c = pd.Series(price, index=DAYS[-days:])
        if wild:
            c = c * np.where(np.arange(days) % 5 == 0, 1.08, 1.0)
        return X.measure(c, c * (1 if locked else 1.01), c, pd.Series(vol, index=c.index))
    t = pd.DataFrame.from_dict({"GOOD": m(), "BUSIER": m(vol=4e6), "QUIET": m(vol=1e4), "PENNY": m(price=2.0, vol=1e9), "WILD": m(wild=True), "LOCKED": m(locked=True)}, orient="index")
    t["days"] = 800
    t.loc["NEW"] = t.loc["GOOD"].to_dict() | {"days": 200}
    assert list(X.choose(t, 10).index) == ["BUSIER", "GOOD"] and list(X.choose(t, 1).index) == ["BUSIER"]


def test_no_picks_file_is_fine(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "PICKS_FILE", tmp_path / "none.csv")
    assert X.picks() == []


def test_signals_keep_a_rank_given_by_a_bigger_group():
    from upa import signals as SG
    n = 40
    base = pd.DataFrame({c: np.linspace(-.1, .1, n) for c in ("score_21", "score_63", "q50_21", "q50_63", "q10_63", "sma200_gap")}, index=[f"S{i}" for i in range(n)])
    base = base.assign(q90_63=.3, q90_21=.2, log_turnover=20.0)
    assert SG.build_signals(base)["rank_score"].max() == 1
    assert set(SG.build_signals(base.assign(rank_score=.5))["rank_score"]) == {.5}


@pytest.mark.skipif(not (ROOT / "data/models/latest_extra.parquet").exists(), reason="run predict_extra.py first")
def test_outside_companies_in_the_screener_but_never_as_optimize_ideas():
    at_mod = pytest.importorskip("streamlit.testing.v1")
    sys.path.insert(0, str(ROOT / "app"))
    import common as K
    K.st.cache_data.clear()
    sig = K.signals_df()
    out = sig[~sig["sp500"]]
    assert len(out) and out[["symbol", "name", "rank_score", "signal"]].notna().all().all() and sig.index.is_unique
    before = pd.read_parquet(ROOT / "data/models/latest_final.parquet")
    assert (sig.loc[before.index, "signal"] == before["plan_signal"]).all()                      # S&P 500 signals untouched
    at = at_mod.AppTest.from_file(str(ROOT / "app/views/4_Screener.py"), default_timeout=180)
    at.session_state["focus_symbol"] = out["symbol"].iloc[0]
    at.run()
    assert not at.exception and any("Outside the S&P 500" in c.value for c in at.caption)
    at = at_mod.AppTest.from_file(str(ROOT / "app/views/3_Optimize.py"), default_timeout=180)
    at.session_state["txns"] = pd.DataFrame({"date": pd.Timestamp("2025-06-02"), "symbol": ["MSFT"], "ticker": ["MSFT"], "side": 1, "qty": 200.0, "price": 3000.0})
    at.session_state["opt_new"] = 10
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert not [s for s in out["symbol"] if f"<strong>{s}</strong>" in text]
