"""Prices from before 2016: stored apart, joined at the right level. No internet needed."""
import numpy as np
import pandas as pd
import pytest

from upa import history as HI

OLD = pd.bdate_range("2014-01-01", "2016-02-12")
NOW = pd.bdate_range("2016-01-04", "2016-12-30")


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(HI.C, "RAW", tmp_path)
    return tmp_path


def _bars(ix, price):
    p = pd.Series(price, index=ix, dtype=float)
    return pd.DataFrame({"Open": p, "High": p * 1.01, "Low": p * .99, "Close": p, "Volume": 1000.0})


def _yahoo(monkeypatch, listings, asked):
    import yfinance

    def download(tickers, **k):
        asked.append(list(tickers))
        return pd.concat({t: listings[t] for t in tickers if t in listings}, axis=1) if set(tickers) & set(listings) else pd.DataFrame()
    monkeypatch.setattr(yfinance, "download", download)


def _recent(**prices):
    c = pd.DataFrame({t: pd.Series(p, index=NOW, dtype=float) for t, p in prices.items()})
    return {f: c * (1000 if f == "volume" else 1) for f in HI.FIELDS}


def test_downloaded_once_and_young_stocks_are_not_asked_again(store, monkeypatch):
    asked = []
    _yahoo(monkeypatch, {"OLD": _bars(OLD, 10), "NEW": _bars(OLD[-10:], 5)}, asked)
    assert HI.update(["OLD", "NEW", "DOWN"], pause=0) == 1
    assert HI.done() == {"OLD": "2014-01-01", "NEW": ""}
    HI.update(["OLD", "NEW", "DOWN"], pause=0)
    assert asked[-1] == ["DOWN"]                                       # a failed request is tried again
    HI.mark_young(pd.Series({"DOWN": pd.Timestamp("2020-05-01")}))
    n = len(asked)
    HI.update(["OLD", "NEW", "DOWN"], pause=0)
    assert len(asked) == n


def test_old_prices_join_without_a_step_after_a_split(store, monkeypatch):
    _yahoo(monkeypatch, {"A": _bars(OLD, np.linspace(50, 100, len(OLD)))}, [])
    HI.update(["A"], pause=0)
    was = pd.Series(np.linspace(50, 100, len(OLD)), index=OLD)
    now = _recent(A=(was / 2).reindex(NOW).ffill())                    # split 2-for-1 since the download
    out = HI.extend(now)
    assert out["close"].index[0] == OLD[0] and out["close"].index.is_unique and out["close"].index.is_monotonic_increasing
    assert out["close"]["A"].pct_change().abs().max() < .02 and out["close"]["A"].iloc[0] == pytest.approx(25, rel=1e-4)
    pd.testing.assert_frame_equal(out["close"].loc[NOW], now["close"], check_freq=False)      # prices since 2016 stay as they are


def test_nothing_changes_without_old_prices(store, monkeypatch):
    now = _recent(A=10, B=20)
    assert HI.extend(now)["close"].equals(now["close"])
    _yahoo(monkeypatch, {"A": _bars(OLD, 10)}, [])
    HI.update(["A"], pause=0)
    out = HI.extend({"close": now["close"]})
    assert list(out) == ["close"] and out["close"]["B"].first_valid_index() == NOW[0] and out["close"]["A"].iloc[0] == pytest.approx(10)


def test_prices_cut_at_a_missed_split_get_no_old_prices(store, monkeypatch):
    _yahoo(monkeypatch, {"A": _bars(OLD, 10)}, [])
    HI.update(["A"], pause=0)
    now = _recent(A=10)
    now = {f: x.mask(np.repeat((x.index < "2016-06-01")[:, None], x.shape[1], 1)) for f, x in now.items()}
    assert HI.extend(now)["close"]["A"].first_valid_index() == pd.Timestamp("2016-06-01")


def test_clean_fills_missing_openings_and_drops_what_is_before_a_missed_split():
    h = _bars(OLD, 100).rename(columns=str.lower)
    h.loc[OLD[:50], ["open", "high", "low"]] = 0                       # Yahoo has no opening price for the oldest years
    out = HI.clean(h)
    assert (out[["open", "high", "low"]] == 100).loc[OLD[1:50]].all().all()
    h["close"] = np.where(np.arange(len(OLD)) < 200, 1000.0, 100.0)
    assert HI.clean(h).index[0] == OLD[200]


def test_models_keep_their_2016_start():
    from upa import data as D
    if not D.data_ready():
        pytest.skip("no prices")
    assert D.load("close").index[0] >= pd.Timestamp("2016-01-01") and D.load_market().index[0] >= pd.Timestamp("2016-01-01")
