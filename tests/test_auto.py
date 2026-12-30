"""Automatic updates: when they run, and that good prices are never lost. No internet needed."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from upa import data as D

ROOT = Path(__file__).resolve().parent.parent


def _script(name):
    s = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


A = _script("auto")
DAYS = pd.bdate_range("2026-11-02", periods=30)


@pytest.fixture
def raw_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(D.C, "RAW", tmp_path)
    return tmp_path


def _prices(n=40, level=100.0):
    c = pd.DataFrame({f"T{i}": level + i + np.arange(len(DAYS)) for i in range(n)}, index=DAYS, dtype=float)
    return {"Open": c.copy(), "High": c + 1, "Low": c - 1, "Close": c.copy(), "Volume": c * 0 + 1000}


def _save(raw):
    D.save_all({f.lower(): x for f, x in raw.items()})


def test_prices_yahoo_takes_back_are_kept_at_todays_level(raw_dir):
    _save(_prices())
    raw = {f: x / (1 if f == "Volume" else 2) for f, x in _prices().items()}             # a 2-for-1 split since the last update
    for f in raw:
        raw[f].loc[DAYS[-1], ["T0", "T1"]] = np.nan                                      # two stocks lose the newest day
        raw[f] = raw[f].drop(index=DAYS[-3])                                             # everyone loses another
    assert D.keep_saved(raw) == 42
    want = _prices()["Close"] / 2
    assert raw["Close"].loc[DAYS[-1], "T1"] == pytest.approx(want.loc[DAYS[-1], "T1"])
    assert np.allclose(raw["Close"].loc[DAYS[-3]], want.loc[DAYS[-3]]) and raw["Volume"].loc[DAYS[-3], "T5"] == 1000
    assert raw["Close"].index.is_monotonic_increasing and len(raw["Close"]) == len(DAYS)


def test_prices_carried_forward_are_not_mistaken_for_real_ones(raw_dir):
    old = _prices()
    for f in ("Open", "High", "Low", "Volume"):
        old[f].loc[DAYS[-1], "T0"] = np.nan                                              # only the close was carried into that day
    _save(old)
    raw = _prices()
    for f in raw:
        raw[f].loc[DAYS[-1], "T0"] = np.nan
    assert D.keep_saved(raw) == 0 and np.isnan(raw["Close"].loc[DAYS[-1], "T0"])


def test_a_short_download_never_replaces_good_prices(raw_dir):
    _save(_prices(40))
    with pytest.raises(SystemExit, match="only 30 of 40"):
        _save(_prices(30))
    assert pd.read_parquet(raw_dir / "close.parquet").shape[1] == 40 and not list(raw_dir.glob("*.tmp"))


def test_when_an_update_is_needed():
    d1, d2 = DAYS[-2], DAYS[-1]
    part = {"day": str(d2.date()), "share": .9}
    assert A.needed(d2, d1, .99, {}, 0) == "new day"
    assert A.needed(d2, d2, 1.0, {}, 0) == ""                                            # complete, or a holiday
    assert A.needed(d2, d2, .99, part, 0) and not A.needed(d2, d2, .9, part, 0)
    assert A.needed(d2, d2, 1.0, {}, .10) == "prices were corrected"
    a = pd.DataFrame({"X": [1.0], "Y": [2.0], "Z": [np.nan]}, index=[d2])
    assert A.changed(a, a.assign(Y=2.1), d2) == .5 and A.share(a, d2) == pytest.approx(2 / 3) and A.share(a, d1) == 0


@pytest.fixture
def runner(monkeypatch, tmp_path):
    """A pretend Yahoo and a pretend daily update."""
    w = {"saved": DAYS[-2], "have": [1.0], "ran": 0, "slept": 0, "told": [], "works": True}
    cols = [f"T{i}" for i in range(100)]
    monkeypatch.setattr(A, "STATE", tmp_path / "auto.json")
    monkeypatch.setattr(A, "LOG_FILE", tmp_path / "auto.log")
    monkeypatch.setattr(A, "lock", lambda wait=0: open(tmp_path / "lock", "a+"))
    monkeypatch.setattr(A, "notify", w["told"].append)
    monkeypatch.setattr(A.time, "sleep", lambda s: w.__setitem__("slept", w["slept"] + 1))
    monkeypatch.setattr(A.D, "recent_sessions", lambda: DAYS)
    monkeypatch.setattr(A.D, "last_data_date", lambda: w["saved"])
    monkeypatch.setattr(A.D, "load", lambda f="close": pd.DataFrame(1.0, index=DAYS, columns=cols))

    def now():
        s = w["have"].pop(0) if len(w["have"]) > 1 else w["have"][0]
        if s is None:
            raise ConnectionError("no internet")
        return pd.DataFrame([[1.0 if i < s * 100 else np.nan for i in range(100)]], index=[DAYS[-1]], columns=cols)

    def daily():
        w["ran"] += 1
        if w["works"]:
            w["saved"] = DAYS[-1]
        return w["works"]
    monkeypatch.setattr(A, "yahoo_now", now)
    monkeypatch.setattr(A, "run_daily", daily)
    return w


def test_waits_for_yahoo_then_updates_once(runner):
    runner["have"] = [None, .3, 1.0]
    assert A.main("main") == 0 and runner["ran"] == 1 and runner["slept"] == 2 and not runner["told"]
    assert A.main("check") == 0 and runner["ran"] == 1                                   # nothing new: the check leaves it alone


def test_a_late_yahoo_gives_a_first_version_and_the_check_completes_it(runner):
    runner["have"] = [.4]
    assert A.main("main") == 0 and runner["ran"] == 1 and runner["slept"] == A.TRIES - 1
    runner["have"] = [1.0]
    assert A.main("check") == 0 and runner["ran"] == 2
    assert A.main("check") == 0 and runner["ran"] == 2


def test_the_check_does_not_wait_past_the_opening(runner):
    runner["have"] = [.6]
    assert A.main("check") == 0 and runner["ran"] == 1 and runner["slept"] == 0


def test_a_failing_update_is_reported(runner):
    runner["works"] = False
    assert A.main("main") == 1 and runner["ran"] == A.TRIES and len(runner["told"]) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_only_one_update_at_a_time(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "LOCK", tmp_path / "x.lock")
    first = A.lock(0)
    assert first and A.lock(0) is None
    first.close()
    second = A.lock(0)
    assert second
    second.close()


# ------------------------------------------------------------------ the timing log on GitHub
def test_timing_log_suggests_the_first_time_that_is_nearly_always_ready():
    Y = _script("yahoo_timing")
    rows = [dict(checked_utc="2026-12-01 00:00", market="US", day=str(d.date()), hours_after_close=h, asked=20, have=n, final=n)
            for i, d in enumerate(DAYS[:20]) for h, n in ((1.0, 20 if i % 2 else 3), (3.1, 20), (8.0, 20 if i else 0))]
    log = pd.DataFrame(rows, columns=Y.COLS)
    assert Y.best_time(log)[0] == 3.0
    text = Y.summary(log)
    assert "Suggestion: 3 hours" in text and "vanished on 1 of them" in text and "0 of 15" in text      # India has nothing yet


def test_timing_check_skips_an_open_market_and_counts_the_day(monkeypatch):
    Y = _script("yahoo_timing")
    close = pd.Timestamp("2026-12-28 21:00", tz="UTC")
    h = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-12-24", "2026-12-28"]).tz_localize("America/New_York"))
    monkeypatch.setattr(Y, "look", lambda t: (h if t != "TSLA" else h.iloc[:1], close, 2.0))
    assert Y.check("US", close + pd.Timedelta(minutes=10)) is None and Y.check("US", close + pd.Timedelta(hours=40)) is None
    r = Y.check("US", close + pd.Timedelta(hours=2))
    assert (r["day"], r["asked"], r["have"], r["final"], r["hours_after_close"]) == ("2026-12-28", 40, 39, 39, 2.0)
