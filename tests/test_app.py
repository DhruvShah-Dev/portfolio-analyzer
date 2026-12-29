"""Smoke-test every page with three portfolios: with costs and dates, weights only, and none (needs data/ and trained models)."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/strategies/results.json").exists(), reason="data and models not built")
at_mod = pytest.importorskip("streamlit.testing.v1")
PAGES = ["app/Home.py"] + sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "app/views").glob("*.py"))
MINE = [p for p in PAGES if any(k in p for k in ("Portfolio", "Risk", "Forecast", "Optimize", "Factors", "Report"))]


def run(page, txns, monkeypatch, tmp_path):
    from upa import config as C
    import common as K
    monkeypatch.setattr(K, "PORTFOLIO_FILE", tmp_path / "portfolio.csv")       # never touch the user's saved portfolio
    at = at_mod.AppTest.from_file(str(ROOT / page), default_timeout=180)
    at.session_state["txns"] = txns
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_with_sample(page, monkeypatch, tmp_path):
    from upa import portfolio as P
    run(page, P.parse_upload((ROOT / "sample/sample_holdings.csv").read_bytes()), monkeypatch, tmp_path)


@pytest.mark.parametrize("page", MINE)
def test_page_with_weights_only(page, monkeypatch, tmp_path):
    from upa import portfolio as P
    run(page, P.parse_upload(b"Ticker,Weight\nAAPL,50\nQQQ,30\nBRK.B,20\n"), monkeypatch, tmp_path)


@pytest.mark.parametrize("page", PAGES)
def test_page_without_portfolio(page, monkeypatch, tmp_path):
    run(page, None, monkeypatch, tmp_path)


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("section", ["Long term", "Intraday"])
def test_strategy_views(section, details):
    import json
    at = at_mod.AppTest.from_file(str(ROOT / "app/views/7_Strategy.py"), default_timeout=180)
    at.session_state["txns"] = None
    at.session_state["details"] = details
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if section == "Intraday":
        at.segmented_control[0].set_value("Intraday").run()
        assert not at.exception, [e.value for e in at.exception]
        return
    pick = at.selectbox(key="lt_sel" if details else "simple_lt").value
    assert not json.load(open(ROOT / "data/strategies/results.json", encoding="utf-8"))["longterm"]["results"][pick]["own"]     # never opens on our own strategy


@pytest.mark.parametrize("page", ["0_Portfolio", "1_Risk", "2_Forecast", "3_Optimize"])
@pytest.mark.parametrize("case", ["one_stock", "undated", "bought_today", "none"])
def test_portfolio_pages_edge_cases(page, case, monkeypatch, tmp_path):
    import pandas as pd
    import common as K
    monkeypatch.setattr(K, "PORTFOLIO_FILE", tmp_path / "p.csv")             # never touch the user's holdings
    d = {"one_stock": pd.Timestamp("2025-01-06"), "undated": pd.NaT, "bought_today": pd.Timestamp.today().normalize()}
    n = 1 if case == "one_stock" else 2
    at = at_mod.AppTest.from_file(str(ROOT / f"app/views/{page}.py"), default_timeout=180)
    at.session_state["txns"] = None if case == "none" else pd.DataFrame({"date": pd.to_datetime([d[case]] * n), "symbol": ["AAPL", "KO"][:n], "ticker": ["AAPL", "KO"][:n], "side": 1, "qty": 10.0, "price": 300.0})
    _ok(at.run())


def _optimize(txns):
    at = at_mod.AppTest.from_file(str(ROOT / "app/views/3_Optimize.py"), default_timeout=180)
    at.session_state["txns"] = txns
    return _ok(at.run())


def test_optimize_every_choice():
    from upa import portfolio as P
    at = _optimize(P.parse_upload((ROOT / "sample/sample_holdings.csv").read_bytes()))
    page = lambda: " ".join(m.value for m in at.markdown)
    assert "Half way" in page() and "not advice" in page()
    for goal in ("calm", "balanced", "return"):
        _ok(at.segmented_control(key="opt_goal").set_value(goal).run())
        for step in (0.25, 1.0, 0.5):
            _ok(at.segmented_control(key="opt_step").set_value(step).run())
    for n in (0, 10):
        _ok(at.slider(key="opt_new").set_value(n).run())
    for w in (5, 50):
        _ok(at.slider(key="opt_max").set_value(w).run())
    _ok(at.number_input(key="opt_cash").set_value(5_000).run())
    _ok(at.radio(key="opt_view").set_value("Past prices").run())


def test_optimize_never_adds_to_a_stock_marked_sell():
    """Holds one stock the Screener marks SELL (tiny) and one it does not: the first may be kept or cut, never bought."""
    import re

    import pandas as pd
    import common as K
    sig = K.signals_df()
    weak, ok = sig.index[(sig["signal"] == "SELL") & (sig["vol_63"].notna())][0], sig.index[sig["signal"] == "HOLD"][0]
    tx = pd.DataFrame({"date": pd.to_datetime(["2025-01-06"] * 2), "symbol": [weak, ok], "ticker": [weak, ok], "side": 1, "qty": [max(1, 500 // sig.at[weak, "close"]), 10_000 // sig.at[ok, "close"]], "price": 100.0})
    at = _optimize(tx)
    for goal in ("return", "calm", "balanced"):
        _ok(at.segmented_control(key="opt_goal").set_value(goal).run())
        _ok(at.segmented_control(key="opt_step").set_value(1.0).run())
        rows = re.findall(r"<strong>(.*?)</strong><span class=\"do.*?\">(\w+)", " ".join(m.value for m in at.markdown))
        assert sorted(n for n, _ in rows) == sorted(set(n for n, _ in rows)) and {weak, ok} <= {n for n, _ in rows}      # each stock appears once
        assert dict(rows)[weak] != "Buy"


def _rows(at) -> dict:
    import re
    return dict(re.findall(r"<strong>(.*?)</strong><span class=\"do.*?\">(\w+)", " ".join(m.value for m in at.markdown)))


def test_optimize_keeps_winners_and_sells_what_you_tick():
    """A winner far over the limit, a loser marked SELL that is too small to sell in parts, and one stock ticked under 'Also sell'."""
    import pandas as pd
    import common as K
    sig = K.signals_df()
    px, old = K.close().iloc[-1], sig["vol_63"].notna()
    weak = next(t for t in sig.index[(sig["signal"] == "SELL") & old] if 20 < px[t] < 400)
    win, out = sig.index[(sig["signal"] == "HOLD") & old & sig["sp500"]][:2]
    tx = pd.DataFrame({"date": pd.to_datetime(["2025-01-06"] * 3), "symbol": [t for t in (win, weak, out)], "ticker": [win, weak, out], "side": 1,
                       "qty": [40_000 // px[win], 450 // px[weak] + 1, 2000 // px[out] + 1], "price": [px[win] / 3, px[weak] * 2, px[out] * 2]})
    at = _optimize(tx)
    for step in (0.25, 0.5, 1.0):
        _ok(at.segmented_control(key="opt_step").set_value(step).run())
        assert _rows(at)[win] != "Sell" and _rows(at)[weak] == "Sell"
    _ok(at.multiselect(key="opt_out").set_value([out]).run())
    assert _rows(at)[out] == "Sell"
    for place in ("fund", "cash", "stocks"):
        _ok(at.selectbox(key="opt_place").set_value(place).run())
        bought = [k for k, v in _rows(at).items() if v == "Buy"]
        assert bought == {"fund": ["VOO"], "cash": []}.get(place, bought)
    _ok(at.multiselect(key="opt_out").set_value([win, weak, out]).run())                       # everything goes
    assert [_rows(at)[t] for t in (win, weak, out)] == ["Sell"] * 3
    _ok(at.slider(key="opt_new").set_value(0).run())
    _ok(at.multiselect(key="opt_out").set_value([]).run())
    _ok(at.toggle(key="opt_keep").set_value(False).run())
    _ok(at.segmented_control(key="opt_goal").set_value("calm").run())
    assert _rows(at)[win] == "Sell"                                                       # over the limit, and no longer protected


@pytest.mark.parametrize("page", ["0_Portfolio", "3_Optimize", "4_Screener"])
def test_pages_work_without_health_or_reasons(page, monkeypatch):
    import pandas as pd
    import streamlit as st
    from upa import portfolio as P
    import common as K
    st.cache_data.clear()
    monkeypatch.setattr(K.H, "FILE", ROOT / "data/none.parquet")
    monkeypatch.setattr(K, "why_df", lambda: pd.DataFrame())
    at = at_mod.AppTest.from_file(str(ROOT / f"app/views/{page}.py"), default_timeout=180)
    at.session_state["txns"] = P.parse_upload((ROOT / "sample/sample_holdings.csv").read_bytes())
    _ok(at.run())
    st.cache_data.clear()


def test_every_chart_and_section_has_an_explanation():
    import re
    from help_text import HELP
    for f in (ROOT / "app/views").glob("*.py"):
        src = f.read_text(encoding="utf-8")
        compile(src, f.name, "exec")                                        # AppTest shows a page that cannot be read as an empty one, without an error
        for k in re.findall(r'K\.show\(.*?key="(\w+)"\)', src) + re.findall(r'K\.section\("([^"]+)"(?:, anchor=None)?\)', src):
            assert k in HELP or k == "gaps", (f.name, k)                    # "gaps" sits under a section that has one


def test_screener_shows_the_chosen_stock():
    at = _ok(at_mod.AppTest.from_file(str(ROOT / "app/views/4_Screener.py"), default_timeout=180).run())
    for sym in ("AAPL", "KO"):                                               # what a row click or the Portfolio page sets
        at.session_state["focus_symbol"] = sym
        assert _ok(at.run()).selectbox(key="scr_pick").value == sym
    assert _ok(at.multiselect[0].set_value([]).run()).selectbox(key="scr_pick").value == "KO"      # still there after a filter change


def test_track_record_follows_every_call():
    from upa import track as TR
    if not TR.TEST_FILE.exists():
        pytest.skip("no recorded calls")
    at = _ok(at_mod.AppTest.from_file(str(ROOT / "app/views/6_Track_Record.py"), default_timeout=180).run())
    for period in at.segmented_control(key="trk_period").options:
        _ok(at.segmented_control(key="trk_period").set_value(period).run())
        for on in (True, False):
            _ok(at.toggle(key="trk_limit").set_value(on).run())
    for state in ("Held", "Sold", "Not bought", "All"):
        _ok(at.segmented_control(key="trk_state").set_value(state).run())
    _ok(at.text_input(key="trk_q").set_value("no such (stock").run())


@pytest.mark.parametrize("page", ["5_Scorecard", "6_Track_Record"])
def test_model_pages_every_view(page):
    at = at_mod.AppTest.from_file(str(ROOT / f"app/views/{page}.py"), default_timeout=180)
    if page[0] == "6":
        at.session_state["trk_view"] = "How accurate?"
    at = _ok(at.run())
    opts = ["all", "holdout"] if page[0] == "5" else ["1 week", "3 months"]
    if page[0] == "5" and not (ROOT / "data/models/timing.json").exists():
        opts = []                                                        # the period choice needs the optional timing backtest
    for opt in opts:
        _ok(at.segmented_control[0 if page[0] == "5" else 1].set_value(opt).run())
    _ok(at.toggle[0].set_value(True).run())


@pytest.fixture
def sim(monkeypatch, tmp_path):
    from upa import simulate as S
    monkeypatch.setattr(S, "SAVE_FILE", tmp_path / "s.json")            # never touch the user's saved strategies
    at = at_mod.AppTest.from_file(str(ROOT / "app/views/8_Simulation.py"), default_timeout=180)
    at.session_state["txns"] = None
    return at


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_simulation_every_ready_made(sim):
    _ok(sim.run())
    for k in ("faber", "rsi2", "dual_momentum"):
        _ok(sim.selectbox(key="sim_ready").set_value(k).run())
    _ok(sim.number_input(key="sim_amount").set_value(1000).run())


def test_simulation_build_your_own(sim):
    import datetime as dt
    sim.session_state["sim_mode"] = "Build your own"
    _ok(sim.run())
    for b in [x for x in sim.button if x.key and x.key.startswith("ex_")]:
        _ok(sim.button(key=b.key).click().run())
    for r in list(sim.session_state["sim_rules"]):                        # no rules left: just holding
        _ok(sim.button(key=f"x{r['id']}").click().run())
    assert sim.session_state["sim_rules"] == []
    for i in range(10):
        _ok([b for b in sim.button if b.label == "+ Add rule"][0].click().run())
    assert [b for b in sim.button if b.label == "+ Add rule"][0].disabled
    _ok(sim.selectbox(key="sim_re").set_value("fall").run())
    _ok(sim.multiselect(key="sim_stocks").set_value(["MSFT", "INTC", "NVR"]).run())
    _ok(sim.multiselect(key="sim_stocks").set_value([]).run())
    assert "at least one stock" in sim.info[0].value
    _ok(sim.multiselect(key="sim_stocks").set_value(["MSFT"]).run())
    _ok(sim.date_input(key="sim_from").set_value(sim.session_state["sim_to"]).run())
    assert "before the end" in sim.warning[0].value
    _ok(sim.date_input(key="sim_from").set_value(sim.session_state["sim_to"] - dt.timedelta(days=9)).run())
    assert "longer period" in sim.warning[0].value


def test_simulation_saves_and_uses_portfolio(sim):
    from upa import portfolio as P
    from upa import simulate as S
    sim.session_state["txns"] = P.parse_upload((ROOT / "sample/sample_holdings.csv").read_bytes())
    sim.session_state["sim_mode"] = "Build your own"
    _ok(sim.run())
    _ok(sim.checkbox(key="sim_mine").check().run())
    _ok(sim.text_input(key="sim_name").set_value("<b>My plan</b>").run())
    _ok([b for b in sim.button if b.label == "Save"][0].click().run())
    assert list(S.load_saved()[0]) == ["bMy planb"]
    _ok(sim.run())
    _ok([b for b in sim.button if b.label == "Load"][0].click().run())
    _ok([b for b in sim.button if b.label == "Delete"][0].click().run())
    assert S.load_saved()[0] == {}


def test_terms_need_every_box(monkeypatch, tmp_path):
    import common as K
    monkeypatch.delenv("UPA_SKIP_TERMS", raising=False)
    monkeypatch.setattr(K, "TERMS_FILE", tmp_path / "t")
    at = _ok(at_mod.AppTest.from_file(str(ROOT / "app/views/4_Screener.py"), default_timeout=180).run())
    assert len(at.checkbox) == 3 and at.button[0].disabled and not at.dataframe          # nothing is shown before acceptance
    for i in range(3):
        assert at.button[0].disabled
        _ok(at.checkbox[i].check().run())
    _ok(at.button[0].click().run())
    assert at.dataframe and (tmp_path / "t").read_text().startswith(K.TERMS_VERSION)
    assert f"Version {K.TERMS_VERSION}." in (ROOT / "TERMS.md").read_text(encoding="utf-8")


def test_simulation_goes_back_before_2016_and_spy(sim):
    import datetime as dt
    from upa import history as HI
    if not HI.done().get("KO"):
        pytest.skip("run update_history.py first")
    sim.session_state["sim_mode"] = "Build your own"
    sim.session_state["sim_stocks"] = ["KO"]
    _ok(sim.run())
    assert sim.date_input(key="sim_from").min == dt.date(1962, 1, 2)
    _ok(sim.date_input(key="sim_from").set_value(dt.date(1962, 1, 2)).run())
    assert "from 1993" in " ".join(m.value for m in sim.markdown)                  # SPY did not exist yet
    _ok(sim.multiselect(key="sim_stocks").set_value(["NVDA"]).run())                 # a younger stock moves the start forward
    assert sim.session_state["sim_from"] == dt.date(1999, 1, 22)
    assert "from 1993" not in " ".join(m.value for m in sim.markdown)
    _ok(sim.segmented_control(key="sim_mode").set_value("Ready-made").run())
    assert sim.session_state["sim_from"] >= dt.date(2017, 1, 1)
