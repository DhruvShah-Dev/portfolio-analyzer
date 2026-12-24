"""Smoke-test every page with three portfolios: with costs and dates, weights only, and none (needs data/ and trained models)."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/strategies/results.json").exists(), reason="data and models not built")
at_mod = pytest.importorskip("streamlit.testing.v1")
PAGES = ["Home.py"] + sorted(str(p.relative_to(ROOT).as_posix()) for p in (ROOT / "pages").glob("*.py"))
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


def test_both_strategy_sections(monkeypatch, tmp_path):
    at = run("pages/7_Strategy.py", None, monkeypatch, tmp_path)
    at.session_state["Section"] = "Long term"
    at.segmented_control[0].set_value("Long term").run() if hasattr(at, "segmented_control") else at.button_group[0].set_value(["Long term"]).run()
    assert not at.exception, [e.value for e in at.exception]
