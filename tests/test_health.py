"""Company health rules on hand-made companies, and the measured reasons on a toy model."""
import time

import numpy as np
import pandas as pd
import pytest

from upa import health as H

GOOD = {"trailingPE": 20, "profitMargins": .1, "revenueGrowth": .2, "debtToEquity": 40, "operatingCashflow": 5e9, "returnOnEquity": .18, "bookValue": 100, "sector": "Energy", "mostRecentQuarter": 1790726400}
grade = lambda **k: H.verdict(H.parse(GOOD | k))


@pytest.mark.parametrize("change,want", [
    ({}, ("Strong", "")), ({"revenueGrowth": -.1}, ("Mixed", "")), ({"returnOnEquity": .05}, ("Mixed", "")), ({"debtToEquity": 150}, ("Mixed", "")),
    ({"debtToEquity": 250}, ("Weak", "heavy debt")), ({"profitMargins": -.02}, ("Weak", "loses money")), ({"bookValue": -5}, ("Weak", "owes more than it owns")),
    ({"debtToEquity": 700, "operatingCashflow": -9e9, "sector": "Financial Services"}, ("Strong", "")),            # a lender's debt is its business
    ({"debtToEquity": None, "operatingCashflow": None}, ("Strong", "")),
    ({"debtToEquity": None, "operatingCashflow": None, "revenueGrowth": None}, ("", "")),                          # only two checks: no verdict
])
def test_verdicts(change, want):
    assert grade(**change) == want


def test_parse():
    r = H.parse(GOOD)
    assert r["debt_equity"] == .4 and r["pe"] == 20 and str(r["quarter"].date()) == "2026-09-30"
    assert H.parse({"quoteType": "ETF", "trailingPE": 22}) is None and H.parse({}) is None                         # funds have no company data
    assert np.isnan(H.parse(GOOD | {"trailingPE": -8})["pe"]) and np.isnan(H.parse(GOOD | {"trailingPE": "Infinity"})["pe"])
    assert np.isnan(H.parse(GOOD | {"financialCurrency": "TWD", "currency": "USD"})["pe"])
    assert H.parse({k: v for k, v in GOOD.items() if k != "debtToEquity"} | {"totalDebt": 0})["debt_equity"] == 0


def test_update_keeps_old_numbers_when_yahoo_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "FILE", tmp_path / "h.parquet")
    assert H.load().empty
    names = [f"S{i}" for i in range(30)]
    asked = []
    monkeypatch.setattr(H, "_one", lambda t: asked.append(t) or H.parse(GOOD))
    H.update(names)
    assert len(H.load()) == 30 and H.load()["sector_pe"].eq(20).all()
    asked.clear(); H.update(names)
    assert asked == []                                                                                           # fresh: nothing downloaded
    monkeypatch.setattr(time, "time", lambda t=time.time(): t + 8 * 86400)
    before = H.FILE.read_bytes()
    monkeypatch.setattr(H, "_one", lambda t: None)
    assert "kept" in H.update(names) and H.FILE.read_bytes() == before
    monkeypatch.setattr(H, "_one", lambda t: None if t == "S3" else H.parse(GOOD | {"profitMargins": -.5}))
    H.update(names)
    d = H.load()
    assert len(d) == 30 and d.at["S3", "health"] == "Strong" and d.at["S4", "health"] == "Weak"


def test_explain_puts_the_effect_on_the_facts_the_model_uses():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from upa.dl import dataset as DS
    from upa.dl import nets
    from upa.dl import train as TR
    feats = [f for g in TR.GROUPS.values() for f in g]
    n, days = 80, DS.WINDOW + 5
    x = torch.randn(days, n, len(feats))
    d = SimpleNamespace(dates=pd.date_range("2025-01-01", periods=days), ok=torch.ones(days, n, dtype=torch.bool), tickers=np.array([f"S{i}" for i in range(n)]), X=x, feats=feats, device="cpu", vscale=torch.ones(days, n))
    j = feats.index("sma200_gap")

    class Toy(torch.nn.Module):
        def forward(self, w):
            return w[:, -1, j:j + 1].repeat(1, nets.N_OUT)
    before = x.clone()
    e = TR.explain(d, {"gru": [Toy()]})
    assert torch.equal(d.X, before) and (e.drop(columns="trend").abs() < 1e-9).all().all()
    assert np.corrcoef(e["trend"].rank(), x[-1, :, j].numpy().argsort().argsort())[0, 1] > .99


def test_every_ranking_fact_belongs_to_exactly_one_group():
    pytest.importorskip("torch")
    import json

    from upa import config as C
    from upa.dl import dataset as DS
    from upa.dl import train as TR
    names = [f for g in TR.GROUPS.values() for f in g]
    assert len(names) == len(set(names))
    if not (C.RAW / "features.json").exists():
        pytest.skip("no features built")
    assert set(names) == {f for f in json.load(open(C.RAW / "features.json")) if not DS.is_market(f)}          # market facts are the same for every stock
