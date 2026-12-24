import io

import pandas as pd
import pytest

from upa import portfolio as P
from upa import safeio


def _csv(rows):
    return ("symbol,quantity,price\n" + "\n".join(rows)).encode()


def test_upload_drops_markup_and_formula_symbols():
    out = P.parse_upload(_csv(["AAPL,10,120", "<script>alert(1)</script>,5,100", "=HYPERLINK(\"x\"),1,1", "MSFT,2,350"]))
    assert set(out["symbol"]) == {"AAPL", "MSFT"}


def test_upload_limits():
    with pytest.raises(ValueError):
        P.parse_upload(b"x" * (P.MAX_UPLOAD_BYTES + 1))
    with pytest.raises(ValueError):
        P.parse_upload(_csv(["AAPL,1e12,100", "MSFT,1,1e9"]))                       # absurd quantity and price
    with pytest.raises(ValueError):
        P.parse_upload(b"\x00\x01\x02 not a csv at all")
    with pytest.raises(ValueError):
        P.parse_upload(_csv(["<b>x</b>,1,1"]))


def test_csv_export_neutralises_formulas():
    df = pd.DataFrame({"symbol": ["=1+1", "+cmd", "@SUM(A1)", "-2", "TCS"], "qty": [1, 2, 3, 4, 5]})
    out = P.csv_safe(df)
    assert all(not s.startswith(P.FORMULA_START) for s in out["symbol"])
    assert out["symbol"].iloc[-1] == "TCS"


def test_model_file_tamper_is_refused(tmp_path):
    f = tmp_path / "m.joblib"
    safeio.dump({"a": 1}, f)
    assert safeio.load(f) == {"a": 1}
    f.write_bytes(f.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError):
        safeio.load(f)


def test_unstamped_file_is_stamped_once(tmp_path):
    import joblib
    f = tmp_path / "old.joblib"
    joblib.dump([1, 2], f)
    with pytest.warns(UserWarning):
        assert safeio.load(f) == [1, 2]
    assert (tmp_path / "old.joblib.sha256").exists()


def test_dates_are_iso_or_month_first():
    s = pd.Series(["2024-03-12", "2023-11-20", "03/12/2024", "20-Nov-2023"])
    d = P.parse_dates(s)
    assert d[0] == pd.Timestamp("2024-03-12") and d[1] == pd.Timestamp("2023-11-20")
    assert d[2] == pd.Timestamp("2024-03-12") and d[3] == pd.Timestamp("2023-11-20")


def test_xirr_is_nan_when_any_row_is_undated():
    t = pd.DataFrame({"date": [pd.Timestamp("2024-01-01"), pd.NaT], "symbol": ["A", "B"], "side": [1, 1], "qty": [1, 1], "price": [100.0, 100.0], "ticker": ["A", "B"]})
    assert P.portfolio_xirr(t, 250.0, pd.Timestamp("2025-01-01")) != P.portfolio_xirr(t, 250.0, pd.Timestamp("2025-01-01"))  # NaN


def test_split_adjustment_restates_old_trades():
    t = pd.DataFrame({"date": [pd.Timestamp("2023-11-20"), pd.Timestamp("2025-10-01")], "symbol": ["X", "X"], "side": [1, 1], "qty": [60, 10],
                      "price": [1520.0, 800.0], "ticker": ["X", "X"]})
    out = P.adjust_for_splits(t, {"X": pd.Series({pd.Timestamp("2025-08-26"): 2.0})})
    assert out["qty"].tolist() == [120, 10] and out["price"].tolist() == [760.0, 800.0]
