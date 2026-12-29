"""Plain-language results for the simple Strategy view: what money became, the worst fall, and a one-phrase verdict."""
from __future__ import annotations

import pandas as pd

RECENT = pd.Timestamp("2025-01-01")
TUNED_ON_TEST = {"alpha_top25", "alpha_timing"}          # their models were partly tuned on the test years, so no verdict is fair

# One plain sentence per strategy, used by the Strategy and Simulation pages
PLAIN = {
    "momentum": "Buys the past year's strongest stocks, once a month.",
    "high52": "Buys stocks close to their highest price of the past year.",
    "lowvol": "Holds the calmest stocks, the ones whose prices move least.",
    "reversal": "Buys last week's biggest losers, hoping they bounce back.",
    "rsi2": "Buys good stocks after a sharp dip and sells on the bounce.",
    "turtle": "Buys when a price passes its recent high, sells at a recent low.",
    "trend_template": "Buys steadily rising stocks near their yearly high.",
    "dual_momentum": "Buys the strongest stocks, or holds cash in weak markets.",
    "faber": "Holds the whole market while it is rising, cash when it is not.",
    "alpha_top25": "Buys our model's 25 favourite stocks, once a month.",
    "alpha_timing": "Same model, but sells falling stocks early.",
    "alpha_multi": "Splits the money across the nine well-known strategies.",
    "ew500": "Same amount in every actively traded S&P 500 stock.",
    "spy": "Holds the 500 biggest US companies in one fund, dividends included.",
    "orb": "Follows the price when it breaks out of the first hour's range.",
    "vwap": "Bets that a price far from the day's average will come back to it.",
    "gapfill": "Bets that a big jump at the open will reverse.",
    "gapgo": "Bets that a big jump at the open will continue.",
    "intramom": "Bets that the last hour will move the same way as the first.",
    "alpha_ml": "Our model predicts the day from its first two hours.",
}


def growth(returns: pd.Series, start, amount: float = 10_000) -> dict:
    """Money path from `start`: final value and the worst fall from a high (peak and trough in money, fall as a negative fraction)."""
    r = returns.dropna()
    r = r[r.index >= pd.Timestamp(start)]
    path = (1 + r).cumprod() * amount
    if path.empty:
        return {"path": path, "final": amount, "fall": 0.0, "peak": amount, "trough": amount}
    high = path.cummax().clip(lower=amount)              # the starting amount counts as a high
    dd = path / high - 1
    low = dd.idxmin()
    return {"path": path, "final": float(path.iloc[-1]), "fall": float(dd.min()), "peak": float(high[low]), "trough": float(path[low])}


def verdict(key: str, final: float, recent: float, base_final: float, base_recent: float, amount: float = 10_000) -> str:
    """`base` is every liquid stock held equally, a harder and fairer yardstick than SPY (it shares the survivorship flattery)."""
    if key in TUNED_ON_TEST:
        return "Not a fair test"
    if final < amount:
        return "Lost money"
    if final <= base_final:
        return "Behind the market"
    return "Beat the market" if recent > base_recent else "Faded since 2025"


def intraday_verdict(net: float | None, sharpe: float, start, end) -> str:
    """A small average profit over one year is often chance. Calls it real only when the t-statistic (Sharpe x sqrt(years)) is 2 or more."""
    if not net or net <= 0:
        return "Lost money"
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    return "Made money" if sharpe * years ** 0.5 >= 2 else "Could be luck"
