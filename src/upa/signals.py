"""Turn model outputs into BUY / HOLD / SELL signals with plain reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_LOG_TURNOVER = np.log1p(2e7)   # USD 20 million median daily turnover


def rule_signal(d: pd.DataFrame) -> np.ndarray:
    """Vectorised BUY/HOLD/SELL rule. Needs rank_score, q50_63, q90_21, sma200_gap, liquid."""
    trend_ok = d["sma200_gap"] > -0.05
    buy = (d["rank_score"] >= 0.80) & (d["q50_63"] > 0) & trend_ok & d["liquid"]
    sell = (d["rank_score"] <= 0.20) | ((d["q50_63"] < 0) & (d["q90_21"] < 0.03))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def build_signals(latest: pd.DataFrame, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Composite score = blend of 21d and 63d cross-sectional rank predictions, trend, and risk-adjusted expected return."""
    d = latest.copy()
    d["liquid"] = d["log_turnover"] >= MIN_LOG_TURNOVER
    r21, r63 = d["score_21"].rank(pct=True), d["score_63"].rank(pct=True)
    if "rank_score" not in d:                        # already set for stocks ranked together with a bigger group
        d["rank_score"] = 0.5 * r21 + 0.5 * r63
    d["exp_ret_21"] = d["q50_21"]
    d["exp_ret_63"] = d["q50_63"]
    d["p_up_63"] = np.clip(0.5 + (d["q50_63"] / (d["q90_63"] - d["q10_63"]).replace(0, np.nan)) * 1.28, 0.05, 0.95)
    d["trend"] = np.where(d["sma200_gap"] > 0, "Up", "Down")
    d["signal"] = rule_signal(d)
    d["conviction"] = np.where(d["signal"] == "BUY", d["rank_score"],
                               np.where(d["signal"] == "SELL", 1 - d["rank_score"], 0.5 - abs(d["rank_score"] - 0.5)))

    def why(x):
        bits = []
        if x["signal"] == "BUY":
            bits.append(f"strong model rank (top {max(1, int(round((1-x['rank_score'])*100)))}%)")
        elif x["signal"] == "SELL":
            bits.append(f"weak model rank (bottom {max(1, int(round(x['rank_score']*100)))}%)")
        bits.append(f"{x['trend'].lower()}trend")
        bits.append(f"63d range {x['q10_63']*100:+.0f}% to {x['q90_63']*100:+.0f}%")
        return ", ".join(bits)
    d["why"] = d.apply(why, axis=1)
    d = apply_plan(d)
    if meta is not None:
        d = d.join(meta.set_index("ticker")[["symbol", "name", "sector"]], how="left")
    return d.sort_values("rank_score", ascending=False)


def holding_action(sig_row: pd.Series, pnl_pct: float, weight: float, max_weight: float = 0.15) -> tuple[str, str]:
    """Action for a held stock."""
    if sig_row is None or sig_row.empty:
        return "HOLD", "no model data"
    s = sig_row["signal"]
    if weight > max_weight:
        return "TRIM", f"over {max_weight*100:.0f}% cap, now {weight*100:.0f}%"
    if s == "SELL":
        return "SELL", sig_row["why"]
    if s == "BUY":
        return "ADD", sig_row["why"]
    return "HOLD", sig_row["why"]


def apply_plan(sig: pd.DataFrame) -> pd.DataFrame:
    """If the latest file carries a trade plan (meta-model probabilities, stops, sizes), let it set the signal and the reason."""
    if "plan_signal" not in sig.columns:
        return sig
    d = sig.copy()
    d["signal"] = d["plan_signal"]

    def why(x):
        if x["signal"] == "BUY":
            style = f"{x['style'].lower()} setup" if x.get("style") not in (None, "None") else "top-ranked"
            return f"{style}, {x['p_success']*100:.0f}% target vs {x['p_dn']*100:.0f}% stop first"
        if x["signal"] == "SELL":
            return f"weak model rank (bottom {max(1, int(round(x['rank_score']*100)))}%), {x['p_dn']*100:.0f}% stop-first risk"
        return f"{x['trend'].lower()}trend, {x['p_success']*100:.0f}% target / {x['p_dn']*100:.0f}% stop"
    d["why"] = d.apply(why, axis=1)
    return d
