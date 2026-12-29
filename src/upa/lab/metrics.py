"""Performance and risk metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_returns(returns: pd.DataFrame, weights) -> pd.Series:
    """Daily-rebalanced portfolio returns."""
    w = np.asarray(weights, dtype=float)
    return pd.Series(returns.values @ w, index=returns.index, name="Portfolio")


def cumulative(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def cagr(returns: pd.Series) -> float:
    years = len(returns) / TRADING_DAYS
    return float(cumulative(returns).iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan


def ann_vol(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, rf: float = 0.04) -> float:
    vol = ann_vol(returns)
    return float((returns.mean() * TRADING_DAYS - rf) / vol) if vol else np.nan


def drawdown(returns: pd.Series) -> pd.Series:
    cum = cumulative(returns)
    return cum / cum.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown(returns).min())


def beta(returns: pd.Series, bench: pd.Series) -> float:
    cov = np.cov(returns, bench)
    return float(cov[0, 1] / cov[1, 1])


def summary(returns: pd.Series, bench: pd.Series | None = None, rf: float = 0.04) -> dict:
    out = {
        "Total return": float(cumulative(returns).iloc[-1] - 1),
        "CAGR": cagr(returns),
        "Volatility": ann_vol(returns),
        "Sharpe": sharpe(returns, rf),
        "Max drawdown": max_drawdown(returns),
    }
    if bench is not None:
        out["Beta vs SPY"] = beta(returns, bench)
    return out


def correlation(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()
