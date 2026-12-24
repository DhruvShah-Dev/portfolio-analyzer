"""Risk and performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import RISK_FREE, TRADING_DAYS

TD = TRADING_DAYS


def ann_return(r: pd.Series) -> float:
    r = r.dropna()
    return float((1 + r).prod() ** (TD / max(len(r), 1)) - 1) if len(r) else np.nan


def ann_vol(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TD))


def sharpe(r: pd.Series, rf: float = RISK_FREE) -> float:
    v = ann_vol(r)
    return float((ann_return(r) - rf) / v) if v else np.nan


def downside_dev(r: pd.Series, rf: float = RISK_FREE) -> float:
    d = np.minimum(r - rf / TD, 0)
    return float(np.sqrt((d ** 2).mean()) * np.sqrt(TD))


def sortino(r: pd.Series, rf: float = RISK_FREE) -> float:
    dd = downside_dev(r, rf)
    return float((ann_return(r) - rf) / dd) if dd else np.nan


def drawdown(r: pd.Series) -> pd.Series:
    nav = (1 + r.fillna(0)).cumprod()
    return nav / nav.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def calmar(r: pd.Series) -> float:
    m = abs(max_drawdown(r))
    return float(ann_return(r) / m) if m else np.nan


def beta_alpha(r: pd.Series, bench: pd.Series, rf: float = RISK_FREE) -> tuple[float, float]:
    d = pd.concat([r, bench], axis=1, join="inner").dropna()
    if len(d) < 30:
        return np.nan, np.nan
    x, y = d.iloc[:, 1], d.iloc[:, 0]
    b = np.cov(y, x)[0, 1] / x.var()
    a = ann_return(y) - (rf + b * (ann_return(x) - rf))
    return float(b), float(a)


def var_cvar(r: pd.Series, level: float = 0.95, method: str = "historical") -> tuple[float, float]:
    """1-day VaR/CVaR as positive loss fractions."""
    r = r.dropna()
    if method == "parametric":
        mu, sd = r.mean(), r.std()
        z = stats.norm.ppf(1 - level)
        var = -(mu + z * sd)
        cvar = -(mu - sd * stats.norm.pdf(z) / (1 - level))
        return float(var), float(cvar)
    q = r.quantile(1 - level)
    return float(-q), float(-r[r <= q].mean())


def herfindahl(w: pd.Series) -> float:
    w = w / w.sum()
    return float((w ** 2).sum())


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    w = w.reindex(cov.index).fillna(0).values
    port_var = w @ cov.values @ w
    rc = w * (cov.values @ w) / port_var if port_var else np.zeros_like(w)
    return pd.Series(rc, index=cov.index)


def summary(r: pd.Series, bench: pd.Series | None = None) -> dict:
    out = {
        "return_ann": ann_return(r), "vol_ann": ann_vol(r), "sharpe": sharpe(r), "sortino": sortino(r),
        "max_dd": max_drawdown(r), "calmar": calmar(r),
        "var95": var_cvar(r, .95)[0], "cvar95": var_cvar(r, .95)[1],
        "var99": var_cvar(r, .99)[0], "cvar99": var_cvar(r, .99)[1],
        "total_return": float((1 + r).prod() - 1),
    }
    if bench is not None:
        out["beta"], out["alpha"] = beta_alpha(r, bench)
        ex = (r - bench.reindex(r.index)).dropna()
        te = ex.std() * np.sqrt(TD)
        out["info_ratio"] = float(ex.mean() * TD / te) if te else np.nan
    return out


def rolling_vol(r: pd.Series, window: int = 63) -> pd.Series:
    return r.rolling(window).std() * np.sqrt(TD)


def kupiec_pof(violations: int, n: int, level: float = 0.95) -> float:
    """p-value of Kupiec proportion-of-failures test."""
    p = 1 - level
    if violations in (0, n):
        return float("nan")
    x = violations
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - x / n) - x * np.log(x / n))
    return float(1 - stats.chi2.cdf(lr, 1))
