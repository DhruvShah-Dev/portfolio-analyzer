"""Trader indicators. Pure functions on pandas objects; every value at t uses data <= t."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI."""
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    out = out.mask((dn == 0) & (up > 0), 100.0).mask((dn == 0) & (up == 0), 50.0)      # no losses -> 100
    return out.where(up.notna())


def macd(c: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    m = c.ewm(span=fast, adjust=False).mean() - c.ewm(span=slow, adjust=False).mean()
    s = m.ewm(span=sig, adjust=False).mean()
    return pd.DataFrame({"macd": m, "signal": s, "hist": m - s})


def bollinger(c: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid, sd = c.rolling(n).mean(), c.rolling(n).std()
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})


def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    pc = c.shift()
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    return true_range(h, l, c).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def donchian(h: pd.Series, l: pd.Series, n: int = 20) -> pd.DataFrame:
    """Channel of the PRIOR n bars (shifted), the Turtle breakout reference."""
    return pd.DataFrame({"upper": h.rolling(n).max().shift(), "lower": l.rolling(n).min().shift()})


def supertrend(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """Supertrend line and direction (+1 up / -1 down)."""
    a = atr(h, l, c, n).values
    hl2 = ((h + l) / 2).values
    cv = c.values
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fu, fl = ub.copy(), lb.copy()
    dirn = np.ones(len(cv))
    line = np.full(len(cv), np.nan)
    for i in range(1, len(cv)):
        if np.isnan(a[i]):
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1] or np.isnan(fu[i - 1])) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1] or np.isnan(fl[i - 1])) else fl[i - 1]
        if dirn[i - 1] == 1:
            dirn[i] = -1 if cv[i] < fl[i] else 1
        else:
            dirn[i] = 1 if cv[i] > fu[i] else -1
        line[i] = fl[i] if dirn[i] == 1 else fu[i]
    return pd.DataFrame({"line": line, "dir": dirn}, index=c.index)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Session VWAP (resets each day) from bars with columns dt, high, low, close, volume."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = df["dt"].dt.date
    pv = (tp * df["volume"]).groupby(day).cumsum()
    v = df["volume"].groupby(day).cumsum()
    return pv / v.replace(0, np.nan)


def heikin_ashi(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series) -> pd.DataFrame:
    hc = (o + h + l + c) / 4
    ho = np.empty(len(c))
    ho[0] = (o.iloc[0] + c.iloc[0]) / 2
    for i in range(1, len(c)):
        ho[i] = (ho[i - 1] + hc.iloc[i - 1]) / 2
    ho = pd.Series(ho, index=c.index)
    return pd.DataFrame({"open": ho, "close": hc, "high": pd.concat([h, ho, hc], axis=1).max(axis=1),
                         "low": pd.concat([l, ho, hc], axis=1).min(axis=1)})


def pivots(h: float, l: float, c: float) -> dict:
    """Classic floor-trader pivots and the Central Pivot Range (CPR) popular with intraday traders."""
    p = (h + l + c) / 3
    bc = (h + l) / 2
    tc = 2 * p - bc
    lo, hi = min(bc, tc), max(bc, tc)
    return {"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l),
            "BC": lo, "TC": hi, "cpr_width_pct": (hi - lo) / p * 100}
