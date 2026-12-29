"""Feature + target construction for the S&P 500 panel. All features use data <= t (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D

TD = 252
FEATURES: list[str] = []


def _rsi(c: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _in(x: pd.DataFrame, member: pd.DataFrame | None) -> pd.DataFrame:
    """Keep only stocks that were in the index that day, so peers are the peers of the time."""
    return x if member is None else x.where(member)


def build_wide(close, high, low, volume, market, open_=None, sector=None, member=None) -> dict[str, pd.DataFrame]:
    r1 = close.pct_change(fill_method=None)
    lr = np.log(close).diff()
    f: dict[str, pd.DataFrame] = {}
    for n in (1, 5, 21, 63, 126):
        f[f"ret_{n}"] = close.pct_change(n, fill_method=None)
    f["mom_12_1"] = close.shift(21).pct_change(231, fill_method=None)
    f["vol_21"] = r1.rolling(21, min_periods=15).std() * np.sqrt(TD)
    f["vol_63"] = r1.rolling(63, min_periods=40).std() * np.sqrt(TD)
    f["vol_ratio"] = f["vol_21"] / f["vol_63"]
    f["down_vol_63"] = (r1.clip(upper=0) ** 2).rolling(63, min_periods=40).mean().pow(.5) * np.sqrt(TD)
    f["skew_63"] = r1.rolling(63, min_periods=40).skew()
    f["rsi_14"] = _rsi(close)
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    sma20, sd20 = close.rolling(20).mean(), close.rolling(20).std()
    f["bb_pctb"] = (close - (sma20 - 2 * sd20)) / (4 * sd20)
    f["sma50_gap"] = close / close.rolling(50).mean() - 1
    f["sma200_gap"] = close / close.rolling(200, min_periods=150).mean() - 1
    f["dist_52w_high"] = close / close.rolling(TD, min_periods=150).max() - 1
    f["dist_52w_low"] = close / close.rolling(TD, min_periods=150).min() - 1
    tr = pd.concat([(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()]).groupby(level=0).max()
    f["atr_pct"] = tr.rolling(14).mean() / close
    turnover = close * volume
    f["log_turnover"] = np.log1p(turnover.rolling(21, min_periods=10).median())
    f["vol_surge"] = volume.rolling(5).mean() / volume.rolling(63, min_periods=40).mean()
    f["amihud"] = (r1.abs() / turnover.replace(0, np.nan)).rolling(21, min_periods=10).mean() * 1e9
    # market / macro (same for all stocks on a date)
    spy = market["SPY"].reindex(close.index).ffill()
    nr = spy.pct_change()
    w = 126
    mx, my = nr.rolling(w, min_periods=80).mean(), r1.rolling(w, min_periods=80).mean()
    mxy = r1.mul(nr, axis=0).rolling(w, min_periods=80).mean()
    beta = (mxy.sub(my.mul(mx, axis=0))).div(nr.rolling(w, min_periods=80).var(ddof=0), axis=0)
    f["beta_126"] = beta
    f["rel_strength_63"] = f["ret_63"].sub(spy.pct_change(63), axis=0)
    f["rel_strength_21"] = f["ret_21"].sub(spy.pct_change(21), axis=0)
    mk = pd.DataFrame(index=close.index)
    mk["mkt_ret_21"] = spy.pct_change(21)
    mk["mkt_vol_21"] = nr.rolling(21).std() * np.sqrt(TD)
    mk["mkt_dist_200"] = spy / spy.rolling(200, min_periods=150).mean() - 1
    vix = market["VIX"].reindex(close.index).ffill()
    mk["vix"] = vix
    mk["vix_chg_5"] = vix.pct_change(5)
    mk["usd_ret_21"] = market["USD"].reindex(close.index).ffill().pct_change(21)
    mk["crude_ret_21"] = market["CRUDE"].reindex(close.index).ffill().pct_change(21)
    mk["tnx_chg_21"] = market["TNX"].reindex(close.index).ffill().diff(21)              # change in yield, in points
    for k in mk:
        f[k] = pd.DataFrame(np.repeat(mk[[k]].values, close.shape[1], axis=1), index=close.index, columns=close.columns)
    if open_ is not None:
        f.update(extra_wide(close, high, low, open_, r1, nr, f, sector, member))
    # cross-sectional ranks
    for k in ("ret_21", "ret_63", "mom_12_1", "vol_63", "rsi_14", "dist_52w_high"):
        f[f"cs_{k}"] = _in(f[k], member).rank(axis=1, pct=True)
    f["dow"] = pd.DataFrame(np.repeat(close.index.dayofweek.values[:, None], close.shape[1], axis=1),
                            index=close.index, columns=close.columns).astype(float)
    return f


def fracdiff_weights(d: float, thresh: float = 2e-3, max_w: int = 120) -> np.ndarray:
    """Fixed-width-window fractional differencing weights (Lopez de Prado): memory-preserving stationarity."""
    w = [1.0]
    k = 1
    while k < max_w:
        nw = -w[-1] * (d - k + 1) / k
        if abs(nw) < thresh:
            break
        w.append(nw)
        k += 1
    return np.array(w)


def kalman_trend(close: pd.DataFrame, vol_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Local linear trend Kalman filter on log price, per stock. Returns (slope / noise, level gap in noise units).
    Observation noise comes from trailing daily vol, so it only uses data up to t."""
    y = np.log(close).values
    R = np.square(vol_daily.shift(1).ffill().bfill().values).clip(1e-6)
    T, N = y.shape
    lvl, slp = np.full(N, np.nan), np.zeros(N)
    P00, P01, P11 = np.ones(N), np.zeros(N), np.ones(N)
    slope_out, gap_out = np.full((T, N), np.nan), np.full((T, N), np.nan)
    for t in range(T):
        init = np.isnan(lvl) & np.isfinite(y[t])
        lvl[init], slp[init] = y[t][init], 0.0
        P00[init], P11[init] = R[t][init], R[t][init] * 1e-2
        ok = np.isfinite(lvl)
        # predict
        lvl_p, slp_p = lvl + slp, slp
        Q0, Q1 = 0.05 * R[t], 0.0005 * R[t]
        P00p = P00 + 2 * P01 + P11 + Q0
        P01p = P01 + P11
        P11p = P11 + Q1
        m = ok & np.isfinite(y[t])
        S = P00p + R[t]
        K0, K1 = P00p / S, P01p / S
        innov = np.where(m, y[t] - lvl_p, 0.0)
        lvl = np.where(ok, lvl_p + np.where(m, K0, 0) * innov, lvl)
        slp = np.where(ok, slp_p + np.where(m, K1, 0) * innov, slp)
        P00 = np.where(m, (1 - K0) * P00p, P00p)
        P01 = np.where(m, (1 - K0) * P01p, P01p)
        P11 = np.where(m, P11p - K1 * P01p, P11p)
        slope_out[t] = np.where(m, slp / np.sqrt(R[t]), np.nan)
        gap_out[t] = np.where(m, (y[t] - lvl) / np.sqrt(R[t]), np.nan)
    idx, col = close.index, close.columns
    return pd.DataFrame(slope_out, idx, col), pd.DataFrame(gap_out, idx, col)


def extra_wide(close, high, low, open_, r1, nr, f, sector, member=None) -> dict[str, pd.DataFrame]:
    """Range-based vol estimators, gap stats, variance-ratio (Hurst proxy), residual momentum, sector-relative,
    fractional differentiation and a Kalman trend. Everything uses data <= t."""
    e: dict[str, pd.DataFrame] = {}
    o, h, l, c = open_.where(open_ > 0), high, low, close
    hl, co = np.log(h / l), np.log(c / o)
    gk = (0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2)
    e["gk_vol_21"] = gk.rolling(21, min_periods=15).mean().clip(lower=0).pow(.5) * np.sqrt(TD)
    e["park_vol_21"] = ((hl ** 2) / (4 * np.log(2))).rolling(21, min_periods=15).mean().pow(.5) * np.sqrt(TD)
    on = np.log(o / c.shift()).clip(-0.5, 0.5)                              # overnight (clipped: bad opens)
    oc = np.log(c / o)                                                      # open to close
    k = 0.34 / (1.34 + 22 / 20)
    yz = on.rolling(21, min_periods=15).var() + k * oc.rolling(21, min_periods=15).var() + (1 - k) * gk.rolling(21, min_periods=15).mean()
    e["yz_vol_21"] = yz.clip(lower=0).pow(.5) * np.sqrt(TD)
    e["gap_1"] = on
    e["gap_abs_21"] = on.abs().rolling(21, min_periods=15).mean()
    e["overnight_ret_21"] = on.rolling(21, min_periods=15).sum()
    e["intraday_ret_21"] = oc.rolling(21, min_periods=15).sum()
    v1 = r1.rolling(126, min_periods=80).var()
    r5 = c.pct_change(5, fill_method=None)
    e["hurst_vr"] = 0.5 + 0.5 * np.log2((r5.rolling(126, min_periods=80).var() / (5 * v1)).clip(lower=1e-3))
    # residual (market-neutral) momentum: beta lagged one day so it is known at t
    resid = r1.sub(f["beta_126"].shift(1).mul(nr, axis=0))
    e["resmom_126"] = resid.rolling(126, min_periods=80).sum().shift(21)
    e["resmom_63"] = resid.rolling(63, min_periods=40).sum()
    # fractional differentiation of log price
    w = fracdiff_weights(0.4)
    lc = np.log(c).ffill()
    fd = sum(wk * lc.shift(i) for i, wk in enumerate(w))
    e["fracdiff_04"] = fd.where(c.notna())
    slope, gap = kalman_trend(c, r1.rolling(63, min_periods=20).std())
    e["kalman_slope"], e["kalman_gap"] = slope.clip(-20, 20), gap.clip(-20, 20)
    if sector is not None:
        sec = pd.Series(sector).reindex(c.columns)
        for k_ in ("ret_21", "ret_63"):
            med = _in(f[k_], member).T.groupby(sec.values).transform("median").T
            e[f"sec_rel_{k_[4:]}"] = f[k_] - med
        e["sec_cs_ret_63"] = _in(f["ret_63"], member).T.groupby(sec.values).rank(pct=True).T
    return e


def triple_barrier(close, high, low, vol_daily, h: int = 21, k_up: float = 1.0, k_dn: float = 1.0) -> dict[str, pd.DataFrame]:
    """Triple-barrier outcome from each close t. Barriers = +/- k * daily_vol * sqrt(h) around close_t.
    Within a day, if both are touched the stop is assumed first (pessimistic). Returns
    tb_{h}: +1 target first, -1 stop first, 0 vertical timeout (NaN when the full window is not yet observed),
    tbret_{h}: realised return at exit, tbdays_{h}: days held."""
    sig = vol_daily * np.sqrt(h)
    up, dn = close * (1 + k_up * sig), close * (1 - k_dn * sig)
    lab = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    ret = lab.copy()
    days = lab.copy()
    undecided = pd.DataFrame(True, index=close.index, columns=close.columns)
    for k in range(1, h + 1):
        hi, lo, cl = high.shift(-k), low.shift(-k), close.shift(-k)
        hit_dn = (lo <= dn) & undecided & cl.notna()
        hit_up = (hi >= up) & undecided & ~hit_dn & cl.notna()
        for m, val, px in ((hit_dn, -1.0, dn), (hit_up, 1.0, up)):
            lab = lab.mask(m, val)
            ret = ret.mask(m, px / close - 1)
            days = days.mask(m, float(k))
        undecided &= ~(hit_dn | hit_up)
    end = close.shift(-h)
    tmo = undecided & end.notna()
    lab, ret, days = lab.mask(tmo, 0.0), ret.mask(tmo, end / close - 1), days.mask(tmo, float(h))
    return {f"tb_{h}": lab, f"tbret_{h}": ret, f"tbdays_{h}": days}


def avg_uniqueness(starts: np.ndarray, ends: np.ndarray, n: int) -> np.ndarray:
    """Average uniqueness of overlapping labels (Lopez de Prado ch.4). starts/ends are integer bar positions."""
    conc = np.zeros(n)
    for s_, e_ in zip(starts, ends):
        conc[s_:e_ + 1] += 1
    return np.array([np.mean(1.0 / conc[s_:e_ + 1]) for s_, e_ in zip(starts, ends)])


def targets_wide(close: pd.DataFrame, horizons=(5, 21, 63), high=None, low=None, member=None) -> dict[str, pd.DataFrame]:
    t = {}
    lr = np.log(close).diff()
    for h in horizons:
        fwd = _in(close.shift(-h) / close - 1, member)
        t[f"fwd_{h}"] = fwd
        t[f"fwdcs_{h}"] = fwd.sub(fwd.median(axis=1), axis=0)             # market-relative
        t[f"fwdrank_{h}"] = fwd.rank(axis=1, pct=True)
    # realised vol over next 21 days (annualised)
    t["fwd_vol_21"] = lr[::-1].rolling(21, min_periods=15).std()[::-1].shift(-1) * np.sqrt(TD)
    if high is not None:
        vd = np.log(close).diff().ewm(span=21, min_periods=15).std()          # EWMA daily vol known at t
        t.update(triple_barrier(close, high, low, vd, h=21))
    return t


def stack(d: dict[str, pd.DataFrame], dtype="float32") -> pd.DataFrame:
    cols = {}
    for k, v in d.items():
        s = v.stack(future_stack=True)
        cols[k] = s.astype(dtype)
    out = pd.concat(cols, axis=1)
    out.index.names = ["date", "ticker"]
    return out


def build_panel(step: int = 1) -> tuple[pd.DataFrame, list[str]]:
    return panel_from(*(D.load(f) for f in ("close", "high", "low", "volume", "open")))


def panel_from(close, high, low, vol, opn) -> tuple[pd.DataFrame, list[str]]:
    cols = close.columns[close.notna().sum() > 300]
    close, high, low, vol = close[cols], high[cols].reindex_like(close[cols]), low[cols].reindex_like(close[cols]), vol[cols].reindex_like(close[cols])
    market = D.load_market()
    opn = opn[cols].reindex_like(close)
    from .universe import load_universe, membership
    u = load_universe().set_index("ticker")["sector"].to_dict()
    member = membership(close.index, close.columns)
    wide = build_wide(close, high, low, vol, market, open_=opn, sector=u, member=member)
    feats = list(wide.keys())
    tg = targets_wide(close, high=high, low=low, member=member)
    panel = stack({**wide, **tg})
    panel["close"] = close.stack(future_stack=True).astype("float32")
    panel = panel[panel["close"].notna() & member.stack(future_stack=True).reindex(panel.index).fillna(False).astype(bool)]
    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel, feats
