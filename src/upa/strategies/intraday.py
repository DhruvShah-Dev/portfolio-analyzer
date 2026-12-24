"""Intraday strategies on hourly bars (7 bars: 09:30 .. 15:30, the last one half an hour). One position per stock per day, flat by the close.
Signals use only completed bars; entries are at the OPEN of the next bar. Stops are checked before targets inside a bar."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..models import N_JOBS

NB = 7
COST_RT = 0.0005            # 0.05% round trip: no commission, about 0.02% spread and slippage each side, SEC/FINRA fees on the sale
TRAIN_FRAC, VAL_FRAC = 0.50, 0.15     # remaining 35% of days is the untouched test block
TEST_START_FRAC = TRAIN_FRAC + VAL_FRAC


@dataclass
class Ctx:
    tickers: list[str]
    days: pd.DatetimeIndex
    O: np.ndarray            # [S,D,7]
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    prevC: np.ndarray        # [S,D] previous session close
    atr: np.ndarray          # [S,D] mean true range of the prior 14 sessions, price units
    atrp: np.ndarray         # atr / prevC
    avgV: np.ndarray         # [S,D,7] mean volume of that bar over the prior 20 sessions


def build_ctx(bars: pd.DataFrame) -> Ctx:
    """Dense arrays from long hourly bars. Only full 7-bar sessions are kept."""
    b = bars.copy()
    b["day"] = b["dt"].dt.normalize()
    b["bar"] = b.groupby(["ticker", "day"]).cumcount()
    full = b.groupby(["ticker", "day"])["bar"].transform("max") == NB - 1
    b = b[full]
    tickers = sorted(b["ticker"].unique())
    days = pd.DatetimeIndex(sorted(b["day"].unique()))
    S, D = len(tickers), len(days)
    si = b["ticker"].map({t: i for i, t in enumerate(tickers)}).values
    di = days.get_indexer(b["day"])
    arr = {}
    for k, name in (("open", "O"), ("high", "H"), ("low", "L"), ("close", "C"), ("volume", "V")):
        a = np.full((S, D, NB), np.nan)
        a[si, di, b["bar"].values] = b[k].values
        arr[name] = a
    O, H, L, C, V = (arr[k] for k in "OHLCV")
    dc = C[:, :, -1]
    prevC = np.full((S, D), np.nan)
    prevC[:, 1:] = dc[:, :-1]
    dh, dl = np.nanmax(H, axis=2), np.nanmin(L, axis=2)
    tr = np.maximum(dh - dl, np.maximum(abs(dh - prevC), abs(dl - prevC)))
    atr = np.full((S, D), np.nan)
    avgV = np.full((S, D, NB), np.nan)
    for d in range(14, D):
        atr[:, d] = np.nanmean(tr[:, d - 14:d], axis=1)
    for d in range(20, D):
        avgV[:, d, :] = np.nanmean(V[:, d - 20:d, :], axis=1)
    return Ctx(tickers, days, O, H, L, C, V, prevC, atr, atr / prevC, avgV)


# ------------------------------------------------------------------ simulator
def simulate(ctx: Ctx, entries: pd.DataFrame, cost: float = COST_RT) -> pd.DataFrame:
    """entries: s, d, e (entry bar), side (+1/-1), stop (price, NaN = none), tgt (price) or R (multiple of risk), both optional.
    Entry at open of bar e. Within a bar: stop first, then target. Exit at the last bar's close otherwise."""
    rows = []
    O, H, L, C = ctx.O, ctx.H, ctx.L, ctx.C
    for r in entries.itertuples(index=False):
        s, d, e, side = int(r.s), int(r.d), int(r.e), int(r.side)
        entry = O[s, d, e]
        if not np.isfinite(entry):
            continue
        stop = getattr(r, "stop", np.nan)
        tgt = getattr(r, "tgt", np.nan)
        R = getattr(r, "R", np.nan)
        if np.isfinite(stop) and (side * (entry - stop) <= 0):
            continue                                              # already through the stop at entry: no trade
        if not np.isfinite(tgt) and np.isfinite(R) and np.isfinite(stop):
            tgt = entry + side * R * abs(entry - stop)
        if np.isfinite(tgt) and side * (tgt - entry) <= 0:
            tgt = np.nan
        exit_px, why, xb = C[s, d, NB - 1], "close", NB - 1
        for b in range(e, NB):
            hi, lo = H[s, d, b], L[s, d, b]
            if np.isfinite(stop) and ((side == 1 and lo <= stop) or (side == -1 and hi >= stop)):
                exit_px, why, xb = stop, "stop", b
                break
            if np.isfinite(tgt) and ((side == 1 and hi >= tgt) or (side == -1 and lo <= tgt)):
                exit_px, why, xb = tgt, "target", b
                break
        gross = side * (exit_px / entry - 1)
        rows.append((s, d, e, xb, side, entry, exit_px, gross, gross - cost, why))
    out = pd.DataFrame(rows, columns=["s", "d", "e", "xb", "side", "entry", "exit", "gross", "net", "why"])
    if len(out):
        out["ticker"] = [ctx.tickers[i] for i in out["s"]]
        out["date"] = ctx.days[out["d"].values]
    return out


# ------------------------------------------------------------------ signal generators
def _first(*conds):
    """index of the first True in a list of boolean arrays, or None"""
    for i, c in enumerate(conds):
        if c:
            return i
    return None


def sig_orb(ctx: Ctx, R: float = 1.5, stop: str = "opposite", min_or: float = 0.3) -> pd.DataFrame:
    """Opening Range Breakout: first-hour high/low; trade the first close beyond it, stop at the other side (or midpoint)."""
    out = []
    S, D = ctx.prevC.shape
    for s in range(S):
        for d in range(15, D):
            a = ctx.atr[s, d]
            H0, L0 = ctx.H[s, d, 0], ctx.L[s, d, 0]
            if not (np.isfinite(a) and np.isfinite(H0)) or (H0 - L0) < min_or * a:
                continue
            for b in range(1, 6):
                c = ctx.C[s, d, b]
                if c > H0 or c < L0:
                    side = 1 if c > H0 else -1
                    st = (L0 if side == 1 else H0) if stop == "opposite" else (H0 + L0) / 2
                    out.append((s, d, b + 1, side, st, np.nan, R))
                    break
    return pd.DataFrame(out, columns=["s", "d", "e", "side", "stop", "tgt", "R"])


def _vwap_upto(ctx: Ctx, s: int, d: int, b: int) -> float:
    tp = (ctx.H[s, d, :b + 1] + ctx.L[s, d, :b + 1] + ctx.C[s, d, :b + 1]) / 3
    v = ctx.V[s, d, :b + 1]
    return float((tp * v).sum() / v.sum()) if v.sum() > 0 else np.nan


def sig_vwap_revert(ctx: Ctx, k: float = 0.6) -> pd.DataFrame:
    """Fade stretches from session VWAP (the institutional benchmark): target = VWAP, stop = one stretch further out."""
    out = []
    S, D = ctx.prevC.shape
    for s in range(S):
        for d in range(15, D):
            a = ctx.atr[s, d]
            if not np.isfinite(a):
                continue
            for b in range(1, 5):
                c = ctx.C[s, d, b]
                vw = _vwap_upto(ctx, s, d, b)
                if not np.isfinite(vw):
                    break
                dev = c - vw
                if abs(dev) > k * a:
                    side = -1 if dev > 0 else 1
                    out.append((s, d, b + 1, side, c + (1 if dev > 0 else -1) * abs(dev), vw, np.nan))
                    break
    return pd.DataFrame(out, columns=["s", "d", "e", "side", "stop", "tgt", "R"])


def sig_gap_fill(ctx: Ctx, g: float = 0.5) -> pd.DataFrame:
    """Fade large opening gaps back toward the previous close."""
    out = []
    S, D = ctx.prevC.shape
    for s in range(S):
        for d in range(15, D):
            pc, o0, c0 = ctx.prevC[s, d], ctx.O[s, d, 0], ctx.C[s, d, 0]
            ap = ctx.atrp[s, d]
            if not (np.isfinite(pc) and np.isfinite(ap) and np.isfinite(o0)):
                continue
            gap = o0 / pc - 1
            if abs(gap) / ap < g:
                continue
            side = -1 if gap > 0 else 1
            if side * (pc - c0) <= 0:                               # already filled in the first hour
                continue
            out.append((s, d, 1, side, c0 - side * 0.75 * abs(o0 - pc), pc, np.nan))
    return pd.DataFrame(out, columns=["s", "d", "e", "side", "stop", "tgt", "R"])


def sig_gap_go(ctx: Ctx, g: float = 0.5) -> pd.DataFrame:
    """Gap and go: a big gap that holds the strong end of the first hour continues. Stop beyond the first-hour extreme, 2R target."""
    out = []
    S, D = ctx.prevC.shape
    for s in range(S):
        for d in range(15, D):
            pc, o0, c0, h0, l0 = ctx.prevC[s, d], ctx.O[s, d, 0], ctx.C[s, d, 0], ctx.H[s, d, 0], ctx.L[s, d, 0]
            ap = ctx.atrp[s, d]
            if not (np.isfinite(pc) and np.isfinite(ap) and np.isfinite(o0)) or h0 <= l0:
                continue
            gap = o0 / pc - 1
            if abs(gap) / ap < g:
                continue
            loc = (c0 - l0) / (h0 - l0)
            if gap > 0 and c0 > o0 and loc > 0.66:
                out.append((s, d, 1, 1, l0, np.nan, 2.0))
            elif gap < 0 and c0 < o0 and loc < 0.34:
                out.append((s, d, 1, -1, h0, np.nan, 2.0))
    return pd.DataFrame(out, columns=["s", "d", "e", "side", "stop", "tgt", "R"])


def sig_intraday_momentum(ctx: Ctx, m: float = 0.3) -> pd.DataFrame:
    """Gao-Han-Li-Zhou (2018): the first-period return (from the previous close) predicts the last period. Trade the last hour."""
    S, D = ctx.prevC.shape
    r = ctx.C[:, :, 0] / ctx.prevC - 1
    z = r / ctx.atrp
    s_idx, d_idx = np.where(np.isfinite(z) & (np.abs(z) >= m))
    side = np.sign(r[s_idx, d_idx]).astype(int)
    return pd.DataFrame({"s": s_idx, "d": d_idx, "e": NB - 1, "side": side, "stop": np.nan, "tgt": np.nan, "R": np.nan})


# ------------------------------------------------------------------ our own: ML on the first two hours
ML_FEATS = ["gap_z", "r0", "r1", "r01", "rng0", "rng1", "vol0", "vol1", "vwap_dev", "close_loc", "prev_ret", "atrp", "mkt_r01", "mkt_gap",
            "rel_r01", "dow", "ret_5", "ret_21", "rsi_14", "sma200_gap", "dist_52w_high", "vol_21"]
DAILY_FEATS = ["ret_5", "ret_21", "rsi_14", "sma200_gap", "dist_52w_high", "vol_21"]


def ml_frame(ctx: Ctx, daily: pd.DataFrame | None) -> pd.DataFrame:
    """One row per stock-day, features known at the close of the second hour (11:30); target = return from the open of
    bar 2 to the close, in units of the stock's average daily range. `daily` = panel columns indexed (date, ticker) for the PREVIOUS day."""
    S, D = ctx.prevC.shape
    O, H, L, C, V = ctx.O, ctx.H, ctx.L, ctx.C, ctx.V
    atr, atrp, pc = ctx.atr, ctx.atrp, ctx.prevC
    tp = (H[:, :, :2] + L[:, :, :2] + C[:, :, :2]) / 3
    vw = (tp * V[:, :, :2]).sum(2) / V[:, :, :2].sum(2)
    hi2, lo2 = np.maximum(H[:, :, 0], H[:, :, 1]), np.minimum(L[:, :, 0], L[:, :, 1])
    f = {
        "gap_z": (O[:, :, 0] / pc - 1) / atrp, "r0": (C[:, :, 0] / O[:, :, 0] - 1) / atrp, "r1": (C[:, :, 1] / C[:, :, 0] - 1) / atrp,
        "r01": (C[:, :, 1] / pc - 1) / atrp, "rng0": (H[:, :, 0] - L[:, :, 0]) / atr, "rng1": (H[:, :, 1] - L[:, :, 1]) / atr,
        "vol0": V[:, :, 0] / ctx.avgV[:, :, 0], "vol1": V[:, :, 1] / ctx.avgV[:, :, 1], "vwap_dev": (C[:, :, 1] - vw) / atr,
        "close_loc": (C[:, :, 1] - lo2) / (hi2 - lo2), "atrp": atrp,
        "prev_ret": np.concatenate([np.full((S, 2), np.nan), (C[:, 1:-1, -1] / C[:, :-2, -1] - 1)], axis=1) / atrp,   # day d-1 close vs d-2 close
    }
    f["mkt_r01"] = np.broadcast_to(np.nanmean(f["r01"], axis=0), (S, D)).copy()
    f["mkt_gap"] = np.broadcast_to(np.nanmean(f["gap_z"], axis=0), (S, D)).copy()
    f["rel_r01"] = f["r01"] - f["mkt_r01"]
    f["dow"] = np.broadcast_to(ctx.days.dayofweek.values.astype(float), (S, D)).copy()
    y = (C[:, :, -1] / O[:, :, 2] - 1) / atrp
    idx = pd.MultiIndex.from_product([ctx.tickers, ctx.days], names=["ticker", "date"])
    df = pd.DataFrame({k: v.reshape(-1) for k, v in f.items()}, index=idx)
    df["y"] = y.reshape(-1)
    df["s"] = np.repeat(np.arange(S), D)
    df["d"] = np.tile(np.arange(D), S)
    if daily is not None:
        prev_day = pd.Series(ctx.days[:-1], index=ctx.days[1:])               # previous available session for each day
        dd = daily.reset_index()
        m = df.reset_index()
        m["pday"] = m["date"].map(prev_day)
        m = m.merge(dd.rename(columns={"date": "pday"}), on=["ticker", "pday"], how="left")
        df = m.set_index(["ticker", "date"])
        for c in DAILY_FEATS:
            if c not in df:
                df[c] = np.nan
    else:
        for c in DAILY_FEATS:
            df[c] = np.nan
    return df


ML_PARAMS = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.7, subsample_freq=1,
                 colsample_bytree=0.7, reg_lambda=10.0, random_state=7, n_jobs=N_JOBS, verbose=-1)


def split_days(D: int) -> tuple[slice, slice, slice]:
    a, b = int(D * TRAIN_FRAC), int(D * TEST_START_FRAC)
    return slice(0, a), slice(a, b), slice(b, D)


def own_ml(ctx: Ctx, daily: pd.DataFrame | None, cost: float = COST_RT) -> dict:
    """AlphaStack Intraday: LightGBM on first-two-hour features -> trade the rest of the day in the predicted direction when
    the prediction is strong. Model fit on the first 50% of days; the |prediction| cut-off chosen on the next 15%; test = last 35%."""
    df = ml_frame(ctx, daily)
    D = len(ctx.days)
    tr, va, te = split_days(D)
    ok = df[[f for f in ML_FEATS if f not in DAILY_FEATS] + ["y"]].notna().all(axis=1)          # LightGBM handles missing daily features
    d_ = df["d"].values
    mtr, mva, mte = (ok & (d_ >= s_.start) & (d_ < s_.stop) for s_ in (tr, va, te))
    X = df[ML_FEATS]
    ytr = df.loc[mtr, "y"].clip(-3, 3)
    model = lgb.LGBMRegressor(objective="regression", **ML_PARAMS).fit(X[mtr], ytr)
    pred = pd.Series(np.nan, index=df.index)
    for m in (mtr, mva, mte):
        pred[m] = model.predict(X[m])
    ic_test = float(spearmanr(pred[mte], df.loc[mte, "y"])[0])
    absq = {q: float(pred[mtr].abs().quantile(q)) for q in (0.8, 0.9, 0.95, 0.98)}
    best_q, best_sh = 0.9, -9
    for q, thr in absq.items():                                           # choose cut-off on validation days only
        e = _ml_entries(df, pred, mva, thr)
        t = simulate(ctx, e, cost)
        sh = daily_stats(t, ctx, va)["sharpe"] if len(t) > 50 else -9
        if sh > best_sh:
            best_q, best_sh = q, sh
    thr = absq[best_q]
    entries = _ml_entries(df, pred, mtr | mva | mte, thr)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=ML_FEATS)
    return {"entries": entries, "model": model, "threshold": thr, "quantile": best_q, "ic_test": ic_test,
            "importance": (imp / imp.sum()).sort_values(ascending=False), "pred": pred, "frame": df}


def _ml_entries(df: pd.DataFrame, pred: pd.Series, mask, thr: float) -> pd.DataFrame:
    p = pred[mask]
    p = p[p.abs() >= thr]
    sub = df.loc[p.index, ["s", "d"]]
    return pd.DataFrame({"s": sub["s"].values, "d": sub["d"].values, "e": 2, "side": np.sign(p.values).astype(int),
                         "stop": np.nan, "tgt": np.nan, "R": np.nan})


# ------------------------------------------------------------------ statistics
def daily_series(trades: pd.DataFrame, ctx: Ctx, days: slice | None = None, col: str = "net") -> pd.Series:
    """Equal capital across all stocks, no leverage: each stock-day trade moves 1/S of the book."""
    S = len(ctx.tickers)
    idx = ctx.days if days is None else ctx.days[days]
    if trades.empty:
        return pd.Series(0.0, index=idx)
    g = trades.groupby("date")[col].sum() / S
    return g.reindex(idx).fillna(0.0)


def daily_stats(trades: pd.DataFrame, ctx: Ctx, days: slice) -> dict:
    t = trades[(trades["d"] >= days.start) & (trades["d"] < days.stop)] if len(trades) else trades
    r = daily_series(t, ctx, days)
    n = len(t)
    out = {"n": int(n), "days": int(len(r))}
    if n == 0:
        return {**out, "win": np.nan, "avg_net": np.nan, "avg_gross": np.nan, "pf": np.nan, "sharpe": 0.0, "ret_yr": 0.0, "max_dd": 0.0, "per_day": 0.0}
    w, l = t.loc[t["net"] > 0, "net"].sum(), -t.loc[t["net"] <= 0, "net"].sum()
    eq = (1 + r).cumprod()
    out.update({"win": float((t["net"] > 0).mean()), "avg_net": float(t["net"].mean()), "avg_gross": float(t["gross"].mean()),
                "pf": float(w / l) if l > 0 else np.nan, "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
                "ret_yr": float(r.mean() * 252), "max_dd": float((eq / eq.cummax() - 1).min()), "per_day": float(n / len(r))})
    return out


GRIDS = {
    "orb": {"R": [1.0, 1.5, 2.0], "stop": ["opposite", "mid"], "min_or": [0.0, 0.3, 0.6]},
    "vwap": {"k": [0.4, 0.6, 0.8, 1.0]},
    "gapfill": {"g": [0.3, 0.5, 0.8]},
    "gapgo": {"g": [0.3, 0.5, 0.8]},
    "intramom": {"m": [0.0, 0.3, 0.6]},
}
FUNCS = {"orb": sig_orb, "vwap": sig_vwap_revert, "gapfill": sig_gap_fill, "gapgo": sig_gap_go, "intramom": sig_intraday_momentum}

CATALOG = {
    "orb": {"name": "Opening range breakout", "who": "Toby Crabel; futures and prop day-trading desks",
            "rule": "Trade the first close beyond the first hour's high or low. Stop at the other side, target a multiple of the risk, flat by the close."},
    "vwap": {"name": "VWAP reversion", "who": "Execution and market-making desks (VWAP is the institutional benchmark)",
             "rule": "Fade a stretch away from session VWAP. Target VWAP, stop one stretch further out."},
    "gapfill": {"name": "Gap fill", "who": "Classic gap trading, widely used by prop traders",
                "rule": "Fade a large opening gap back toward the previous close. Exit at the close if not filled."},
    "gapgo": {"name": "Gap and go", "who": "Momentum day traders (Ross Cameron style)",
              "rule": "Large gap that holds the strong end of the first hour continues. Stop beyond the first-hour extreme, 2R target."},
    "intramom": {"name": "Intraday momentum", "who": "Gao, Han, Li, Zhou (2018); systematic funds",
                 "rule": "The first-hour move (from yesterday's close) predicts the last hour. Trade the last hour in that direction."},
    "alpha_ml": {"name": "AlphaStack Intraday (ours)", "who": "Ours: gradient boosting on the first two hours plus daily context",
                 "rule": "After 11:30, predict the rest-of-day move from gap, first-two-hour shape, VWAP distance, volume, market breadth and daily trend. Trade only strong predictions."},
}


def run_all(ctx: Ctx, daily: pd.DataFrame | None, cost: float = COST_RT) -> dict:
    """Tune each classic strategy on the train block (first 65% of days), evaluate on the test block. Returns trades + stats."""
    D = len(ctx.days)
    tr, va, te = split_days(D)
    train_all = slice(0, va.stop)
    res, trades = {}, []
    for key, fn in FUNCS.items():
        best, best_sh, tried = None, -9e9, 0
        keys = list(GRIDS[key])
        for vals in itertools.product(*[GRIDS[key][k] for k in keys]):
            p = dict(zip(keys, vals))
            t = simulate(ctx, fn(ctx, **p), cost)
            st = daily_stats(t, ctx, train_all)
            tried += 1
            if st["n"] >= 150 and st["sharpe"] > best_sh:
                best, best_sh = p, st["sharpe"]
        if best is None:
            best = {k: GRIDS[key][k][0] for k in keys}
        t = simulate(ctx, fn(ctx, **best), cost)
        t["strategy"] = key
        trades.append(t)
        res[key] = {**CATALOG[key], "params": best, "n_tried": tried, "train": daily_stats(t, ctx, train_all), "test": daily_stats(t, ctx, te)}
    ml = own_ml(ctx, daily, cost)
    t = simulate(ctx, ml["entries"], cost)
    t["strategy"] = "alpha_ml"
    trades.append(t)
    res["alpha_ml"] = {**CATALOG["alpha_ml"], "params": {"cutoff_quantile": ml["quantile"]}, "n_tried": 4,
                       "train": daily_stats(t, ctx, train_all), "test": daily_stats(t, ctx, te), "ic_test": ml["ic_test"],
                       "importance": ml["importance"].head(10).to_dict()}
    all_t = pd.concat(trades, ignore_index=True)
    for key in res:                                              # cost sensitivity on the test block
        tt = all_t[all_t["strategy"] == key].copy()
        res[key]["cost_sweep"] = {f"{c*100:.2f}%": daily_stats(tt.assign(net=tt["gross"] - c), ctx, te)["ret_yr"] for c in (0.0, 0.0002, 0.0005, 0.001, 0.0015)}
    return {"results": res, "trades": all_t, "ml": ml, "split": {"train_end": str(ctx.days[va.start - 1].date()), "val_end": str(ctx.days[va.stop - 1].date()),
                                                                "test_start": str(ctx.days[te.start].date()), "test_end": str(ctx.days[-1].date())}}
