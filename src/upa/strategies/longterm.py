"""Long-term (daily) strategies on the S&P 500 panel. Long-only, unlevered, weights decided at the close of t and
held from the close of t to the close of t+1. Costs are charged on every change in target weights; cash earns the risk-free rate.
Parameters are tuned on the train period only (2017-2021); 2022+ is the test period."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config as C
from .. import data as D
from .. import features as F
from .. import risk
from ..universe import membership
from ..signals import MIN_LOG_TURNOVER

TRAIN_START = pd.Timestamp("2017-01-01")
SPLIT = pd.Timestamp("2022-01-01")
COST = C.ONE_WAY_COST              # one way: spread and slippage (same as the model backtests)
RF = C.RISK_FREE


@dataclass
class LT:
    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    liquid: pd.DataFrame
    rets: pd.DataFrame
    spy: pd.Series
    sma: dict
    hi252: pd.DataFrame
    atrp: pd.DataFrame
    turnover: pd.DataFrame | None = None     # 21-day median traded value


def build_ctx() -> LT:
    close, high, low, vol = D.load("close"), D.load("high"), D.load("low"), D.load("volume")
    cols = close.columns[close.notna().sum() > 300]
    close, high, low, vol = close[cols], high[cols].reindex_like(close[cols]), low[cols].reindex_like(close[cols]), vol[cols].reindex_like(close[cols])
    turnover = (close * vol).rolling(21, min_periods=10).median()
    liquid = np.log1p(turnover) >= MIN_LOG_TURNOVER
    liquid &= membership(close.index, close.columns)                      # only stocks already in the index that day
    spy = D.load_market()["SPY"].reindex(close.index).ffill()
    sma = {n: close.rolling(n, min_periods=int(n * 0.75)).mean() for n in (50, 100, 150, 200)}
    tr = pd.concat([(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()]).groupby(level=0).max()
    return LT(close, high, low, liquid, close.pct_change(fill_method=None), spy, sma, close.rolling(252, min_periods=200).max(), tr.rolling(14).mean() / close, turnover)


# ------------------------------------------------------------------ portfolio engine
def backtest(target: pd.DataFrame, ctx: LT, cost: float = COST) -> pd.Series:
    """Daily net return of a target-weight matrix (decided at close t, earns t+1)."""
    w = target.shift(1).fillna(0.0).reindex(ctx.rets.index).fillna(0.0)
    gross = (w * ctx.rets.fillna(0.0)).sum(axis=1)
    cash = (1 - w.sum(axis=1)).clip(lower=0)
    turn = w.diff().abs().sum(axis=1)
    turn.iloc[0] = w.iloc[0].abs().sum()
    return gross + cash * RF / 252 - turn * cost


def rebalance(score: pd.DataFrame, mask: pd.DataFrame, n: int, every: int, start: int = 260) -> pd.DataFrame:
    """Every `every` days hold the top-n scoring eligible stocks equally weighted."""
    idx = score.index
    sc, mk = score.values, mask.reindex_like(score).fillna(False).values
    w = np.full(score.shape, np.nan)
    for t in range(start, len(idx), every):
        s = np.where(mk[t] & np.isfinite(sc[t]), sc[t], -np.inf)
        k = min(n, int(np.isfinite(s).sum()))
        row = np.zeros(score.shape[1])
        if k > 0:
            top = np.argpartition(-s, k - 1)[:k]
            row[top] = 1.0 / n if k >= n else 1.0 / k
        w[t] = row
    out = pd.DataFrame(w, index=idx, columns=score.columns).ffill().fillna(0.0)
    return out


def _state_loop(ctx: LT, enter: np.ndarray, exit_: np.ndarray, size: np.ndarray, max_pos: int, max_age: int | None, rank: np.ndarray,
                start: int = 260) -> pd.DataFrame:
    """Generic enter/exit state machine. enter/exit_ boolean [T,N]; size = weight at entry [T,N]; rank: lower = preferred."""
    T, N = enter.shape
    held, age, wt = np.zeros(N, bool), np.zeros(N), np.zeros(N)
    out = np.zeros((T, N))
    for t in range(start, T):
        x = held & (exit_[t] | ((age >= max_age) if max_age else False))
        held[x], wt[x] = False, 0.0
        free = max_pos - int(held.sum())
        if free > 0:
            cand = np.where(enter[t] & ~held)[0]
            if len(cand):
                pick = cand[np.argsort(rank[t][cand])[:free]]
                held[pick], age[pick], wt[pick] = True, 0, size[t][pick]
        age[held] += 1
        tot = wt.sum()
        out[t] = wt / tot if tot > 1.0 else wt
    return pd.DataFrame(out, index=ctx.close.index, columns=ctx.close.columns)


# ------------------------------------------------------------------ strategies
def s_momentum(ctx: LT, L: int = 231, n: int = 25) -> pd.DataFrame:
    c = ctx.close
    return rebalance(c.shift(21) / c.shift(21 + L) - 1, ctx.liquid, n, 21)


def s_high52(ctx: LT, n: int = 25) -> pd.DataFrame:
    """Many stocks sit exactly at their high. Unbroken ties were settled by float noise in each fresh download, so picks changed
    from day to day. Round to 0.01% and prefer the most traded stock."""
    score = (ctx.close / ctx.hi252).round(4)
    if ctx.turnover is not None:
        score = score + 5e-5 * ctx.turnover.rank(axis=1, pct=True).fillna(0)
    return rebalance(score, ctx.liquid, n, 21)


def s_lowvol(ctx: LT, w: int = 126, n: int = 40) -> pd.DataFrame:
    return rebalance(-ctx.rets.rolling(w, min_periods=int(w * .7)).std(), ctx.liquid, n, 21)


def s_reversal(ctx: LT, n: int = 20) -> pd.DataFrame:
    return rebalance(-ctx.close.pct_change(5, fill_method=None), ctx.liquid & (ctx.close > ctx.sma[200]), n, 5)


def s_rsi2(ctx: LT, thr: float = 10, max_pos: int = 20) -> pd.DataFrame:
    r2 = F._rsi(ctx.close, 2).values
    enter = (r2 < thr) & (ctx.close > ctx.sma[200]).values & ctx.liquid.values
    size = np.full(r2.shape, 1.0 / max_pos)
    return _state_loop(ctx, enter, r2 > 65, size, max_pos, 10, r2)


def s_turtle(ctx: LT, entry: int = 55, exit_n: int = 20, max_pos: int = 25) -> pd.DataFrame:
    up = ctx.high.rolling(entry).max().shift(1)
    dn = ctx.low.rolling(exit_n).min().shift(1)
    enter = ((ctx.close > up) & ctx.liquid).values
    exit_ = (ctx.close < dn).values
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.clip(0.01 / ctx.atrp.values, 0, 0.10)                   # 1% of equity per 1 ATR move, capped at 10%
    mom = -(ctx.close / up - 1).values                                     # strongest breakouts first
    return _state_loop(ctx, enter, exit_, np.nan_to_num(size), max_pos, None, np.nan_to_num(mom))


def s_trend_template(ctx: LT, n: int = 25) -> pd.DataFrame:
    """Minervini / O'Neil trend template with relative strength ranking."""
    c = ctx.close
    lo252 = c.rolling(252, min_periods=200).min()
    ok = ((c > ctx.sma[150]) & (c > ctx.sma[200]) & (ctx.sma[150] > ctx.sma[200]) & (ctx.sma[200] > ctx.sma[200].shift(21)) &
          (c > ctx.sma[50]) & (c >= 1.3 * lo252) & (c >= 0.75 * ctx.hi252) & ctx.liquid)
    return rebalance(c.shift(21) / c.shift(252) - 1, ok, n, 21)


def s_dual_momentum(ctx: LT, L: int = 252, n: int = 25) -> pd.DataFrame:
    """Antonacci: relative momentum picks the winners; absolute momentum (index beating cash) switches everything off."""
    c = ctx.close
    w = rebalance(c / c.shift(L) - 1, ctx.liquid, n, 21)
    on = (ctx.spy / ctx.spy.shift(L) - 1 > RF * L / 252).astype(float)
    return w.mul(on.reindex(w.index).fillna(0), axis=0)


def s_faber(ctx: LT, ma: int = 200) -> pd.DataFrame:
    """Faber tactical allocation: equal-weight the liquid universe while SPY is above its moving average, else cash."""
    on = (ctx.spy > ctx.spy.rolling(ma).mean())
    ew = ctx.liquid.astype(float)
    ew = ew.div(ew.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    sampled = ew.iloc[::21].reindex(ew.index).ffill()
    return sampled.mul(on.shift(0).astype(float).reindex(ew.index).fillna(0), axis=0)


STRATS = {
    "momentum": dict(fn=s_momentum, grid={"L": [126, 189, 231], "n": [15, 25, 40]}, name="Momentum 12-1",
                     who="Jegadeesh & Titman; AQR, Dimensional, MSCI momentum indices",
                     rule="Each month buy the strongest stocks over the past year, skipping the latest month. Equal weight."),
    "high52": dict(fn=s_high52, grid={"n": [15, 25, 40]}, name="52-week high",
                   who="George & Hwang (2004); used by quant long-only funds",
                   rule="Each month buy the stocks closest to their 52-week high."),
    "lowvol": dict(fn=s_lowvol, grid={"w": [63, 126], "n": [20, 40, 60]}, name="Low volatility",
                   who="Frazzini & Pedersen (betting against beta); MSCI Min Vol, AQR",
                   rule="Each month hold the calmest stocks. Lower risk for similar return in many markets."),
    "reversal": dict(fn=s_reversal, grid={"n": [10, 20, 40]}, name="Short-term reversal",
                     who="Lehmann (1990), Jegadeesh (1990); market makers and stat-arb funds",
                     rule="Each week buy last week's biggest losers, but only inside long-term uptrends."),
    "rsi2": dict(fn=s_rsi2, grid={"thr": [5, 10, 15], "max_pos": [10, 20]}, name="RSI(2) pullback",
                 who="Larry Connors; popular with swing traders",
                 rule="Buy a deeply oversold stock (RSI 2) above its 200-day average. Sell when RSI recovers or after 10 days."),
    "turtle": dict(fn=s_turtle, grid={"entry": [20, 55], "exit_n": [10, 20]}, name="Turtle breakout",
                   who="Richard Dennis and the Turtles; CTA trend followers like Man AHL",
                   rule="Buy a close above the prior N-day high, exit below the prior M-day low. Position size from ATR risk."),
    "trend_template": dict(fn=s_trend_template, grid={"n": [15, 25]}, name="Trend template",
                           who="Mark Minervini (SEPA), William O'Neil (CANSLIM, technical part)",
                           rule="Only stage-2 uptrends: price above rising 150/200-day averages, near the 52-week high. Rank by relative strength."),
    "dual_momentum": dict(fn=s_dual_momentum, grid={"L": [126, 252], "n": [15, 25]}, name="Dual momentum",
                          who="Gary Antonacci; widely copied by tactical funds",
                          rule="Hold momentum winners, but go to cash when the index is not beating cash."),
    "faber": dict(fn=s_faber, grid={"ma": [100, 150, 200]}, name="Trend timing (Faber)",
                  who="Meb Faber, 'A Quantitative Approach to Tactical Asset Allocation'",
                  rule="Hold the whole liquid market while SPY is above its long moving average, else cash."),
}


# ------------------------------------------------------------------ evaluation
def split_stats(r: pd.Series, bench: pd.Series) -> dict:
    out = {}
    for name, sl in (("train", (TRAIN_START, SPLIT - pd.Timedelta(days=1))), ("test", (SPLIT, None)), ("holdout", (pd.Timestamp("2025-01-01"), None))):
        x = r.loc[sl[0]:sl[1]] if sl[1] is not None else r.loc[sl[0]:]
        x = x[x.index >= TRAIN_START]
        if len(x) < 60 or x.std() == 0:
            out[name] = None
            continue
        s = risk.summary(x, bench.reindex(x.index).fillna(0))
        s["months_up"] = float((x.add(1).resample("ME").prod() - 1 > 0).mean())
        out[name] = {k: float(v) for k, v in s.items() if k in ("return_ann", "vol_ann", "sharpe", "sortino", "max_dd", "calmar", "total_return", "beta", "alpha", "months_up")}
    return out


def tune_and_run(ctx: LT, key: str) -> tuple[dict, pd.DataFrame, pd.Series]:
    """Grid-search on the train period (best Sharpe), then run with the chosen parameters over the full history."""
    spec = STRATS[key]
    keys = list(spec["grid"])
    best, best_sh, tried = None, -9e9, 0
    for vals in itertools.product(*[spec["grid"][k] for k in keys]):
        p = dict(zip(keys, vals))
        r = backtest(spec["fn"](ctx, **p), ctx)
        tr = r.loc[TRAIN_START:SPLIT - pd.Timedelta(days=1)]
        sh = tr.mean() / tr.std() * np.sqrt(252) if tr.std() > 0 else -9
        tried += 1
        if sh > best_sh:
            best, best_sh = p, sh
    w = spec["fn"](ctx, **best)
    return {"params": best, "n_tried": tried}, w, backtest(w, ctx)


def episodes(w: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Entry/exit episodes from a target-weight matrix (signal dates), with close-to-close return from the day after entry."""
    held = (w > 1e-9).values
    prev = np.vstack([np.zeros((1, held.shape[1]), bool), held[:-1]])
    ent, ext = held & ~prev, ~held & prev
    rows = []
    cv, idx, cols = close.values, close.index, close.columns
    for j in np.where(ent.any(axis=0))[0]:
        es, xs = np.where(ent[:, j])[0], np.where(ext[:, j])[0]
        for e in es:
            x = xs[xs > e]
            x = int(x[0]) if len(x) else len(idx) - 1
            p0, p1 = cv[min(e + 1, len(idx) - 1), j], cv[x, j]
            rows.append((cols[j], idx[e], idx[x], float(p1 / p0 - 1) if np.isfinite(p0) and np.isfinite(p1) and p0 > 0 else np.nan, bool(x == len(idx) - 1 and not ext[x, j])))
    return pd.DataFrame(rows, columns=["ticker", "entry", "exit", "ret", "open"])


def bootstrap_fan(r: pd.Series, horizon: int = 252, paths: int = 3000, block: int = 21, seed: int = 7, shrink: float = 1.0) -> pd.DataFrame:
    """Block bootstrap of the strategy's own daily returns -> percentile fan of cumulative return over the next `horizon` days.
    shrink < 1 removes part of the historical average return (shrink=0.5 keeps half the edge): a sober view, because the sample
    contains the 2020-26 bull run and survivorship."""
    x = r.dropna().values
    x = x - (1 - shrink) * x.mean()
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(horizon / block))
    starts = rng.integers(0, len(x) - block, size=(paths, nb))
    sims = np.concatenate([x[starts[:, [i]] + np.arange(block)] for i in range(nb)], axis=1)[:, :horizon]
    cum = np.cumprod(1 + sims, axis=1) - 1
    q = np.percentile(cum, [5, 25, 50, 75, 95], axis=0)
    return pd.DataFrame(q.T, columns=["p5", "p25", "p50", "p75", "p95"], index=np.arange(1, horizon + 1))
