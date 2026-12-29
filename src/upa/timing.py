"""Buy/sell timing: meta-labeling on triple-barrier outcomes, regime filter, sizing, trade levels, and an
event-driven backtest (stops, targets, trailing exits, costs). Everything is out-of-sample or uses data <= t."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from . import risk
from .models import N_JOBS
from .signals import MIN_LOG_TURNOVER

H = 21
K_UP, K_DN = 1.0, 1.0           # barrier multiples of daily-vol * sqrt(H); must match features.triple_barrier
CLASSES = {-1: 0, 0: 1, 1: 2}   # stop first, timeout, target first
META_FEATS = ["rank_score", "score_21", "score_63", "q50_21", "q50_63", "w21", "w63", "vol_pred_21", "vol_21", "ret_5", "ret_21",
              "rsi_14", "sma50_gap", "sma200_gap", "dist_52w_high", "vol_surge", "atr_pct", "log_turnover", "beta_126",
              "mkt_dist_200", "vix", "mkt_vol_21", "kalman_slope", "hurst_vr"]
META_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=200, subsample=0.7, subsample_freq=1,
                   colsample_bytree=0.7, reg_lambda=10.0, objective="multiclass", num_class=3, random_state=7, n_jobs=N_JOBS, verbose=-1)
PRIMARY_MIN = 0.70              # meta-model only sees rows the primary model likes (top 30%)
BUY_RANK = 0.80                 # hysteresis: open only in the top 20% (chosen on 2022-24; 0.90 left too much in cash) ...
KEEP_RANK = 0.70                # ... and keep until the score falls below the top 30%


# ------------------------------------------------------------------ labels / weights
def ewma_daily_vol(close: pd.DataFrame) -> pd.DataFrame:
    """Same estimator the triple-barrier labels use."""
    return np.log(close).diff().ewm(span=21, min_periods=15).std()


def uniqueness_weights(dates: pd.Series, h: int = H) -> np.ndarray:
    """Per-stock labels sampled every 5 days with horizon h overlap by (h/5 - 1) neighbours; weight = 1/concurrency.
    With a fixed horizon this is constant except at the end of the sample, where labels are truncated."""
    n = np.ceil(h / 5)
    return np.full(len(dates), 1.0 / n)


# ------------------------------------------------------------------ meta model
def prepare(oos: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """OOS primary predictions + the state columns the meta model needs + triple-barrier outcome."""
    need = [c for c in META_FEATS if c in panel.columns and c not in oos.columns] + ["tb_21", "tbret_21", "tbdays_21", "gap_1", "close"]
    df = oos.join(panel[list(dict.fromkeys(need))], how="left")
    g = df.groupby(level="date")
    df["rank_score"] = 0.5 * g["score_21"].rank(pct=True) + 0.5 * g["score_63"].rank(pct=True)
    df["w21"] = df["q90_21"] - df["q10_21"]
    df["w63"] = df["q90_63"] - df["q10_63"]
    df["liquid"] = df["log_turnover"] >= MIN_LOG_TURNOVER
    return df


def _fit_meta(tr: pd.DataFrame):
    y = tr["tb_21"].map(CLASSES).astype(int)
    return lgb.LGBMClassifier(**META_PARAMS).fit(tr[META_FEATS], y, sample_weight=uniqueness_weights(tr.index.get_level_values("date")))


def _probs(m, x: pd.DataFrame) -> pd.DataFrame:
    p = m.predict_proba(x[META_FEATS])
    return pd.DataFrame({"p_dn": p[:, 0], "p_to": p[:, 1], "p_up": p[:, 2]}, index=x.index)


def meta_walk_forward(df: pd.DataFrame, first_year: int = 2022) -> pd.DataFrame:
    """Expanding walk-forward of the meta model on OOS primary rows (purged by the 21-day label horizon)."""
    d = df[df["rank_score"] >= PRIMARY_MIN]
    dates = d.index.get_level_values("date")
    out = []
    for y in sorted(set(dates.year[dates.year >= first_year])):
        te_start = pd.Timestamp(f"{y}-01-01")
        tr = d[(dates < te_start - pd.tseries.offsets.BDay(H + 2))].dropna(subset=["tb_21"])
        te = d[dates.year == y]
        if len(tr) < 3000 or te.empty:
            continue
        out.append(_probs(_fit_meta(tr), te))
    return pd.concat(out) if out else pd.DataFrame()


def edge(p: pd.DataFrame, b: float = K_UP / K_DN) -> pd.Series:
    """Expected profit in stop-units: P(target)*b - P(stop)."""
    return p["p_up"] * b - p["p_dn"]


def choose_threshold(df: pd.DataFrame, p: pd.DataFrame, upto: str, cost: float = C.ONE_WAY_COST, min_n: int = 400) -> float:
    """Pick the edge threshold with the best t-statistic of net return per trade (rewards both size and consistency of
    the edge, so it does not pick a handful of lucky trades), using only data up to `upto`."""
    j = df.join(p, how="inner")
    j = j[(j.index.get_level_values("date") <= pd.Timestamp(upto)) & (j["rank_score"] >= BUY_RANK) & j["tbret_21"].notna()]
    e = edge(j)
    best, best_v = float(e.quantile(0.5)), -9
    for q in np.linspace(0.3, 0.9, 13):
        t = e.quantile(q)
        s = j.loc[e >= t, "tbret_21"] - 2 * cost
        if len(s) >= min_n:
            tstat = s.mean() / (s.std() / np.sqrt(len(s)))
            if tstat > best_v:
                best, best_v = float(t), float(tstat)
    return best


# ------------------------------------------------------------------ regime, entry style, sizing
def regime_mult(mkt_dist_200: float, vix_pct: float) -> float:
    """Gross exposure multiplier: market below its 200-day average and/or VIX in its top quintile cut risk."""
    bad = int(mkt_dist_200 < 0) + int(vix_pct >= 0.80)
    return {0: 1.0, 1: 0.5, 2: 0.25}[bad]


def vix_percentile(vix: pd.Series, win: int = 252) -> pd.Series:
    return vix.rolling(win, min_periods=60).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def entry_style(df: pd.DataFrame) -> pd.Series:
    """Classic setups, evaluated on features known at t."""
    up = df["sma200_gap"] > 0
    pull = up & (df["rsi_14"] < 45) & (df["ret_5"] < 0)
    brk = (df["dist_52w_high"] > -0.03) & (df["vol_surge"] > 1.3)
    trend = (df["sma50_gap"] > 0) & up
    return pd.Series(np.select([brk, pull, trend], ["Breakout", "Pullback", "Trend"], "None"), index=df.index)


def kelly_weight(p_up, p_dn, b: float, stop_pct, frac: float = 0.25):
    """Fractional Kelly for a 3-outcome bet (+b, -1, 0 in stop units), converted to a portfolio weight.
    f* ~ mu / var (small-edge approximation); weight = frac * f* / stop distance."""
    p_up, p_dn, stop_pct = np.asarray(p_up, float), np.asarray(p_dn, float), np.asarray(stop_pct, float)
    mu = p_up * b - p_dn
    var = np.maximum(p_up * b * b + p_dn - mu ** 2, 1e-6)
    f = np.clip(frac * mu / var, 0, None)
    return f / np.maximum(stop_pct, 1e-3)


def vol_target_weight(vol_ann, risk_budget: float = 0.006):
    """Weight such that a 1-sigma one-month move costs `risk_budget` of the portfolio."""
    return risk_budget / (np.maximum(np.asarray(vol_ann, float), 0.05) * np.sqrt(H / 252))


def invested_weight(vol_ann, mult: float = 1.0, n_slots: int = 20, cap: float = 0.10):
    """Equal-risk slots: 1/n_slots of the (regime-scaled) book, tilted by inverse volatility (x0.5 .. x1.5)."""
    v = np.maximum(np.asarray(vol_ann, float), 0.05)
    return np.minimum(mult / n_slots * np.clip(0.35 / v, 0.5, 1.5), cap)


def position_size(p_up, p_dn, vol_ann, stop_pct, mult: float = 1.0, cap: float = 0.10, rb: float = 0.006):
    w = np.minimum(kelly_weight(p_up, p_dn, K_UP / K_DN, stop_pct), vol_target_weight(vol_ann, rb))
    return np.minimum(w, cap) * mult


# ------------------------------------------------------------------ live trade plan
def trade_plan(latest: pd.DataFrame, probs: pd.DataFrame, sig_d: pd.Series, thr: float, mult: float) -> pd.DataFrame:
    """Per-stock action, entry zone, stop, target and size. `latest` has model scores and state; `sig_d` is EWMA daily vol."""
    d = latest.join(probs, how="left")
    sh = (sig_d.reindex(d.index) * np.sqrt(H)).clip(0.02, 0.5)
    d["edge"] = edge(d)
    d["stop_pct"], d["target_pct"] = K_DN * sh, K_UP * sh
    d["stop"] = d["close"] * (1 - d["stop_pct"])
    d["target"] = d["close"] * (1 + d["target_pct"])
    atr = d["atr_pct"] * d["close"]
    d["entry_low"] = d["close"] - 0.5 * atr
    d["entry_high"] = d["close"] * (1 + 0.5 * sig_d.reindex(d.index))         # do not chase above this
    d["style"] = entry_style(d)
    d["p_success"] = d["p_up"]
    d["size_pct"] = invested_weight(d["vol_21"], mult) * 100
    d["hold_days"] = H
    return d


def decide(d: pd.DataFrame, thr: float) -> pd.Series:
    """Live action per stock. BUY = top-10% score, meta edge above the threshold, liquid, not in a downtrend, sized > 0.
    SELL = bottom-20% score, or the meta model expects a stop-out more than a target while the score is below median."""
    buy = (d["rank_score"] >= BUY_RANK) & (d["edge"] >= thr) & d["liquid"] & (d["sma200_gap"] > -0.05) & (d["size_pct"] > 0.3)
    sell = (d["rank_score"] <= 0.20) | ((d["p_dn"] >= 0.45) & (d["rank_score"] < 0.5))
    return pd.Series(np.where(buy, "BUY", np.where(sell, "SELL", "HOLD")), index=d.index)


# ------------------------------------------------------------------ backtest engine
def simulate(sig: pd.DataFrame, wide: dict[str, pd.DataFrame], thr: float, regime: pd.Series, one_way_cost: float = C.ONE_WAY_COST,
             max_pos: int = 30, corr_max: float = 0.85, trail_atr: float = 3.0, use_trail: bool = True, use_chase: bool = True,
             styles: tuple[str, ...] | None = None, start: str = "2022-01-01", rf: float = C.RISK_FREE,
             use_target: bool = False, risk_budget: float = 0.006, sizing: str = "invested", n_slots: int = 20,
             buy_rank: float = BUY_RANK) -> dict:
    """Weekly decisions on OOS rows, next-open execution, intraday stop, chandelier trail (no fixed profit target by default:
    on 2022-24 data hard targets cut the Sharpe from ~0.95 to ~0.06), 21-day time stop,
    hysteresis exit (rank < top 30%), correlation-aware selection, regime-scaled gross. Cash earns the risk-free rate.
    `sig` needs: rank_score, p_up, p_dn, sma200_gap, liquid, atr_pct, vol_21, style, close (index: date, ticker)."""
    if len(sig) and sig["rank_score"].min() >= KEEP_RANK:
        raise ValueError("sig must hold every ranked stock, not only the top ones, or holdings can never be sold on a falling rank")
    o, h, l, c = wide["open"], wide["high"], wide["low"], wide["close"]
    days = c.index
    sigd = ewma_daily_vol(c)
    rets = c.pct_change(fill_method=None)
    dec_dates = sorted(d for d in sig.index.get_level_values("date").unique() if d >= pd.Timestamp(start))
    cost = one_way_cost
    cash, shares = 1.0, {}
    pos: dict[str, dict] = {}
    equity, trades, expo = {}, [], {}
    pending: dict = {"exit": set(), "enter": []}
    dec_set = set(dec_dates)
    cols = {t: i for i, t in enumerate(c.columns)}
    O, Hh, Ll, Cc = o.values, h.values, l.values, c.values

    def close_pos(t, px, day, why):
        nonlocal cash
        p = pos.pop(t)
        proceeds = p["sh"] * px * (1 - cost)
        cash += proceeds
        trades.append({"ticker": t, "entry": p["date"], "exit": day, "ret": px / p["px"] - 1 - 2 * cost, "days": p["n"], "why": why, "style": p["style"]})

    t0 = days.searchsorted(dec_dates[0]) if dec_dates else len(days)
    for di in range(t0, len(days)):
        day = days[di]
        # 1) execute orders decided on the previous day, at today's open
        for t in list(pending["exit"]):
            if t in pos:
                close_pos(t, O[di, cols[t]], day, "signal")
        for (t, w, lim, stop, target, style, atr) in pending["enter"]:
            j = cols[t]
            px = O[di, j]
            if not np.isfinite(px) or t in pos or len(pos) >= max_pos:
                continue
            if use_chase and px > lim:
                continue
            eq = cash + sum(p["sh"] * (Cc[di - 1, cols[k]] if np.isfinite(Cc[di - 1, cols[k]]) else p["px"]) for k, p in pos.items())
            amt = min(w * eq, cash / (1 + cost))
            if amt < 0.002 * eq:
                continue
            pos[t] = dict(sh=amt / px, px=px, stop=stop, target=target, hc=px, n=0, date=day, style=style, atr=atr, init=stop)
            cash -= amt * (1 + cost)
        pending = {"exit": set(), "enter": []}
        # 2) manage open positions intraday
        for t in list(pos):
            j, p = cols[t], pos[t]
            op, hi, lo, cl = O[di, j], Hh[di, j], Ll[di, j], Cc[di, j]
            if not np.isfinite(cl):
                continue
            p["n"] += 1
            if op <= p["stop"]:
                close_pos(t, op, day, "stop"); continue
            if lo <= p["stop"]:
                close_pos(t, p["stop"], day, "stop"); continue
            if use_target and op >= p["target"]:
                close_pos(t, op, day, "target"); continue
            if use_target and hi >= p["target"]:
                close_pos(t, p["target"], day, "target"); continue
            p["hc"] = max(p["hc"], cl)
            if use_trail and p["hc"] > p["px"] * (1 + 0.5 * (p["target"] / p["px"] - 1)):
                p["stop"] = max(p["stop"], p["hc"] - trail_atr * p["atr"])
            if p["n"] >= H:
                close_pos(t, cl, day, "time")
        cash *= 1 + rf / 252
        eq = cash + sum(p["sh"] * (Cc[di, cols[k]] if np.isfinite(Cc[di, cols[k]]) else p["px"]) for k, p in pos.items())
        equity[day] = eq
        expo[day] = 1 - cash / eq
        # 3) weekly decision at today's close -> orders for tomorrow's open
        if day in dec_set:
            g = sig.xs(day, level="date")
            rs = g["rank_score"]
            for t in pos:
                if t in rs.index and rs[t] < KEEP_RANK:
                    pending["exit"].add(t)
            mult = float(regime.get(day, 1.0))
            gross_room = max(mult - sum(p["sh"] * Cc[di, cols[k]] for k, p in pos.items() if np.isfinite(Cc[di, cols[k]])) / eq, 0)
            cand = g[(g["rank_score"] >= buy_rank) & g["liquid"] & (g["sma200_gap"] > -0.05) & g["p_up"].notna()].copy()
            cand["edge"] = edge(cand)
            cand = cand[cand["edge"] >= thr]
            if styles is not None:
                cand = cand[cand["style"].isin(styles)]
            cand = cand.sort_values("edge", ascending=False)
            held = set(pos) - pending["exit"]
            chosen: list[str] = list(held)
            win = rets.iloc[max(di - 126, 0):di + 1]
            for t, r in cand.iterrows():
                if t in held or gross_room <= 0.005 or len(chosen) >= max_pos:
                    continue
                if chosen:
                    cr = win[t].corr(win[chosen].mean(axis=1)) if t in win else 0
                    if np.isfinite(cr) and cr > corr_max:
                        continue
                sh_ = float(np.clip(sigd.iloc[di][t] * np.sqrt(H), 0.02, 0.5))
                stop_pct = K_DN * sh_
                if sizing == "invested":       # equal-risk slots: base 1/n_slots, tilted by inverse vol, gross scaled by regime
                    w = float(invested_weight(r["vol_21"], mult, n_slots))
                else:
                    w = float(position_size(r["p_up"], r["p_dn"], r["vol_21"], stop_pct, mult, rb=risk_budget))
                w = min(w, gross_room)
                if w < 0.005:
                    continue
                px = Cc[di, cols[t]]
                pending["enter"].append((t, w, px * (1 + 0.5 * sigd.iloc[di][t]), px * (1 - stop_pct), px * (1 + K_UP * sh_), r["style"], r["atr_pct"] * px))
                gross_room -= w
                chosen.append(t)
    eq = pd.Series(equity)
    r = eq.pct_change().fillna(0)
    return {"equity": eq, "returns": r, "trades": pd.DataFrame(trades), "open": len(pos), "exposure": pd.Series(expo)}


def trade_stats(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {}
    w = tr[tr["ret"] > 0]["ret"]
    ls = tr[tr["ret"] <= 0]["ret"]
    return {"n": int(len(tr)), "win_rate": float((tr["ret"] > 0).mean()), "avg_win": float(w.mean()) if len(w) else 0.0,
            "avg_loss": float(ls.mean()) if len(ls) else 0.0, "expectancy": float(tr["ret"].mean()),
            "avg_days": float(tr["days"].mean()), "profit_factor": float(w.sum() / -ls.sum()) if len(ls) and ls.sum() else np.nan,
            "exits": tr["why"].value_counts(normalize=True).round(3).to_dict()}
