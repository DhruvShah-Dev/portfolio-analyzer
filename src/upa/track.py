"""Follow every Screener call as if it were real, with rules fixed in advance:
a call can only be traded at the first market opening after it was made; buy at the open, or at the top of the "buy between" range if the price comes
down to it that day, else not at all; sell at the target, at the next opening after a close below the stop, at the opening after a SELL call, or after
21 trading days; HOLD = do nothing. Charges and slippage are always paid. A stock already held is not bought again."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import costs
from .simulate import SLIPPAGE

FILE = C.LOG / "calls.parquet"                       # every call ever made, never changed afterwards
TEST_FILE = C.MODELS / "oos_calls.parquet"           # calls for past years by models that had not seen them
ACCOUNT = 100_000                                  # the Screener's size % is taken of this
OPEN_AT = pd.Timedelta(hours=9, minutes=30)
MAX_DAYS = 21
MIN_BUY = 50
COLS = ["asof", "ticker", "made_at", "signal", "close", "entry_high", "stop", "target", "size_pct", "rank_score", "sp500"]


def now_ny() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York").tz_localize(None).floor("s")


def log_calls(sig: pd.DataFrame, made_at: pd.Timestamp | None = None) -> int:
    """Add today's calls to the record. Running it again with the same calls adds nothing; changed calls are added beside the old ones, with their own time."""
    d = sig.rename_axis("ticker").reset_index().reindex(columns=COLS)
    d["made_at"], d["asof"] = made_at or now_ny(), pd.to_datetime(d["asof"])
    if FILE.exists():
        old = pd.read_parquet(FILE)
        same = old[old["asof"] == d["asof"].iloc[0]]
        if len(same):
            last = same[same["made_at"] == same["made_at"].max()].set_index("ticker")["signal"]
            if last.to_dict() == d.set_index("ticker")["signal"].to_dict():
                return 0
        d = pd.concat([old, d], ignore_index=True)
        n = len(d) - len(old)
    else:
        n = len(d)
    C.LOG.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    d.to_parquet(tmp)
    tmp.replace(FILE)
    return n


def schedule(calls: pd.DataFrame, days: pd.DatetimeIndex) -> dict[pd.Timestamp, pd.DataFrame]:
    """Trading day -> the calls to act on at its opening: the newest set made before that opening."""
    out, newest = {}, pd.Timestamp.min
    for made, g in calls.groupby("made_at"):                                    # in the order they were made
        if g["asof"].iloc[0] < newest:                                          # calls for an older day, written down late
            continue
        newest = g["asof"].iloc[0]
        i = (days + OPEN_AT).searchsorted(made, side="right")
        if i < len(days):
            out[days[i]] = g
    return out


def follow(calls: pd.DataFrame, wide: dict[str, pd.DataFrame], spy: pd.Series, account: float = ACCOUNT, limited: bool = False) -> dict:
    """limited=False: every BUY gets its suggested amount, however much money that takes. limited=True: one account of `account` dollars, best rank first,
    until the cash is used. Returns trades (one row per BUY that was acted on or missed) and days (profit so far, money in the market, same money in SPY)."""
    c = wide["close"]
    days, col = c.index, {t: j for j, t in enumerate(c.columns)}
    O, H, L, Cl = (wide[k].reindex(index=days, columns=c.columns).values for k in ("open", "high", "low", "close"))
    Cl = pd.DataFrame(Cl).ffill().values
    nf = spy.reindex(days).ffill().values
    plan = schedule(calls, days)
    if not plan:
        return {"trades": pd.DataFrame(), "days": pd.DataFrame()}
    cash, done, spy_done, pos, rows, hist = float(account), 0.0, 0.0, {}, [], []
    first = min(plan)

    def sell(t, px, i, why, nf_px):
        nonlocal cash, done, spy_done
        p = pos.pop(t)
        got = p["qty"] * px * (1 - SLIPPAGE)
        got -= costs.trade_cost(got, "SELL", p["qty"])
        cash += got
        done += got - p["paid"]
        spy_done += p["paid"] * (nf_px / p["spy"] - 1)
        rows.append(p["row"] | {"sold": days[i], "sell_price": px, "why": why, "profit": got - p["paid"], "pct": got / p["paid"] - 1, "days": p["n"], "worth": got, "charges": p["row"]["charges"] + p["qty"] * px - got})

    for i in range(days.get_loc(first), len(days)):
        g = plan.get(days[i])
        sold_now = set(g.loc[g["signal"] == "SELL", "ticker"]) if g is not None else set()
        for t in list(pos):                                                    # 1. the opening: sales first, then buys
            j, p = col[t], pos[t]
            if np.isfinite(O[i, j]) and (p["leave"] or t in sold_now):
                sell(t, O[i, j], i, p["leave"] or "SELL call", nf[i - 1] if i else nf[i])
        if g is not None:
            for r in g[g["signal"] == "BUY"].sort_values("rank_score", ascending=False).to_dict("records"):
                t = r["ticker"]
                if t in pos or t not in col:
                    continue
                j, k = col[t], days.searchsorted(r["asof"], side="right") - 1
                scale = Cl[k, j] / r["close"] if k >= 0 else np.nan             # prices are restated after a split or dividend: move the levels along
                top, stop, target = (r[x] * scale for x in ("entry_high", "stop", "target"))
                row = {"ticker": t, "asof": r["asof"], "made_at": r["made_at"], "bought": days[i], "top": top, "stop": stop, "target": target, "size_pct": r["size_pct"], "sp500": r["sp500"]}
                if not (np.isfinite(O[i, j]) and np.isfinite(top)):
                    rows.append(row | {"why": "No price"})
                    continue
                at_open = O[i, j] <= top
                if not at_open and not L[i, j] <= top:
                    rows.append(row | {"why": "Too expensive"})
                    continue
                px = O[i, j] if at_open else top
                unit = px * (1 + SLIPPAGE)
                unit += costs.trade_cost(unit, "BUY")
                want = r["size_pct"] / 100 * account
                qty = np.floor((min(want, cash) if limited else want) / unit)
                if qty < 1 or qty * unit < MIN_BUY:
                    rows.append(row | {"why": "No cash left" if limited else "One share costs too much"})
                    continue
                paid = qty * unit
                cash -= paid
                pos[t] = {"qty": qty, "paid": paid, "spy": (nf[i - 1] if at_open and i else nf[i]), "n": 0, "leave": "", "new": not at_open,
                          "row": row | {"qty": qty, "buy_price": px, "paid": paid, "charges": paid - qty * px}}
        for t in list(pos):                                                    # 2. during the day
            j, p = col[t], pos[t]
            p["n"] += 1
            if not p["new"] and H[i, j] >= p["row"]["target"]:                  # bought during the day: the day's high may have come first
                sell(t, max(p["row"]["target"], O[i, j]), i, "Target", nf[i])
                continue
            p["new"] = False
            if Cl[i, j] < p["row"]["stop"]:
                p["leave"] = "Stop"
            elif p["n"] >= MAX_DAYS:
                sell(t, Cl[i, j], i, "Time", nf[i])
        live = sum(p["qty"] * Cl[i, col[t]] for t, p in pos.items())
        hist.append({"date": days[i], "profit": done + live - sum(p["paid"] for p in pos.values()), "in_market": live, "held": len(pos),
                     "spy": spy_done + sum(p["paid"] * (nf[i] / p["spy"] - 1) for p in pos.values())})
    for t, p in pos.items():
        w = p["qty"] * Cl[-1, col[t]]
        rows.append(p["row"] | {"why": "Holding", "sell_price": Cl[-1, col[t]], "profit": w - p["paid"], "pct": w / p["paid"] - 1, "days": p["n"], "worth": w})
    return {"trades": pd.DataFrame(rows), "days": pd.DataFrame(hist).set_index("date")}


def summary(r: dict) -> dict:
    """The few numbers that matter. Money needed = the most that was tied up at one time."""
    t = r["trades"]
    b = t[t["paid"].notna()] if "paid" in t else t.iloc[:0]
    if b.empty:
        return {"n": 0, "missed": len(t)}
    s = b[b["why"] != "Holding"]
    return {"n": len(b), "missed": len(t) - len(b), "open": int((b["why"] == "Holding").sum()), "paid": float(b["paid"].sum()), "profit": float(b["profit"].sum()), "spy": float(r["days"]["spy"].iloc[-1]),
            "pct": float(b["profit"].sum() / b["paid"].sum()), "spy_pct": float(r["days"]["spy"].iloc[-1] / b["paid"].sum()), "sold": len(s), "won": float((s["profit"] > 0).mean()) if len(s) else np.nan,
            "up": float((b["profit"] > 0).mean()), "charges": float(b["charges"].sum()), "most": float(r["days"]["in_market"].max())}


def after_calls(calls: pd.DataFrame, wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average change of every stock marked BUY, HOLD and SELL, from the first opening after each call to now. No charges."""
    out = []
    for day, g in schedule(calls, wide["close"].index).items():
        o, last = wide["open"].reindex(wide["close"].index).loc[day], wide["close"].ffill().iloc[-1]
        ch = (last / o - 1).reindex(g["ticker"])
        out.append(pd.DataFrame({"signal": g["signal"].values, "change": ch.values}))
    d = pd.concat(out).dropna() if out else pd.DataFrame({"signal": [], "change": []})
    return d.groupby("signal")["change"].agg(["mean", "size"]).reindex(["BUY", "HOLD", "SELL"])


def test_calls() -> pd.DataFrame:
    """Weekly calls since 2022 from models trained only on earlier years, with the same BUY / SELL rules as today."""
    from . import timing as T
    from .data import load
    f = C.MODELS / "oos_blend.parquet"
    oos = pd.read_parquet(f if f.exists() else C.MODELS / "oos_preds.parquet")
    import pyarrow.parquet as pq
    need = [c for c in dict.fromkeys(T.META_FEATS + ["tb_21", "tbret_21", "tbdays_21", "gap_1", "close", "log_turnover"]) if c not in oos.columns and c in pq.read_schema(C.RAW / "panel.parquet").names]
    df = T.prepare(oos, pd.read_parquet(C.RAW / "panel.parquet", columns=need))
    d = df[df.index.get_level_values("date").year >= 2022].join(T.meta_walk_forward(df, first_year=2022))
    dates, tick = d.index.get_level_values("date"), d.index.get_level_values("ticker")
    cl = load("close")
    from .data import load_market
    mk = load_market().reindex(cl.index).ffill()
    dist, vp = mk["SPY"] / mk["SPY"].rolling(200, min_periods=150).mean() - 1, T.vix_percentile(mk["VIX"])
    mult = np.array([T.regime_mult(a, b) if np.isfinite(a) and np.isfinite(b) else 1.0 for a, b in zip(dist.reindex(dates), vp.reindex(dates))])
    sd = T.ewma_daily_vol(cl).stack().reindex(d.index)
    sh, px = (sd * np.sqrt(T.H)).clip(.02, .5), cl.stack().reindex(d.index)
    d["edge"], d["size_pct"] = T.edge(d), T.invested_weight(d["vol_21"]) * mult * 100
    d["size_pct"] = np.minimum(d["size_pct"], 10)
    out = pd.DataFrame({"asof": dates, "ticker": tick, "made_at": dates + pd.Timedelta(hours=20), "signal": T.decide(d, 0.0).values, "close": px.values, "entry_high": (px * (1 + .5 * sd)).values,
                        "stop": (px * (1 - sh)).values, "target": (px * (1 + sh)).values, "size_pct": d["size_pct"].values, "rank_score": d["rank_score"].values, "sp500": True})
    return out[out["signal"] != "HOLD"].reset_index(drop=True)
