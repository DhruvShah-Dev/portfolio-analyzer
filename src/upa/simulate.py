"""Trade simulator on past daily prices, with whole shares and real charges.

No peeking: a decision uses prices up to one day's close and is filled at the open of the next day the stock can be traded.
Prices are split and dividend adjusted, so quantities are in today's shares."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from . import costs

SAVE_FILE = C.DATA / "my_strategies.json"
MAX_RULES, MAX_STOCKS, MAX_SAVED = 10, 10, 50
BIG_MOVE = 0.45                       # a one-day move this large can be a spin-off or a data problem
MIN_DAYS = 20
TRIGGERS = {"profit": "profit reaches", "loss": "loss reaches", "fall": "falls from its high by", "days": "held for days"}
REENTRY = ("stay", "fall", "days")
TRADE_COLS = ["date", "signal", "ticker", "side", "qty", "price", "value", "charges", "pnl", "avg", "shares", "why"]
SLIPPAGE = costs.C.ONE_WAY_COST - costs.trade_cost(1.0, "BUY")      # paid on top of charges: 0.10% per trade in all, the same cost the Strategy page uses
BUY_RATE = costs.trade_cost(1.0, "BUY")          # buy charges are proportional to value


# ------------------------------------------------------------------ rules
@dataclass(frozen=True)
class Rule:
    side: str            # "sell" or "buy"
    pct: float           # sell: % of the shares held. buy: % of the starting money for that stock
    trigger: str         # a key of TRIGGERS
    value: float         # % (or days), always positive

    def __post_init__(self):
        if self.side not in ("sell", "buy") or self.trigger not in TRIGGERS:
            raise ValueError("Unknown rule.")
        for x in (self.pct, self.value):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError("Rule values must be numbers.")
        if not 0 < self.pct <= 100:
            raise ValueError("The share to buy or sell must be above 0% and at most 100%.")
        if self.value <= 0 or (self.trigger in ("loss", "fall") and self.value >= 100) or self.value > 5000:
            raise ValueError("The trigger level is out of range.")

    @property
    def why(self) -> str:
        v = f"{self.value:g}"
        return {"profit": f"+{v}% profit", "loss": f"-{v}% loss", "fall": f"fell {v}% from high", "days": f"held {v} days"}[self.trigger]


def check_rules(rules: list[Rule], start_pct: float) -> list[str]:
    """Plain warnings about rules that clash or can never run."""
    out = []
    if len(set(rules)) < len(rules):
        out.append("Two rules are identical. Both will run.")
    sells, buys = [r for r in rules if r.side == "sell"], [r for r in rules if r.side == "buy"]
    if any(s.trigger == b.trigger and s.value == b.value for s in sells for b in buys):
        out.append("A buy and a sell trigger at the same level. The sell goes first.")
    if buys and start_pct >= 100:
        out.append("All money is invested at the start, so buy rules have no cash until something is sold.")
    stop = min((s.value for s in sells if s.trigger == "loss" and s.pct >= 100), default=None)
    if stop is not None and any(b.trigger == "loss" and b.value > stop for b in buys):
        out.append(f"Everything is sold at a {stop:g}% loss, so buying at a bigger loss will rarely happen.")
    return out


# ------------------------------------------------------------------ prices and results
@dataclass
class Prices:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    def window(self, tickers, start, end) -> "Prices":
        ix = self.close.index[(self.close.index >= pd.Timestamp(start)) & (self.close.index <= pd.Timestamp(end))]
        cut = lambda d: d.reindex(index=ix, columns=list(tickers))
        return Prices(cut(self.open), cut(self.high), cut(self.low), cut(self.close), cut(self.volume))

    def tradable(self) -> pd.DataFrame:
        """False on days with no trades, missing prices, or one price all day (high equals low, usually a trading halt)."""
        return self.open.gt(0) & self.close.notna() & self.high.gt(self.low) & self.volume.gt(0)


@dataclass
class Result:
    amount: float
    equity: pd.Series
    cash: pd.Series
    trades: pd.DataFrame
    holdings: pd.DataFrame                       # ticker, qty, avg, price, paper
    notes: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    skipped_no_cash: int = 0
    idle: float = 0.0                            # ready-made: average share of the money that could not be invested

    @property
    def final(self) -> float:
        return float(self.equity.iloc[-1])

    @property
    def booked(self) -> float:
        return float(self.trades["pnl"].fillna(0).sum())

    @property
    def paper(self) -> float:
        return float(self.holdings["paper"].sum())

    @property
    def charges(self) -> float:
        return float(self.trades["charges"].sum())

    @property
    def worst_fall(self) -> float:
        return float((self.equity / self.equity.cummax().clip(lower=self.amount) - 1).min())


class _Book:
    """Cash and shares for one pot of money. Every fill goes through here."""

    def __init__(self, cash: float):
        self.cash, self.qty, self.avg, self.trades, self.no_cash, self.tiny = float(cash), {}, {}, [], 0, 0

    def buy(self, t, px, budget, day, sig, why, at_least_one=True) -> int:
        px = px * (1 + SLIPPAGE)
        unit = px * (1 + BUY_RATE)
        q = int(min(budget, self.cash) / unit + 1e-9)
        if q < 1 and at_least_one and self.cash >= unit:
            q = 1
        while q > 0 and q * unit > self.cash:
            q -= 1
        if q < 1:
            self.no_cash += 1
            return 0
        val, fee = q * px, q * px * BUY_RATE
        old = self.qty.get(t, 0)
        self.avg[t] = (self.avg.get(t, 0.0) * old + val) / (old + q)
        self.qty[t] = old + q
        self.cash = max(self.cash - val - fee, 0.0)
        self.trades.append((day, sig, t, "BUY", q, px, val, fee, np.nan, self.avg[t], self.qty[t], why))
        return q

    def sell(self, t, px, q, day, sig, why) -> int:
        q = min(int(q), self.qty.get(t, 0))
        if q < 1:
            return 0
        px = px * (1 - SLIPPAGE)
        val = q * px
        fee = costs.trade_cost(val, "SELL", q)
        if self.cash + val - fee < 0:
            self.tiny += 1
            return 0
        avg = self.avg[t]
        self.qty[t] -= q
        self.cash += val - fee
        self.trades.append((day, sig, t, "SELL", q, px, val, fee, q * (px - avg), avg, self.qty[t], why))
        return q


def _holdings(books, last: pd.Series) -> pd.DataFrame:
    rows = [(t, q, b.avg[t], float(last[t]), q * (float(last[t]) - b.avg[t])) for b in books for t, q in b.qty.items() if q > 0]
    return pd.DataFrame(rows, columns=["ticker", "qty", "avg", "price", "paper"])


def _trades(rows) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=TRADE_COLS)
    d["order"] = (d["side"] == "BUY").astype(int)
    return d.sort_values(["date", "order"], kind="stable").drop(columns="order").reset_index(drop=True)


def short(t: str) -> str:
    return t


def _names(ts, n=5) -> str:
    ts = [short(t) for t in ts]
    return ", ".join(ts[:n]) + (f" and {len(ts) - n} more" if len(ts) > n else "")


# ------------------------------------------------------------------ build your own
def _run_stock(t, dates, o, c, ok, pot, start_pct, rules, reentry, reentry_value):
    """One stock with its own pot of money. Returns (book, daily equity, daily cash, pending notes, was the first buy possible)."""
    bk = _Book(pot)
    n = len(dates)
    eq, cash = [0.0] * n, [0.0] * n
    orders = [("buy", pot * start_pct / 100, "Start", dates[0], None)]
    fired: set[int] = set()
    high = last_buy = last_sell = sell_px = None
    px, ever, first_ok = float("nan"), False, True
    for i in range(n):
        if orders and ok[i]:
            for side, x, why, sig, _ in sorted(orders, key=lambda z: z[0] != "sell"):
                if side == "sell":
                    if bk.sell(t, o[i], x, dates[i], sig, why):
                        last_sell, sell_px = dates[i], o[i]
                elif bk.buy(t, o[i], x, dates[i], sig, why):
                    ever, last_buy, high = True, dates[i], o[i]
                    fired.clear()                                       # the average changed, so every rule is live again
                elif why == "Start":
                    first_ok = False
                    bk.no_cash -= 1
            orders = []
            if not bk.qty.get(t):
                fired.clear()
        if c[i] == c[i]:
            px = c[i]
            q = bk.qty.get(t, 0)
            if q > 0:
                high = max(high, px)
                gain = (px / bk.avg[t] - 1) * 100
                for k, r in enumerate(rules):
                    if k in fired:
                        continue
                    hit = (gain >= r.value - 1e-9 if r.trigger == "profit" else gain <= -r.value + 1e-9 if r.trigger == "loss" else
                           (px / high - 1) * 100 <= -r.value + 1e-9 if r.trigger == "fall" else (dates[i] - last_buy).days >= r.value)
                    if hit:
                        fired.add(k)
                        amt = max(1, int(q * r.pct / 100 + 1e-9)) if r.side == "sell" else pot * r.pct / 100
                        orders.append((r.side, amt, r.why, dates[i], k))
            elif ever and not orders and reentry != "stay":
                if (reentry == "fall" and px <= sell_px * (1 - reentry_value / 100)) or (reentry == "days" and (dates[i] - last_sell).days >= reentry_value):
                    orders.append(("buy", bk.cash * start_pct / 100, "Bought again", dates[i], None))
                    if bk.cash < px * (1 + BUY_RATE):                   # cannot afford a single share any more
                        orders = []
        q = bk.qty.get(t, 0)
        cash[i] = bk.cash
        eq[i] = bk.cash + (q * px if q else 0.0)
    left = [f"{side.upper()} {short(t)} ({why})" for side, _, why, _, _ in orders if why != "Start"]
    return bk, eq, cash, left, first_ok, ever


def run_rules(p: Prices, tickers: list[str], amount: float, start, end, rules: list[Rule], start_pct: float = 100, reentry: str = "stay",
              reentry_value: float = 10, weights: dict[str, float] | None = None) -> Result:
    """Each stock gets its own share of the money, so one stock never spends another's cash."""
    if not tickers:
        raise ValueError("Pick at least one stock.")
    if len(set(tickers)) != len(tickers) or len(tickers) > MAX_STOCKS:
        raise ValueError(f"Pick up to {MAX_STOCKS} different stocks.")
    if not amount > 0 or not 0 < start_pct <= 100 or reentry not in REENTRY or (reentry != "stay" and not reentry_value > 0) or len(rules) > MAX_RULES:
        raise ValueError("Check the amounts: they must be above zero.")
    w = p.window(tickers, start, end)
    if len(w.close) < MIN_DAYS:
        raise ValueError(f"Pick a longer period: at least {MIN_DAYS} trading days.")
    if w.close.notna().sum().max() == 0:
        raise ValueError("None of these stocks were listed in this period.")
    share = pd.Series(weights if weights else {t: 1.0 for t in tickers}, dtype=float).reindex(tickers).fillna(0)
    share = share / share.sum()
    dates = list(w.close.index)
    ok = w.tradable()
    books, rows, pend, dear, late = [], [], [], [], []
    eq, cash = np.zeros(len(dates)), np.zeros(len(dates))
    for t in tickers:
        bk, e, ca, left, first_ok, ever = _run_stock(t, dates, w.open[t].tolist(), w.close[t].tolist(), ok[t].tolist(), amount * share[t], start_pct, rules, reentry, reentry_value)
        books.append(bk)
        rows += bk.trades
        pend += left
        eq += e
        cash += ca
        if not first_ok:
            dear.append(t)
        f = w.close[t].first_valid_index()
        if f is None or dates.index(f) > 5:
            late.append((t, f))
    notes = []
    if dear:
        notes.append(f"Too expensive for this amount, so not bought: {_names(dear)}.")
    for t, f in late[:5]:
        notes.append(f"{short(t)} " + (f"listed on {f:%d %b %Y}. Its money waited in cash until then." if f is not None else "was not listed in this period. Its money stayed in cash."))
    nc = sum(b.no_cash for b in books)
    if nc:
        notes.append(f"{nc} buy{'s' if nc > 1 else ''} skipped: not enough cash.")
    if any(b.tiny for b in books):
        notes.append("Some tiny sales were skipped because the charges were more than the sale.")
    tr = _trades(rows)
    notes += big_moves(w, tr)
    return Result(amount, pd.Series(eq, w.close.index), pd.Series(cash, w.close.index), tr, _holdings(books, w.close.ffill().iloc[-1]), notes, pend, nc)


def big_moves(w: Prices, trades: pd.DataFrame) -> list[str]:
    """Very large one-day moves in a stock while it was held."""
    out = []
    for t, x in trades.groupby("ticker"):
        r = w.close[t].pct_change(fill_method=None)
        for d, m in r[r.abs() > BIG_MOVE].items():
            before = x[x["date"] < d]
            if len(before) and before["shares"].iloc[-1] > 0:
                out.append(f"{short(t)} moved {m * 100:+.0f}% on {d:%d %b %Y} while held. Check the news: if it was a spin-off or a split, this result is wrong.")
    return out[:5]


def start_month_luck(p: Prices, tickers, amount, rules, start_pct, reentry, reentry_value, weights=None, months: int = 120) -> pd.DataFrame:
    """The same plan started in every month of the past, each held for one year. Return per start month, and just holding for comparison.
    Only months when every stock was already listed, so like is compared with like."""
    listed = [p.close[t].first_valid_index() for t in tickers]
    if not listed or any(x is None for x in listed):
        return pd.DataFrame(columns=["start", "ret", "hold"])
    w = p.window(tickers, max(listed), p.close.index[-1])
    ix, ok = w.close.index, w.tradable()
    share = pd.Series(weights if weights else {t: 1.0 for t in tickers}, dtype=float).reindex(tickers).fillna(0)
    share = share / share.sum()
    arr = {t: (w.open[t].tolist(), w.close[t].tolist(), ok[t].tolist()) for t in tickers}
    firsts = [d for d in pd.Series(ix, index=ix).groupby(ix.to_period("M")).first() if d + pd.DateOffset(years=1) <= ix[-1]][-months:]
    out = []
    for d in firsts:
        a, b = ix.searchsorted(d), ix.searchsorted(d + pd.DateOffset(years=1), side="right")
        dates, tot = list(ix[a:b]), [0.0, 0.0]
        for t in tickers:
            o, c, k = (x[a:b] for x in arr[t])
            for j, (sp, rl, re_) in enumerate(((start_pct, rules, reentry), (100, [], "stay"))):
                tot[j] += _run_stock(t, dates, o, c, k, amount * share[t], sp, rl, re_, reentry_value)[1][-1]
        out.append((d, tot[0] / amount - 1, tot[1] / amount - 1))
    return pd.DataFrame(out, columns=["start", "ret", "hold"])


# ------------------------------------------------------------------ ready-made strategies
def run_weights(p: Prices, target: pd.DataFrame, amount: float, start, end, min_change: float = 0.20) -> Result:
    """Turn a strategy's daily target weights (decided at each close) into whole-share orders filled at the next tradable open."""
    if not amount > 0:
        raise ValueError("Check the amounts: they must be above zero.")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    prior = target.index[target.index < start]
    first_sig = prior[-1] if len(prior) else target.index[0]
    tg = target.loc[first_sig:end]
    used = tg.columns[(tg > 1e-9).any()]
    w = p.window(used, start, end)
    if len(w.close) < MIN_DAYS:
        raise ValueError(f"Pick a longer period: at least {MIN_DAYS} trading days.")
    tg = tg[used]
    dates, cols = w.close.index, list(used)
    if not cols:
        flat = pd.Series(float(amount), dates)
        return Result(amount, flat, flat.copy(), _trades([]), _holdings([], pd.Series(dtype=float)), ["This strategy stayed in cash for the whole period."])
    changed = tg.diff().abs().gt(1e-9).any(axis=1)
    changed.iloc[0] = True
    T = tg.reindex(dates).to_numpy()
    ch = changed.reindex(dates).fillna(False).to_numpy()
    O, CL, OK = w.open.to_numpy(), w.close.ffill().to_numpy(), w.tradable().to_numpy()
    before = p.close.loc[:first_sig, cols].ffill().iloc[-1].to_numpy()
    bk = _Book(amount)
    pos = {t: j for j, t in enumerate(cols)}

    def plan(row, px, equity, sig):
        want = {}
        for j in np.flatnonzero((row > 1e-9) | np.array([bk.qty.get(t, 0) > 0 for t in cols])):
            t, have = cols[j], bk.qty.get(cols[j], 0)
            if not np.isfinite(px[j]):
                continue
            q = int(equity * row[j] / px[j] + 1e-9)
            if q > 0 and have > 0 and abs(q - have) < min_change * have:
                continue
            if q != have:
                want[t] = (q, float(row[j]), sig)
        return want

    orders = plan(tg.iloc[0].to_numpy(), before, amount, first_sig)
    eq, cash, idle = np.zeros(len(dates)), np.zeros(len(dates)), []
    for i, d in enumerate(dates):
        if orders:
            live = [t for t in orders if OK[i, pos[t]]]
            for t in [t for t in live if orders[t][0] < bk.qty.get(t, 0)]:
                q, wt, sig = orders.pop(t)
                bk.sell(t, O[i, pos[t]], bk.qty[t] - q, d, sig, "Left the list" if wt <= 1e-9 else "Trimmed")
            for t in sorted([t for t in live if t in orders], key=lambda t: -orders[t][1]):
                q, wt, sig = orders.pop(t)
                more, px = q - bk.qty.get(t, 0), O[i, pos[t]]
                if more > 0:
                    bk.buy(t, px, more * px * (1 + SLIPPAGE) * (1 + BUY_RATE), d, sig, "Added" if bk.qty.get(t) else "Joined the list", at_least_one=False)
        held = sum(q * CL[i, pos[t]] for t, q in bk.qty.items() if q)
        eq[i], cash[i] = bk.cash + held, bk.cash
        idle.append(max(T[i].sum() - held / eq[i], 0.0) if eq[i] > 0 else 0.0)
        if ch[i]:
            orders = plan(T[i], CL[i], eq[i], d)                 # a new list replaces anything still waiting
    names = [f"{'BUY' if q > bk.qty.get(t, 0) else 'SELL'} {short(t)}" for t, (q, _, _) in orders.items()]
    tr = _trades(bk.trades)
    r = Result(amount, pd.Series(eq, dates), pd.Series(cash, dates), tr, _holdings([bk], w.close.ffill().iloc[-1]), big_moves(w, tr), names)
    r.idle = float(np.mean(idle[1:])) if len(idle) > 1 else 0.0
    return r


def suggested_amount(p: Prices, target_row: pd.Series, asof, invest: float = 0.9) -> float | None:
    """Smallest round amount that puts at least `invest` of the money to work in whole shares."""
    row = target_row[target_row > 1e-9]
    if row.empty:
        return None
    px = p.close.loc[:pd.Timestamp(asof), row.index].ffill().iloc[-1]
    for a in (1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6):
        if (np.floor(a * row / px) * px).sum() / (a * row.sum()) >= invest:
            return a
    return None


# ------------------------------------------------------------------ saved strategies
def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w \-+%().]", "", str(name))).strip()[:40]


def _valid(spec) -> dict | None:
    try:
        rules = [Rule(r["side"], float(r["pct"]), r["trigger"], float(r["value"])) for r in spec["rules"]][:MAX_RULES]
        sp, re_, rv = float(spec["start_pct"]), spec["reentry"], float(spec["reentry_value"])
        if not 0 < sp <= 100 or re_ not in REENTRY or not 0 < rv <= 5000:
            return None
        return {"rules": [asdict(r) for r in rules], "start_pct": sp, "reentry": re_, "reentry_value": rv}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def load_saved(path=None) -> tuple[dict, bool]:
    """(strategies, file is damaged). Unusable entries are left out."""
    path = path or SAVE_FILE
    if not path.exists():
        return {}, False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError
    except (ValueError, OSError):
        return {}, True
    good = {clean_name(k): _valid(v) for k, v in raw.items()}
    return {k: v for k, v in good.items() if k and v}, False


def write_saved(items: dict, path=None) -> None:
    """A damaged file is kept next to the new one, never overwritten."""
    path = path or SAVE_FILE
    if load_saved(path)[1]:
        n = 1
        while (bad := path.with_name(f"{path.stem}.damaged{n}.json")).exists():
            n += 1
        path.replace(bad)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(list(items.items())[-MAX_SAVED:]), indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
