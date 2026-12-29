import json
import uuid

import numpy as np
import pandas as pd
import streamlit as st

import common as K
import sim_theme as T
from upa import config as C
from upa import data as D
from upa import extra as X
from upa import history as HI
from upa import portfolio as P
from upa import simulate as S
from upa.strategies import longterm as LT
from upa.strategies import summary as SM

K.setup("Simulation")
K.header("Simulation", fresh=False)
K.require_data()

READY_FROM = pd.Timestamp("2017-01-01")
EXAMPLES = {
    "Book profit in steps": dict(start=100, rules=[("sell", 25, "profit", 5), ("sell", 100, "profit", 10)]),
    "Buy the dip": dict(start=50, rules=[("buy", 25, "loss", 5), ("sell", 50, "profit", 10)]),
    "Stop loss": dict(start=100, rules=[("sell", 100, "loss", 10)]),
    "Trailing stop": dict(start=100, rules=[("sell", 100, "fall", 15)]),
}
REENTRY = {"stay": "Stay in cash", "fall": "Buy again after it falls", "days": "Buy again after some days"}


# ------------------------------------------------------------------ data
@st.cache_resource(ttl=600, show_spinner=False)
def prices() -> S.Prices:
    c = X.add_to(D.load("close"))
    o, h, l, v = (X.add_to(D.load(k), k).reindex(index=c.index, columns=c.columns) for k in ("open", "high", "low", "volume"))
    return S.Prices(o, h, l, c, v)


@st.cache_resource(ttl=600, show_spinner=False, max_entries=20)
def long_prices(tickers: tuple) -> S.Prices:
    """A few stocks from their first day on Yahoo, for your own rules. Ready-made strategies start in 2017."""
    p = prices()
    return S.Prices(**HI.extend({f: getattr(p, f)[list(tickers)] for f in HI.FIELDS}))


@st.cache_data(ttl=3600, show_spinner=False)
def us_list() -> pd.DataFrame:
    return X.directory()


def fetch(tickers):
    """Download picked stocks outside the S&P 500, once per price update, then draw the page again with them."""
    other = [t for t in tickers if t not in K.in_model()]
    if other:
        with st.spinner("Getting prices…"):
            new_prices = X.ensure(other, since=(C.RAW / "close.parquet").stat().st_mtime)
            if new_prices:
                HI.update(other)
        if new_prices:
            long_prices.clear()
            K.close.clear()
            prices.clear()
            st.rerun()


@st.cache_resource(ttl=600, show_spinner="Working out the strategy…")
def targets(key: str) -> pd.DataFrame:
    f, params = C.DATA / "strategies" / "results.json", {}
    if f.exists():
        try:
            params = json.loads(f.read_text(encoding="utf-8"))["longterm"]["results"][key]["params"]
        except (ValueError, KeyError):
            params = {}
    return LT.STRATS[key]["fn"](LT.build_ctx(), **params)


@st.cache_data(ttl=600, show_spinner=False)
def run_ready(key, amount, start, end, _asof):
    return S.run_weights(prices(), targets(key), amount, start, end)


@st.cache_data(ttl=600, show_spinner=False)
def run_own(tickers, weights, amount, start, end, rules, pct, re_, rv, _asof):
    return S.run_rules(long_prices(tickers), list(tickers), amount, start, end, [S.Rule(*r) for r in rules], pct, re_, rv, dict(zip(tickers, weights)))


@st.cache_data(ttl=600, show_spinner="Trying every starting month…")
def luck(tickers, weights, amount, rules, pct, re_, rv, _asof):
    return S.start_month_luck(long_prices(tickers), list(tickers), amount, [S.Rule(*r) for r in rules], pct, re_, rv, dict(zip(tickers, weights)), months=360)


# ------------------------------------------------------------------ rules in session (kept when you visit another page)
new = lambda side="sell", pct=50, trigger="profit", value=10: {"id": uuid.uuid4().hex[:8], "side": side, "pct": pct, "trigger": trigger, "value": value}


def set_plan(rules, start, re_="stay", rv=10):
    st.session_state["sim_rules"] = [new(*r) for r in rules]
    st.session_state["sim_start"], st.session_state["sim_re"], st.session_state["sim_rv"] = int(start), re_, int(rv)


def drop(i):
    st.session_state["sim_rules"] = [r for r in st.session_state["sim_rules"] if r["id"] != i]


def keep(name, default):
    """Widget values vanish when another page is opened; this keeps a copy and puts it back."""
    st.session_state.setdefault(name, st.session_state.get("_" + name, default))


def remember(*names):
    for n in names:
        st.session_state["_" + n] = st.session_state[n]


px = prices()
first, last = px.close.index[0], px.close.index[-1]
asof = str(last.date())
if "sim_rules" not in st.session_state:
    st.session_state["sim_rules"] = [new(*r) for r in [("sell", 25, "profit", 5), ("sell", 100, "profit", 10), ("buy", 20, "loss", 5)]]

# ------------------------------------------------------------------ setup
keep("sim_mode", "Ready-made")
mode = st.segmented_control("Mode", ["Ready-made", "Build your own"], key="sim_mode", label_visibility="collapsed") or "Ready-made"
st.session_state["_sim_mode"] = mode
own = mode == "Build your own"
low = max(first, READY_FROM)
if own:                                                                # as far back as the oldest chosen stock
    t0 = K.get_txns()
    chosen = t0["ticker"].unique() if st.session_state.get("sim_mine", st.session_state.get("_sim_mine")) and t0 is not None else st.session_state.get("sim_stocks", st.session_state.get("_sim_stocks", ["AAPL"]))
    chosen = tuple(t for t in chosen if t in px.close.columns)
    low = long_prices(chosen).close.index[0] if chosen else first
keep("sim_amount", 10_000)
keep("sim_from", max(low, last - pd.DateOffset(years=3)).date())
keep("sim_to", last.date())
for n in ("sim_from", "sim_to"):                                       # a saved date can fall outside the limits after a mode switch
    st.session_state[n] = min(max(st.session_state[n], low.date()), last.date())
c = st.container(key="sim_setup").columns([2, 1, 1, 1])
pick = c[0].container()
amount = c[1].number_input("Money \\$", min_value=100, max_value=1_000_000_000, step=1_000, key="sim_amount", help="The pretend money you start with.")
start = c[2].date_input("From", min_value=low.date(), max_value=last.date(), key="sim_from", format="MM/DD/YYYY", help="The day your pretend investment starts.")
end = c[3].date_input("To", min_value=low.date(), max_value=last.date(), key="sim_to", format="MM/DD/YYYY", help="The day you stop and count your money.")
remember("sim_amount", "sim_from", "sim_to")

if own:
    extra = X.info()
    fund = lambda t: bool(extra.get(t, {}).get("fund"))
    listed = [t for t in px.close.columns if px.close[t].notna().any()]
    us = us_list()
    top = [t for t in dict.fromkeys(X.FUNDS + [t for t in listed if fund(t)]) if t in listed]
    rest = us["ticker"].tolist()                                       # prices are fetched when one is picked
    options = list(dict.fromkeys(top + listed + rest))
    sym = dict(zip(us["ticker"], us["name"])) | K.meta().set_index("ticker")["name"].to_dict() | {t: i["name"] for t, i in extra.items() if i.get("name")}
    label = lambda t: f"{S.short(t)} · {sym.get(t, '')}" if sym.get(t) else S.short(t)
    keep("sim_stocks", ["AAPL"] if "AAPL" in listed else listed[:1])
    st.session_state["sim_stocks"] = [t for t in st.session_state["sim_stocks"] if t in options]
    txns, weights = K.get_txns(), {}
    have = txns is not None and not txns.empty
    keep("sim_mine", False)
    with pick:
        mine = st.checkbox("Use my portfolio", key="sim_mine") if have else False
        if mine:
            pos = P.positions(txns).set_index("ticker")
            pos = pos[pos["qty"] > 0]
            fetch(pos.index)
            missing = [t for t in pos.index if t not in listed]
            val = (pos["qty"] * px.close.reindex(columns=pos.index).ffill().iloc[-1]).dropna().sort_values(ascending=False)
            weights = val.head(S.MAX_STOCKS).to_dict()
            tickers = list(weights)
            if missing:
                st.caption(f"No price data: {', '.join(S.short(t) for t in missing[:5])}.")
            if len(val) > S.MAX_STOCKS:
                st.caption(f"Using your {S.MAX_STOCKS} largest holdings.")
            if tickers:
                st.caption("Money split like your portfolio: " + ", ".join(f"{S.short(t)} {v / sum(weights.values()):.0%}" for t, v in weights.items()))
        else:
            tickers = st.multiselect("Stocks or funds", options, key="sim_stocks", format_func=label, max_selections=S.MAX_STOCKS, help="Up to 10, from every company and fund on the US exchanges. Type a name to find it. The money is split equally between them.")
            remember("sim_stocks")
            fetch(tickers)
            gone = [t for t in tickers if t not in listed]
            tickers = [t for t in tickers if t in listed]
            if gone:
                st.caption(f"No price data: {', '.join(S.short(t) for t in gone)}.")
        cut = [f"{S.short(t)} {pd.Timestamp(extra[t]['from']):%d %b %Y}" for t in tickers if extra.get(t, {}).get("from")]
        if cut:
            st.caption(f"⚠ Older prices look wrong and are left out. Used from: {', '.join(cut)}.")
    if have:
        remember("sim_mine")

    # ---- rules
    K.section("Your rules", anchor=None)
    e = st.container(key="sim_examples").columns(4)
    for col, (name, ex) in zip(e, EXAMPLES.items()):
        col.button(name, key=f"ex_{name}", on_click=set_plan, args=(ex["rules"], ex["start"]), width="stretch")
    keep("sim_start", 60)
    keep("sim_re", "fall")
    keep("sim_rv", 5)
    c = st.columns([1.2, 1.6, 1.2])
    start_pct = c[0].number_input("Buy at the start, % of money", 1, 100, step=5, key="sim_start", help="How much of the money to invest on day one. Keep some back if your rules buy more later.")
    re_ = c[1].selectbox("After everything is sold", list(REENTRY), format_func=REENTRY.get, key="sim_re", help="What to do once your rules have sold everything.")
    rv = c[2].number_input({"fall": "Falls by %", "days": "Days to wait"}.get(re_, "–"), 1, 99 if re_ == "fall" else 1000, key="sim_rv", disabled=re_ == "stay") if re_ != "stay" else st.session_state["sim_rv"]
    remember("sim_start", "sim_re")
    st.session_state["_sim_rv"] = int(rv)
    box = st.container(key="sim_rules_box")
    for i, r in enumerate(st.session_state["sim_rules"]):
        k, hide = r["id"], "visible" if i == 0 else "collapsed"
        c = box.columns([1, 1, 1.7, 1, .5], vertical_alignment="bottom")
        r["side"] = c[0].selectbox("Action", ["sell", "buy"], ["sell", "buy"].index(r["side"]), format_func=str.title, key=f"a{k}", label_visibility=hide)
        r["pct"] = c[1].number_input("How much %", 1, 100, int(r["pct"]), step=5, key=f"p{k}", label_visibility=hide, help="Selling: % of the shares you hold. Buying: % of the money you started with.")
        r["trigger"] = c[2].selectbox("When", list(S.TRIGGERS), list(S.TRIGGERS).index(r["trigger"]), format_func=S.TRIGGERS.get, key=f"t{k}", label_visibility=hide, help="What has to happen before this rule runs. Checked at the end of each day.")
        top = {"loss": 99, "fall": 99, "days": 3650}.get(r["trigger"], 1000)
        r["value"] = c[3].number_input("Level (% or days)", 1.0, float(top), min(float(r["value"]), float(top)), step=1.0, format="%g", key=f"v{k}{top}", label_visibility=hide)
        c[4].button("✕", key=f"x{k}", on_click=drop, args=(k,), help="Remove this rule", width="stretch")
    c = st.columns([1, 1, 2])
    c[0].button("+ Add rule", on_click=lambda: st.session_state["sim_rules"].append(new()), disabled=len(st.session_state["sim_rules"]) >= S.MAX_RULES, width="stretch")
    rules = [S.Rule(r["side"], float(r["pct"]), r["trigger"], float(r["value"])) for r in st.session_state["sim_rules"]]
    with c[1].popover("Save / load", width="stretch"):
        saved, damaged = S.load_saved()
        if damaged:
            st.caption("Your saved file could not be read. Saving starts a new one and keeps the old copy.")
        name = S.clean_name(st.text_input("Name", max_chars=40, key="sim_name"))
        if st.button("Save", disabled=not name, width="stretch"):
            saved[name] = {"rules": [vars(r) for r in rules], "start_pct": start_pct, "reentry": re_, "reentry_value": int(rv)}
            S.write_saved(saved)
            st.toast(f"Saved {name}")
        if saved:
            s = st.selectbox("Saved", list(saved), key="sim_saved")
            v = saved[s]
            a, b = st.columns(2)
            a.button("Load", on_click=set_plan, args=([(r["side"], r["pct"], r["trigger"], r["value"]) for r in v["rules"]], v["start_pct"], v["reentry"], v["reentry_value"]), width="stretch")
            if b.button("Delete", width="stretch"):
                saved.pop(s)
                S.write_saved(saved)
                st.rerun()
    for w in S.check_rules(rules, start_pct):
        st.caption(f"⚠ {w}")
else:
    keys = list(LT.STRATS)
    keep("sim_ready", "momentum")
    key = pick.selectbox("Strategy", keys, format_func=lambda k: LT.STRATS[k]["name"], key="sim_ready", help="A well-known way of choosing stocks. The line below says what it does.")
    remember("sim_ready")
    pick.caption(SM.PLAIN.get(key, LT.STRATS[key]["rule"]))

# ------------------------------------------------------------------ run
if start >= end:
    st.warning("The start date must be before the end date.")
    st.stop()
if own and not tickers:
    st.info("Pick at least one stock.")
    st.stop()
try:
    if own:
        tk, wt = tuple(tickers), tuple(weights.get(t, 1.0) for t in tickers)
        rl = tuple((r.side, r.pct, r.trigger, r.value) for r in rules)
        res = run_own(tk, wt, float(amount), start, end, rl, float(start_pct), re_, float(rv), asof)
        hold = run_own(tk, wt, float(amount), start, end, (), 100.0, "stay", 10.0, asof).equity
    else:
        res, hold = run_ready(key, float(amount), start, end, asof), None
except ValueError as err:
    st.warning(str(err))
    st.stop()

eq, tr = res.equity, res.trades
spy = long_prices(("SPY",)).close["SPY"] if own and "SPY" in px.close.columns else K.market()["SPY"]
if spy.first_valid_index() > eq.index[0] + pd.Timedelta(days=5):
    spy = None                                                         # it did not exist yet
else:
    spy = spy.reindex(eq.index).ffill().bfill()
    spy = spy / spy.iloc[0] * amount
sells = tr[tr["side"] == "SELL"]

# ------------------------------------------------------------------ result
st.markdown(T.hero(amount, res.final), unsafe_allow_html=True)
items = [("Profit booked", T.rs(res.booked, True), T.tone(round(res.booked))), ("Profit on paper", T.rs(res.paper, True), T.tone(round(res.paper))), ("Charges paid", T.rs(res.charges), None),
         ("Worst fall", f"{res.worst_fall * 100:.0f}%", None)]
if hold is not None:
    items.append(("Just holding", T.rs(hold.iloc[-1]), None))
items += [("SPY", T.rs(spy.iloc[-1]) if spy is not None else "from 1993", None), ("Buys / sells", f"{len(tr) - len(sells):,} / {len(sells):,}", None)]
st.markdown(T.facts(items), unsafe_allow_html=True)
if not own:
    if res.idle > .2:
        rows = targets(key).loc[:pd.Timestamp(end)]
        rows = rows[rows.sum(axis=1) > 0]
        need = S.suggested_amount(px, rows.iloc[-1], end) if len(rows) else None
        st.warning(K.md(f"{res.idle:.0%} of the money sat idle: too small for whole shares of every stock." + (f" About {T.rs(need)} works better." if need and need > amount else "")))
    if pd.Timestamp(start) < LT.SPLIT:
        st.caption("Before 2022 this looks better than it should: the strategy's settings were chosen on those years.")
for n in res.notes:
    st.caption(f"⚠ {n}")
if res.pending:
    st.caption(f"Waiting for the next trading day: {', '.join(res.pending[:5])}{'…' if len(res.pending) > 5 else ''}")
if tr.empty:
    st.info("Nothing was bought in this period.")
    st.stop()

# ------------------------------------------------------------------ charts
K.section("Replay", anchor=None)
order = tr.groupby("ticker")["value"].sum().sort_values(ascending=False).index.tolist()
show = st.selectbox("Stock", order, format_func=S.short, key="sim_show") if len(order) > 1 else order[0]
line = (long_prices(tk) if own else px).close[show].reindex(eq.index).ffill()
st.plotly_chart(T.replay(line.dropna(), tr[tr["ticker"] == show], eq.loc[line.first_valid_index():], amount), width="stretch", theme=None, config=T.CFG, key="replay")

K.section("Your money", anchor=None)
st.plotly_chart(T.money(eq, hold, spy, amount), width="stretch", theme=None, config=T.CFG, key="money")

if len(order) > 1:
    K.section("Profit by stock", anchor=None)
    by = sells.groupby("ticker")["pnl"].sum().add(res.holdings.set_index("ticker")["paper"], fill_value=0).sort_values()
    if len(by) > 20:
        by = pd.concat([by.head(10), by.tail(10)])
        st.caption("10 worst and 10 best.")
    st.plotly_chart(T.bars([S.short(t) for t in by.index], by.values, [f"{S.short(t)} {T.rs(v, True)}" for t, v in by.items()], h=max(180, 27 * len(by) + 60), prefix="$", horizontal=True), width="stretch", theme=None, config=T.CFG, key="bystock")
elif len(sells):
    K.section("Profit per sale", anchor=None)
    st.plotly_chart(T.bars([f"{i + 1}. {d:%d %b %y}" for i, d in enumerate(sells["date"])], sells["pnl"].values, [f"{r.date:%d %b %Y}<br>Sold {r.qty:,} at ${r.price:,.2f}<br>{T.rs(r.pnl, True)}" for r in sells.itertuples()], prefix="$"),
                    width="stretch", theme=None, config=T.CFG, key="persale")

if own:
    lk = luck(tk, wt, float(amount), rl, float(start_pct), re_, float(rv), asof)
    if len(lk) >= 12:
        K.section("Was it luck?", anchor=None)
        st.caption(f"Same plan, one year, started in each of {len(lk)} months: made money {int((lk['ret'] > 0).sum())} times, beat just holding {int((lk['ret'] > lk['hold']).sum())} times.")
        st.plotly_chart(T.bars(lk["start"], lk["ret"] * 100, [f"Started {a:%b %Y}<br>{b * 100:+.1f}%<br>Just holding {h * 100:+.1f}%" for a, b, h in lk.itertuples(index=False)], suffix="%"), width="stretch", theme=None, config=T.CFG, key="luck")

# ------------------------------------------------------------------ trades
K.section("Every trade", anchor=None)
MAX_ROWS = 500
st.markdown(T.trade_table(tr.head(MAX_ROWS)), unsafe_allow_html=True)
if len(tr) > MAX_ROWS:
    st.caption(f"First {MAX_ROWS} of {len(tr):,}. The download has all of them.")
out = tr.assign(ticker=tr["ticker"].map(S.short), cash=res.cash.reindex(tr["date"]).values)
out = out.rename(columns={"signal": "decided_on", "ticker": "stock", "pnl": "profit_loss", "avg": "average_price", "shares": "shares_left", "cash": "cash_end_of_day"}).round(2).assign(note="Simulated, not a real trade")
st.download_button("Download trades", P.csv_safe(out).to_csv(index=False), "simulation.csv", "text/csv")
st.caption("Decided at the day's close, filled at the next open, about 0.10% cost per trade, before tax. Prices are adjusted for splits and dividends, so old prices and quantities differ from what you would have seen. Past results, not advice.")
