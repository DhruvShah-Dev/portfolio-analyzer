import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import sim_theme as T
from upa import forecast as F
from upa import optimize as O
from upa import portfolio as P
from upa import risk as R
from upa.costs import trade_cost

MIN_DAYS = 400                                       # shorter price history says too little about how a stock moves
MIN_TRADE = 50
GOALS = {"return": "Best return for the risk", "calm": "Calmest ride", "balanced": "Balanced risk"}
STEPS = {0.25: "Small", 0.5: "Half way", 1.0: "Full"}
PLACES = {"stocks": "Good stocks, mine first", "fund": "S&P 500 fund", "cash": "Keep as cash"}
FUND = "VOO"
short = lambda t: t
nos = lambda q: f"{K.shares(q)} share{'s' if q != 1 else ''}"

K.setup("Optimize")
K.header("Optimize")
txns, val = K.current_portfolio()
if val.empty:
    st.info("You hold no shares right now.")
    st.stop()
cl, sig = K.close(), K.signals_df()
rets_all = cl.pct_change(fill_method=None).tail(756)
enough = rets_all.notna().sum() >= MIN_DAYS
ideas = [t for t in sig.index[(sig["signal"] == "BUY") & sig["sp500"]] if enough.get(t, False) and t not in set(val["ticker"])] if len(sig) else []

held_ok = val.loc[val["ltp"] > 0].sort_values("symbol")["ticker"].tolist()

# ------------------------------------------------------------------ 1. choices
st.markdown("See what to sell, buy and keep to spread your money better.")
c = st.columns([3, 2])
goal = c[0].segmented_control("What matters most to you?", list(GOALS), default="return", format_func=GOALS.get, key="opt_goal",
                              help="**Best return for the risk:** the most expected gain for the ups and downs you accept.  \n**Calmest ride:** the smallest ups and downs.  \n"
                                   "**Balanced risk:** every stock adds a similar share of the ups and downs.") or "return"
step = c[1].segmented_control("How big a change?", list(STEPS), default=0.5, format_func=STEPS.get, key="opt_step",
                              help="**Full** goes all the way to the suggested mix. **Half way** sells half as much, **Small** a quarter. Smaller steps mean fewer sales, and less to regret.") or 0.5
c = st.columns([2, 3, 3], vertical_alignment="bottom")
keep = K.toggle(c[0], "Keep my winners", True, key="opt_keep", help="On: a stock you are ahead on is not sold, unless it is marked SELL. Off: any stock may be sold.")
gone = c[1].multiselect("Also sell", held_ok, format_func=short, key="opt_out", placeholder="None", help="Tick any stock you want to be rid of. All of it is sold, whatever 'How big a change' says.")
place = c[2].selectbox("Put the money in", list(PLACES), format_func=PLACES.get, key="opt_place",
                       help="**Good stocks, mine first:** your own stocks marked BUY, up to your limit, then new BUY stocks.  \n**S&P 500 fund:** VOO, one fund holding 500 of the biggest US companies. The limit for one stock does not apply to it.  \n**Keep as cash:** only sell.")
if place != "stocks":
    ideas = []
if place == "fund" and FUND in gone:                 # selling and buying the same fund would only cost charges
    gone = [t for t in gone if t != FUND]
c = st.columns(3 if len(sig) else 2)                 # no Screener yet: no new stocks to choose
max_w = c[0].slider("Most money in one stock", 5, 50, 20, format="%d%%", key="opt_max",
                    help="No stock may take more than this share of your money. Lower = safer if one company does badly, but you need more stocks.") / 100
n_new = c[1].slider("New stocks to add", 0, 10, 3, key="opt_new", disabled=not ideas,
                    help="How many new stocks it may bring in. They come from the top of the Screener's BUY list. 0 = only use the stocks you own."
                    if ideas else "Not available: the Screener has no BUY stocks right now." if place == "stocks" else "Only used when the money goes into good stocks.") if len(sig) else 0
cash = float(c[-1].number_input("Extra money to invest \\$", min_value=0, max_value=1_000_000_000, value=0, step=1_000, key="opt_cash", help="New money you want to put in. With this, it can buy more and sell less."))
with st.expander("More options"):
    source = st.radio("Expected gains based on", ["Our model", "Past prices"], horizontal=True, key="opt_view",
                      help="**Our model:** its careful 3-month outlook for each stock.  \n**Past prices:** how each stock did over the last 3 years. Past winners often don't repeat.") if len(sig) else "Past prices"

# ------------------------------------------------------------------ the numbers
held = val.set_index("ticker")
new = ideas[:n_new]
ask = list(dict.fromkeys(list(held.index) + new + ([FUND] if place == "fund" else [])))
px = K.quotes(tuple(ask)).reindex(ask)
px.update(held["ltp"].dropna())                      # same prices as the other pages
no_price = [t for t in held.index if not px[t] > 0]
no_view = [t for t in held.index if t not in no_price + gone and t != (FUND if place == "fund" else "") and not held.at[t, "in_model"]]          # funds and small companies: counted, never traded
too_new = [t for t in held.index if t not in no_price + no_view + gone and t != (FUND if place == "fund" else "") and not enough.get(t, False)]
new = [t for t in new if px[t] > 0]
alone = no_price + too_new + no_view
fund = [FUND] if place == "fund" and px[FUND] > 0 else []
use = [t for t in held.index if t not in alone + gone + fund] + new
value = (held["qty"] * px.reindex(held.index)).fillna(0)
total = float(value.sum()) + cash
if not use + gone + fund or total <= 0:
    st.info("Your stocks are too new, not in the S&P 500, or have no price today, so there is nothing to compare yet. Add new stocks above to get ideas.")
    st.stop()

every = use + gone + fund
cur = (value / total).reindex(every).fillna(0)
marked = pd.Series([t in held.index and len(sig) > 0 and sig["signal"].get(t) == "SELL" for t in every], index=every)
winner = pd.Series([keep and t in use and t in held.index and held.at[t, "pnl_pct"] > 0 and not marked[t] for t in every], index=every)
limits = pd.Series(np.where(marked, 0, np.where(winner, np.maximum(cur, max_w), max_w)), index=every)        # marked SELL: on its way out
limits[gone] = 0
limits[fund] = 1
invest = max(0.0, 1 - float(value.reindex(alone + fund).sum()) / total)
stocks = pd.DataFrame({"qty": held["qty"].reindex(every).fillna(0), "price": px.reindex(every), "avg": held["avg_price"].reindex(every)})
exits = {t: 10 for t in use if marked[t]} | {t: 0 for t in gone}                                              # too small to sell in parts: sell all
target = cur.copy()
target[gone] = 0
mu = cov = None
if use:
    mu, cov = O.estimate(rets_all[use].dropna(how="all"), mu_override=F.model_mu(sig.reindex(use)) if source == "Our model" else None)
    target[use] = O.target_weights(goal, mu, cov, limits[use], invest, floors=cur[use].where(winner[use], 0))
want = np.minimum(cur, cur + (target - cur) * step)                                                            # the sales
want[gone] = 0
sales, money = O.action_plan(stocks, want, total, cash, limits, MIN_TRADE, exits)
money /= 1 + trade_cost(1.0, "BUY")
if place == "stocks" and use:
    mine = [t for t in sig.index if t in use and t in held.index and sig["signal"][t] == "BUY"] if len(sig) else []       # best first
    worth = cur[use] * total
    want[use] += O.spend(money, worth, target[use] * total, limits[use] * total, mine, new, px[use], MIN_TRADE) / total
elif fund:
    want[fund] += money / total
plan, left = O.action_plan(stocks, want, total, cash, limits, MIN_TRADE, exits)
sell, buy, hold, skip = (plan[plan["action"] == a] for a in ("SELL", "BUY", "HOLD", "SKIP"))
sell, buy = sell.sort_values("value", ascending=False), buy.sort_values("value", ascending=False)

# ------------------------------------------------------------------ 2. the answer
n_hold = len(hold) + len(alone)
if sell.empty and buy.empty:
    K.headline("What the model suggests, not advice", "Nothing", "Your stocks are ahead, so they are kept." if winner.any() and winner.sum() == int((cur > 0).sum()) else "Your mix is already close to this goal.", "up")
else:
    K.headline("What the model suggests, not advice", " · ".join(f"{w}\u00a0{n}" for w, n in (("Sell", len(sell)), ("Buy", len(buy)), ("Hold", n_hold)) if n), f"{STEPS[step]} towards: {GOALS[goal].lower()}" if step < 1 else GOALS[goal])
    locked = float(sell["locked"].sum())
    items = [("You get from selling", T.rs(sell["value"].sum()), None), ("You spend on buying", T.rs(buy["value"].sum()), None),
             ("Charges", T.rs(plan["charges"].sum()), None, "The gap between buying and selling prices, plus small fees on sales. Already taken out of the cash left."),
             ("Cash left", T.rs(left), None, "Money not used, mostly because you can only buy whole shares.")]
    if len(sell):
        items.append(("Profit you lock in" if locked >= 0 else "Loss you lock in", T.rs(locked, True), T.tone(round(locked)), "Selling turns a gain or loss on paper into a real one. Profit is taxed at up to 37% when held a year or less, and 0 to 20% after that. A loss can lower other tax."))
    K.facts(items)
if len(sell) and buy.empty and place != "cash":
    st.caption("Too little to buy with. Try a bigger change, or add money.")
if len(sig) and K.timing_note():
    st.caption(K.timing_note())
if left / total > .05 and not (len(sell) and buy.empty) and place == "stocks":
    st.warning(f"{left / total:.0%} of your money would sit as cash. Add new stocks or raise the limit.")

# ------------------------------------------------------------------ 3. what to do, stock by stock
rank = lambda t: f"top {max(1, round((1 - sig.at[t, 'rank_score']) * 100))}%"
if len(sell):
    rows = []
    for t, r in sell.iterrows():
        why = ("You chose to sell it." if t in gone else "Marked SELL: " + (K.main_reason(t, "SELL") or "weak outlook") + "." if marked[t] else
               f"{cur[t]:.0%} of your money is in it. Your limit is {max_w:.0%}." if cur[t] > max_w + .005 else "Other stocks suit your goal better.")
        rows.append((short(t), f"Sell {nos(-r.trade)}", "down", [("Price", f"${r.price:,.2f}", None), ("You get", T.rs(r.value), None), ("Shares left", K.shares(r.qty_after), None),
                     ("Profit" if r.locked >= 0 else "Loss", T.rs(r.locked, True), T.tone(round(r.locked)))], why))
    K.section("▼ Sell", "Do these first: the money pays for the buys. Prices are the latest we have, so check the live price before you order.")
    st.markdown(T.actions(rows), unsafe_allow_html=True)
if len(buy):
    rows = []
    for t, r in buy.iterrows():
        top = sig["entry_high"].get(t, np.nan) if "entry_high" in sig else np.nan
        is_buy = len(sig) > 0 and sig["signal"].get(t) == "BUY"
        why = "500 big companies in one fund." if t in fund else K.weak_note(t) + f"New for you. {rank(t).capitalize()} in the Screener." if t in new else K.weak_note(t) + (f"You own it. {rank(t).capitalize()} in the Screener." if is_buy else "You own it, and more of it suits your goal.")
        rows.append((short(t), f"Buy {nos(r.trade)}", "up", [("Price", f"${r.price:,.2f}", None), ("You pay", T.rs(r.value), None), ("You will own", K.shares(r.qty_after), None),
                     ("Don't pay above", f"${top:,.2f}" if is_buy and top == top else "–", None)], why))
    K.section("▲ Buy", "'Don't pay above' is the highest sensible price. If it already costs more, wait instead of chasing it.")
    st.markdown(T.actions(rows), unsafe_allow_html=True)
if n_hold:
    rows = []
    for t in list(hold.sort_values("price").index) + too_new + no_view + no_price:
        small = t in hold.index and hold.at[t, "note"] != ""
        why = ("No price today, so it was left alone." if t in no_price else "Too new to judge: it needs about 2 years of prices." if t in too_new else
               ("A fund" if held.at[t, "sector"] == "Funds" else "Not in the S&P 500") + ", so the model has no view on it." if t in no_view else
               "Marked SELL, but too small to be worth the charges." if marked[t] else
               ("You are ahead on it, so it is kept" + (f", though it is over your {max_w:.0%} limit." if cur[t] > max_w + .005 else ".")) if winner[t] else "The change is too small to be worth the charges." if small else "Already about the right size.")
        q, p, pl = held.at[t, "qty"], px[t], held.at[t, "pnl_pct"]
        rows.append((short(t), f"Keep {nos(q)}", None, [("Price", f"${p:,.2f}" if p > 0 else "–", None), ("Worth", T.rs(value[t]) if p > 0 else "–", None), ("Share of money", f"{value[t] / total:.0%}", None),
                     ("Profit so far" if not pl < 0 else "Loss so far", f"{pl * 100:+.1f}%" if pl == pl else "–", T.tone(pl))], why))
    K.section("● Hold", "Do nothing with these for now.")
    st.markdown(T.actions(rows), unsafe_allow_html=True)
if len(skip):
    st.caption("Not bought, because one share costs more than its part of the money or the amount is too small: " + ", ".join(short(t) for t in skip.index) + ".")
if len(sell) + len(buy):
    out = pd.concat([sell, buy, hold]).reset_index(names="stock")
    out = out.assign(stock=out["stock"].map(short), shares=out["trade"].abs())[["action", "stock", "shares", "price", "value", "charges", "qty_after"]].rename(columns={"qty_after": "shares_after"}).round(2).assign(note="Model output, not investment advice")
    st.download_button("Download this list", P.csv_safe(out).to_csv(index=False), "what_to_do.csv", "text/csv")

# ------------------------------------------------------------------ 4. is it better?
after = pd.concat([plan["qty_after"] * plan["price"], value.reindex(alone)]) / total
now = pd.concat([cur, (value / total).reindex(alone)])
judged = [t for t in after.index if t in rets_all and rets_all[t].notna().sum() > 60]         # needs some history to simulate


@st.cache_data(ttl=600, show_spinner=False)
def a_year(names: tuple, w_now: tuple, w_after: tuple, _asof: str) -> tuple:
    r = K.close()[list(names)].pct_change(fill_method=None).tail(756)
    m, v = F.model_view(K.signals_df().reindex(list(names)), r) if len(K.signals_df()) else (None, None)
    return tuple(np.quantile(F.simulate(pd.Series(w, index=list(names)), r, horizon=252, n=3000, mu_ann=m, vol_ann=v)[:, -1], [.05, .5, .95]) for w in (w_now, w_after))


if len(sell) + len(buy) and judged:
    st.divider()
    beta = K.betas(judged)
    bad = lambda w: R.var_cvar((rets_all[judged].fillna(0) * w.reindex(judged)).sum(axis=1), .95)[0] * total
    crash = lambda w: F.stress(w.reindex(judged), beta, -.20) * total
    year = a_year(tuple(judged), tuple(now.reindex(judged).round(6)), tuple(after.reindex(judged).round(6)), str(cl.index[-1].date()))
    b0, b1 = bad(now), bad(after)
    K.headline("A bad day, now → after", f"-{T.rs(b0)} → -{T.rs(b1)}", "Calmer than today" if b1 < b0 * .97 else "Bumpier than today" if b1 > b0 * 1.03 else "About the same as today", "up" if b1 < b0 * .97 else "down" if b1 > b0 * 1.03 else None,
               "The loss you should expect to reach or pass about 1 day in every 20. Smaller is calmer.")
    seen = [t for t in every if t in judged]
    m_, _ = O.estimate(rets_all[seen].dropna(how="all"), mu_override=F.model_mu(sig.reindex(seen)) if source == "Our model" else None) if seen else (pd.Series(dtype=float), None)
    gain = lambda w: float(w.reindex(seen).fillna(0) @ m_)
    big0, big1 = now.max(), after.max()
    K.facts([("Expected gain a year", f"{gain(now) * 100:.0f}% → {gain(after) * 100:.0f}%", None, "A careful estimate, and often wrong. Money left as cash counts as earning nothing."),
             ("If SPY falls 20%", f"{T.rs(crash(now))} → {T.rs(crash(after))}", None, "What you might lose, judging by how strongly each stock follows the market."),
             ("Biggest stock", f"{big0:.0%} → {big1:.0%}", None, "The share of your money in your biggest stock. The less that sits in one company, the less one piece of bad news can hurt."),
             ("Number of stocks", f"{int((now > 0).sum())} → {int((after > 0).sum())}", None)])
    l, r = st.columns(2)
    with l:
        d = pd.DataFrame({"now": now * total, "after": after * total})
        d.index = [short(t) for t in d.index]
        d = d[(d > 1).any(axis=1)].sort_values("after")
        if len(d) > 15:
            rest = d.iloc[:-14].sum().to_frame("Others").T
            d = pd.concat([rest, d.iloc[-14:]])
        d = pd.concat([pd.DataFrame({"now": [cash], "after": [left]}, index=["Cash"]), d])
        fig = go.Figure()
        for k, nm, col in (("after", "After", K.MAIN), ("now", "Now", K.FAINT)):
            fig.add_bar(y=d.index, x=d[k], name=nm, orientation="h", marker=dict(color=col, line_width=0), customdata=[T.rs(v) for v in d[k]], hovertemplate=f"%{{y}}, {nm.lower()}: %{{customdata}}<extra></extra>")
        K.style_fig(fig, 46 * len(d) + 90).update_layout(barmode="group", bargap=.3, bargroupgap=.08, hovermode="closest", legend=dict(y=1.02, yanchor="bottom", traceorder="reversed"))
        fig.update_xaxes(**T._dollar_axis(0, float(d.max().max())))
        fig.update_yaxes(tickfont=dict(color=K.TEXT), gridcolor=K.BG)
        K.show(fig, "Where your money goes", key="opt_money")
    with r:
        q = np.array(year)[::-1] * total                                            # after at the bottom, now on top
        txt = lambda v: T.rs(v, True)
        fig = T.ranges(["After", "Now"], q[:, 0], q[:, 1], q[:, 2], [f"{n}<br>Bad case {txt(a)}<br>Middle {txt(b)}<br>Good case {txt(c_)}" for n, (a, b, c_) in zip(("After", "Now"), q)], suffix="", h=270)
        for n, (a, b, c_) in zip(("After", "Now"), q):
            for x, anchor in ((a, "left"), (c_, "right")):                               # above the bar's ends, so they fit on a phone
                fig.add_annotation(x=x, y=n, text=txt(x), showarrow=False, xanchor=anchor, yshift=43, font=dict(color=K.TEXT, size=12))
        span = q.max() - q.min()
        fig.update_xaxes(range=[q.min() - span * .04, q.max() + span * .04], showticklabels=False)
        K.show(fig, "Gain or loss in a year", key="opt_year")

    if use and not gone and not fund:                    # the map only fits when both mixes use the same stocks
        with st.expander("More detail: risk and return"):
            fr = O.frontier(mu, cov, max_w) if len(use) > 1 else pd.DataFrame()
            pt = lambda w: (float(np.sqrt(w @ cov @ w)) * 100, float(w @ mu) * 100)
            fig = go.Figure()
            if len(fr) > 1:
                fig.add_scatter(x=fr["vol"] * 100, y=fr["ret"] * 100, mode="lines", name="Best possible", line=dict(color=K.REF, width=1.6), hovertemplate="Ups and downs %{x:.0f}%, return %{y:.1f}%<extra>Best possible</extra>")
            fig.add_scatter(x=np.sqrt(np.diag(cov)) * 100, y=mu * 100, mode="markers", name="Single stocks", marker=dict(size=7, color=K.FAINT), text=[short(t) for t in use],
                            hovertemplate="%{text}<br>Ups and downs %{x:.0f}%, return %{y:.1f}%<extra></extra>")
            for n, w, m in (("Now", now, dict(color=K.BG, line=dict(color=K.REF, width=2))), ("After", after, dict(color=K.MAIN))):
                x_, y_ = pt(w.reindex(use))
                fig.add_scatter(x=[x_], y=[y_], mode="markers+text", name=n, text=[n], textposition="top center", textfont=dict(color=K.TEXT), marker=dict(size=14, **m), showlegend=False,
                                hovertemplate=f"{n}<br>Ups and downs %{{x:.0f}}%, return %{{y:.1f}}%<extra></extra>", cliponaxis=False)
            K.style_fig(fig, 340).update_layout(hovermode="closest", legend=dict(y=1.02, yanchor="bottom"))
            fig.update_xaxes(title="ups and downs in a year", ticksuffix="%")
            fig.update_yaxes(title="expected return", ticksuffix="%")
            K.show(fig, "Risk and return", key="frontier")
st.caption("Tax on profits is not included. Prices are delayed. A suggestion from past data, not advice.")
