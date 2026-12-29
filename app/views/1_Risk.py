import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import sim_theme as T
from upa import forecast as F
from upa import history as HI
from upa import risk as R

K.setup("Risk")
K.header("Risk")
txns, val = K.with_history(*K.current_portfolio())
cl, mk = K.close(), K.market()
total = val["value"].sum()
has_dates = txns["date"].notna().any()
mode = st.radio("Based on", ["Current weights (3y)", "Actual history"], horizontal=True, help="Current weights: today's mix, as if you had held it for 3 years. Actual history: what you really held since you bought.") if has_dates else "Current weights (3y)"
r = K.returns_for(val, txns, "Actual history" if mode == "Actual history" else "")
bench = mk["SPY"].pct_change().reindex(r.index)
s = R.summary(r, bench)
bn = bench.dropna()
sb = R.summary(bn, bn)

K.headline("A bad day, about 1 in every 20", f"-{T.rs(s['var95'] * total)}", f"or worse. On those days you lose {T.rs(s['cvar95'] * total)} on average.")
K.facts([("Yearly swings", f"{K.pct(s['vol_ann'], 0)} · SPY {K.pct(sb['vol_ann'], 0)}", None, "How much the value moves around in a year (volatility). Lower is calmer."),
         ("If SPY moves 1%", f"you move {s['beta']:.1f}%", None, "Beta. Above 1 means your stocks exaggerate the market."),
         ("Worst fall", f"{K.pct(s['max_dd'], 0)} · SPY {K.pct(sb['max_dd'], 0)}", None, "Largest drop from a high point in this period."),
         ("Reward for risk", f"{s['sharpe']:.2f} · SPY {sb['sharpe']:.2f}", None, "Sharpe: return above cash per unit of risk. Above 1 is good.")])

w = val.set_index("ticker")["weight"]
betas = K.betas(w.index)
rows = [(f"SPY {x * 100:+.0f}%", F.stress(w, betas, x), "") for x in (0.10, -0.10, -0.20)]
old = HI.extend({"close": cl[list(w.index)]})["close"]                  # with prices from before 2016
for label, a, b in [("Tariff shock, 2025", "2025-04-02", "2025-04-08"), ("2022 sell-off", "2022-01-03", "2022-10-12"), ("COVID, 2020", "2020-02-19", "2020-03-23"), ("2008 crisis", "2007-10-09", "2009-03-09")]:
    then = old.loc[a:b].dropna(axis=1)
    n = then.shape[1] if len(then) > 1 else 0
    if n:
        rows.append((label, F.historical_replay(w[then.columns], then, a, b), "" if n == len(w) else f"<br>{n} of {len(w)} stocks had prices then"))
rows = rows[::-1]
K.show(T.bars([r_[0] for r_ in rows], [r_[1] * total for r_ in rows], [f"{a}<br>{T.rs(b * total, True)} ({b * 100:+.0f}%){c}" for a, b, c in rows], h=330, prefix="$", horizontal=True,
              text=[f"{T.rs(b * total, True)}" for _, b, _ in rows], room=.55).update_xaxes(showticklabels=False, showgrid=False), "What if it happened again", key="stress")

l, rt = st.columns(2)
with l:
    dd, dn = R.drawdown(r) * 100, R.drawdown(bn) * 100
    fig = T.lines({"You": dd, "SPY": dn}, 300, suffix="%")
    fig.data[-1].update(fill="tozeroy", fillcolor=K.LOSS_RGBA, line=dict(color=K.RED, width=1.6))
    K.show(fig, "How far below the high", key="dd")
with rt:
    K.show(T.outcomes(r * 100, 0, 300, suffix="%", bins=40, noun="days", mark=(-s["var95"] * 100, "bad day")), "Good days and bad days", key="days")

rets = cl[w.index].pct_change(fill_method=None).tail(756)
if len(w) > 1:
    rc = R.risk_contributions(w, rets.fillna(0).cov() * 252)
    d = pd.DataFrame({"w": w * 100, "rc": rc * 100}).sort_values("rc").tail(15)
    top = d["rc"].idxmax()
    sw = val.groupby("sector")["weight"].sum()
    K.section("Too much in one place?")
    K.facts([("Biggest risk", f"{top} · {d['rc'].max():.0f}% of it", None, "This stock's share of the portfolio's total ups and downs."),
             ("Behaves like", f"{1 / R.herfindahl(w):.1f} equal stocks", None, f"You hold {len(w)}, but uneven sizes make it act like fewer."),
             ("Biggest sector", f"{K.short_sector(sw.idxmax())} {sw.max() * 100:.0f}%", None)])
    corr = rets[w.sort_values(ascending=False).index[:15]].corr()
    l, rt = st.columns(2) if len(corr) > 2 else (st.container(), None)
    with l:
        K.show(T.dumbbell(list(d.index), d["w"], d["rc"], "Share of money", "Share of risk"), "Money vs risk", key="rc")
    if rt:
        with rt:
            fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=0, zmax=1, colorscale=[[0, "#0A0A0A"], [1, "#E0E0E0"]], showscale=False, xgap=2, ygap=2,
                                       texttemplate="%{z:.1f}" if len(corr) <= 12 else None, hovertemplate="%{x} and %{y}: %{z:.2f}<extra></extra>"))
            fig = K.style_fig(fig, max(300, 36 * len(corr) + 90), False).update_layout(hovermode="closest").update_yaxes(autorange="reversed")
            K.show(fig, "Do they move together?", key="corr")
st.caption("Estimates from past data, not advice. You can lose more than shown here.")
