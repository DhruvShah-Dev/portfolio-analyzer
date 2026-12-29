import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import sim_theme as T

K.setup("Screener")
K.header("Screener")
K.require_data()
sig = K.signals_df()
if sig.empty:
    st.warning("Models not trained. Run `python scripts/train.py`.")
    st.stop()
asof = sig["asof"].iloc[0]

liq = sig[sig["liquid"]]
n_sig = liq["signal"].value_counts()
K.headline("Stocks the model would buy today", f"{n_sig.get('BUY', 0)} of {len(liq)}", f"Model as of {asof:%d %b %Y}")

has_health = not K.health().empty
c = st.columns(5 if has_health else 4, vertical_alignment="bottom")
which = c[0].multiselect("Signal", ["BUY", "HOLD", "SELL"], default=["BUY"], help="What the app suggests. BUY = strong outlook, HOLD = nothing special, SELL = weak outlook.")
sectors = c[1].multiselect("Sector", sorted(sig["sector"].dropna().unique()), help="Type of business. Leave empty to see all. 'Outside S&P 500' holds the companies picked from outside the index.")
fit = c[2].multiselect("Health", ["Strong", "Mixed", "Weak"], help="Is the company itself in good shape? From its published results. Leave empty to see all.") if has_health else []
liquid = K.toggle(c[-2], "Liquid only", True, help="Only stocks that trade at least $20 million on a usual day, so you can buy and sell easily.")
q = c[-1].text_input("Search", help="Type part of a company name or symbol.")
d = sig[sig["signal"].isin(which)]
if sectors:
    d = d[d["sector"].isin(sectors)]
if fit:
    d = d[K.health()["health"].reindex(d.index).isin(fit)]
if liquid:
    d = d[d["liquid"]]
if q:
    d = d[d["symbol"].str.contains(q, case=False) | d["name"].str.contains(q, case=False)]
d = d.sort_values("rank_score", ascending=False)

t = pd.DataFrame({
    "Stock": d["symbol"], "Name": d["name"], "Sector": d["sector"].map(K.short_sector), "Price": d["close"],
    "Signal": d["signal"].map(K.SIGNAL_LABEL), "Rank %": d["rank_score"] * 100,
    "1M median %": d["q50_21"] * 100, "3M median %": d["q50_63"] * 100,
    "3M range %": [f"{a*100:+.0f} to {b*100:+.0f}" for a, b in zip(d["q10_63"], d["q90_63"])],
    "Vol %": d["vol_pred_21"] * 100,
})
plan = "stop" in d.columns
if plan:
    t.insert(5, "Target first %", d["p_success"] * 100)
    t.insert(6, "Stop first %", d["p_dn"] * 100)
    t["Stop"], t["Target"], t["Size %"] = d["stop"], d["target"], d["size_pct"]
    t = t.drop(columns=["Name", "3M median %", "1M median %", "Vol %", "Target first %", "Stop first %"])
if has_health:
    t.insert(list(t.columns).index("Signal") + 1, "Health", K.health_label(d.index))
ev = K.table(t.style.map(lambda v: K.signal_style(v.split()[-1]) if isinstance(v, str) and v[:1] in "▲▼●" else "", subset=["Signal"]),
             hide_index=True, on_select="rerun", selection_mode="single-row", key="scr_tbl",
             column_config={"Price": st.column_config.NumberColumn(format="$%,.2f"), "Rank %": st.column_config.NumberColumn(format="%.0f", help="100 = the model's favourite stock, 0 = its least favourite."), "3M range %": st.column_config.TextColumn(help="Where the price should land in 3 months, 8 times out of 10."),
                            "1M median %": st.column_config.NumberColumn(format="%+.1f"), "3M median %": st.column_config.NumberColumn(format="%+.1f"),
                            "Health": st.column_config.TextColumn(help="Is the company itself in good shape? It does not change the signal."),
                            "Name": st.column_config.TextColumn(width="medium"), "Sector": st.column_config.TextColumn(width="medium"),
                            "Vol %": st.column_config.NumberColumn(format="%.0f"),
                            "Target first %": st.column_config.NumberColumn(format="%.0f", help="Chance the price reaches the target before the stop within a month."),
                            "Stop first %": st.column_config.NumberColumn(format="%.0f", help="Chance the stop is hit first. The rest of the time neither is hit within the month."),
                            "Stop": st.column_config.NumberColumn(format="$%,.2f", help="Get out if the price closes below this."), "Target": st.column_config.NumberColumn(format="$%,.2f", help="A sensible price to take profit."),
                            "Size %": st.column_config.NumberColumn(format="%.1f", help="Suggested share of portfolio, sized by risk.")})
st.caption("Click a row to see the stock below.")
if plan and K.timing_note():
    st.caption(K.timing_note())

opts = d["symbol"].tolist() or sig["symbol"].tolist()
rows = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
if rows and rows[0] < len(d) and st.session_state.get("_scr_row") != d["symbol"].iloc[rows[0]]:
    st.session_state["_scr_row"] = st.session_state["focus_symbol"] = d["symbol"].iloc[rows[0]]
focus = st.session_state.pop("focus_symbol", None)                            # from a row click here, or from the Portfolio page
if focus in set(sig["symbol"]):
    st.session_state["scr_pick"] = focus
kept = st.session_state.get("scr_pick")
if kept and kept not in opts:                                                  # filters changed: keep showing the chosen stock
    opts = [kept] + opts
K.section("Stock")
pick = st.selectbox("Stock", opts, key="scr_pick", label_visibility="collapsed")
row = sig[sig["symbol"] == pick].iloc[0]
tk = row.name
px = K.close()[tk].dropna().tail(504)
now = float(px.iloc[-1])
has = "stop" in row.index and pd.notna(row["stop"])
ok = lambda k: k in row.index and pd.notna(row[k])
if not row["sp500"]:
    st.caption("Outside the S&P 500: it can fall further than its range suggests.")
K.headline(row["name"], f"{K.SIGNAL_LABEL[row['signal']]} · ${now:,.2f}", row["why"])
items = [("3 months, 8 in 10", f"{row['q10_63'] * 100:+.0f}% to {row['q90_63'] * 100:+.0f}%", None, "Where the price should land 8 times out of 10."),
         ("Yearly swings", K.pct(row["vol_pred_21"], 0), None, "How much the price tends to move around in a year.")]
if has:
    items = [("Buy between", f"{K.price(row['entry_low'])} – {K.price(row['entry_high'])}", None, "Do not chase above the upper end."),
             ("Stop", f"{K.price(row['stop'])} ({(row['stop'] / now - 1) * 100:+.0f}%)", "down", "Exit if the price closes below this."),
             ("Target", f"{K.price(row['target'])} ({(row['target'] / now - 1) * 100:+.0f}%)", "up"),
             ("Size", f"{row['size_pct']:.1f}%", None, "Suggested share of your portfolio, sized by risk.")] + items
K.facts(items)

w = K.why_df()
if tk in w.index:
    e, fact = w.loc[tk, list(K.WHY)].astype(float).sort_values(key=abs), K.why_facts(w.loc[tk])
    e = e[e.abs() >= .01].tail(6)
    if len(e) and e.abs().max() >= .03:
        K.show(T.bars([f"{K.WHY[g]}<br><span style='color:{K.MUTED};font-size:11px'>{fact[g]}</span>" for g in e.index], e * 100, [f"{K.WHY[g]}: {fact[g]}<br>Moved it {'up' if v > 0 else 'down'} {abs(v) * 100:.0f} places of 100" for g, v in e.items()],
                      h=46 * len(e) + 50, horizontal=True, text=[f"{v * 100:+.0f}" for v in e]).update_xaxes(showticklabels=False, showgrid=False), "Why this signal?", key="why")
    else:
        K.section("Why this signal?")
        st.caption("No single reason stands out: everything points the same way.")

if has_health and tk in K.health().index:
    h = K.health().loc[tk]
    chk = K.H.checks(h)
    more = {"profit": f"${h['margin'] * 100:,.0f} per $100 sold" if h["margin"] <= 1 else "Yes", "sales": f"{h['sales_growth'] * 100:+,.0f}% in a year", "debt": f"{h['debt_equity']:.1f}× own money",
            "cash": "Yes" if h["op_cash"] > 0 else "No", "roe": f"{h['roe'] * 100:,.0f}% a year"}
    TIPS = {"profit": "What the company keeps from every $100 it sells, after all costs.", "sales": "Latest three months against the same months a year ago.", "debt": "Borrowed money against the owners' money. Up to 1× passes, above 2× is heavy.",
            "cash": "Does running the business bring in more cash than it uses?", "roe": "Yearly profit on the owners' money. 12% or more passes."}
    if h["health"]:
        K.section("Company health")
        K.headline(f"Results up to {h['quarter']:%b %Y}" if pd.notna(h["quarter"]) else "Latest results", K.HEALTH_LABEL[h["health"]], h["reason"].capitalize(), "down" if h["health"] == "Weak" else None)
        K.facts([(K.H.CHECKS[k], f"{'✓' if v else '✕'} {more[k]}", "up" if v else "down", TIPS[k]) for k, v in chk.items() if v is not None]
                + [("Price / profit (P/E)", (f"${h['pe']:,.0f}" + (f" · sector ${h['sector_pe']:,.0f}" if h["sector_pe"] == h["sector_pe"] else "")) if h["pe"] == h["pe"] else "–", None, "What you pay for each dollar the company earns in a year, beside the middle of its sector. Lower is cheaper, not always better.")])

fig = go.Figure()
if ok("q10_63") and ok("q10_21"):
    fx = [px.index[-1] + pd.Timedelta(days=k) for k in (0, 30, 91)]
    lo, hi = (np.array([now] + [now * (1 + row[f"{q_}_{h}"]) for h in (21, 63)]) for q_ in ("q10", "q90"))
    T._split_band(fig, fx, lo, hi, now, "rgba(0,210,106,.22)", "rgba(255,77,77,.24)")
fig.add_scatter(x=px.index, y=px.rolling(200, min_periods=100).mean(), name="200-day average", line=dict(color=K.REF, width=1.4, dash="dot"), hovertemplate="$%{y:,.2f}")
fig.add_scatter(x=px.index, y=px, name="Price", line=dict(color=K.MAIN, width=2.2), hovertemplate="$%{y:,.2f}")
if has:
    for y_, lab, col, pos in ((row["stop"], "stop", K.RED, "bottom left"), (row["target"], "target", K.GREEN, "top left")):
        fig.add_hline(y=y_, line=dict(color=col, dash="dash", width=1.2), annotation_text=lab, annotation_position=pos, annotation_font=dict(color=col, size=12))
K.style_fig(fig, 400).update_yaxes(tickprefix="$", tickformat=",")
K.show(fig, "Price, and the next 3 months", key="price")

sec = liq.assign(sector=liq["sector"].map(K.short_sector)).groupby("sector")["signal"].agg(BUY=lambda x: (x == "BUY").sum(), SELL=lambda x: (x == "SELL").sum(), n="size")
sec = sec[sec["n"] >= 5]
sec["b"], sec["s"] = sec["BUY"] / sec["n"] * 100, sec["SELL"] / sec["n"] * 100
sec = sec.assign(net=sec["b"] - sec["s"]).sort_values("net")
fig = go.Figure()
for col, sign, color, nm in (("s", -1, K.RED, "SELL"), ("b", 1, K.GREEN, "BUY")):
    fig.add_bar(y=sec.index, x=sign * sec[col], orientation="h", name=f"{nm} share", marker=dict(color=color, line_width=0), customdata=np.c_[sec[nm], sec["n"]],
                hovertemplate=f"%{{y}}<br>%{{customdata[0]}} of %{{customdata[1]}} are {nm}<extra></extra>")
K.style_fig(fig, 27 * len(sec) + 90).update_layout(barmode="relative", bargap=.35, hovermode="closest", legend=dict(y=1.02, yanchor="bottom"))
top = float(np.ceil(max(sec["b"].max(), sec["s"].max()) / 20) * 20)
tv = np.arange(-top, top + 1, 20)
fig.update_xaxes(tickvals=tv, ticktext=[f"{abs(v):.0f}%" for v in tv], zeroline=True, zerolinecolor="#4A4A4A")
fig.update_yaxes(tickfont=dict(color=K.TEXT), gridcolor=K.BG)
K.show(fig, "Which sectors look strong", key="sectors")
st.caption("Statistical signals from past data, not advice.")
