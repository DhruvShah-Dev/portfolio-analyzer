import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K

K.setup("Screener")
K.header("Screener")
K.require_data()
sig = K.signals_df()
if sig.empty:
    st.warning("Models not trained. Run `python scripts/train.py`.")
    st.stop()
asof = sig["asof"].iloc[0]

c = st.columns(4)
which = c[0].multiselect("Signal", ["BUY", "HOLD", "SELL"], default=["BUY"])
sectors = c[1].multiselect("Sector", sorted(sig["sector"].dropna().unique()))
liquid = c[2].toggle("Liquid only", True, help="Median daily turnover of at least 20 million dollars")
q = c[3].text_input("Search")
d = sig[sig["signal"].isin(which)]
if sectors:
    d = d[d["sector"].isin(sectors)]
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
    t = t.drop(columns=["Name", "3M median %"])
K.table(t.style.map(lambda v: K.signal_style(v.split()[-1]) if isinstance(v, str) and v[:1] in "▲▼●" else "", subset=["Signal"]),
             hide_index=True,
             column_config={"Price": st.column_config.NumberColumn(format="$%,.2f"), "Rank %": st.column_config.NumberColumn(format="%.0f"),
                            "1M median %": st.column_config.NumberColumn(format="%+.1f"), "3M median %": st.column_config.NumberColumn(format="%+.1f"),
                            "Name": st.column_config.TextColumn(width="medium"), "Sector": st.column_config.TextColumn(width="medium"),
                            "Vol %": st.column_config.NumberColumn(format="%.0f"),
                            "Target first %": st.column_config.NumberColumn(format="%.0f", help="Chance the price reaches the target before the stop within a month."),
                            "Stop first %": st.column_config.NumberColumn(format="%.0f", help="Chance the stop is hit first. The rest of the time neither is hit within the month."),
                            "Stop": st.column_config.NumberColumn(format="$%,.0f"), "Target": st.column_config.NumberColumn(format="$%,.0f"),
                            "Size %": st.column_config.NumberColumn(format="%.1f", help="Suggested share of portfolio, sized by risk.")})
st.caption(f"{len(d)} stock{'' if len(d) == 1 else 's'} · model as of {asof:%d %b %Y}. Rank = blend of 1M/3M model scores across S&P 500.")
if plan and K.timing_note():
    st.caption(K.timing_note())

st.subheader("Stock")
opts = d["symbol"].tolist() or sig["symbol"].tolist()
focus = st.session_state.pop("focus_symbol", None)
if focus and focus in set(sig["symbol"]) and focus not in opts:
    opts = [focus] + opts
pick = st.selectbox("Stock", opts, index=opts.index(focus) if focus in opts else 0, label_visibility="collapsed")
row = sig[sig["symbol"] == pick].iloc[0]
tk = row.name
px = K.close()[tk].dropna().tail(504)
fig = go.Figure()
fig.add_scatter(x=px.index, y=px, name="Price", line=dict(color=K.GOLD, width=2))
fig.add_scatter(x=px.index, y=px.rolling(50).mean(), name="50-day avg", line=dict(color=K.BLUE, width=1.5))
fig.add_scatter(x=px.index, y=px.rolling(200, min_periods=100).mean(), name="200-day avg", line=dict(color=K.SILVER, width=1.5))
last = px.index[-1]
for h, days in ((21, 30), (63, 91)):
    fig.add_scatter(x=[last, last + pd.Timedelta(days=days)], y=[px.iloc[-1], px.iloc[-1] * (1 + row[f"q50_{h}"])], mode="lines+markers",
                    line=dict(color=K.GOLD_LIGHT, dash="dot"), name=f"{h//21}M median", showlegend=h == 21)
    fig.add_scatter(x=[last + pd.Timedelta(days=days)] * 2, y=[px.iloc[-1] * (1 + row[f"q10_{h}"]), px.iloc[-1] * (1 + row[f"q90_{h}"])],
                    mode="lines", line=dict(color=K.GOLD_LIGHT, width=6), opacity=.4, showlegend=False, hoverinfo="skip")
if "stop" in row.index and pd.notna(row["stop"]):
    fig.add_hline(y=row["stop"], line=dict(color=K.RED, dash="dash", width=1.5), annotation_text="Stop", annotation_position="bottom left")
    fig.add_hline(y=row["target"], line=dict(color=K.GREEN, dash="dash", width=1.5), annotation_text="Target", annotation_position="top left")
fig.update_layout(title=f"{row['name']} · {row['signal']}")
st.plotly_chart(K.style_fig(fig, 380), width="stretch")
if "stop" in row.index and pd.notna(row["stop"]):
    c = st.columns(4)
    c[0].metric("Signal", row["signal"])
    c[1].metric("Buy zone", f"${row['entry_low']:,.0f}–{row['entry_high']:,.0f}" if pd.notna(row["entry_low"]) else "–", help="Do not chase above the upper end.")
    c[2].metric("Stop / Target", K.md(f"${row['stop']:,.0f} / ${row['target']:,.0f}"))
    c[3].metric("Size", f"{row['size_pct']:.1f}%", help=f"Of portfolio. Market regime x{row['regime_mult']:g}.")
else:
    c = st.columns(4)
    c[0].metric("Signal", row["signal"])
    c[1].metric("3M range", f"{row['q10_63']*100:+.0f}% to {row['q90_63']*100:+.0f}%")
    c[2].metric("Vol forecast", K.pct(row["vol_pred_21"], 0))
    c[3].metric("Beta", f"{row['beta_126']:.2f}")
st.caption(K.md(row["why"]))
