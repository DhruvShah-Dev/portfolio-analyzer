import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
from upa import forecast as F
from upa import risk as R

K.setup("Forecast")
K.header("Forecast")
txns, val = K.current_portfolio()
cl, mk = K.prices(val["ticker"]), K.market()
sig = K.signals_df()
total = val["value"].sum()
w = val.set_index("ticker")["weight"]
rets = cl[w.index].pct_change(fill_method=None)

# market regime + 1-day vol
nr = mk["SPY"].pct_change().dropna()
reg = F.regime(nr)
port_r = K.returns_for(val, txns, "")
g = F.garch_forecast(port_r, 21)
c = st.columns(4)
with c[0]:
    K.kpi("Market mood", reg["label"], f"{reg['p_turbulent']*100:.0f}% chance turbulent" if reg["p_turbulent"] == reg["p_turbulent"] else None, sub_tone=None,
          help="Calm or turbulent, from a two-state model of SPY returns.")
with c[1]:
    K.kpi("Tomorrow's move", K.pct(g["vol_1d"], 2), "typical, up or down", sub_tone=None, help=f"One standard deviation of the daily move, {g['model']} forecast.")
with c[2]:
    K.kpi("Bad day (1 in 20)", K.usd(1.645 * g["vol_1d"] * total), "loss tomorrow at 95%", sub_tone=None, help="Value at Risk from the volatility forecast.")
with c[3]:
    K.kpi("Next month's swings", K.pct(g["vol_h_ann"]), "annualised", sub_tone=None, help="Forecast volatility over the next month, shown as a yearly figure.")

# Monte Carlo
hz, tg = st.columns([3, 1])
tgt = tg.number_input("Target gain %", value=10.0, step=1.0)
with hz:
  horizon = st.select_slider("Horizon", options=[5, 21, 63, 126, 252], value=63, format_func=lambda d: {5: "1 week", 21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year"}[d])
mu = vol = None
if len(sig):
    s = sig.reindex(w.index)
    mu = (s["q50_63"] * 252 / 63 * 0.5).fillna(0.08)        # model view, shrunk 50% to zero (conservative)
    vol = s["vol_pred_21"].fillna(s["vol_63"])
    vol = vol.fillna(rets.std() * np.sqrt(252))
paths = F.simulate(w, rets, horizon=horizon, n=8000, mu_ann=mu, vol_ann=vol)
fan = F.fan(paths)
st_ = F.sim_stats(paths)
x = np.arange(1, horizon + 1)
base = total
fig = go.Figure()
L = 1e3                                                    # chart in thousands of dollars
fig.add_scatter(x=x, y=base * (1 + fan["p95"]) / L, line=dict(width=0), showlegend=False, hoverinfo="skip")
fig.add_scatter(x=x, y=base * (1 + fan["p5"]) / L, fill="tonexty", fillcolor="rgba(212,175,55,.20)", line=dict(width=0), name="90% range", hoverinfo="skip")
fig.add_scatter(x=x, y=base * (1 + fan["p75"]) / L, line=dict(width=0), showlegend=False, hoverinfo="skip")
fig.add_scatter(x=x, y=base * (1 + fan["p25"]) / L, fill="tonexty", fillcolor="rgba(212,175,55,.40)", line=dict(width=0), name="50% range", hoverinfo="skip")
fig.add_scatter(x=x, y=base * (1 + fan["p50"]) / L, line=dict(color=K.GOLD, width=2), name="Median",
                hovertemplate="Day %{x}: $%{y:,.1f}k<extra></extra>")
fig.add_hline(y=base / L, line=dict(color=K.SILVER, dash="dot", width=1), annotation_text="today", annotation_position="top left",
              annotation_font=dict(color=K.MUTED, size=12))
fig.update_layout(title="Portfolio value, simulated paths", xaxis_title="Trading days ahead", hovermode="x", yaxis=dict(tickprefix="$", ticksuffix="k"))
st.plotly_chart(K.style_fig(fig, 380), width="stretch")
c = st.columns(5)
with c[0]:
    K.kpi("Median outcome", K.pct(st_["median"], 1, True), K.usd(st_["median"] * total), K.tone(st_["median"]) if abs(st_["median"]) >= 0.0005 else None)
with c[1]:
    K.kpi("Bad case (5%)", K.pct(st_["p5"], 1, True), K.usd(st_["p5"] * total), K.tone(st_["p5"]))
with c[2]:
    K.kpi("Good case (95%)", K.pct(st_["p95"], 1, True), K.usd(st_["p95"] * total), K.tone(st_["p95"]))
with c[3]:
    K.kpi("Chance of a loss", K.pct(st_["prob_loss"], 0), "by the end", sub_tone=None)
with c[4]:
    K.kpi(f"Chance of +{tgt:.0f}%", K.pct(float((paths[:, -1] >= tgt / 100).mean()), 0), "or more, by the end", sub_tone=None)

st.subheader("By stock")
if len(sig):
    held = [x for x in w.index if x in sig.index]
    s = sig.loc[held]
    t = pd.DataFrame({
        "Stock": held, "Signal": s["signal"].map(K.SIGNAL_LABEL).values,
        "1M median %": s["q50_21"].values * 100, "1M range %": [f"{a*100:+.0f} to {b*100:+.0f}" for a, b in zip(s["q10_21"], s["q90_21"])],
        "3M median %": s["q50_63"].values * 100, "3M range %": [f"{a*100:+.0f} to {b*100:+.0f}" for a, b in zip(s["q10_63"], s["q90_63"])],
        "Vol fcst %": s["vol_pred_21"].values * 100, "Trend": s["trend"].values,
    })
    if len(held) < len(w):
        st.caption(f"No stock forecast for {', '.join(x for x in w.index if x not in sig.index)} (outside the S&P 500). The chart above uses past volatility for them.")
    K.table(t.style.map(lambda v: K.signal_style(v.split()[-1]) if isinstance(v, str) and v[:1] in "▲▼●" else "", subset=["Signal"]),
                 hide_index=True,
                 column_config={"1M median %": st.column_config.NumberColumn(format="%+.1f"), "3M median %": st.column_config.NumberColumn(format="%+.1f"),
                                "Vol fcst %": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Range = 10th–90th percentile, calibrated out of sample. Medians are small and noisy: trust ranges and volatility more than direction.")
else:
    st.warning("Models not trained. Run `python scripts/train.py`.")
