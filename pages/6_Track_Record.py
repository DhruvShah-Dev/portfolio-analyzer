import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
from upa import config as C
from upa import evaluate as E

K.setup("Track record")
K.header("Predicted vs actual")


@st.cache_data(show_spinner="Joining predictions to outcomes…")
def joined() -> pd.DataFrame:
    f = C.MODELS / "oos_blend.parquet"                      # the shipped model (LightGBM + deep blend) when available
    return E.load_joined(f if f.exists() else None)


if not (C.MODELS / "oos_preds.parquet").exists():
    st.warning("Not trained. Run `python scripts/train.py`.")
    st.stop()

df = joined()
delta = K.metrics().get("conformal_delta", {})
H = {"1W": 5, "1M": 21, "3M": 63}
lab = st.segmented_control("Horizon", list(H), default="1M", label_visibility="collapsed")
h = H[lab or "1M"]
hold = st.toggle("Last 12 months only", value=False, help="Predictions made after Dec 2025. Never used to choose or tune models.")
d = df[df.index.get_level_values("date") >= E.HOLDOUT_START] if hold else df

ic = E.ic_stats(d, h)
br = E.band_reliability(d, h, 0.0)
dd = d.dropna(subset=[f"q50_{h}", f"fwd_{h}"])
acc = float(((dd[f"q50_{h}"] > 0) == (dd[f"fwd_{h}"] > 0)).mean())
base = float(max((dd[f"fwd_{h}"] > 0).mean(), 1 - (dd[f"fwd_{h}"] > 0).mean()))
c = st.columns(4)
with c[0]:
    K.kpi("Ranking skill", f"{ic['ic']:.3f}", f"solid evidence (t = {ic['t_nw']:.1f})" if ic["t_nw"] > 2 else f"weak evidence (t = {ic['t_nw']:.1f})", "pos" if ic["t_nw"] > 2 else None,
          help="Rank IC: how well scores order stocks by what they later returned. 0 = random. The t value says how sure we can be; above 2 is solid.")
with c[1]:
    K.kpi("Up/down called right", K.pct(acc, 0), f"guess 'up': {K.pct(base, 0)}", "pos" if acc > base else "neg",
          help="Share of times the median forecast had the right sign. Compared with always guessing the more common direction.")
with c[2]:
    K.kpi("Ranges that held", K.pct(br["coverage_80"], 0), "target 80%", "pos" if abs(br["coverage_80"] - .8) < .05 else "neg",
          help="Share of outcomes inside the 10-90% range the model gave.")
with c[3]:
    lv = E.live_summary(h)
    K.kpi("Live results", f"{lv['n']:,} checked" if lv and lv["n"] else "None yet", f"{lv['pending']:,} logged, waiting" if lv else "logging starts with log_predictions.py", sub_tone=None,
          help="Predictions made after training and checked once the horizon passed. This is the real test; it takes weeks to months to fill.")

l, r = st.columns(2)
with l:
    t = E.decile_table(d, h)
    avg_rel = float(d[f"fwdcs_{h}"].mean())                                   # day-median-relative returns average above zero (skew); centre on the average stock
    t["mean_rel"] = t["mean_rel"] - avg_rel
    fig = go.Figure(go.Bar(x=t["decile"], y=t["mean_rel"] * 100, marker_color=[K.RED if v < 0 else K.GREEN for v in t["mean_rel"]]))
    fig.update_layout(title="Return vs the average stock, by score group (%)", xaxis_title="Lowest-scored tenth → highest-scored tenth", xaxis=dict(dtick=1))
    st.plotly_chart(K.style_fig(fig, 320, False), width="stretch")
with r:
    q = pd.DataFrame({"Predicted": [.1, .5, .9], "Actual": [br["below_q10"], br["below_q50"], br["below_q90"]]})
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=K.SILVER, dash="dot"), name="Perfect")
    fig.add_scatter(x=q["Predicted"], y=q["Actual"], mode="markers+lines", marker=dict(size=10, color=K.GOLD), line=dict(color=K.GOLD, width=2), name="Model")
    fig.update_layout(title="Range check: said vs what happened", xaxis_title="Model said this share would fall below the line", yaxis_title="Actually did", xaxis=dict(tickformat=".0%"), yaxis=dict(tickformat=".0%"))
    st.plotly_chart(K.style_fig(fig, 320), width="stretch")

l, r = st.columns(2)
with l:
    v = E.vol_table(d).dropna().sample(min(4000, len(d)), random_state=1)
    fig = go.Figure()
    top = float(max(v["pred"].max(), v["actual"].max())) * 100
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=K.SILVER, dash="dot"), name="Perfect")
    fig.add_scatter(x=v["pred"] * 100, y=v["actual"] * 100, mode="markers", marker=dict(size=4, color=K.GOLD, opacity=.35), name="Stock-day")
    fig.update_layout(title="Volatility: predicted vs actual (%/yr)", xaxis_title="Predicted", yaxis_title="Actual", xaxis_range=[0, min(top, 120)], yaxis_range=[0, min(top, 120)])
    st.plotly_chart(K.style_fig(fig, 320), width="stretch")
with r:
    sc = E.signal_check(d, 63 if h == 63 else 21)
    sc = sc.set_index("signal").reindex(["BUY", "HOLD", "SELL"]).reset_index()
    sc["mean_rel"] = sc["mean_rel"] - float(d[f"fwdcs_{63 if h == 63 else 21}"].mean())
    fig = go.Figure(go.Bar(x=sc["signal"], y=sc["mean_rel"] * 100, marker_color=[K.GREEN, K.SILVER, K.RED],
                           text=[f"{v*100:+.1f}%" for v in sc["mean_rel"]], textposition="outside"))
    fig.update_layout(title=f"After each signal: return vs the average stock ({'3 months' if h == 63 else '1 month'}, %)")
    st.plotly_chart(K.style_fig(fig, 320, False), width="stretch")

by = df.groupby("year").apply(lambda g: pd.Series({
    "Ranking skill": E.ic_stats(g, h)["ic"], "Ranges that held": E.band_reliability(g, h)["coverage_80"],
    "Up/down right": float(((g[f"q50_{h}"] > 0) == (g[f"fwd_{h}"] > 0))[g[f"fwd_{h}"].notna()].mean())}), include_groups=False)
by.index = by.index.astype(str)
K.table(by.style.format({"Ranking skill": "{:.3f}", "Ranges that held": "{:.0%}", "Up/down right": "{:.0%}"})
             .map(lambda v: f"color:{K.GREEN}" if v > 0.02 else (f"color:{K.RED}" if v < 0 else ""), subset=["Ranking skill"]))
st.caption("Tested on data the models never saw. Live predictions are logged daily and checked once their horizon passes.")
