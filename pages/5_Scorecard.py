import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
from upa import config as C

K.setup("Scorecard")
K.header("Model scorecard")
m = K.metrics()
if not m:
    st.warning("Not trained. Run `python scripts/train.py` then `python scripts/backtest.py`.")
    st.stop()
f = pd.DataFrame(m["folds"]).set_index("year")
s = m["summary"]
st.caption(f"LightGBM baseline · walk-forward, out-of-sample, {f.index.min()}–{f.index.max()} · trained {m['trained_at']}, data to {m['asof']}. Deep-model blend is compared further down.")

c = st.columns(4)
with c[0]:
    K.kpi("Ranking skill · 1M", f"{s['ic_21']:.3f}", "0 = random", sub_tone=None,
          help="How well the model orders stocks from best to worst (rank IC, the daily rank correlation of score vs next-month return). 0.02 to 0.05 is typical for a real signal.")
with c[1]:
    K.kpi("Ranking skill · 3M", f"{s['ic_63']:.3f}", f"{int((f['ic_63'] > 0).sum())} of {len(f)} years above 0", sub_tone=None, help="Same measure over three months.")
with c[2]:
    K.kpi("Ranges held · 1M", K.pct(s["cov80_21"], 0), "target 80%", sub_tone=None,
          help="Share of outcomes that landed inside the model's 10-90% range, before widening. The app widens ranges so they reach about 80%.")
with c[3]:
    K.kpi("Volatility error", K.pct(s["vol_mae_model"] / s["vol_mae_persist21"] - 1, 0, True), "vs assuming no change", sub_tone=None,
          help="Change in volatility forecast error against assuming next month looks like last month.")

l, r = st.columns(2)
with l:
    fig = go.Figure()
    for h, col in ((5, "#6F6338"), (21, K.GOLD), (63, K.GOLD_LIGHT)):
        fig.add_bar(x=f.index.astype(str), y=f[f"ic_{h}"], name={5: "1W", 21: "1M", 63: "3M"}[h], marker_color=col)
    fig.update_layout(title="Ranking skill by year (higher is better)", barmode="group")
    st.plotly_chart(K.style_fig(fig, 300), width="stretch")
with r:
    fig = go.Figure()
    fig.add_bar(x=f.index.astype(str), y=f["vol_mae_persist21"], name="Last month's vol", marker_color=K.SILVER)
    fig.add_bar(x=f.index.astype(str), y=f["vol_mae_model"], name="Model", marker_color=K.GOLD)
    fig.update_layout(title="Volatility forecast error (lower is better)", barmode="group")
    st.plotly_chart(K.style_fig(fig, 300), width="stretch")

l, r = st.columns(2)
with l:
    d = pd.DataFrame({"Up/down right (3M)": f["dir_acc_63"] * 100, "Just guess 'up'": f["dir_acc_naive_63"] * 100, "Ranks winners higher": f["auc_63"]})
    d.index = d.index.astype(str)
    K.table(d.style.format({"Up/down right (3M)": "{:.1f}%", "Just guess 'up'": "{:.1f}%", "Ranks winners higher": "{:.3f}"}),
            column_config={"Ranks winners higher": st.column_config.NumberColumn(format="%.3f", help="AUC. 0.5 = no better than chance, 1.0 = perfect.")})
    n_win = int((f["dir_acc_63"] > f["dir_acc_naive_63"]).sum())
    st.caption(f"The up/down call beat always guessing the more common direction in {n_win} of {len(f)} years.")
with r:
    fi = pd.Series(m["feature_importance"]).sort_values()
    fig = go.Figure(go.Bar(x=fi * 100, y=fi.index, orientation="h", marker_color=K.GOLD))
    fig.update_layout(title="What drives the 1M score (% gain)")
    st.plotly_chart(K.style_fig(fig, 340, False), width="stretch")

bt = C.MODELS / "backtest.json"
if bt.exists():
    st.subheader("Simple rule: top-25 picks, monthly (LightGBM)")
    b = json.load(open(bt))
    cv = pd.read_parquet(C.MODELS / "backtest_curves.parquet")
    fig = go.Figure()
    for k, name, col in (("strategy", "Top-25 model picks", K.ENT["top25"]), ("spy", "SPY", K.ENT["spy"]), ("equal_weight_universe", "Equal-weight S&P 500", K.ENT["ew500"])):
        fig.add_scatter(x=cv.index, y=cv[k] * 100, name=name, line=dict(color=col, width=2))
    fig.update_layout(title="Growth of 100, after costs, signals traded next day")
    st.plotly_chart(K.style_fig(fig, 340), width="stretch")
    rows = []
    for k, name in (("strategy", "Top-25 picks"), ("spy", "SPY"), ("equal_weight_universe", "Equal-weight 500")):
        x = b["stats"][k]
        rows.append({"": name, "Return/yr": x["return_ann"] * 100, "Vol": x["vol_ann"] * 100, "Sharpe": x["sharpe"], "Max DD": x["max_dd"] * 100})
    K.table(pd.DataFrame(rows).set_index(""),
                 column_config={"Return/yr": st.column_config.NumberColumn("Return / year", format="%.1f%%"), "Vol": st.column_config.NumberColumn("Swings (vol)", format="%.1f%%"),
                                "Sharpe": st.column_config.NumberColumn(format="%.2f", help="Return above cash per unit of risk."), "Max DD": st.column_config.NumberColumn("Worst fall", format="%.1f%%")})
    st.caption(f"Monthly rebalance, avg turnover {b['avg_turnover']*100:.0f}% per rebalance, {C.ONE_WAY_COST*100:.2f}% one-way cost. "
               "Stocks are only bought after they joined the index, but companies that later left are missing, which flatters every row except SPY.")

# ---- deep models vs LightGBM
mc = C.MODELS / "model_compare.json"
if mc.exists():
    st.subheader("Model comparison")
    j = json.load(open(mc))
    t = pd.DataFrame(j["table"])
    t["DM p vs lgbm"] = pd.to_numeric(t["DM p vs lgbm"], errors="coerce")
    per = st.radio("Period", list(t["period"].unique()), horizontal=True, index=1, label_visibility="collapsed")
    v = t[t["period"] == per].set_index("model")[["IC 21d", "IC 63d", "ICIR 21d", "pinball", "80% band", "vol MAE", "DM p vs lgbm"]]
    v = v.copy()
    v["DM p vs lgbm"] = v["DM p vs lgbm"].map(lambda x: "–" if pd.isna(x) else f"{x:.2f}")
    v = v.rename(columns={"IC 21d": "Ranking 1M", "IC 63d": "Ranking 3M", "ICIR 21d": "Consistency 1M", "pinball": "Range error",
                          "80% band": "Ranges held", "vol MAE": "Volatility error", "DM p vs lgbm": "Chance it's luck"})
    v.index = v.index.map({"lgbm": "LightGBM (baseline)", "gru": "GRU", "tft": "TFT-lite", "blend": "Blend (shipped)"})
    K.table(v.style.format({c: "{:.3f}" for c in v.columns if c != "Chance it's luck"}).highlight_max(subset=["Ranking 1M", "Ranking 3M", "Consistency 1M"], color="#1E9E5A55")
                 .highlight_min(subset=["Range error", "Volatility error"], color="#1E9E5A55"),
                 column_config={"Chance it's luck": st.column_config.Column(help="Diebold-Mariano p-value vs LightGBM on range error. Below 0.10 means the gap is unlikely to be luck.")})
    st.caption("How to read: green = best in column. Ranking and consistency: higher is better. Range and volatility error: lower is better. 'Ranges held' should be near 80%.")
    w = j["weights"]
    st.caption(f"Blend weights chosen on 2020 – {pd.Timestamp(j['tune_end']):%b %Y} only: " + " · ".join(f"{k} {', '.join(f'{m} {x:.0%}' for m, x in v_.items() if x)}" for k, v_ in w.items()) +
               ". 'Last 12 months' was never used to choose anything.")

# ---- full timing system
tj = C.MODELS / "timing.json"
if tj.exists():
    st.subheader("Buy/sell timing system")
    T_ = json.load(open(tj))
    cv = pd.read_parquet(C.MODELS / "timing_curves.parquet")
    fig = go.Figure()
    for k, name, col in (("strategy", "Timing system", K.ENT["timing"]), ("top25_monthly", "Top-25 monthly", K.ENT["top25"]), ("equal_weight", "Equal-weight 500", K.ENT["ew500"]), ("spy", "SPY", K.ENT["spy"])):
        s_ = cv[k].fillna(0)
        fig.add_scatter(x=cv.index, y=(1 + s_).cumprod() * 100, name=name, line=dict(color=col, width=2))
    fig.add_vline(x=pd.Timestamp(T_["tune_end"]), line=dict(color=K.MUTED, dash="dot"))
    fig.update_layout(title="Growth of 100 · right of the line = after the timing rules were set")
    st.plotly_chart(K.style_fig(fig, 340), width="stretch")
    per = st.radio("Window", ["all", "tuning", "holdout"], horizontal=True, label_visibility="collapsed", format_func=lambda x: {"all": "2022 – now", "tuning": "2022 – 2024", "holdout": "2025 – now"}[x])
    rows = [{"": n, "Return/yr": T_[k][per]["return_ann"] * 100, "Sharpe": T_[k][per]["sharpe"], "Max DD": T_[k][per]["max_dd"] * 100}
            for k, n in (("strategy", "Timing system"), ("top25_monthly", "Top-25 monthly"), ("equal_weight", "Equal-weight 500"), ("spy", "SPY"))]
    K.table(pd.DataFrame(rows).set_index(""),
                 column_config={"Return/yr": st.column_config.NumberColumn("Return / year", format="%.1f%%"), "Sharpe": st.column_config.NumberColumn(format="%.2f"), "Max DD": st.column_config.NumberColumn("Worst fall", format="%.1f%%")})
    ts = T_["trades"]
    c = st.columns(4)
    with c[0]:
        K.kpi("Trades", f"{ts['n']:,}", "2022 to now", sub_tone=None)
    with c[1]:
        K.kpi("Winning trades", f"{ts['win_rate']*100:.0f}%", "after costs", sub_tone=None)
    with c[2]:
        K.kpi("Average win / loss", f"{ts['avg_win']*100:+.0f}% / {ts['avg_loss']*100:.0f}%", "per trade", sub_tone=None)
    with c[3]:
        K.kpi("Profit factor", f"{ts['profit_factor']:.2f}", "above 1 = makes money", sub_tone=None, help="Total won divided by total lost, after costs.")
    a, b_ = T_["strategy"]["holdout"], T_["top25_monthly"]["holdout"]
    st.caption(f"On 2025 onward, timing returned {a['return_ann']*100:+.1f}% a year with a worst fall of {a['max_dd']*100:.0f}%; "
               f"the simple top-25 rule returned {b_['return_ann']*100:+.1f}% with {b_['max_dd']*100:.0f}%.")
    st.caption(f"Costs {C.ONE_WAY_COST*100:.2f}% each way, cash earns {C.RISK_FREE*100:.0f}%. Chance the Sharpe is real after trying {T_['n_trials']} variants: {T_['deflated_sharpe_prob']*100:.0f}%.")
