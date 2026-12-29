import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import sim_theme as T
from upa import config as C

K.setup("Scorecard")
K.header("Scorecard")
m = K.metrics()
if not m:
    st.warning("Not trained. Run `python scripts/train.py` then `python scripts/backtest.py`.")
    st.stop()
f = pd.DataFrame(m["folds"]).set_index("year")
s = m["summary"]
tj = C.MODELS / "timing.json"
TIMING = json.load(open(tj)) if tj.exists() else None


FEATURES = {"mkt_dist_200": "Market vs its 200-day average", "vix": "Market fear (VIX)", "cs_mom_12_1": "Past year vs other stocks", "fracdiff_04": "Long-run price trend", "beta_126": "How strongly it follows SPY",
            "mkt_vol_21": "Market swings, past month", "crude_ret_21": "Oil price, past month", "amihud": "How easily it trades", "tnx_chg_21": "Interest rates, past month", "usd_ret_21": "The dollar, past month",
            "mkt_ret_21": "Market gain, past month", "mkt_breadth": "Share of stocks rising"}


# ------------------------------------------------------------------ simple view: would following the model have made money?
def simple():
    if TIMING:
        cv = pd.read_parquet(C.MODELS / "timing_curves.parquet").fillna(0)
        split = pd.Timestamp(TIMING["tune_end"])
        win = st.segmented_control("Period", ["holdout", "all"], default="holdout", label_visibility="collapsed",
                                   format_func=lambda x: {"holdout": f"Since {split + pd.Timedelta(days=1):%b %Y}", "all": f"Since {cv.index[0]:%b %Y}"}[x]) or "holdout"
        r_ = cv[cv.index > split] if win == "holdout" else cv
        g = (1 + r_).cumprod() * 1e4
        g = pd.concat([pd.DataFrame(1e4, index=[r_.index[0] - pd.Timedelta(days=1)], columns=g.columns), g])
        e = g.iloc[-1]
        ahead = e["strategy"] > e["equal_weight"]
        K.headline("$10,000 following our BUY and SELL signals", f"$10,000 → {T.rs(e['strategy'])}",
                   f"{'Ahead of' if ahead else 'Behind'} holding all stocks equally ({T.rs(e['equal_weight'])})", "up" if ahead else "down")
        ts = TIMING["trades"]
        K.facts([("Top 25 monthly", T.rs(e["top25_monthly"]), None, "A simpler rule: hold the 25 best-ranked stocks, refreshed every month."), ("SPY", T.rs(e["spy"]), None),
                 ("Worst fall", K.pct(TIMING["strategy"][win]["max_dd"], 0), None, f"All stocks equally: {TIMING['equal_weight'][win]['max_dd'] * 100:.0f}%."),
                 ("Winning trades", f"{ts['win_rate'] * 100:.0f}%", None, f"{ts['n']:,} trades since 2022, after costs."),
                 ("Average win / loss", f"{ts['avg_win'] * 100:+.0f}% / {ts['avg_loss'] * 100:.0f}%", None)])
        K.show(T.lines({"Our signals": g["strategy"], "All stocks equally": g["equal_weight"], "SPY": g["spy"], "Top 25 monthly": g["top25_monthly"]}, 400, prefix="$", fmt=",.0f"), "Growth of $10,000", key="growth")
        mc_ = C.MODELS / "model_compare.json"
        blend = f", and the model itself up to {pd.Timestamp(json.load(open(mc_))['tune_end']):%b %Y}" if mc_.exists() else ""
        st.caption(f"The buy and sell rules were set on data up to {split:%b %Y}{blend}. Results before that look better than they should.")
    l, r = st.columns(2)
    with l:
        K.show(T.bars(f.index.astype(str), f["ic_21"], [f"{y}: {v:+.3f}" for y, v in f["ic_21"].items()], h=300), "Did it pick better than chance?", key="skill")
    with r:
        fi = (pd.Series(m["feature_importance"]).sort_values() * 100).tail(8)
        fi.index = [FEATURES.get(k, k) for k in fi.index]
        K.show(T.bars(fi.index, fi.values, [f"{a}: {b:.0f}%" for a, b in fi.items()], h=300, horizontal=True, color=K.REF, text=[f"{v:.0f}%" for v in fi]).update_xaxes(showticklabels=False, showgrid=False), "What it looks at", key="drivers")
    st.caption(f"After {C.ONE_WAY_COST * 100:.2f}% cost per trade, before tax. Companies that left the S&P 500 are missing, which flatters every line except SPY. Past results, not advice.")


if not K.toggle(st, "Show details", key="sc_details", help="Adds the full test results and the comparison between models."):
    simple()
    st.stop()

st.caption(f"LightGBM baseline · tested on unseen years {f.index.min()}–{f.index.max()} · trained {m['trained_at']}, data to {m['asof']}")
c = st.columns(4)
with c[0]:
    K.kpi("Ranking skill · 1M", f"{s['ic_21']:.3f}", "0 = random", sub_tone=None,
          help="How well the model orders stocks from best to worst (rank IC, the daily rank correlation of score vs next-month return). 0.02 to 0.05 is typical for a real signal.")
with c[1]:
    K.kpi("Ranking skill · 3M", f"{s['ic_63']:.3f}", "unstable by year", sub_tone=None, help="Same measure over three months.")
with c[2]:
    K.kpi("Ranges held · 1M", K.pct(s["cov80_21"], 0), "target 80%", sub_tone=None,
          help="Share of outcomes that landed inside the model's 10-90% range, before widening. The app widens ranges so they reach about 80%.")
with c[3]:
    K.kpi("Volatility vs naive", K.pct(s["vol_mae_model"] / s["vol_mae_persist21"] - 1, 0, True), "negative = better", sub_tone=None,
          help="Change in volatility forecast error against assuming next month looks like last month.")

l, r = st.columns(2)
with l:
    fig = go.Figure()
    for h, col in ((5, K.FAINT), (21, K.REF), (63, K.MAIN)):
        fig.add_bar(x=f.index.astype(str), y=f[f"ic_{h}"], name={5: "1W", 21: "1M", 63: "3M"}[h], marker_color=col)
    fig.update_layout(title="Ranking skill by year (higher is better)", barmode="group")
    K.show(K.style_fig(fig, 300))
with r:
    fig = go.Figure()
    fig.add_bar(x=f.index.astype(str), y=f["vol_mae_persist21"], name="Last month's vol", marker_color=K.FAINT)
    fig.add_bar(x=f.index.astype(str), y=f["vol_mae_model"], name="Model", marker_color=K.MAIN)
    fig.update_layout(title="Volatility forecast error (lower is better)", barmode="group")
    K.show(K.style_fig(fig, 300))

l, r = st.columns(2)
with l:
    d = pd.DataFrame({"Up/down right (3M)": f["dir_acc_63"] * 100, "Just guess 'up'": f["dir_acc_naive_63"] * 100, "Ranks winners higher": f["auc_63"]})
    d.index = d.index.astype(str)
    K.table(d.style.format({"Up/down right (3M)": "{:.1f}%", "Just guess 'up'": "{:.1f}%", "Ranks winners higher": "{:.3f}"}),
            column_config={"Ranks winners higher": st.column_config.NumberColumn(format="%.3f", help="AUC. 0.5 = no better than chance, 1.0 = perfect.")})
    n_win = int((f["dir_acc_63"] > f["dir_acc_naive_63"]).sum())
    st.caption(f"The up/down call beat always guessing the more common direction in {n_win} of {len(f)} years.")
with r:
    fi = pd.Series(m["feature_importance"]).sort_values().rename(index=FEATURES)
    fig = go.Figure(go.Bar(x=fi * 100, y=fi.index, orientation="h", marker_color=K.MAIN))
    fig.update_layout(title="What drives the 1M score (% gain)")
    K.show(K.style_fig(fig, 340, False))

bt = C.MODELS / "backtest.json"
if bt.exists():
    K.section("Simple rule: top-25 picks, monthly (LightGBM)", anchor=None)
    b = json.load(open(bt))
    cv = pd.read_parquet(C.MODELS / "backtest_curves.parquet")
    fig = go.Figure()
    for k, name, col in (("strategy", "Top-25 model picks", dict(color=K.MAIN, width=2.4)), ("spy", "SPY", dict(color=K.REF, width=1.4, dash="dot")), ("equal_weight_universe", "Equal-weight S&P 500", dict(color=K.REF, width=1.6))):
        fig.add_scatter(x=cv.index, y=cv[k] * 100, name=name, line=col)
    fig.update_layout(title="Growth of 100, after costs, signals traded next day")
    K.show(K.style_fig(fig, 340))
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
    K.section("Model comparison", anchor=None)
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
    K.table(v.style.format({c: "{:.3f}" for c in v.columns if c != "Chance it's luck"}).highlight_max(subset=["Ranking 1M", "Ranking 3M", "Consistency 1M"], color="#00A35366")
                 .highlight_min(subset=["Range error", "Volatility error"], color="#00A35366"),
                 column_config={"Chance it's luck": st.column_config.Column(help="Diebold-Mariano p-value vs LightGBM on range error. Below 0.10 means the gap is unlikely to be luck.")})
    st.caption("How to read: green = best in column. Ranking and consistency: higher is better. Range and volatility error: lower is better. 'Ranges held' should be near 80%.")
    w = j["weights"]
    st.caption(f"Blend weights chosen on 2020 – {pd.Timestamp(j['tune_end']):%b %Y} only: " + " · ".join(f"{k} {', '.join(f'{m} {x:.0%}' for m, x in v_.items() if x)}" for k, v_ in w.items()) +
               ". 'Last 12 months' was never used to choose anything.")

# ---- full timing system
if TIMING:
    K.section("Buy/sell timing system", anchor=None)
    T_ = TIMING
    cv = pd.read_parquet(C.MODELS / "timing_curves.parquet")
    fig = go.Figure()
    for k, name, col in (("strategy", "Timing system", dict(color=K.MAIN, width=2.4)), ("top25_monthly", "Top-25 monthly", dict(color=K.FAINT, width=1.6, dash="dash")), ("equal_weight", "Equal-weight 500", dict(color=K.REF, width=1.6)), ("spy", "SPY", dict(color=K.REF, width=1.4, dash="dot"))):
        s_ = cv[k].fillna(0)
        fig.add_scatter(x=cv.index, y=(1 + s_).cumprod() * 100, name=name, line=col)
    fig.add_vline(x=pd.Timestamp(T_["tune_end"]), line=dict(color=K.MUTED, dash="dot"))
    fig.update_layout(title="Growth of 100 · right of the line = after the timing rules were set")
    K.show(K.style_fig(fig, 340))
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
    a, b_ = T_["strategy"][per], T_["top25_monthly"][per]
    st.caption(f"In this window, timing returned {a['return_ann']*100:+.1f}% a year with a worst fall of {a['max_dd']*100:.0f}%; "
               f"the simple top-25 rule returned {b_['return_ann']*100:+.1f}% with {b_['max_dd']*100:.0f}%.")
    st.caption(f"Costs {C.ONE_WAY_COST*100:.2f}% each way, cash earns {C.RISK_FREE*100:.0f}%. Chance the Sharpe is real after trying {T_['n_trials']} variants: {T_['deflated_sharpe_prob']*100:.0f}%.")
