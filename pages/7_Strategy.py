import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import strategy_charts as SC
from upa import config as C
from upa import data as D
from upa.strategies import indicators as I
from upa.strategies import intraday_data as ID

K.setup("Strategy")
K.header("Strategy")
OUT = C.DATA / "strategies"
if not (OUT / "results.json").exists():
    st.warning("Not built yet. Run `python scripts/update_intraday.py` then `python scripts/run_strategies.py`.")
    st.stop()


@st.cache_data(show_spinner=False)
def results() -> dict:
    return json.load(open(OUT / "results.json"))


@st.cache_data(show_spinner=False)
def pq(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / name)


@st.cache_data(show_spinner=False)
def daily_bars(t: str) -> pd.DataFrame:
    d = pd.DataFrame({k: D.load(k)[t] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
    return d.rename_axis("dt").reset_index()


@st.cache_data(show_spinner=False)
def intraday_bars(interval: str, t: str) -> pd.DataFrame:
    b = ID.load(interval)
    return b[b["ticker"] == t].drop(columns="ticker").sort_values("dt").reset_index(drop=True)


R = results()
meta = K.meta().set_index("ticker")
name_of = lambda t: t
fmt = lambda x, d=1: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
def nav(items):
    """Jump links to the subheadings below (Streamlit gives every subheader an anchor)."""
    st.markdown(" · ".join(f"[{t}](#{t.lower().replace(' ', '-')})" for t in items))


GOLD_ROW = lambda row: [f"color:{K.GOLD_LIGHT};font-weight:700" if "(ours)" in str(row.iloc[0]) else "" for _ in row]

section = st.segmented_control("Section", ["Intraday", "Long term"], default="Intraday", label_visibility="collapsed")


# =============================================================================== INTRADAY
def intraday():
    I_ = R.get("intraday")
    if not I_:
        st.info("Intraday data not downloaded. Run `python scripts/update_intraday.py`.")
        return
    rs, sp = I_["results"], I_["split"]
    test_start = pd.Timestamp(sp["test_start"])
    top = st.container()
    nav(["Leaderboard", "Strategy detail", "Next session", "Chart"])
    st.caption(f"{I_['universe']} liquid stocks · hourly bars · rules tuned up to {sp['val_end']}, tested {sp['test_start']} to {sp['test_end']} · "
               f"cost {I_['cost_rt']*100:.2f}% per round trip · flat by the close")
    rows = []
    for k, v in rs.items():
        t, tr = v["test"], v["train"]
        verdict = "Beats costs" if (t["avg_net"] or 0) > 0 and t["n"] >= 100 else ("Edge below cost" if (t["avg_gross"] or 0) > 0 else "No edge")
        rows.append({"Strategy": v["name"], "Net / trade %": (t["avg_net"] or 0) * 100, "Before costs %": (t["avg_gross"] or 0) * 100, "Win %": (t["win"] or 0) * 100,
                     "Sharpe": t["sharpe"], "Return / yr %": t["ret_yr"] * 100, "Max DD %": t["max_dd"] * 100, "Trades": t["n"], "Verdict": verdict})
    tb = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
    n_beat = int((tb["Verdict"] == "Beats costs").sum())
    top.info(f"**Start here:** {n_beat} of {len(tb)} intraday strategies beat trading costs on the test period. "
             f"The best made {tb['Before costs %'].max():+.2f}% per trade before costs against {I_['cost_rt']*100:.2f}% of costs. Treat this page as research, not a trading system.")
    st.subheader("Leaderboard")
    K.table(tb.style.apply(GOLD_ROW, axis=1).map(K.gain_style, subset=["Net / trade %", "Return / yr %"]), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%+.2f") for c in ("Net / trade %", "Before costs %", "Return / yr %")} | {"Strategy": st.column_config.TextColumn(width="medium")} |
                 {"Win %": st.column_config.NumberColumn(format="%.0f"), "Sharpe": st.column_config.NumberColumn(format="%.2f"), "Max DD %": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Test period only. Return is unlevered with capital split equally across stocks.")

    st.subheader("Strategy detail")
    key = st.selectbox("Strategy", list(rs), format_func=lambda k: rs[k]["name"], index=list(rs).index(tb.iloc[0]["Strategy"] and next(k for k in rs if rs[k]["name"] == tb.iloc[0]["Strategy"])))
    v = rs[key]
    st.markdown(f"**{v['who']}**  \n{v['rule']}  \n<span style='color:{K.MUTED}'>Chosen on train: {', '.join(f'{a} {b}' for a, b in v['params'].items())} · {v['n_tried']} settings tried</span>", unsafe_allow_html=True)
    t = v["test"]
    c = st.columns(4)
    with c[0]:
        K.kpi("Net / trade", f"{t['avg_net']*100:+.2f}%", f"before costs {t['avg_gross']*100:+.2f}%", K.tone(t["avg_net"]), sub_tone=None)
    with c[1]:
        K.kpi("Win rate", f"{t['win']*100:.0f}%", f"{t['n']:,} trades", None)
    with c[2]:
        K.kpi("Sharpe", f"{t['sharpe']:.2f}", f"train {v['train']['sharpe']:.2f}", K.tone(t["sharpe"]), sub_tone=None)
    with c[3]:
        K.kpi("Return / year", f"{t['ret_yr']*100:+.1f}%", f"worst drop {t['max_dd']*100:.1f}%", K.tone(t["ret_yr"]), sub_tone=None)
    if key == "alpha_ml":
        st.caption(f"Train-period numbers for this model are in-sample (it was fit there). Rank IC on test days: {v['ic_test']:.3f}.")

    rets, trades = pq("in_returns.parquet"), pq("in_trades.parquet")
    tr = trades[trades["strategy"] == key]
    st.plotly_chart(SC.equity({v["name"]: rets[key]}, test_start, hl=v["name"], title="Growth of 100 · cash = flat line"), width="stretch")
    l, r = st.columns(2)
    with l:
        te = tr[tr["date"] >= test_start]
        if len(te):
            st.plotly_chart(SC.trade_hist(te["net"]), width="stretch")
    with r:
        st.plotly_chart(SC.cost_curve(v["cost_sweep"]), width="stretch")
    l, r = st.columns(2)
    with l:
        if len(te):
            st.plotly_chart(SC.time_heatmap(te), width="stretch")
    with r:
        if key == "alpha_ml":
            imp = pd.Series(v["importance"]).sort_values()
            fig = go.Figure(go.Bar(x=imp * 100, y=imp.index, orientation="h", marker_color=K.GOLD))
            fig.update_layout(title="What drives the prediction (% gain)")
            st.plotly_chart(K.style_fig(fig, 300, False), width="stretch")
        elif len(te):
            ex = te["why"].value_counts(normalize=True) * 100
            fig = go.Figure(go.Bar(x=ex.index, y=ex.values, marker_color=[K.RED if i == "stop" else K.GREEN if i == "target" else K.SILVER for i in ex.index],
                                   text=[f"{x:.0f}%" for x in ex.values], textposition="outside"))
            fig.update_layout(title="How trades ended (%)")
            st.plotly_chart(K.style_fig(fig, 300, False), width="stretch")

    # ---- forecast
    st.subheader("Next session")
    plan = pq("in_plan.parquet").set_index("ticker")
    show = pd.DataFrame({"Stock": [name_of(t_) for t_ in plan.index], "Close": plan["close"], "Pivot": plan["P"], "Support 1": plan["S1"], "Resistance 1": plan["R1"],
                         "CPR %": plan["cpr_width_pct"], "CPR rank": plan["cpr_rank"] * 100, "1σ range": [f"{a:,.0f}–{b:,.0f}" for a, b in zip(plan["range_lo"], plan["range_hi"])],
                         "Day type": plan["day_type"], "Daily view": plan["daily_bias"].map(lambda x: "–" if pd.isna(x) else ("bullish" if x >= .8 else ("bearish" if x <= .2 else "neutral")))})
    show.index = plan.index
    pick = st.multiselect("Day type", ["trend day likely", "range day likely", "normal"], default=["trend day likely"])
    K.table(show[plan["day_type"].isin(pick)].sort_values("CPR rank"), hide_index=True,
                 column_config={"Close": st.column_config.NumberColumn(format="$%,.2f"), "Pivot": st.column_config.NumberColumn(format="$%,.2f"),
                                "Support 1": st.column_config.NumberColumn(format="$%,.2f"), "Resistance 1": st.column_config.NumberColumn(format="$%,.2f"),
                                "CPR %": st.column_config.NumberColumn(format="%.2f", help="Central pivot range width as % of price."),
                                "CPR rank": st.column_config.NumberColumn(format="%.0f", help="Where today's CPR width sits in the stock's own last 120 sessions (0 = narrowest). Narrow often means a trending day, wide a range day.")})
    st.caption(f"From the {I_['last_session']} session. Pivots and CPR are the levels many day traders watch. 1σ range uses the 21-day volatility.")
    f = pq("in_fan.parquet").loc[key]
    st.plotly_chart(SC.fan(f, f"If you ran it for 60 more days (edge halved) · cumulative %", "days"), width="stretch")

    # ---- trader chart
    st.subheader("Chart")
    c = st.columns([2, 2, 3])
    tk = c[0].selectbox("Stock", sorted(plan.index, key=name_of), format_func=name_of, key="in_tk")
    iv = c[1].radio("Bars", ["15 min", "1 hour"], horizontal=True)
    ov = c[2].multiselect("Overlays", SC.OVERLAYS, default=["VWAP", "EMA 20/50/200"], key="in_ov")
    c = st.columns([3, 2, 2])
    n_days = c[0].slider("Sessions", 1, 20 if iv == "15 min" else 90, 3 if iv == "15 min" else 15)
    pn = c[1].multiselect("Panels", SC.PANELS, default=["Volume", "RSI"], key="in_pn")
    ha = c[2].toggle("Heikin-Ashi", False, key="in_ha")
    bars = intraday_bars("15m" if iv == "15 min" else "1h", tk)
    days = sorted(bars["dt"].dt.normalize().unique())
    show_days = days[-n_days:]
    warm = bars[bars["dt"].dt.normalize() >= days[max(0, len(days) - n_days - 3)]]           # a few extra sessions so indicators are warm
    view = warm[warm["dt"].dt.normalize() >= show_days[0]]
    lv = None
    if "Pivots / CPR" in ov and len(days) > n_days:
        prev = bars[bars["dt"].dt.normalize() == days[-n_days - 1]]
        p_ = I.pivots(prev["high"].max(), prev["low"].min(), prev["close"].iloc[-1])
        lv = {k: p_[k] for k in ("P", "R1", "S1", "BC", "TC")}
    mk = None
    tt = trades[(trades["strategy"] == key) & (trades["ticker"] == tk) & (trades["date"] >= show_days[0])]
    if len(tt):
        tm = lambda i: pd.to_timedelta([f"{SC.BAR_TIMES[int(b)]}:00" for b in i])
        mk = pd.DataFrame({"t_in": tt["date"].values + tm(tt["e"]), "p_in": tt["entry"].values, "t_out": tt["date"].values + tm(tt["xb"]) + pd.Timedelta(minutes=30),
                           "p_out": tt["exit"].values, "side": tt["side"].values, "net": tt["net"].values})
    fig = SC.candles(view, f"{name_of(tk)} · {iv}", intraday=True, heikin=ha, overlays=[o for o in ov if o != "Pivots / CPR"] + (["VWAP"] if "VWAP" in ov else []),
                     panels=pn, trades=mk, levels=lv)
    st.plotly_chart(fig, width="stretch")
    st.caption("Triangles are this strategy's entries on this stock, crosses its exits. VWAP restarts each day.")


# =============================================================================== LONG TERM
def longterm():
    L_ = R["longterm"]
    rs = L_["results"]
    top = st.container()
    nav(["Leaderboard", "Strategy detail", "Today", "Chart"])
    st.caption(f"Rules tuned on {L_['split']['train']}, tested {L_['split']['test']} · {L_['cost_one_way']*100:.2f}% cost each way · "
               "stocks count only from the day they joined the S&P 500; companies that later left are missing")
    rows = []
    spy_sh = rs["spy"]["stats"]["test"]["sharpe"]
    for k, v in rs.items():
        s = v["stats"]
        te, trn, ho = s.get("test"), s.get("train"), s.get("holdout")
        if not te:
            continue
        verdict = ("Benchmark" if v.get("benchmark") else "Loses money" if te["return_ann"] < 0 else "Below cash" if te["sharpe"] < 0 else "Test only" if trn is None
                   else "Fades" if te["sharpe"] < 0.7 * trn["sharpe"] else "Trails SPY" if te["sharpe"] < spy_sh else "Holds up")
        rows.append({"Strategy": v["name"] + (" (ours)" if v["own"] and "(ours)" not in v["name"] else ""), "Train Sharpe": f"{trn['sharpe']:.2f}" if trn else "–", "Test Sharpe": te["sharpe"],
                     "Return / yr %": te["return_ann"] * 100, "Worst drop %": te["max_dd"] * 100, "2025+ return %": ho["return_ann"] * 100 if ho else np.nan, "Verdict": verdict})
    tb = pd.DataFrame(rows).sort_values("Test Sharpe", ascending=False)
    classic = tb[~tb["Strategy"].str.contains(r"\(ours\)") & (tb["Verdict"] != "Benchmark")]
    best = tb[tb["Verdict"] != "Benchmark"].iloc[0]
    pick = tb[tb["Verdict"] != "Benchmark"]
    top.info(f"**Start here:** {int((pick['Test Sharpe'] > spy_sh + 0.05).sum())} of {len(pick)} strategies clearly beat simply holding SPY on the test years, per unit of risk (Sharpe {spy_sh:.2f}). "
             f"{int((classic['Verdict'] == 'Holds up').sum())} of {len(classic)} classics held up against their own training years. "
             f"Best: {best['Strategy']} ({best['Test Sharpe']:.2f}).")
    st.subheader("Leaderboard")
    K.table(tb.style.apply(GOLD_ROW, axis=1).map(K.gain_style, subset=["Return / yr %", "2025+ return %"]), hide_index=True,
                 column_config={"Strategy": st.column_config.TextColumn(width="medium"), "Test Sharpe": st.column_config.NumberColumn(format="%.2f"),
                                "Return / yr %": st.column_config.NumberColumn(format="%+.1f"), "Worst drop %": st.column_config.NumberColumn(format="%.1f"),
                                "2025+ return %": st.column_config.NumberColumn(format="%+.1f")})
    st.caption("'Fades' = test Sharpe below 70% of train. 'Holds up' also needs to beat SPY. Ours: the model blend was tuned up to Sep 2025, so only the months after that are a clean test.")

    strat = [k for k, v in rs.items() if not v.get("benchmark")]
    st.subheader("Strategy detail")
    key = st.selectbox("Strategy", strat, format_func=lambda k: rs[k]["name"], index=strat.index(next(k for k in strat if rs[k]["name"] == tb.iloc[0]["Strategy"].replace(" (ours)", "")) if any(rs[k]["name"] == tb.iloc[0]["Strategy"].replace(" (ours)", "") for k in strat) else strat[0]), key="lt_sel")
    v = rs[key]
    st.markdown(f"**{v['who']}**  \n{v['rule']}" + (f"  \n<span style='color:{K.MUTED}'>{v['note']}</span>" if v.get("note") else "") +
                (f"  \n<span style='color:{K.MUTED}'>Chosen on train: {', '.join(f'{a} {b}' for a, b in v['params'].items())} · {v['n_tried']} settings tried</span>" if v.get("n_tried") and v["params"] else ""),
                unsafe_allow_html=True)
    te, trn = v["stats"].get("test"), v["stats"].get("train")
    c = st.columns(4)
    with c[0]:
        K.kpi("Return / year", f"{te['return_ann']*100:+.1f}%", f"SPY {rs['spy']['stats']['test']['return_ann']*100:+.1f}%", K.tone(te["return_ann"]))
    with c[1]:
        K.kpi("Sharpe", f"{te['sharpe']:.2f}", f"train {trn['sharpe']:.2f}" if trn else "no train period", K.tone(te["sharpe"]), sub_tone=None)
    with c[2]:
        K.kpi("Worst drop", f"{te['max_dd']*100:.0f}%", f"SPY {rs['spy']['stats']['test']['max_dd']*100:.0f}%", None)
    with c[3]:
        K.kpi("Months up", f"{te['months_up']*100:.0f}%", f"beta {te['beta']:.2f}", None)

    R_ = pq("lt_returns.parquet")
    curves = {v["name"]: R_[key], "Equal-weight 500": R_["ew500"], "SPY": R_["spy"]}
    st.plotly_chart(SC.equity(curves, pd.Timestamp("2022-01-01"), hl=v["name"], title="Growth of 100 (log scale)", height=460, train_start=pd.Timestamp("2017-01-01")), width="stretch")
    st.plotly_chart(SC.monthly_heatmap(R_[key].dropna().loc["2017-01-01":]), width="stretch")

    # ---- forecast
    st.subheader("Today")
    H_ = pq("lt_holdings.parquet")
    h = H_[H_["strategy"] == key].sort_values("weight", ascending=False)
    cl = K.close()
    sig = K.signals_df()
    if h.empty:
        st.info("Holds cash today.")
    else:
        tbl = pd.DataFrame({"Stock": [name_of(t) for t in h["ticker"]], "Weight %": h["weight"].values * 100,
                            "Price": [cl[t].dropna().iloc[-1] if t in cl else np.nan for t in h["ticker"]],
                            "12m %": [(cl[t].dropna().iloc[-1] / cl[t].dropna().iloc[-252] - 1) * 100 if t in cl and cl[t].dropna().size > 252 else np.nan for t in h["ticker"]],
                            "Model view": [sig["signal"].get(t, "–") if len(sig) else "–" for t in h["ticker"]]})
        tbl.index = h["ticker"].values
        K.table(tbl.head(30).style.map(K.signal_style, subset=["Model view"]).map(K.gain_style, subset=["12m %"]), hide_index=True,
                     column_config={"Weight %": st.column_config.NumberColumn(format="%.1f"), "Price": st.column_config.NumberColumn(format="$%,.2f"), "12m %": st.column_config.NumberColumn(format="%+.0f")})
        st.caption(f"What this strategy would hold at the close of {L_['asof']}: {len(h)} stocks. Model view = our daily-model signal for the same stock.")
    fc = v["forecast"]
    st.plotly_chart(SC.fan(pq("lt_fan.parquet").loc[key], "Next 12 months · cumulative % (half of the historical edge)", "trading days", 360), width="stretch")
    st.caption(f"3 months: {fc['p5_3m']*100:+.0f}% to {fc['p95_3m']*100:+.0f}% (median {fc['p50_3m']*100:+.0f}%) · 12 months: {fc['p5_1y']*100:+.0f}% to {fc['p95_1y']*100:+.0f}% "
               f"(median {fc['p50_1y']*100:+.0f}%; {fc['hist_p50_1y']*100:+.0f}% if the full history repeated). Resampled from the strategy's own past returns; not a prediction.")

    # ---- trader chart
    st.subheader("Chart")
    tks = list(h["ticker"]) or sorted(cl.columns)
    c = st.columns([2, 2, 3])
    tk = c[0].selectbox("Stock", tks, format_func=name_of, key="lt_tk")
    months = c[1].select_slider("Window", [3, 6, 12, 24, 36], value=12, format_func=lambda m: f"{m} months")
    ov = c[2].multiselect("Overlays", [o for o in SC.OVERLAYS if o not in ("VWAP",)], default=["EMA 20/50/200", "Donchian 20"], key="lt_ov")
    c = st.columns([5, 2, 2])
    pn = c[0].multiselect("Panels", SC.PANELS, default=["Volume", "RSI", "MACD"], key="lt_pn")
    ha = c[1].toggle("Heikin-Ashi", False, key="lt_ha")
    d = daily_bars(tk)
    start = d["dt"].max() - pd.DateOffset(months=months)
    view = d[d["dt"] >= start - pd.Timedelta(days=330)]                                   # warm-up for the 200-day average
    trs = pq("lt_trades.parquet")
    trs = trs[(trs["strategy"] == key) & (trs["ticker"] == tk) & (trs["entry"] >= start)]
    mk = None
    if len(trs):
        px = d.set_index("dt")["close"]
        nxt = lambda t: px.index[min(px.index.searchsorted(t) + 1, len(px) - 1)]
        mk = pd.DataFrame({"t_in": [nxt(t) for t in trs["entry"]], "p_in": [px[nxt(t)] for t in trs["entry"]], "t_out": trs["exit"].values,
                           "p_out": [px.asof(t) for t in trs["exit"]], "side": 1, "net": trs["ret"].fillna(0).values})
    lv = None
    st.plotly_chart(SC.candles(view, f"{name_of(tk)} · daily", intraday=False, heikin=ha, overlays=ov, panels=pn, trades=mk, levels=lv).update_xaxes(range=[start, d["dt"].max()]), width="stretch")
    st.caption("Triangles mark when this strategy bought the stock, crosses when it sold. The moving averages and Donchian channel need history before the window, so they start already warm.")


if section == "Long term":
    longterm()
else:
    intraday()
