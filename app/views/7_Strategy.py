import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import sim_theme as T
import strategy_charts as SC
from upa import config as C
from upa import data as D
from upa.strategies import indicators as I
from upa.strategies import intraday_data as ID
from upa.strategies import summary as SM

K.setup("Strategy")
K.header("Strategy")
OUT = C.DATA / "strategies"
if not (OUT / "results.json").exists():
    st.warning("Not built yet. Run `python scripts/update_intraday.py` then `python scripts/run_strategies.py`.")
    st.stop()


@st.cache_data(ttl=600, show_spinner=False)
def results() -> dict:
    return json.load(open(OUT / "results.json"))


@st.cache_data(ttl=600, show_spinner=False)
def pq(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / name)


@st.cache_data(ttl=600, show_spinner=False)
def daily_bars(t: str) -> pd.DataFrame:
    d = pd.DataFrame({k: D.load(k)[t] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
    return d.rename_axis("dt").reset_index()


@st.cache_data(ttl=600, show_spinner=False)
def intraday_bars(interval: str, t: str) -> pd.DataFrame:
    b = ID.load(interval)
    return b[b["ticker"] == t].drop(columns="ticker").sort_values("dt").reset_index(drop=True)


R = results()
meta = K.meta().set_index("ticker")
name_of = lambda t: f"{meta['symbol'].get(t, t)}"
fmt = lambda x, d=1: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
def nav(items):
    """Jump links to the subheadings below (Streamlit gives every subheader an anchor)."""
    st.markdown(" · ".join(f"[{t}](#{t.lower().replace(' ', '-')})" for t in items))


SHARPE_HELP = "Return above cash per unit of risk. Higher is better; above 1 is good."
OURS_ROW = lambda row: [f"color:{K.MAIN};font-weight:700" if "(ours)" in str(row.iloc[0]) else "" for _ in row]

c_sec, c_det = st.columns([3, 1], vertical_alignment="center")
section = c_sec.segmented_control("Section", ["Long term", "Intraday"], default="Long term", label_visibility="collapsed")
details = K.toggle(c_det, "Show details", key="details", help="Adds the full test results, rules and trading charts.")


# =============================================================================== SIMPLE VIEW
PLAIN = SM.PLAIN
VERDICT_COLOR = {"Beat the market": K.GREEN, "Lost money": K.RED, "Faded since 2025": K.MUTED}
verdict_style = lambda v: f"color:{VERDICT_COLOR.get(v, K.MUTED)};font-weight:700"


def longterm_simple():
    L_ = R["longterm"]
    rs, R_ = L_["results"], pq("lt_returns.parquet")
    start = pd.Timestamp(L_["split"]["test"].split(" to ")[0])
    g = {k: SM.growth(R_[k], start) for k in rs}
    rec = {k: SM.growth(R_[k], SM.RECENT)["final"] for k in rs}
    base, spy = g["ew500"], g["spy"]
    vd = {k: SM.verdict(k, g[k]["final"], rec[k], base["final"], rec["ew500"]) for k in rs if not rs[k].get("benchmark")}
    by_final = lambda ks: sorted(ks, key=lambda k: -g[k]["final"])
    classic, ours = by_final(k for k in vd if not rs[k]["own"]), by_final(k for k in vd if rs[k]["own"])
    count = lambda x: sum(vd[k] == x for k in classic)
    key = st.selectbox("Pick a strategy", classic + ours, format_func=lambda k: rs[k]["name"], key="simple_lt", help="Well-known ways of choosing stocks. Pick one to see what it would have done with $10,000.")
    s = g[key]
    st.markdown(PLAIN.get(key, rs[key]["rule"]))
    beat = vd[key] == "Beat the market"
    K.headline(f"$10,000 since {start:%B %Y}", f"$10,000 → {T.rs(s['final'])}", {"Not a fair test": "Not a fair test: our model was partly built on these years"}.get(vd[key], vd[key]), "up" if beat else "down" if vd[key] == "Lost money" else None)
    K.facts([("All stocks equally", T.rs(base["final"]), None, "The same money spread over every S&P 500 stock."), ("SPY", T.rs(spy["final"]), None),
             ("Worst fall", K.pct(s["fall"], 0), None, f"{T.rs(s['peak'])} fell to {T.rs(s['trough'])}."), ("Since 2025", f"{(rec[key] / 1e4 - 1) * 100:+.0f}%", T.tone(rec[key] - 1e4))])
    name = rs[key]["name"]
    K.show(T.money(s["path"], base["path"], spy["path"], 1e4, you=name, hold_name="All stocks equally"), "Growth of $10,000", key="simple_money")

    K.section("Which ones were worth it?")
    st.caption(f"{count('Beat the market')} of {len(classic)} well-known strategies beat simply holding all stocks equally ({T.rs(base['final'])}). {count('Lost money')} lost money.")
    ks = (classic + ours)[::-1]
    ks = sorted(ks, key=lambda k: g[k]["final"])
    gap = [g[k]["final"] - base["final"] for k in ks]
    K.show(T.bars([rs[k]["name"] for k in ks], gap, [f"{rs[k]['name']}<br>$10,000 became {T.rs(g[k]['final'])}<br>{T.rs(x, True)} vs all stocks equally<br>{vd[k]}<br>{PLAIN.get(k, '')}" for k, x in zip(ks, gap)], color=[K.FAINT if vd[k] == "Not a fair test" else K.GREEN if x > 0 else K.RED for k, x in zip(ks, gap)], h=32 * len(ks) + 60, prefix="$", horizontal=True), key="gaps")

    K.section("Details for each")
    label = {"ew500": "All stocks equally"}
    tb = pd.DataFrame([{"Strategy": label.get(k, rs[k]["name"]), "$10,000 became": T.rs(g[k]["final"]), "Worst fall": g[k]["fall"] * 100,
                        "Since 2025": (rec[k] / 1e4 - 1) * 100, "Verdict": vd.get(k, "For comparison")} for k in ["ew500", "spy"] + classic + ours])
    K.table(tb.style.map(K.gain_style, subset=["Since 2025"]).map(verdict_style, subset=["Verdict"]), hide_index=True,
            column_config={"Worst fall": st.column_config.NumberColumn(format="%.0f%%", help="Biggest drop from a high point."),
                           "Since 2025": st.column_config.NumberColumn(format="%+.0f%%", help="Total change since January 2025."),
                           "Verdict": st.column_config.TextColumn(help="Beat the market = ahead of holding all stocks equally, both overall and since 2025.")})
    st.caption(f"Results up to {pd.Timestamp(L_['asof']):%d %b %Y}, after trading costs, before tax. Companies that left the S&P 500 are missing, which flatters every row except SPY. Past results, not advice.")


def intraday_simple():
    I_ = R.get("intraday")
    if not I_:
        st.info("Intraday data not downloaded. Run `python scripts/update_intraday.py`.")
        return
    rs, sp, cost = I_["results"], I_["split"], I_["cost_rt"] * 1e4
    vd = {k: SM.intraday_verdict(v["test"]["avg_net"], v["test"]["sharpe"], sp["test_start"], sp["test_end"]) for k, v in rs.items()}
    n = sum(x == "Made money" for x in vd.values())
    K.headline("Same-day strategies that clearly made money", f"{n} of {len(rs)}", f"Each trade costs about ${cost:,.0f} per $10,000. Grey = could be luck.")
    tb = pd.DataFrame([{"Strategy": v["name"], "Before costs": (v["test"]["avg_gross"] or 0) * 1e4, "After costs": (v["test"]["avg_net"] or 0) * 1e4,
                        "Verdict": vd[k], "What it does": PLAIN.get(k, v["rule"])} for k, v in rs.items()])
    tb = tb.sort_values("After costs", ascending=False)
    up = tb[::-1]
    fig = T.bars(up["Strategy"], up["After costs"], [f"{a}<br>Before costs {T.rs(b, True)}<br>After costs {T.rs(c, True)}<br>{d}" for a, b, c, d in zip(up["Strategy"], up["Before costs"], up["After costs"], up["Verdict"])], color=[{"Made money": K.GREEN, "Lost money": K.RED}.get(x, K.FAINT) for x in up["Verdict"]], h=34 * len(up) + 90, prefix="$", horizontal=True)
    fig.data[0].update(name="After costs", showlegend=False)
    fig.add_scatter(x=up["Before costs"], y=up["Strategy"], mode="markers", name="Before costs", marker=dict(size=10, color=K.BG, line=dict(color=K.MAIN, width=2)), hoverinfo="skip")
    lo, hi = min(up["After costs"].min(), up["Before costs"].min(), 0), max(up["After costs"].max(), up["Before costs"].max(), 0)
    fig.update_layout(showlegend=True, legend=dict(y=1.02, yanchor="bottom")).update_xaxes(range=[lo * 1.08, hi + (hi - lo) * .08], **T._dollar_axis(lo * 1.08, hi + (hi - lo) * .08))
    K.show(fig, "Average result of a $10,000 trade", key="in_bars")
    K.section("Details for each")
    dollar = lambda x: f"{'+' if x > 0 else '-' if x < 0 else ''}${abs(x):,.0f}"
    K.table(tb.style.map(K.gain_style, subset=["Before costs", "After costs"]).format(dollar, subset=["Before costs", "After costs"])
            .map(lambda v: f"color:{K.GREEN if v == 'Made money' else K.RED if v == 'Lost money' else K.MUTED};font-weight:700", subset=["Verdict"]), hide_index=True,
            column_config={"What it does": st.column_config.TextColumn(width="large"), "Before costs": st.column_config.Column(help="Average result of one $10,000 trade."),
                           "After costs": st.column_config.Column(help="Average result of one $10,000 trade, after charges."),
                           "Verdict": st.column_config.TextColumn(help="Could be luck = a profit too small to tell apart from chance.")})
    st.caption(f"Average result per $10,000 trade, {pd.Timestamp(sp['test_start']):%d %b %Y} to {pd.Timestamp(sp['test_end']):%d %b %Y}. Past results, not advice.")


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
        sv = SM.intraday_verdict(t["avg_net"], t["sharpe"], sp["test_start"], sp["test_end"])
        verdict = {"Made money": "Beats costs", "Could be luck": "Could be luck"}.get(sv) or ("Edge below cost" if (t["avg_gross"] or 0) > 0 else "No edge")
        rows.append({"key": k, "Strategy": v["name"], "Net / trade %": (t["avg_net"] or 0) * 100, "Before costs %": (t["avg_gross"] or 0) * 100, "Win %": (t["win"] or 0) * 100,
                     "Sharpe": t["sharpe"], "Return / yr %": t["ret_yr"] * 100, "Max DD %": t["max_dd"] * 100, "Trades": t["n"], "Verdict": verdict})
    tb = pd.DataFrame(rows).set_index("key").sort_values("Sharpe", ascending=False)
    n_beat = int((tb["Verdict"] == "Beats costs").sum())
    top.info(f"**Start here:** {n_beat} of {len(tb)} intraday strategies clearly beat trading costs on the test period. "
             f"The best made {tb['Before costs %'].max():+.2f}% per trade before costs against {I_['cost_rt']*100:.2f}% of costs. Treat this page as research, not a trading system.")
    K.section("Leaderboard", anchor=None)
    K.table(tb.style.apply(OURS_ROW, axis=1).map(K.gain_style, subset=["Net / trade %", "Return / yr %"]), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%+.2f") for c in ("Net / trade %", "Before costs %", "Return / yr %")} | {"Strategy": st.column_config.TextColumn(width="medium")} |
                 {"Win %": st.column_config.NumberColumn(format="%.0f"), "Sharpe": st.column_config.NumberColumn(format="%.2f", help=SHARPE_HELP), "Max DD %": st.column_config.NumberColumn(format="%.1f", help="Biggest drop from a high point."),
                  "Verdict": st.column_config.TextColumn(help="Could be luck = profit too small to tell from chance. Edge below cost = right on average, but charges ate the profit. No edge = lost even before charges.")})
    st.caption("Test period only. Return is unlevered with capital split equally across stocks.")

    K.section("Strategy detail", anchor=None)
    key = st.selectbox("Strategy", list(rs), format_func=lambda k: rs[k]["name"], index=list(rs).index(tb.index[0]))
    v = rs[key]
    st.markdown(f"**{v['who']}**  \n{v['rule']}  \n<span style='color:{K.MUTED}'>Chosen on train: {', '.join(f'{a} {b}' for a, b in v['params'].items())} · {v['n_tried']} settings tried</span>", unsafe_allow_html=True)
    t = v["test"]
    c = st.columns(4)
    with c[0]:
        K.kpi("Net / trade", f"{t['avg_net']*100:+.2f}%", f"before costs {t['avg_gross']*100:+.2f}%", K.tone(t["avg_net"]), sub_tone=None)
    with c[1]:
        K.kpi("Win rate", f"{t['win']*100:.0f}%", f"{t['n']:,} trades", None, help="Share of trades that made money.")
    with c[2]:
        K.kpi("Sharpe", f"{t['sharpe']:.2f}", f"train {v['train']['sharpe']:.2f}", K.tone(t["sharpe"]), sub_tone=None)
    with c[3]:
        K.kpi("Return / year", f"{t['ret_yr']*100:+.1f}%", f"worst drop {t['max_dd']*100:.1f}%", K.tone(t["ret_yr"]), sub_tone=None)
    if key == "alpha_ml":
        st.caption(f"Train-period numbers for this model are in-sample (it was fit there). Rank IC on test days: {v['ic_test']:.3f}.")

    rets, trades = pq("in_returns.parquet"), pq("in_trades.parquet")
    tr = trades[trades["strategy"] == key]
    K.show(SC.equity({v["name"]: rets[key]}, test_start, hl=v["name"], title="Growth of 100 · cash = flat line"))
    l, r = st.columns(2)
    with l:
        te = tr[tr["date"] >= test_start]
        if len(te):
            K.show(SC.trade_hist(te["net"]))
    with r:
        K.show(SC.cost_curve(v["cost_sweep"]))
    l, r = st.columns(2)
    with l:
        if len(te):
            K.show(SC.time_heatmap(te))
    with r:
        if key == "alpha_ml":
            imp = pd.Series(v["importance"]).sort_values()
            fig = go.Figure(go.Bar(x=imp * 100, y=imp.index, orientation="h", marker_color=K.REF))
            fig.update_layout(title="What drives the prediction (% gain)")
            K.show(K.style_fig(fig, 300, False))
        elif len(te):
            ex = te["why"].value_counts(normalize=True) * 100
            fig = go.Figure(go.Bar(x=ex.index, y=ex.values, marker_color=[K.RED if i == "stop" else K.GREEN if i == "target" else K.REF for i in ex.index],
                                   text=[f"{x:.0f}%" for x in ex.values], textposition="outside"))
            fig.update_layout(title="How trades ended (%)")
            K.show(K.style_fig(fig, 300, False))

    # ---- forecast
    K.section("Next session", anchor=None)
    plan = pq("in_plan.parquet").set_index("ticker")
    show = pd.DataFrame({"Stock": [name_of(t_) for t_ in plan.index], "Close": plan["close"], "Pivot": plan["P"], "Support 1": plan["S1"], "Resistance 1": plan["R1"],
                         "CPR %": plan["cpr_width_pct"], "CPR rank": plan["cpr_rank"] * 100, "1σ range": [f"{a:,.0f}–{b:,.0f}" for a, b in zip(plan["range_lo"], plan["range_hi"])],
                         "Day type": plan["day_type"], "Daily view": plan["daily_bias"].map(lambda x: "–" if pd.isna(x) else ("bullish" if x >= .8 else ("bearish" if x <= .2 else "neutral")))})
    show.index = plan.index
    pick = st.multiselect("Day type", ["trend day likely", "range day likely", "normal"], default=["trend day likely"], help="Trend day = the price may keep going one way. Range day = it may move back and forth.")
    K.table(show[plan["day_type"].isin(pick)].sort_values("CPR rank"), hide_index=True,
                 column_config={"Close": st.column_config.NumberColumn(format="$%,.2f"), "Pivot": st.column_config.NumberColumn(format="$%,.2f"),
                                "Support 1": st.column_config.NumberColumn(format="$%,.2f"), "Resistance 1": st.column_config.NumberColumn(format="$%,.2f"),
                                "CPR %": st.column_config.NumberColumn(format="%.2f", help="Central pivot range width as % of price."),
                                "1σ range": st.column_config.TextColumn(help="Where the price should end about 2 days out of 3."),
                                "CPR rank": st.column_config.NumberColumn(format="%.0f", help="Where today's CPR width sits in the stock's own last 120 sessions (0 = narrowest). Narrow often means a trending day, wide a range day.")})
    st.caption(f"From the {I_['last_session']} session. Pivots and CPR are the levels many day traders watch. 1σ range uses the 21-day volatility.")
    f = pq("in_fan.parquet").loc[key]
    K.show(SC.fan(f, f"If you ran it for 60 more days (edge halved) · cumulative %", "days"))

    # ---- trader chart
    K.section("Chart", anchor=None)
    c = st.columns([2, 2, 3])
    tk = c[0].selectbox("Stock", sorted(plan.index, key=name_of), format_func=name_of, key="in_tk")
    iv = c[1].radio("Bars", ["15 min", "1 hour"], horizontal=True)
    ov = c[2].multiselect("Overlays", SC.OVERLAYS, default=["VWAP", "EMA 20/50/200"], key="in_ov", help="Lines drawn on the price. EMA = average price of the last 20, 50 or 200 bars. VWAP = the day's average price.")
    c = st.columns([3, 2, 2])
    n_days = c[0].slider("Sessions", 1, 20 if iv == "15 min" else 90, 3 if iv == "15 min" else 15)
    pn = c[1].multiselect("Panels", SC.PANELS, default=["Volume", "RSI"], key="in_pn", help="Extra charts under the price. Volume = shares traded. RSI = above 70 may be overheated, below 30 oversold. MACD = is the trend speeding up?")
    ha = K.toggle(c[2], "Heikin-Ashi", False, key="in_ha", help="Smoother candles that make trends easier to see. Prices shown are averages, not real trades.")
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
    K.show(fig)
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
        rows.append({"key": k, "Strategy": v["name"] + (" (ours)" if v["own"] and "(ours)" not in v["name"] else ""), "Train Sharpe": f"{trn['sharpe']:.2f}" if trn else "–", "Test Sharpe": te["sharpe"],
                     "Return / yr %": te["return_ann"] * 100, "Worst drop %": te["max_dd"] * 100, "2025+ return %": ho["return_ann"] * 100 if ho else np.nan, "Verdict": verdict})
    tb = pd.DataFrame(rows).set_index("key").sort_values("Test Sharpe", ascending=False)
    classic = tb[~tb["Strategy"].str.contains(r"\(ours\)") & (tb["Verdict"] != "Benchmark")]
    best = tb[tb["Verdict"] != "Benchmark"].iloc[0]
    pick = tb[tb["Verdict"] != "Benchmark"]
    top.info(f"**Start here:** {int((pick['Test Sharpe'] > spy_sh + 0.05).sum())} of {len(pick)} strategies clearly beat simply holding SPY on the test years, per unit of risk (Sharpe {spy_sh:.2f}). "
             f"{int((classic['Verdict'] == 'Holds up').sum())} of {len(classic)} classics held up against their own training years. "
             f"Best: {best['Strategy']} ({best['Test Sharpe']:.2f}).")
    K.section("Leaderboard", anchor=None)
    K.table(tb.style.apply(OURS_ROW, axis=1).map(K.gain_style, subset=["Return / yr %", "2025+ return %"]), hide_index=True,
                 column_config={"Strategy": st.column_config.TextColumn(width="medium"), "Test Sharpe": st.column_config.NumberColumn(format="%.2f", help=SHARPE_HELP),
                                "Return / yr %": st.column_config.NumberColumn(format="%+.1f"), "Worst drop %": st.column_config.NumberColumn(format="%.1f", help="Biggest drop from a high point."),
                                "Verdict": st.column_config.TextColumn(help="Holds up = did about as well on new years as on the years it was tuned on, and beat SPY. Fades = did much worse. Trails SPY = less return for its risk than SPY. Below cash = less than money in the bank."),
                                "2025+ return %": st.column_config.NumberColumn(format="%+.1f")})
    st.caption("'Fades' = test Sharpe below 70% of train. 'Holds up' also needs to beat SPY. Ours: the model blend was tuned up to Sep 2025, so only the months after that are a clean test.")

    strat = [k for k, v in rs.items() if not v.get("benchmark")]
    K.section("Strategy detail", anchor=None)
    key = st.selectbox("Strategy", strat, format_func=lambda k: rs[k]["name"], index=strat.index(classic.index[0]), key="lt_sel")
    v = rs[key]
    st.markdown(f"**{v['who']}**  \n{v['rule']}" + (f"  \n<span style='color:{K.MUTED}'>{v['note']}</span>" if v.get("note") else "") +
                (f"  \n<span style='color:{K.MUTED}'>Chosen on train: {', '.join(f'{a} {b}' for a, b in v['params'].items())} · {v['n_tried']} settings tried</span>" if v.get("n_tried") and v["params"] else ""),
                unsafe_allow_html=True)
    te, trn = v["stats"].get("test"), v["stats"].get("train")
    c = st.columns(4)
    with c[0]:
        K.kpi("Return / year", f"{te['return_ann']*100:+.1f}%", f"SPY {rs['spy']['stats']['test']['return_ann']*100:+.1f}%", K.tone(te["return_ann"]), sub_tone=None)
    with c[1]:
        K.kpi("Sharpe", f"{te['sharpe']:.2f}", f"train {trn['sharpe']:.2f}" if trn else "no train period", K.tone(te["sharpe"]), sub_tone=None, help=SHARPE_HELP)
    with c[2]:
        K.kpi("Worst drop", f"{te['max_dd']*100:.0f}%", f"SPY {rs['spy']['stats']['test']['max_dd']*100:.0f}%", None, help="Biggest fall from a high point.")
    with c[3]:
        K.kpi("Months up", f"{te['months_up']*100:.0f}%", f"beta {te['beta']:.2f}", None, help="Share of months that ended higher. Beta: how far it moves when SPY moves 1%.")

    R_ = pq("lt_returns.parquet")
    curves = {v["name"]: R_[key], "Equal-weight 500": R_["ew500"], "SPY": R_["spy"]}
    K.show(SC.equity(curves, pd.Timestamp("2022-01-01"), hl=v["name"], title="Growth of 100 (log scale)", height=460, train_start=pd.Timestamp("2017-01-01")))
    K.show(SC.monthly_heatmap(R_[key].dropna().loc["2017-01-01":]))

    # ---- forecast
    K.section("Today", anchor=None)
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
    K.show(SC.fan(pq("lt_fan.parquet").loc[key], "Next 12 months · cumulative % (half of the historical edge)", "trading days", 360))
    st.caption(f"3 months: {fc['p5_3m']*100:+.0f}% to {fc['p95_3m']*100:+.0f}% (median {fc['p50_3m']*100:+.0f}%) · 12 months: {fc['p5_1y']*100:+.0f}% to {fc['p95_1y']*100:+.0f}% "
               f"(median {fc['p50_1y']*100:+.0f}%; {fc['hist_p50_1y']*100:+.0f}% if the full history repeated). Resampled from the strategy's own past returns; not a prediction.")

    # ---- trader chart
    K.section("Chart", anchor=None)
    tks = list(h["ticker"]) or sorted(cl.columns)
    c = st.columns([2, 2, 3])
    tk = c[0].selectbox("Stock", tks, format_func=name_of, key="lt_tk")
    months = c[1].select_slider("Window", [3, 6, 12, 24, 36], value=12, format_func=lambda m: f"{m} months")
    ov = c[2].multiselect("Overlays", [o for o in SC.OVERLAYS if o not in ("VWAP",)], default=["EMA 20/50/200", "Donchian 20"], key="lt_ov", help="Lines drawn on the price. EMA = average price of the last 20, 50 or 200 days. Donchian = highest and lowest price of the last 20 days.")
    c = st.columns([5, 2, 2])
    pn = c[0].multiselect("Panels", SC.PANELS, default=["Volume", "RSI", "MACD"], key="lt_pn", help="Extra charts under the price. Volume = shares traded. RSI = above 70 may be overheated, below 30 oversold. MACD = is the trend speeding up?")
    ha = K.toggle(c[1], "Heikin-Ashi", False, key="lt_ha", help="Smoother candles that make trends easier to see. Prices shown are averages, not real trades.")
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
    K.show(SC.candles(view, f"{name_of(tk)} · daily", intraday=False, heikin=ha, overlays=ov, panels=pn, trades=mk, levels=lv).update_xaxes(range=[start, d["dt"].max()]))
    st.caption("Triangles mark when this strategy bought the stock, crosses when it sold. The moving averages and Donchian channel need history before the window, so they start already warm.")


if section == "Intraday":
    view = intraday if details else intraday_simple
else:
    view = longterm if details else longterm_simple
view()
