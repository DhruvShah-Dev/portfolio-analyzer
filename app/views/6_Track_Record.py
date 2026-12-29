import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as K
import sim_theme as T
from upa import config as C
from upa import data as D
from upa import evaluate as E
from upa import extra as X
from upa import portfolio as P
from upa import track as TR

K.setup("Track record")
K.header("Track record")


@st.cache_data(show_spinner="Joining predictions to outcomes…")
def joined() -> pd.DataFrame:
    f = C.MODELS / "oos_blend.parquet"                      # the shipped model (LightGBM + deep blend) when available
    return E.load_joined(f if f.exists() else None)


@st.cache_data(ttl=600, show_spinner="Following every call…")
def followed(period: str, limited: bool, _asof: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    calls = pd.read_parquet(TR.FILE if period == "live" else TR.TEST_FILE)
    if period != "live":
        calls = calls[calls["asof"] >= period]
    wide = {k: X.add_to(D.load(k), k) for k in ("open", "high", "low", "close")}
    r = TR.follow(calls, wide, K.market()["SPY"], limited=limited)
    return r["trades"], r["days"], TR.after_calls(calls, wide) if period == "live" else pd.DataFrame()


pc = lambda v: f"{round(v * 100, 1) + 0:+.1f}%"                       # never "-0.0%"


def follow_view():
    periods = {"Live": "live"} if TR.FILE.exists() else {}
    if TR.TEST_FILE.exists():
        periods |= {"Test since 2025": "2025", "Test since 2022": "2022"}
    if not periods:
        st.info("Nothing recorded yet. Run `python scripts/daily.py`.")
        return
    first = list(periods)[0]
    if first == "Live" and len(periods) > 1 and not len(followed("live", False, str(K.close().index[-1]))[0]):
        first = list(periods)[1]                                       # nothing to show live yet
    a, b = st.columns([3, 2], vertical_alignment="center")
    name = a.segmented_control("Period", list(periods), default=first, label_visibility="collapsed", key="trk_period") or first
    limited = K.toggle(b, "Only $100,000 to spend", key="trk_limit", help="Off: every BUY gets its suggested amount, however much money that takes. On: one account of $100,000 buys the best-ranked first until its cash runs out.")
    live = periods[name] == "live"
    trades, days, after = followed(periods[name], limited, str(K.close().index[-1]))
    m = TR.summary({"trades": trades, "days": days}) if len(trades) else {"n": 0}
    if not m["n"]:
        st.info("The first recorded calls have not reached a market opening yet. Come back after the next trading day.")
        return
    K.headline(f"If you had followed every BUY, {days.index[0]:%d %b %Y} to {days.index[-1]:%d %b %Y}", T.rs(m["profit"], True), f"{pc(m['pct'])} on an average buy. Same money in SPY: {pc(m['spy_pct'])}" + (". Behind SPY" if m["pct"] < m["spy_pct"] else ""), T.tone(round(m["profit"])) if m["profit"] < 0 or m["pct"] >= m["spy_pct"] else None,
               "After all charges. A pretend account: no real orders were placed.")
    if live and len(days) < 60:
        st.caption(f"{len(days)} trading day{'s' if len(days) != 1 else ''} so far: far too early to judge. It needs a few months.")
    elif not live:
        st.caption("Pretend past: calls by models that had never seen those years. " + ("" if periods[name] == "2025" else "Some rules were chosen on 2022 to 2024, so trust 2025 onwards more."))
    items = [("Bought", f"{m['n']:,}", None, f"{m['missed']:,} more BUYs were not bought: the price had already run past the 'buy between' range, one share cost too much" + (", or the cash was used up." if limited else ".")),
             ("Still held", f"{m['open']:,}", None), ("Sold at a profit", K.pct(m["won"], 0) if m["sold"] else "None sold yet", None, f"{m['sold']:,} sold."),
             ("Charges", T.rs(m["charges"]), None, "Taxes, fees and the small price slip on every trade. Already taken out of the result."),
             ("Most money used", T.rs(m["most"]), None, "The most that was in the market at one time.")]
    if live and after["mean"].notna().any():
        items += [(f"After {k}", K.pct(after.at[k, "mean"], 1, True), T.tone(after.at[k, "mean"]), f"Average change of all stocks marked {k}, since each call. No charges. {'Should be the highest.' if k == 'BUY' else 'Should be the lowest.' if k == 'SELL' else 'Should be in between.'}")
                  for k in after.index if after.at[k, "mean"] == after.at[k, "mean"]]
    K.facts(items)
    if len(days) >= 5:
        K.show(T.money(days["profit"], None, days["spy"], 0, 340, you="Every BUY"), "Profit so far", key="trk_money")
    bought = trades[trades["paid"].notna()]
    if len(bought) >= 20:
        why = bought.groupby("why")["profit"].agg(["sum", "size"]).reindex([k for k in ("Target", "Time", "Stop", "SELL call", "Holding") if k in set(bought["why"])])
        lab = {"Target": "Hit the target", "Time": "21 days were up", "Stop": "Fell below the stop", "SELL call": "Turned to SELL", "Holding": "Still held"}
        K.show(T.bars([lab[k] for k in why.index][::-1], why["sum"][::-1], [f"{lab[k]}<br>{T.rs(r['sum'], True)} on {int(r['size']):,} buys" for k, r in why[::-1].iterrows()], h=50 * len(why) + 60, prefix="$", horizontal=True), "Where it came from", key="trk_why")
    K.section("Every call")
    c = st.columns([2, 2])
    state = c[0].segmented_control("Show", ["All", "Held", "Sold", "Not bought"], default="All", key="trk_state", label_visibility="collapsed") or "All"
    q = c[1].text_input("Search", key="trk_q", label_visibility="collapsed", placeholder="Search a stock")
    t = trades.sort_values("bought", ascending=False)
    t = t[{"All": t["why"].notna(), "Held": t["why"] == "Holding", "Sold": t["paid"].notna() & (t["why"] != "Holding"), "Not bought": t["paid"].isna()}[state]]
    if q:
        t = t[t["ticker"].str.contains(q.strip(), case=False, regex=False)]
    if "sold" not in t:
        t = t.assign(sold=pd.NaT)
    show = pd.DataFrame({"Stock": t["ticker"], "Bought": t["bought"].where(t["paid"].notna()), "Paid": t["paid"], "Buy price": t["buy_price"], "Target": t["target"], "Stop": t["stop"], "Status": t["why"],
                         "Sold": t["sold"], "Price now / sold": t["sell_price"], "P&L": t["profit"], "P&L %": t["pct"] * 100})
    money = lambda f="$%,.0f", **k: st.column_config.NumberColumn(format=f, **k)
    if show["Sold"].isna().all():
        show = show.drop(columns="Sold")
    K.table(show.head(1000).style.map(K.gain_style, subset=["P&L", "P&L %"]), hide_index=True, column_config={
        "Bought": st.column_config.DateColumn(format="DD MMM YY"), "Sold": st.column_config.DateColumn(format="DD MMM YY"), "Paid": money(help="The Screener's size %, taken of $100,000, in whole shares."), "Buy price": money("$%,.2f"),
        "Target": money("$%,.2f"), "Stop": money("$%,.2f"), "Price now / sold": money("$%,.2f"), "P&L": money("%+,.0f"), "P&L %": money("%+.1f%%"),
        "Status": st.column_config.TextColumn(width="small", help="Target / Stop / SELL call / Time = why it was sold. Too expensive = the price had run past the 'buy between' range, so it was not bought.")})
    if len(show) > 1000:
        st.caption(f"The newest 1,000 of {len(show):,}. Download for all.")
    st.download_button("Download", P.csv_safe(show.round(2)).to_csv(index=False), "screener_calls.csv", "text/csv")
    st.caption("Pretend trades, not advice. Past results do not promise future ones.")


view = st.segmented_control("View", ["Follow every call", "How accurate?"], default="Follow every call", label_visibility="collapsed", key="trk_view") or "Follow every call"
if view == "Follow every call":
    follow_view()
    st.stop()

if not (C.MODELS / "oos_preds.parquet").exists():
    st.warning("Not trained. Run `python scripts/train.py`.")
    st.stop()

df = joined()
H = {"1 week": 5, "1 month": 21, "3 months": 63}
a, b = st.columns([3, 2], vertical_alignment="center")
lab = a.segmented_control("Horizon", list(H), default="1 month", label_visibility="collapsed") or "1 month"
h = H[lab]
hold = K.toggle(b, "Last 12 months only", value=False, help="Predictions made after Dec 2025. Never used to choose or tune models.")
d = df[df.index.get_level_values("date") >= E.HOLDOUT_START] if hold else df

ic = E.ic_stats(d, h)
br = E.band_reliability(d, h, 0.0)
dd = d.dropna(subset=[f"q50_{h}", f"fwd_{h}"])
acc = float(((dd[f"q50_{h}"] > 0) == (dd[f"fwd_{h}"] > 0)).mean())
base = float(max((dd[f"fwd_{h}"] > 0).mean(), 1 - (dd[f"fwd_{h}"] > 0).mean()))
hs = 63 if h == 63 else 21                                                       # BUY / SELL calls are built for one and three months
after = "3 months" if hs == 63 else "1 month"
avg = float(d[f"fwdcs_{hs}"].mean())                                           # returns are measured against the middle stock; re-centre on the average one
sc = E.signal_check(d, hs).set_index("signal").reindex(["BUY", "HOLD", "SELL"])
sc["rel"] = (sc["mean_rel"] - avg) * 100
buy, sell = sc.loc["BUY", "rel"], sc.loc["SELL", "rel"]
good = buy > sell
K.headline(f"{after} after a BUY, compared with the average stock", f"{buy:+.1f}%" if buy == buy else "No BUYs yet", f"After a SELL: {sell:+.1f}%. " + ("BUYs did better, as they should." if good else "BUYs did no better than SELLs."), "up" if good else "down")
lv = E.live_summary(h)
K.facts([("Up or down, called right", K.pct(acc, 0), None, f"Always guessing the commoner direction scores {base * 100:.0f}%. Direction is a weak spot."),
         ("Price landed in range", f"{br['coverage_80'] * 100:.0f}% · aim 80%", None, "How often the price ended inside the range the model gave."),
         ("Evidence", "Solid" if ic["t_nw"] > 2 else "Weak", None, f"Ranking skill {ic['ic']:.3f} (0 = guessing), t = {ic['t_nw']:.1f}. Above 2 is unlikely to be luck."),
         ("Live predictions checked", f"{lv['n']:,}" if lv and lv["n"] else "None yet", None, (f"{lv['pending']:,} logged and waiting. " if lv else "") + "Predictions made after training: the real test.")])

l, r = st.columns(2)
with l:
    K.show(T.bars(sc.index, sc["rel"].fillna(0), [f"{k}<br>{v.rel:+.1f}% vs the average stock<br>{0 if v.n != v.n else int(v.n):,} calls" for k, v in sc.iterrows()], h=320, suffix="%", text=[f"{v:+.1f}%" for v in sc["rel"].fillna(0)]).update_layout(bargap=.45),
           f"{after} after each call", key="calls")
with r:
    t = E.decile_table(d, h)
    rel = (t["mean_rel"] - float(d[f"fwdcs_{h}"].mean())) * 100
    fig = T.bars(t["decile"].astype(int).astype(str), rel, [f"Group {int(k)} of 10<br>{v:+.2f}% vs the average stock" for k, v in zip(t["decile"], rel)], h=320, suffix="%")
    fig.update_xaxes(title="lowest score → highest score", type="category")
    K.show(fig, "Do higher scores do better?", key="deciles")

l, r = st.columns(2)
with l:
    got = [br["below_q10"] * 100, br["coverage_80"] * 100, br["above"] * 100] if "above" in br else [br["below_q10"] * 100, br["coverage_80"] * 100, (1 - br["below_q90"]) * 100]
    x = ["Below range", "Inside range", "Above range"]
    fig = go.Figure()
    fig.add_bar(x=x, y=[10, 80, 10], name="Promised", marker=dict(color=K.FAINT, line_width=0), hovertemplate="Promised %{y:.0f}%<extra></extra>")
    fig.add_bar(x=x, y=got, name="Happened", marker=dict(color=K.MAIN, line_width=0), text=[f"{v:.0f}%" for v in got], textposition="outside", textfont=dict(color=K.TEXT), hovertemplate="Happened %{y:.1f}%<extra></extra>", cliponaxis=False)
    K.style_fig(fig, 320).update_layout(barmode="group", bargap=.35, bargroupgap=.06, hovermode="closest").update_yaxes(ticksuffix="%", range=[0, max(got + [80]) * 1.15])
    K.show(fig, "Did prices stay in range?", key="range")
with r:
    v = E.vol_table(d).dropna()
    if len(v) > 200:
        b_ = v.groupby(pd.qcut(v["pred"], 10, duplicates="drop"), observed=True)[["pred", "actual"]].mean() * 100
        lo, hi = float(b_.min().min()) * .9, float(b_.max().max()) * 1.05
        fig = go.Figure()
        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=K.REF, dash="dot", width=1.4), name="Perfect", hoverinfo="skip")
        fig.add_scatter(x=b_["pred"], y=b_["actual"], mode="markers+lines", marker=dict(size=9, color=K.MAIN), line=dict(color=K.MAIN, width=1.6), name="Model", hovertemplate="Expected %{x:.0f}%<br>Happened %{y:.0f}%<extra></extra>")
        K.style_fig(fig, 320).update_layout(hovermode="closest", legend=dict(y=1.02, yanchor="bottom")).update_xaxes(title="expected yearly swings", ticksuffix="%").update_yaxes(ticksuffix="%")
        K.show(fig, "Did it judge risk right?", key="vol")

by = pd.Series({str(y): E.ic_stats(g, h)["ic"] for y, g in df.groupby("year")}).dropna()
K.show(T.bars(by.index, by.values, [f"{y}: {v:+.3f}" for y, v in by.items()], h=260), "Skill in each year", key="years")
st.caption("Past results, not advice. Companies that left the S&P 500 are missing, which flatters them.")
