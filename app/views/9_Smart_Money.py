"""Smart Money: multi-fund consensus, quarter-over-quarter moves, insider overlap."""
import pandas as pd
import plotly.express as px
import streamlit as st

import common as K
from common import page
from upa.lab import hedgefunds as hf
from upa.lab import insiders

page("Smart Money", "SEC 13F (funds, quarterly, up to 45 days late) and Form 4 (insiders, within 2 days).")

funds = st.multiselect("Funds", list(hf.FUNDS), default=list(hf.FUNDS)[:4])
go = st.button("Load latest two quarters", disabled=not funds)

if go:
    data, errs = {}, []
    bar = st.progress(0.0)
    try:
        umap = hf.mapping_universe()
        for k, name in enumerate(funds):
            bar.progress(k / len(funds), text=name)
            try:
                f = hf.list_13f(hf.FUNDS[name], 2)
                cur = hf.map_to_tickers(hf.fetch_13f(hf.FUNDS[name], f.iloc[0]["acc"]), umap)
                prev = hf.fetch_13f(hf.FUNDS[name], f.iloc[1]["acc"]) if len(f) > 1 else None
                data[name] = dict(cur=cur, prev=prev, period=f.iloc[0]["period"], filed=f.iloc[0]["filed"])
            except PermissionError as e:
                st.error(K.md(str(e))); break
            except Exception as e:  # noqa: BLE001
                errs.append(f"{name}: {e}")
    finally:
        bar.empty()
    for e in errs:
        st.warning(e)
    st.session_state["smart"] = data

data = st.session_state.get("smart")
if not data:
    st.info("Pick funds and load. The first load downloads from SEC EDGAR.")
    st.stop()

tab_cons, tab_chg, tab_ins = st.tabs(["What they share", "What changed", "Insiders too"])

# --------------------------------------------------------------- consensus
with tab_cons:
    top_n = st.slider("Biggest holdings of each fund to compare", 10, 100, 30, key="cons_n")
    frames = []
    for name, d in data.items():
        t = d["cur"].head(top_n).copy()
        t["Fund"] = name
        frames.append(t)
    allp = pd.concat(frames)
    allp["Key"] = allp["Ticker"].fillna(allp["Issuer"])
    g = allp.groupby("Key").agg(Name=("Issuer", "first"), Funds=("Fund", "nunique"),
                                AvgWeight=("Weight", "mean"), Held_by=("Fund", lambda s: ", ".join(sorted(set(s))))).reset_index()
    g = g.sort_values(["Funds", "AvgWeight"], ascending=False).reset_index(drop=True)
    K.section("Most widely held")
    K.table(g.head(25).rename(columns={"Key": "Stock", "AvgWeight": "Average share", "Held_by": "Held by"}).style.format({"Average share": "{:.2%}"}))
    if len(data) > 1:
        names = list(data)
        mat = pd.DataFrame(index=names, columns=names, dtype=float)
        sets = {n: set(d["cur"].head(top_n)["Cusip"]) for n, d in data.items()}
        for a in names:
            for b in names:
                mat.loc[a, b] = len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1)
        K.chart(px.imshow(mat, text_auto=".0%", color_continuous_scale=K.SHADES, zmin=0, zmax=1,
                                  title="How alike the funds are"))

# ----------------------------------------------------------------- changes
with tab_chg:
    pick = st.selectbox("Fund", list(data))
    d = data[pick]
    if d["prev"] is None:
        st.info("No earlier filing found.")
    else:
        ch = hf.quarter_changes(d["cur"], d["prev"])
        st.caption(f"Filed {d['filed']} for quarter ending {d['period']} vs the prior quarter.")
        K.facts([(a.title(), f"{int((ch['Action'] == a).sum()):,}", None) for a in ("NEW", "ADDED", "TRIMMED", "EXITED")])
        act = st.multiselect("Show", ["NEW", "ADDED", "TRIMMED", "EXITED", "HELD"], default=["NEW", "ADDED", "TRIMMED", "EXITED"])
        show = ch[ch["Action"].isin(act)].head(40)
        K.table(show[["Issuer", "Action", "Shares", "Prev Shares", "Share change %", "Weight", "Weight change (pp)"]]
                     .style.format({"Shares": "{:,.0f}", "Prev Shares": "{:,.0f}", "Share change %": "{:+.0%}",
                                    "Weight": "{:.2%}", "Weight change (pp)": "{:+.2f}"}))

# ----------------------------------------------------------------- insiders
with tab_ins:
    st.caption("Stocks a fund added or opened, with officers or directors buying on the open market.")
    days = st.slider("Insider window (days)", 30, 180, 90)
    cap = st.slider("Max tickers to check", 5, 40, 15, help="Each ticker needs several SEC requests.")
    if st.button("Scan insiders"):
        buys = {}
        for name, d in data.items():
            if d["prev"] is None:
                continue
            ch = hf.quarter_changes(d["cur"], d["prev"])
            ch = ch[ch["Action"].isin(["NEW", "ADDED"])].merge(d["cur"][["Cusip", "Ticker"]], on="Cusip", how="left")
            for r in ch.dropna(subset=["Ticker"]).head(30).itertuples():
                buys.setdefault(r.Ticker, set()).add(name)
        cand = sorted(buys, key=lambda t: -len(buys[t]))[:cap]
        if not cand:
            st.info("No fund additions with matched tickers.")
        else:
            try:
                with st.spinner(f"Checking {len(cand)} tickers"):
                    ia = insiders.insider_activity(cand, days)
                ia["Funds adding"] = ia["Ticker"].map(lambda t: len(buys[t]))
                ia["Signal"] = (ia["Net officer/director ($)"] > 0) & (ia["Funds adding"] >= 1)
                st.session_state["insider"] = ia.sort_values(["Signal", "Funds adding", "Net officer/director ($)"], ascending=False)
            except PermissionError as e:
                st.error(K.md(str(e)))
            except Exception as e:  # noqa: BLE001
                st.error(K.md(f"Insider scan failed: {e}"))
    ia = st.session_state.get("insider")
    if ia is not None:
        money = {c: "${:,.0f}" for c in ia.columns if "($)" in c}
        K.table(ia.style.format(money))
        st.caption("Signal: officers/directors net buyers and a fund added. 10%-holder columns are large "
                   "investors, a different signal. A screen, not a backtested strategy.")
