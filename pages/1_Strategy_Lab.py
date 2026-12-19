"""Strategy Lab: strategy grid (permutations) + hedge-fund clone backtest with filing lag."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import hedgefunds as hf
import metrics as m
import universe as uni
from common import get_portfolio, page
from data import load_prices, load_universe_prices

page("Strategy Lab")
P = get_portfolio()
rf = P["rf"]

tab_grid, tab_clone = st.tabs(["Strategy grid", "Hedge-fund clone backtest"])

# ------------------------------------------------------------------ grid
with tab_grid:
    st.caption("Tests every combination below. Each strategy uses only past data (walk-forward).")
    c1, c2, c3 = st.columns(3)
    years = c1.slider("History (years)", 4, 12, 7)
    lookback = c2.select_slider("Estimation lookback (days)", [126, 252, 504], 252)
    universes_sel = c3.multiselect("Universes", ["My portfolio", "S&P 100 (sample of 30)", "S&P 100 (all)"],
                                   default=["My portfolio", "S&P 100 (sample of 30)"])
    methods = st.multiselect("Weighting methods", bt.METHODS,
                             default=["Equal weight", "Inverse volatility", "HRP",
                                      "Momentum (top third)", "Min variance", "Max Sharpe"])
    d1, d2, d3 = st.columns(3)
    rebs = d1.multiselect("Rebalance", list(bt.REBALANCES), default=["Monthly", "Quarterly", "Yearly"])
    caps = d2.multiselect("Max weight per stock", ["5%", "10%", "25%", "No cap"], default=["10%", "No cap"])
    costs = d3.multiselect("Trading cost (bps per trade)", [0, 5, 10, 25], default=[0, 10])
    cap_vals = [1.0 if c == "No cap" else int(c[:-1]) / 100 for c in caps]
    n_combo = len(universes_sel) * len(methods) * len(rebs) * len(cap_vals) * len(costs)
    too_many = n_combo > 200
    st.caption(f"{n_combo} runs" + (" (max 200: remove some options). " if too_many else ". ")
               + "'My portfolio' is chosen with hindsight; the S&P 100 sample is the fairer test.")

    if st.button("Run grid", type="primary", disabled=n_combo == 0 or too_many):
        start = date.today() - timedelta(days=int(years * 365.25))
        try:
            with st.spinner("Loading prices..."):
                bench_px = load_prices(["SPY"], start)["SPY"]
                u = {}
                if "My portfolio" in universes_sel:
                    u["My portfolio"] = load_prices(P["tickers"], start)
                if any(x.startswith("S&P 100") for x in universes_sel):
                    cons = uni.get_constituents("S&P 100")["Ticker"].tolist()
                    allpx = load_universe_prices(cons, start)
                    if "S&P 100 (all)" in universes_sel:
                        u["S&P 100 (all)"] = allpx
                    if "S&P 100 (sample of 30)" in universes_sel:
                        pick = sorted(np.random.default_rng(7).choice(allpx.columns, min(30, allpx.shape[1]), replace=False))
                        u["S&P 100 (sample of 30)"] = allpx[pick]
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not load data: {e}")
            st.stop()
        bar = st.progress(0.0)
        bench_r = m.daily_returns(bench_px.to_frame("SPY"))["SPY"]
        res = bt.run_grid(u, methods, rebs, cap_vals, costs, rf, lookback, bench_r,
                          progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
        bar.empty()
        if res.empty:
            st.warning("No strategies could be run (not enough history?).")
        else:
            first = next(iter(u.values())).index[lookback + 1]
            br = bench_r.loc[first:]
            st.session_state["grid"] = dict(res=res, bench=bt.stats_row(br, None, rf), since=first)

    g = st.session_state.get("grid")
    if g:
        res = g["res"]
        st.subheader("Heatmap")
        h1, h2, h3, h4 = st.columns(4)
        metric = h1.selectbox("Metric", ["Sharpe", "CAGR", "Max drawdown", "Volatility", "Turnover/yr"])
        uni_pick = h2.selectbox("Universe", sorted(res["Universe"].unique()))
        cap_pick = h3.selectbox("Cap", sorted(res["Cap"].unique()), format_func=lambda c: "No cap" if c >= 1 else f"{c:.0%}")
        cost_pick = h4.selectbox("Cost (bps)", sorted(res["Cost (bps)"].unique()))
        sub = res[(res["Universe"] == uni_pick) & (res["Cap"] == cap_pick) & (res["Cost (bps)"] == cost_pick)]
        if not sub.empty:
            pv = sub.pivot_table(index="Method", columns="Rebalance", values=metric)
            pv = pv[[c for c in bt.REBALANCES if c in pv.columns]]
            st.plotly_chart(px.imshow(pv, text_auto=".2f", aspect="auto",
                                      color_continuous_scale="RdYlGn" if metric != "Volatility" else "RdYlGn_r",
                                      title=f"{metric}: {uni_pick}"), width="stretch")
        st.subheader("Leaderboard vs SPY")
        b = g["bench"]
        st.caption(f"SPY over the same window (from {g['since']:%Y-%m-%d}): CAGR {b['CAGR']:.1%}, "
                   f"Sharpe {b['Sharpe']:.2f}, max drawdown {b['Max drawdown']:.1%}.")
        board = res.sort_values("Sharpe", ascending=False).head(25).copy()
        board["Beats SPY (Sharpe)"] = board["Sharpe"] > b["Sharpe"]
        st.dataframe(board.style.format({"Cap": "{:.0%}", "Return": "{:.1%}", "CAGR": "{:.1%}",
                                         "Volatility": "{:.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}",
                                         "Turnover/yr": "{:.1f}", "Beta": "{:.2f}"}), width="stretch")
        beat = (res["Sharpe"] > b["Sharpe"]).mean()
        st.info(f"{beat:.0%} of {len(res)} strategies beat SPY on Sharpe. The top rows are partly luck.")
        st.download_button("Download results (CSV)", res.to_csv(index=False), "strategy_grid.csv")

# ------------------------------------------------------------------ clone
with tab_clone:
    st.caption("Copy a fund's 13F portfolio when it becomes public (up to 45 days after quarter end), "
               "versus at quarter end, which is impossible.")
    c1, c2, c3, c4 = st.columns(4)
    fund = c1.selectbox("Fund", list(hf.FUNDS), key="clone_fund")
    nq = c2.slider("Quarters of history", 4, 16, 8)
    topk = c3.slider("Copy top N holdings", 5, 30, 10)
    cost = c4.select_slider("Cost (bps/trade)", [0, 5, 10, 25], 5)

    if st.button("Run clone backtest", type="primary"):
        try:
            cik = hf.FUNDS[fund]
            with st.spinner("Fetching filings from SEC EDGAR"):
                filings = hf.list_13f(cik, nq).iloc[::-1].reset_index(drop=True)   # oldest first
                umap = hf.mapping_universe()
                sched_real, sched_naive, cov_rows = [], [], []
                for f in filings.itertuples():
                    h = hf.map_to_tickers(hf.fetch_13f(cik, f.acc), umap)
                    top = h.head(topk * 3)
                    ok = top.dropna(subset=["Ticker"]).drop_duplicates("Ticker").head(topk)
                    cov_rows.append({"Period": f.period, "Filed": f.filed,
                                     "Mapped % of top holdings": ok["Weight"].sum() / max(h.head(topk)["Weight"].sum(), 1e-9),
                                     "Positions": len(h), "Copied": len(ok)})
                    if ok.empty:
                        continue
                    w = pd.Series((ok["Weight"] / ok["Weight"].sum()).values, index=ok["Ticker"].values)
                    sched_real.append((pd.Timestamp(f.filed), w))
                    sched_naive.append((pd.Timestamp(f.period) + pd.Timedelta(days=1), w))
            if not sched_real:
                st.error("No holdings could be matched to tickers."); st.stop()
            alltk = sorted({t for _, w in sched_real for t in w.index} | {"SPY"})
            t0 = (min(d for d, _ in sched_naive) - pd.Timedelta(days=10)).date()
            with st.spinner("Loading prices..."):
                px_ = load_universe_prices(alltk, t0, max_missing=0.30)
            rr, to_r = bt.run_schedule(px_, sched_real, cost)
            rn, to_n = bt.run_schedule(px_, sched_naive, cost)
            spy = m.daily_returns(px_[["SPY"]])["SPY"]
            lo = rr.index[0]
            rn, spy_r = rn.loc[lo:], spy.loc[lo:]
            st.session_state["clone"] = dict(real=rr.loc[lo:], naive=rn, spy=spy_r, turnover=to_r, turnover_naive=to_n,
                                             cov=pd.DataFrame(cov_rows), fund=fund)
        except PermissionError as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"Clone backtest failed: {e}")

    c = st.session_state.get("clone")
    if c:
        curves = pd.DataFrame({"Copy on filing date (realistic)": m.cumulative(c["real"]),
                               "Copy at quarter end (look-ahead)": m.cumulative(c["naive"]),
                               "SPY": m.cumulative(c["spy"])})
        st.plotly_chart(px.line(curves, title=f"{c['fund']}: growth of $1"), width="stretch")
        rows = {k: bt.stats_row(v, c["spy"], rf, c["turnover"] if k.startswith("Copy on") else
                        (c.get("turnover_naive", np.nan) if k.startswith("Copy at") else np.nan))
                for k, v in [("Copy on filing date (realistic)", c["real"]),
                             ("Copy at quarter end (look-ahead)", c["naive"]), ("SPY", c["spy"])]}
        st.dataframe(pd.DataFrame(rows).T.style.format({
            "Return": "{:.1%}", "CAGR": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
            "Max drawdown": "{:.1%}", "Turnover/yr": "{:.1f}", "Beta": "{:.2f}"}), width="stretch")
        gap = m.cagr(c["naive"]) - m.cagr(c["real"])
        if gap >= 0:
            st.info(f"The filing lag cost {gap * 100:.1f} points of CAGR a year.")
        else:
            st.info("The lag did not hurt in this window (luck, not a rule).")
        with st.expander("Data coverage per quarter"):
            st.dataframe(c["cov"].style.format({"Mapped % of top holdings": "{:.0%}"}), width="stretch")
        st.caption("13F shows long US stocks only. Names are matched to current tickers (survivorship bias). "
                   "Short history: not proof of skill.")
