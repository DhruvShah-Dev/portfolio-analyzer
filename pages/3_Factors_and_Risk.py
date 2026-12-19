"""Factor X-ray, sector exposure, tail risk, Monte Carlo and stress tests."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import factors
import metrics as m
import risk
import universe as uni
from common import get_portfolio, page
from data import load_prices

page("Factors and Risk")
P = get_portfolio()
tickers, weights, rf = P["tickers"], np.asarray(P["weights"]), P["rf"]

try:
    prices = load_prices(tickers + ["SPY"], P["start"], P["end"])
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}"); st.stop()
rets = m.daily_returns(prices)
port = m.portfolio_returns(rets[tickers], weights)

t_fac, t_sec, t_tail, t_mc, t_stress = st.tabs(
    ["Factor X-ray", "Sector exposure", "Tail risk", "Monte Carlo", "Stress tests"])

with t_fac:
    try:
        with st.spinner("Loading Fama-French factors"):
            e = factors.exposure(port)
        st.session_state["factor_result"] = {k: float(v) for k, v in e["table"]["Loading"].items()}
        c1, c2, c3 = st.columns(3)
        c1.metric("Alpha (annual)", f"{e['alpha_annual']:.1%}", help=f"t-stat {e['alpha_t']:.2f}; |t|<2 means indistinguishable from luck")
        c2.metric("R-squared", f"{e['r2']:.0%}")
        c3.metric("Days", f"{e['n']:,}")
        tb = e["table"].reset_index(names="Factor")
        tb["Significant"] = tb["t-stat"].abs() > 2
        st.plotly_chart(px.bar(tb, x="Factor", y="Loading", color="Significant",
                               color_discrete_map={True: "#2a6fdb", False: "#b8c2cc"},
                               title="What the portfolio is really betting on"), width="stretch")
        st.dataframe(tb.style.format({"Loading": "{:+.2f}", "t-stat": "{:+.1f}"}), width="stretch")
        st.caption(f"Six-factor regression of daily excess returns, {e['start']:%Y-%m-%d} to {e['end']:%Y-%m-%d}.")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Factor analysis failed: {ex}")

with t_sec:
    try:
        cons = pd.concat([uni.get_constituents("S&P 500"), uni.get_constituents("S&P 100")]).drop_duplicates("Ticker")
        sec = dict(zip(cons["Ticker"], cons["Sector"]))
        s = pd.Series(weights, index=tickers).groupby(lambda t: sec.get(t, "Not in S&P 500")).sum().sort_values(ascending=False)
        st.session_state["sector_result"] = {k: float(v) for k, v in s.items()}
        st.plotly_chart(px.pie(s.reset_index(), names="index", values=0, hole=0.4, title="Sector weights"), width="stretch")
        spx = cons["Sector"].value_counts(normalize=True)
        cmp_ = pd.DataFrame({"Portfolio": s, "S&P (equal-weight reference)": spx}).fillna(0)
        st.dataframe(cmp_.style.format("{:.1%}"), width="stretch")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Sector lookup failed: {ex}")

with t_tail:
    lv = st.select_slider("Confidence", [0.90, 0.95, 0.99], 0.95)
    v, b = risk.var_cvar(port, lv), risk.var_cvar(rets["SPY"], lv)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"1-day VaR {lv:.0%}", f"{v['VaR']:.2%}", f"SPY {b['VaR']:.2%}", delta_color="off")
    c2.metric("Expected shortfall", f"{v['CVaR']:.2%}", f"SPY {b['CVaR']:.2%}", delta_color="off")
    c3.metric("Worst day", f"{port.min():.1%}")
    c4.metric("Best day", f"{port.max():.1%}")
    st.session_state["var95"] = risk.var_cvar(port, 0.95)["VaR"]
    st.plotly_chart(px.histogram(port, nbins=80, title="Daily return distribution"), width="stretch")
    roll = port.rolling(63).std() * np.sqrt(252)
    st.plotly_chart(px.line(roll, title="Rolling 3-month volatility (annualized)"), width="stretch")

with t_mc:
    c1, c2 = st.columns(2)
    hz = c1.slider("Horizon (trading days)", 63, 756, 252)
    nsim = c2.select_slider("Simulations", [500, 2000, 5000], 2000)
    mc = risk.monte_carlo(port, hz, nsim)
    pc = mc["percentiles"]
    fig = go.Figure()
    for lo, hi, col in [("p5", "p95", "rgba(42,111,219,0.15)"), ("p25", "p75", "rgba(42,111,219,0.3)")]:
        fig.add_trace(go.Scatter(x=pc.index, y=pc[hi], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=pc.index, y=pc[lo], fill="tonexty", fillcolor=col, line=dict(width=0), name=f"{lo}-{hi}"))
    fig.add_trace(go.Scatter(x=pc.index, y=pc["p50"], line=dict(color="#2a6fdb"), name="Median"))
    fig.update_layout(title="Bootstrapped future growth of $1", xaxis_title="Trading days ahead")
    st.plotly_chart(fig, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Median outcome", f"{mc['median']:+.1%}")
    c2.metric("5th percentile", f"{mc['worst5']:+.1%}")
    c3.metric("Chance of losing money", f"{mc['prob_loss']:.0%}")
    st.caption("Resamples your past returns in 5-day blocks. Assumes the future resembles the sample.")

with t_stress:
    try:
        with st.spinner("Replaying crises"):
            st_df = risk.stress_test(tickers, weights)
        fig = px.bar(st_df[[c for c in ("Portfolio", "SPY") if c in st_df]].reset_index().melt("Scenario"),
                     x="Scenario", y="value", color="variable", barmode="group", title="Return during each crisis window")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(st_df.style.format("{:.1%}", na_rep="n/a"), width="stretch")
        st.caption("Coverage = share of your portfolio with prices in that window. Low coverage is only indicative.")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Stress test failed: {ex}")
