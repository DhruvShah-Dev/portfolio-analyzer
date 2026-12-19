"""Home page of the US Stock Portfolio Analyzer. Run: streamlit run Home.py"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import hedgefunds as hf
import metrics as m
import optimize as opt
import universe as uni
from common import DEFAULT_HOLDINGS, page
from data import load_prices, load_universe_prices
from portfolio_io import parse_portfolio_csv

page("US Stock Portfolio Analyzer")

ss = st.session_state
ss.setdefault("holdings", DEFAULT_HOLDINGS)
ss.setdefault("editor_n", 0)
ss.setdefault("fund", None)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Portfolio")
    source = st.radio("Source", ["Manual", "Hedge fund (13F)"], horizontal=True)

    if source == "Hedge fund (13F)":
        fund_name = st.selectbox("Fund", list(hf.FUNDS))
        top_n = st.slider("Top holdings to load", 5, 30, 10)
        if st.button("Load latest 13F"):
            try:
                with st.spinner("Fetching from SEC EDGAR"):
                    raw, fdate, period = hf.latest_13f(hf.FUNDS[fund_name])
                    mapped = hf.map_to_tickers(raw, uni.get_constituents("S&P 500"))
                ok = mapped.dropna(subset=["Ticker"]).drop_duplicates("Ticker").head(top_n)
                if ok.empty:
                    st.error("None of this fund's top holdings matched S&P 500 tickers.")
                else:
                    ss["holdings"] = pd.DataFrame(
                        {"Ticker": ok["Ticker"].values,
                         "Weight": (100 * ok["Weight"] / ok["Weight"].sum()).round(2).values})
                    ss["editor_n"] += 1
                    ss["fund"] = dict(name=fund_name, filed=fdate, period=period,
                                      table=mapped.head(40), total=len(raw))
            except Exception as e:  # noqa: BLE001
                st.error(str(e))

    up = st.file_uploader("Or upload a CSV (Ticker + Weight, Shares or Value)", type="csv")
    if up is not None and ss.get("_uploaded") != up.name + str(up.size):
        try:
            ss["holdings"] = parse_portfolio_csv(up)
            ss["_uploaded"] = up.name + str(up.size)
            ss["editor_n"] += 1
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read CSV: {e}")

    holdings = st.data_editor(ss["holdings"], num_rows="dynamic", width="stretch",
                              key=f"editor_{ss['editor_n']}")
    start = st.date_input("Start", date.today() - timedelta(days=5 * 365))
    end = st.date_input("End", date.today())
    rf = st.number_input("Risk-free rate (%)", 0.0, 20.0, 4.0, 0.25) / 100

# --------------------------------------------------------------- validate
holdings = holdings.dropna()
holdings = holdings[holdings["Ticker"].str.strip() != ""]
if holdings.empty:
    st.info("Add at least one ticker.")
    st.stop()
if holdings["Ticker"].str.upper().duplicated().any():
    st.error("Duplicate tickers in the table.")
    st.stop()
if holdings["Weight"].sum() <= 0:
    st.error("Weights must sum to more than 0.")
    st.stop()

tickers = [t.strip().upper() for t in holdings["Ticker"]]
weights = holdings["Weight"].values.astype(float)
weights = weights / weights.sum()

try:
    prices = load_prices(tickers + ["SPY"], start, end)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}")
    st.stop()

ss["portfolio"] = dict(tickers=tickers, weights=weights, start=start, end=end, rf=rf)

rets = m.daily_returns(prices)
asset_rets = rets[tickers]
bench = rets["SPY"]
port = m.portfolio_returns(asset_rets, weights)

names_ = ["Performance", "Risk", "Correlation", "Optimization"] + (["Fund holdings"] if ss["fund"] else [])
tabs = st.tabs(names_)
tab_perf, tab_risk, tab_corr, tab_opt = tabs[:4]
tab_fund = tabs[4] if ss["fund"] else None

# ------------------------------------------------------------ performance
with tab_perf:
    s = m.summary(port, bench, rf)
    sb = m.summary(bench, bench, rf)
    fmt = lambda k, v: f"{v:.2f}" if k in ("Sharpe", "Beta vs SPY") else f"{v:.1%}"
    for c, (k, v) in zip(st.columns(len(s)), s.items()):
        c.metric(k, fmt(k, v), f"SPY {fmt(k, sb[k])}", delta_color="off")
    growth = pd.DataFrame({"Portfolio": m.cumulative(port), "SPY": m.cumulative(bench)})
    st.plotly_chart(px.line(growth, title="Growth of $1"), width="stretch")

# ------------------------------------------------------------------- risk
with tab_risk:
    dd = pd.DataFrame({"Portfolio": m.drawdown(port), "SPY": m.drawdown(bench)})
    st.plotly_chart(px.area(dd, title="Drawdown"), width="stretch")
    asset_tbl = pd.DataFrame({
        "Volatility": asset_rets.apply(m.ann_vol),
        "Sharpe": asset_rets.apply(lambda r: m.sharpe(r, rf)),
        "Max drawdown": asset_rets.apply(m.max_drawdown),
        "Beta vs SPY": asset_rets.apply(lambda r: m.beta(r, bench)),
        "Weight": pd.Series(weights, index=tickers),
    })
    st.dataframe(asset_tbl.style.format("{:.3f}"), width="stretch")

# ------------------------------------------------------------ correlation
with tab_corr:
    if len(tickers) < 2:
        st.info("Need at least two tickers.")
    else:
        st.plotly_chart(
            px.imshow(m.correlation(asset_rets), text_auto=".2f", zmin=-1, zmax=1,
                      color_continuous_scale="RdBu_r", title="Daily return correlation"),
            width="stretch")

# ----------------------------------------------------------- optimization
with tab_opt:
    c1, c2 = st.columns(2)
    scope = c1.selectbox("Optimize over", ["My tickers only", "S&P 100", "S&P 500"])
    cap = c2.slider("Max weight per stock (%)", 2, 100,
                    100 if scope == "My tickers only" else 10) / 100

    opt_rets, names = asset_rets, tickers
    if scope != "My tickers only":
        try:
            with st.spinner(f"Loading {scope} prices (first run is slow)"):
                cons = uni.get_constituents(scope)
                up = load_universe_prices(cons["Ticker"].tolist(), start, end)
            opt_rets, names = m.daily_returns(up), list(up.columns)
            st.caption(f"{len(names)} of {len(cons)} {scope} stocks had enough history.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not load {scope}: {e}")
            st.stop()

    if len(names) < 2:
        st.info("Need at least two tickers.")
    else:
        w_min = opt.min_variance(opt_rets, cap)
        w_sh = opt.max_sharpe(opt_rets, rf, cap)
        cloud = opt.random_portfolios(opt_rets, rf=rf)
        cur = pd.Series(0.0, index=names)
        cur[[t for t in tickers if t in cur.index]] = [
            w for t, w in zip(tickers, weights) if t in cur.index]
        fig = px.scatter(cloud, x="Volatility", y="Return", color="Sharpe",
                         opacity=0.5, title="Random portfolios vs. optimized")
        for name, w, sym in [("Current", cur.values, "star"),
                             ("Min variance", w_min, "diamond"),
                             ("Max Sharpe", w_sh, "x")]:
            r, v, _ = opt.point(opt_rets, w, rf)
            fig.add_trace(go.Scatter(x=[v], y=[r], mode="markers", name=name,
                                     marker=dict(size=14, symbol=sym,
                                                 line=dict(width=1, color="black"))))
        st.plotly_chart(fig, width="stretch")

        wt = pd.DataFrame({"Current": cur.values, "Min variance": w_min,
                           "Max Sharpe": w_sh}, index=names)
        wt = wt[(wt > 0.001).any(axis=1)].sort_values("Max Sharpe", ascending=False)
        st.dataframe(wt.head(25).style.format("{:.1%}"), width="stretch")

        # out-of-sample honesty check: fit on first 70%, judge on last 30%
        cut = int(len(opt_rets) * 0.7)
        if cut > 60 and len(opt_rets) - cut > 60:
            tr, te = opt_rets.iloc[:cut], opt_rets.iloc[cut:]
            w_tr = opt.max_sharpe(tr, rf, cap)
            rows = {
                "Max Sharpe (fit on first 70%)": m.portfolio_returns(te, w_tr),
                "Equal weight": m.portfolio_returns(te, np.full(len(names), 1 / len(names))),
                "SPY": bench.reindex(te.index).dropna(),
            }
            oos = pd.DataFrame({k: {"Return": m.cumulative(v).iloc[-1] - 1,
                                    "Volatility": m.ann_vol(v), "Sharpe": m.sharpe(v, rf)}
                                for k, v in rows.items()}).T
            st.subheader("Out-of-sample check (last 30% of period)")
            st.dataframe(oos.style.format({"Return": "{:.1%}", "Volatility": "{:.1%}",
                                           "Sharpe": "{:.2f}"}), width="stretch")

# ------------------------------------------------------------ fund holdings
if tab_fund is not None:
    with tab_fund:
        f = ss["fund"]
        st.caption(f"{f['name']}: 13F filed {f['filed']} for quarter ending {f['period']} ({f['total']} positions)")
        t = f["table"].copy()
        t["Weight"] = t["Weight"] * 100
        st.dataframe(t[["Issuer", "Ticker", "Shares", "Value", "Weight"]]
                     .style.format({"Shares": "{:,.0f}", "Value": "{:,.0f}",
                                    "Weight": "{:.2f}%"}), width="stretch")
