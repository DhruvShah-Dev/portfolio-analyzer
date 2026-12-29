"""Plain-English portfolio report."""
import numpy as np
import pandas as pd
import streamlit as st

import common as K
from common import get_portfolio, page
from upa.lab import metrics as m
from upa.lab import report
from upa.lab import risk
from upa.lab.data import load_prices

page("Report")
P = get_portfolio()
tickers, weights, rf = P["tickers"], np.asarray(P["weights"]), P["rf"]

try:
    prices = load_prices(tickers + ["SPY"], P["start"], P["end"])
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}"); st.stop()
rets = m.daily_returns(prices)
port = m.portfolio_returns(rets[tickers], weights)
corr = rets[tickers].corr().values
avg_corr = float(corr[np.triu_indices_from(corr, 1)].mean()) if len(tickers) > 1 else 1.0

facts = {
    "period": f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}",
    "perf": m.summary(port, rets["SPY"], rf),
    "bench": m.summary(rets["SPY"], rets["SPY"], rf),
    "top_weights": sorted(zip(tickers, weights), key=lambda x: -x[1])[:5],
    "avg_corr": avg_corr,
    "var": risk.var_cvar(port, 0.95)["VaR"],
}
if "sector_result" in st.session_state:
    facts["sectors"] = st.session_state["sector_result"]
if "factor_result" in st.session_state:
    facts["factors"] = {k: v for k, v in st.session_state["factor_result"].items() if k != "Market"}

with st.expander("Facts the report is based on"):
    st.json(facts, expanded=False)

st.caption("Uses Claude when a credential is configured (sends tickers, weights and summary stats to "
           "Anthropic); otherwise a built-in summary. AI text can be wrong.")
if st.button("Generate report"):
    with st.spinner("Writing"):
        text, src = report.ai_report(facts)
    st.session_state["report"] = (text, src)
if "report" in st.session_state:
    text, src = st.session_state["report"]
    st.markdown(K.md(text))
    st.caption(f"Source: {src}")
