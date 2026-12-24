"""Factor X-ray, sector exposure and crisis replays back to 2008. Volatility, VaR and simulations are on Risk and Forecast."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import factors
import metrics as m
import risk
import universe as uni
import common as K
from common import get_portfolio, page
from data import load_prices

page("Factors")
P = get_portfolio()
tickers, weights, rf = P["tickers"], np.asarray(P["weights"]), P["rf"]

try:
    prices = load_prices(tickers + ["SPY"], P["start"], P["end"])
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}"); st.stop()
rets = m.daily_returns(prices)
port = m.portfolio_returns(rets[tickers], weights)

t_fac, t_sec, t_stress = st.tabs(["Factor X-ray", "Sector exposure", "Past crises"])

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
        K.chart(px.bar(tb, x="Factor", y="Loading", color="Significant",
                               color_discrete_map={True: "#BC9720", False: "#5A5A66"},
                               title="What the portfolio is really betting on"))
        K.table(tb.style.format({"Loading": "{:+.2f}", "t-stat": "{:+.1f}"}), hide_index=True)
        st.caption(f"Six-factor regression of daily excess returns, {e['start']:%Y-%m-%d} to {e['end']:%Y-%m-%d}.")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Factor analysis failed: {ex}")

with t_sec:
    try:
        cons = pd.concat([uni.get_constituents("S&P 500"), uni.get_constituents("S&P 100")]).drop_duplicates("Ticker")
        sec = dict(zip(cons["Ticker"], cons["Sector"]))
        s = pd.Series(weights, index=tickers).groupby(lambda t: sec.get(t, "Not in S&P 500")).sum().sort_values(ascending=False)
        st.session_state["sector_result"] = {k: float(v) for k, v in s.items()}
        K.chart(px.pie(s.rename("w").rename_axis("Sector").reset_index(), names="Sector", values="w", hole=0.4, title="Sector weights"))
        spx = cons["Sector"].value_counts(normalize=True)
        cmp_ = pd.DataFrame({"Portfolio": s, "S&P (equal-weight reference)": spx}).fillna(0)
        K.table(cmp_.style.format("{:.1%}"))
    except Exception as ex:  # noqa: BLE001
        st.error(f"Sector lookup failed: {ex}")

with t_stress:
    try:
        with st.spinner("Replaying crises"):
            st_df = risk.stress_test(tickers, weights)
        fig = px.bar(st_df[[c for c in ("Portfolio", "SPY") if c in st_df]].reset_index().melt("Scenario"),
                     x="Scenario", y="value", color="variable", barmode="group", title="Return during each crisis window",
                     labels={"value": "", "variable": "", "Scenario": ""}, color_discrete_map={"Portfolio": K.GOLD, "SPY": K.SILVER})
        fig.update_yaxes(tickformat=".0%")
        K.chart(fig)
        K.table(st_df.style.format("{:.1%}", na_rep="n/a"))
        st.caption("Coverage = share of your portfolio with prices in that window. Low coverage is only indicative.")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Stress test failed: {ex}")
