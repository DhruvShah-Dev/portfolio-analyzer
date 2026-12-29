"""Factor X-ray, sector exposure and crisis replays back to 2008. Volatility, VaR and simulations are on Risk and Forecast."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import common as K
import sim_theme as T
from common import get_portfolio, page
from upa.lab import factors
from upa.lab import metrics as m
from upa.lab import risk
from upa.lab import universe as uni
from upa.lab.data import load_prices

page("Factors")
P = get_portfolio()
tickers, weights, rf = P["tickers"], np.asarray(P["weights"]), P["rf"]

try:
    prices = load_prices(tickers + ["SPY"], P["start"], P["end"])
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}"); st.stop()
rets = m.daily_returns(prices)
port = m.portfolio_returns(rets[tickers], weights)

t_fac, t_sec, t_stress = st.tabs(["Factors", "Sectors", "Past crises"])

with t_fac:
    try:
        with st.spinner("Loading Fama-French factors"):
            e = factors.exposure(port)
        st.session_state["factor_result"] = {k: float(v) for k, v in e["table"]["Loading"].items()}
        luck = abs(e["alpha_t"]) < 2
        K.facts([("Extra return a year", f"{e['alpha_annual']:+.1%}" + (" · could be luck" if luck else ""), None if luck else T.tone(e["alpha_annual"]), f"Alpha: what is left after the known factors. t = {e['alpha_t']:.1f}; below 2 it could be luck. Stocks you hold today were picked after they did well, so don't count on it."),
                 ("Explained by factors", f"{e['r2']:.0%}", None, "R-squared: how much of the daily moves these factors account for."), ("Days", f"{e['n']:,}", None)])
        tb = e["table"].reset_index(names="Factor")
        tb["Clear"] = tb["t-stat"].abs() > 2
        K.chart(px.bar(tb, x="Factor", y="Loading", color="Clear",
                               hover_data=["t-stat"], labels={"Loading": "", "Factor": ""}, color_discrete_map={True: K.MAIN, False: K.FAINT},
                               title="What the portfolio is really betting on"), key="factors", legend=False)
        st.caption(f"Six-factor regression of daily excess returns, {e['start']:%Y-%m-%d} to {e['end']:%Y-%m-%d}.")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Factor analysis failed: {ex}")

with t_sec:
    try:
        cons = pd.concat([uni.get_constituents("S&P 500"), uni.get_constituents("S&P 100")]).drop_duplicates("Ticker")
        sec = dict(zip(cons["Ticker"], cons["Sector"]))
        s = pd.Series(weights, index=tickers).groupby(lambda t: sec.get(t, "Not in S&P 500")).sum().sort_values(ascending=False)
        st.session_state["sector_result"] = {k: float(v) for k, v in s.items()}
        spx = cons["Sector"].value_counts(normalize=True)
        cmp_ = pd.DataFrame({"You": s, "S&P 500, by number of stocks": spx}).fillna(0).sort_values("You", ascending=False)
        top = cmp_[(cmp_ > .005).any(axis=1)][::-1] * 100
        K.show(T.dumbbell([K.short_sector(x) for x in top.index], top.iloc[:, 1], top["You"], "S&P 500", "You"), "Your sectors against the index", key="fac_sectors")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Sector lookup failed: {ex}")

with t_stress:
    try:
        with st.spinner("Replaying crises"):
            st_df = risk.stress_test(tickers, weights)
        fig = px.bar(st_df[[c for c in ("Portfolio", "SPY") if c in st_df]].reset_index().melt("Scenario"),
                     x="Scenario", y="value", color="variable", barmode="group", title="Return during each crisis window",
                     labels={"value": "", "variable": "", "Scenario": ""}, color_discrete_map={"Portfolio": K.MAIN, "SPY": K.FAINT})
        fig.update_yaxes(tickformat=".0%")
        K.chart(fig, key="crises")
        K.table(st_df.style.format("{:.1%}", na_rep="n/a"))
        st.caption("Coverage = share of your portfolio with prices in that window. Low coverage is only indicative.")
    except Exception as ex:  # noqa: BLE001
        st.error(f"Stress test failed: {ex}")
