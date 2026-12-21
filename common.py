"""Shared helpers for the multipage app."""
from datetime import date, timedelta

import pandas as pd
import streamlit as st

DEFAULT_HOLDINGS = pd.DataFrame({"Ticker": ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"],
                                 "Weight": [20.0] * 5})


NOTICE = ("Educational tool, not investment advice. Results are hypothetical; "
          "past performance does not predict future returns.")


def page(title: str, subtitle: str | None = None):
    """Page config, title, optional subtitle and the standing notice (call first on every page)."""
    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    st.caption(NOTICE)


def get_portfolio() -> dict:
    """The portfolio set on the Home page, or a default one so every page works alone."""
    p = st.session_state.get("portfolio")
    if p:
        return p
    n = len(DEFAULT_HOLDINGS)
    return dict(tickers=list(DEFAULT_HOLDINGS["Ticker"]), weights=[1 / n] * n,
                start=date.today() - timedelta(days=5 * 365), end=date.today(), rf=0.04)
