"""Shared helpers for the multipage app."""
from datetime import date, timedelta

import pandas as pd
import streamlit as st

DEFAULT_HOLDINGS = pd.DataFrame({"Ticker": ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"],
                                 "Weight": [20.0] * 5})


def page(title: str, subtitle: str = "Educational tool using free historical data. Not investment advice."):
    """Page config, title and one-line subtitle (call first on every page)."""
    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    st.caption(subtitle)


def get_portfolio() -> dict:
    """The portfolio set on the Home page, or a default one so every page works alone."""
    p = st.session_state.get("portfolio")
    if p:
        return p
    n = len(DEFAULT_HOLDINGS)
    return dict(tickers=list(DEFAULT_HOLDINGS["Ticker"]), weights=[1 / n] * n,
                start=date.today() - timedelta(days=5 * 365), end=date.today(), rf=0.04)
