"""US Portfolio Analyzer. Run: python -m streamlit run Home.py
Router: groups the pages in the sidebar. Each page file also runs on its own (the tests do this)."""
import streamlit as st

import common as K  # noqa: F401  (sets sys.path for the upa package)

st.set_page_config(page_title="US Portfolio", page_icon="📈", layout="wide")


def P(f, title, icon, **kw):
    return st.Page(f"pages/{f}.py", title=title, icon=f":material/{icon}:", **({} if kw else {"url_path": title.replace(" ", "_")}), **kw)


st.navigation({
    "My portfolio": [P("0_Portfolio", "Portfolio", "account_balance_wallet", default=True), P("1_Risk", "Risk", "shield"),
                     P("2_Forecast", "Forecast", "show_chart"), P("3_Optimize", "Optimize", "tune"),
                     P("10_Factors", "Factors", "category"), P("11_Report", "Report", "description")],
    "Market & models": [P("4_Screener", "Screener", "filter_list"), P("7_Strategy", "Strategy", "candlestick_chart"),
                        P("5_Scorecard", "Scorecard", "fact_check"), P("6_Track_Record", "Track Record", "history")],
    "Research": [P("9_Smart_Money", "Smart Money", "groups"), P("8_Strategy_Lab", "Strategy Lab", "science")],
}).run()
