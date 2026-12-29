"""Shared state, loaders and formatting for the Streamlit app."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sim_theme as T
from help_text import HELP

from upa import config as C
from upa import data as D
from upa import extra as X
from upa import health as H
from upa import portfolio as P
from upa import risk as R
from upa import signals as S
from upa.universe import load_universe

PORTFOLIO_FILE = C.DATA / "portfolio.csv"

# ---- palette (see sim_theme.py): green / red only for gain / loss, always paired with a sign or arrow
BG, SURFACE, SURFACE2, BORDER = T.BLACK, T.PANEL, "#1A1A1A", T.LINE
TEXT, MUTED = T.WHITE, T.GREY
GREEN, RED = T.UP, T.DOWN
MAIN, REF, FAINT = T.WHITE, T.GREY, T.DIM            # the series that matters, what it is compared with, background
BLUE, AMBER = "#5B9DFF", "#E0A030"                   # only for the indicator lines on the trader chart
GAIN_RGBA, LOSS_RGBA = T.UP_FILL, T.DOWN_FILL

CSS = T.CSS + f"""<style>
.block-container {{ padding-top:1.6rem; }}
[data-testid="stCaptionContainer"] p {{ font-size:.9rem; }}
[data-testid="stSidebar"] a span {{ font-size:1.05rem; }}
[data-testid="stSidebar"] a[aria-current="page"] {{ background:#1C1C1C !important; border-radius:0; }}
[data-testid="stHeader"] {{ background:transparent; }}
.stApp [data-testid="stMarkdownContainer"] a {{ color:{TEXT}; text-underline-offset:3px; }}
.kpi {{ border-top:1px solid {BORDER}; padding:.7rem 0; margin-bottom:.4rem; font-family:{T.MONO}; }}
.kpi .s.ph {{ visibility:hidden; }}
.kpi .l {{ color:{MUTED}; font-size:.78rem; white-space:nowrap; }}
.kpi .v {{ font-size:1.5rem; white-space:nowrap; font-weight:600; color:{TEXT}; line-height:1.3; }}
.kpi .s {{ font-size:.85rem; color:{MUTED}; }}
.kpi.pos .v, .kpi .s.pos {{ color:{GREEN}; }} .kpi.neg .v, .kpi .s.neg {{ color:{RED}; }}
.freshness {{ color:{MUTED}; font-size:.85rem; margin:-.4rem 0 .6rem; }} .freshness b {{ color:{TEXT}; font-weight:500; }}
[data-testid="stFileUploader"] section {{ background:{BG} !important; border:1px dashed #5A5A5A; border-radius:0; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:0; overflow:hidden; }}
hr {{ border-color:{BORDER}; }}
</style>"""


TERMS_VERSION = "2026-12-29"                                     # change it with TERMS.md: everyone is asked again
TERMS_FILE = C.DATA / ".terms_accepted"
REPO = "https://github.com/DhruvShah-Dev/portfolio-analyzer/blob/main"


def _terms_ok() -> bool:
    import os
    if os.environ.get("UPA_SKIP_TERMS") == "1":                    # tests only
        return True
    if st.session_state.get("terms_ok"):
        return True
    if TERMS_FILE.exists() and TERMS_FILE.read_text().split("|")[0] == TERMS_VERSION:
        st.session_state["terms_ok"] = True
        return True
    return False


def _legal_text():
    for f in ("TERMS.md", "DISCLAIMER.md"):
        p = ROOT / f
        if p.exists():
            st.markdown(p.read_text(encoding="utf-8").replace("](docs/", f"]({REPO}/docs/").replace("](LICENSE", f"]({REPO}/LICENSE").replace("](TERMS.md", f"]({REPO}/TERMS.md").replace("](DISCLAIMER.md", f"]({REPO}/DISCLAIMER.md"))


def _terms_gate():
    st.markdown('<div class="sim-title">Before you start</div>', unsafe_allow_html=True)
    st.markdown("- **Not investment advice.** The author is not a registered investment adviser or broker-dealer.\n"
                "- **You can lose some or all of your money.** Signals and forecasts are formula results from past data and can be wrong.\n"
                "- **Provided as is.** No warranty. To the extent the law allows, the author is not liable for any loss.\n"
                "- **For your own use.** Do not share or sell its signals.\n"
                "- Your portfolio stays on this computer.")
    with st.expander("Read the full Terms and Disclaimer"):
        _legal_text()
    yes = [st.checkbox("I understand this is not investment advice, and I make my own decisions"),
           st.checkbox("I understand I can lose money, and results can be wrong"),
           st.checkbox("I am 18 or older, and I have read and accept the Terms and Disclaimer")]
    if st.button("Continue", disabled=not all(yes)):
        TERMS_FILE.write_text(f"{TERMS_VERSION}|{pd.Timestamp.now():%Y-%m-%d %H:%M}")
        st.session_state["terms_ok"] = True
        st.rerun()
    st.stop()


@st.dialog("Terms and Disclaimer", width="large")
def _legal_dialog():
    _legal_text()


def setup(title: str):
    """Page chrome. st.set_page_config lives in the router (app/Home.py)."""
    st.markdown(CSS, unsafe_allow_html=True)
    if not _terms_ok():
        _terms_gate()
    with st.sidebar:
        st.caption("Not investment advice. You can lose money.")
        if st.button("Terms and Disclaimer", key="legal"):
            _legal_dialog()


def header(title: str, fresh: bool = True):
    """Page title plus one line saying how old the data is (flagged after 3 days)."""
    st.markdown(f'<div class="sim-title" role="heading" aria-level="1">{title}</div>', unsafe_allow_html=True)
    if fresh and D.data_ready():
        d = D.last_data_date()
        age = (pd.Timestamp.today().normalize() - d.normalize()).days
        stale = age > 3
        note = "today" if age <= 0 else f"{age} day{'s' if age != 1 else ''} old"
        hint = " · run scripts/daily.py" if stale else ""
        st.markdown(f'<div class="freshness">{"⚠ " if stale else ""}Prices as of <b>{d:%d %b %Y}</b> · {note}{hint}</div>', unsafe_allow_html=True)


def table(obj, **kw):
    """st.dataframe that shows every row (up to 40) instead of a small scroll box; long tables get a fixed, tall box."""
    n = len(getattr(obj, "data", obj))
    kw.setdefault("width", "stretch")
    kw.setdefault("height", 39 * (n + 1) + 4 if n <= 40 else 640)
    return st.dataframe(obj, **kw)


def kpi(label: str, value: str, sub: str | None = None, tone: str | None = None, sub_tone: str | None = "same", help: str | None = None):
    """Card. tone 'pos'/'neg' colours the value and (unless sub_tone says otherwise) the sub-line, with ▲/▼ so colour is never the only cue."""
    st_ = tone if sub_tone == "same" else sub_tone
    arrow = {"pos": "▲ ", "neg": "▼ "}.get(st_, "")
    sub_html = f'<div class="s {st_ or ""}">{arrow}{sub}</div>' if sub else '<div class="s ph">&nbsp;</div>'
    st.markdown(f'<div class="kpi {tone or ""}"><div class="l">{label}{T.tip(help)}</div><div class="v">{value}</div>{sub_html}</div>'.replace("$", "&#36;"),
                unsafe_allow_html=True)


def tone(x: float) -> str | None:
    return None if x is None or x != x or x == 0 else ("pos" if x > 0 else "neg")


# ---------- formatting ----------
def usd(x: float, compact: bool = True) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = "-" if x < 0 else ""
    a = abs(x)
    if compact and a >= 1e6:
        return f"{s}${a/1e6:.2f}M"
    return f"{s}${a:,.0f}"


def md(text: str) -> str:
    """Escape $ for st.caption / st.info / st.warning / help=, where two of them would turn into a formula."""
    return text.replace("$", "\\$")


def price(x: float) -> str:
    """Cents only where they matter: $27.35, $1,054."""
    return "–" if x is None or x != x else f"${x:,.2f}" if abs(x) < 100 else f"${x:,.0f}"


def shares(q: float) -> str:
    """12 or 12.35: US brokers sell parts of a share."""
    return f"{q:,.0f}" if abs(q - round(q)) < 1e-6 else f"{q:,.2f}" if abs(q) >= .01 else f"{q:.4f}"


def pct(x: float, d: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x*100:+.{d}f}%" if sign else f"{x*100:.{d}f}%"


def style_fig(fig: go.Figure, h: int = 340, legend: bool = True) -> go.Figure:
    return T._style(fig, h, legend)


def toggle(at, label: str, value: bool = False, key: str | None = None, help: str = "") -> bool:
    """A switch with its (i) beside it. Streamlit puts the (i) inside the label, where a tap flips the switch instead."""
    with at.container(horizontal=True, vertical_alignment="center", gap="small"):
        on = st.toggle(label, value, key=key)
        st.markdown(f'<div class="tipbox">{T.tip(help)}</div>', unsafe_allow_html=True, width="content")
    return on


def section(title: str, help: str | None = None, anchor=False):
    """Small heading with an (i) when help_text.py has words for it."""
    st.subheader(title, anchor=anchor, help=md(help or HELP.get(title) or "") or None)


def show(fig: go.Figure, title: str | None = None, key: str | None = None, help: str | None = None, **kw):
    """Draw a chart. Its title becomes a small page heading, so it can never collide with the legend."""
    title = title or fig.layout.title.text
    fig.update_layout(title=None)
    if title:
        section(title, help or HELP.get(key) or HELP.get(title))
    return st.plotly_chart(fig, width="stretch", theme=None, config=T.CFG, key=key, **kw)


def headline(*a, **k):
    st.markdown(T.headline(*a, **k), unsafe_allow_html=True)


def facts(items):
    st.markdown(T.facts(items), unsafe_allow_html=True)


def signal_style(v: str) -> str:
    return {"BUY": f"color:{GREEN};font-weight:700", "ADD": f"color:{GREEN};font-weight:700",
            "SELL": f"color:{RED};font-weight:700", "TRIM": f"color:{RED};font-weight:700"}.get(v, f"color:{MUTED}")


def gain_style(v) -> str:
    return f"color:{GREEN}" if v > 0 else (f"color:{RED}" if v < 0 else "")


SECTOR_SHORT = {"Information Technology": "Technology", "Communication Services": "Communication", "Consumer Discretionary": "Cons. discretionary",
                "Consumer Staples": "Cons. staples"}
short_sector = lambda s: SECTOR_SHORT.get(s, s)

OUTSIDE = "Outside S&P 500"
SIGNAL_LABEL = {"BUY": "▲ BUY", "ADD": "▲ ADD", "SELL": "▼ SELL", "TRIM": "▼ TRIM", "HOLD": "● HOLD", "NONE": "– No signal"}
DIVERGING = [[0, "#D93A3A"], [0.5, SURFACE2], [1, "#00A353"]]   # loss → neutral → gain


# ---------- data ----------
@st.cache_data(ttl=600, show_spinner=False)
def close() -> pd.DataFrame:
    return X.add_to(D.load("close"))


@st.cache_data(ttl=600, show_spinner=False)
def in_model() -> set:
    """The stocks with a signal: the S&P 500, and the picked companies outside it."""
    return set(D.load("close").columns) | set(signals_df().index)


def betas(tickers) -> pd.Series:
    """How strongly each holding follows SPY: from the Screener, or worked out from its last half year of prices."""
    sig, cl, spy = signals_df(), close(), market()["SPY"].pct_change()
    b = sig["beta_126"].reindex(tickers) if len(sig) else pd.Series(np.nan, index=tickers)
    for t in b.index[b.isna()]:
        b[t] = R.beta_alpha(cl[t].pct_change(fill_method=None).tail(126), spy)[0]
    return b.fillna(1.0)


@st.cache_data(ttl=600, show_spinner=False)
def market() -> pd.DataFrame:
    return D.load_market()


@st.cache_data(ttl=600, show_spinner=False)
def meta() -> pd.DataFrame:
    return load_universe()


@st.cache_data(ttl=600, show_spinner=False)
def metrics() -> dict:
    f = C.MODELS / "metrics.json"
    return json.load(open(f)) if f.exists() else {}


@st.cache_data(ttl=600, show_spinner=False)
def signals_df() -> pd.DataFrame:
    f = C.MODELS / "latest_final.parquet"           # blend + trade plan, when built
    if not f.exists():
        f = C.MODELS / "latest.parquet"
    if not f.exists():
        return pd.DataFrame()
    sig = S.build_signals(pd.read_parquet(f), meta()).assign(sp500=True)
    f = C.MODELS / "latest_extra.parquet"            # picked companies outside the S&P 500 (predict_extra.py)
    if f.exists():
        more = pd.read_parquet(f)
        more = more[~more.index.isin(sig.index) & (more["asof"] == sig["asof"].iloc[0])]            # never mix two days
        if len(more):
            names = X.info()
            more = S.build_signals(more).assign(symbol=lambda d: d.index, name=lambda d: [names.get(t, {}).get("name") or t for t in d.index], sector=OUTSIDE, sp500=False)
            sig = pd.concat([sig, more]).sort_values("rank_score", ascending=False)
    return sig


@st.cache_data(ttl=600, show_spinner=False)
def health() -> pd.DataFrame:
    """Company health per stock (update_health.py). Shown beside a signal, never part of it. Empty when not downloaded."""
    return H.load()


HEALTH_LABEL = {"Strong": "● Strong", "Mixed": "● Mixed", "Weak": "▼ Weak"}


def health_label(tickers) -> list[str]:
    h = health()
    return [HEALTH_LABEL.get(h["health"].get(t), "–") if len(h) else "–" for t in tickers]


def weak_note(t: str) -> str:
    h = health()
    return f"⚠ Weak company: {h.at[t, 'reason']}. " if len(h) and t in h.index and h.at[t, "health"] == "Weak" else ""


WHY = {"gains": "Past returns", "trend": "Trend", "peers": "Against others", "swings": "Ups and downs", "trading": "How much it trades", "overnight": "Overnight moves", "other": "Follows market"}


@st.cache_data(ttl=600, show_spinner=False)
def why_df() -> pd.DataFrame:
    """What moved each stock's rank, measured on the models (dl/train.py explain). Empty when it is missing or from another day than the signals."""
    f, sig = C.MODELS / "why.parquet", signals_df()
    if not f.exists() or sig.empty:
        return pd.DataFrame()
    w = pd.read_parquet(f)
    return w[w["asof"] == sig["asof"].iloc[0]]


def why_facts(r) -> dict[str, str]:
    """The real numbers behind each group of reasons, in words."""
    side = lambda v, a, b: f"{abs(v) * 100:.0f}% {a if v >= 0 else b}"
    f = {"gains": ("ret_63", lambda v: f"{round(v * 100) + 0:+d}% in 3 months"), "trend": ("sma200_gap", lambda v: side(v, "above", "below") + " 200-day avg"),
         "peers": ("sec_rel_63", lambda v: side(v, "ahead of", "behind") + " its sector") if r["sec_rel_63"] == r["sec_rel_63"] else ("resmom_63", lambda v: side(v, "ahead of", "behind") + " the market"),
         "swings": ("vol_63", lambda v: f"swings {v * 100:.0f}% a year"), "trading": ("log_turnover", lambda v: f"${np.expm1(v) / 1e6:,.0f}M traded a day"),
         "overnight": ("overnight_ret_21", lambda v: f"{round(v * 100) + 0:+d}% overnight in a month"), "other": ("beta_126", lambda v: f"moves {v:.1f}× the market")}
    return {g: fn(r[c]) if r[c] == r[c] else "" for g, (c, fn) in f.items()}


def main_reason(t: str, action: str) -> str:
    """The strongest measured reason behind a BUY or SELL, '' when there is none worth naming."""
    w = why_df()
    if t not in w.index or action not in ("BUY", "ADD", "SELL"):
        return ""
    e = w.loc[t, list(WHY)].astype(float) * (-1 if action == "SELL" else 1)
    g = e.idxmax()
    fact = why_facts(w.loc[t])[g]
    return fact if e[g] >= .03 else ""


def timing_note() -> str:
    """One honest line under every table of signals: how following them did in the test."""
    f = C.MODELS / "timing.json"
    if not f.exists():
        return ""
    j = json.load(open(f))
    a, b = j["strategy"]["all"]["return_ann"] * 100, j["spy"]["all"]["return_ann"] * 100
    return f"Following these signals since 2022 returned {a:+.1f}% a year in the test; SPY returned {b:+.1f}%." + (" Treat them as information, not advice." if a < b else "")


@st.cache_data(ttl=300, show_spinner=False)
def quote_table(tickers: tuple) -> pd.DataFrame:
    return D.live_table(list(tickers))


def quotes(tickers: tuple) -> pd.Series:
    return quote_table(tickers)["price"]


def require_data():
    if not D.data_ready():
        st.error("No data yet. Run: `python scripts/daily.py`")
        st.stop()


# ---------- portfolio state ----------
def get_txns() -> pd.DataFrame | None:
    if "txns" not in st.session_state:
        if PORTFOLIO_FILE.exists():
            t = pd.read_csv(PORTFOLIO_FILE, parse_dates=["date"])
            st.session_state["txns"] = t
        else:
            st.session_state["txns"] = None
    return st.session_state["txns"]


def set_txns(t: pd.DataFrame | None):
    st.session_state["txns"] = t
    if t is None:
        PORTFOLIO_FILE.unlink(missing_ok=True)
    else:
        t.to_csv(PORTFOLIO_FILE, index=False)


def current_portfolio():
    """Returns (txns, positions-valuation df) or stops the page if there is no portfolio."""
    require_data()
    t = get_txns()
    if t is None or t.empty:
        st.info("Add your holdings on the **Portfolio** page first.")
        st.stop()
    other = sorted(set(t["ticker"]) - in_model())
    if other:
        with st.spinner("Looking up prices…"):
            if X.ensure(other):
                close.clear()
                st.cache_resource.clear()                                       # Simulation keeps its own copy
    cl = close()
    t = t[t["ticker"].isin(cl.columns)]
    if t.empty:
        st.info("No prices found for these holdings yet. Check the symbols, or your internet connection.")
        st.stop()
    try:
        t = P.adjust_for_splits(t, P.splits_for(sorted(t["ticker"].unique())))      # restate pre-split trades in today's shares
    except Exception:
        pass                                                                         # offline: keep raw trades; the cost-price warning still fires
    pos = P.positions(t)
    if pos.empty:
        st.info("Everything in this file has been sold, so there is nothing to show.")
        st.stop()
    q = quote_table(tuple(pos["ticker"]))
    val = P.valuation(pos, q["price"], meta())
    val["prev"], val["price_day"] = val["ticker"].map(q["prev"]), val["ticker"].map(q["day"])
    val["in_model"] = val["ticker"].isin(in_model())
    known = X.info()
    funds = [known.get(k, {}).get("fund", False) for k in val["ticker"]]
    val["sector"] = val["sector"].mask(~val["in_model"] & np.array(funds, dtype=bool), "Funds")
    return t, val


MIN_HISTORY = 60


def with_history(txns: pd.DataFrame, val: pd.DataFrame):
    """Only the holdings with enough past prices to judge their risk, and says which ones are left out."""
    ok = val["ticker"].isin([k for k in val["ticker"] if close()[k].notna().sum() >= MIN_HISTORY]) & val["ltp"].gt(0)
    if ok.all():
        return txns, val
    out = ", ".join(val.loc[~ok, "symbol"])
    if not ok.any():
        st.info(f"Too little price history: {out}.")
        st.stop()
    st.caption(f"Not included, too little price history: {out}.")
    val = val[ok].reset_index(drop=True)
    val["weight"] = val["value"] / val["value"].sum()
    return txns[txns["ticker"].isin(val["ticker"])], val


def returns_for(val: pd.DataFrame, txns: pd.DataFrame, mode: str) -> pd.Series:
    cl = close()
    if mode == "Actual history" and txns["date"].notna().any():
        r = P.portfolio_returns(txns, cl)
        if len(r) > 60:
            return r
    w = val.set_index("ticker")["weight"]
    return P.current_weights_returns(w, cl, 756)


# ---------- pages built on tickers + weights (Factors, Report, Strategy Lab, Smart Money) ----------
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"]
SERIES = [T.WHITE, T.GREY, BLUE, AMBER]                       # charts with several equal lines
SHADES = [[0, SURFACE], [1, "#E0E0E0"]]


def chart(fig: go.Figure, title: str | None = None, key: str | None = None, h: int = 340, legend: bool = True, **kw):
    """show() for a Plotly Express figure, put into the app's look first."""
    title = title or fig.layout.title.text
    T._style(fig, h, legend).update_layout(hovermode="closest", legend_title_text="", coloraxis_showscale=False)
    return show(fig, title, key=key, **kw)


def page(title: str, subtitle: str | None = None):
    setup(title)
    header(title, fresh=False)
    if subtitle:
        st.caption(subtitle)


def get_portfolio() -> dict:
    """The saved portfolio as tickers and weights, or an example one so these pages work alone."""
    end = pd.Timestamp.today().date()
    base = dict(start=(pd.Timestamp(end) - pd.DateOffset(years=5)).date(), end=end, rf=C.RISK_FREE)
    if get_txns() is not None and D.data_ready():
        _, val = current_portfolio()
        return dict(tickers=val["ticker"].tolist(), weights=val["weight"].to_numpy(), **base)
    st.caption(f"No portfolio loaded, showing an example: {', '.join(DEFAULT_TICKERS)}, equal weights.")
    return dict(tickers=list(DEFAULT_TICKERS), weights=np.full(len(DEFAULT_TICKERS), 1 / len(DEFAULT_TICKERS)), **base)
