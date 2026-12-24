"""Shared state, loaders and formatting for the Streamlit app."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from upa import config as C
from upa import data as D
from upa import portfolio as P
from upa import signals as S
from upa.universe import load_universe

PORTFOLIO_FILE = C.DATA / "portfolio.csv"

# ---- palette: black + gold, green/red for gain/loss -------------------------------------------
BG, SURFACE, SURFACE2, BORDER = "#0E0E10", "#17171B", "#1F1F25", "#2B2B33"
TEXT, MUTED = "#F3EEDD", "#A8A294"
GOLD_UI, GOLD_LIGHT = "#D4AF37", "#E6C35C"          # accents, headings, highlights
GOLD, BLUE, ROSE = "#BC9720", "#338ced", "#e24d8b"   # chart series 1-3 (validated on SURFACE, dark mode)
SILVER = "#9A9AA5"                                   # context series (benchmark)
TEAL = "#2EC4B6"                                     # a proposed / target portfolio
# One colour per entity, the same on every page and chart.
ENT = {"portfolio": GOLD, "ours": GOLD, "top25": GOLD, "spy": SILVER, "ew500": BLUE, "timing": ROSE, "current": GOLD, "target": TEAL}
GREEN, RED = "#3DD68C", "#FF6B6B"                    # gain / loss (always paired with ▲ ▼ and a sign)
AMBER = "#F0A04B"                                    # caution (trim)
# legacy aliases used by pages
ORANGE, AQUA, GRAY = BLUE, GOLD_LIGHT, SILVER
GAIN_RGBA, LOSS_RGBA = "rgba(61,214,140,.18)", "rgba(255,107,107,.22)"

CSS = f"""<style>
html, body, [data-testid="stAppViewContainer"] {{ background:{BG}; }}
.block-container {{ padding-top:1.6rem; max-width:1400px; }}
[data-testid="stCaptionContainer"] p {{ font-size:.95rem; }}
[data-testid="stSidebar"] a span {{ font-size:1.05rem; }}
[data-testid="stSidebar"] {{ background:#121215; border-right:1px solid {BORDER}; }}
[data-testid="stHeader"] {{ background:transparent; }}
h1,h2,h3 {{ color:{TEXT}; letter-spacing:.2px; }}
h2,h3 {{ border-left:3px solid {GOLD_UI}; padding-left:.6rem !important; }}
.eyebrow {{ color:{GOLD_UI}; font-size:.85rem; letter-spacing:.22em; text-transform:uppercase; margin:0 0 .1rem; }}
.page-title {{ font-size:2.6rem; font-weight:700; margin:0 0 1rem; color:{TEXT};
  background:linear-gradient(90deg,{GOLD_LIGHT},{GOLD_UI} 40%,{TEXT} 100%); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }}
.kpi, [data-testid="stMetric"] {{ background:linear-gradient(180deg,{SURFACE2},{SURFACE}); border:1px solid {BORDER};
  border-top:2px solid #4A4638; border-radius:10px; padding:.85rem 1rem; min-height:7.4rem; box-sizing:border-box; }}
.kpi {{ margin-bottom:.6rem; }}
.kpi .s.ph {{ visibility:hidden; }}
.freshness {{ color:{MUTED}; font-size:.9rem; margin:-.6rem 0 1rem; }} .freshness b {{ color:{TEXT}; font-weight:600; }}
.freshness.stale b {{ color:{AMBER}; }}
.summary {{ margin:.2rem 0 .9rem; display:flex; gap:.5rem; align-items:center; flex-wrap:wrap; color:{MUTED}; }}
.chip.trim {{ color:{AMBER}; border-color:{AMBER}; }}
.kpi .l, [data-testid="stMetricLabel"] {{ color:{MUTED}; font-size:.8rem; letter-spacing:.05em; white-space:nowrap; text-transform:uppercase; }}
.kpi .v {{ font-size:1.75rem; white-space:nowrap; font-weight:700; color:{TEXT}; line-height:1.25; }}
.kpi .s {{ font-size:1rem; font-weight:600; }}
.kpi.pos .v, .kpi .s.pos {{ color:{GREEN}; }} .kpi.neg .v, .kpi .s.neg {{ color:{RED}; }}
[data-testid="stMetricValue"] {{ color:{TEXT}; font-size:1.8rem; }}
.stButton button, .stDownloadButton button {{ border:1px solid {GOLD_UI}; color:{GOLD_LIGHT}; background:transparent; border-radius:8px; }}
.stButton button:hover, .stDownloadButton button:hover {{ background:{GOLD_UI}; color:#111; border-color:{GOLD_UI}; }}
[data-testid="stFileUploader"] section {{ background:{SURFACE}; border:1px dashed {GOLD_UI}; border-radius:10px; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:10px; overflow:hidden; }}
[data-testid="stCaptionContainer"] {{ color:{MUTED}; }}
hr {{ border-color:{BORDER}; }}
.chip {{ display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.9rem; font-weight:700; border:1px solid; }}
.chip.buy {{ color:{GREEN}; border-color:{GREEN}; }} .chip.sell {{ color:{RED}; border-color:{RED}; }}
.chip.hold {{ color:{MUTED}; border-color:{BORDER}; }}
</style>"""


TERMS_VERSION = "2026-12"
TERMS_FILE = C.DATA / ".terms_accepted"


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


def _terms_gate():
    st.markdown('<p class="eyebrow">Before you start</p><h1 class="page-title">Terms of use</h1>', unsafe_allow_html=True)
    st.markdown("- This is **analysis software, not investment advice**. The author is not a registered investment adviser or broker-dealer.\n"
                "- BUY / HOLD / SELL are statistical outputs on past data. **You can lose money.** You alone decide and place your own orders.\n"
                "- Your portfolio file stays on this computer. Tickers are sent to Yahoo Finance to get prices.")
    with st.expander("Read the full terms"):
        for f in ("TERMS.md", "DISCLAIMER.md"):
            p = ROOT / f
            if p.exists():
                st.markdown(p.read_text(encoding="utf-8"))
    if st.checkbox("I have read and accept the Terms and Disclaimer") and st.button("Continue"):
        TERMS_FILE.parent.mkdir(parents=True, exist_ok=True)
        TERMS_FILE.write_text(f"{TERMS_VERSION}|{pd.Timestamp.now():%Y-%m-%d %H:%M}")
        st.session_state["terms_ok"] = True
        st.rerun()
    st.stop()


def setup(title: str):
    """Page chrome. st.set_page_config lives in the router (Home.py)."""
    st.markdown(CSS, unsafe_allow_html=True)
    if not _terms_ok():
        _terms_gate()
    with st.sidebar:
        st.caption("Educational tool, not investment advice.")


def header(title: str, eyebrow: str | None = None, fresh: bool = True):
    """Page title plus one line saying how old the data is (stale after 3 days)."""
    eb = f'<p class="eyebrow">{eyebrow}</p>' if eyebrow else ""
    st.markdown(f'{eb}<h1 class="page-title">{title}</h1>', unsafe_allow_html=True)
    if fresh and D.data_ready():
        d = D.last_data_date()
        age = (pd.Timestamp.today().normalize() - d.normalize()).days
        stale = " stale" if age > 3 else ""
        note = "today" if age <= 0 else f"{age} day{'s' if age != 1 else ''} old"
        hint = " · run scripts/daily.py" if stale else ""
        st.markdown(f'<div class="freshness{stale}">Prices as of <b>{d:%d %b %Y}</b> · {note}{hint}</div>', unsafe_allow_html=True)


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
    tip = f' title="{html.escape(help, quote=True)}"' if help else ""
    mark = " ⓘ" if help else ""
    card = f'<div class="kpi {tone or ""}"{tip}><div class="l">{label}{mark}</div><div class="v">{value}</div>{sub_html}</div>'
    st.markdown(card.replace("$", "&#36;"), unsafe_allow_html=True)              # a bare $ starts a formula in Streamlit markdown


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
    """Escape $ for st.caption / st.info / st.warning, where two of them would turn into a formula."""
    return text.replace("$", "\\$")


def pct(x: float, d: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x*100:+.{d}f}%" if sign else f"{x*100:.{d}f}%"


def style_fig(fig: go.Figure, h: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=56, b=8), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#D9D3C0", size=14), showlegend=legend, hovermode="x unified",
                      title=dict(font=dict(size=17, color=TEXT), x=0.01, y=0.97, yanchor="top"),
                      hoverlabel=dict(bgcolor=SURFACE2, bordercolor=GOLD_UI, font=dict(color=TEXT)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#D9D3C0", size=13)))
    fig.update_xaxes(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED, size=13))
    fig.update_yaxes(gridcolor=BORDER, zeroline=False, tickfont=dict(color=MUTED, size=13))
    return fig


def signal_style(v: str) -> str:
    return {"BUY": f"color:{GREEN};font-weight:700", "ADD": f"color:{GREEN};font-weight:700",
            "SELL": f"color:{RED};font-weight:700", "TRIM": f"color:{AMBER};font-weight:700"}.get(v, f"color:{MUTED}")


def gain_style(v) -> str:
    return f"color:{GREEN}" if v > 0 else (f"color:{RED}" if v < 0 else "")


SECTOR_SHORT = {"Information Technology": "Technology", "Communication Services": "Communication", "Consumer Discretionary": "Cons. discretionary",
                "Consumer Staples": "Cons. staples"}
short_sector = lambda s: SECTOR_SHORT.get(s, s)

SIGNAL_LABEL = {"BUY": "▲ BUY", "ADD": "▲ ADD", "SELL": "▼ SELL", "TRIM": "▼ TRIM", "HOLD": "● HOLD"}
DIVERGING = [[0, "#B03A3A"], [0.5, SURFACE2], [1, "#1E9E5A"]]   # loss → neutral → gain
CORR_SCALE = [[0, BLUE], [0.5, SURFACE2], [1, GOLD_UI]]


# ---------- data ----------
@st.cache_data(ttl=600, show_spinner=False)
def close() -> pd.DataFrame:
    return D.load("close")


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
    return S.build_signals(pd.read_parquet(f), meta())


def timing_note() -> str:
    """One honest line under every table of signals: how following them did in the test."""
    f = C.MODELS / "timing.json"
    if not f.exists():
        return ""
    j = json.load(open(f))
    a, b = j["strategy"]["all"]["return_ann"] * 100, j["spy"]["all"]["return_ann"] * 100
    return f"Following these signals since 2022 returned {a:+.1f}% a year in the test; SPY returned {b:+.1f}%." + (" Treat them as information, not advice." if a < b else "")


@st.cache_data(ttl=300, show_spinner=False)
def _quotes(tickers: tuple) -> pd.DataFrame:
    return D.live_quotes(list(tickers), prices(tickers))


def quotes(tickers: tuple) -> pd.Series:
    return _quotes(tuple(tickers))["last"]


def prev_close(tickers: tuple) -> pd.Series:
    return _quotes(tuple(tickers))["prev"]


@st.cache_data(ttl=3600, show_spinner="Loading prices…")
def _extra(tickers: tuple) -> pd.DataFrame:
    return D.extra_close(list(tickers))


def prices(tickers) -> pd.DataFrame:
    """Close history for any tickers. ETFs and stocks outside the S&P 500 are fetched from Yahoo on first use."""
    cl = close()
    out = [t for t in dict.fromkeys(tickers) if t not in cl.columns]
    if out:
        cl = cl.join(_extra(tuple(sorted(out))))
    return cl[[t for t in dict.fromkeys(tickers) if t in cl.columns]]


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
        st.info("Add a portfolio first.")
        if st.button("Go to Portfolio"):
            st.switch_page("pages/0_Portfolio.py")
        st.stop()
    known = prices(t["ticker"].unique())
    t = t[t["ticker"].isin(known.columns)]
    if t.empty:
        st.error("None of these tickers have price data.")
        st.stop()
    try:
        t = P.adjust_for_splits(t, P.splits_for(sorted(t["ticker"].unique())))      # restate pre-split trades in today's shares
    except Exception:
        pass                                                                         # offline: keep raw trades; the cost-price warning still fires
    pos = P.positions(t)
    if pos.empty:
        st.info("Everything in this file has been sold. There are no open positions to analyze.")
        st.stop()
    val = P.valuation(pos, quotes(tuple(pos["ticker"])), meta())
    return t, val


def returns_for(val: pd.DataFrame, txns: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "Actual history" and txns["date"].notna().any():
        r = P.portfolio_returns(txns, prices(txns["ticker"].unique()))
        if len(r) > 60:
            return r
    w = val.set_index("ticker")["weight"]
    return P.current_weights_returns(w, prices(w.index), 756)


# ---------- pages built on tickers + weights (Factors, Report, Strategy Lab, Smart Money) ----------
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"]
pio.templates["gold"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D9D3C0", size=14),
    colorway=[GOLD, SILVER, BLUE, ROSE, TEAL, AMBER], title=dict(font=dict(size=17, color=TEXT)),
    xaxis=dict(gridcolor=BORDER, zeroline=False), yaxis=dict(gridcolor=BORDER, zeroline=False)))
pio.templates.default = "plotly_dark+gold"


def chart(fig: go.Figure, **kw):
    """st.plotly_chart in the app's own colours (Streamlit's theme would override them)."""
    return st.plotly_chart(fig, width="stretch", theme=None, **kw)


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
