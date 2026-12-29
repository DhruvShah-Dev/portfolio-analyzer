"""The look of the whole app: black, white text, green / red for profit / loss, grey for neutral."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLACK, PANEL, LINE, WHITE, GREY, DIM = "#000000", "#0A0A0A", "#262626", "#FFFFFF", "#9A9A9A", "#5E5E5E"
UP, DOWN = "#00D26A", "#FF4D4D"
UP_FILL, DOWN_FILL = "rgba(0,210,106,.16)", "rgba(255,77,77,.18)"
MONO = "ui-monospace, 'Cascadia Mono', Consolas, 'SF Mono', Menlo, monospace"
CFG = {"displayModeBar": False}

CSS = f"""<style>
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background:{BLACK} !important; }}
[data-testid="stSidebar"] {{ border-right:1px solid {LINE} !important; }}
.stApp {{ --primary-color:{WHITE}; }}
.block-container {{ max-width:1240px; }}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li {{ color:{WHITE}; }}
.stApp h3 {{ border-left:0; padding-left:0; font-family:{MONO}; font-size:.95rem; font-weight:500; letter-spacing:.14em; text-transform:uppercase; color:{GREY}; padding-top:1.4rem; }}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{ color:{GREY} !important; opacity:1 !important; }}
.stApp .st-key-sim_note p {{ font-size:.85rem; }}
.sim-title {{ font-family:{MONO}; font-size:1rem; letter-spacing:.42em; text-transform:uppercase; color:{WHITE}; margin:0 0 1.2rem; border-bottom:1px solid {LINE}; padding-bottom:.8rem; font-weight:500; }}
.stApp button[data-variant], .stApp .stButton button, .stApp .stDownloadButton button, .stApp [data-testid="stBaseButton-segmented_control"], .stApp [data-testid="stPopover"] button {{
  background:{BLACK} !important; color:{WHITE} !important; border:1px solid #3A3A3A !important; border-radius:0 !important; }}
.stApp .stButton button:hover, .stApp .stDownloadButton button:hover, .stApp [data-testid="stPopover"] button:hover {{ background:{WHITE} !important; color:{BLACK} !important; border-color:{WHITE} !important; }}
.stApp .stButton button:hover p, .stApp .stDownloadButton button:hover p, .stApp [data-testid="stPopover"] button:hover p {{ color:{BLACK} !important; }}
.stApp button:disabled {{ opacity:.35; }}
.stApp [data-testid="stBaseButton-segmented_controlActive"], .stApp button[aria-checked="true"], .stApp button[aria-pressed="true"] {{ background:{WHITE} !important; color:{BLACK} !important; border:1px solid {WHITE} !important; border-radius:0 !important; }}
.stApp [data-testid="stBaseButton-segmented_controlActive"] p, .stApp button[aria-checked="true"] p {{ color:{BLACK} !important; }}
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp input, .stApp [data-testid="stNumberInputContainer"], .stApp [data-testid="stNumberInputContainer"] button {{
  background:{BLACK} !important; color:{WHITE} !important; border-color:#3A3A3A !important; border-radius:0 !important; caret-color:{WHITE}; }}
.stApp [data-baseweb="select"] > div:focus-within, .stApp [data-baseweb="input"]:focus-within, .stApp [data-testid="stNumberInputContainer"]:focus-within {{ border-color:{WHITE} !important; box-shadow:none !important; }}
.stApp [data-testid="stMultiSelect"] [role="group"][data-rac], .stApp [data-testid="stSelectbox"] [role="group"], .stApp [data-testid="stDateInputField"], .stApp [data-testid="stTextInputRootElement"] {{
  background:{BLACK} !important; border-color:#3A3A3A !important; border-radius:0 !important; }}
.stApp [data-testid="stMultiSelect"] [role="group"][data-rac]:focus-within, .stApp [data-testid="stSelectbox"] [role="group"]:focus-within, .stApp [data-testid="stDateInputField"]:focus-within {{ border-color:{WHITE} !important; }}
.stApp [data-testid="stSelectbox"] button, .stApp [data-testid="stMultiSelect"] button {{ background:transparent !important; border-radius:0 !important; }}
.stApp [data-tag] {{ background:#222 !important; color:{WHITE} !important; border-radius:0 !important; }}
.stApp [data-testid="stDateInputField"] [role="spinbutton"]:focus, .stApp [data-testid="stDateInputField"] [data-focused] {{ background:{WHITE} !important; color:{BLACK} !important; border-radius:0 !important; }}
[role="listbox"], [role="dialog"], [data-testid="stPopoverBody"] {{ background:{PANEL} !important; border-color:#3A3A3A !important; border-radius:0 !important; }}
[role="option"] {{ color:{WHITE} !important; }} [role="option"][data-focused], [role="option"][data-hovered], [role="option"][aria-selected="true"] {{ background:#262626 !important; }}
[data-testid="stDateInputCalendar"] h2 {{ border-left:0 !important; }}
[data-testid="stDateInputCalendar"] [data-selected] {{ background:{WHITE} !important; color:{BLACK} !important; }}
.stApp [data-testid="stCheckbox"] label:has(input:checked) > span:first-of-type, .stApp [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type:not([data-testid]) {{ background:{WHITE} !important; border-color:{WHITE} !important; }}
.stApp [data-testid="stCheckbox"] label:has(input[role="switch"]:checked) > div:first-of-type:not([data-testid]) > div {{ background:{BLACK} !important; }}
@media (max-width:640px) {{
  .st-key-sim_rules_box [data-testid="stHorizontalBlock"], .st-key-sim_examples [data-testid="stHorizontalBlock"], .st-key-sim_setup [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; gap:.5rem; }}
  .st-key-sim_rules_box [data-testid="stColumn"], .st-key-sim_examples [data-testid="stColumn"], .st-key-sim_setup [data-testid="stColumn"] {{ flex:1 1 calc(50% - .5rem) !important; min-width:calc(50% - .5rem) !important; width:auto !important; }}
  .st-key-sim_setup [data-testid="stColumn"]:nth-child(-n+2) {{ flex-basis:100% !important; }}
  .st-key-sim_rules_box [data-testid="stColumn"]:nth-child(5) {{ flex-basis:100% !important; border-bottom:1px solid {LINE}; padding-bottom:.6rem; }}
}}
.stApp [data-testid="stAlertContainer"] {{ background:{PANEL} !important; border:1px solid #3A3A3A; border-left:3px solid {GREY}; border-radius:0; }}
.stApp [data-testid="stAlertContainer"] p, .stApp [data-testid="stAlertContainer"] svg {{ color:{WHITE} !important; }}
.stApp :focus-visible {{ outline:2px solid {WHITE} !important; outline-offset:1px; }}
.sim-hero {{ font-family:{MONO}; margin:1.6rem 0 .4rem; }}
.sim-hero .flow {{ font-size:clamp(1.5rem, 4.6vw, 3.3rem); font-weight:600; color:{WHITE}; line-height:1.15; overflow-wrap:anywhere; }}
.sim-hero .flow i {{ color:{DIM}; font-style:normal; font-weight:400; }}
.sim-hero .chg {{ font-size:clamp(1.05rem, 2.2vw, 1.5rem); font-weight:600; margin-top:.3rem; }}
.up {{ color:{UP}; }} .down {{ color:{DOWN}; }} .flat {{ color:{GREY}; }}
.sim-facts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); border-top:1px solid {LINE}; border-bottom:1px solid {LINE}; margin:1rem 0 .4rem; font-family:{MONO}; }}
.sim-facts div {{ padding:.7rem .8rem .7rem 0; }}
.sim-facts span {{ display:block; color:{GREY}; font-size:.78rem; }}
.sim-facts b {{ font-size:1.05rem; font-weight:600; color:{WHITE}; overflow-wrap:anywhere; }}
.sim-facts b.up {{ color:{UP}; }} .sim-facts b.down {{ color:{DOWN}; }}
.sim-tbl {{ max-height:460px; overflow:auto; border:1px solid {LINE}; }}
.sim-tbl table {{ width:100%; border-collapse:collapse; font-family:{MONO}; font-size:.86rem; color:{WHITE}; margin:0; }}
.sim-tbl th {{ position:sticky; top:0; background:{BLACK}; color:{GREY}; font-weight:500; text-align:right; padding:.55rem .7rem; border:0; border-bottom:1px solid #3A3A3A; white-space:nowrap; }}
.sim-tbl td {{ text-align:right; padding:.42rem .7rem; border:0; border-bottom:1px solid #161616; white-space:nowrap; font-variant-numeric:tabular-nums; }}
.sim-hero .lab {{ font-size:.85rem; color:{GREY}; margin-bottom:.15rem; }}
.sim-hero .sub {{ font-size:1rem; color:{GREY}; margin-top:.3rem; }} .sim-hero .sub.up {{ color:{UP}; }} .sim-hero .sub.down {{ color:{DOWN}; }}
.sim-facts > div, .kpi, .sim-hero .lab {{ position:relative; }}
.sim-facts span.tip, .kpi span.tip, .sim-hero span.tip, .tipbox span.tip {{ display:inline-block; width:1.15em; height:1.15em; line-height:1.1em; margin-left:.4em; border:1px solid {GREY}; border-radius:50%; text-align:center; font:italic 600 .72rem/1.1em Georgia, serif; color:{WHITE}; cursor:help; vertical-align:middle; }}
.tip em {{ display:none; position:absolute; left:0; top:2.3rem; z-index:9999; width:max-content; max-width:min(250px, 78vw); padding:.6rem .7rem; background:#161616; border:1px solid #4A4A4A; color:{WHITE}; font:400 .85rem/1.4 "Source Sans", "Source Sans Pro", sans-serif; text-align:left; white-space:normal; letter-spacing:0; text-transform:none; }}
.tipbox {{ position:relative; top:-.55rem; }}
.tipbox .tip em {{ left:50%; transform:translateX(-50%); }}
.tip:hover em, .tip:focus em {{ display:block; }}
.tip:hover, .tip:focus {{ background:{WHITE}; color:{BLACK} !important; }}
.sim-facts > div:last-child:not(:first-child) .tip em {{ left:auto; right:0; }}
[data-testid="stTooltipIcon"] svg {{ display:none !important; }}
[data-testid="stTooltipIcon"] button::after, [data-testid="stTooltipIcon"] [data-testid="stTooltipHoverTarget"]:not(:has(button))::after {{ content:"i"; display:inline-block; width:1.15em; height:1.15em; border:1px solid {GREY}; border-radius:50%; text-align:center; font:italic 600 .72rem/1.1em Georgia, serif; color:{WHITE}; text-transform:none; letter-spacing:0; }}
[role="tooltip"]:has([data-testid="stTooltipContent"]) {{ max-width:min(340px, calc(100vw - 16px)) !important; box-sizing:border-box; }}
[role="tooltip"] [data-testid="stTooltipContent"] {{ max-width:100% !important; box-sizing:border-box; white-space:normal; overflow-wrap:anywhere; }}
.stApp [data-testid="stTooltipIcon"] button {{ background:transparent !important; border:0 !important; }}
.act {{ font-family:{MONO}; border-top:1px solid {LINE}; margin-bottom:.8rem; }}
.act-row {{ display:grid; grid-template-columns:minmax(150px,1.2fr) repeat(4,minmax(95px,.8fr)) minmax(170px,1.6fr); gap:.3rem 1rem; padding:.85rem 0; border-bottom:1px solid {LINE}; align-items:start; }}
.act-row strong {{ display:block; font-size:1.05rem; font-weight:600; color:{WHITE}; }} .act-row .do {{ font-size:.95rem; }}
.act-row small {{ display:block; color:{GREY}; font-size:.76rem; }} .act-row b {{ font-weight:600; font-size:.95rem; color:{WHITE}; }}
.act-row b.up {{ color:{UP}; }} .act-row b.down {{ color:{DOWN}; }} .act-row .why {{ font-size:.86rem; color:#C8C8C8; }}
@media (max-width:900px) {{ .act-row {{ grid-template-columns:repeat(4,1fr); }} .act-row .who, .act-row .why {{ grid-column:1 / -1; }} }}
@media (max-width:640px) {{ .act-row {{ grid-template-columns:1fr 1fr; }} .stApp [data-testid="stButtonGroup"] [role="radiogroup"], .stApp [data-testid="stButtonGroup"] > div {{ flex-wrap:wrap; }} .sim-facts {{ grid-template-columns:1fr 1fr !important; }} .sim-facts > div:nth-child(even) .tip em {{ left:auto; right:0; }} .sim-facts > div:nth-child(odd) .tip em {{ left:0 !important; right:auto !important; }} }}
.sim-tbl .l {{ text-align:left; }} .sim-tbl .g {{ color:{GREY}; }}
</style>"""


def rs(x, sign: bool = False) -> str:
    """Whole dollars: $1,234,567, with the sign before the $."""
    if x is None or not np.isfinite(x):
        return "–"
    n = round(x)
    return f"{'-' if n < 0 else '+' if sign and n > 0 else ''}${abs(n):,}"


def _html(s: str) -> str:
    """Two bare $ in Streamlit markdown would turn into a formula."""
    return s.replace("$", "&#36;")


def tone(x) -> str:
    return "flat" if x is None or not np.isfinite(x) or abs(x) < 1e-9 else ("up" if x > 0 else "down")


def hero(start: float, final: float) -> str:
    d = final - start
    mark = {"up": "▲", "down": "▼", "flat": "■"}[tone(round(d))]
    return _html((f'<div class="sim-hero"><div class="flow">{rs(start)} <i>→</i> {rs(final)}</div>'
            f'<div class="chg {tone(round(d))}">{mark} {rs(d, True)} &nbsp;{d / start * 100:+.1f}%</div></div>'))


def headline(label: str, text: str, sub: str = "", tone: str | None = None, help: str | None = None) -> str:
    """The one answer a page gives, in large type."""
    big = html.escape(text).replace("→", "<i>→</i>")
    return _html((f'<div class="sim-hero"><div class="lab">{html.escape(label)}{tip(help)}</div><div class="flow">{big}</div>'
            + (f'<div class="sub {tone or ""}">{html.escape(sub)}</div>' if sub else "") + "</div>"))


def _whole(text: str) -> str:
    """Escaped text in which a minus sign never ends a line without its amount."""
    return html.escape(text).replace("−$", "−\u2060$").replace("-$", "-\u2060$")


def tip(text: str | None) -> str:
    """The small (i). Opens on hover, tap and keyboard focus."""
    return _html(f'<span class="tip" tabindex="0" role="note" aria-label="{html.escape(text, quote=True)}">i<em>{html.escape(text)}</em></span>' if text else "")


def actions(rows) -> str:
    """Instructions, one per stock. rows: (stock, what to do, tone, [(label, text, tone)] x 4, why)."""
    cell = lambda a, b, t: f'<div><small>{html.escape(a)}</small><b class="{t or ""}">{html.escape(b)}</b></div>'
    return _html('<div class="act">' + "".join(
        f'<div class="act-row"><div class="who"><strong>{html.escape(n)}</strong><span class="do {t or ""}">{html.escape(do)}</span></div>{"".join(cell(*c) for c in cells)}<div class="why"><small>Why</small>{html.escape(why)}</div></div>'
        for n, do, t, cells, why in rows) + "</div>")


def facts(items) -> str:
    """items: (label, text, tone or None[, hover help])."""
    return _html('<div class="sim-facts">' + "".join(f'<div><span>{html.escape(i[0])}{tip(i[3] if len(i) > 3 else "")}</span><b class="{i[2] or ""}">{_whole(i[1])}</b></div>' for i in items) + "</div>")


def trade_table(t: pd.DataFrame) -> str:
    head = '<tr><th class="l">Date</th><th class="l">Action</th><th class="l">Stock</th><th>Qty</th><th>Price</th><th>Value</th><th>Charges</th><th>Profit / loss</th><th>Shares left</th><th class="l">Why</th></tr>'
    rows = []
    for r in t.itertuples():
        buy = r.side == "BUY"
        pnl = "" if buy else f'<span class="{tone(round(r.pnl))}">{rs(r.pnl, True)}</span>'
        rows.append(f'<tr><td class="l g">{r.date:%d %b %Y}</td><td class="l">{"▲ BUY" if buy else "▼ SELL"}</td><td class="l">{html.escape(r.ticker)}</td><td>{r.qty:,}</td>'
                    f'<td>${r.price:,.2f}</td><td>{rs(r.value)}</td><td class="g">${r.charges:,.2f}</td><td>{pnl}</td><td class="g">{r.shares:,}</td><td class="l g">{html.escape(r.why)}</td></tr>')
    return _html(f'<div class="sim-tbl" tabindex="0"><table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>')


# ------------------------------------------------------------------ charts
def _style(fig: go.Figure, h: int, legend: bool = True) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=4, r=8, t=12, b=8), plot_bgcolor=BLACK, paper_bgcolor=BLACK, font=dict(family=MONO, color=GREY, size=12), showlegend=legend,
                      hovermode="x unified", hoverlabel=dict(bgcolor="#111", bordercolor="#3A3A3A", font=dict(color=WHITE, family=MONO)), dragmode=False,
                      legend=dict(orientation="h", yanchor="top", y=-0.1, x=0, xanchor="left", font=dict(color=GREY)))
    fig.update_xaxes(showgrid=False, linecolor=LINE, zeroline=False, fixedrange=True, automargin=True)
    fig.update_yaxes(gridcolor="#151515", zeroline=False, fixedrange=True, automargin=True)
    return fig


def _dollar_axis(lo: float, hi: float) -> dict:
    """Round tick marks: $95,000, $1.2M."""
    raw = max(hi - lo, 1) / 5
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    v = np.arange(np.ceil(lo / step) * step, hi + step / 2, step)
    v = v[(v >= lo) & (v <= hi)]
    g = lambda x: f"{x:.2f}".rstrip("0").rstrip(".")

    def lab(x):
        a, m = abs(x), "-" if x < 0 else ""
        return f"{m}${g(a / 1e6)}M" if a >= 1e6 and step >= 1e4 else f"{m}${a:,.2f}" if step < 1 else f"{m}${a:,.0f}"
    return dict(tickmode="array", tickvals=v.tolist(), ticktext=[lab(x) for x in v], tickprefix="")


def money(eq: pd.Series, hold: pd.Series | None, spy: pd.Series | None, amount, h: int = 380, you: str = "You", hold_name: str = "Just holding") -> go.Figure:
    """White line = you. Green fill above the money put in, red below. amount: one number, or a series when money was added over time."""
    fig, x, base = go.Figure(), eq.index, np.broadcast_to(np.asarray(amount, dtype=float), len(eq))
    for y, col in ((np.maximum(eq.values, base), UP_FILL), (np.minimum(eq.values, base), DOWN_FILL)):
        fig.add_scatter(x=x, y=base, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=col, hoverinfo="skip", showlegend=False)
    if spy is not None:
        fig.add_scatter(x=spy.index, y=spy, name="SPY", mode="lines", line=dict(color=GREY, width=1.3, dash="dot"), hovertemplate="$%{y:,.0f}")
    if hold is not None:
        fig.add_scatter(x=hold.index, y=hold, name=hold_name, mode="lines", line=dict(color=GREY, width=1.6), hovertemplate="$%{y:,.0f}")
    if isinstance(amount, pd.Series):
        fig.add_scatter(x=x, y=base, name="Money put in", mode="lines", line=dict(color=DIM, width=1.3, dash="dash", shape="hv"), hovertemplate="$%{y:,.0f}")
    fig.add_scatter(x=x, y=eq, name=you, mode="lines", line=dict(color=WHITE, width=2.4), hovertemplate="$%{y:,.0f}")
    every = [s for s in (eq, hold, spy) if s is not None]
    lo, hi = min(min(s.min() for s in every), base.min()), max(max(s.max() for s in every), base.max())
    pad = (hi - lo) * .05 or abs(hi) * .05 or 1
    fig.update_yaxes(range=[lo - pad, hi + pad], **_dollar_axis(lo - pad, hi + pad))
    return _style(fig, h)


def replay(price: pd.Series, tr: pd.DataFrame, eq: pd.Series, amount: float, steps: int = 90, h: int = 620) -> go.Figure:
    """Opens on the finished picture. Play redraws it from the first day, in the browser."""
    x = price.index
    grid = np.unique(np.linspace(0, len(x) - 1, min(len(x), 220)).astype(int))
    stops = np.unique(np.linspace(0, len(grid) - 1, min(len(grid), steps)).astype(int))
    avg = pd.Series(np.nan, x)
    for r in tr.itertuples():
        avg.loc[r.date:] = r.avg if r.shares > 0 else np.nan
    top = max(tr["qty"].max(), 1) if len(tr) else 1
    span = (price.max() - price.min()) or price.max() * .1

    days, pv, av, ev = [f"{d:%Y-%m-%d}" for d in x], price.round(2).tolist(), [None if v != v else round(v, 2) for v in avg], eq.round(0).tolist()
    b, s = tr[tr["side"] == "BUY"], tr[tr["side"] == "SELL"]
    text = lambda q: [f"{r.side} {r.qty:,} at ${r.price:,.2f}<br>{r.why}" + ("" if r.side == "BUY" else f"<br>{rs(r.pnl, True)}") for r in q.itertuples()]
    dots = [dict(x=[f"{d:%Y-%m-%d}" for d in q["date"]], y=(q["price"] + k * span * .035).round(2).tolist(), text=text(q), size=(9 + 11 * np.sqrt(q["qty"].astype(float) / top)).round(1).tolist(), date=q["date"].values)
            for q, k in ((b, -1), (s, 1))]
    sell_col = [UP if p > 0 else DOWN if p < 0 else GREY for p in s["pnl"]]

    m0, m1 = min(eq.min(), amount), max(eq.max(), amount)
    gap = (m1 - m0) * .18 or amount * .05
    label_y = m1 + gap * 1.4                                  # above the money line, so the amount is always readable

    def parts(end):
        """Only what changes from one step to the next. Styling is set once, on the first drawing."""
        g = grid[grid <= end]
        d, now = [days[i] for i in g], ev[end]
        col = UP if now > amount else DOWN if now < amount else GREY
        nb, ns = (int((q["date"] <= x[end].to_datetime64()).sum()) for q in dots)
        mark = lambda q, n, **m: dict(type="scatter", x=q["x"][:n], y=q["y"][:n], text=q["text"][:n], marker=dict(size=q["size"][:n], **m))
        return [dict(type="scatter", x=d, y=[pv[i] for i in g]), dict(type="scatter", x=d, y=[av[i] for i in g]), mark(dots[0], nb), mark(dots[1], ns, color=sell_col[:ns]),
                dict(type="scatter", x=d, y=[ev[i] for i in g], line=dict(color=col)),
                dict(type="scatter", x=[days[end]] * 2, y=[now, label_y], text=["", rs(now)], textposition="middle left" if end > len(x) * .3 else "middle right", marker=dict(color=col, size=[8, 0]), textfont=dict(color=col))]

    look = [dict(mode="lines", line=dict(color=WHITE, width=1.6), name="Price", hovertemplate="$%{y:,.2f}"),
            dict(mode="lines", line=dict(color=GREY, width=1.3, dash="dash", shape="hv"), name="Your average price", hovertemplate="$%{y:,.2f}"),
            dict(mode="markers", marker=dict(opacity=1, symbol="triangle-up", color=BLACK, line=dict(color=WHITE, width=1.6)), name="Buy", hovertemplate="%{text}<extra></extra>"),
            dict(mode="markers", marker=dict(opacity=1, symbol="triangle-down"), name="Sell (green = profit, red = loss)", hovertemplate="%{text}<extra></extra>"),
            dict(mode="lines", line=dict(width=2), name="Your money", showlegend=False, hovertemplate="$%{y:,.0f}"),
            dict(mode="markers+text", textfont=dict(size=15, family=MONO), showlegend=False, hoverinfo="skip", cliponaxis=False)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.68, .32], vertical_spacing=.05)
    for i, (t, k) in enumerate(zip(parts(len(x) - 1), look)):
        fig.add_trace(go.Scatter(t).update(k, overwrite=False), row=1 if i < 4 else 2, col=1)
    fig.frames = [go.Frame(data=parts(int(grid[k])), name=str(i), traces=list(range(6))) for i, k in enumerate(stops)]
    _style(fig, h)
    pad = pd.Timedelta(days=max(2, int((x[-1] - x[0]).days * .02)))
    fig.update_xaxes(range=[x[0] - pad, x[-1] + pad])
    fig.update_xaxes(showticklabels=True, row=2, col=1)
    lo, hi = float(price.min()), float(price.max())
    if len(tr):
        lo, hi = min(lo, tr["price"].min()), max(hi, tr["price"].max())
    fig.update_yaxes(range=[lo - span * .12, hi + span * .12], tickprefix="$", tickformat=",", row=1, col=1)
    fig.update_yaxes(range=[m0 - gap, m1 + gap * 2], **_dollar_axis(m0 - gap, m1 + gap * 2), row=2, col=1)
    fig.add_shape(type="line", x0=x[0], x1=x[-1], y0=amount, y1=amount, line=dict(color=DIM, width=1, dash="dot"), row=2, col=1)
    go_ = dict(frame=dict(duration=70, redraw=False), transition=dict(duration=0), mode="immediate")
    fig.update_layout(
        hovermode="closest", margin=dict(l=4, r=8, t=12, b=8), legend=dict(y=1.02, yanchor="bottom"),
        updatemenus=[dict(type="buttons", direction="left", x=0, xanchor="left", y=-.1, yanchor="top", showactive=False, bgcolor=BLACK, bordercolor="#5A5A5A", font=dict(color=WHITE, family=MONO, size=14), pad=dict(t=8),
                          buttons=[dict(label="▶ Play", method="animate", args=[None, {**go_, "fromcurrent": False}]), dict(label="❚❚", method="animate", args=[[None], {**go_, "frame": dict(duration=0, redraw=False)}])])],
        sliders=[dict(active=len(stops) - 1, x=.42, len=.58, y=-.1, yanchor="top", pad=dict(t=2, b=4), bgcolor="#2A2A2A", activebgcolor=WHITE, bordercolor=BLACK, ticklen=0, minorticklen=0, tickcolor=BLACK,
                      font=dict(color=BLACK, size=1), currentvalue=dict(font=dict(color=WHITE, family=MONO, size=14), xanchor="right", offset=8),
                      steps=[dict(label=f"{x[int(grid[k])]:%d %b %Y}", method="animate", args=[[str(i)], {**go_, "frame": dict(duration=0, redraw=False)}]) for i, k in enumerate(stops)])])
    return fig


def bars(x, y, hover, h: int = 300, suffix: str = "", prefix: str = "", horizontal: bool = False, color=None, text=None, room: float = .16) -> go.Figure:
    """Green above zero, red below. color: one colour or a list, for amounts that are neither profit nor loss."""
    y = np.asarray(y, dtype=float)
    col = color or [UP if v > 0 else DOWN if v < 0 else GREY for v in y]
    k = dict(x=y, y=list(x), orientation="h") if horizontal else dict(x=list(x), y=y)
    fig = go.Figure(go.Bar(**k, marker=dict(color=col, line_width=0), customdata=list(hover), hovertemplate="%{customdata}<extra></extra>"))
    _style(fig, h, False)
    if text is not None:
        fig.update_traces(text=list(text), textposition="outside", textfont=dict(color=WHITE), cliponaxis=False)
        lo, hi = min(np.nanmin(y), 0), max(np.nanmax(y), 0)
        room = (hi - lo) * room or 1
        (fig.update_xaxes if horizontal else fig.update_yaxes)(range=[lo - (room if lo < 0 else 0), hi + (room if hi > 0 else 0)])
    fig.update_layout(hovermode="closest", bargap=.18 if len(y) > 6 else .7 if horizontal is False else .45)
    if prefix and len(y):
        lo, hi = min(y.min(), 0), max(y.max(), 0)
        (fig.update_xaxes if horizontal else fig.update_yaxes)(**_dollar_axis(lo * 1.05, hi * 1.05 or 1))
        prefix = ""
    (fig.update_xaxes if horizontal else fig.update_yaxes)(ticksuffix=suffix, tickprefix=prefix, zeroline=True, zerolinecolor="#4A4A4A", gridcolor="#151515")
    if horizontal:
        fig.update_yaxes(tickfont=dict(color=WHITE), gridcolor=BLACK)
    return fig


def lines(series: dict, h: int = 380, prefix: str = "", suffix: str = "", fmt: str = ",.1f") -> go.Figure:
    """First series is the one that matters (white); the rest are grey, told apart by dash."""
    look = [dict(color=WHITE, width=2.4), dict(color=GREY, width=1.6), dict(color=GREY, width=1.4, dash="dot"), dict(color=DIM, width=1.6, dash="dash")]
    fig = go.Figure()
    for (name, y), ln in list(zip(series.items(), look))[::-1]:
        fig.add_scatter(x=y.index, y=y, name=name, mode="lines", line=ln, hovertemplate=f"{prefix}%{{y:{fmt}}}{suffix}")
    _style(fig, h, len(series) > 1)
    if prefix == "$":
        lo, hi = min(y.min() for y in series.values()), max(y.max() for y in series.values())
        fig.update_yaxes(**_dollar_axis(lo, hi))
    else:
        fig.update_yaxes(ticksuffix=suffix)
    fig.update_layout(legend_traceorder="reversed")
    return fig


def _split_band(fig, x, lo, hi, base, up, down, **kw):
    """Shade between lo and hi: green where it is above base, red where below."""
    for a, b, col in ((np.maximum(lo, base), np.maximum(hi, base), up), (np.minimum(hi, base), np.minimum(lo, base), down)):
        fig.add_scatter(x=x, y=a, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False, **kw)
        fig.add_scatter(x=x, y=b, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=col, hoverinfo="skip", showlegend=False, **kw)


def fan(x, f: pd.DataFrame, base: float, h: int = 400, dollars: bool = True) -> go.Figure:
    """f: p5, p25, p50, p75, p95 in the units of base. Dark shade = half of the outcomes, light = nine in ten."""
    fig = go.Figure()
    _split_band(fig, x, f["p5"].values, f["p95"].values, base, "rgba(0,210,106,.14)", "rgba(255,77,77,.16)")
    _split_band(fig, x, f["p25"].values, f["p75"].values, base, "rgba(0,210,106,.24)", "rgba(255,77,77,.28)")
    v = (lambda s: [rs(i) for i in s]) if dollars else (lambda s: [f"{i:+.0f}%" for i in s])
    fig.add_scatter(x=x, y=f["p50"], name="Middle outcome", mode="lines", line=dict(color=WHITE, width=2.2), customdata=np.c_[v(f["p5"]), v(f["p50"]), v(f["p95"])],
                    hovertemplate="%{customdata[1]}<br>9 in 10: %{customdata[0]} to %{customdata[2]}<extra></extra>")
    fig.add_hline(y=base, line=dict(color=GREY, dash="dot", width=1))
    _style(fig, h, False)
    lo, hi = float(f["p5"].min()), float(f["p95"].max())
    pad = (hi - lo) * .05
    fig.update_yaxes(range=[lo - pad, hi + pad], **(_dollar_axis(lo - pad, hi + pad) if dollars else dict(ticksuffix="%")))
    return fig


def outcomes(v, base: float, h: int = 260, prefix: str = "", suffix: str = "", bins: int = 48, noun: str = "outcomes", mark: tuple | None = None) -> go.Figure:
    """Histogram split at base: red below, green above. Bars show the share of all outcomes."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    lo, hi = (v.min(), v.max()) if len(v) < 2000 else np.percentile(v, [.1, 99.9])
    lo, hi = min(lo, base), max(hi, base)
    w = (hi - lo) / bins or 1
    edges = base + w * np.arange(np.floor((lo - base) / w), np.ceil((hi - base) / w) + 1)          # one edge sits exactly on base
    n, _ = np.histogram(v, edges)
    mid, share = (edges[:-1] + edges[1:]) / 2, n / len(v) * 100
    say = (lambda a: rs(a)) if prefix == "$" else (lambda a: f"{a:.1f}{suffix}")
    fig = go.Figure(go.Bar(x=mid, y=share, width=w * .9, marker=dict(color=[UP if m > base else DOWN for m in mid], line_width=0),
                           customdata=[f"{say(a)} to {say(b)}<br>{s:.1f}% of {noun}" for a, b, s in zip(edges, edges[1:], share)], hovertemplate="%{customdata}<extra></extra>"))
    _style(fig, h, False)
    if mark:
        fig.add_vline(x=mark[0], line=dict(color=WHITE, width=1, dash="dash"), annotation_text=mark[1], annotation_position="top left" if mark[0] < base else "top right", annotation_font=dict(color=WHITE, size=12))
    fig.update_layout(hovermode="closest", margin=dict(t=26))
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(**(_dollar_axis(edges[0], edges[-1]) if prefix == "$" else dict(ticksuffix=suffix)))
    return fig


def dumbbell(names, a, b, la: str, lb: str, suffix: str = "%", h: int | None = None) -> go.Figure:
    """Hollow dot = before, solid = after."""
    names, a, b = list(names), np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    fig = go.Figure()
    xs, ys = [], []
    for n, i, j in zip(names, a, b):
        xs += [i, j, None]
        ys += [n, n, None]
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#4A4A4A", width=3), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=a, y=names, mode="markers", name=la, marker=dict(size=12, color=BLACK, line=dict(color=GREY, width=2)), cliponaxis=False, hovertemplate=f"%{{y}}<br>{la}: %{{x:.1f}}{suffix}<extra></extra>")
    fig.add_scatter(x=b, y=names, mode="markers", name=lb, marker=dict(size=12, color=WHITE), cliponaxis=False, hovertemplate=f"%{{y}}<br>{lb}: %{{x:.1f}}{suffix}<extra></extra>")
    _style(fig, h or max(210, 36 * len(names) + 90))
    fig.update_layout(hovermode="closest", legend=dict(y=1.02, yanchor="bottom"))
    top = max(np.nanmax(a), np.nanmax(b), 1)
    fig.update_xaxes(ticksuffix=suffix, range=[-top * .05, top * 1.06], showgrid=True, gridcolor="#151515")
    fig.update_yaxes(tickfont=dict(color=WHITE), type="category", gridcolor=BLACK)
    return fig


def ranges(names, lo, mid, hi, hover, suffix: str = "%", h: int | None = None) -> go.Figure:
    """One bar per name from lo to hi: red below zero, green above, white tick at the middle."""
    names, lo, mid, hi = list(names), *(np.asarray(v, dtype=float) for v in (lo, mid, hi))
    fig = go.Figure()
    for a, b, col in ((np.minimum(lo, 0), np.minimum(hi, 0), DOWN), (np.maximum(lo, 0), np.maximum(hi, 0), UP)):
        fig.add_bar(y=names, base=a, x=b - a, orientation="h", marker=dict(color=col, line_width=0), opacity=.75, customdata=list(hover), hovertemplate="%{customdata}<extra></extra>")
    fig.add_scatter(x=mid, y=names, mode="markers", marker=dict(symbol="line-ns", size=16, line=dict(color=WHITE, width=3)), hoverinfo="skip")
    _style(fig, h or max(170, 30 * len(names) + 70), False)
    fig.update_layout(barmode="overlay", hovermode="closest", bargap=.5)
    fig.update_xaxes(ticksuffix=suffix, zeroline=True, zerolinecolor="#4A4A4A")
    fig.update_yaxes(tickfont=dict(color=WHITE), type="category", gridcolor=BLACK)
    return fig
