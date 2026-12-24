"""Trader-style charts for the Strategy page (plotly)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import common as K
from upa.strategies import indicators as I

OVERLAYS = ["VWAP", "EMA 20/50/200", "Bollinger", "Donchian 20", "Supertrend", "Pivots / CPR"]
PANELS = ["Volume", "RSI", "MACD"]
BAR_TIMES = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]


def _hide_gaps(fig: go.Figure, intraday: bool):
    if intraday:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")])
    else:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])


def candles(df: pd.DataFrame, title: str, intraday: bool = False, heikin: bool = False, overlays: list[str] | None = None,
            panels: list[str] | None = None, trades: pd.DataFrame | None = None, levels: dict | None = None, height: int = 760) -> go.Figure:
    """df: columns dt (datetime), open, high, low, close, volume. trades: columns t_in, p_in, t_out, p_out, side, net.
    levels: {'label': price} drawn as horizontal lines (pivots, stop, target)."""
    overlays, panels = overlays or [], panels or ["Volume"]
    d = df.reset_index(drop=True).copy()
    x = d["dt"]
    o, h, l, c = (d[k] for k in ("open", "high", "low", "close"))
    shown = I.heikin_ashi(o, h, l, c) if heikin else pd.DataFrame({"open": o, "high": h, "low": l, "close": c})
    rows = 1 + len(panels)
    heights = [0.62] + [0.38 / max(len(panels), 1)] * len(panels)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=heights)
    fig.add_trace(go.Candlestick(x=x, open=shown["open"], high=shown["high"], low=shown["low"], close=shown["close"], name="Price" + (" (HA)" if heikin else ""),
                                 increasing=dict(line=dict(color=K.GREEN), fillcolor=K.GREEN), decreasing=dict(line=dict(color=K.RED), fillcolor=K.RED), whiskerwidth=0.4), row=1, col=1)

    def line(y, name, color, dash=None, width=1.4, row=1):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash), hoverinfo="skip"), row=row, col=1)

    if "VWAP" in overlays and intraday:
        line(I.vwap(d), "VWAP", K.GOLD_LIGHT, width=2)
    if "EMA 20/50/200" in overlays:
        for n, col in ((20, K.GOLD_LIGHT), (50, K.BLUE), (200, K.SILVER)):
            line(I.ema(c, n), f"EMA {n}", col)
    if "Bollinger" in overlays:
        bb = I.bollinger(c)
        line(bb["upper"], "Bollinger", K.ROSE, "dot", 1)
        line(bb["lower"], "Bollinger lower", K.ROSE, "dot", 1)
        fig.data[-1].showlegend = False
    if "Donchian 20" in overlays:
        dc = I.donchian(h, l, 20)
        line(dc["upper"], "Donchian 20", K.AMBER, "dash", 1)
        line(dc["lower"], "Donchian lower", K.AMBER, "dash", 1)
        fig.data[-1].showlegend = False
    if "Supertrend" in overlays:
        st = I.supertrend(h, l, c)
        up = st["line"].where(st["dir"] == 1)
        dn = st["line"].where(st["dir"] == -1)
        line(up, "Supertrend up", K.GREEN, width=2)
        line(dn, "Supertrend down", K.RED, width=2)
    if levels:
        for label, price in levels.items():
            col = K.RED if "stop" in label.lower() or label.startswith("S") else (K.GREEN if "target" in label.lower() or label.startswith("R") else K.GOLD_LIGHT)
            fig.add_hline(y=price, line=dict(color=col, width=1, dash="dot"), annotation_text=label, annotation_position="top left",
                          annotation_font=dict(size=11, color=col), row=1, col=1)
    if trades is not None and len(trades):
        for side, sym, col, nm in ((1, "triangle-up", K.GREEN, "Buy"), (-1, "triangle-down", K.RED, "Sell short")):
            t = trades[trades["side"] == side]
            if len(t):
                fig.add_trace(go.Scatter(x=t["t_in"], y=t["p_in"], mode="markers", name=nm, marker=dict(symbol=sym, size=11, color=col, line=dict(color=K.BG, width=1)),
                                         customdata=np.c_[t["net"] * 100], hovertemplate=f"{nm} %{{y:.2f}} · result %{{customdata[0]:+.2f}}%<extra></extra>"), row=1, col=1)
        t = trades
        fig.add_trace(go.Scatter(x=t["t_out"], y=t["p_out"], mode="markers", name="Exit", marker=dict(symbol="x", size=9, color=[K.GREEN if v > 0 else K.RED for v in t["net"]],
                                 line=dict(color=K.BG, width=1)), hovertemplate="Exit %{y:.2f}<extra></extra>"), row=1, col=1)
    r = 2
    for p in panels:
        if p == "Volume":
            fig.add_trace(go.Bar(x=x, y=d["volume"], marker_color=np.where(c >= o, "rgba(61,214,140,.45)", "rgba(255,107,107,.45)"), name="Volume", showlegend=False), row=r, col=1)
        elif p == "RSI":
            line(I.rsi(c), "RSI 14", K.GOLD_LIGHT, row=r)
            for y_, col in ((70, K.RED), (30, K.GREEN)):
                fig.add_hline(y=y_, line=dict(color=col, width=1, dash="dot"), row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)
        elif p == "MACD":
            m = I.macd(c)
            fig.add_trace(go.Bar(x=x, y=m["hist"], marker_color=np.where(m["hist"] >= 0, "rgba(61,214,140,.55)", "rgba(255,107,107,.55)"), name="MACD hist", showlegend=False), row=r, col=1)
            line(m["macd"], "MACD", K.BLUE, row=r)
            line(m["signal"], "Signal", K.GOLD_LIGHT, row=r)
        fig.update_yaxes(title_text=p, title_font=dict(size=12, color=K.MUTED), row=r, col=1)
        r += 1
    K.style_fig(fig, height)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x", title=dict(text=title), bargap=0.1, margin=dict(l=8, r=8, t=104, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color="#D9D3C0", size=12)))
    fig.update_xaxes(rangeslider_visible=False)
    _hide_gaps(fig, intraday)
    return fig


def equity(curves: dict[str, pd.Series], split: pd.Timestamp | None, hl: str | None = None, title: str = "Growth of 100", height: int = 400,
           train_start: pd.Timestamp | None = None) -> go.Figure:
    """Growth of 100 (log axis) with an underwater drawdown panel for the highlighted series. Train period is shaded."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    palette = [K.ROSE, K.TEAL, K.AMBER, K.GOLD_LIGHT]
    i = 0
    for name, r in curves.items():
        r = r.dropna()
        if train_start is not None:
            r = r[r.index >= train_start]
        eq = (1 + r).cumprod() * 100
        main = name == hl
        fixed = K.ENT["spy"] if name == "SPY" else (K.ENT["ew500"] if name.startswith("Equal-weight") else None)   # same colour as on every other page
        col = K.GOLD_UI if main else (fixed or palette[i % len(palette)])
        i += 0 if (main or fixed) else 1
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name=name, mode="lines", line=dict(color=col, width=3 if main else 1.6)), row=1, col=1)
        if main:
            dd = eq / eq.cummax() - 1
            fig.add_trace(go.Scatter(x=dd.index, y=dd * 100, name="Drawdown %", mode="lines", fill="tozeroy", line=dict(color=K.RED, width=1), fillcolor="rgba(255,107,107,.25)",
                                     showlegend=False), row=2, col=1)
    if split is not None:
        first = min(r.dropna().index.min() for r in curves.values())
        fig.add_vrect(x0=max(first, train_start) if train_start is not None else first, x1=split, fillcolor="rgba(168,162,148,.10)", line_width=0, row="all", col=1)
        fig.add_vline(x=split, line=dict(color=K.MUTED, dash="dot"), row="all", col=1)
        fig.add_annotation(x=split, y=1.04, xref="x", yref="paper", text="train ◂  ▸ test", showarrow=False, font=dict(color=K.MUTED, size=12), xanchor="center")
    lo = min((1 + r.dropna()).cumprod().min() * 100 for r in curves.values())
    hi = max((1 + r.dropna()).cumprod().max() * 100 for r in curves.values())
    ticks = [t for t in (50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000) if lo * 0.8 <= t <= hi * 1.25]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{t:,}" for t in ticks], minor=dict(showgrid=False), row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    K.style_fig(fig, height)
    fig.update_layout(title=dict(text=title), hovermode="x unified")
    return fig


def monthly_heatmap(r: pd.Series, title: str = "Monthly return %") -> go.Figure:
    m = (1 + r.dropna()).resample("ME").prod() - 1
    t = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.values * 100}).pivot(index="y", columns="m", values="v")
    t = t.reindex(columns=range(1, 13))
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    lim = float(np.nanpercentile(np.abs(t.values), 95)) or 5
    fig = go.Figure(go.Heatmap(z=t.values, x=names, y=t.index.astype(str), colorscale=K.DIVERGING, zmin=-lim, zmax=lim, xgap=2, ygap=2,
                               text=np.where(np.isnan(t.values), "", np.round(t.values, 0).astype("float").astype(str)), texttemplate="%{z:.0f}", textfont=dict(size=12),
                               hovertemplate="%{y} %{x}: %{z:+.1f}%<extra></extra>", colorbar=dict(thickness=8, ticksuffix="%")))
    K.style_fig(fig, 80 + 34 * len(t), False)
    fig.update_layout(title=dict(text=title), hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category", dtick=1)
    return fig


def fan(f: pd.DataFrame, title: str, unit: str = "days", height: int = 340) -> go.Figure:
    """Percentile fan from bootstrap_fan(). Dotted line = if the full historical average repeated."""
    x = f.index
    fig = go.Figure()
    fig.add_scatter(x=x, y=f["p95"] * 100, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=f["p5"] * 100, line=dict(width=0), fill="tonexty", fillcolor="rgba(188,151,32,.18)", name="90% range", hoverinfo="skip")
    fig.add_scatter(x=x, y=f["p75"] * 100, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=f["p25"] * 100, line=dict(width=0), fill="tonexty", fillcolor="rgba(188,151,32,.35)", name="50% range", hoverinfo="skip")
    fig.add_scatter(x=x, y=f["p50"] * 100, line=dict(color=K.GOLD_UI, width=3), name="Median")
    if "hist_p50" in f:
        fig.add_scatter(x=x, y=f["hist_p50"] * 100, line=dict(color=K.SILVER, width=1.5, dash="dot"), name="If history repeats")
    fig.add_hline(y=0, line=dict(color=K.MUTED, width=1))
    K.style_fig(fig, height)
    fig.update_layout(title=dict(text=title), xaxis_title=f"{unit} ahead", yaxis=dict(ticksuffix="%"), hovermode="x unified")
    return fig


def trade_hist(net: pd.Series, title: str = "Result per trade (%)") -> go.Figure:
    v = net.dropna() * 100
    lo, hi = np.percentile(v, [1, 99])
    v = v.clip(lo, hi)
    fig = go.Figure()
    for sign, col, name in ((v[v > 0], K.GREEN, "Win"), (v[v <= 0], K.RED, "Loss")):
        fig.add_histogram(x=sign, marker_color=col, name=name, xbins=dict(size=max((hi - lo) / 40, 0.01)), opacity=.9)
    fig.add_vline(x=float(net.mean() * 100), line=dict(color=K.GOLD_LIGHT, dash="dash"), annotation_text="average", annotation_font=dict(color=K.GOLD_LIGHT, size=12))
    K.style_fig(fig, 300)
    fig.update_layout(title=dict(text=title), barmode="overlay", hovermode="closest", bargap=0.02)
    return fig


def time_heatmap(tr: pd.DataFrame, title: str = "Average result by entry hour and weekday (%)") -> go.Figure:
    d = tr.copy()
    d["hour"] = d["e"].map(lambda i: BAR_TIMES[int(i)])
    d["dow"] = pd.to_datetime(d["date"]).dt.dayofweek
    t = d.pivot_table(index="dow", columns="hour", values="net", aggfunc="mean") * 100
    t = t.reindex(index=range(5), columns=BAR_TIMES)
    lim = float(np.nanmax(np.abs(t.values))) or 0.1
    fig = go.Figure(go.Heatmap(z=t.values, x=t.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri"], colorscale=K.DIVERGING, zmin=-lim, zmax=lim, xgap=2, ygap=2,
                               texttemplate="%{z:.2f}", textfont=dict(size=12), hovertemplate="%{y} %{x}: %{z:+.3f}%<extra></extra>", colorbar=dict(thickness=8)))
    K.style_fig(fig, 300, False)
    fig.update_layout(title=dict(text=title), hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def cost_curve(sweep: dict, title: str = "Return per year vs cost per round trip") -> go.Figure:
    x = [float(k.strip("%")) for k in sweep]
    y = [v * 100 for v in sweep.values()]
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=K.GOLD_UI, width=3), marker=dict(size=9, color=[K.GREEN if v > 0 else K.RED for v in y])))
    fig.add_hline(y=0, line=dict(color=K.MUTED, width=1))
    K.style_fig(fig, 300, False)
    fig.update_layout(title=dict(text=title), xaxis=dict(ticksuffix="%", title="Cost per round trip"), yaxis=dict(ticksuffix="%"), hovermode="x")
    return fig
