import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

import common as K
from upa import portfolio as P
from upa import signals as S

K.setup("Portfolio")
K.require_data()
K.header("Portfolio")

txns = K.get_txns()
SAMPLE = K.ROOT / "sample" / "sample_holdings.csv"



def load(t: pd.DataFrame):
    st.session_state["skipped"] = t.attrs.get("skipped", [])
    K.set_txns(t)
    st.rerun()


if txns is None or txns.empty:
    own, typed, fund = st.tabs(["Upload a file", "Type it in", "Copy a fund (13F)"])
    with own:
        c1, c2 = st.columns([3, 1])
        up = c1.file_uploader("Holdings or trade history CSV (Fidelity, Schwab, Robinhood…)", type="csv")
        default_date = c2.date_input("Buy date if missing", value=pd.Timestamp.today() - pd.Timedelta(days=365))
        if up is not None:
            try:
                load(P.parse_upload(up.getvalue(), default_date=default_date))
            except ValueError as e:
                st.error(str(e))
        st.caption("Needs a symbol and shares, value or weight. Cost, date and buy/sell are optional.")
    with typed:
        grid = st.data_editor(pd.DataFrame({"Ticker": K.DEFAULT_TICKERS, "Weight": [20.0] * 5}), num_rows="dynamic", hide_index=True, key="typed")
        if st.button("Use these weights"):
            try:
                load(P.parse_upload(grid.dropna()))
            except ValueError as e:
                st.error(str(e))
    with fund:
        import hedgefunds as hf
        c1, c2 = st.columns([3, 1])
        name = c1.selectbox("Fund", list(hf.FUNDS))
        top_n = c2.slider("Top holdings", 5, 30, 10)
        if st.button("Load latest 13F"):
            try:
                with st.spinner("Fetching from SEC EDGAR"):
                    raw, filed, period = hf.latest_13f(hf.FUNDS[name])
                    ok = hf.map_to_tickers(raw, hf.mapping_universe()).dropna(subset=["Ticker"]).drop_duplicates("Ticker").head(top_n)
                if ok.empty:
                    st.error("None of this fund's top holdings matched a ticker.")
                else:
                    load(P.parse_upload(ok[["Ticker", "Weight"]]))
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
        st.caption("Filed up to 45 days after quarter end, so the fund may already have changed.")
    if st.button("Try sample portfolio"):
        load(P.parse_upload(SAMPLE.read_bytes()))
    st.stop()

with st.sidebar:
    if st.button("Replace portfolio"):
        K.set_txns(None)
        st.rerun()
    st.download_button("Export CSV", P.csv_safe(txns).to_csv(index=False), "portfolio.csv")

txns, val = K.current_portfolio()
cl = K.prices(txns["ticker"].unique())
bad = sorted(set(K.get_txns()["ticker"]) - set(cl.columns)) + st.session_state.get("skipped", [])
if bad:
    st.warning(f"No price data, left out of every number below: {', '.join(bad)}")

sig = K.signals_df()
odd = val[(val["avg_price"] / val["ltp"] > 3) | (val["avg_price"] / val["ltp"] < 0.2)]
if len(odd):
    st.warning(f"Check the cost (split or spin-off?): {', '.join(odd['symbol'])}")
total, invested = val["value"].sum(), val["invested"].sum()
pnl = total - invested
prev = K.prev_close(tuple(val["ticker"])).reindex(val["ticker"])
day = float((val["qty"].values * (val["ltp"].values - prev.values)).sum())
no_cost = "basis" in txns and (txns["basis"] == "market").all()
xi = P.portfolio_xirr(txns, total, pd.Timestamp.today().normalize())

if no_cost:
    xi_note = "no buy dates in the file"
elif np.isnan(xi) and txns["date"].isna().any():
    xi_note = "needs a buy date on every row"
else:
    xi_note = None
c = st.columns(5)
with c[0]:
    K.kpi("Value", K.usd(total))
with c[1]:
    K.kpi("Invested", K.usd(invested), "no cost in the file: starts today" if no_cost else None, sub_tone=None)
with c[2]:
    K.kpi("Profit / Loss", K.usd(pnl), K.pct(pnl / invested, 1, True), K.tone(pnl))
with c[3]:
    K.kpi("Today", K.usd(day), K.pct(day / (total - day), 2, True), K.tone(day))
with c[4]:
    K.kpi("Return / year", K.pct(xi, 1) if not np.isnan(xi) else "–", xi_note, K.tone(xi), sub_tone=None,
          help="Your yearly return counting when each dollar went in (XIRR). Needs a buy date for every holding.")
st.write("")

# actions
rows = []
for r in val.itertuples():
    s = sig.loc[r.ticker] if len(sig) and r.ticker in sig.index else None
    if s is None:
        rows.append(("–", "outside the S&P 500" if len(sig) else "no model data"))
    else:
        rows.append(S.holding_action(s, r.pnl_pct, r.weight))
val["action"], val["why"] = zip(*rows)
has_plan = len(sig) and "stop" in sig.columns
val["stop"] = val["ticker"].map(sig["stop"]) if has_plan else np.nan
val["target"] = val["ticker"].map(sig["target"]) if has_plan else np.nan

cnt = val["action"].value_counts()
chips = "".join(f'<span class="chip {dict(ADD="buy", HOLD="hold").get(k, k.lower() if k != "–" else "hold")}">{cnt[k]} {k if k != "–" else "not rated"}</span>' for k in ("SELL", "TRIM", "ADD", "HOLD", "–") if k in cnt)
big = val.sort_values("weight", ascending=False).iloc[0]
worst = val.sort_values("pnl_pct").iloc[0]
st.markdown(f'<div class="summary"><b style="color:{K.TEXT}">Today</b> {chips} <span>Largest: {big["symbol"]} {big["weight"]*100:.0f}% of the book · '
            f'weakest: {worst["symbol"]} {worst["pnl_pct"]*100:+.0f}%</span></div>', unsafe_allow_html=True)

tbl = val.sort_values("value", ascending=False)
show = pd.DataFrame({
    "Stock": tbl["symbol"], "Price": tbl["ltp"], "Value": tbl["value"],
    "P&L": tbl["pnl"], "P&L %": tbl["pnl_pct"] * 100, "Weight %": tbl["weight"] * 100,
    "Action": tbl["action"].map(K.SIGNAL_LABEL).fillna("–"),
    "Stop → target": [f"${a:,.0f} → ${b:,.0f}" if a == a and b == b else "–" for a, b in zip(tbl["stop"], tbl["target"])],
    "Why": tbl["why"].map(lambda w: w.split(", ")[0].replace("weak model rank (", "model rank ").replace("strong model rank (", "model rank ").rstrip(")")),
})
if not has_plan:
    show = show.drop(columns=["Stop → target"])
ev = K.table(
    show.style.map(lambda v: K.signal_style(v.split()[-1]) if isinstance(v, str) and v[:1] in "▲▼●" else "", subset=["Action"])
        .map(K.gain_style, subset=["P&L", "P&L %"]),
    hide_index=True, on_select="rerun", selection_mode="single-row", key="hold_tbl",
    column_config={
        "Why": st.column_config.TextColumn(width="medium"),
        "Stop → target": st.column_config.TextColumn(width="medium", help="Exit if the price closes below the stop (it trails up as the price rises). The target is the model's 1-month profit-taking level."),
        "Price": st.column_config.NumberColumn(format="$%,.2f"),
        "Value": st.column_config.NumberColumn(format="$%,.0f"), "P&L": st.column_config.NumberColumn(format="%+,.0f"),
        "P&L %": st.column_config.NumberColumn(format="%+.1f%%"), "Weight %": st.column_config.NumberColumn(format="%.1f%%"),
    })

if has_plan and K.timing_note():
    st.caption(K.timing_note())
sel = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
if sel:
    pick = tbl.iloc[sel[0]]
    a, b = st.columns([4, 1])
    a.caption(K.md(f"{pick['symbol']}: {pick['qty']:,.4g} shares at an average of ${pick['avg_price']:,.2f}. {pick['action']}: {pick['why']}"))
    if pick["ticker"] in sig.index and b.button(f"Open {pick['symbol']} in Screener"):
        st.session_state["focus_symbol"] = pick["symbol"]
        st.switch_page("pages/4_Screener.py")
else:
    st.caption("Click a row for quantity, average cost and the full reason, and to open the stock in the Screener.")

tm = val.sort_values("value", ascending=False)
fig = go.Figure(go.Treemap(
    labels=tm["symbol"], parents=[""] * len(tm), values=tm["value"],
    customdata=np.c_[tm["pnl_pct"] * 100, tm["pnl"], tm["weight"] * 100],
    text=[f"{'▲' if x > 0 else '▼'} {x*100:+.1f}%" for x in tm["pnl_pct"]], textinfo="label+text",
    marker=dict(colors=sample_colorscale(K.DIVERGING, list((tm["pnl_pct"].clip(-0.4, 0.4) + 0.4) / 0.8)),
                line=dict(color=K.BG, width=3)),
    hovertemplate="<b>%{label}</b><br>%{customdata[2]:.1f}% of portfolio<br>P&L %{customdata[0]:+.1f}% ($%{customdata[1]:,.0f})<extra></extra>",
    textfont=dict(color="#fff", size=15), pathbar=dict(visible=False), root=dict(color="rgba(0,0,0,0)"), tiling=dict(pad=0)))
fig.update_layout(title="Holdings: size = value, color = gain / loss", uniformtext=dict(minsize=11, mode="hide"))
st.plotly_chart(K.style_fig(fig, 300, False), width="stretch")

left, right = st.columns(2)
with left:
    sec = val.assign(sector=val["sector"].map(K.short_sector)).groupby("sector")["value"].sum().sort_values()
    fig = go.Figure(go.Bar(x=sec / total * 100, y=sec.index, orientation="h", marker_color=K.GOLD,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(title="Sector weight %")
    st.plotly_chart(K.style_fig(fig, 320, False), width="stretch")
with right:
    if txns["date"].notna().any():
        r = P.portfolio_returns(txns, cl)
        if len(r) > 20:
            nav = (1 + r).cumprod()
            spy_nav = K.market()["SPY"].pct_change().reindex(nav.index).fillna(0).add(1).cumprod()
            fig = go.Figure()
            fig.add_scatter(x=nav.index, y=nav * 100, name="Portfolio", line=dict(color=K.GOLD, width=2))
            fig.add_scatter(x=spy_nav.index, y=spy_nav * 100, name="SPY", line=dict(color=K.SILVER, width=2))
            fig.update_layout(title="Growth of 100 (time-weighted)")
            st.plotly_chart(K.style_fig(fig, 320), width="stretch")
st.caption("Prices are delayed.")
