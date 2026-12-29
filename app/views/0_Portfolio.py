import numpy as np
import pandas as pd
import streamlit as st

import common as K
import sim_theme as T
from upa import portfolio as P
from upa import signals as SG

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
        up = c1.file_uploader("Holdings or trade history, Excel or CSV (Fidelity, Schwab, Robinhood…)", type=["csv", "xlsx"],
                              help="Download your holdings from your broker's website and drop the file here. It stays on this computer.")
        default_date = c2.date_input("Buy date if missing", value=pd.Timestamp.today() - pd.Timedelta(days=365), help="Used only for rows without a date. It affects your yearly return and the history chart.")
        if up is not None:
            try:
                load(P.parse_upload(up.getvalue(), default_date=default_date))
            except ValueError as e:
                st.error(K.md(str(e)))
            except Exception:
                st.error("Could not read this file. Use an Excel or CSV file with symbols and shares, value or weight.")
        st.caption("Needs a symbol and shares, value or weight. Cost, date and buy/sell are optional.")
    with typed:
        grid = st.data_editor(pd.DataFrame({"Ticker": K.DEFAULT_TICKERS, "Weight": [20.0] * 5}), num_rows="dynamic", hide_index=True, key="typed")
        if st.button("Use these weights"):
            try:
                load(P.parse_upload(grid.dropna()))
            except ValueError as e:
                st.error(str(e))
    with fund:
        from upa.lab import hedgefunds as hf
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
cl = K.close()
bad = sorted(set(P.unknown_symbols(K.get_txns(), cl)) | set(st.session_state.get("skipped", [])))
if bad:
    st.warning(f"No price found, not counted: {', '.join(bad)}")

sig = K.signals_df()
odd = val[(val["avg_price"] / val["ltp"] > 3) | (val["avg_price"] / val["ltp"] < 0.2)]
if len(odd):
    st.warning(f"Check cost price (split or spin-off?): {', '.join(odd['symbol'])}")
total, invested = val["value"].sum(), val["invested"].sum()
no_cost = "basis" in txns and (txns["basis"] == "market").all()
day = float((val["qty"] * (val["ltp"] - val["prev"])).sum())
xi = P.portfolio_xirr(txns, total, pd.Timestamp.today().normalize())
short_past = [t for t in val["ticker"] if cl[t].notna().sum() < K.MIN_HISTORY]
hist = P.value_history(txns[~txns["ticker"].isin(short_past)], cl, K.market()["SPY"])
same = P.value_history(txns, cl, K.market()["SPY"])["bench"]                         # needs no stock prices, so every dollar counts

# actions
rows = []
for r in val.itertuples():
    if not r.in_model:
        rows.append(("NONE", "a fund" if r.sector == "Funds" else "not in the S&P 500"))
        continue
    s = sig.loc[r.ticker] if len(sig) and r.ticker in sig.index else None
    if s is None:
        rows.append(("HOLD", "no model data"))
    else:
        a, w = SG.holding_action(s, r.pnl_pct, r.weight)
        m = K.main_reason(r.ticker, a)
        rows.append((a, f"{m}, {w}" if m else w))
val["action"], val["why"] = zip(*rows)
has_plan = len(sig) and "stop" in sig.columns
val["stop"] = val["ticker"].map(sig["stop"]) if has_plan else np.nan
val["target"] = val["ticker"].map(sig["target"]) if has_plan else np.nan

cnt = val["action"].value_counts()
todo = [f"{cnt[k]} {k.lower()}" for k in ("SELL", "TRIM", "ADD") if k in cnt]
big = val.sort_values("weight", ascending=False).iloc[0]

if no_cost:
    K.headline("Your holdings", T.rs(total), "No cost in this file, so profit counts from today.")
else:
    st.markdown(T.hero(invested, total), unsafe_allow_html=True)
items = [("Today", f"{T.rs(day, True)} ({day / (total - day) * 100:+.1f}%)", T.tone(round(day))),
         ("Per year", K.pct(xi, 1, True) if not np.isnan(xi) else "–", T.tone(xi), "Your yearly return, counting when each dollar went in (XIRR). Needs a buy date for every holding."),
         ("Biggest holding", f"{big['symbol']} {big['weight'] * 100:.0f}%", None),
         ("To do", " · ".join(todo) or "Nothing", None, "From the Action column below.")]
if len(hist) > 5:
    items.insert(2, ("Same money in SPY", T.rs(same.iloc[-1]), None, "What the same dollars, put in on the same days, would be worth in SPY."))
K.facts(items)

if len(hist) > 5:
    put = hist["put_in"]
    K.show(T.money(hist["value"], None, hist["bench"], put, 340, you="Your holdings"), "Your money", key="money")
    if short_past:
        st.caption("Not in this chart, no past prices: " + ", ".join(t for t in short_past) + ".")

K.section("Holdings")
tbl = val.sort_values("value", ascending=False)
show = pd.DataFrame({
    "Stock": tbl["symbol"], "Price": tbl["ltp"], "Value": tbl["value"],
    "P&L": tbl["pnl"], "P&L %": tbl["pnl_pct"] * 100, "Weight %": tbl["weight"] * 100,
    "Action": tbl["action"].map(K.SIGNAL_LABEL), "Health": K.health_label(tbl["ticker"]),
    "Stop → target": [f"{K.price(a)} → {K.price(b)}" if a == a and b == b else "–" for a, b in zip(tbl["stop"], tbl["target"])],
    "Why": tbl["why"].map(lambda w: w.split(", ")[0].replace("weak model rank (", "model rank ").replace("strong model rank (", "model rank ").rstrip(")")),
})
if not has_plan:
    show = show.drop(columns=["Stop → target"])
if K.health().empty:
    show = show.drop(columns="Health")
ev = K.table(
    show.style.map(lambda v: K.signal_style(v.split()[-1]) if isinstance(v, str) and v[:1] in "▲▼●" else "", subset=["Action"])
        .map(K.gain_style, subset=["P&L", "P&L %"]),
    hide_index=True, on_select="rerun", selection_mode="single-row", key="hold_tbl",
    column_config={
        "Why": st.column_config.TextColumn(width="medium"),
        "Health": st.column_config.TextColumn(help="Is the company itself in good shape? From its published results. It does not change the action."),
        "Stop → target": st.column_config.TextColumn(help="Exit if the price closes below the stop (it trails up as the price rises). The target is the model's 1-month profit-taking level."),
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
    a.caption(K.md(f"{pick['symbol']}: {K.shares(pick['qty'])} shares at an average of ${pick['avg_price']:,.2f}. {'No signal' if pick['action'] == 'NONE' else pick['action']}: {pick['why']}"))
    if pick["in_model"] and b.button(f"Open {pick['symbol']} in Screener"):
        st.session_state["focus_symbol"] = pick["symbol"]
        st.switch_page("views/4_Screener.py")
else:
    st.caption("Click a row for quantity, average cost and the full reason, and to open the stock in the Screener.")

left, right = st.columns(2)
short = lambda d: pd.concat([d.head(10), d.tail(10)]) if len(d) > 20 else d              # long lists: the 10 worst and 10 best
with left:
    by = short(val.sort_values("pnl"))
    K.show(T.bars(by["symbol"], by["pnl"], [f"{r.symbol}<br>{T.rs(r.pnl, True)} ({r.pnl_pct * 100:+.1f}%)" for r in by.itertuples()], h=max(170, 30 * len(by) + 60), prefix="$", horizontal=True),
           "Profit / loss by stock", key="bystock")
with right:
    sec = val.assign(sector=val["sector"].map(K.short_sector)).groupby("sector")["value"].sum().sort_values() / total * 100
    K.show(T.bars(sec.index, sec.values, [f"{a}: {b:.1f}%" for a, b in sec.items()], h=max(170, 30 * len(sec) + 60), horizontal=True, color=K.REF, text=[f"{v:.0f}%" for v in sec]).update_xaxes(showticklabels=False, showgrid=False),
           "Where your money is", key="sector")
st.caption(f"Latest prices: {val['price_day'].max():%d %b %Y}, delayed. Not investment advice.")
