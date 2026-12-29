import numpy as np
import pandas as pd
import streamlit as st

import common as K
import sim_theme as T
from upa import forecast as F

K.setup("Forecast")
K.header("Forecast")
txns, val = K.with_history(*K.current_portfolio())
cl, mk = K.close(), K.market()
sig = K.signals_df()
total = val["value"].sum()
w = val.set_index("ticker")["weight"]
rets = cl[w.index].pct_change(fill_method=None)

LABEL = {5: "1 week", 21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year"}


@st.cache_data(ttl=600, show_spinner=False)
def market_mood(r):
    return F.regime(r)


@st.cache_data(ttl=600, show_spinner=False)
def next_swings(r):
    return F.garch_forecast(r, 21)


# Monte Carlo
hz, tg = st.columns([3, 1])
tgt = tg.number_input("Target gain %", value=10.0, step=1.0, help="The gain you hope for. The page shows your chance of reaching it by the end.")
with hz:
    horizon = st.select_slider("How far ahead", options=list(LABEL), value=63, format_func=LABEL.get, help="How far into the future to look. Further ahead means a wider range, because more can happen.")
mu = vol = None
if len(sig):
    mu, vol = F.model_view(sig.reindex(w.index), rets)
paths = F.simulate(w, rets, horizon=horizon, n=8000, mu_ann=mu, vol_ann=vol)
st_ = F.sim_stats(paths)
end = total * (1 + paths[:, -1])
worth = lambda x: T.rs(total * (1 + x))
K.headline(f"Your {T.rs(total)} in {LABEL[horizon]}, 9 times out of 10", f"{worth(st_['p5'])} – {worth(st_['p95'])}")
K.facts([("Middle outcome", f"{worth(st_['median'])} ({st_['median'] * 100:+.1f}%)", None, "Half of the simulated futures end above this, half below."),
         ("Chance of a loss", K.pct(st_["prob_loss"], 0), None),
         (f"Chance of {tgt:+.0f}%", K.pct(float((paths[:, -1] >= tgt / 100).mean()), 0), None, "Ending at or above your target."),
         ("If it goes badly", K.pct(st_["p5"], 0, True), T.tone(st_["p5"]), "Only 1 future in 20 ends worse."),
         ("If it goes well", K.pct(st_["p95"], 0, True), T.tone(st_["p95"]), "Only 1 future in 20 ends better.")])

f = F.fan(paths)
days = pd.bdate_range(cl.index[-1], periods=horizon + 1)
f = pd.concat([pd.DataFrame(0.0, index=[-1], columns=f.columns), f])
l, r = st.columns([3, 2])
with l:
    K.show(T.fan(days, total * (1 + f), total, 380), "Where it could go", key="fan")
with r:
    K.show(T.outcomes(end, total, 380, prefix="$", noun="futures", mark=(total * (1 + tgt / 100), "target")), "Where 8,000 futures end", key="ends")

nr = mk["SPY"].pct_change().dropna()
reg, g = market_mood(nr), next_swings(K.returns_for(val, txns, ""))
K.section("Right now")
K.facts([("Market mood", reg["label"], None, f"{reg['p_turbulent'] * 100:.0f}% chance the market is in a turbulent spell, from recent SPY moves." if reg["p_turbulent"] == reg["p_turbulent"] else ""),
         ("Usual move tomorrow", f"±{T.rs(g['vol_1d'] * total)} ({g['vol_1d'] * 100:.1f}%)", None, "About 2 days in 3 stay inside this."),
         ("Bad day tomorrow", f"-{T.rs(1.645 * g['vol_1d'] * total)}", "down", "1 day in 20 is worse.")])

if len(sig):
    s = sig.reindex(w.index).dropna(subset=["q10_63", "q50_63", "q90_63"])
    if len(s):
        s = s.sort_values("q50_63").tail(25)
        K.show(T.ranges(list(s.index), s["q10_63"] * 100, s["q50_63"] * 100, s["q90_63"] * 100,
                        [f"{t} · {K.SIGNAL_LABEL.get(r_.signal, '')}<br>{r_.q10_63 * 100:+.0f}% to {r_.q90_63 * 100:+.0f}%<br>Middle {r_.q50_63 * 100:+.1f}%" for t, r_ in zip(s.index, s.itertuples())]),
               "Each stock, next 3 months", key="stocks")
else:
    st.warning("Models not trained. Run `python scripts/train.py`.")
st.caption("Estimates from past data, not advice. Results can fall outside every range.")
