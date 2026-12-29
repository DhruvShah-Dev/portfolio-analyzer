"""Do the signals work on companies the models never saw? Trains the LightGBM part on the S&P 500 only, on data before each test year, and
scores the picked companies in that year. Prints the result, saves nothing. About two minutes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from upa import data as D, extra as X, features as F, models as M

H = 21

if __name__ == "__main__":
    sp, feats = M.load_panel()
    sp = M._sample(sp)
    picks = X.picks()
    wide = [X.add_to(D.load(f), f).tail(2150) for f in ("close", "high", "low", "volume", "open")]      # features need a year before 2020
    keep = [t for t in wide[0] if t in set(D.load("close").columns) | set(picks)]
    both, f2 = F.panel_from(*(w[keep] for w in wide))
    assert f2 == feats, "features changed since training"
    ex = both[both.index.get_level_values("ticker").isin(picks)]
    ex = ex[ex.index.get_level_values("date").isin(sp.index.get_level_values("date").unique())]
    del both, wide
    d_sp, d_ex, rows = sp.index.get_level_values("date"), ex.index.get_level_values("date"), []
    for y in range(2020, int(d_sp.max().year) + 1):
        start = pd.Timestamp(f"{y}-01-01")
        tr = sp[d_sp < start - pd.tseries.offsets.BDay(H + 2)]
        m = M._fit("r", (a := tr.dropna(subset=[f"fwdrank_{H}", f"fwd_{H}"]))[feats], a[f"fwdrank_{H}"])
        v = M._fit("v", (a := tr[tr["fwd_vol_21"] > 0])[feats], np.log(a["fwd_vol_21"]))
        row = {"year": y}
        for name, p, d in (("sp500", sp, d_sp), ("outside", ex, d_ex)):
            te = p[d.year == y].dropna(subset=[f"fwd_{H}", "fwd_vol_21"])
            te = te[(te["fwd_vol_21"] > 0) & (te["vol_21"] > 0)]
            te = te.assign(s=m.predict(te[feats]), v=np.log(np.clip(np.exp(v.predict(te[feats])), 1e-3, None)))
            r = te.groupby(level="date")["s"].rank(pct=True)
            by = lambda x: x.groupby(level="date")[f"fwd_{H}"].mean()
            real = np.log(te["fwd_vol_21"])
            row |= {f"{name}_ic": M.daily_ic(te, "s", f"fwd_{H}").mean(), f"{name}_top_minus_all": (by(te[r >= .9]) - by(te)).mean(), f"{name}_top_minus_bottom": (by(te[r >= .9]) - by(te[r <= .1])).mean(),
                    f"{name}_vol_error": (te["v"] - real).abs().mean(), f"{name}_vol_error_last_month": (np.log(te["vol_21"]) - real).abs().mean(), f"{name}_stocks": te.index.get_level_values("ticker").nunique()}
        rows.append(row)
        print(y, {k: round(float(x), 4) for k, x in row.items() if k != "year"}, flush=True)
    t = pd.DataFrame(rows).set_index("year")
    print(t.mean().round(4).to_string())
    print("years with a ranking better than chance:", {n: int((t[f"{n}_ic"] > 0).sum()) for n in ("sp500", "outside")}, "of", len(t))
