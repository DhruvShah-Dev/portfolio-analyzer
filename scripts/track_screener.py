"""Record today's Screener calls with the time they were made, and show what following every call has earned so far.
The record (data/log/calls.parquet) is only ever added to."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, data as D, extra as X, signals as S, track as K

if __name__ == "__main__":
    f, more = C.MODELS / "latest_final.parquet", C.MODELS / "latest_extra.parquet"
    if not f.exists():
        sys.exit(print("no trade plan yet: nothing to follow"))
    sig = S.build_signals(pd.read_parquet(f)).assign(sp500=True)
    if more.exists():
        e = pd.read_parquet(more)
        sig = pd.concat([sig, S.build_signals(e[(e["asof"] == sig["asof"].iloc[0]) & ~e.index.isin(sig.index)]).assign(sp500=False)])
    print(f"{K.log_calls(sig)} calls recorded")
    src = C.MODELS / "oos_blend.parquet"
    src = src if src.exists() else C.MODELS / "oos_preds.parquet"
    if src.exists() and (not K.TEST_FILE.exists() or K.TEST_FILE.stat().st_mtime < src.stat().st_mtime):
        K.test_calls().to_parquet(K.TEST_FILE)
    wide, spy = {k: X.add_to(D.load(k), k) for k in ("open", "high", "low", "close")}, D.load_market()["SPY"]
    out = {"live": K.summary(K.follow(pd.read_parquet(K.FILE), wide, spy))}
    if K.TEST_FILE.exists():
        t = pd.read_parquet(K.TEST_FILE)
        out["since 2025"] = K.summary(K.follow(t[t["asof"] >= "2025"], wide, spy))
    json.dump(out, open(C.MODELS / "track.json", "w"), indent=1, default=float)
    for k, m in out.items():
        print(k, f"{m['n']} BUYs followed, profit {m['profit']:+,.0f} dollars, {m['pct']:+.2%} on an average dollar (SPY {m['spy_pct']:+.2%})" if m["n"] else "no BUY has been traded yet")
