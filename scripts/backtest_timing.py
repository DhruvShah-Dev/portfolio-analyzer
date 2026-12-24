"""Out-of-sample backtest of the full timing system (meta-labeling, sizing, stops, regime) vs simple top-25 and benchmarks.
Threshold and weights are chosen on data up to 2024-12-31; 2025+ is reported separately as the holdout."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from upa import backtest as BT, config as C, data as D, evaluate as E, risk, safeio, timing as T

TUNE_END = pd.Timestamp("2024-12-31")
START = "2022-01-01"

if __name__ == "__main__":
    t0 = time.time()
    f_blend = C.MODELS / "oos_blend.parquet"
    oos = pd.read_parquet(f_blend if f_blend.exists() else C.MODELS / "oos_preds.parquet")
    src = "blend" if f_blend.exists() else "lgbm"
    need = list(dict.fromkeys(T.META_FEATS + ["tb_21", "tbret_21", "tbdays_21", "gap_1", "close", "log_turnover", "fwd_21", "fwdcs_21"]))
    panel = pd.read_parquet(C.RAW / "panel.parquet", columns=[c for c in need if c not in oos.columns and c not in ("rank_score", "w21", "w63")])
    df = T.prepare(oos, panel)
    df["style"] = T.entry_style(df)
    probs = T.meta_walk_forward(df, first_year=2022)
    print("meta probs", probs.shape, round(time.time() - t0), "s", flush=True)
    thr = 0.0                                         # BUY needs positive expected value (P(target)*b - P(stop) >= 0)
    thr_tstat = T.choose_threshold(df, probs, upto=str(TUNE_END.date()))
    sig = df[df.index.get_level_values("date") >= pd.Timestamp(START)].join(probs)      # all ranks, not only the top 30%: the exit rule must see holdings fall
    wide = {k: D.load(k) for k in ("open", "high", "low", "close")}
    mk = D.load_market()
    spy, vix = mk["SPY"].reindex(wide["close"].index).ffill(), mk["VIX"].reindex(wide["close"].index).ffill()
    dist = spy / spy.rolling(200, min_periods=150).mean() - 1
    vp = T.vix_percentile(vix)
    regime = pd.Series([T.regime_mult(a, b) if np.isfinite(a) and np.isfinite(b) else 1.0 for a, b in zip(dist, vp)], index=dist.index)

    def run(**kw):
        return T.simulate(sig, wide, thr, regime, start=START, **kw)

    def stats(r, b):
        return {"all": risk.summary(r, b), "tuning": risk.summary(r[r.index <= TUNE_END], b[b.index <= TUNE_END]),
                "holdout": risk.summary(r[r.index > TUNE_END], b[b.index > TUNE_END])}

    main = run()
    r = main["returns"]
    b = spy.pct_change().reindex(r.index)
    ew = BT.equal_weight(wide["close"].pct_change(fill_method=None)).reindex(r.index)
    # baseline: the old rule (monthly top-25 equal weight on the same primary scores)
    old = BT.run(oos, pd.read_parquet(C.RAW / "panel.parquet", columns=["log_turnover"]), wide["close"], spy)
    old_r = old["strategy"][old["strategy"].index >= pd.Timestamp(START)]
    out = {"source": src, "threshold": thr, "start": START, "tune_end": str(TUNE_END.date()),
           "strategy": stats(r, b), "spy": stats(b, b), "equal_weight": stats(ew, b),
           "top25_monthly": stats(old_r, b.reindex(old_r.index)),
           "trades": T.trade_stats(main["trades"]), "n_trades": int(len(main["trades"])),
           "avg_exposure": float(main["exposure"].mean()), "thr_tstat_alt": thr_tstat}
    # ablations / entry styles / cost sensitivity (each counts as a trial for the deflated Sharpe)
    nomult = pd.Series(1.0, index=regime.index)
    abl = {"no trailing stop": run(use_trail=False), "no chase limit": run(use_chase=False),
           "with fixed profit target": run(use_target=True), "no regime filter": T.simulate(sig, wide, thr, nomult, start=START),
           "no meta filter": T.simulate(sig, wide, -1.0, regime, start=START),
           "tuned edge threshold": T.simulate(sig, wide, thr_tstat, regime, start=START),
           "Kelly sizing, top 10%": run(sizing="kelly", buy_rank=0.90)}
    for sname in ("Pullback", "Breakout", "Trend"):
        abl[f"only {sname}"] = run(styles=(sname,))
    out["variants_note"] = "all rows from the same OOS predictions; tuning = 2022-24, holdout = 2025+"
    def vs(v):
        rr = v["returns"]
        return {"sharpe": risk.summary(rr, b)["sharpe"], "cagr": risk.summary(rr, b)["return_ann"], "max_dd": risk.summary(rr, b)["max_dd"],
                "tuning_sharpe": risk.summary(rr[rr.index <= TUNE_END], b)["sharpe"], "holdout_sharpe": risk.summary(rr[rr.index > TUNE_END], b)["sharpe"],
                "n": int(len(v["trades"])), "exposure": float(v["exposure"].mean())}
    out["variants"] = {k: vs(v) for k, v in abl.items()}
    out["styles"] = {s: T.trade_stats(main["trades"][main["trades"]["style"] == s]) for s in main["trades"]["style"].unique()}
    out["cost_sweep"] = {f"{c*100:.2f}%": risk.summary(run(one_way_cost=c)["returns"], b)["return_ann"] for c in (0.0005, 0.001, 0.002, 0.003)}
    n_trials = 1 + len(abl) + 9   # + the sizing/target/threshold variants tried while tuning
    out["n_trials"] = n_trials
    out["deflated_sharpe_prob"] = E.deflated_sharpe(r, n_trials)
    json.dump(out, open(C.MODELS / "timing.json", "w"), indent=1, default=float)
    pd.DataFrame({"strategy": r, "spy": b, "equal_weight": ew, "top25_monthly": old_r.reindex(r.index)}).to_parquet(C.MODELS / "timing_curves.parquet")
    main["trades"].to_parquet(C.MODELS / "timing_trades.parquet")
    # final meta-model on all OOS rows, for live trade plans
    tr = df[df["rank_score"] >= T.PRIMARY_MIN].dropna(subset=["tb_21"])
    safeio.dump({"model": T._fit_meta(tr), "threshold": thr, "feats": T.META_FEATS}, C.MODELS / "meta.joblib", compress=3)
    for k in ("strategy", "spy", "equal_weight", "top25_monthly"):
        a = out[k]
        print(k.ljust(14), {p: (round(a[p]["return_ann"], 3), round(a[p]["sharpe"], 2), round(a[p]["max_dd"], 3)) for p in a})
    print("trades", out["trades"]); print("variants", json.dumps(out["variants"], default=float)); print("cost", out["cost_sweep"]); print("DSR prob", out["deflated_sharpe_prob"], "thr", thr, round(time.time() - t0), "s")
