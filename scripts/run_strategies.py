"""Run every strategy (train/test), build today's picks and forward projections, and save to data/strategies/.
  python scripts/update_intraday.py   (once, then daily)
  python scripts/run_strategies.py"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from upa import backtest as BT, config as C, data as D, risk
from upa.strategies import indicators as I, intraday as IN, intraday_data as ID, longterm as LT

OUT = C.DATA / "strategies"


def _f(x):
    return float(x) if isinstance(x, (np.floating, np.integer)) else x


def intraday_part() -> dict:
    ctx = IN.build_ctx(ID.load("1h"))
    daily = pd.read_parquet(C.RAW / "panel.parquet", columns=IN.DAILY_FEATS)
    run = IN.run_all(ctx, daily)
    trades = run["trades"].drop(columns=["s", "d"], errors="ignore")
    trades.to_parquet(OUT / "in_trades.parquet")
    keys = list(run["results"])
    rets = pd.DataFrame({k: IN.daily_series(run["trades"][run["trades"]["strategy"] == k], ctx) for k in keys})
    rets.to_parquet(OUT / "in_returns.parquet")
    def two_fans(s, horizon, block):
        a = LT.bootstrap_fan(s, horizon=horizon, block=block, shrink=0.5)
        a["hist_p50"] = LT.bootstrap_fan(s, horizon=horizon, block=block, shrink=1.0)["p50"]
        return a
    fan = {k: two_fans(rets[k], 60, 5) for k in keys}
    pd.concat(fan, names=["strategy"]).to_parquet(OUT / "in_fan.parquet")
    # next-session plan from the latest full session: pivots / CPR, expected range from EWMA daily vol, daily-model bias
    rows = []
    close_d = pd.DataFrame(ctx.C[:, :, -1].T, index=ctx.days, columns=ctx.tickers)
    vol_d = np.log(close_d).diff().ewm(span=21, min_periods=15).std()
    bias = None
    f = C.MODELS / "latest_final.parquet"
    if f.exists():
        lf = pd.read_parquet(f)
        bias = (0.5 * lf["score_21"].rank(pct=True) + 0.5 * lf["score_63"].rank(pct=True))
    last = len(ctx.days) - 1
    dh, dl, dc = np.nanmax(ctx.H, axis=2), np.nanmin(ctx.L, axis=2), ctx.C[:, :, -1]
    cpr_hist = np.abs((2 * dc - dh - dl) / 3) / ((dh + dl + dc) / 3) * 100          # CPR width % for every session
    for i, t in enumerate(ctx.tickers):
        h, l, c = dh[i, last], dl[i, last], dc[i, last]
        if not np.isfinite([h, l, c]).all():
            continue                                  # no bars in the last session
        p = I.pivots(h, l, c)
        w = cpr_hist[i, last - 120:last]
        rank = float((w[np.isfinite(w)] <= cpr_hist[i, last]).mean())
        sd = float(vol_d[t].iloc[-1])
        rows.append({"ticker": t, "date": ctx.days[last], "close": c, "high": h, "low": l, **p, "sigma_pct": sd * 100,
                     "range_lo": c * (1 - sd), "range_hi": c * (1 + sd),
                     "cpr_rank": rank, "day_type": "trend day likely" if rank <= 0.2 else ("range day likely" if rank >= 0.8 else "normal"),
                     "daily_bias": float(bias.get(t, np.nan)) if bias is not None else np.nan})
    pd.DataFrame(rows).to_parquet(OUT / "in_plan.parquet")
    for k, v in run["results"].items():
        v["last_session_trades"] = int(((run["trades"]["strategy"] == k) & (run["trades"]["date"] == ctx.days[last])).sum())
    return {"results": run["results"], "split": run["split"], "universe": len(ctx.tickers), "cost_rt": IN.COST_RT, "last_session": str(ctx.days[last].date()),
            "bars": "1-hour bars, the most traded S&P 500 stocks; capital split equally across stocks, no leverage, flat by the close"}


def longterm_part() -> dict:
    ctx = LT.build_ctx()
    bench = ctx.spy.pct_change()
    res, rets, weights = {}, {}, {}
    trades = []
    for key, spec in LT.STRATS.items():
        t0 = time.time()
        info, w, r = LT.tune_and_run(ctx, key)
        ep = LT.episodes(w, ctx.close)
        ep["strategy"] = key
        trades.append(ep)
        weights[key], rets[key] = w, r
        res[key] = {"name": spec["name"], "who": spec["who"], "rule": spec["rule"], **info, "stats": LT.split_stats(r, bench), "own": False,
                    "turnover_yr": float(w.diff().abs().sum(axis=1).loc[LT.SPLIT:].mean() * 252)}
        print(key, info["params"], round(time.time() - t0), "s", flush=True)
    # benchmarks
    ew_w = LT.rebalance(ctx.close * 0 + 1, ctx.liquid, 10_000, 21)
    rets["ew500"], rets["spy"] = LT.backtest(ew_w, ctx), bench.fillna(0)
    res["ew500"] = {"name": "Equal-weight liquid S&P 500", "who": "Benchmark", "rule": "Hold every liquid stock equally, rebalance monthly.", "params": {}, "own": False, "benchmark": True,
                    "stats": LT.split_stats(rets["ew500"], bench)}
    res["spy"] = {"name": "SPY", "who": "Benchmark", "rule": "Buy and hold the S&P 500 fund, dividends reinvested.", "params": {}, "own": False, "benchmark": True,
                    "stats": LT.split_stats(rets["spy"], bench)}
    # ours 1: the deep-model blend picking the top 25 monthly (out-of-sample predictions, so no look-ahead in the signal)
    oos = pd.read_parquet(C.MODELS / ("oos_blend.parquet" if (C.MODELS / "oos_blend.parquet").exists() else "oos_preds.parquet"))
    pan = pd.read_parquet(C.RAW / "panel.parquet", columns=["log_turnover"])
    bt = BT.run(oos, pan, ctx.close, ctx.spy)
    rets["alpha_top25"] = bt["strategy"].reindex(ctx.close.index).dropna()
    res["alpha_top25"] = {"name": "AlphaStack Top-25 (ours)", "who": "Ours: GRU + TFT + LightGBM blend ranks stocks, top 25 monthly",
                          "rule": "Each month buy the 25 liquid stocks the model blend ranks highest. Costs 0.10% one way.", "params": {"n": 25, "every": 21}, "own": True,
                          "note": "The model blend was tuned on 2020 to Sep 2025, so only the months after that are a clean test.", "stats": LT.split_stats(rets["alpha_top25"], bench)}
    # ours 2: the full timing system (meta-model, stops, regime) from the earlier backtest
    tc = C.MODELS / "timing_curves.parquet"
    if tc.exists():
        rets["alpha_timing"] = pd.read_parquet(tc)["strategy"].dropna()
        res["alpha_timing"] = {"name": "AlphaStack Timing (ours)", "who": "Ours: same ranks plus meta-model, trailing stops, regime and risk sizing",
                               "rule": "Top-20% ranks with positive expected value, equal-risk slots, trailing stop, smaller book when the market is weak.", "params": {}, "own": True,
                               "note": "Starts 2022. Uses the same model blend, so only the months after Sep 2025 are a clean test.", "stats": LT.split_stats(rets["alpha_timing"], bench)}
    # ours 3: strategy-of-strategies, equal risk weights fixed on the train period only
    classical = list(LT.STRATS)
    tr = pd.DataFrame({k: rets[k] for k in classical}).loc[LT.TRAIN_START:LT.SPLIT - pd.Timedelta(days=1)]
    iv = 1 / tr.std()
    wts = iv / iv.sum()
    rets["alpha_multi"] = sum(wts[k] * rets[k] for k in classical)
    res["alpha_multi"] = {"name": "AlphaStack Multi (ours)", "who": "Ours: multi-strategy blend, the way multi-manager funds allocate",
                          "rule": "Hold all nine classic strategies, each sized by inverse train-period volatility (weights fixed before 2022).", "params": {k: round(float(v), 3) for k, v in wts.items()},
                          "own": True, "stats": LT.split_stats(rets["alpha_multi"], bench)}
    weights["alpha_multi"] = sum(wts[k] * weights[k] for k in classical)
    R = pd.DataFrame(rets)
    R.to_parquet(OUT / "lt_returns.parquet")
    pd.concat(trades, ignore_index=True).to_parquet(OUT / "lt_trades.parquet")
    # today's picks per strategy
    last = ctx.close.index[-1]
    hold = []
    for k, w in weights.items():
        row = w.iloc[-1]
        row = row[row > 1e-6]
        for t, x in row.items():
            hold.append({"strategy": k, "ticker": t, "weight": float(x)})
    pd.DataFrame(hold).to_parquet(OUT / "lt_holdings.parquet")
    fans = {}
    for k in R.columns:
        a = LT.bootstrap_fan(R[k].dropna(), 252, shrink=0.5)
        a["hist_p50"] = LT.bootstrap_fan(R[k].dropna(), 252, shrink=1.0)["p50"]
        fans[k] = a
    pd.concat(fans, names=["strategy"]).to_parquet(OUT / "lt_fan.parquet")
    for k in res:
        f = fans[k]
        res[k]["forecast"] = {"p5_3m": _f(f.loc[63, "p5"]), "p50_3m": _f(f.loc[63, "p50"]), "p95_3m": _f(f.loc[63, "p95"]),
                              "p5_1y": _f(f.loc[252, "p5"]), "p50_1y": _f(f.loc[252, "p50"]), "p95_1y": _f(f.loc[252, "p95"]),
                              "hist_p50_1y": _f(f.loc[252, "hist_p50"])}
    return {"results": res, "split": {"train": f"{LT.TRAIN_START.date()} to {(LT.SPLIT - pd.Timedelta(days=1)).date()}", "test": f"{LT.SPLIT.date()} to {last.date()}"},
            "cost_one_way": LT.COST, "asof": str(last.date())}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {"built": time.strftime("%Y-%m-%d %H:%M")}
    if ID.ready():
        out["intraday"] = intraday_part()
        print("intraday done", round(time.time() - t0), "s", flush=True)
    out["longterm"] = longterm_part()
    json.dump(out, open(OUT / "results.json", "w"), indent=1, default=_f)
    print("saved", round(time.time() - t0), "s")
