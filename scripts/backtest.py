import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import backtest as B, config as C, data as D
from upa import models as M

if __name__ == "__main__":
    oos = pd.read_parquet(C.MODELS / "oos_preds.parquet")
    panel, _ = M.load_panel()
    close, spy = D.load("close"), D.load_market()["SPY"]
    res = B.run(oos, panel, close, spy)
    curves = pd.DataFrame({k: (1 + res[k].fillna(0)).cumprod() for k in ("strategy", "spy", "equal_weight_universe")})
    curves.to_parquet(C.MODELS / "backtest_curves.parquet")
    json.dump({"stats": res["stats"], "avg_turnover": res["avg_turnover"], "n_rebalances": res["n_rebalances"]},
              open(C.MODELS / "backtest.json", "w"), indent=1, default=float)
    for k, v in res["stats"].items():
        print(k, {a: round(b, 3) for a, b in v.items() if a in ("total_return", "return_ann", "vol_ann", "sharpe", "max_dd", "beta", "alpha")})
