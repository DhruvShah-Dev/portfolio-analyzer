"""Compare LightGBM vs GRU vs TFT out of sample; choose blend weights on the tuning period; save the blended OOS file."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from upa import config as C, ensemble as EN, evaluate as E

if __name__ == "__main__":
    lg, dl = pd.read_parquet(C.MODELS / "oos_preds.parquet"), pd.read_parquet(C.MODELS / "oos_dl.parquet")
    models = EN.split_models(lg, dl)
    act = E.load_joined(C.MODELS / "oos_preds.parquet").loc[next(iter(models.values())).index]
    act = act[[c for c in act.columns if c not in EN.STD_COLS]]
    tune_end = E.TUNE_END
    pick = EN.choose_weights(models, act, tune_end)
    print(json.dumps({k: v for k, v in pick.items()}, indent=1, default=float))
    blend = EN.combine(models, pick["score"]["weights"], pick["q"]["weights"], pick["vol"]["weights"])
    tbl = EN.compare_table(models, blend, act, tune_end)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(tbl.round(4).to_string())
    blend.to_parquet(C.MODELS / "oos_blend.parquet")
    jb = blend[blend.index.get_level_values("date") <= tune_end].join(act[[f"fwd_{h}" for h in E.H_LIST]])
    delta = {}
    for h in E.H_LIST:       # conformal widening so the blended 10-90 band covers 80% out of sample
        sc = pd.concat([jb[f"q10_{h}"] - jb[f"fwd_{h}"], jb[f"fwd_{h}"] - jb[f"q90_{h}"]], axis=1).max(axis=1).dropna()
        delta[str(h)] = float(sc.quantile(0.8))
    json.dump({"weights": {k: v["weights"] for k, v in pick.items()}, "tuning": pick, "table": tbl.to_dict("records"),
               "tune_end": str(tune_end.date()), "models": list(models), "conformal_delta_blend": delta}, open(C.MODELS / "model_compare.json", "w"), indent=1, default=float)
