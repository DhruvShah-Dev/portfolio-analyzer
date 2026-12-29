"""Everything to run after the market closes: new prices, new predictions, trade plan, prediction log. Stops at the first failure."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["update_data.py", "build_panel.py", "predict.py", "make_plan.py", "log_predictions.py", "score_predictions.py", "track_screener.py"]
STRATEGY_STEPS = ["update_intraday.py", "run_strategies.py"]     # Strategy page, only if it was built before

if __name__ == "__main__":
    if not (HERE.parent / "data/models/models.joblib").exists():
        STEPS = STEPS[:2]
        print("No trained models yet: only prices and features will be updated. Then run train.py (see README).")
    if (HERE.parent / "data/extra_picks.csv").exists() and "make_plan.py" in STEPS:
        STEPS.insert(STEPS.index("make_plan.py") + 1, "predict_extra.py")
    if "predict.py" in STEPS and (HERE.parent / "data/strategies/results.json").exists():
        STEPS += STRATEGY_STEPS
    if "make_plan.py" in STEPS and not (HERE.parent / "data/models/meta.joblib").exists():
        STEPS = [s for s in STEPS if s not in ("make_plan.py", "predict_extra.py")]
        print("No trade plan: it needs the timing model (see the deep model steps in the README).")
    STEPS.insert(1, "update_health.py")                             # company data, downloaded once a week
    STEPS.insert(1, "update_history.py")                            # prices before 2016, once per new stock
    for s in STEPS:
        print(">", s, flush=True)
        if subprocess.run([sys.executable, str(HERE / s)]).returncode:
            sys.exit(f"{s} failed, stopped here.")
