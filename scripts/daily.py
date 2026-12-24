"""Everything to run after the market closes: new prices, new predictions, trade plan, prediction log. Stops at the first failure."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["update_data.py", "build_panel.py", "predict.py", "make_plan.py", "log_predictions.py", "score_predictions.py"]

if __name__ == "__main__":
    if not (HERE.parent / "data/models/models.joblib").exists():
        STEPS = STEPS[:2]
        print("No trained models yet: only prices and features will be updated. Then run train.py (see README).")
    for s in STEPS:
        print(">", s, flush=True)
        if subprocess.run([sys.executable, str(HERE / s)]).returncode:
            sys.exit(f"{s} failed, stopped here.")
