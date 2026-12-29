import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("UPA_SKIP_TERMS", "1")
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "src")]
