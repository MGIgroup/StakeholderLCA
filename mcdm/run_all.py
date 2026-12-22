"""Run stages 1-3 in order (about five minutes). Stops at the first failure."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in ("1_rank_all.py", "2_analyses.py", "3_monte_carlo.py"):
    print(f"== {script}", flush=True)
    subprocess.run([sys.executable, HERE / script], check=True)
