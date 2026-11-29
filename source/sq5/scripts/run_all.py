"""Run every SQ5 step in order and stop at the first error:  python scripts/run_all.py

Needs the SQ3 folder next to this one, with its out/features and out/lab tables (see README.md). Reads the SQ3 predictions and
trains nothing. Takes under a minute on 2 processor cores (block bootstrap with 300 draws per method)."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
steps = [["sq5_metrics.py"], ["sq5_fairness.py"], ["sq5_figures.py"]]
for step in steps:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    r = subprocess.run([sys.executable, str(HERE / step[0])] + step[1:], cwd=HERE.parent)
    if r.returncode != 0:
        raise SystemExit(f"{step[0]} failed (exit code {r.returncode}). Later steps need its output, so fix it and run again.")
print("\nDone. Results are in out/metrics, out/fairness and out/figures.")
