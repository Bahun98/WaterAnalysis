"""Run every SQ3 step in order and stop at the first error:  python scripts/run_all.py

  python scripts/run_all.py                              everything (both training modes, both ways of holding blocks out)
  python scripts/run_all.py --modes background           only the background-trained models (about half the time)
  python scripts/run_all.py --schemes fixed              fixed split only (a few minutes per mode, no leave-one-block-out)

Needs the data preparation outputs (SQ1) and the SQ2 hand-off files (see README.md). Takes about 80 minutes on 2 processor cores for the
full run (the fixed split about 5 and 3 minutes and the leave-one-block-out about 38 and 33 minutes, for the background and surveyed training sets)."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="background,surveyed", help="training modes: background (positives against the width-matched background sample), surveyed (positives against surveyed negatives)")
ap.add_argument("--schemes", default="fixed,lobo", help="ways of holding blocks out: fixed, lobo")
ap.add_argument("--jobs", default="2", help="processor cores for the leave-one-block-out folds")
a = ap.parse_args()

steps = [["sq3_features.py"]]
for mode in a.modes.split(","):
    for scheme in a.schemes.split(","):
        steps.append(["sq3_lab.py", "--scheme", scheme, "--mode", mode, "--jobs", a.jobs])
steps += [["sq3_showroom.py", "--modes", a.modes, "--schemes", a.schemes], ["sq3_figures.py"]]

for step in steps:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    r = subprocess.run([sys.executable, str(HERE / step[0])] + step[1:], cwd=HERE.parent)
    if r.returncode != 0:
        raise SystemExit(f"{step[0]} failed (exit code {r.returncode}). Later steps need its output, so fix it and run again.")
print("\nDone. Results are in out/features, out/lab, out/showroom and out/figures.")
