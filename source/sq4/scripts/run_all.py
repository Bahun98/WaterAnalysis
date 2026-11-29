"""Run every SQ4 step in order and stop at the first error:  python scripts/run_all.py

  python scripts/run_all.py                    audit, Lab (label variants and validation schemes), Showroom, figures
  python scripts/run_all.py --strict-prep DIR  also first make the strict-position labels (variant G); DIR is the data preparation folder
  python scripts/run_all.py --schemes fixed    only the fixed split for the label variants (a few minutes)

Needs the data preparation outputs (SQ1) and the SQ3 tables (see README.md). Takes about 10 minutes on 2 processor cores
(129 model fits for the Lab step, about 8 minutes, plus about 1 minute for variant G)."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--schemes", default="fixed,lobo,vs", help="fixed, lobo and vs (random folds, blocks, buffered blocks)")
ap.add_argument("--jobs", default="2", help="processor cores")
ap.add_argument("--strict-prep", default=None, help="data preparation folder; when given, sq4_strict_labels.py runs first (needs the NDFF files and the water pieces there)")
a = ap.parse_args()

steps = []
if a.strict_prep:
    steps.append(["sq4_strict_labels.py", "--prep", a.strict_prep])
steps += [["sq4_audit.py"], ["sq4_lab.py", "--schemes", a.schemes, "--jobs", a.jobs], ["sq4_showroom.py"], ["sq4_figures.py"]]

for step in steps:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    r = subprocess.run([sys.executable, str(HERE / step[0])] + step[1:], cwd=HERE.parent)
    if r.returncode != 0:
        raise SystemExit(f"{step[0]} failed (exit code {r.returncode}). Later steps need its output, so fix it and run again.")
print("\nDone. Results are in out/audit, out/lab, out/showroom and out/figures.")
