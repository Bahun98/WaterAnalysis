"""Runs the whole SQ1 analysis in the right order: the three analysis scripts first, then the figures.

Start it with the Python of the project's .venv, for example:  .venv\\Scripts\\python.exe scripts\\run_all.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["sq1_mcdm.py", "sq1_temporal.py", "sq1_spatial.py", "sq1_figures.py"]  # figures last, it reads the other CSV files

for name in STEPS:
    print(f"\n=== {name} ===", flush=True)
    result = subprocess.run([sys.executable, str(HERE / name)])
    if result.returncode != 0:
        sys.exit(f"{name} stopped with an error (exit code {result.returncode}). Fix that and run again.")
print("\nAll done. Results are in out/mcdm, out/temporal, out/spatial and out/figures.")
