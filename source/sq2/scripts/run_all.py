"""runs the sq2 scripts in order, stops at the first error. ~3 min"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ["sq2_extract.py", "sq2_field.py", "sq2_lab.py", "sq2_figures.py"]:
    print(f"\n=== {script} ===", flush=True)
    r = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE.parent)
    if r.returncode != 0:
        raise SystemExit(f"{script} failed ({r.returncode})")
print("\ndone, see out/")
