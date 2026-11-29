#!/usr/bin/env python3
"""
Runs the pre-processing steps in order, so the commands don't have to be typed one by one.
This file has to stay in the same folder as the other scripts.

  python run_pipeline.py --dry-run            show the commands, run nothing
  python run_pipeline.py                      run steps 1 to 3
  python run_pipeline.py --steps 2-3          run only steps 2 and 3
  python run_pipeline.py --steps 4            run only step 4 (optional)

Steps
  1  water_network.py       water units from TOP10NL (needs internet)       -> output_water/
  2  label_units.py         NDFF records to labels and the train/test split -> output_labels/
  3  raster_features.py     satellite values per unit and year              -> output_features/
  4  make_points_input.py   location file for the monthly fetch (optional)  -> output_points_input/

Folders it looks for, next to this file (change them with the options):
  ndff/                          the NDFF .gpkg files
  output_national/               the CDSE results, one folder per board and year (nl_s2_*/openEO.tif)
  negative_taxa_aquatic.txt      the list of other water plants
  nl_waterboards_aoi.geojson     the board outlines (step 1)
Each step script stops with an error message if an input is missing.
The satellite fetches (yearly composites and monthly values) are not part of this file. They run on the VM with Docker.
"""
import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEEDS = {"1": ["geopandas", "pandas", "numpy", "shapely", "pyproj", "requests"],
         "2": ["geopandas", "pandas", "numpy", "shapely", "pyogrio"],
         "3": ["geopandas", "pandas", "numpy", "rasterio"],
         "4": ["geopandas", "pandas", "numpy", "shapely"]}


def parse_steps(text):
    out = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return sorted(out)


def build(step, a):
    py = sys.executable
    p = lambda *x: str(HERE.joinpath(*x))
    if step == 1:
        return [py, p("water_network.py")]
    if step == 2:
        files = sorted(Path(a.ndff).glob("*.gpkg"))
        if not files:
            sys.exit(f"Step 2: no .gpkg files in {a.ndff}. Put the NDFF files there or use --ndff FOLDER.")
        cmd = [py, p("label_units.py")]
        for f in files:
            cmd += ["--records", str(f)]
        for e in a.extra_records:
            cmd += ["--records", e]
        if Path(a.negative_taxa).exists():
            cmd += ["--negative-taxa", a.negative_taxa]
        return cmd + ["--seed", a.seed]
    if step == 3:
        return [py, p("raster_features.py"), "--tifs", a.tifs]
    if step == 4:
        return [py, p("make_points_input.py")]
    sys.exit(f"Unknown step {step}. The steps are 1 to 4.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="1-3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ndff", default=str(HERE / "ndff"))
    ap.add_argument("--tifs", default=str(HERE / "output_national"))
    ap.add_argument("--extra-records", action="append", default=[], help="extra record file for step 2 (CSV or GPKG), can be repeated")
    ap.add_argument("--negative-taxa", default=str(HERE / "negative_taxa_aquatic.txt"))
    ap.add_argument("--seed", default="750")
    a = ap.parse_args()
    steps = parse_steps(a.steps)

    missing = {}
    for s in steps:
        for mod in NEEDS.get(str(s), []):
            try:
                importlib.import_module(mod)
            except ImportError:
                missing.setdefault(mod, []).append(s)
    if missing:
        names = " ".join(missing)
        print(f"These Python packages are not installed: {', '.join(missing)}\nInstall with:\n  {Path(sys.executable).name} -m pip install {names}")
        if not a.dry_run:
            sys.exit(1)

    for s in steps:
        cmd = build(s, a)
        print(f"\n=== Step {s}: {Path(cmd[1]).name} ===")
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        if a.dry_run:
            continue
        t0 = time.time()
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"Step {s} stopped with exit code {r.returncode}. Fix that first, then run again with --steps {s}-{steps[-1]}.")
        print(f"Step {s} done in {time.time() - t0:.0f} s")
    print("\nDone.")


if __name__ == "__main__":
    main()
