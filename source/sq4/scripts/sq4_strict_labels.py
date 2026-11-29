"""SQ4: run the label step of the data preparation a second time with a stricter positional rule, to see what imprecise records do to the labels.

Strict rule: a record is used only when its stated position uncertainty is at most 10 m (default of the data preparation: 30 m) and it lies within 10 m of
the water piece (default: 30 m). Everything else (years, obfuscation, taxa, split seed) is as in the data preparation.
The result is out/labels_strict10/unit_labels.csv. Only unit_labels.csv and label_summary.csv are kept; label_records.csv holds
record coordinates and is deleted (those should stay off shared storage).

Needs: the data preparation package (label_units.py, negative_taxa_aquatic.txt, gbif_reference_candidates.csv), the water pieces and the NDFF files.
Run:  python scripts/sq4_strict_labels.py --prep ../preprocessing --ndff ../preprocessing/ndff --units ../preprocessing/output_water/water_units.gpkg
      (add --max 15 for the 15 m rule; the default 10 is the one the label variants use)
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--prep", default=str(Path(__file__).resolve().parents[2] / "preprocessing"))
ap.add_argument("--ndff", default=None, help="folder with the NDFF .gpkg files (default: <prep>/ndff)")
ap.add_argument("--units", default=None, help="water_units.gpkg (default: <prep>/output_water/water_units.gpkg)")
ap.add_argument("--max", type=float, default=10.0)
ap.add_argument("--seed", default="750")
a = ap.parse_args()
prep = Path(a.prep)
ndff = Path(a.ndff) if a.ndff else prep / "ndff"
units = Path(a.units) if a.units else prep / "output_water" / "water_units.gpkg"
out = Path(__file__).resolve().parents[1] / "out" / f"labels_strict{int(a.max)}"
files = sorted(ndff.glob("*.gpkg"))
if not files or not (prep / "label_units.py").exists() or not units.exists():
    sys.exit(f"Missing input: NDFF files in {ndff} ({len(files)} found), {prep / 'label_units.py'}, {units}")
cmd = [sys.executable, str(prep / "label_units.py")]
for f in files:
    cmd += ["--records", str(f)]
cmd += ["--records", str(prep / "gbif_reference_candidates.csv"), "--units", str(units), "--negative-taxa", str(prep / "negative_taxa_aquatic.txt"),
        "--seed", a.seed, "--max-unc-m", str(a.max), "--max-match-m", str(a.max), "--out", str(out)]
out.mkdir(parents=True, exist_ok=True)
subprocess.run(cmd, check=True)
for f in ("label_records.csv", "unit_year_positives.csv"):
    (out / f).unlink(missing_ok=True)
print(f"\nKept {sorted(p.name for p in out.iterdir())} in {out}")
