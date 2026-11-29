#!/usr/bin/env python3
"""
Read the national season composites (cdse_sentinel2_national.py output) at every water unit
(water_network.py output) and write one feature table.

  python3 raster_features.py --tifs "output_national/nl_s2_*/openEO.tif"
  python3 raster_features.py --tifs output_national --line-buffer-m 10

Per unit and year: mean NDVI, mean NDWI, highest NDVI, pixels used. Pixels are those whose centre lies
inside the unit; line units are widened to a strip (--line-buffer-m on each side, default 10 m) because
a ditch of 0.5 to 3 m is narrower than one 10 m pixel. Water areas are used as they are. Where a line
strip and an area overlap, the area wins. Pixels without data (cloud, no clear observation) are skipped.

Each tif is processed once and saved in <out>/parts/, so a run that was stopped picks up where it left off.
The folder name must look like nl_s2_<board>_<year> (that is how cdse_sentinel2_national.py names them).

Output (default HERE/output_features):
  parts/<board>_<year>.csv    one file per tif
  raster_features_long.csv    unit_id, year, ndvi_mean, ndwi_mean, ndvi_max, n_px, n_valid_px
  raster_features_wide.csv    one row per unit: per year columns and the multi-year summary

Needs: rasterio, geopandas, pandas, numpy (rasterio is not in the fetch Docker image's requirements).
"""

import argparse
import glob
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features as rfeatures

HERE = Path(__file__).resolve().parent
RD = 28992


def find_tifs(pattern):
    p = Path(pattern)
    if p.is_dir():
        found = sorted(p.glob("nl_s2_*/openEO.tif"))
    else:
        found = sorted(Path(x) for x in glob.glob(pattern))
    return found


def board_year(tif):
    m = re.match(r"nl_s2_(.+)_(\d{4})(?:_.*)?$", tif.parent.name)
    if not m:
        sys.exit(f"Cannot read board and year from the folder name: {tif.parent.name}")
    return m.group(1).replace("_", " "), int(m.group(2))


def load_units(path, line_buffer_m):
    lines = gpd.read_file(path, layer="lines")
    areas = gpd.read_file(path, layer="areas")
    lines["geometry"] = lines.geometry.buffer(line_buffer_m, cap_style="flat")
    cols = ["unit_id", "board", "kind", "geometry"]
    return lines[cols], areas[cols]


def zonal(tif, lines, areas, board):
    with rasterio.open(tif) as ds:
        names = [d or f"band{i + 1}" for i, d in enumerate(ds.descriptions)]
        if "NDVI" not in names or "NDWI" not in names:
            sys.exit(f"{tif}: expected bands NDVI and NDWI, found {names}")
        arr = ds.read()
        transform, crs, h, w = ds.transform, ds.crs, ds.height, ds.width
    sel = []
    for df in (lines, areas):  # lines first, areas after: areas win where they overlap
        d = df[df["board"] == board]
        sel.append(d.to_crs(crs))
    units = pd.concat(sel, ignore_index=True)
    if units.empty:
        sys.exit(f"No units for board '{board}'. Boards in units file: {sorted(lines['board'].unique())}")
    shapes = [(g, i + 1) for i, g in enumerate(units.geometry)]
    ids = rfeatures.rasterize(shapes, out_shape=(h, w), transform=transform, fill=0, dtype="int32")
    inside = ids > 0
    idv = ids[inside]
    n = len(units) + 1
    out = pd.DataFrame({"unit_id": units["unit_id"].to_numpy()})
    out["n_px"] = np.bincount(idv, minlength=n)[1:]
    for name, key in (("NDVI", "ndvi"), ("NDWI", "ndwi")):
        v = arr[names.index(name)][inside].astype("float64")
        ok = np.isfinite(v)
        cnt = np.bincount(idv[ok], minlength=n)[1:]
        sm = np.bincount(idv[ok], weights=v[ok], minlength=n)[1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{key}_mean"] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
        if key == "ndvi":
            out["n_valid_px"] = cnt
            mx = np.full(n, -np.inf)
            np.maximum.at(mx, idv[ok], v[ok])
            out["ndvi_max"] = np.where(cnt > 0, mx[1:], np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tifs", required=True, help='folder with nl_s2_*/openEO.tif or a glob pattern in quotes')
    ap.add_argument("--units", default=str(HERE / "output_water" / "water_units.gpkg"))
    ap.add_argument("--line-buffer-m", type=float, default=10.0)
    ap.add_argument("--out", default=str(HERE / "output_features"))
    args = ap.parse_args()

    tifs = find_tifs(args.tifs)
    if not tifs:
        sys.exit(f"No tif files found for {args.tifs}")
    out = Path(args.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    lines, areas = load_units(args.units, args.line_buffer_m)
    print(f"{len(tifs)} tifs, {len(lines)} line units, {len(areas)} area units, line strip +-{args.line_buffer_m:g} m")

    for tif in tifs:
        board, year = board_year(tif)
        part = out / "parts" / f"{board.replace(' ', '_')}_{year}.csv"
        if part.exists():
            print(f"skip {tif.parent.name} (done)")
            continue
        res = zonal(tif, lines, areas, board)
        res["year"] = year
        res.to_csv(part, index=False)
        z = int((res["n_valid_px"] == 0).sum())
        print(f"{tif.parent.name}: {len(res)} units, {z} without a valid pixel, median pixels {int(res['n_px'].median())}")

    parts = [pd.read_csv(p) for p in sorted((out / "parts").glob("*.csv"))]
    long = pd.concat(parts, ignore_index=True)[["unit_id", "year", "ndvi_mean", "ndwi_mean", "ndvi_max", "n_px", "n_valid_px"]]
    long = long.sort_values(["unit_id", "year"])
    long.to_csv(out / "raster_features_long.csv", index=False)
    wide = long.pivot(index="unit_id", columns="year", values=["ndvi_mean", "ndwi_mean", "ndvi_max"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    for a in ("ndvi_mean", "ndwi_mean", "ndvi_max"):
        cols = [c for c in wide.columns if c.startswith(a + "_")]
        wide[f"{a}_median"] = wide[cols].median(axis=1)
        wide[f"{a}_std"] = wide[cols].std(axis=1)
    wide["n_years"] = long.dropna(subset=["ndvi_mean"]).groupby("unit_id")["year"].nunique()
    wide["n_px"] = long.groupby("unit_id")["n_px"].max()
    wide.reset_index().to_csv(out / "raster_features_wide.csv", index=False)
    print(f"Wrote {out / 'raster_features_long.csv'} ({len(long)} rows) and raster_features_wide.csv ({len(wide)} units)")


if __name__ == "__main__":
    main()
