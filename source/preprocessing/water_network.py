#!/usr/bin/env python3
"""
Water network for the screening units: TOP10NL water lines and water areas from
PDOK, clipped to the chosen water boards and cut into units.

  python3 water_network.py                       # De Dommel + Aa en Maas
  python3 water_network.py --boards "dommel"     # name parts, comma separated
  python3 water_network.py --segment-m 50 --tile-m 200

Units
  lines  (ditches, streams, narrower than about 6 m in TOP10NL): cut into pieces of
         about --segment-m metres, unit ids L000001...
  areas  (wide canals, ponds, lakes): the polygon is cut with a --tile-m grid,
         pieces smaller than --min-area-m2 are dropped, unit ids A000001...
Left out by default:
  - waters under the surface (culverts, siphons, tunnels: hoogteniveau below 0), they cannot be
    seen from space (--keep-underground to keep them)
  - dry ditches and grips (typewater "greppel, droge sloot"), about two thirds of all TOP10NL
    ditch length in Brabant and not aquatic habitat (--keep-dry-ditches to keep them)

Output (default HERE/output_water):
  raw/<layer>.gpkg          what PDOK returned, reused on the next run (--refresh to download again)
  water_units.gpkg          layers "lines" and "areas", RD New (EPSG:28992)
  water_units.csv           one row per unit without geometry (id, kind, board, width, size, x/y RD, lon/lat)
  water_summary.csv         length and area per board, kind and width class

Needs: geopandas, pandas, numpy, shapely, requests (all in the Docker image).
"""

import argparse
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import box
from shapely.ops import substring

HERE = Path(__file__).resolve().parent
PDOK_ITEMS = "https://api.pdok.nl/brt/top10nl/ogc/v1/collections/{}/items"
RD_URI = "http://www.opengis.net/def/crs/EPSG/0/28992"
RD = 28992
PAGE = 1000
DEFAULT_BOARDS = "dommel,aa en maas"
KEEP_COLS = ["pdok_id", "lokaal_id", "typewater", "breedteklasse", "hoofdafwatering", "hoogteniveau", "functie"]


def board_selection(geojson, boards_arg):
    g = gpd.read_file(geojson)
    if g.crs is None or g.crs.to_epsg() not in (4326, 4979):
        sys.exit("The board GeoJSON should be in lon/lat (CRS84).")
    g = g.to_crs(RD)
    g["board"] = g["waterbeheerder"].str.lower().str.replace("_", " ", regex=False)
    if boards_arg.strip().lower() == "all":
        return g[["board", "geometry"]].reset_index(drop=True)
    parts = [p.strip().lower().replace("_", " ") for p in boards_arg.split(",") if p.strip()]
    mask = g["board"].apply(lambda n: any(p in n for p in parts))
    if not mask.any():
        sys.exit(f"No board matches {parts}. Names look like: {', '.join(g['board'].head(3))}, ...")
    return g.loc[mask, ["board", "geometry"]].reset_index(drop=True)


def get_json(session, url, params=None, tries=6):
    for attempt in range(tries):
        try:
            r = session.get(url, params=params, timeout=90)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if attempt == tries - 1:
                sys.exit(f"PDOK request failed after {tries} tries: {type(e).__name__}: {e}")
            wait = 5 * (attempt + 1)
            print(f"  PDOK problem ({type(e).__name__}), trying again in {wait}s")
            time.sleep(wait)


def fetch_layer(layer, bbox, cache_dir, refresh):
    cache = cache_dir / f"{layer}.gpkg"
    if cache.exists() and not refresh:
        gdf = gpd.read_file(cache)
        print(f"{layer}: {len(gdf)} features from cache {cache}")
        return gdf
    session = requests.Session()
    url = PDOK_ITEMS.format(layer)
    params = {"f": "json", "limit": PAGE, "bbox": ",".join(f"{v:.0f}" for v in bbox),
              "bbox-crs": RD_URI, "crs": RD_URI}
    feats, page = [], 0
    while url:
        data = get_json(session, url, params if page == 0 else None)
        for f in data.get("features", []):
            f["properties"]["pdok_id"] = f.get("id")
            feats.append(f)
        page += 1
        if page % 10 == 0:
            print(f"  {layer}: {len(feats)} features so far")
        url = next((l["href"] for l in data.get("links", []) if l.get("rel") == "next"), None)
    if not feats:
        sys.exit(f"PDOK returned no {layer} features for this bounding box.")
    gdf = gpd.GeoDataFrame.from_features(feats, crs=RD)
    for c in KEEP_COLS:
        if c not in gdf.columns:
            gdf[c] = None
    gdf = gdf[KEEP_COLS + ["geometry"]]
    cache_dir.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache, driver="GPKG")
    print(f"{layer}: {len(gdf)} features downloaded, cached in {cache}")
    return gdf


def width_mid(text):
    """'0,5 - 3 meter' -> 1.75, '6 - 12 meter' -> 9, 'meer dan 12 meter' -> 12 (a lower bound)."""
    if not isinstance(text, str):
        return np.nan
    nums = [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:,\d+)?", text)]
    if not nums:
        return np.nan
    return float(np.mean(nums[:2])) if len(nums) >= 2 else nums[0]


def split_line(geom, seg_m):
    n = max(1, int(round(geom.length / seg_m)))
    if n == 1:
        return [geom]
    cuts = np.linspace(0.0, geom.length, n + 1)
    return [substring(geom, a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def make_lines(lines, boards, seg_m, min_len):
    clipped = gpd.overlay(lines, boards, how="intersection", keep_geom_type=True)
    clipped = clipped.explode(index_parts=False).reset_index(drop=True)
    rows = []
    for rec in clipped.itertuples(index=False):
        for piece in split_line(rec.geometry, seg_m):
            if piece.length >= min_len:
                rows.append({**{c: getattr(rec, c) for c in KEEP_COLS + ["board"]}, "geometry": piece})
    out = gpd.GeoDataFrame(rows, crs=RD)
    dropped = len(clipped) - out["pdok_id"].nunique()
    out.insert(0, "unit_id", [f"L{i:06d}" for i in range(1, len(out) + 1)])
    out["kind"] = "line"
    out["length_m"] = out.geometry.length.round(1)
    out["area_m2"] = np.nan
    mid = out.geometry.interpolate(0.5, normalized=True)
    out["x_rd"], out["y_rd"] = mid.x.round(1), mid.y.round(1)
    return out, dropped


def make_areas(areas, boards, tile_m, min_area):
    clipped = gpd.overlay(areas, boards, how="intersection", keep_geom_type=True)
    clipped = clipped.explode(index_parts=False).reset_index(drop=True)
    xmin, ymin, xmax, ymax = clipped.total_bounds
    xs = np.arange(np.floor(xmin / tile_m) * tile_m, xmax, tile_m)
    ys = np.arange(np.floor(ymin / tile_m) * tile_m, ymax, tile_m)
    cells = gpd.GeoDataFrame(
        {"tile": [f"{int(x)}_{int(y)}" for x in xs for y in ys]},
        geometry=[box(x, y, x + tile_m, y + tile_m) for x in xs for y in ys], crs=RD)
    hit = np.unique(clipped.sindex.query(cells.geometry, predicate="intersects")[0])
    cells = cells.iloc[hit]
    pieces = gpd.overlay(clipped, cells, how="intersection", keep_geom_type=True)
    pieces = pieces.explode(index_parts=False).reset_index(drop=True)
    pieces["area_m2"] = pieces.geometry.area.round(1)
    before = len(pieces)
    pieces = pieces[pieces["area_m2"] >= min_area].reset_index(drop=True)
    pieces.insert(0, "unit_id", [f"A{i:06d}" for i in range(1, len(pieces) + 1)])
    pieces["kind"] = "area"
    pieces["length_m"] = np.nan
    pt = pieces.geometry.representative_point()
    pieces["x_rd"], pieces["y_rd"] = pt.x.round(1), pt.y.round(1)
    return pieces.drop(columns=["tile"]), before - len(pieces)


def add_common(df):
    df["width_mid_m"] = df["breedteklasse"].apply(width_mid)
    from pyproj import Transformer
    t = Transformer.from_crs(RD, 4326, always_xy=True)
    lon, lat = t.transform(df["x_rd"].to_numpy(), df["y_rd"].to_numpy())
    df["lon"], df["lat"] = np.round(lon, 6), np.round(lat, 6)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boards", default=DEFAULT_BOARDS, help='name parts, comma separated, or "all"')
    ap.add_argument("--geojson", default=str(HERE / "nl_waterboards_aoi.geojson"))
    ap.add_argument("--segment-m", type=float, default=100.0)
    ap.add_argument("--min-segment-m", type=float, default=10.0)
    ap.add_argument("--tile-m", type=float, default=250.0)
    ap.add_argument("--min-area-m2", type=float, default=300.0)
    ap.add_argument("--keep-underground", action="store_true")
    ap.add_argument("--keep-dry-ditches", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="download from PDOK again")
    ap.add_argument("--out", default=str(HERE / "output_water"))
    args = ap.parse_args()

    out = Path(args.out)
    boards = board_selection(args.geojson, args.boards)
    print("Boards:", ", ".join(boards["board"]))
    bbox = boards.total_bounds
    print(f"Bounding box RD km: x {bbox[0]/1000:.0f}-{bbox[2]/1000:.0f}, y {bbox[1]/1000:.0f}-{bbox[3]/1000:.0f}")

    raw = out / "raw"
    lines = fetch_layer("waterdeel_lijn", bbox, raw, args.refresh)
    areas = fetch_layer("waterdeel_vlak", bbox, raw, args.refresh)

    for name, gdf in (("lines", lines), ("areas", areas)):
        under = (pd.to_numeric(gdf["hoogteniveau"], errors="coerce") < 0).sum()
        print(f"{name}: {under} of {len(gdf)} are underground (hoogteniveau below 0)")
    if not args.keep_underground:
        lines = lines[~(pd.to_numeric(lines["hoogteniveau"], errors="coerce") < 0)]
        areas = areas[~(pd.to_numeric(areas["hoogteniveau"], errors="coerce") < 0)]

    dry = lines["typewater"].fillna("").str.contains("droge sloot|greppel", case=False)
    print(f"lines: {int(dry.sum())} of {len(lines)} are dry ditches or grips")
    if not args.keep_dry_ditches:
        lines = lines[~dry]

    line_units, short = make_lines(lines, boards, args.segment_m, args.min_segment_m)
    area_units, small = make_areas(areas, boards, args.tile_m, args.min_area_m2)
    line_units, area_units = add_common(line_units), add_common(area_units)
    print(f"Line units: {len(line_units)} (pieces shorter than {args.min_segment_m:g} m dropped)")
    print(f"Area units: {len(area_units)} ({small} pieces below {args.min_area_m2:g} m2 dropped)")

    out.mkdir(parents=True, exist_ok=True)
    gpkg = out / "water_units.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    line_units.to_file(gpkg, layer="lines", driver="GPKG")
    area_units.to_file(gpkg, layer="areas", driver="GPKG")

    cols = ["unit_id", "kind", "board", "typewater", "breedteklasse", "width_mid_m", "hoofdafwatering",
            "length_m", "area_m2", "x_rd", "y_rd", "lon", "lat", "pdok_id"]
    units = pd.concat([line_units[cols], area_units[cols]], ignore_index=True)
    units.to_csv(out / "water_units.csv", index=False)

    summary = (units.assign(width_class=units["breedteklasse"].fillna("unknown"))
               .groupby(["board", "kind", "width_class"])
               .agg(units=("unit_id", "size"), length_km=("length_m", lambda s: s.sum() / 1000),
                    area_ha=("area_m2", lambda s: s.sum() / 10000))
               .round(2).reset_index())
    summary.to_csv(out / "water_summary.csv", index=False)

    print("\nLength of line units by board and width class (km):")
    pv = (line_units.assign(width_class=line_units["breedteklasse"].fillna("unknown"))
          .pivot_table(index="width_class", columns="board", values="length_m", aggfunc="sum", fill_value=0) / 1000)
    print(pv.round(0).to_string())
    print(f"\nWrote {gpkg}, {out / 'water_units.csv'}, {out / 'water_summary.csv'}")


if __name__ == "__main__":
    main()
