#!/usr/bin/env python3
"""
Build the location file for cdse_sentinel2_points.py: the labelled water units plus a background sample.

  python3 make_points_input.py --units output_water/water_units.gpkg --labels output_labels/unit_labels.csv

Contents (one polygon per unit, WGS84 GeoJSON, id = unit_id):
  all positive units, all surveyed-negative units, and N background units drawn from the unlabelled ones,
  matched to the positives on water width class (so the background is not just wide water).
Lines are widened to a strip (--line-buffer-m each side, 10 m by default, the same as raster_features.py).
MultiPolygons are split: the largest part is kept, because the points script cannot take MultiPolygons.

Outputs in --out: locations_labelled.geojson, locations_labelled_info.csv (id, label, split, block_id,
kind, width class, source), so labels and splits are joined back by id after the fetch.
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon

HERE = Path(__file__).resolve().parent


def wclass(width, kind, area):
    size = np.where(kind == "area", np.sqrt(area), width)
    return pd.cut(size, [0, 1.5, 3, 6, 12, 1e9], labels=["<=1.5", "1.5-3", "3-6", "6-12", ">12"]).astype(str)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", default=str(HERE / "output_water" / "water_units.gpkg"))
    ap.add_argument("--labels", default=str(HERE / "output_labels" / "unit_labels.csv"))
    ap.add_argument("--n-background", type=int, default=3000)
    ap.add_argument("--line-buffer-m", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "output_points_input"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    lab = pd.read_csv(a.labels)
    lab["wclass"] = wclass(lab["width_mid_m"].to_numpy(), lab["kind"].to_numpy(), lab["area_m2"].to_numpy())
    pos = lab[lab["label"] == "positive"]
    neg = lab[lab["label"] == "surveyed_negative"]
    pool = lab[lab["label"] == "unlabelled"]
    share = pos["wclass"].value_counts(normalize=True)
    rng = np.random.default_rng(a.seed)
    parts = []
    for wc, sh in share.items():
        cand = pool[pool["wclass"] == wc]
        parts.append(cand.sample(min(len(cand), int(round(sh * a.n_background))), random_state=int(rng.integers(1e9))))
    bg = pd.concat(parts)
    sel = pd.concat([pos.assign(source="positive"), neg.assign(source="surveyed_negative"), bg.assign(source="background")])
    ids = set(sel["unit_id"])

    lines = gpd.read_file(a.units, layer="lines")
    areas = gpd.read_file(a.units, layer="areas")
    lines = lines[lines["unit_id"].isin(ids)].copy()
    areas = areas[areas["unit_id"].isin(ids)].copy()
    lines["geometry"] = lines.geometry.buffer(a.line_buffer_m, cap_style="flat")
    g = pd.concat([lines[["unit_id", "geometry"]], areas[["unit_id", "geometry"]]], ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=lines.crs).to_crs(4326)
    n_multi = int((g.geometry.geom_type == "MultiPolygon").sum())
    g["geometry"] = [max(x.geoms, key=lambda p: p.area) if isinstance(x, MultiPolygon) else x for x in g.geometry]
    g["geometry"] = shapely.force_2d(g.geometry.to_numpy())  # the points script needs plain x,y
    g = g[~g.geometry.is_empty & g.geometry.is_valid].rename(columns={"unit_id": "id"})
    feats = [{"type": "Feature", "properties": {"id": r.id}, "geometry": json.loads(gpd.GeoSeries([r.geometry]).to_json())["features"][0]["geometry"]}
             for r in g.itertuples()]
    (out / "locations_labelled.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    info = sel[sel["unit_id"].isin(set(g["id"]))][["unit_id", "source", "label", "split", "block_id", "cv_fold", "kind", "wclass",
                                                   "width_mid_m", "n_ambiguous"]].rename(columns={"unit_id": "id"})
    info.to_csv(out / "locations_labelled_info.csv", index=False)
    print(f"{len(feats)} polygons ({n_multi} multipolygons reduced to their largest part)")
    print(info.groupby(["source", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
