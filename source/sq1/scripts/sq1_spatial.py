"""SQ1 Field, spatial part: how wide is the water network compared with a 10 m (and 20 m) Sentinel-2 pixel."""
import numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
BASE = Path(__file__).resolve().parent.parent
W = BASE / "out" / "water" / "water_units.gpkg"
OUT = BASE / "out" / "spatial"; OUT.mkdir(parents=True, exist_ok=True)
lines = gpd.read_file(W, layer="lines"); areas = gpd.read_file(W, layer="areas")
print(len(lines), "line units,", len(areas), "area units")

L = lines.groupby("breedteklasse").agg(units=("unit_id", "size"), length_km=("length_m", lambda s: s.sum() / 1000)).reset_index()
print(L); L.to_csv(OUT / "spatial_lines_by_class.csv", index=False)
print("total line length km", L.length_km.sum())

areas["cls"] = areas["breedteklasse"].fillna("lake or pond (no class)")
A = areas.groupby("cls").agg(units=("unit_id", "size"), area_ha=("area_m2", lambda s: s.sum() / 1e4)).reset_index()
print(A); A.to_csv(OUT / "spatial_areas_by_class.csv", index=False)

D = [5, 10, 15, 20, 30, 50]
res = []
def erode_shares(geoms):
    g = geoms.buffer(0.1).union_all()
    tot = g.area
    out = {"area_ha": tot / 1e4}
    for d in D:
        out[f"ge{d}m"] = g.buffer(-(d + 0.1)).area / tot
    return out
r = erode_shares(areas.geometry); r["group"] = "all water areas"; res.append(r); print(r, flush=True)
for c, sub in areas.groupby("cls"):
    r = erode_shares(sub.geometry); r["group"] = c; res.append(r); print(c, {k: round(v, 3) for k, v in r.items() if k != "group"}, flush=True)
R = pd.DataFrame(res); R.to_csv(OUT / "spatial_area_interior.csv", index=False)

# pixels per unit as actually used by the pipeline (centres inside the unit; line units widened 10 m each side)
f = pd.read_csv(BASE / "out" / "features" / "raster_features_long.csv", usecols=["unit_id", "year", "n_px", "n_valid_px"])
f["kind"] = np.where(f.unit_id.str[0] == "L", "line", "area")
g = f.groupby("kind")["n_px"].describe(percentiles=[.1, .5, .9]); print(g)
g.to_csv(OUT / "spatial_pixels_per_unit.csv")
u = pd.read_csv(BASE / "out" / "labels_v3" / "unit_labels.csv")
u["cls"] = u["breedteklasse"].fillna("lake or pond (no class)")
t = u.groupby(["kind", "cls"]).agg(units=("unit_id", "size"), positives=("label", lambda s: (s == "positive").sum())).reset_index()
t["pos_per_1000_units"] = t.positives / t.units * 1000
print(t); t.to_csv(OUT / "spatial_positives_by_class.csv", index=False)
k = u.groupby("kind").agg(units=("unit_id", "size"), positives=("label", lambda s: (s == "positive").sum()))
k["share_units"] = k.units / k.units.sum(); k["share_pos"] = k.positives / k.positives.sum(); print(k)
k.to_csv(OUT / "spatial_positives_by_kind.csv")
