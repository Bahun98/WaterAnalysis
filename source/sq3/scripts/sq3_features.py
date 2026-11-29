"""SQ3 step 1: one feature table per input representation, built from the SQ2 spectra and the SQ1 labels.

Representations (the same water pieces in each, one row per piece):
  month_features.csv   Sentinel-2 time series: monthly median (April to October, all years 2018-2025 pooled) of the 17 bands and
                       indices = 7 time steps x 17 channels. This is the input of the neural network and, flattened, of the trees.
  pool_features.csv    the SQ2 candidate pool: 17 bands/indices x (early, summer, late, season, summer-early, late-summer) = 102
  single_image.csv     the single-image view: median over the years of the image closest to 1 June, 15 July and 1 September
  units.csv            label, 5 km block, split, size class, effort and species of every piece in the sample
  pop_unlabelled.csv   how many unlabelled pieces each block and width class holds (the background sample stands in for them)

Reads  sq2/out/spectra/{unit_window_features,unit_year_single_image}.csv and out/labels_v3/unit_labels.csv
Writes out/features/*.csv
"""
import numpy as np
import pandas as pd

from sq3_common import ANCHORS, BASE, FEATURES, MONTHS, POOL_WINDOWS, WCLASS_BINS, WCLASS_LABELS, find, size_class, size_m

OUT = BASE / "out" / "features"
OUT.mkdir(parents=True, exist_ok=True)

win = pd.read_csv(find("out/spectra/unit_window_features.csv"))
single = pd.read_csv(find("out/spectra/unit_year_single_image.csv"))
labels = pd.read_csv(find("out/labels_v3/unit_labels.csv"))
ids = pd.Index(sorted(win["id"].unique()), name="id")

# ------------------------------------------------------------------ units
u = labels.rename(columns={"unit_id": "id"})
pop_all = u.copy()
u = u[u["id"].isin(ids)].copy()
u["source"] = u["label"].map({"positive": "positive", "surveyed_negative": "surveyed_negative", "unlabelled": "background"})
u["size_m"] = size_m(u["kind"], u["width_mid_m"], u["area_m2"])
u["size_class"] = size_class(u["kind"].to_numpy(), u["size_m"].to_numpy())
u["stratum"] = u["kind"] + "_" + u["size_class"]
u["wc"] = pd.cut(u["size_m"], WCLASS_BINS, labels=WCLASS_LABELS).astype(str)
u["effort_m"] = np.where(u["kind"] == "area", 4 * np.sqrt(u["area_m2"]), u["length_m"])
sp = ["n_Hydrocotyle ranunculoides", "n_Ludwigia", "n_Crassula helmsii"]
has = u[sp].gt(0)
u["species"] = np.where(has.sum(axis=1) == 1, has.idxmax(axis=1).str.replace("n_", "", regex=False), np.where(has.any(axis=1), "mixed", ""))
u["y"] = (u["source"] == "positive").astype(int)
u = u.set_index("id").loc[ids].reset_index()
keep = ["id", "kind", "source", "y", "split", "block_id", "cv_fold", "size_m", "size_class", "stratum", "wc", "effort_m", "species"] + sp
u[keep].to_csv(OUT / "units.csv", index=False)

pa = pop_all[pop_all["label"] == "unlabelled"].copy()
pa["size_m"] = size_m(pa["kind"], pa["width_mid_m"], pa["area_m2"])
pa["wc"] = pd.cut(pa["size_m"], WCLASS_BINS, labels=WCLASS_LABELS).astype(str)
pa.groupby(["block_id", "wc"]).size().rename("N").reset_index().to_csv(OUT / "pop_unlabelled.csv", index=False)
print(f"units {len(u)}: {u['source'].value_counts().to_dict()}; blocks {u['block_id'].nunique()}; "
      f"unlabelled pieces in the population {len(pa)}")

# ------------------------------------------------------------------ monthly time series
month = {}
for m in MONTHS:
    g = win[win["window"] == f"m{m:02d}"].set_index("id")[FEATURES].reindex(ids)
    for f in FEATURES:
        month[f"{f}_m{m:02d}"] = g[f].to_numpy()
mf = pd.DataFrame(month, index=ids).rename_axis("id").reset_index()
mf.to_csv(OUT / "month_features.csv", index=False)
print(f"month_features: {mf.shape[1] - 1} columns, share missing {mf.drop(columns='id').isna().mean().mean():.4f}")

# ------------------------------------------------------------------ SQ2 candidate pool
W = {w: win[win["window"] == w].set_index("id")[FEATURES].reindex(ids) for w in POOL_WINDOWS}
pool = {}
for f in FEATURES:
    for w in POOL_WINDOWS:
        pool[f"{f}|{w}"] = W[w][f].to_numpy()
    pool[f"{f}|summer-early"] = (W["summer"][f] - W["early"][f]).to_numpy()
    pool[f"{f}|late-summer"] = (W["late"][f] - W["summer"][f]).to_numpy()
pf = pd.DataFrame(pool, index=ids).rename_axis("id").reset_index()
pf.to_csv(OUT / "pool_features.csv", index=False)
print(f"pool_features: {pf.shape[1] - 1} candidates")

# ------------------------------------------------------------------ single image
sg = single.groupby(["id", "anchor"])[FEATURES].median().reset_index()
si = {}
for a in ANCHORS:
    g = sg[sg["anchor"] == a].set_index("id").reindex(ids)
    for f in FEATURES:
        si[f"{f}|{a}"] = g[f].to_numpy()
sf = pd.DataFrame(si, index=ids).rename_axis("id").reset_index()
sf.to_csv(OUT / "single_image.csv", index=False)
print(f"single_image: {sf.shape[1] - 1} columns (17 bands/indices x 3 anchor dates), share missing {sf.drop(columns='id').isna().mean().mean():.4f}")
