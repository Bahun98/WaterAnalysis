"""sq2 step 1: one value per water piece, window and band/index, from the raw openEO series.

Only dates where at least half of the piece is clear count. Writes to out/spectra:
  unit_window_features.csv    median over all clear dates 2018-2025, per window, plus n_obs
  unit_year_summer.csv        same for summer, per year
  unit_year_single_image.csv  per piece and year the clear date closest to 1 Jun / 15 Jul / 1 Sep (max 15 days off)
  extract_summary.csv         what was read and dropped
"""
import pandas as pd

from sq2_common import BASE, FEATURES, MIN_OBS, WINDOWS, read_observations

OUT = BASE / "out" / "spectra"
OUT.mkdir(parents=True, exist_ok=True)

print("reading jobs")
obs, info = read_observations()
obs["month"] = obs["date"].dt.month
obs["year"] = obs["date"].dt.year
obs = obs[obs["month"].between(4, 10)]
print(info)

rows = []
for name, months in WINDOWS.items():
    sub = obs[obs["month"].isin(months)]
    g = sub.groupby("id")
    med = g[FEATURES].median()
    med["n_obs"] = g.size()
    med = med[med["n_obs"] >= MIN_OBS]
    med.insert(0, "window", name)
    rows.append(med.reset_index())
win = pd.concat(rows, ignore_index=True)
win.to_csv(OUT / "unit_window_features.csv", index=False)
print("unit_window_features.csv:", len(win), "rows,", win["id"].nunique(), "water pieces")

summer = obs[obs["month"].isin(WINDOWS["summer"])]
g = summer.groupby(["id", "year"])
ys = g[FEATURES].median()
ys["n_obs"] = g.size()
ys = ys[ys["n_obs"] >= MIN_OBS].reset_index()
ys.to_csv(OUT / "unit_year_summer.csv", index=False)
print("unit_year_summer.csv:", len(ys), "rows")

# single image per piece and year: clear date closest to an anchor date
ANCHORS = {"jun01": "06-01", "jul15": "07-15", "sep01": "09-01"}
picked = []
for name, md in ANCHORS.items():
    target = pd.to_datetime(obs["year"].astype(str) + "-" + md)
    dist = (obs["date"] - target).abs().dt.days
    sub = obs[dist <= 15].assign(dist=dist[dist <= 15])
    best = sub.loc[sub.groupby(["id", "year"])["dist"].idxmin()]
    best = best.assign(anchor=name)
    picked.append(best[["id", "year", "anchor", "date"] + FEATURES])
single = pd.concat(picked, ignore_index=True)
single.to_csv(OUT / "unit_year_single_image.csv", index=False)
print("unit_year_single_image.csv:", len(single), "rows")

pd.Series(info).to_frame("value").to_csv(OUT / "extract_summary.csv")
