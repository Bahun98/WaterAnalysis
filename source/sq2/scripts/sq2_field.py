"""sq2 field (EDA): how invasive pieces differ spectrally from other vegetation and open water, per month.

Classes come from sq2_common.load_units (invasive, other_vegetation, open_water, unlabelled).
Invasive pieces are wider and more often areas, so other_vegetation also gets a width-matched version
(reweighted to the invasive line/area + size mix).

Reads out/spectra/unit_window_features.csv, writes out/field/field_class_overview.csv,
field_monthly_curves.csv and field_monthly_difference.csv.
"""
import numpy as np
import pandas as pd

from sq2_common import BASE, FEATURES, MONTHS, load_units

OUT = BASE / "out" / "field"
OUT.mkdir(parents=True, exist_ok=True)

feat = pd.read_csv(BASE / "out" / "spectra" / "unit_window_features.csv")
units = load_units(feat["id"].unique())
monthly = feat[feat["window"].isin([f"m{m:02d}" for m in MONTHS])].copy()
monthly["month"] = monthly["window"].str[1:].astype(int)
monthly = monthly.merge(units[["id", "ref_class", "stratum", "kind", "size_m"]], on="id")


def wquantile(x, w, qs):
    o = np.argsort(x)
    x, w = x[o], w[o]
    pos = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, pos, x)


# weights so other_vegetation gets the invasive line/area + size mix
inv_share = units[units["ref_class"] == "invasive"]["stratum"].value_counts(normalize=True)
oth = units[units["label"] == "surveyed_negative"]   # all sizes, same negatives as sq2_lab
oth_share = oth["stratum"].value_counts(normalize=True)
weight = (inv_share / oth_share).reindex(oth_share.index).fillna(0.0)
units["w_matched"] = units["stratum"].map(weight).where(units["label"] == "surveyed_negative", 0.0).fillna(0.0)
monthly = monthly.merge(units[["id", "w_matched", "label"]], on="id")

# ---- overview
ov = units.groupby("ref_class").agg(n_units=("id", "size"), share_area_units=("kind", lambda s: float((s == "area").mean())),
                                    median_size_m=("size_m", "median"), n_train=("split", lambda s: int((s == "train").sum())),
                                    n_test=("split", lambda s: int((s == "test").sum())))
nobs = feat[feat["window"] == "season"].merge(units[["id", "ref_class"]], on="id").groupby("ref_class")["n_obs"].median()
ov["median_clear_dates_season"] = nobs
mix = pd.crosstab(units["ref_class"], units["stratum"], normalize="index").round(3).add_prefix("share_")
ov = ov.join(mix)
ov.to_csv(OUT / "field_class_overview.csv")
print(ov.round(3).to_string())

# ---- monthly curves
rows = []
for cls in ["invasive", "other_vegetation", "other_vegetation_matched", "open_water", "unlabelled"]:
    if cls == "other_vegetation_matched":
        d = monthly[(monthly["label"] == "surveyed_negative") & (monthly["w_matched"] > 0)]
        wcol = "w_matched"
    else:
        d = monthly[monthly["ref_class"] == cls]
        wcol = None
    for m in MONTHS:
        dm = d[d["month"] == m]
        if dm.empty:
            continue
        w = dm[wcol].to_numpy() if wcol else np.ones(len(dm))
        for f in FEATURES:
            x = dm[f].to_numpy()
            ok = np.isfinite(x)
            q = wquantile(x[ok], w[ok], [0.25, 0.5, 0.75])
            rows.append({"class": cls, "feature": f, "month": m, "n_units": int(ok.sum()), "p25": q[0], "median": q[1], "p75": q[2]})
curves = pd.DataFrame(rows)
curves.to_csv(OUT / "field_monthly_curves.csv", index=False)

# invasive minus matched other vegetation, in IQRs of the reference
a = curves[curves["class"] == "invasive"].set_index(["feature", "month"])
b = curves[curves["class"] == "other_vegetation_matched"].set_index(["feature", "month"])
diff = pd.DataFrame({"median_invasive": a["median"], "median_reference": b["median"],
                     "difference": a["median"] - b["median"], "reference_iqr": b["p75"] - b["p25"]})
diff["difference_in_iqr"] = diff["difference"] / diff["reference_iqr"]
diff.reset_index().to_csv(OUT / "field_monthly_difference.csv", index=False)
print("\nlargest monthly difference, invasive minus matched other vegetation (ref IQR):")
print(diff["difference_in_iqr"].abs().groupby("feature").max().sort_values(ascending=False).round(2).to_string())
