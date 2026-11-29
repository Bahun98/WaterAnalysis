"""shared bits for the sq2 scripts: input paths, band/index lists, openEO reading, reference classes"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent  # project root
SQ1 = BASE.parent / "sq1"                      # fallback: sq1 in/ and out/ when sq2/in is empty

# where the input data is
JOB_SUBPATHS = [Path("in/output_seasonal/locations_labelled/jobs"),
                Path("in/locations_labelled/jobs"),
                Path("in/output_seasonal--locations_labelled/jobs")]
LABEL_SUBPATH = Path("out/labels_v3/unit_labels.csv")


def job_dirs():
    """all openEO job folders (one per tile and period), sq2 first, then sq1"""
    seen, jobs = set(), []
    for root in (BASE, SQ1):
        for sub in JOB_SUBPATHS:
            d = root / sub
            if d.exists():
                for p in sorted(d.glob("s2pts_*")):
                    if p.name not in seen:
                        seen.add(p.name)
                        jobs.append(p)
    if not jobs:
        raise SystemExit(f"no openEO job folders in {BASE / JOB_SUBPATHS[0]} or {SQ1 / JOB_SUBPATHS[0]}")
    return jobs


def label_file():
    for root in (BASE, SQ1):
        if (root / LABEL_SUBPATH).exists():
            return root / LABEL_SUBPATH
    raise SystemExit(f"unit_labels.csv not in {BASE / LABEL_SUBPATH} or {SQ1 / LABEL_SUBPATH}")


# what is tested
# L2A has 13 bands (B01-B12 + B8A), the fetch has 10: B02-B08, B8A, B11, B12.
# B01 and B09 are 60 m atmosphere bands (not fetched), B10 is not in L2A.
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
FETCHED_INDICES = ["NDVI", "NDWI", "NDMI"]            # per pixel in openEO, then averaged over the piece
DERIVED_INDICES = ["NDRE", "MNDWI", "EVI", "FAI"]     # computed here from the averaged bands
FEATURES = BANDS + FETCHED_INDICES + DERIVED_INDICES
WAVELENGTH_NM = {"B02": 490, "B03": 560, "B04": 665, "B05": 705, "B06": 740, "B07": 783, "B08": 842, "B8A": 865, "B11": 1610, "B12": 2190}
REGION = {"B02": "blue", "B03": "green", "B04": "red", "B05": "red edge 1", "B06": "red edge 2", "B07": "red edge 3",
          "B08": "NIR", "B8A": "narrow NIR", "B11": "SWIR 1", "B12": "SWIR 2"}
FORMULA = {"NDVI": "(B08-B04)/(B08+B04)", "NDWI": "(B03-B08)/(B03+B08)", "NDMI": "(B08-B11)/(B08+B11)",
           "NDRE": "(B8A-B05)/(B8A+B05)", "MNDWI": "(B03-B11)/(B03+B11)",
           "EVI": "2.5*(B08-B04)/(B08+6*B04-7.5*B02+1)", "FAI": "B08-(B04+(B11-B04)*(833-665)/(1614-665))"}

MIN_CLEAR = 0.5        # same rule as sq1
MONTHS = list(range(4, 11))
WINDOWS = {**{f"m{m:02d}": [m] for m in MONTHS}, "early": [4, 5], "summer": [6, 7, 8], "late": [9, 10], "season": MONTHS}
MIN_OBS = 3            # min clear dates for a value in a window


def add_derived(df):
    """add the derived indices"""
    b = df
    df["NDRE"] = (b["B8A"] - b["B05"]) / (b["B8A"] + b["B05"])
    df["MNDWI"] = (b["B03"] - b["B11"]) / (b["B03"] + b["B11"])
    df["EVI"] = 2.5 * (b["B08"] - b["B04"]) / (b["B08"] + 6 * b["B04"] - 7.5 * b["B02"] + 1)
    df["FAI"] = b["B08"] - (b["B04"] + (b["B11"] - b["B04"]) * (833 - 665) / (1614 - 665))
    return df


def read_observations():
    """clear dates (>= MIN_CLEAR) of all jobs as one table, plus a dict with the counts"""
    frames, skipped = [], []
    for jd in job_dirs():
        if not (jd / "timeseries.json").exists():
            skipped.append(jd.name)
            continue
        meta = json.loads((jd / "_meta.json").read_text())
        ids, feats = meta["ids"], meta["features"]
        data = json.loads((jd / "timeseries.json").read_text())
        dates = np.array([k[:10] for k in data])
        a = np.full((len(dates), len(ids), len(feats) + 1), np.nan, dtype=np.float32)   # last slot = clear share
        for i, k in enumerate(data):
            for g, vals in enumerate(data[k]):
                if vals:
                    a[i, g, :] = [np.nan if v is None else v for v in vals]
        ii, gg = np.where(np.nan_to_num(a[:, :, -1]) >= MIN_CLEAR)
        df = pd.DataFrame(a[ii, gg, :-1], columns=feats)
        df.insert(0, "id", np.array(ids)[gg])
        df.insert(1, "date", pd.to_datetime(dates[ii]))
        frames.append(df)
        print(f"  {jd.name}: {len(ids)} locations, {len(df)} clear dates", flush=True)
    d = pd.concat(frames, ignore_index=True)
    n_read = len(d)
    # indices outside -1..1 are near-zero denominators, drop
    ok = d[FETCHED_INDICES].apply(lambda s: s.between(-1, 1)).all(axis=1) & d[BANDS].apply(lambda s: s.between(-0.05, 1.6)).all(axis=1)
    d = add_derived(d[ok].copy())
    ok2 = np.isfinite(d[DERIVED_INDICES]).all(axis=1)
    d = d[ok2].reset_index(drop=True)
    info = {"clear_dates_read": n_read, "dropped_outlier_dates": int(n_read - len(d)), "dates_kept": len(d),
            "units": int(d["id"].nunique()), "jobs_without_timeseries": ";".join(skipped)}
    return d, info


# reference classes
def size_class(kind, size_m):
    """size class for matching. lines: width in m. areas: sqrt(area), a 25 m pond is not a 200 m lake"""
    size_m = np.asarray(size_m, dtype=float)
    line = np.select([size_m <= 3, size_m <= 6], ["<=3", "3-6"], ">6")
    area = np.select([size_m < 30, size_m < 50, size_m < 100], ["<30", "30-50", "50-100"], ">=100")
    return np.where(np.asarray(kind) == "area", area, line)


OPEN_WATER_SIZE_M = 100   # areas with sqrt(area) above this count as open water


def load_units(ids=None):
    """units with NDFF label, size and reference class

    invasive          positive: NDFF record of a target species within 30 m
    open_water        big area, not positive
    other_vegetation  surveyed_negative: plants recorded, no target species
    unlabelled        no record, so unknown
    """
    u = pd.read_csv(label_file())
    if ids is not None:
        u = u[u["unit_id"].isin(set(ids))].copy()
    u["size_m"] = np.where(u["kind"] == "area", np.sqrt(u["area_m2"]), u["width_mid_m"])
    u["size_class"] = size_class(u["kind"].to_numpy(), u["size_m"].to_numpy())
    u["stratum"] = u["kind"] + "_" + u["size_class"]
    big_area = (u["kind"] == "area") & (u["size_m"] >= OPEN_WATER_SIZE_M)
    u["ref_class"] = np.select([u["label"] == "positive", big_area, u["label"] == "surveyed_negative"],
                               ["invasive", "open_water", "other_vegetation"], "unlabelled")
    species = ["n_Hydrocotyle ranunculoides", "n_Ludwigia", "n_Crassula helmsii"]
    has = u[species].gt(0)
    u["species"] = np.where(has.sum(axis=1) == 1, has.idxmax(axis=1).str.replace("n_", "", regex=False), np.where(has.any(axis=1), "mixed", ""))
    return u.rename(columns={"unit_id": "id"})


# AUC with weights (used by the lab script)
def weighted_auc(x, y, w, strata):
    """weighted AUC pooled over strata, only pos/neg pairs within a stratum are compared (tie = 0.5). y is 0/1"""
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        xs, ys, ws = x[m], y[m], w[m]
        nx, nw = xs[ys == 0], ws[ys == 0]
        px, pw = xs[ys == 1], ws[ys == 1]
        if len(nx) == 0 or len(px) == 0 or nw.sum() == 0 or pw.sum() == 0:
            continue
        o = np.argsort(nx)
        nx, cw = nx[o], np.concatenate([[0.0], np.cumsum(nw[o])])
        lo, hi = np.searchsorted(nx, px, "left"), np.searchsorted(nx, px, "right")
        num += float((pw * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum())
        den += float(pw.sum() * cw[-1])
    return np.nan if den == 0 else num / den
