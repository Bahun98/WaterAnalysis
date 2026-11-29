#!/usr/bin/env python3
"""
Match species records (GBIF, NDFF) to the water units from water_network.py and make the labels
and the locked spatial train/test split.

  # first look at a new NDFF file: fields, CRS, geometry types, a few rows
  python3 label_units.py --inspect data/ndff_140-415.gpkg

  # labels from GBIF only
  python3 label_units.py --records data/gbif_reference_candidates.csv

  # GBIF + all NDFF exports (names with * need quotes outside a shell glob)
  python3 label_units.py --records data/gbif_reference_candidates.csv --records data/ndff/*.gpkg

Records
  *.csv      needs a latitude and a longitude column (decimalLatitude/decimalLongitude, lat/lon)
  *.gpkg     any geometry type, any CRS (no CRS is read as RD New, EPSG:28992); points, lines and
             polygons are reduced to a representative point and the size of the geometry counts
             as extra position uncertainty
  NDFF exports: no accuracy column exists, so the size of the record polygon is the accuracy
  (half its diagonal). Obfuscated records ("Vervaging") and records covering a period longer than
  --max-span-days are not used.
  Column names are found automatically when they are common ones (scientificName, species,
  wetenschappelijke naam, jaar, datum, nauwkeurigheid ...). If not, the script stops and lists
  the columns, then use --species-col, --year-col, --date-col, --unc-col.

Labels (per unit, over all years in --years)
  positive           at least one target-species record matched within its position uncertainty
  surveyed_negative  no target record, but at least --min-other records of other plants matched
                     (only possible with NDFF exports that hold more than the target species).
                     "Probably looked at and not found", not proof of absence. To count only
                     aquatic and wetland plants, give --negative-taxa a text file with one
                     scientific name per line.
  unlabelled         everything else

Split: units are grouped in --block-km squares (default 5 km, the NDFF square size) and each block
goes to train or test from a hash of its coordinates and --seed. The same block always gets the
same side, also when you add more data later. Train blocks also get a cross-validation fold.
Pick the seed and test share before looking at any spectral results, then keep them.

Output (default HERE/output_labels):
  label_records.csv        every record with its status and matched unit
  unit_labels.csv          every water unit: label, counts per target, block, split, cv_fold
  unit_year_positives.csv  unit, year, target, number of records (for year-specific labels)
  label_summary.csv        the funnel and the counts per split
"""

import argparse
import re
import sys
import zlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
RD = 28992

# Dutch common names are matched at the start of the name. Check them against the real NDFF file.
TARGET_NAMES = [
    ("hydrocotyle ranunculoides", "Hydrocotyle ranunculoides"),
    ("grote waternavel", "Hydrocotyle ranunculoides"),
    ("ludwigia grandiflora", "Ludwigia"),
    ("ludwigia peploides", "Ludwigia"),
    ("waterteunisbloem", "Ludwigia"),
    ("crassula helmsii", "Crassula helmsii"),
    ("watercrassula", "Crassula helmsii"),
]
TARGET_GROUPS = ["Hydrocotyle ranunculoides", "Ludwigia", "Crassula helmsii"]

COL_CANDIDATES = {
    "species": ["scientificname", "species", "wetenschappelijkenaam", "wetenschappelijke_naam", "wetenschappelijke naam",
                "taxon", "soort", "soortnaam", "naam", "nederlandsenaam", "nederlandse naam"],
    "year": ["year", "jaar"],
    "date": ["eventdate", "datum", "begindatum", "datum_begin", "date", "waarnemingsdatum", "periode start"],
    "date_end": ["periode stop", "einddatum", "datum_eind"],
    "blur": ["vervaging", "obfuscation"],
    "unc": ["coordinateuncertaintyinmeters", "unc_m", "nauwkeurigheid", "accuracy", "onnauwkeurigheid",
            "positienauwkeurigheid", "precisie"],
    "id": ["gbifid", "id", "observatieid", "waarnemingid", "waarneming_id", "fid", "recordid", "identiteit"],
    "lat": ["decimallatitude", "lat", "latitude"],
    "lon": ["decimallongitude", "lon", "lng", "longitude"],
}


def pick(columns, key, override=None):
    if override:
        if override not in columns:
            sys.exit(f"Column '{override}' not found. Columns: {', '.join(map(str, columns))}")
        return override
    low = {str(c).lower(): c for c in columns}
    for cand in COL_CANDIDATES[key]:
        if cand in low:
            return low[cand]
    return None


def target_group(name):
    n = re.sub(r"\s+", " ", str(name).strip().lower())
    for key, grp in TARGET_NAMES:
        if n.startswith(key):
            return grp
    return None


def inspect(path, layer):
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, nrows=5)
        print(f"{p}: CSV, columns:\n  " + "\n  ".join(df.columns))
        print(df.head(3).T.to_string())
        return
    layers = gpd.list_layers(p)
    print(f"{p}: layers {layers['name'].tolist()}")
    g = gpd.read_file(p, layer=layer, rows=2000)
    print(f"layer {layer or layers['name'].iloc[0]}: CRS {g.crs.to_string() if g.crs else 'none (read as RD New)'}")
    print("geometry types (first 2000 rows):", g.geometry.geom_type.value_counts().to_dict())
    print("columns:\n  " + "\n  ".join(f"{c}  [{g[c].dtype}]" for c in g.columns if c != "geometry"))
    print("first rows:")
    print(g.drop(columns="geometry").head(3).T.to_string())
    for key in ("species", "year", "date", "unc", "id"):
        print(f"auto-detected {key}: {pick(list(g.columns), key)}")


def load_records(path, args):
    p = Path(path)
    src = p.stem
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, low_memory=False)
        cols = list(df.columns)
        lat, lon = pick(cols, "lat"), pick(cols, "lon")
        if not lat or not lon:
            sys.exit(f"{p}: no latitude/longitude columns. Columns: {', '.join(cols)}")
        from pyproj import Transformer
        x, y = Transformer.from_crs(4326, RD, always_xy=True).transform(df[lon].to_numpy(float), df[lat].to_numpy(float))
        extra = np.zeros(len(df))
        kind = np.array(["point"] * len(df))
    else:
        g = gpd.read_file(p, layer=args.layer)
        if g.crs is None:
            g = g.set_crs(RD)
        g = g.to_crs(RD)
        cols = [c for c in g.columns if c != "geometry"]
        df = pd.DataFrame(g.drop(columns="geometry"))
        rep = g.geometry.centroid
        x, y = rep.x.to_numpy(), rep.y.to_numpy()
        kind = g.geometry.geom_type.to_numpy()
        minx, miny, maxx, maxy = g.geometry.bounds.T.to_numpy()
        extra = np.hypot(maxx - minx, maxy - miny) / 2.0  # half the extent of a line or polygon record
    sp = pick(cols, "species", args.species_col)
    if not sp:
        sys.exit(f"{p}: cannot tell which column holds the species. Use --species-col. Columns: {', '.join(map(str, cols))}")
    yc, dc, uc, ic = (pick(cols, "year", args.year_col), pick(cols, "date", args.date_col),
                      pick(cols, "unc", args.unc_col), pick(cols, "id"))
    if yc:
        year = pd.to_numeric(df[yc], errors="coerce")
    elif dc:
        year = pd.to_datetime(df[dc], errors="coerce", utc=True).dt.year
    else:
        sys.exit(f"{p}: no year or date column found. Use --year-col or --date-col. Columns: {', '.join(map(str, cols))}")
    unc = pd.to_numeric(df[uc], errors="coerce").to_numpy(float) if uc else np.full(len(df), np.nan)
    unc_known = ~np.isnan(unc)
    is_point = np.char.lower(np.asarray(kind).astype(str)) == "point"
    # no uncertainty given: points get the default, polygons and lines are as uncertain as their size
    unc = np.where(unc_known, unc, np.where(is_point, args.default_unc_m, 0.0))
    end = pick(cols, "date_end")
    span = (pd.to_datetime(df[end], errors="coerce", utc=True) - pd.to_datetime(df[dc], errors="coerce", utc=True)).dt.days if (end and dc) else pd.Series(0, index=df.index)
    blur = pick(cols, "blur")
    blurred = df[blur].fillna("").astype(str).str.strip().ne("").to_numpy() if blur else np.zeros(len(df), bool)
    out = pd.DataFrame({
        "span_days": span.fillna(0).to_numpy(),
        "obfuscated": blurred,
        "id_ns": "file" if p.suffix.lower() != ".csv" else "csv",
        "record_id": (df[ic].astype(str) if ic else (src + ":" + pd.Series(range(len(df))).astype(str))).to_numpy(),
        "source": src,
        "taxon": df[sp].astype(str).to_numpy(),
        "year": year.to_numpy(),
        "x_rd": x, "y_rd": y,
        "geometry_kind": kind,
        "unc_m": np.maximum(unc, extra),
        "unc_given": unc_known,
    })
    out["group"] = out["taxon"].map(target_group)
    unc_text = uc if uc else ("size of the geometry, points default " + str(args.default_unc_m) + " m" if p.suffix.lower() != ".csv"
                              else "none, default " + str(args.default_unc_m) + " m")
    print(f"{p.name}: {len(out)} records, columns used: species={sp}, year={yc or dc}, uncertainty={unc_text}"
          + (f", obfuscation={blur}" if blur else "") + (f", period end={end}" if end else ""))
    return out


def load_units(units_path):
    lines = gpd.read_file(units_path, layer="lines")
    areas = gpd.read_file(units_path, layer="areas")
    units = pd.concat([lines, areas], ignore_index=True)
    return gpd.GeoDataFrame(units, geometry="geometry", crs=RD)


def match(rec, units, max_match_m, min_r, max_unc):
    """Nearest unit within the record's own radius. Radius = its uncertainty, kept between min_r and max_match_m."""
    pts = shapely.points(rec["x_rd"].to_numpy(), rec["y_rd"].to_numpy())
    r = np.clip(rec["unc_m"].to_numpy(), min_r, max_match_m)
    ug = units.geometry.to_numpy()
    ri, uj = units.sindex.query(pts, predicate="dwithin", distance=max_match_m)
    d = shapely.distance(pts[ri], ug[uj])
    keep = d <= r[ri]
    pairs = pd.DataFrame({"ri": ri[keep], "uj": uj[keep], "d": d[keep]})
    best = pairs.sort_values("d").groupby("ri", sort=False).agg(uj=("uj", "first"), dist_m=("d", "first"), n_candidates=("uj", "size"))
    res = pd.DataFrame(index=np.arange(len(rec)))
    res["unit_id"] = None
    res["dist_m"] = np.nan
    res["n_candidates"] = 0
    res.loc[best.index, "unit_id"] = units["unit_id"].to_numpy()[best["uj"].to_numpy()]
    res.loc[best.index, "dist_m"] = best["dist_m"].round(1)
    res.loc[best.index, "n_candidates"] = best["n_candidates"]
    return res


def block_split(units, block_km, test_share, seed, folds):
    bx = np.floor(units["x_rd"].to_numpy() / (block_km * 1000)).astype(int)
    by = np.floor(units["y_rd"].to_numpy() / (block_km * 1000)).astype(int)
    block = [f"{a}_{b}" for a, b in zip(bx, by)]
    h = np.array([zlib.crc32(f"{seed}:{b}".encode()) for b in block], dtype=np.int64)
    test = (h % 1000) < int(round(test_share * 1000))
    fold = np.where(test, -1, (h // 1000) % folds).astype(int)
    return block, np.where(test, "test", "train"), fold


def suggest_seeds(lab, n, block_km, test_share, top=5):
    """Seeds whose test blocks hold about test_share of the positive units of each target and of the negatives.
    Only uses label counts (no spectral data), so it can be done before any modelling."""
    bx = np.floor(lab["x_rd"].to_numpy() / (block_km * 1000)).astype(int)
    by = np.floor(lab["y_rd"].to_numpy() / (block_km * 1000)).astype(int)
    key = pd.Series([f"{a}_{b}" for a, b in zip(bx, by)])
    cols = {f"pos {g}": (lab[f"n_{g}"] > 0).to_numpy() for g in TARGET_GROUPS}
    cols["negatives"] = (lab["label"] == "surveyed_negative").to_numpy()
    per_block = pd.DataFrame({k: v for k, v in cols.items()}).groupby(key.to_numpy()).sum()
    per_block["all"] = pd.Series(1, index=key).groupby(key.to_numpy()).sum()
    blocks = per_block.index.to_numpy()
    totals = per_block.sum()
    rows = []
    for seed in range(1, n + 1):
        h = np.array([zlib.crc32(f"{seed}:{b}".encode()) for b in blocks], dtype=np.int64)
        te = (h % 1000) < int(round(test_share * 1000))
        sh = per_block[te].sum() / totals
        dev = float((sh[list(cols)] - test_share).abs().max())
        rows.append({"seed": seed, "max_dev": round(dev, 3), **{k: round(float(v), 2) for k, v in sh.items()}})
    best = pd.DataFrame(rows).sort_values(["max_dev", "all"], key=lambda c: c if c.name == "max_dev" else (c - test_share).abs()).head(top)
    print(f"\nBest seeds out of {n} (share of units in test; target is {test_share:g} in each column):")
    print(best.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", action="append", default=[], help="CSV or GeoPackage, can be repeated")
    ap.add_argument("--inspect", metavar="FILE", help="show fields, CRS and a few rows of a records file and stop")
    ap.add_argument("--layer", default=None, help="layer name for GeoPackages with more than one")
    ap.add_argument("--units", default=str(HERE / "output_water" / "water_units.gpkg"))
    ap.add_argument("--years", default="2017-2026")
    ap.add_argument("--max-unc-m", type=float, default=30.0, help="records less precise than this are not used")
    ap.add_argument("--default-unc-m", type=float, default=30.0, help="uncertainty for records without one")
    ap.add_argument("--max-match-m", type=float, default=30.0, help="largest distance to a water unit")
    ap.add_argument("--min-match-m", type=float, default=10.0, help="smallest search radius, for very precise records")
    ap.add_argument("--max-span-days", type=float, default=31.0, help="records covering a longer period are not used")
    ap.add_argument("--min-other", type=int, default=1, help="other-plant records needed for surveyed_negative")
    ap.add_argument("--negative-taxa", default=None, help="text file, one scientific name per line, for the negatives")
    ap.add_argument("--block-km", type=float, default=5.0)
    ap.add_argument("--test-share", type=float, default=0.25)
    ap.add_argument("--seed", default="750", help="best of 3000 seeds (see --suggest-seed) for the complete 20-square NDFF set: about 25% of each target and of the negatives in test")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--suggest-seed", type=int, default=0, metavar="N",
                    help="try seeds 1..N on the finished labels, print the best ones for a balanced split, then continue")
    ap.add_argument("--species-col"), ap.add_argument("--year-col"), ap.add_argument("--date-col"), ap.add_argument("--unc-col")
    ap.add_argument("--out", default=str(HERE / "output_labels"))
    args = ap.parse_args()

    if args.inspect:
        inspect(args.inspect, args.layer)
        return
    if not args.records:
        sys.exit("Give at least one --records file (or --inspect FILE).")
    a, _, b = args.years.partition("-")
    y0, y1 = int(a), int(b or a)

    units_path = Path(args.units)
    if not units_path.exists():
        sys.exit(f"Water units not found: {units_path}. Run water_network.py first or give --units.")
    units = load_units(units_path)
    print(f"Water units: {len(units)} ({(units['kind'] == 'line').sum()} lines, {(units['kind'] == 'area').sum()} areas)")

    rec = pd.concat([load_records(p, args) for p in args.records], ignore_index=True)
    funnel = [("records read", len(rec))]
    # the same observation can sit in two exports (squares exported twice, overlapping downloads)
    before = len(rec)
    rec = rec.drop_duplicates(["id_ns", "record_id"]).reset_index(drop=True)
    funnel.append(("after removing repeated record ids", len(rec)))

    rec["status"] = "to_match"
    rec.loc[~rec["year"].between(y0, y1), "status"] = "outside_years"
    funnel.append((f"in years {y0}-{y1}", int((rec["status"] == "to_match").sum())))
    rec.loc[(rec["status"] == "to_match") & rec["obfuscated"], "status"] = "obfuscated"
    funnel.append(("not obfuscated", int((rec["status"] == "to_match").sum())))
    rec.loc[(rec["status"] == "to_match") & (rec["span_days"] > args.max_span_days), "status"] = "period_too_long"
    funnel.append((f"period <= {args.max_span_days:g} days", int((rec["status"] == "to_match").sum())))
    rec.loc[(rec["status"] == "to_match") & (rec["unc_m"] > args.max_unc_m), "status"] = "too_uncertain"
    funnel.append((f"position uncertainty <= {args.max_unc_m:g} m", int((rec["status"] == "to_match").sum())))

    if args.negative_taxa:
        keep_names = {ln.strip().lower() for ln in Path(args.negative_taxa).read_text().splitlines() if ln.strip()}
        other_ok = rec["taxon"].str.lower().str.split().str[:2].str.join(" ").isin(keep_names)
    else:
        other_ok = pd.Series(True, index=rec.index)
    rec["use_as_other"] = rec["group"].isna() & other_ok
    skip = (rec["status"] == "to_match") & rec["group"].isna() & ~other_ok
    rec.loc[skip, "status"] = "other_taxon_not_in_negative_list"

    todo = rec[rec["status"] == "to_match"].reset_index()
    res = match(todo, units, args.max_match_m, args.min_match_m, args.max_unc_m)
    todo = pd.concat([todo, res], axis=1)
    matched = todo["unit_id"].notna()
    rec["unit_id"], rec["dist_m"], rec["n_candidates"] = None, np.nan, 0
    rec.loc[todo["index"], ["unit_id", "dist_m", "n_candidates"]] = todo[["unit_id", "dist_m", "n_candidates"]].to_numpy()
    rec.loc[todo.loc[matched, "index"], "status"] = "matched"
    rec.loc[todo.loc[~matched, "index"], "status"] = "no_unit_within_reach"
    funnel.append(("matched to a water unit", int((rec["status"] == "matched").sum())))
    funnel.append(("  of which target species", int(((rec["status"] == "matched") & rec["group"].notna()).sum())))
    funnel.append(("  of which other plants", int(((rec["status"] == "matched") & rec["group"].isna()).sum())))

    m = rec[rec["status"] == "matched"]
    tgt = m[m["group"].notna()]
    per = tgt.pivot_table(index="unit_id", columns="group", values="record_id", aggfunc="size", fill_value=0)
    for g in TARGET_GROUPS:
        if g not in per.columns:
            per[g] = 0
    per = per[TARGET_GROUPS].add_prefix("n_")
    per["first_year"] = tgt.groupby("unit_id")["year"].min()
    per["last_year"] = tgt.groupby("unit_id")["year"].max()
    per["n_ambiguous"] = tgt.assign(a=tgt["n_candidates"] > 1).groupby("unit_id")["a"].sum()
    other = m[m["use_as_other"]].groupby("unit_id").size().rename("n_other_records")

    lab = units[["unit_id", "kind", "board", "typewater", "breedteklasse", "width_mid_m", "length_m", "area_m2",
                 "x_rd", "y_rd", "lon", "lat"]].copy()
    lab = lab.merge(per, left_on="unit_id", right_index=True, how="left").merge(other, left_on="unit_id", right_index=True, how="left")
    cnt_cols = [f"n_{g}" for g in TARGET_GROUPS]
    lab[cnt_cols + ["n_other_records", "n_ambiguous"]] = lab[cnt_cols + ["n_other_records", "n_ambiguous"]].fillna(0).astype(int)
    lab["n_target_records"] = lab[cnt_cols].sum(axis=1)
    lab["label"] = np.where(lab["n_target_records"] > 0, "positive",
                            np.where(lab["n_other_records"] >= args.min_other, "surveyed_negative", "unlabelled"))
    block, split, fold = block_split(lab, args.block_km, args.test_share, args.seed, args.folds)
    lab["block_id"], lab["split"], lab["cv_fold"] = block, split, fold

    if args.suggest_seed:
        suggest_seeds(lab, args.suggest_seed, args.block_km, args.test_share)

    yp = tgt.groupby(["unit_id", "year", "group"]).size().rename("n_records").reset_index()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec.drop(columns=["use_as_other"]).to_csv(out / "label_records.csv", index=False)
    lab.to_csv(out / "unit_labels.csv", index=False)
    yp.to_csv(out / "unit_year_positives.csv", index=False)

    rows = [{"item": k, "value": v} for k, v in funnel]
    print("\nRecords:")
    for k, v in funnel:
        print(f"  {k:40s} {v:>9d}")
    print("  status counts:", rec["status"].value_counts().to_dict())
    print("\nUnits per label and split:")
    tab = lab.pivot_table(index="label", columns="split", values="unit_id", aggfunc="size", fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(tab.to_string())
    for lbl in ("positive", "surveyed_negative"):
        for sp in ("train", "test"):
            rows.append({"item": f"units {lbl} {sp}", "value": int(tab.loc[lbl, sp]) if lbl in tab.index and sp in tab.columns else 0})
    print("\nPositive units per target and split:")
    pos = lab[lab["label"] == "positive"]
    pt = pd.DataFrame({g: pos.groupby("split")[f"n_{g}"].apply(lambda s: int((s > 0).sum())) for g in TARGET_GROUPS}).reindex(["train", "test"]).fillna(0).astype(int)
    print(pt.to_string())
    for sp in pt.index:
        for g in TARGET_GROUPS:
            rows.append({"item": f"positive units {g} {sp}", "value": int(pt.loc[sp, g])})
    by_width = pos.assign(w=pos["breedteklasse"].fillna(pos["kind"])).groupby("w").size()
    print("\nPositive units by width class / kind:", by_width.to_dict())
    amb = int((pos["n_ambiguous"] > 0).sum())
    print(f"Positive units where a record had more than one candidate unit: {amb} of {len(pos)}")
    nb = lab["block_id"].nunique()
    print(f"Blocks: {nb} of {args.block_km:g} km, test blocks: {lab.loc[lab['split'] == 'test', 'block_id'].nunique()}")
    pd.DataFrame(rows).to_csv(out / "label_summary.csv", index=False)
    print(f"\nWrote label_records.csv, unit_labels.csv, unit_year_positives.csv, label_summary.csv in {out}")


if __name__ == "__main__":
    main()
