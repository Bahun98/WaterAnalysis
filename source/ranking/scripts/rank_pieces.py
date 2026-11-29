"""Ranked list of water pieces for manual checking.

Model: the SQ3 random forest on the monthly Sentinel-2 series plus the structure of the piece (fixed setting, no tuning), trained on
all NDFF positives against the background sample (label variant A of SQ4, which no other variant beat).

Two uses:
  python scripts/rank_pieces.py
      Ranks the 6,511 pieces that have monthly satellite data (the NDFF positives, the surveyed negatives and the background sample).
      Every piece is scored by a model that never saw its 5 km block (5 block folds), so the scores are out-of-block. Writes out/.
  python scripts/rank_pieces.py --new-features NEW_month_features.csv
      Ranks other pieces (for example the rest of the water network once its monthly values are fetched). NEW_month_features.csv has the
      same columns as sq3/out/features/month_features.csv (id plus 119 columns). The model is trained on all 6,511 pieces and the
      scores are put in the effort bands of the list above (out/band_cutoffs.csv). Writes out/ranked_new_pieces.csv.

Needs the SQ3 and SQ4 folders next to this one, and water_units.csv of the data preparation (--water)."""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE.parent / "sq4" / "scripts"))
import sq4_common as C  # noqa: E402  (also puts sq3/scripts on the path)
from sq3_common import EFFORT_POINTS, WCLASS_BINS, WCLASS_LABELS, area_to_check, size_class, size_m, structure  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--water", default=None, help="water_units.csv of the data preparation (default: sq1/out/water or preprocessing/output_water)")
ap.add_argument("--new-features", default=None, help="month_features-format table of pieces to rank with the final model")
ap.add_argument("--no-map", action="store_true")
args = ap.parse_args()

OUT = BASE / "out"
OUT.mkdir(exist_ok=True)
water_candidates = [args.water] if args.water else [BASE.parent / "sq1" / "out" / "water" / "water_units.csv",
                                                    BASE.parent / "preprocessing" / "output_water" / "water_units.csv"]
water_path = next((Path(p) for p in water_candidates if p and Path(p).exists()), None)
if water_path is None:
    sys.exit("water_units.csv not found. Give it with --water (it is made by water_network.py of the data preparation).")
water = pd.read_csv(water_path)

units, pop, X, ALL_BLOCKS = C.units, C.pop, C.X, C.ALL_BLOCKS
A = C.VARIANTS["A"]
BANDS = [0.05, 0.10, 0.20, 0.30]
BAND_NAMES = ["0-5 %", "5-10 %", "10-20 %", "20-30 %"]
REST = "30-100 %"


def band_of(cum_before):
    """Band of a piece from the share of the (weighted) network effort that lies above it in the ranking."""
    out = np.full(len(cum_before), REST, dtype=object)
    for b, name in reversed(list(zip(BANDS, BAND_NAMES))):
        out[cum_before < b] = name
    return out


def final_model():
    idx, y, w = C.make_rows(np.ones(len(units), bool), ALL_BLOCKS, A)
    return C.RandomForest(**C.RF).fit(X[idx], y, w)


# block-held-out scores for the pieces with monthly data
blk = units["block_id"].to_numpy()
fold_of_block = C.balanced_folds(units, ALL_BLOCKS, 5)
oof = np.full(len(units), np.nan)
for k in range(5):
    hb = [b for b in ALL_BLOCKS if fold_of_block[b] == k]
    hm = np.isin(blk, hb)
    idx, y, w = C.make_rows(~hm, [b for b in ALL_BLOCKS if b not in set(hb)], A)
    oof[hm] = C.RandomForest(**C.RF).fit(X[idx], y, w).predict(X[np.flatnonzero(hm)])
    print(f"fold {k}: {int(hm.sum())} pieces scored, {len(hb)} blocks held out", flush=True)

# background pieces stand for the unlabelled pieces of their width class; labelled pieces stand for themselves
wt = np.ones(len(units))
bg = units["source"] == "background"
wt[bg.to_numpy()] = C.background_weights(units, pop, ALL_BLOCKS).reindex(units.index[bg]).to_numpy()
effort = units["effort_m"].to_numpy(float)

df = units[["id", "kind", "source", "y", "block_id", "size_m", "size_class", "wc", "effort_m"]].copy()
df["score"] = oof
df["weight"] = wt
df = df.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
df["rank"] = np.arange(1, len(df) + 1)
tot = (df["effort_m"] * df["weight"]).sum()
cum_after = (df["effort_m"] * df["weight"]).cumsum() / tot
df["cum_effort_pct"] = (cum_after * 100).round(2)
df["network_band"] = band_of((cum_after - df["effort_m"] * df["weight"] / tot).to_numpy())
# same again within each kind (ditches and areas separately)
df["rank_within_kind"] = df.groupby("kind").cumcount() + 1
ek = df["effort_m"] * df["weight"]
cb = ek.groupby(df["kind"]).cumsum() - ek
df["band_within_kind"] = band_of((cb / ek.groupby(df["kind"]).transform("sum")).to_numpy())

# lowest score inside each band, used to band pieces scored later
cut = []
for i, (b, name) in enumerate(zip(BANDS, BAND_NAMES)):
    inb = df[df["network_band"].isin(BAND_NAMES[:i + 1])]
    cut.append({"band": name, "first_pct_of_effort": f"top {int(b * 100)} %", "min_score": float(inb["score"].min()), "pieces_in_list": len(inb),
                "network_pieces_represented": round(float(inb["weight"].sum())), "network_effort_share_pct": float(b * 100)})
cut = pd.DataFrame(cut)
cut.to_csv(OUT / "band_cutoffs.csv", index=False)

# share of recorded positives found by this ranking
order = np.argsort(-oof, kind="stable")
found = area_to_check(oof, units["y"].to_numpy(), effort, wt, np.array([0.05, 0.10, 0.20, 0.30]))
print("share of recorded positives found at 5, 10, 20, 30 % of the network effort:", np.round(found, 3).tolist(), "(random order: 0.05 0.10 0.20 0.30)")
sv = units[units["source"].isin(["positive", "surveyed_negative"])].index.to_numpy()
from sq3_common import weighted_auc  # noqa: E402
# positives against surveyed negatives of the same block and size class
auc_surveyed = weighted_auc(oof[sv], units["y"].to_numpy()[sv], np.ones(len(sv)), (units["block_id"] + "|" + units["size_class"]).to_numpy()[sv])
print(f"AUC, positives against surveyed negatives: {auc_surveyed:.3f}")

# attach water attributes and write the list
w = water.rename(columns={"unit_id": "id"})[["id", "board", "typewater", "hoofdafwatering", "length_m", "area_m2", "x_rd", "y_rd", "lon", "lat", "pdok_id"]]
df = df.merge(w, on="id", how="left")
df["kind_label"] = df["kind"].map({"line": "line (ditch or stream)", "area": "area (pond, lake or wide water)"})
df["board"] = df["board"].str.replace("waterschap ", "", regex=False).str.title()
df["ndff_status"] = df["source"].map({"positive": "NDFF record of a target plant", "surveyed_negative": "NDFF surveyed, no target plant",
                                      "background": "no NDFF record (random sample)"})
df["main_drainage"] = df["hoofdafwatering"].map({"ja": "yes", "nee": "no"})
cols = ["rank", "id", "score", "network_band", "cum_effort_pct", "rank_within_kind", "band_within_kind", "kind_label", "typewater", "board",
        "wc", "size_m", "length_m", "area_m2", "effort_m", "main_drainage", "block_id", "weight", "ndff_status", "lon", "lat", "x_rd", "y_rd", "pdok_id"]
out = df[cols].rename(columns={"id": "piece_id", "typewater": "water_type", "wc": "width_class", "size_m": "size_m", "weight": "pieces_represented"})
out["score"] = out["score"].round(4)
out["size_m"] = out["size_m"].round(1)
out["effort_m"] = out["effort_m"].round(0)
out["pieces_represented"] = out["pieces_represented"].round(1)
out.to_csv(OUT / "ranked_list.csv", index=False)

counts = out.groupby("network_band").size().reindex(BAND_NAMES + [REST])
print(counts.to_string())
rep = [
    f"Pieces ranked: {len(out)} ({(out['ndff_status'] == 'NDFF record of a target plant').sum()} with an NDFF record of a target plant, "
    f"{(out['ndff_status'] == 'NDFF surveyed, no target plant').sum()} surveyed without one, {(out['ndff_status'] == 'no NDFF record (random sample)').sum()} random sample)",
    f"Represented network: {int(wt.sum())} pieces, {tot / 1000:.0f} km of effort",
    "Share of recorded positives found at 5, 10, 20, 30 % effort: " + ", ".join(f"{x:.3f}" for x in found),
    f"AUC positives against surveyed negatives: {auc_surveyed:.3f}",
    "Pieces per band:\n" + counts.to_string(),
    "Band cut-offs:\n" + cut.to_string(index=False),
]
(OUT / "ranking_report.txt").write_text("\n\n".join(rep) + "\n", encoding="utf-8")

# rank other pieces when a monthly table is given
if args.new_features:
    nf = pd.read_csv(args.new_features)
    cols_m = list(C.month.columns)
    miss = [c for c in cols_m if c not in nf.columns]
    if miss:
        sys.exit(f"{len(miss)} monthly columns are missing in {args.new_features} (first: {miss[0]}).")
    nu = water[water["unit_id"].isin(nf["id"])].rename(columns={"unit_id": "id"}).copy()
    nu = nu.merge(nf[["id"] + cols_m], on="id")
    nu["size_m"] = size_m(nu["kind"], nu["width_mid_m"], nu["area_m2"])
    nu["effort_m"] = np.where(nu["kind"] == "area", 4 * np.sqrt(nu["area_m2"]), nu["length_m"])
    Xn = np.column_stack([structure(nu), nu[cols_m].to_numpy(float)])
    nu["score"] = final_model().predict(Xn)
    # a piece is in a band when its score reaches that band's cut-off
    band = np.full(len(nu), REST, dtype=object)
    for _, r in cut.iloc[::-1].iterrows():
        band[nu["score"].to_numpy() >= r["min_score"]] = r["band"]
    nu["network_band"] = band
    nu = nu.sort_values("score", ascending=False)
    nu.insert(0, "rank", np.arange(1, len(nu) + 1))
    nu[["rank", "id", "score", "network_band", "kind", "typewater", "board", "size_m", "effort_m", "x_rd", "y_rd", "lon", "lat", "pdok_id"]].to_csv(
        OUT / "ranked_new_pieces.csv", index=False)
    print(f"ranked {len(nu)} new pieces -> out/ranked_new_pieces.csv")

# workbook and map
if not args.no_map:
    sys.path.insert(0, str(HERE))
    from rank_outputs import write_map, write_workbook  # noqa: E402
    write_workbook(out, cut, found, auc_surveyed, OUT / "ranked_list.xlsx")
    write_map(out, water, OUT / "ranking_map.png")
print("done")
