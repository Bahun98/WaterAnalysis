"""SQ3 Lab (model validation): every method is tuned on the training blocks and scored on the held-out blocks, with the same
held-out blocks, the same training rows and the same class weights for every method.

Two ways to hold blocks out (both are run; the benchmark reports both)
  fixed   the fixed spatial split of the data preparation: 120 training blocks, 38 test blocks (7 of them hold positives, 226 positives).
          Everything is tuned on the training blocks; the test blocks are scored once.
  lobo    nested leave-one-block-out over the 18 blocks that hold at least 5 positive and 5 surveyed-negative pieces (1,003 of the
          1,021 positives). Each block is held out once; everything (feature choice of the threshold baselines, the SQ2 hand-off
          set, the hyper-parameters) is redone without it. The 18 blocks are neighbouring squares, so this is a second look at the
          same region, not a test in a new one (see the SQ2 report).

Methods (keys used in all later tables)
  T1   threshold, single image    the best single band/index of SQ2 at its best single date (SQ2 hand-off: B12 on 1 June; median over the
                                  years). The baseline the other models have to beat. Only the cut-off is fitted on the training blocks.
                                  In lobo SQ2 named this band with all 18 blocks in view, which is generous to the baseline.
  T1s  the same, one random year  one real image per piece (average over 20 random year draws): "single image" taken literally
  T1r  threshold, single image, band re-picked per fold   the same rule, but the band and date are searched again on the training
                                  blocks of every fold (3 dates x 17 bands/indices), so no information from the held-out block is used
  T2   threshold, season composite  best single band/index and window (month, early, summer, late, season): the same one-band rule,
                                  but with all images of the season, to separate the value of time from the value of the model
  S0   logistic, structure only   knows only whether the piece is a line or an area and how large it is
  S1   logistic, structure + the baseline's band   the threshold baseline made size-aware (same single image and band as T1)
  L1   logistic, SQ2 hand-off set  the features SQ2 selected (redone per fold in lobo), plus structure
  RF_m, GB_m, NN_m   Random Forest, gradient boosting and a temporal CNN on the monthly time series (7 x 17) plus structure
  RF_p, GB_p         Random Forest and gradient boosting on the 102 SQ2 summary features plus structure

Tuning: small grids (sq3_models.GRIDS), chosen by the AUC (same block, same size class) of out-of-fold predictions over INNER_FOLDS
inner folds that split the training blocks (never single pieces).

Training mode: background (primary: positives against the width-matched background sample, weighted to the unlabelled population,
as in the first ranking scripts) or surveyed (positives against surveyed negatives; robustness check).

Reads  out/features/*.csv (sq3_features.py), sq2/out/lab/lab_lobo_chosen_per_fold.csv and sq2_selected_features.csv
Writes out/lab/pred_<scheme>_<mode>.csv (a score per piece and method), tuning_<scheme>_<mode>.csv, baseline_choice_<scheme>.csv
"""
import argparse
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sq3_common import (ANCHORS, BASE, FEATURES, MIN_NEG, MIN_POS, MONTHS, POOL_WINDOWS, SEED, balanced_folds, find, structure,
                        training_rows, weighted_auc)
from sq3_models import FACTORY, GRIDS

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--scheme", default="both", choices=["fixed", "lobo", "both"])
ap.add_argument("--mode", default="background", choices=["background", "surveyed", "both"])
ap.add_argument("--inner-folds", type=int, default=3)
ap.add_argument("--jobs", type=int, default=2)
ap.add_argument("--final-seeds", type=int, default=3, help="networks averaged in the final temporal CNN")
ap.add_argument("--quick", action="store_true", help="timing test: two held-out blocks, first grid entry only")
ap.add_argument("--only", default="", help="comma-separated method keys to run (default all)")
args = ap.parse_args()

FEAT = BASE / "out" / "features"
OUT = BASE / "out" / "lab"
OUT.mkdir(parents=True, exist_ok=True)

units = pd.read_csv(FEAT / "units.csv")
pop = pd.read_csv(FEAT / "pop_unlabelled.csv")
ids = units["id"].to_numpy()
month = pd.read_csv(FEAT / "month_features.csv").set_index("id").loc[ids]
pool = pd.read_csv(FEAT / "pool_features.csv").set_index("id").loc[ids]
single = pd.read_csv(FEAT / "single_image.csv").set_index("id").loc[ids]
STRUCT = structure(units.assign(size_m=units["size_m"]))
X_month = np.column_stack([STRUCT, month.to_numpy(float)])      # structure, then month by month (7 x 17)
X_pool = np.column_stack([STRUCT, pool.to_numpy(float)])
X_struct = STRUCT
assert list(month.columns[:17]) == [f"{f}_m04" for f in FEATURES], "month columns must be month-major"
# every window a threshold may use: 7 months + early/summer/late/season
windows = pd.concat([month.rename(columns=lambda c: f"{c.split('_')[0]}|{c.split('_')[1]}"),
                     pool[[f"{f}|{w}" for f in FEATURES for w in POOL_WINDOWS]]], axis=1)
labelled = units["source"].isin(["positive", "surveyed_negative"]).to_numpy()
stratum_code = pd.factorize(units["stratum"])[0]
block_stratum = pd.factorize(units["block_id"] + "|" + units["stratum"])[0]
pool_col = {c: i for i, c in enumerate(pool.columns)}

# ---- per-year single images, for the one-random-year version of the single-image baseline
sq_year = pd.read_csv(find("out/spectra/unit_year_single_image.csv"))
YEARS = sorted(sq_year["year"].unique())
index_of = {u: i for i, u in enumerate(ids)}
sq_year["i"] = sq_year["id"].map(index_of)
YEAR_VALS = {}
for a in ANCHORS:
    g = sq_year[sq_year["anchor"] == a]
    for f in FEATURES:
        v = np.full((len(ids), len(YEARS)), np.nan)
        v[g["i"].to_numpy(), g["year"].map({y: k for k, y in enumerate(YEARS)}).to_numpy()] = g[f].to_numpy()
        YEAR_VALS[(f, a)] = v
N_DRAWS_STRICT = 20
rng_y = np.random.default_rng(SEED)
YEAR_PICK = {}
for a in ANCHORS:
    ok = ~np.isnan(YEAR_VALS[("B12", a)])
    YEAR_PICK[a] = np.array([[rng_y.choice(np.flatnonzero(r)) if r.any() else 0 for r in ok] for _ in range(N_DRAWS_STRICT)])

# ---- the SQ2 hand-off (feature set chosen in SQ2)
chosen_fixed = [r["value"] for _, r in pd.read_csv(find("out/lab/sq2_selected_features.csv")).iterrows() if str(r["item"]).startswith("chosen_feature_")]
chosen_lobo = {r["held_out_block"]: [c.strip() for c in str(r["chosen"]).split(",") if c.strip() and c.strip() != "nan"]
               for _, r in pd.read_csv(find("out/lab/lab_lobo_chosen_per_fold.csv")).iterrows()}

_sel = pd.read_csv(find("out/lab/sq2_selected_features.csv")).set_index("item")
BASE_COL = _sel.loc["best_single_image_feature", "value"]                       # e.g. B12|jun01
BASE_SIGN = -1.0 if "lower" in str(_sel.loc["best_single_image_feature", "detail"]).split(";")[0] else 1.0
assert BASE_COL in single.columns, BASE_COL

METHODS = {"S0": ("logistic", "struct"), "S1": ("logistic", "s1"), "L1": ("logistic", "l1"), "RF_m": ("rf", "month"), "GB_m": ("gb", "month"), "NN_m": ("tempcnn", "month"),
           "RF_p": ("rf", "pool"), "GB_p": ("gb", "pool")}
if args.only:
    METHODS = {k: v for k, v in METHODS.items() if k in args.only.split(",")}


def design(rep, chosen, extra=None):
    if rep == "struct":
        return X_struct
    if rep == "s1":
        return np.column_stack([STRUCT, extra])
    if rep == "month":
        return X_month
    if rep == "pool":
        return X_pool
    cols = [pool_col[c] for c in chosen]
    return np.column_stack([STRUCT, pool.to_numpy(float)[:, cols]]) if cols else X_struct


def threshold_score(cands, c, sign, train_blocks):
    """Score of the one-column threshold rule on column c: sign * value, gaps filled with the training median, plus the train AUC
    (size-matched, labelled pieces of the training blocks) and the Youden cut-off on the score."""
    tr = np.flatnonzero(units["block_id"].isin(train_blocks).to_numpy() & labelled)
    y = units["y"].to_numpy()[tr]
    x = cands[c].to_numpy()[tr]
    ok = np.isfinite(x)
    a = weighted_auc(x[ok], y[ok], np.ones(ok.sum()), stratum_code[tr][ok])
    s = sign * cands[c].to_numpy()
    s = np.where(np.isfinite(s), s, np.nanmedian(s[tr]))
    order = np.argsort(-s[tr])
    tp, fp = np.cumsum(y[order]), np.cumsum(1 - y[order])
    j = tp / y.sum() - fp / (1 - y).sum()
    cut = float(s[tr][order][int(np.argmax(j))])
    return c, sign, a if sign > 0 else 1 - a, s, cut


def pick_threshold_feature(cands, train_blocks):
    """Best single column of `cands` (DataFrame aligned with units): the largest |AUC - 0.5|, size-matched, on the labelled pieces of the
    training blocks. Returns column, sign (+1 when positives have the higher value), train AUC (oriented), the score vector and the
    Youden cut-off on the score."""
    tr = np.flatnonzero(units["block_id"].isin(train_blocks).to_numpy() & labelled)
    y = units["y"].to_numpy()[tr]
    best = None
    for c in cands.columns:
        x = cands[c].to_numpy()[tr]
        ok = np.isfinite(x)
        a = weighted_auc(x[ok], y[ok], np.ones(ok.sum()), stratum_code[tr][ok])
        if np.isfinite(a) and (best is None or abs(a - 0.5) > abs(best[1] - 0.5)):
            best = (c, a)
    c, a = best
    return threshold_score(cands, c, 1.0 if a >= 0.5 else -1.0, train_blocks)


def inner_auc(kind, params, rep, chosen, train_blocks, mode, inner_k, extra=None):
    """Out-of-fold AUC (same block, same size class) of one setting over inner folds that split the training blocks."""
    fold_of = balanced_folds(units, list(train_blocks), inner_k)
    X = design(rep, chosen, extra)
    oof = np.full(len(units), np.nan)
    for j in range(inner_k):
        in_blocks = [b for b in train_blocks if fold_of[b] != j]
        va = np.flatnonzero(units["block_id"].map(fold_of).eq(j).to_numpy() & labelled & units["block_id"].isin(train_blocks).to_numpy())
        if len(va) == 0 or units["y"].to_numpy()[va].sum() == 0:
            continue
        idx, y, w = training_rows(units, pop, in_blocks, mode)
        if y.sum() == 0:
            continue
        oof[va] = FACTORY[kind](**params).fit(X[idx], y, w).predict(X[va])
    ok = np.isfinite(oof) & labelled
    return weighted_auc(oof[ok], units["y"].to_numpy()[ok], np.ones(ok.sum()), block_stratum[ok])


def run_fold(label, held, train_blocks, mode, scheme):
    t0 = time.time()
    held_idx = np.flatnonzero(units["block_id"].isin(held).to_numpy())
    out = {"id": ids[held_idx], "fold": label}
    tuning, choice = [], []
    # ---- threshold baselines (no hyper-parameters; the feature, direction and cut-off are chosen on the training blocks)
    c, sign, a, s, cut = threshold_score(single, BASE_COL, BASE_SIGN, train_blocks)
    out["T1"] = s[held_idx]
    extra = single[c].to_numpy()                       # the baseline's own band, handed to the logistic model S1
    choice.append({"fold": label, "method": "T1", "choice": c, "direction": "positives higher" if sign > 0 else "positives lower", "train_auc": a, "cutoff": cut})
    f_, an_ = c.split("|")
    strict = np.array([sign * YEAR_VALS[(f_, an_)][np.arange(len(ids)), YEAR_PICK[an_][k]] for k in range(N_DRAWS_STRICT)])
    med = np.nanmedian(s[np.flatnonzero(units["block_id"].isin(train_blocks).to_numpy() & labelled)])
    for k in range(N_DRAWS_STRICT):
        out[f"T1s_{k:02d}"] = np.where(np.isfinite(strict[k]), strict[k], med)[held_idx]
    cr, signr, ar, sr, cutr = pick_threshold_feature(single, train_blocks)
    out["T1r"] = sr[held_idx]
    choice.append({"fold": label, "method": "T1r", "choice": cr, "direction": "positives higher" if signr > 0 else "positives lower", "train_auc": ar, "cutoff": cutr})
    c, sign, a, s, cut = pick_threshold_feature(windows, train_blocks)
    out["T2"] = s[held_idx]
    choice.append({"fold": label, "method": "T2", "choice": c, "direction": "positives higher" if sign > 0 else "positives lower", "train_auc": a, "cutoff": cut})
    # ---- trained models
    chosen = chosen_fixed if scheme == "fixed" else chosen_lobo[label]
    for key, (kind, rep) in METHODS.items():
        grid = GRIDS[kind][:1] if args.quick else GRIDS[kind]
        if rep == "struct":
            grid = [dict(C=1.0)]
        X = design(rep, chosen, extra)
        scores = []
        for params in grid:
            scores.append(inner_auc(kind, params, rep, chosen, train_blocks, mode, args.inner_folds, extra) if len(grid) > 1 else np.nan)
        best = int(np.nanargmax(scores)) if len(grid) > 1 else 0
        for params, sc in zip(grid, scores):
            tuning.append({"fold": label, "method": key, "setting": json.dumps(params), "inner_auc": sc, "chosen": params is grid[best]})
        params = dict(grid[best])
        if kind == "tempcnn":
            params["n_seeds"] = args.final_seeds
        idx, y, w = training_rows(units, pop, train_blocks, mode)
        out[key] = FACTORY[kind](**params).fit(X[idx], y, w).predict(X[held_idx])
    print(f"  [{scheme}/{mode}] held out {label}: {len(held_idx)} pieces, {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(out), pd.DataFrame(tuning), pd.DataFrame(choice)


def folds_for(scheme):
    all_blocks = sorted(units["block_id"].unique())
    if scheme == "fixed":
        held = sorted(units.loc[units["split"] == "test", "block_id"].unique())
        return [("test", held, [b for b in all_blocks if b not in set(held)])]
    lab = units[labelled]
    per = lab.groupby("block_id").agg(n_pos=("y", "sum"), n=("y", "size"))
    per["n_neg"] = per["n"] - per["n_pos"]
    outer = per[(per["n_pos"] >= MIN_POS) & (per["n_neg"] >= MIN_NEG)].index.tolist()
    if args.quick:
        outer = outer[:2]
    return [(b, [b], [x for x in all_blocks if x != b]) for b in outer]


for mode in (["background", "surveyed"] if args.mode == "both" else [args.mode]):
    for scheme in (["fixed", "lobo"] if args.scheme == "both" else [args.scheme]):
        t0 = time.time()
        folds = folds_for(scheme)
        print(f"{scheme} / {mode}: {len(folds)} fold(s)", flush=True)
        res = Parallel(n_jobs=args.jobs)(delayed(run_fold)(lb, h, tr, mode, scheme) for lb, h, tr in folds)
        suffix = "_quick" if args.quick else ""
        pd.concat([r[0] for r in res]).to_csv(OUT / f"pred_{scheme}_{mode}{suffix}.csv", index=False)
        pd.concat([r[1] for r in res]).to_csv(OUT / f"tuning_{scheme}_{mode}{suffix}.csv", index=False)
        pd.concat([r[2] for r in res]).to_csv(OUT / f"baseline_choice_{scheme}_{mode}{suffix}.csv", index=False)
        print(f"{scheme} / {mode} done in {time.time() - t0:.0f} s", flush=True)
