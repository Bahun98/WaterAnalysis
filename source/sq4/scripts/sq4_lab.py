"""SQ4 Lab (model validation): how the way the NDFF records are turned into training and validation data changes the ranking.

One model, the SQ3 random forest on the monthly series plus structure (fixed setting, no tuning), is trained with six label variants
(sq4_common.VARIANTS) and scored on the same held-out pieces with the same labels, in the two ways of SQ3:
  fixed  the 38 test blocks of the data preparation
  lobo   leave-one-block-out over the 18 blocks with at least 5 positive and 5 surveyed-negative pieces
and the validation itself is varied in a separate experiment (scheme vs_*):
  vs_random        5 folds of random pieces (the leaky way: neighbours of a test piece sit in training)
  vs_block         5 folds of whole 5 km blocks
  vs_buffer        5 folds of whole blocks, and the blocks next to the test blocks are left out of training

Writes out/lab/pred_labels<tag>.csv  (id, scheme, variant, fold, score)   and   out/lab/variant_composition<tag>.csv
Run:  python scripts/sq4_lab.py [--jobs 2] [--schemes fixed,lobo,vs]
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sq4_common import (ALL_BLOCKS, MIN_NEG, MIN_POS, OUT, RF, SEED, VARIANTS, X, RandomForest, adjacent, balanced_folds, make_rows,
                        units)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=2)
ap.add_argument("--schemes", default="fixed,lobo,vs")
ap.add_argument("--variants", default=",".join(VARIANTS), help="subset of label variants, e.g. G")
ap.add_argument("--tag", default="", help="suffix of the output file, e.g. _G")
args = ap.parse_args()
VSEL = [v for v in args.variants.split(",") if v in VARIANTS]
LAB = OUT / "lab"
LAB.mkdir(parents=True, exist_ok=True)
blk = units["block_id"].to_numpy()


def fit_predict(train_mask, weight_blocks, held_mask, v):
    idx, y, w = make_rows(train_mask, weight_blocks, v)
    m = RandomForest(**RF).fit(X[idx], y, w)
    return m.predict(X[np.flatnonzero(held_mask)])


def task(scheme, vk, fold, train_mask, weight_blocks, held_mask):
    t0 = time.time()
    s = fit_predict(train_mask, weight_blocks, held_mask, VARIANTS[vk])
    print(f"  [{scheme}] variant {vk} fold {fold}: {int(held_mask.sum())} pieces, {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame({"id": units["id"].to_numpy()[held_mask], "scheme": scheme, "variant": vk, "fold": fold, "score": s})


jobs = []
schemes = args.schemes.split(",")
if "fixed" in schemes:
    held = sorted(units.loc[units["split"] == "test", "block_id"].unique())
    hm = np.isin(blk, held)
    for vk in VSEL:
        jobs.append(("fixed", vk, "test", ~hm, [b for b in ALL_BLOCKS if b not in set(held)], hm))
if "lobo" in schemes:
    lab = units[units["source"].isin(["positive", "surveyed_negative"])]
    per = lab.groupby("block_id").agg(n_pos=("y", "sum"), n=("y", "size"))
    outer = per[(per["n_pos"] >= MIN_POS) & (per["n"] - per["n_pos"] >= MIN_NEG)].index.tolist()
    for b in outer:
        hm = blk == b
        for vk in VSEL:
            jobs.append(("lobo", vk, b, ~hm, [x for x in ALL_BLOCKS if x != b], hm))
if "vs" in schemes:
    fold_of_block = balanced_folds(units, ALL_BLOCKS, 5)
    rng = np.random.default_rng(SEED)
    rand_fold = rng.permutation(np.arange(len(units)) % 5)
    for k in range(5):
        hb = [b for b in ALL_BLOCKS if fold_of_block[b] == k]
        hm_block = np.isin(blk, hb)
        jobs.append(("vs_block", "A", k, ~hm_block, [b for b in ALL_BLOCKS if b not in set(hb)], hm_block))
        buf = adjacent(hb)
        jobs.append(("vs_buffer", "A", k, ~hm_block & ~np.isin(blk, list(buf)), [b for b in ALL_BLOCKS if b not in set(hb) | buf], hm_block))
        hm_r = rand_fold == k
        jobs.append(("vs_random", "A", k, ~hm_r, ALL_BLOCKS, hm_r))
print(f"{len(jobs)} model fits on {args.jobs} cores", flush=True)
t0 = time.time()
res = Parallel(n_jobs=args.jobs)(delayed(task)(*j) for j in jobs)
pd.concat(res).to_csv(LAB / f"pred_labels{args.tag}.csv", index=False)

# how many training rows each variant uses on the fixed split
held = sorted(units.loc[units["split"] == "test", "block_id"].unique())
tm = ~np.isin(blk, held)
rows = []
for vk, v in VARIANTS.items():
    if vk not in VSEL:
        continue
    idx, y, w = make_rows(tm, [b for b in ALL_BLOCKS if b not in set(held)], v)
    rows.append({"variant": vk, "name": v["name"], "train_positives": int(y.sum()), "train_negative_rows": int((1 - y).sum()),
                 "effective_negative_weight_share": float(w[y == 0].sum() / w.sum())})
pd.DataFrame(rows).to_csv(LAB / f"variant_composition{args.tag}.csv", index=False)
print(f"done in {time.time() - t0:.0f} s", flush=True)
