"""Shared helpers for the SQ3 scripts: where the SQ1 and SQ2 outputs are, how a unit gets its size class and population
weight, how a model is trained (rows and weights), and the two ranking metrics every method is scored with.

Two metrics, the same for every method:
  AUC (same block, same size class)   chance that a positive water piece is scored higher than a surveyed negative one of
                                      the same 5 km block and the same size class (0.5 = no better than chance)
  share of positives found at x % effort   rank all pieces of the evaluated blocks by score, check from the top, and count
                                      the share of positives found when x % of the effort (ditch length, or the perimeter of
                                      an equal-area square for an area) has been checked. Pieces without any record stand
                                      in the population with the weight of the unlabelled pieces they represent.
Uncertainty: 95 % interval from 300 bootstrap draws that resample whole 5 km blocks.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent      # sq3/: scripts/, in/ and out/ sit next to each other
SQ2 = BASE.parent / "sq2"
SQ1 = BASE.parent / "sq1"
ROOTS = [BASE, SQ2, SQ1]

SEED, N_DRAWS = 2026, 300
EFFORT_POINTS = np.round(np.arange(0.01, 0.505, 0.01), 2)          # the full area-to-check curve
EFFORT_REPORT = [0.05, 0.10, 0.20, 0.30]                            # the shares reported in the tables
PRIMARY_EFFORT = 0.20                                               # the share used in the success rule

FEATURES = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
            "NDVI", "NDWI", "NDMI", "NDRE", "MNDWI", "EVI", "FAI"]
MONTHS = list(range(4, 11))
POOL_WINDOWS = ["early", "summer", "late", "season"]
ANCHORS = ["jun01", "jul15", "sep01"]
WCLASS_BINS = [0, 1.5, 3, 6, 12, 1e9]
WCLASS_LABELS = ["<=1.5", "1.5-3", "3-6", "6-12", ">12"]
MIN_POS, MIN_NEG = 5, 5                                             # a block is held out when it has this many of each


def find(rel):
    """Look for a file first in this folder, then in the SQ2 and SQ1 folders next to it."""
    for r in ROOTS:
        if (r / rel).exists():
            return r / rel
    raise SystemExit(f"{rel} not found. Looked in: " + ", ".join(str(r / rel) for r in ROOTS) +
                     ". Run the data preparation (SQ1) and the SQ2 scripts first (see README).")


# ---------------------------------------------------------------- sizes, classes, effort
def size_m(kind, width, area):
    return np.where(np.asarray(kind) == "area", np.sqrt(np.asarray(area, float)), np.asarray(width, float))


def size_class(kind, s):
    """Same size classes as SQ2: lines by width, areas by the square root of the area."""
    s = np.asarray(s, float)
    line = np.select([s <= 3, s <= 6], ["<=3", "3-6"], ">6")
    area = np.select([s < 30, s < 50, s < 100], ["<30", "30-50", "50-100"], ">=100")
    return np.where(np.asarray(kind) == "area", area, line)


def structure(d):
    """The three numbers that describe the water piece itself: area or line, log10 size, and their product."""
    area = (d["kind"] == "area").to_numpy(float)
    ls = np.log10(d["size_m"].to_numpy(float))
    return np.column_stack([area, ls, area * ls])


# ---------------------------------------------------------------- weights and training rows
def background_weights(units, pop, blocks):
    """A background piece stands for the unlabelled pieces of its width class in the given blocks.
    weight = (all unlabelled pieces of that class in the blocks) / (background pieces of that class in the blocks)."""
    inb = units["block_id"].isin(set(blocks))
    bg = units[inb & (units["source"] == "background")]
    n = bg.groupby("wc").size()
    N = pop[pop["block_id"].isin(set(blocks))].groupby("wc")["N"].sum()
    ratio = (N / n).replace([np.inf], np.nan)
    return pd.Series(bg["wc"].map(ratio).fillna(1.0).to_numpy(), index=bg.index)


def training_rows(units, pop, train_blocks, mode):
    """Rows, labels and weights for one training set. Positives and negatives get the same total weight.
    mode background: positives against the width-matched background sample, weighted to the unlabelled population
                     (presence-only data: a piece without a record is unknown, not absent)
    mode surveyed:   positives against surveyed negatives (plants were recorded here, the target species was not)"""
    t = units[units["block_id"].isin(set(train_blocks))]
    keep = ["positive", "background"] if mode == "background" else ["positive", "surveyed_negative"]
    t = t[t["source"].isin(keep)]
    y = (t["source"] == "positive").to_numpy().astype(int)
    if mode == "background":
        wt = background_weights(units, pop, train_blocks).reindex(t.index).fillna(1.0).to_numpy()
        neg = np.where(y == 0, wt, 0.0)
        w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 * neg / max(neg.sum(), 1e-9)) * len(t)
    else:
        w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1)) * len(t)
    return t.index, y, w


def balanced_folds(units, blocks, k):
    """Assign blocks to k inner folds. Blocks with positives are spread so that every fold holds a similar number of
    positives (largest first); blocks without positives go round-robin."""
    npos = units[units["source"] == "positive"].groupby("block_id").size().reindex(blocks).fillna(0)
    order = npos.sort_values(ascending=False, kind="stable").index
    load, fold, j = np.zeros(k), {}, 0
    for b in order:
        if npos[b] > 0:
            i = int(np.argmin(load))
            fold[b] = i
            load[i] += npos[b]
        else:
            fold[b] = j % k
            j += 1
    return fold


# ---------------------------------------------------------------- metrics
def weighted_auc(x, y, w, strata):
    """Pooled Mann-Whitney AUC over strata: every positive-negative pair of the same stratum counts 1 when the positive is
    scored higher, 0.5 for a tie, with pair weight w_pos * w_neg. Pairs of different strata are never compared."""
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


def area_to_check(score, y, effort, wt, points):
    """Share of positives found when the top-scored pieces are checked up to each share of the total weighted effort."""
    o = np.argsort(-score, kind="stable")
    ce = np.cumsum((effort * wt)[o]) / (effort * wt).sum()
    cp = np.cumsum((y * wt)[o]) / max((y * wt).sum(), 1e-9)
    return np.array([cp[min(np.searchsorted(ce, p, side="left"), len(cp) - 1)] for p in points])


def block_multiplicities(blocks, n_draws=N_DRAWS, seed=SEED):
    """n_draws x n_blocks matrix: how often each block appears in a bootstrap draw that resamples whole blocks."""
    ub = np.unique(blocks)
    rng = np.random.default_rng(seed)
    return ub, rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=n_draws)
