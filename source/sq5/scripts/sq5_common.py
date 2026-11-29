"""Shared helpers of SQ5. SQ5 trains nothing: it measures rankings that already exist (the SQ3 predictions).
The sq3 folder (code and out/ tables) must sit next to this one:  source/sq3  source/sq5"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SQ3 = BASE.parent / "sq3"
if not (SQ3 / "scripts" / "sq3_common.py").exists():
    raise SystemExit(f"sq3 not found at {SQ3}. Put the sq3 folder next to sq5 (see README.md).")
sys.path.insert(0, str(SQ3 / "scripts"))
from sq3_common import N_DRAWS, SEED, background_weights, block_multiplicities, weighted_auc  # noqa: E402

OUT = BASE / "out"
units = pd.read_csv(SQ3 / "out" / "features" / "units.csv")
pop = pd.read_csv(SQ3 / "out" / "features" / "pop_unlabelled.csv")
PRED = SQ3 / "out" / "lab"
METHODS = [("T1", "Threshold, single image (baseline)"), ("S0", "Logistic, structure only"), ("RF_m", "Random forest, time series"),
           ("GB_m", "Gradient boosting, time series"), ("NN_m", "Temporal CNN, time series")]
EFFORTS = [0.05, 0.10, 0.20, 0.30]
RECALLS = [0.50, 0.80]


def load_scheme(scheme, mode="background"):
    """Predictions of one scheme merged with the unit table; weights: a background piece stands for the unlabelled pieces of its width class."""
    p = pd.read_csv(PRED / f"pred_{scheme}_{mode}.csv").merge(units, on="id", how="left")
    blocks = sorted(p["block_id"].unique())
    wt = background_weights(units, pop, blocks).reindex(units.index)
    wmap = dict(zip(units["id"], np.where(units["source"] == "background", wt.fillna(1.0), 1.0)))
    p["wt"] = p["id"].map(wmap)
    return p


class Curve:
    """Cost-effectiveness curve of one ranking: the pieces are checked from the highest score down; the horizontal axis is the share of the
    total (weighted) effort checked, the vertical axis the share of the (weighted) positives found. Ties in the score are checked in random
    order in expectation (straight line through the tied group), so a threshold with many equal scores is not helped or hurt by row order."""

    def __init__(self, score, y, effort, w):
        e, pos = effort * w, y * w
        u, inv = np.unique(-score, return_inverse=True)
        ge, gp = np.bincount(inv, e), np.bincount(inv, pos)
        self.x = np.concatenate([[0.0], np.cumsum(ge) / e.sum()])
        self.f = np.concatenate([[0.0], np.cumsum(gp) / max(pos.sum(), 1e-12)])
        self.e_tot, self.n_pos = e.sum(), pos.sum()
        # best and worst possible ranking of the same pieces (positives with the least effort first / last)
        o = np.lexsort((effort, ~(y > 0)))
        self.bx = np.concatenate([[0.0], np.cumsum(e[o]) / e.sum()])
        self.bf = np.concatenate([[0.0], np.cumsum(pos[o]) / max(pos.sum(), 1e-12)])
        o2 = np.lexsort((-effort, (y > 0)))
        self.wx = np.concatenate([[0.0], np.cumsum(e[o2]) / e.sum()])
        self.wf = np.concatenate([[0.0], np.cumsum(pos[o2]) / max(pos.sum(), 1e-12)])

    def found_at(self, effort_share):
        return float(np.interp(effort_share, self.x, self.f))

    def effort_for(self, recall):
        """Smallest share of the effort that finds `recall` of the positives."""
        return float(np.interp(recall, self.f, self.x)) if self.f[-1] >= recall else 1.0

    def popt(self):
        g = np.linspace(0, 1, 2001)
        a = np.trapezoid(np.interp(g, self.x, self.f), g)
        ao = np.trapezoid(np.interp(g, self.bx, self.bf), g)
        aw = np.trapezoid(np.interp(g, self.wx, self.wf), g)
        return float((a - aw) / (ao - aw)) if ao > aw else np.nan


def curve_of(p, score, mult=None):
    m = np.ones(len(p)) if mult is None else mult
    return Curve(score, p["y"].to_numpy() * 1.0, p["effort_m"].to_numpy(), p["wt"].to_numpy() * m)
