"""Shared helpers of SQ4: the SQ3 tables, the label metadata of the data preparation, and the training-row rules of the label variants.

SQ4 reuses the SQ3 code (sq3/scripts) and the SQ3 feature tables (sq3/out/features), so the sq3 folder must sit next to this one:
    source/sq1  source/sq2  source/sq3  source/sq4
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SQ3 = BASE.parent / "sq3"
if not (SQ3 / "scripts" / "sq3_common.py").exists():
    raise SystemExit(f"sq3 not found at {SQ3}. Put the sq3 folder next to sq4 (see README.md).")
sys.path.insert(0, str(SQ3 / "scripts"))
from sq3_common import (EFFORT_POINTS, EFFORT_REPORT, FEATURES, MIN_NEG, MIN_POS, N_DRAWS, PRIMARY_EFFORT, SEED, area_to_check,  # noqa: E402
                        background_weights, balanced_folds, block_multiplicities, find, structure, weighted_auc)
from sq3_models import RandomForest  # noqa: E402

FEAT = SQ3 / "out" / "features"
OUT = BASE / "out"

units = pd.read_csv(FEAT / "units.csv")
pop = pd.read_csv(FEAT / "pop_unlabelled.csv")
meta = pd.read_csv(find("out/labels_v3/unit_labels.csv"), usecols=["unit_id", "n_ambiguous", "n_other_records", "n_target_records", "first_year", "last_year"])
units = units.merge(meta.rename(columns={"unit_id": "id"}), on="id", how="left").fillna({"n_ambiguous": 0, "n_other_records": 0, "n_target_records": 0})
# positional strictness: a second run of the label step with records of at most 10 m uncertainty that lie within 10 m of the unit
# (scripts/sq4_strict_labels.py makes out/labels_strict10/unit_labels.csv). strict10 = the positive stays positive under that rule.
_strict = OUT / "labels_strict10" / "unit_labels.csv"
if _strict.exists():
    _s = pd.read_csv(_strict, usecols=["unit_id", "label"])
    units["strict10"] = units["id"].isin(set(_s.loc[_s["label"] == "positive", "unit_id"]))
else:
    units["strict10"] = True
ids = units["id"].to_numpy()
month = pd.read_csv(FEAT / "month_features.csv").set_index("id").loc[ids]
X = np.column_stack([structure(units), month.to_numpy(float)])      # structure, then the monthly series (7 months x 17 channels)
ALL_BLOCKS = sorted(units["block_id"].unique())

# the random forest of SQ3 (monthly series plus structure) with the setting that SQ3 chose most often; no tuning here, so that only the
# label handling changes between the variants
RF = dict(max_features=0.3, min_samples_leaf=10, n_estimators=200, seed=0)

# ---- the label variants (what the model is trained on). The held-out pieces and their labels are the same for every variant.
VARIANTS = {
    "A": dict(name="All positives, background negatives (SQ3 setting)",
              pos=lambda t: np.ones(len(t), bool), neg=("background",)),
    "B": dict(name="Only positives without an ambiguous record match",
              pos=lambda t: (t["n_ambiguous"] == 0).to_numpy(), neg=("background",)),
    "C": dict(name="Only positives with two or more target records",
              pos=lambda t: (t["n_target_records"] >= 2).to_numpy(), neg=("background",)),
    "G": dict(name="Only positives that stay positive when records must be within 10 m (strict position)",
              pos=lambda t: t["strict10"].to_numpy(), neg=("background",)),
    "D": dict(name="All positives, surveyed negatives and background together",
              pos=lambda t: np.ones(len(t), bool), neg=("surveyed", "background"), sv=lambda t: np.ones(len(t), bool)),
    "E": dict(name="All positives, surveyed negatives only",
              pos=lambda t: np.ones(len(t), bool), neg=("surveyed",), sv=lambda t: np.ones(len(t), bool)),
    "F": dict(name="All positives, well-surveyed negatives only (3 or more other-plant records)",
              pos=lambda t: np.ones(len(t), bool), neg=("surveyed",), sv=lambda t: (t["n_other_records"] >= 3).to_numpy()),
}


if not _strict.exists():
    # without the strict-position labels variant G would just be a copy of A, so drop it
    VARIANTS.pop("G", None)
    print("sq4_common: out/labels_strict10/unit_labels.csv not found, variant G (strict 10 m position) is left out. "
          "Run scripts/sq4_strict_labels.py first if you want it.", file=sys.stderr)


def make_rows(train_mask, weight_blocks, v):
    """Training rows, labels and weights for one variant. Positives carry total weight 0.5 and the negatives 0.5 (split equally
    between the two negative groups when both are used), so every variant sees balanced classes.
    A background piece stands for the unlabelled pieces of its width class in `weight_blocks` (sq3_common.background_weights)."""
    t = units[train_mask]
    pos = t[(t["source"] == "positive") & v["pos"](t)]
    groups = []
    if "background" in v["neg"]:
        bg = t[t["source"] == "background"]
        groups.append((bg.index, background_weights(units, pop, weight_blocks).reindex(bg.index).fillna(1.0).to_numpy()))
    if "surveyed" in v["neg"]:
        sv = t[(t["source"] == "surveyed_negative") & v["sv"](t)]
        groups.append((sv.index, np.ones(len(sv))))
    idx, y, w = list(pos.index), [1] * len(pos), [0.5 / max(len(pos), 1)] * len(pos)
    for gi, gw in groups:
        idx += list(gi)
        y += [0] * len(gi)
        w += list(0.5 / len(groups) * gw / gw.sum())
    return np.array(idx), np.array(y), np.array(w) * len(idx)


def adjacent(blocks):
    """The blocks next to the given blocks (8 neighbours, block ids look like 27_80), without the blocks themselves."""
    s = set(blocks)
    out = set()
    for b in s:
        x, y = map(int, b.split("_"))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = f"{x + dx}_{y + dy}"
                if n not in s:
                    out.add(n)
    return out
