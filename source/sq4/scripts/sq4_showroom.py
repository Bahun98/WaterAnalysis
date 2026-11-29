"""SQ4 Showroom (benchmark test + validation check): what the label handling does to the measured and to the real quality.

Part 1  Label variants A-F (sq4_lab.py), same held-out pieces, same labels, two schemes (fixed, lobo).
        Metrics as in SQ3: AUC (positives vs surveyed negatives, same block and size class), share of positives found at 5/10/20/30 %
        effort over the whole network (background weighted), and the same over the surveyed pieces only.
        Every variant is compared with A (the SQ3 setting) in a paired block bootstrap (300 draws, seed 2026).
        A variant improves on A when the 95 % interval of its difference in found@20 lies above 0 and the AUC difference is not negative.
        Second set of test labels ("clean"): held-out positives with an ambiguous record match are left out of the scoring, to show how much of
        the measured quality depends on the test labels themselves.
Part 2  Validation scheme: the same model (variant A) validated with random pieces, whole blocks, and whole blocks with a buffer.
        A scheme leaks when it scores clearly higher than the block scheme on the same data.

Reads out/lab/pred_labels.csv ; writes out/showroom/*.csv and showroom_report.txt
Run:  python scripts/sq4_showroom.py
"""
import warnings

import numpy as np
import pandas as pd

from sq4_common import (EFFORT_REPORT, N_DRAWS, OUT, PRIMARY_EFFORT, SEED, VARIANTS, area_to_check, background_weights,
                        block_multiplicities, pop, units, weighted_auc)

warnings.filterwarnings("ignore")
SHOW = OUT / "showroom"
SHOW.mkdir(parents=True, exist_ok=True)
pred = pd.read_csv(OUT / "lab" / "pred_labels.csv")
log = []
cols = ["auc"] + [f"found_{int(e * 100)}" for e in EFFORT_REPORT] + [f"found_lab_{int(e * 100)}" for e in EFFORT_REPORT]
PF = f"found_{int(PRIMARY_EFFORT * 100)}"


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def prepare(df, drop_ambiguous=False):
    p = df.merge(units, on="id", how="left")
    if drop_ambiguous:
        p = p[~((p["source"] == "positive") & (p["n_ambiguous"] > 0))].reset_index(drop=True)
    held_blocks = sorted(p["block_id"].unique())
    wt = background_weights(units, pop, held_blocks).reindex(units.index)
    wmap = dict(zip(units["id"], np.where(units["source"] == "background", wt.fillna(1.0), 1.0)))
    p["wt"] = p["id"].map(wmap)
    return p


def measure(p, score, mu):
    y, eff, w = p["y"].to_numpy(), p["effort_m"].to_numpy(), p["wt"].to_numpy()
    lab = p["source"].isin(["positive", "surveyed_negative"]).to_numpy()
    strata = pd.factorize(p["block_id"] + "|" + p["stratum"])[0]
    m = np.ones(len(p)) if mu is None else mu
    a = weighted_auc(score[lab], y[lab], np.sqrt(m[lab]), strata[lab])
    c = area_to_check(score, y * 1.0, eff, w * m, EFFORT_REPORT)
    cl = area_to_check(score[lab], y[lab] * 1.0, eff[lab], m[lab], EFFORT_REPORT)
    return np.concatenate([[a], c, cl])


def draws(p):
    ub, counts = block_multiplicities(p["block_id"].to_numpy())
    where = {b: i for i, b in enumerate(ub)}
    mult = counts[:, [where[b] for b in p["block_id"]]].astype(float)
    y = p["y"].to_numpy()
    keep = np.array([(mult[d][y == 1] > 0).any() for d in range(len(mult))])
    return mult[keep], len(ub)


def table(frames, keys, base_key, clean_name):
    """frames: key -> dataframe of one variant (same pieces for all). Returns summary with paired differences to base_key."""
    p0 = next(iter(frames.values()))
    mult, nb = draws(p0)
    pt, bs = {}, {}
    for k in keys:
        sc = frames[k]["score"].to_numpy()
        pt[k] = measure(frames[k], sc, None)
        bs[k] = np.array([measure(frames[k], sc, m) for m in mult])
    rows = []
    jf = 1 + EFFORT_REPORT.index(PRIMARY_EFFORT)
    for k in keys:
        r = {"key": k, "set": clean_name}
        for i, c in enumerate(cols):
            r[c], r[c + "_lo"], r[c + "_hi"] = pt[k][i], np.nanpercentile(bs[k][:, i], 2.5), np.nanpercentile(bs[k][:, i], 97.5)
        for nm, j in (("auc", 0), (PF, jf)):
            d = bs[k][:, j] - bs[base_key][:, j]
            r[f"{nm}_minus_{base_key}"] = pt[k][j] - pt[base_key][j]
            r[f"{nm}_minus_{base_key}_lo"], r[f"{nm}_minus_{base_key}_hi"] = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
        rows.append(r)
    return pd.DataFrame(rows), len(mult), nb, int(p0["y"].sum())


# ---------------- Part 1
allrows = []
for scheme in ("fixed", "lobo"):
    for clean in (False, True):
        sub = pred[(pred["scheme"] == scheme)]
        if sub.empty:
            continue
        frames = {vk: prepare(sub[sub["variant"] == vk][["id", "score"]], clean) for vk in VARIANTS if (sub["variant"] == vk).any()}
        # the same pieces in the same order for every variant
        order = frames["A"]["id"]
        frames = {k: f.set_index("id").loc[order].reset_index() for k, f in frames.items()}
        name = "clean" if clean else "all"
        T, nd, nb, npos = table(frames, list(frames), "A", name)
        T["scheme"] = scheme
        allrows.append(T)
        say(f"\n=== {scheme} / test labels: {name}: {len(frames['A'])} pieces in {nb} held-out blocks, {npos} positives; {nd} bootstrap draws")
        show = T[["key", "auc", "auc_lo", "auc_hi", "found_10", "found_20", "found_20_lo", "found_20_hi", "found_lab_20", "auc_minus_A", "auc_minus_A_lo",
                  "auc_minus_A_hi", f"{PF}_minus_A", f"{PF}_minus_A_lo", f"{PF}_minus_A_hi"]]
        say(show.round(3).to_string(index=False))
R = pd.concat(allrows)
d_auc, d_auc_lo, d_auc_hi = R["auc_minus_A"], R["auc_minus_A_lo"], R["auc_minus_A_hi"]
d_f, d_f_lo, d_f_hi = R[f"{PF}_minus_A"], R[f"{PF}_minus_A_lo"], R[f"{PF}_minus_A_hi"]
R["verdict"] = np.select(
    [R["key"] == "A", (d_f_lo > 0) & (d_auc >= 0), (d_auc_lo > 0) & (d_f_hi < 0), (d_auc_lo > 0), (d_f_hi < 0) | (d_auc_hi < 0)],
    ["reference", "improves on A", "better ranking among surveyed pieces, fewer positives found over the network", "better ranking among surveyed pieces, network unchanged", "worse than A"],
    default="no clear difference to A")
R.to_csv(SHOW / "label_variants.csv", index=False)
say("\nVerdicts (all test labels):")
say(R[R["set"] == "all"][["scheme", "key", "verdict"]].pivot(index="key", columns="scheme", values="verdict").to_string())

# ---------------- Part 2: validation scheme (variant A only)
vs = pred[pred["scheme"].str.startswith("vs_")]
if not vs.empty:
    rows = []
    for scheme, df in vs.groupby("scheme"):
        p = prepare(df[["id", "score"]])
        sc = p["score"].to_numpy()
        mult, nb = draws(p)
        pt = measure(p, sc, None)
        bs = np.array([measure(p, sc, m) for m in mult])
        r = {"scheme": scheme, "n_pieces": len(p), "n_positives": int(p["y"].sum())}
        for i, c in enumerate(cols):
            r[c], r[c + "_lo"], r[c + "_hi"] = pt[i], np.nanpercentile(bs[:, i], 2.5), np.nanpercentile(bs[:, i], 97.5)
        rows.append(r)
    V = pd.DataFrame(rows)
    # the fixed-split and the LOBO result of variant A (same pieces and labels as part 1), for reference
    keep = ["scheme", "n_pieces", "n_positives"] + cols + [c + "_lo" for c in cols] + [c + "_hi" for c in cols]
    for sch in ("fixed", "lobo"):
        s_ = R[(R["scheme"] == sch) & (R["key"] == "A") & (R["set"] == "all")].copy()
        s_["scheme"], s_["n_pieces"], s_["n_positives"] = f"{sch} (test blocks)", np.nan, np.nan
        V = pd.concat([V, s_[keep]], ignore_index=True)
    V.to_csv(SHOW / "validation_schemes.csv", index=False)
    say("\n=== validation scheme (variant A, whole data set, 5 folds)")
    say(V[["scheme", "n_pieces", "n_positives", "auc", "auc_lo", "auc_hi", "found_10", "found_20", "found_20_lo", "found_20_hi", "found_lab_20"]].round(3).to_string(index=False))

# how much training data each validation scheme leaves (same folds as sq4_lab.py)
from sq4_common import ALL_BLOCKS, adjacent, balanced_folds
fob = balanced_folds(units, ALL_BLOCKS, 5)
blk = units["block_id"].to_numpy()
rng = np.random.default_rng(SEED)
rand_fold = rng.permutation(np.arange(len(units)) % 5)
isp = (units["source"] == "positive").to_numpy()
tr = []
for k in range(5):
    hb = [b for b in ALL_BLOCKS if fob[b] == k]
    hm = np.isin(blk, hb)
    buf = np.isin(blk, list(adjacent(hb)))
    for name, train in (("vs_random", rand_fold != k), ("vs_block", ~hm), ("vs_buffer", ~hm & ~buf)):
        tr.append({"scheme": name, "fold": k, "train_pieces": int(train.sum()), "train_positives": int((train & isp).sum()),
                   "held_out_positives": int(((rand_fold == k) if name == "vs_random" else hm)[isp].sum()), "held_out_blocks": len(hb)})
T = pd.DataFrame(tr)
T.to_csv(SHOW / "validation_training_sizes.csv", index=False)
say("\nTraining data left by each validation scheme (mean over 5 folds):")
say(T.groupby("scheme")[["train_pieces", "train_positives", "held_out_positives"]].mean().round(0).to_string())
(SHOW / "showroom_report.txt").write_text("\n".join(log))
