"""SQ3 Showroom (benchmark test): the single-image threshold is the fixed baseline; every other method is scored on the same
held-out pieces with the same two ranking metrics, and the difference to the baseline gets its own interval.

Success rule (fixed before the full results were looked at; condition 3 was added after a two-block timing test showed that structure
alone dominates the area-to-check curve)
  A method beats the baseline when
    1. the 95 % interval of its AUC difference to the single-image threshold (same blocks drawn for both) lies above 0,
    2. it also finds more positives than the threshold at 20 % effort (point difference above 0), and
    3. it finds more positives at 20 % effort than "structure only" does, so that the gain is not just the size and type of the water piece.
  The most suitable technique: among the methods that beat the baseline, take the best share found at 20 % effort; the simplest method
  whose share found is within 0.02 of it and whose AUC is within 0.01 of the best AUC among the winners is the most suitable one
  (complexity order: threshold < logistic regression < tree ensembles < neural network).
  Both schemes (fixed split, leave-one-block-out) must name the same technique for the finding to be called settled.

Three views, all on the same held-out pieces
  A  AUC, same block and same size class (positives against surveyed negatives): is there a plant signal beyond size and region?
  C  share of positives found at x % effort over the whole network (positives, surveyed negatives and the background sample weighted to
     the unlabelled pieces): the screening job as the water board meets it
  B  the same share found, but over the surveyed pieces only (positives and surveyed negatives): a check on whether the gain in C
     only separates places where observers have been from places they have not (diagnostic; not part of the rule)

Reads  out/lab/pred_<scheme>_<mode>.csv, out/features/units.csv, pop_unlabelled.csv
Writes out/showroom/*.csv and showroom_report.txt
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from sq3_common import (BASE, EFFORT_POINTS, EFFORT_REPORT, N_DRAWS, PRIMARY_EFFORT, SEED, area_to_check, background_weights,
                        block_multiplicities, weighted_auc)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="background,surveyed")
ap.add_argument("--schemes", default="fixed,lobo")
args = ap.parse_args()

LAB, FEAT = BASE / "out" / "lab", BASE / "out" / "features"
OUT = BASE / "out" / "showroom"
OUT.mkdir(parents=True, exist_ok=True)
units = pd.read_csv(FEAT / "units.csv")
pop = pd.read_csv(FEAT / "pop_unlabelled.csv")
ORDER = [("T1", "Threshold, single image (baseline)", 1), ("T1s", "Threshold, single image, one random year", 1),
         ("T1r", "Threshold, single image, band re-picked per fold", 1), ("T2", "Threshold, season composite", 1),
         ("S0", "Logistic, structure only", 2), ("S1", "Logistic, structure + baseline band", 2), ("L1", "Logistic, SQ2 hand-off set", 2),
         ("RF_m", "Random forest, time series", 3), ("GB_m", "Gradient boosting, time series", 3), ("NN_m", "Temporal CNN, time series", 4),
         ("RF_p", "Random forest, SQ2 summary features", 3), ("GB_p", "Gradient boosting, SQ2 summary features", 3)]
SPECIES = {"Hydrocotyle": "n_Hydrocotyle ranunculoides", "Ludwigia": "n_Ludwigia", "Crassula": "n_Crassula helmsii"}
STRICT = [f"T1s_{k:02d}" for k in range(20)]
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def evaluate(scheme, mode):
    f = LAB / f"pred_{scheme}_{mode}.csv"
    if not f.exists():
        say(f"(skipped {scheme}/{mode}: {f.name} not found)")
        return None
    p = pd.read_csv(f).merge(units, on="id", how="left")
    held_blocks = sorted(p["block_id"].unique())
    wt = background_weights(units, pop, held_blocks).reindex(units.index)
    wmap = dict(zip(units["id"], np.where(units["source"] == "background", wt.fillna(1.0), 1.0)))
    p["wt"] = p["id"].map(wmap)
    y, eff, wts = p["y"].to_numpy(), p["effort_m"].to_numpy(), p["wt"].to_numpy()
    lab = (p["source"].isin(["positive", "surveyed_negative"])).to_numpy()
    strata = pd.factorize(p["block_id"] + "|" + p["stratum"])[0]
    ub, counts = block_multiplicities(p["block_id"].to_numpy())
    where = {b: i for i, b in enumerate(ub)}
    mult = counts[:, [where[b] for b in p["block_id"]]].astype(float)            # draws x pieces
    keep_draw = np.array([(mult[d][(y == 1)] > 0).any() for d in range(len(mult))])
    mult = mult[keep_draw]
    say(f"\n=== {scheme} / {mode}: {len(p)} pieces in {len(ub)} held-out blocks, {int(y.sum())} positives in "
        f"{p.loc[p['y'] == 1, 'block_id'].nunique()} blocks; {len(mult)} of {len(counts)} bootstrap draws contain a positive block")

    def metrics(score, mu=None):
        """AUC (same block, same size class) and share found at EFFORT_REPORT, for the given block multiplicities (None = as is)."""
        m = np.ones(len(p)) if mu is None else mu
        a = weighted_auc(score[lab], y[lab], np.sqrt(m[lab]), strata[lab])
        c = area_to_check(score, y * 1.0, eff, wts * m, EFFORT_REPORT)
        cl = area_to_check(score[lab], y[lab] * 1.0, eff[lab], m[lab], EFFORT_REPORT)       # surveyed pieces only: positives and surveyed negatives
        return np.concatenate([[a], c, cl])

    cols = ["auc"] + [f"found_{int(e * 100)}" for e in EFFORT_REPORT] + [f"found_lab_{int(e * 100)}" for e in EFFORT_REPORT]
    rows, curves, perblock, boots = [], [], [], {}
    for key, name, cx in ORDER:
        if key == "T1s":
            if not set(STRICT) <= set(p.columns):
                continue
            pt = np.mean([metrics(p[c].to_numpy()) for c in STRICT], axis=0)
            bs = np.array([np.mean([metrics(p[c].to_numpy(), m) for c in STRICT], axis=0) for m in mult])
            sc = p[STRICT].mean(axis=1).to_numpy()
        else:
            if key not in p.columns:
                continue
            sc = p[key].to_numpy()
            pt = metrics(sc)
            bs = np.array([metrics(sc, m) for m in mult])
        boots[key] = bs
        r = {"method": key, "label": name, "complexity": cx}
        for i, c in enumerate(cols):
            r[c], r[c + "_lo"], r[c + "_hi"] = pt[i], np.nanpercentile(bs[:, i], 2.5), np.nanpercentile(bs[:, i], 97.5)
        # per held-out block (blocks with >= 5 positive and >= 5 negative pieces)
        pbs = []
        for b in ub:
            mb = (p["block_id"] == b).to_numpy() & lab
            if y[mb].sum() >= 5 and (1 - y[mb]).sum() >= 5:
                a = weighted_auc(sc[mb], y[mb], np.ones(mb.sum()), strata[mb])
                if np.isfinite(a):
                    pbs.append(a)
                    perblock.append({"method": key, "block_id": b, "auc": a})
        r["blocks_scored"] = len(pbs)
        r["median_block_auc"] = float(np.median(pbs)) if pbs else np.nan
        r["share_blocks_above_half"] = float(np.mean(np.array(pbs) > 0.5)) if pbs else np.nan
        rows.append(r)
        if key != "T1s":
            cv = area_to_check(sc, y * 1.0, eff, wts, EFFORT_POINTS)
            cb = np.array([area_to_check(sc, y * 1.0, eff, wts * m, EFFORT_POINTS) for m in mult])
            for e, v, lo, hi in zip(EFFORT_POINTS, cv, np.nanpercentile(cb, 2.5, axis=0), np.nanpercentile(cb, 97.5, axis=0)):
                curves.append({"method": key, "effort_share": e, "found": v, "ci_low": lo, "ci_high": hi})
    R = pd.DataFrame(rows)
    # paired differences to the baseline T1
    base = boots["T1"]
    pf = f"found_{int(PRIMARY_EFFORT * 100)}"
    d_auc_lo, d_auc_hi, d_auc, d_f, d_f_lo, d_f_hi, share, verdict = [], [], [], [], [], [], [], []
    d_s, d_s_lo, d_s_hi = [], [], []
    jf = 1 + EFFORT_REPORT.index(PRIMARY_EFFORT)
    b0 = R.set_index("method").loc["T1"]
    s0f = R.set_index("method").loc["S0", pf]
    for _, r in R.iterrows():
        k = r["method"]
        da = r["auc"] - b0["auc"]
        dfound = r[pf] - b0[pf]
        bs = boots[k]
        dbs_a = bs[:, 0] - base[:, 0]
        dbs_f = bs[:, 1 + EFFORT_REPORT.index(PRIMARY_EFFORT)] - base[:, 1 + EFFORT_REPORT.index(PRIMARY_EFFORT)]
        d_auc.append(da)
        d_auc_lo.append(np.nanpercentile(dbs_a, 2.5))
        d_auc_hi.append(np.nanpercentile(dbs_a, 97.5))
        d_f.append(dfound)
        dss = bs[:, jf] - boots["S0"][:, jf]                    # paired difference to structure only (descriptive; not in the rule)
        d_s.append(r[pf] - s0f)
        d_s_lo.append(np.nanpercentile(dss, 2.5))
        d_s_hi.append(np.nanpercentile(dss, 97.5))
        d_f_lo.append(np.nanpercentile(dbs_f, 2.5))
        d_f_hi.append(np.nanpercentile(dbs_f, 97.5))
        share.append(float(np.nanmean(dbs_a > 0)))
        beats_t1 = bool(np.nanpercentile(dbs_a, 2.5) > 0 and dfound > 0)
        if k == "T1":
            verdict.append("baseline")
        elif beats_t1 and r[pf] > s0f:
            verdict.append("beats the baseline")
        elif beats_t1:
            verdict.append("beats the threshold, not structure alone")
        else:
            verdict.append("does not clearly beat the baseline")
    R["auc_minus_T1"], R["auc_minus_T1_lo"], R["auc_minus_T1_hi"] = d_auc, d_auc_lo, d_auc_hi
    R[f"{pf}_minus_T1"], R[f"{pf}_minus_T1_lo"], R[f"{pf}_minus_T1_hi"] = d_f, d_f_lo, d_f_hi
    R[f"{pf}_minus_S0"], R[f"{pf}_minus_S0_lo"], R[f"{pf}_minus_S0_hi"] = d_s, d_s_lo, d_s_hi
    lab20 = f"found_lab_{int(PRIMARY_EFFORT * 100)}"
    j = 1 + len(EFFORT_REPORT) + EFFORT_REPORT.index(PRIMARY_EFFORT)
    dl, dl_lo, dl_hi = [], [], []
    for _, r_ in R.iterrows():
        d_ = boots[r_["method"]][:, j] - base[:, j]
        dl.append(r_[lab20] - b0[lab20])
        dl_lo.append(np.nanpercentile(d_, 2.5))
        dl_hi.append(np.nanpercentile(d_, 97.5))
    R[f"{lab20}_minus_T1"], R[f"{lab20}_minus_T1_lo"], R[f"{lab20}_minus_T1_hi"] = dl, dl_lo, dl_hi
    R["share_draws_auc_above_T1"] = share
    R["verdict"] = verdict
    # most suitable under the pre-written rule
    win = R[R["verdict"] == "beats the baseline"]
    suitable = ""
    if len(win):
        near = win[(win[pf] >= win[pf].max() - 0.02) & (win["auc"] >= win["auc"].max() - 0.01)]
        if near.empty:
            near = win[win[pf] == win[pf].max()]
        suitable = near.sort_values(["complexity", pf], ascending=[True, False]).iloc[0]["method"]
    R["most_suitable"] = R["method"] == suitable
    R.to_csv(OUT / f"benchmark_{scheme}_{mode}.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / f"curves_{scheme}_{mode}.csv", index=False)
    pd.DataFrame(perblock).to_csv(OUT / f"per_block_{scheme}_{mode}.csv", index=False)

    show = R[["method", "auc", "auc_lo", "auc_hi", "found_5", "found_10", "found_20", "found_30", "found_lab_10", "found_lab_20", "found_lab_30",
              "auc_minus_T1", "auc_minus_T1_lo", "auc_minus_T1_hi", "median_block_auc", "share_blocks_above_half", "verdict"]]
    say(show.round(3).to_string(index=False))
    say(f"most suitable under the rule: {suitable or 'none (no method clearly beats the baseline)'}")

    # by species at 20 % effort (point estimates)
    sp_rows = []
    for key, name, cx in ORDER:
        if key not in p.columns:
            continue
        for sname, col in SPECIES.items():
            ys = (p[col] > 0).to_numpy().astype(float)
            if ys.sum() == 0:
                continue
            sp_rows.append({"method": key, "species": sname, "n_pieces": int(ys.sum()),
                            "found_20": area_to_check(p[key].to_numpy(), ys, eff, wts, [PRIMARY_EFFORT])[0]})
    pd.DataFrame(sp_rows).to_csv(OUT / f"species_{scheme}_{mode}.csv", index=False)

    # where the threshold stops: the share of effort the baseline flags with its own cut-off, and what every method finds at that effort
    ch = pd.read_csv(LAB / f"baseline_choice_{scheme}_{mode}.csv")
    cut = ch[ch["method"] == "T1"].set_index("fold")["cutoff"]
    fold_of = p["fold"].astype(str).map(lambda v: v)
    flag = np.array([s >= cut[str(f)] for s, f in zip(p["T1"], fold_of)])
    flagged_effort = float((eff * wts * flag).sum() / (eff * wts).sum())
    recall = float((y * wts * flag).sum() / (y * wts).sum())
    precision_w = float((y * wts * flag).sum() / (wts * flag).sum())
    tp_rows = [{"method": "T1 at its own cut-off", "effort_share": flagged_effort, "positives_found": recall, "weighted_precision": precision_w}]
    for key, name, cx in ORDER:
        if key in ("T1", "T1s", "T1r") or key not in p.columns:
            continue
        tp_rows.append({"method": key, "effort_share": flagged_effort, "positives_found": area_to_check(p[key].to_numpy(), y * 1.0, eff, wts, [flagged_effort])[0]})
    pd.DataFrame(tp_rows).to_csv(OUT / f"threshold_point_{scheme}_{mode}.csv", index=False)
    say(f"the baseline's own cut-off flags {flagged_effort:.1%} of the effort and finds {recall:.1%} of the positives")

    # does the exact bootstrap weighting matter? (SQ2 used the block multiplicity itself as the pair weight, i.e. m^2 within a block)
    chk = []
    for label, power in (("pair weight = block multiplicity (used here)", 0.5), ("pair weight = multiplicity squared (as in SQ2)", 1.0)):
        for key in ("T1", "RF_m"):
            if key not in p.columns:
                continue
            sc = p[key].to_numpy()
            bs = np.array([weighted_auc(sc[lab], y[lab], mu[lab] ** power, strata[lab]) for mu in mult])
            chk.append({"weighting": label, "method": key, "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5)})
    pd.DataFrame(chk).to_csv(OUT / f"weighting_check_{scheme}_{mode}.csv", index=False)
    return R


results = {}
for mode in args.modes.split(","):
    for scheme in args.schemes.split(","):
        r = evaluate(scheme, mode)
        if r is not None:
            results[(scheme, mode)] = r

# ---- do the two schemes agree?
if ("fixed", "background") in results and ("lobo", "background") in results:
    a, b = results[("fixed", "background")], results[("lobo", "background")]
    say("\n=== agreement between the two held-out schemes (primary training mode)")
    m = a[["method", "auc", "verdict"]].merge(b[["method", "auc", "verdict"]], on="method", suffixes=("_fixed", "_lobo"))
    say(m.round(3).to_string(index=False))
    wa, wb = set(a.loc[a["most_suitable"], "method"]), set(b.loc[b["most_suitable"], "method"])
    say(f"most suitable: fixed {wa or 'none'}, lobo {wb or 'none'}")
(OUT / "showroom_report.txt").write_text("\n".join(log) + "\n")
