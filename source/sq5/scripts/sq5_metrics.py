"""SQ5 Lab (model evaluation): the same rankings (SQ3 predictions) scored in two ways.

 accuracy view   what a classification study reports: accuracy, precision, recall and F1 of the top-K pieces (K = the true number of
                 positives), ROC-AUC and average precision over the whole network (background weighted to the unlabelled pieces)
 effort view     what matters to the water board: share of positives found at 5/10/20/30 % of the effort, lift over random at 20 %,
                 effort needed to find 50 % and 80 % of the positives (= area that can be skipped), Popt (area under the
                 cost-effectiveness curve, scaled between the worst and the best possible ranking) and the result per held-out block

Effort of a piece = ditch length, or 4 x sqrt(area) for a pond or lake (SQ3). All numbers over the held-out blocks of the SQ3 scheme.
Block bootstrap, 300 draws, seed 2026 (same draws as SQ3).

Run:  python scripts/sq5_metrics.py           -> out/metrics/*.csv and metrics_report.txt
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from sq5_common import EFFORTS, METHODS, N_DRAWS, OUT, RECALLS, SEED, block_multiplicities, curve_of, load_scheme

warnings.filterwarnings("ignore")
M = OUT / "metrics"
M.mkdir(parents=True, exist_ok=True)
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def accuracy_view(p, score):
    y, w = p["y"].to_numpy(), p["wt"].to_numpy()
    prev = float((y * w).sum() / w.sum())
    K = (y * w).sum()                                            # the (weighted) number of positives
    o = np.argsort(-score, kind="stable")
    cw = np.cumsum(w[o])
    top = np.zeros(len(p), bool)
    top[o[: np.searchsorted(cw, K) + 1]] = True                    # the K highest-scored (weighted) pieces are called "positive"
    tp = (w * y * top).sum()
    fp = (w * (1 - y) * top).sum()
    fn = (w * y * ~top).sum()
    tn = (w * (1 - y) * ~top).sum()
    prec, rec = tp / max(tp + fp, 1e-9), tp / max(tp + fn, 1e-9)
    return {"prevalence": prev, "accuracy_topK": (tp + tn) / w.sum(), "accuracy_predict_none": 1 - prev, "precision_topK": prec,
            "recall_topK": rec, "f1_topK": 2 * prec * rec / max(prec + rec, 1e-9),
            "roc_auc_network": roc_auc_score(y, score, sample_weight=w), "avg_precision": average_precision_score(y, score, sample_weight=w)}


def effort_view(p, score, mult=None):
    c = curve_of(p, score, mult)
    r = {f"found_{int(e * 100)}": c.found_at(e) for e in EFFORTS}
    r["lift_20"] = r["found_20"] / 0.20
    for q in RECALLS:
        r[f"effort_for_{int(q * 100)}"] = c.effort_for(q)
        r[f"saved_at_{int(q * 100)}"] = 1 - c.effort_for(q)
    r["popt"] = c.popt()
    return r


rows, boots, perblock = [], [], []
for scheme in ("fixed", "lobo"):
    for mode in ("background", "surveyed"):
        try:
            p = load_scheme(scheme, mode)
        except FileNotFoundError:
            continue
        ub, counts = block_multiplicities(p["block_id"].to_numpy())
        where = {b: i for i, b in enumerate(ub)}
        mult = counts[:, [where[b] for b in p["block_id"]]].astype(float)
        keep = np.array([(mult[d][p["y"].to_numpy() == 1] > 0).any() for d in range(len(mult))])
        mult = mult[keep]
        say(f"\n=== {scheme} / trained on {mode}: {len(p)} pieces, {int(p['y'].sum())} positives, {len(ub)} blocks, {len(mult)} bootstrap draws")
        for key, name in METHODS:
            if key not in p.columns:
                continue
            sc = p[key].to_numpy()
            r = {"scheme": scheme, "train_set": mode, "method": key, "label": name}
            r.update(accuracy_view(p, sc))
            ev = effort_view(p, sc)
            r.update(ev)
            bs = pd.DataFrame([effort_view(p, sc, m) for m in mult])
            for c in ev:
                r[c + "_lo"], r[c + "_hi"] = np.nanpercentile(bs[c], 2.5), np.nanpercentile(bs[c], 97.5)
            rows.append(r)
            # per held-out block (network of the block; blocks with at least 5 positives)
            for b in ub:
                pb = p[p["block_id"] == b]
                if pb["y"].sum() >= 5:
                    e = effort_view(pb, pb[key].to_numpy())
                    perblock.append({"scheme": scheme, "train_set": mode, "method": key, "block_id": b, "n_pos": int(pb["y"].sum()),
                                     "found_20": e["found_20"], "saved_at_80": e["saved_at_80"], "popt": e["popt"]})
R = pd.DataFrame(rows)
R.to_csv(M / "metrics_all.csv", index=False)
pd.DataFrame(perblock).to_csv(M / "per_block.csv", index=False)
show = ["scheme", "train_set", "method", "prevalence", "accuracy_topK", "accuracy_predict_none", "f1_topK", "roc_auc_network", "avg_precision", "found_10",
        "found_20", "found_20_lo", "found_20_hi", "lift_20", "saved_at_50", "saved_at_80", "popt"]
say(R[show].round(3).to_string(index=False))

# do the two views rank the methods the same way? (Spearman rank correlation per scheme and training set, background mode = the screening job)
from scipy.stats import spearmanr
rk = []
for (s, m), g in R.groupby(["scheme", "train_set"]):
    for a, b in (("f1_topK", "found_20"), ("roc_auc_network", "found_20"), ("avg_precision", "found_20"), ("accuracy_topK", "found_20"), ("roc_auc_network", "saved_at_80")):
        rho = spearmanr(g[a], g[b]).correlation
        rk.append({"scheme": s, "train_set": m, "metric_a": a, "metric_b": b, "spearman": rho, "n_methods": len(g)})
RK = pd.DataFrame(rk)
RK.to_csv(M / "rank_agreement.csv", index=False)
say("\nRank agreement between an accuracy-type metric and an effort-type metric (Spearman, 5 methods):")
say(RK.round(2).to_string(index=False))

# per-block stability
PB = pd.DataFrame(perblock)
if len(PB):
    st = PB.groupby(["scheme", "train_set", "method"]).agg(blocks=("block_id", "nunique"), median_found_20=("found_20", "median"), min_found_20=("found_20", "min"),
                                                          share_blocks_above_random=("found_20", lambda x: float((x > 0.20).mean())),
                                                          median_saved_at_80=("saved_at_80", "median")).reset_index()
    st.to_csv(M / "block_stability.csv", index=False)
    say("\nPer held-out block (blocks with at least 5 positives):")
    say(st.round(3).to_string(index=False))
(M / "metrics_report.txt").write_text("\n".join(log))
