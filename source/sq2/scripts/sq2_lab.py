"""sq2 lab: which bands/indices separate NDFF-positive from surveyed-negative water pieces, and when in the season.

Everything is chosen on the train blocks (split and cv_fold come from unit_labels.csv); test blocks are only
used once at the end.
AUC = chance a random positive scores higher than a random negative (0.5 = no separation).
Three variants: raw, size-matched (same line/area + size class only), block-matched (same 5 km block only).
CIs: 300 bootstrap draws over whole 5 km blocks, since neighbouring pieces are not independent.

A univariate screen, 17 features x 11 windows (train)
B best window per feature, checked on test
C same with a single image
D forward selection with logistic regression, stops when gain < 0.003 AUC
E chosen set vs structure only vs everything, on test
F robustness checks + positive control
G redundancy between features

Reads out/spectra/*.csv and out/labels_v3/unit_labels.csv, writes out/lab/*.csv (sq2_selected_features.csv goes to SQ3)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sq2_common import BASE, FEATURES, WINDOWS, label_file, load_units, weighted_auc

warnings.filterwarnings("ignore")
SEED, B, MIN_GAIN, MAX_STEPS = 2026, 300, 0.003, 6
OUT = BASE / "out" / "lab"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)

feat = pd.read_csv(BASE / "out" / "spectra" / "unit_window_features.csv")
yearly = pd.read_csv(BASE / "out" / "spectra" / "unit_year_summer.csv")
single = pd.read_csv(BASE / "out" / "spectra" / "unit_year_single_image.csv")
units = load_units(feat["id"].unique()).set_index("id")
W = {w: g.drop(columns=["window", "n_obs"]).set_index("id") for w, g in feat.groupby("window")}

lab = units[units["label"].isin(["positive", "surveyed_negative"])].copy()
lab["y"] = (lab["label"] == "positive").astype(int)
train, test = lab[lab["split"] == "train"], lab[lab["split"] == "test"]
print(f"labelled water pieces: train {len(train)} ({int(train.y.sum())} positive), test {len(test)} ({int(test.y.sum())} positive)")


def block_draws(blocks, n_draws):
    """bootstrap weights per unit when resampling whole blocks"""
    ub, inv = np.unique(blocks, return_inverse=True)
    counts = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=n_draws)
    return counts[:, inv].astype(float)


def auc_all(x, d, strata_kind, draws=None):
    """AUC of x, strata_kind is raw/size/block. with draws it also gives the 95 % bootstrap interval"""
    ok = np.isfinite(x)
    x, y, w0 = x[ok], d["y"].to_numpy()[ok], np.ones(ok.sum())
    strata = {"raw": np.zeros(ok.sum(), int), "size": pd.factorize(d["stratum"].to_numpy())[0][ok], "block": pd.factorize(d["block_id"].to_numpy())[0][ok]}[strata_kind]
    est = weighted_auc(x, y, w0, strata)
    if draws is None:
        return est
    boots = np.array([weighted_auc(x, y, dr[ok], strata) for dr in draws])
    return est, np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5)


def column(window, f, index):
    return W[window][f].reindex(index).to_numpy()


# A: univariate screening on train blocks
draws_tr = block_draws(train["block_id"].to_numpy(), B)
rows = []
for f in FEATURES:
    for w in WINDOWS:
        x = column(w, f, train.index)
        ok = np.isfinite(x)
        raw = auc_all(x, train, "raw")
        sz, lo, hi = auc_all(x, train, "size", draws_tr)
        blk = auc_all(x, train, "block")
        rows.append({"feature": f, "window": w, "n_pos": int(train.y[ok].sum()), "n_neg": int((1 - train.y[ok]).sum()),
                     "auc_raw": raw, "auc_size_matched": sz, "ci_low": lo, "ci_high": hi, "auc_block_matched": blk})
uni = pd.DataFrame(rows)
uni["direction"] = np.where(uni["auc_size_matched"] >= 0.5, "positives higher", "positives lower")
uni["separation"] = (uni["auc_size_matched"] - 0.5).abs()
uni["ci_excludes_half"] = (uni["ci_low"] > 0.5) | (uni["ci_high"] < 0.5)
uni.to_csv(OUT / "lab_univariate_auc_train.csv", index=False)
print("\nA. top 12 by size-matched separation (train)")
print(uni.sort_values("separation", ascending=False).head(12)[["feature", "window", "auc_raw", "auc_size_matched", "ci_low", "ci_high", "auc_block_matched", "direction"]].round(3).to_string(index=False))

# B: train versus test for every band/index
# best window per feature is picked on train so it is optimistic; the four fixed windows are the fair comparison
draws_te = block_draws(test["block_id"].to_numpy(), B)
best = uni.sort_values("separation", ascending=False).groupby("feature").head(1).copy()
FIXED = ["early", "summer", "late", "season"]
best_of = dict(zip(best["feature"], best["window"]))
pairs = sorted({(f, best_of[f]) for f in FEATURES} | {(f, w) for f in FEATURES for w in FIXED})
rows = []
for f, w in pairs:
    is_best = best_of[f] == w
    r = uni[(uni.feature == f) & (uni.window == w)].iloc[0]
    sz, lo, hi = auc_all(column(w, f, test.index), test, "size", draws_te)
    up = r.auc_size_matched >= 0.5
    flip = (lambda v: v) if up else (lambda v: 1 - v)
    rows.append({"feature": f, "window": w, "best_window_on_train": is_best, "fixed_window": w in FIXED, "direction_on_train": r.direction,
                 "train_auc_oriented": flip(r.auc_size_matched), "train_ci_low": min(flip(r.ci_low), flip(r.ci_high)), "train_ci_high": max(flip(r.ci_low), flip(r.ci_high)),
                 "test_auc_oriented": flip(sz), "test_ci_low": min(flip(lo), flip(hi)), "test_ci_high": max(flip(lo), flip(hi))})
bt = pd.DataFrame(rows)
bt["train_ci_excludes_half"] = bt["train_ci_low"] > 0.5
bt["test_same_direction"] = bt["test_auc_oriented"] > 0.5
bt["test_ci_excludes_half"] = bt["test_ci_low"] > 0.5
bt = bt.sort_values(["best_window_on_train", "train_auc_oriented"], ascending=[False, False])
bt.to_csv(OUT / "lab_train_vs_test.csv", index=False)
print("\nB. train vs test (AUC oriented to the train direction, 0.5 = nothing)")
print(bt[bt["best_window_on_train"]].round(3).to_string(index=False))
fx = bt[bt["fixed_window"] & bt["train_ci_excludes_half"]]
print(f"   fixed windows: of {len(fx)} pairs with train interval above 0.5, "
      f"{int(fx['test_same_direction'].sum())} keep their direction on test and {int(fx['test_ci_excludes_half'].sum())} have a test interval above 0.5")

# C: single image (what the SQ3 baseline sees)
sg = single.merge(lab[["y", "stratum", "block_id", "split"]], left_on="id", right_index=True)
rows = []
for anchor, g in sg[sg["split"] == "train"].groupby("anchor"):
    g = g.reset_index(drop=True)
    n_years = g.groupby("id")["year"].transform("size")
    wt = 1.0 / n_years.to_numpy()                       # one vote per piece, whatever the number of years
    strat = pd.factorize(g["stratum"].to_numpy())[0]
    ub, inv = np.unique(g["block_id"].to_numpy(), return_inverse=True)
    dr = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=B)[:, inv].astype(float) * wt
    for f in FEATURES:
        x = g[f].to_numpy()
        ok = np.isfinite(x)
        est = weighted_auc(x[ok], g["y"].to_numpy()[ok], wt[ok], strat[ok])
        bs = np.array([weighted_auc(x[ok], g["y"].to_numpy()[ok], d[ok], strat[ok]) for d in dr])
        rows.append({"anchor": anchor, "feature": f, "n_pos_pieces": int(g[ok & (g.y == 1)]["id"].nunique()),
                     "auc_size_matched": est, "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5)})
si = pd.DataFrame(rows)
si["direction"] = np.where(si["auc_size_matched"] >= 0.5, "positives higher", "positives lower")
si["separation"] = (si["auc_size_matched"] - 0.5).abs()
si.to_csv(OUT / "lab_single_image_auc_train.csv", index=False)
print("\nC. best single image features per anchor date (train)")
print(si.sort_values("separation", ascending=False).groupby("anchor").head(3).round(3).to_string(index=False))

# D: forward selection (structure always in)
POOL_W = ["early", "summer", "late", "season"]


def candidate_table(index):
    c = {}
    for f in FEATURES:
        for w in POOL_W:
            c[f"{f}|{w}"] = column(w, f, index)
        c[f"{f}|summer-early"] = column("summer", f, index) - column("early", f, index)
        c[f"{f}|late-summer"] = column("late", f, index) - column("summer", f, index)
    return pd.DataFrame(c, index=index)


def structure(d):
    area = (d["kind"] == "area").to_numpy(float)
    ls = np.log10(d["size_m"].to_numpy(float))
    return np.column_stack([area, ls, area * ls])


POOL_TR, POOL_TE = candidate_table(train.index), candidate_table(test.index)
S_TR, S_TE = structure(train), structure(test)
y_tr, y_te = train["y"].to_numpy(), test["y"].to_numpy()
strat_tr, strat_te = pd.factorize(train["stratum"].to_numpy())[0], pd.factorize(test["stratum"].to_numpy())[0]
fold = train["cv_fold"].to_numpy()
med = POOL_TR.median()


def design(pool, S, cols):
    X = pool[cols].fillna(med[cols]).to_numpy() if cols else np.empty((len(pool), 0))
    return np.column_stack([S, X])


def make_model(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def cv_auc(cols, C=1.0):
    """out-of-fold AUC over the spatial folds"""
    X = design(POOL_TR, S_TR, cols)
    oof = np.zeros(len(y_tr))
    for k in np.unique(fold):
        a, b = fold != k, fold == k
        oof[b] = make_model(C).fit(X[a], y_tr[a]).predict_proba(X[b])[:, 1]
    return roc_auc_score(y_tr, oof)


base_raw = cv_auc([])
print(f"\nD. structure only: cross-validated AUC {base_raw:.3f}")
chosen, steps = [], [{"step": 0, "added": "(structure only)", "cv_auc": base_raw, "gain": np.nan}]
cur = base_raw
for step in range(1, MAX_STEPS + 1):
    scores = {c: cv_auc(chosen + [c]) for c in POOL_TR.columns if c not in chosen}
    top = max(scores, key=scores.get)
    gain = scores[top] - cur
    steps.append({"step": step, "added": top, "cv_auc": scores[top], "gain": gain})
    print(f"  step {step}: + {top:18s} cv AUC {scores[top]:.3f} (gain {gain:+.4f})")
    if gain < MIN_GAIN:
        break
    chosen.append(top)
    cur = scores[top]
pd.DataFrame(steps).to_csv(OUT / "lab_forward_selection.csv", index=False)

# E: chosen set versus structure only versus everything, on the test blocks
def test_auc(model, cols, d_draws):
    Xtr, Xte = design(POOL_TR, S_TR, cols), design(POOL_TE, S_TE, cols)
    p = model.fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
    est_raw = roc_auc_score(y_te, p)
    est_m = weighted_auc(p, y_te, np.ones(len(y_te)), strat_te)
    boots_m = np.array([weighted_auc(p, y_te, d, strat_te) for d in d_draws])
    boots_r = np.array([weighted_auc(p, y_te, d, np.zeros(len(p), int)) for d in d_draws])
    return p, est_raw, np.nanpercentile(boots_r, [2.5, 97.5]), est_m, np.nanpercentile(boots_m, [2.5, 97.5])


sets = {"structure only": ([], 1.0), f"chosen set ({len(chosen)} features)": (chosen, 1.0), f"all {POOL_TR.shape[1]} candidates": (list(POOL_TR.columns), 0.05)}
if chosen:
    top_single = chosen[0]
    sets[f"first pick only ({top_single})"] = ([top_single], 1.0)
rows, preds = [], {}
for name, (cols, C) in sets.items():
    p, r, rci, m, mci = test_auc(make_model(C), cols, draws_te)
    preds[name] = p
    rows.append({"model": name, "n_features": len(cols), "test_auc_raw": r, "raw_ci_low": rci[0], "raw_ci_high": rci[1],
                 "test_auc_size_matched": m, "matched_ci_low": mci[0], "matched_ci_high": mci[1]})
cmp_ = pd.DataFrame(rows)
# difference to structure only, same draws
names = list(preds)
diff_rows = []
for name in names[1:]:
    est = weighted_auc(preds[name], y_te, np.ones(len(y_te)), np.zeros(len(y_te), int)) - weighted_auc(preds[names[0]], y_te, np.ones(len(y_te)), np.zeros(len(y_te), int))
    bs = np.array([weighted_auc(preds[name], y_te, d, np.zeros(len(y_te), int)) - weighted_auc(preds[names[0]], y_te, d, np.zeros(len(y_te), int)) for d in draws_te])
    diff_rows.append({"model": name, "raw_auc_minus_structure_only": est, "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5),
                      "share_of_draws_above_0": float((bs > 0).mean())})
cmp_.to_csv(OUT / "lab_model_comparison_test.csv", index=False)
pd.DataFrame(diff_rows).to_csv(OUT / "lab_model_difference_test.csv", index=False)
print("\nE. test blocks")
print(cmp_.round(3).to_string(index=False))
print(pd.DataFrame(diff_rows).round(3).to_string(index=False))

# F: robustness for the best bands/indices and a positive control
top_feats = list(best.sort_values("separation", ascending=False).head(5)["feature"])
top_win = dict(zip(best["feature"], best["window"]))

# per species: pieces with exactly one target species vs all negatives (train + test, descriptive only)
rows = []
negs = lab[lab["y"] == 0]
for sp in ["Hydrocotyle ranunculoides", "Ludwigia", "Crassula helmsii"]:
    d = pd.concat([lab[(lab["y"] == 1) & (lab["species"] == sp)], negs])
    for f in top_feats:
        est, lo, hi = auc_all(column(top_win[f], f, d.index), d, "size", block_draws(d["block_id"].to_numpy(), 200))
        rows.append({"species": sp, "feature": f, "window": top_win[f], "n_positive_pieces": int(d["y"].sum()), "auc_size_matched": est, "ci_low": lo, "ci_high": hi})
pd.DataFrame(rows).to_csv(OUT / "lab_robustness_species.csv", index=False)

# per year (summer window of that year), all labelled pieces
ly = yearly.merge(lab[["y", "stratum", "block_id"]], left_on="id", right_index=True)
rows = []
for yr, g in ly.groupby("year"):
    for f in top_feats:
        rows.append({"year": int(yr), "feature": f, "n_pos_pieces": int(g[g.y == 1]["id"].nunique()),
                     "auc_size_matched": auc_all(g[f].to_numpy(), g.reset_index(drop=True), "size")})
pd.DataFrame(rows).to_csv(OUT / "lab_robustness_year_summer.csv", index=False)

# per 5 km block, does the train direction hold? (>= 5 pos and >= 5 neg)
rows = []
for bid, g in lab.groupby("block_id"):
    if g["y"].sum() >= 5 and (1 - g["y"]).sum() >= 5:
        for f in top_feats:
            rows.append({"block_id": bid, "split": g["split"].iloc[0], "n_pos": int(g["y"].sum()), "n_neg": int((1 - g["y"]).sum()), "feature": f,
                         "window": top_win[f], "auc_size_matched": auc_all(column(top_win[f], f, g.index), g, "size")})
pb = pd.DataFrame(rows)
pb["direction_on_train"] = pb["feature"].map(best.set_index("feature")["direction"])
pb["auc_oriented"] = np.where(pb["direction_on_train"] == "positives higher", pb["auc_size_matched"], 1 - pb["auc_size_matched"])
pb.to_csv(OUT / "lab_robustness_per_block.csv", index=False)
print("\nF. per block: share of blocks that keep the train direction")
print(pb.groupby(["feature", "split"]).agg(blocks=("block_id", "nunique"), share_same_direction=("auc_oriented", lambda v: float((v > 0.5).mean())),
                                           median_auc_oriented=("auc_oriented", "median")).round(2).to_string())

# by water type, summer window, all labelled pieces (descriptive)
rows = []
groups = {"lines (ditches, canals)": lab["kind"] == "line", "areas, sqrt(area) < 50 m": (lab["kind"] == "area") & (lab["size_m"] < 50),
          "areas, sqrt(area) >= 50 m": (lab["kind"] == "area") & (lab["size_m"] >= 50)}
for gname, m in groups.items():
    d = lab[m]
    for f in FEATURES:
        rows.append({"water_type": gname, "feature": f, "window": "summer", "n_pos": int(d["y"].sum()), "n_neg": int((1 - d["y"]).sum()),
                     "auc_size_matched": auc_all(column("summer", f, d.index), d, "size")})
pd.DataFrame(rows).to_csv(OUT / "lab_robustness_by_water_type.csv", index=False)

# year-matched positives, summer window of that year (needs unit_year_positives.csv from label_units.py)
yp_file = label_file().parent / "unit_year_positives.csv"
if yp_file.exists():
    yp = pd.read_csv(yp_file)
    hit = set(zip(yp["unit_id"], yp["year"]))
    d = ly[(ly["y"] == 0) | pd.Series([(i, y) in hit for i, y in zip(ly["id"], ly["year"])], index=ly.index)].reset_index(drop=True)
    wt = 1.0 / d.groupby("id")["year"].transform("size").to_numpy()
    st = pd.factorize(d["stratum"].to_numpy())[0]
    rows = []
    for f in FEATURES:
        x = d[f].to_numpy()
        ok = np.isfinite(x)
        rows.append({"feature": f, "positive_unit_years": int(d[d.y == 1].shape[0]), "auc_size_matched_year_matched": weighted_auc(x[ok], d["y"].to_numpy()[ok], wt[ok], st[ok])})
    pd.DataFrame(rows).to_csv(OUT / "lab_robustness_year_matched_labels.csv", index=False)

# unlabelled as negatives (dirty, some of them have the plants)
unl = units[units["label"] == "unlabelled"]
d = pd.concat([lab[(lab["y"] == 1) & (lab["split"] == "train")], unl[unl["split"] == "train"].assign(y=0)])
rows = [{"feature": f, "window": top_win[f], "auc_size_matched_vs_unlabelled": auc_all(column(top_win[f], f, d.index), d, "size"),
         "auc_size_matched_vs_surveyed": float(uni[(uni.feature == f) & (uni.window == top_win[f])]["auc_size_matched"].iloc[0])} for f in top_feats]
pd.DataFrame(rows).to_csv(OUT / "lab_robustness_unlabelled_negatives.csv", index=False)

# sanity check: open water vs vegetation should separate clearly
ow = units[units["ref_class"].isin(["open_water", "other_vegetation"])].copy()
ow["y"] = (ow["ref_class"] == "open_water").astype(int)
inv = units[units["ref_class"].isin(["invasive", "open_water"])].copy()
inv["y"] = (inv["ref_class"] == "open_water").astype(int)
rows = []
for f in FEATURES:
    x1, x2 = column("season", f, ow.index), column("season", f, inv.index)
    rows.append({"feature": f, "auc_open_water_vs_other_vegetation": auc_all(x1, ow, "raw"), "auc_open_water_vs_invasive": auc_all(x2, inv, "raw")})
pc = pd.DataFrame(rows)
pc["direction"] = np.where(pc["auc_open_water_vs_other_vegetation"] >= 0.5, "open water higher", "open water lower")
pc.to_csv(OUT / "lab_positive_control_open_water.csv", index=False)
print("\nF. sanity check (season window): open water vs other vegetation")
print(pc.sort_values("auc_open_water_vs_other_vegetation", key=lambda s: (s - 0.5).abs(), ascending=False).head(6).round(3).to_string(index=False))
print("   (near 0 or 1 = big difference; invasive vs other vegetation gives 0.5-0.7)")

# G: redundancy
cm = pd.DataFrame({f: column("season", f, lab.index) for f in FEATURES}).corr(method="spearman")
cm.to_csv(OUT / "lab_feature_correlation_season.csv")
groups, seen = [], set()
for f in FEATURES:
    if f in seen:
        continue
    grp = {f}
    grew = True
    while grew:
        grew = False
        for g in list(grp):
            for h in FEATURES:
                if h not in grp and abs(cm.loc[g, h]) >= 0.9:
                    grp.add(h)
                    grew = True
    seen |= grp
    groups.append(sorted(grp))
pd.DataFrame({"group": range(1, len(groups) + 1), "features": [", ".join(g) for g in groups]}).to_csv(OUT / "lab_feature_groups_rho90.csv", index=False)
print("\nG. groups with |spearman| >= 0.9 (season):")
for g in groups:
    print("  ", ", ".join(g))

# hand-off to SQ3
bs = uni.sort_values("separation", ascending=False).iloc[0]
bsi = si.sort_values("separation", ascending=False).iloc[0]
hand = [{"item": "best_single_feature_window_median", "value": f"{bs.feature}|{bs.window}", "detail": f"{bs.direction}; train size-matched AUC {bs.auc_size_matched:.3f} [{bs.ci_low:.3f}, {bs.ci_high:.3f}]"},
        {"item": "best_single_image_feature", "value": f"{bsi.feature}|{bsi.anchor}", "detail": f"{bsi.direction}; train size-matched AUC {bsi.auc_size_matched:.3f} [{bsi.ci_low:.3f}, {bsi.ci_high:.3f}]"}]
hand += [{"item": f"chosen_feature_{i}", "value": c, "detail": "forward selection, structure of the water piece always included"} for i, c in enumerate(chosen, 1)]
pd.DataFrame(hand).to_csv(OUT / "sq2_selected_features.csv", index=False)
print("\nfor SQ3:")
print(pd.DataFrame(hand).to_string(index=False))
