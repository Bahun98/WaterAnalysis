"""SQ5 Showroom (ethical check, the part that can be computed): does the ranking unfairly deprioritise some places?

For the ranking of one method (default RF_m trained on the background sample, the SQ3 working model) and the baseline, at 20 % effort:
  by group     share of the effort the ranking spends on the group, against the group's share of the network, and the share of the group's
               positives that are found. Groups: water kind (ditch / pond or lake), size class, target species, and how well a positive was
               documented (one target record, two or more, ambiguous match)
  by block     fixed split only (one model, so scores are comparable between blocks): share of each held-out block's own effort that lands in the
               top 20 % and the share of its positives found
  missed       the positives that stay outside the top 20 % effort: how they differ from the found ones

A group is flagged when its share of positives found is below half of the overall share found and it has at least 10 positives.
Reads the SQ3 predictions; writes out/fairness/*.csv and fairness_report.txt
Run:  python scripts/sq5_fairness.py [--method RF_m] [--effort 0.20]
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from sq5_common import OUT, SQ3, load_scheme, units
from sq3_common import find

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--method", default="RF_m")
ap.add_argument("--effort", type=float, default=0.20)
args = ap.parse_args()
F = OUT / "fairness"
F.mkdir(parents=True, exist_ok=True)
log = []

meta = pd.read_csv(find("out/labels_v3/unit_labels.csv"), usecols=["unit_id", "n_ambiguous", "n_target_records"]).rename(columns={"unit_id": "id"})


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def selected(p, score, share):
    """Pieces inside the top `share` of the weighted effort (the last piece that crosses the line is included)."""
    o = np.argsort(-score, kind="stable")
    ce = np.cumsum((p["effort_m"].to_numpy() * p["wt"].to_numpy())[o]) / (p["effort_m"].to_numpy() * p["wt"].to_numpy()).sum()
    sel = np.zeros(len(p), bool)
    sel[o[: np.searchsorted(ce, share, side="left") + 1]] = True
    return sel


def group_table(p, sel, by, name):
    e = p["effort_m"].to_numpy() * p["wt"].to_numpy()
    rows = []
    for g, d in p.groupby(by, dropna=False):
        i = d.index.to_numpy()
        pos = d["y"].to_numpy() == 1
        rows.append({"group_by": name, "group": g, "n_positives": int(pos.sum()), "share_of_network_effort": e[i].sum() / e.sum(),
                     "share_of_selected_effort": e[i][sel[i]].sum() / e[sel].sum(),
                     "share_of_group_effort_selected": e[i][sel[i]].sum() / max(e[i].sum(), 1e-9),
                     "positives_found": float(sel[i][pos].mean()) if pos.any() else np.nan})
    return pd.DataFrame(rows)


def selected_within(p, score, share, by):
    """Top `share` of the effort inside every group of `by` (each group gets the same share of its own effort)."""
    sel = np.zeros(len(p), bool)
    for _, d in p.groupby(by):
        i = d.index.to_numpy()
        sel[i] = selected(d.reset_index(drop=True), score[i], share)
    return sel


allg, missed_rows, mitig = [], [], []
for scheme in ("fixed", "lobo"):
    p = load_scheme(scheme, "background").merge(meta, on="id", how="left")
    p["n_ambiguous"] = p["n_ambiguous"].fillna(0)
    p["n_target_records"] = p["n_target_records"].fillna(0)
    p = p.reset_index(drop=True)
    p["documented"] = np.where(p["y"] == 0, "no positive", np.where(p["n_ambiguous"] > 0, "positive, ambiguous match",
                                                                   np.where(p["n_target_records"] >= 2, "positive, 2+ records", "positive, 1 record")))
    p["species_group"] = np.where(p["y"] == 1, p["species"], "no positive")
    for key in (args.method, "T1"):
        sc = p[key].to_numpy()
        sel = selected(p, sc, args.effort)
        overall = float(sel[p["y"].to_numpy() == 1].mean())
        for by, nm in (("kind", "water kind"), ("size_class", "size class"), ("species_group", "target species (positives only)"), ("documented", "how well documented")):
            d = p if by not in ("species_group", "documented") else p[p["y"] == 1].reset_index(drop=True)
            dsel = sel if by not in ("species_group", "documented") else sel[(p["y"] == 1).to_numpy()]
            t = group_table(d, dsel, by, nm)
            t["scheme"], t["method"], t["overall_found"] = scheme, key, overall
            if by in ("species_group", "documented"):        # among positives only the network shares are not meaningful
                t["share_of_network_effort"] = t["share_of_selected_effort"] = t["share_of_group_effort_selected"] = np.nan
            t["flag"] = (t["n_positives"] >= 10) & (t["positives_found"] < 0.5 * overall)
            allg.append(t)
        if key == args.method:
            pos_ = (p["y"] == 1).to_numpy()
            for by in ("size_class", "kind"):
                ss = selected_within(p, sc, args.effort, by)
                row = {"scheme": scheme, "rule": f"top 20 % inside every {by}", "found_overall": float(ss[pos_].mean())}
                for g, d in p[pos_].groupby(by):
                    row[f"found_{g}"] = float(ss[d.index.to_numpy()].mean())
                mitig.append(row)
            row = {"scheme": scheme, "rule": "top 20 % of the whole network (as ranked)", "found_overall": overall}
            for g, d in p[pos_].groupby("size_class"):
                row[f"found_{g}"] = float(sel[d.index.to_numpy()].mean())
            mitig.append(row)
        if scheme == "fixed" and key == args.method:
            e = p["effort_m"].to_numpy() * p["wt"].to_numpy()
            bl = []
            for b, d in p.groupby("block_id"):
                i = d.index.to_numpy()
                pos = d["y"].to_numpy() == 1
                bl.append({"block_id": b, "n_positives": int(pos.sum()), "share_of_block_effort_selected": e[i][sel[i]].sum() / e[i].sum(),
                           "positives_found": float(sel[i][pos].mean()) if pos.any() else np.nan})
            pd.DataFrame(bl).to_csv(F / "per_block_fixed.csv", index=False)
            nb = pd.DataFrame(bl)
            say(f"\nFixed split, {key}: {int((nb['share_of_block_effort_selected'] < 0.05).sum())} of {len(nb)} held-out blocks get less than 5 % of their own effort selected "
                f"({int(nb.loc[nb['share_of_block_effort_selected'] < 0.05, 'n_positives'].sum())} of {int(nb['n_positives'].sum())} positives lie in them)")
            say(f"Fixed split, {key}, selected effort per held-out block: min {min(x['share_of_block_effort_selected'] for x in bl):.2f}, "
                f"median {np.median([x['share_of_block_effort_selected'] for x in bl]):.2f}, max {max(x['share_of_block_effort_selected'] for x in bl):.2f}")
        if key == args.method:
            pos = p[p["y"] == 1].copy()
            pos["found"] = sel[(p["y"] == 1).to_numpy()]
            for c in ("size_m", "n_target_records", "n_ambiguous"):
                missed_rows.append({"scheme": scheme, "variable": c, "found_median": pos.loc[pos["found"], c].median(), "missed_median": pos.loc[~pos["found"], c].median(),
                                    "found_mean": pos.loc[pos["found"], c].mean(), "missed_mean": pos.loc[~pos["found"], c].mean(),
                                    "n_found": int(pos["found"].sum()), "n_missed": int((~pos["found"]).sum())})
            pos["any_ambiguous"] = pos["n_ambiguous"] > 0
            missed_rows.append({"scheme": scheme, "variable": "share ambiguous", "found_mean": pos.loc[pos["found"], "any_ambiguous"].mean(),
                                "missed_mean": pos.loc[~pos["found"], "any_ambiguous"].mean(), "n_found": int(pos["found"].sum()), "n_missed": int((~pos["found"]).sum())})
G = pd.concat(allg)
G.to_csv(F / "groups_at_20.csv", index=False)
pd.DataFrame(missed_rows).to_csv(F / "missed_vs_found.csv", index=False)
for (s, k), g in G.groupby(["scheme", "method"]):
    say(f"\n=== {s} / {k}: overall share of positives found at {int(args.effort * 100)} % effort = {g['overall_found'].iloc[0]:.3f}")
    say(g[["group_by", "group", "n_positives", "share_of_network_effort", "share_of_selected_effort", "positives_found", "flag"]].round(3).to_string(index=False))
M = pd.DataFrame(mitig)
M.to_csv(F / "mitigation_within_class.csv", index=False)
say("\nWhat a rule 'check the top 20 % inside every class' does (" + args.method + "):")
say(M.round(3).to_string(index=False))
say("\nMissed vs found positives (" + args.method + "):")
say(pd.DataFrame(missed_rows).round(2).to_string(index=False))
(F / "fairness_report.txt").write_text("\n".join(log))
