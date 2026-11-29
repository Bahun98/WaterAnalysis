"""SQ4 field-data audit (a check on the labels themselves): how sparse and how imprecise are the NDFF-based labels?

Reads the SQ3 unit table (the 6,511 pieces with data) and the label table of the data preparation (records per unit, ambiguous matches).
Writes out/audit/*.csv and audit_report.txt. Nothing is trained here.
  sparsity      share of all water pieces that carry any label, records per positive, positives per 5 km block
  imprecision   share of positives whose record could belong to more than one water piece (ambiguous match); share that survive a 10 m rule
  documentation how many other-plant records a surveyed negative rests on (the weaker, the more likely a miss)
  clustering    how much of the positive set sits in few blocks (what a random validation split would leak)
Run:  python scripts/sq4_audit.py
"""
import numpy as np
import pandas as pd

from sq4_common import OUT, pop, units

A = OUT / "audit"
A.mkdir(parents=True, exist_ok=True)
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


pos = units[units["source"] == "positive"]
sv = units[units["source"] == "surveyed_negative"]
n_unl = int(pop["N"].sum())
n_all = len(units[units["source"] != "background"]) + n_unl
say(f"Water pieces with data: {len(units)} sampled pieces = {len(pos)} positives + {len(sv)} surveyed negatives + {int((units['source'] == 'background').sum())} background pieces "
    f"(background stands for {n_unl} unlabelled pieces)")
say(f"Share of all pieces that carry an NDFF-based label: {(len(pos) + len(sv)) / n_all:.3%} (positives {len(pos) / n_all:.3%}); the rest ({n_unl / n_all:.1%}) is unlabelled, not negative")

rows = []
b = pd.cut(pos["n_target_records"], [-1, 0, 1, 2, 5, 10_000], labels=["0", "1", "2", "3-5", "6+"])
say("\nTarget-species records behind a positive piece (after matching):")
t = b.value_counts().reindex(["1", "2", "3-5", "6+"]).fillna(0).astype(int)
say(t.to_string())
for k, v in t.items():
    rows.append({"item": "positives by number of target records", "group": k, "n": int(v), "share": v / len(pos)})
say(f"median records per positive: {pos['n_target_records'].median():.0f}; mean {pos['n_target_records'].mean():.1f}")
amb = pos["n_ambiguous"] > 0
say(f"\nPositives with at least one ambiguous record (more than one water piece within the record's own radius): {int(amb.sum())} of {len(pos)} = {amb.mean():.1%}")
rows.append({"item": "positives with an ambiguous record", "group": "yes", "n": int(amb.sum()), "share": float(amb.mean())})
st = pos["strict10"]
say(f"Positives that stay positive under the 10 m rule (records at most 10 m uncertain and within 10 m of the piece): {int(st.sum())} of {len(pos)} = {st.mean():.1%}")
rows.append({"item": "positives that survive the 10 m rule", "group": "yes", "n": int(st.sum()), "share": float(st.mean())})
for kind, d in pos.groupby("kind"):
    say(f"  {kind}: ambiguous {(d['n_ambiguous'] > 0).mean():.1%}, survive 10 m rule {d['strict10'].mean():.1%} (n = {len(d)})")
for sp, d in pos.groupby("species"):
    rows.append({"item": "survive 10 m rule by species", "group": sp, "n": len(d), "share": float(d["strict10"].mean())})
    rows.append({"item": "ambiguous by species", "group": sp, "n": len(d), "share": float((d["n_ambiguous"] > 0).mean())})
for sc, d in pos.groupby("size_class"):
    rows.append({"item": "ambiguous by size class", "group": sc, "n": len(d), "share": float((d["n_ambiguous"] > 0).mean())})
    rows.append({"item": "survive 10 m rule by size class", "group": sc, "n": len(d), "share": float(d["strict10"].mean())})

say("\nOther-plant records behind a surveyed negative:")
bo = pd.cut(sv["n_other_records"], [0, 1, 2, 5, 10, 10_000], labels=["1", "2", "3-5", "6-10", "11+"]).value_counts().reindex(["1", "2", "3-5", "6-10", "11+"]).fillna(0).astype(int)
say(bo.to_string())
for k, v in bo.items():
    rows.append({"item": "surveyed negatives by number of other records", "group": k, "n": int(v), "share": v / len(sv)})
say(f"share resting on 3 or more other records: {(sv['n_other_records'] >= 3).mean():.1%}")

pb = pos.groupby("block_id").size().sort_values(ascending=False)
allb = units["block_id"].nunique()
say(f"\nPositives per 5 km block: {len(pb)} of {allb} blocks hold any positive; the 10 largest blocks hold {pb.head(10).sum() / len(pos):.1%} of all positives; "
    f"largest block {pb.iloc[0]} ({pb.iloc[0] / len(pos):.1%})")
rows.append({"item": "share of positives in the 10 largest blocks", "group": "all", "n": int(pb.head(10).sum()), "share": float(pb.head(10).sum() / len(pos))})
fy = pos["first_year"].fillna(0).astype(int)
ly = pos["last_year"].fillna(0).astype(int)
say(f"Positives whose target records all come from a single year: {(fy == ly).mean():.1%}; first record 2017-2020: {fy.between(2017, 2020).mean():.1%}, 2021-2023: {fy.between(2021, 2023).mean():.1%}, 2024+: {(fy >= 2024).mean():.1%}")
say("(a positive is 'present at some time in 2017-2026'; the pixel series of SQ3 is a monthly median over 2018 to 2025, so a record from one year is matched to an image summary of several years)")
pd.DataFrame(rows).to_csv(A / "label_audit.csv", index=False)
(A / "audit_report.txt").write_text("\n".join(log))
