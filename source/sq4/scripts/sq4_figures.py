"""SQ4 figures. Run after sq4_audit.py and sq4_showroom.py. Writes out/figures (override with SQ4_FIGURE_DIR; SQ4_FIGURE_NUMBERS=0 drops "Figure N." from the titles).
  figure1_label_audit.png        records behind the positives and the surveyed negatives, ambiguity and the 10 m rule
  figure2_label_variants.png     paired differences to variant A: AUC (ranking view) and share found at 20 % effort (network view), fixed split and LOBO
  figure3_validation_schemes.png the same model validated with random pieces, whole blocks, buffered blocks, and the two SQ3 schemes
"""
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sq4_common import OUT, VARIANTS, units

SHOW, AUD = OUT / "showroom", OUT / "audit"
FIG = Path(os.environ.get("SQ4_FIGURE_DIR", OUT / "figures"))
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "savefig.facecolor": "#fcfcfb", "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK})


def T(title):
    return title if os.environ.get("SQ4_FIGURE_NUMBERS", "1") != "0" else re.sub(r"^Figure [A-Z]?\d+\. ", "", title)


# ---- figure 1
a = pd.read_csv(AUD / "label_audit.csv")
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1), gridspec_kw={"width_ratios": [1.1, 1.1, 1.1]})
g = a[a["item"] == "positives by number of target records"]
ax[0].bar(g["group"], g["share"] * 100, color=BLUE)
ax[0].set_title(T("Figure 1a. Records behind a positive piece"), fontsize=9)
ax[0].set_ylabel("share of positive pieces (%)")
ax[0].set_xlabel("target-species records in the piece")
for i, v in enumerate(g["share"] * 100):
    ax[0].text(i, v + 1, f"{v:.0f}", ha="center", color=MUTED)
g = a[a["item"] == "surveyed negatives by number of other records"]
ax[1].bar(g["group"], g["share"] * 100, color=AQUA)
ax[1].set_title(T("Figure 1b. Records behind a surveyed negative"), fontsize=9)
ax[1].set_xlabel("other-plant records in the piece")
for i, v in enumerate(g["share"] * 100):
    ax[1].text(i, v + 1, f"{v:.0f}", ha="center", color=MUTED)
pos = units[units["source"] == "positive"]
labels = ["ambiguous\nmatch", "survives\n10 m rule", "single\nrecord"]
vals = [(pos["n_ambiguous"] > 0).mean(), pos["strict10"].mean(), (pos["n_target_records"] == 1).mean()]
ax[2].bar(labels, np.array(vals) * 100, color=[ORANGE, VIOLET, GREY])
ax[2].set_title(T("Figure 1c. How reliable is a positive?"), fontsize=9)
ax[2].set_ylabel("share of positive pieces (%)")
for i, v in enumerate(vals):
    ax[2].text(i, v * 100 + 1, f"{v * 100:.0f}", ha="center", color=MUTED)
for x in ax:
    x.set_ylim(0, 100)
fig.tight_layout()
fig.savefig(FIG / "figure1_label_audit.png", dpi=200)
plt.close(fig)

# ---- figure 2
R = pd.read_csv(SHOW / "label_variants.csv")
R = R[R["set"] == "all"]
SHORT = {"B": "B  unambiguous positives only", "C": "C  positives with 2+ records", "G": "G  positives within 10 m only", "D": "D  surveyed + background negatives",
         "E": "E  surveyed negatives only", "F": "F  well-surveyed negatives only"}
keys = [k for k in VARIANTS if k != "A"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (col, ttl, xl) in zip(axes, (("auc_minus_A", "Figure 2a. Ranking view: AUC, difference to A", "AUC difference (positives vs surveyed negatives)"),
                                      ("found_20_minus_A", "Figure 2b. Network view: found at 20 %, difference to A", "difference in share of positives found at 20 % effort"))):
    for j, (sch, col_, mk) in enumerate((("fixed", BLUE, "o"), ("lobo", ORANGE, "s"))):
        for i, k in enumerate(keys):
            r = R[(R["scheme"] == sch) & (R["key"] == k)].iloc[0]
            y = i + (j - 0.5) * 0.28
            ax.plot([r[col + "_lo"], r[col + "_hi"]], [y, y], color=col_, lw=1.6, alpha=0.8)
            ax.plot(r[col], y, mk, color=col_, ms=5.5, label=("Fixed split" if sch == "fixed" else "Leave-one-block-out") if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([SHORT[k] for k in keys], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(T(ttl), fontsize=9)
    ax.set_xlabel(xl)
axes[0].legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "figure2_label_variants.png", dpi=200)
plt.close(fig)

# ---- figure 3
V = pd.read_csv(SHOW / "validation_schemes.csv")
order = ["vs_random", "vs_block", "vs_buffer", "fixed (test blocks)", "lobo (test blocks)"]
names = {"vs_random": "5 folds of\nrandom pieces", "vs_block": "5 folds of\n5 km blocks", "vs_buffer": "5 folds of blocks,\nneighbours left out",
         "fixed (test blocks)": "SQ3 fixed split\n(38 blocks)", "lobo (test blocks)": "SQ3 leave-one-\nblock-out"}
V = V.set_index("scheme").loc[order]
cols = [GREY, BLUE, VIOLET, BLUE, ORANGE]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, (c, ttl, yl) in zip(axes, (("auc", "Figure 3a. Ranking view (AUC)", "AUC, positives vs surveyed negatives"),
                                   ("found_20", "Figure 3b. Network view (share found at 20 % effort)", "share of positives found at 20 % effort"))):
    for i, (s, r) in enumerate(V.iterrows()):
        ax.plot([i, i], [r[c + "_lo"], r[c + "_hi"]], color=cols[i], lw=2)
        ax.plot(i, r[c], "o", color=cols[i], ms=6)
        ax.text(i + 0.08, r[c], f"{r[c]:.2f}", fontsize=8, color=MUTED, va="center")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[s] for s in order], fontsize=7)
    ax.set_title(T(ttl), fontsize=9)
    ax.set_ylabel(yl)
axes[0].axhline(0.5, color=INK, lw=0.8, ls=":")
axes[1].axhline(0.2, color=INK, lw=0.8, ls=":")
fig.tight_layout()
fig.savefig(FIG / "figure3_validation_schemes.png", dpi=200)
plt.close(fig)
print("figures in", FIG)
