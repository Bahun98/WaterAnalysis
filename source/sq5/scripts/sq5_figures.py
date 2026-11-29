"""SQ5 figures. Run after sq5_metrics.py and sq5_fairness.py. Writes out/figures (override with SQ5_FIGURE_DIR; SQ5_FIGURE_NUMBERS=0 drops "Figure N." from titles).
  figure1_cost_effectiveness.png   share of positives found against share of effort checked, with the best and worst possible ranking (fixed split and LOBO)
  figure2_two_views.png            accuracy of the top-K call against doing nothing, next to the share found at 20 % effort
  figure3_coverage.png             share of positives found at 20 % effort per size class (blue) against the class's share of the network effort (grey)
"""
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sq5_common import METHODS, OUT, curve_of, load_scheme

FIG = Path(os.environ.get("SQ5_FIGURE_DIR", OUT / "figures"))
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "savefig.facecolor": "#fcfcfb", "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK})
COL = {"T1": (INK, "-", 2.2), "S0": (MUTED, ":", 1.8), "RF_m": (BLUE, "-", 1.8), "GB_m": (ORANGE, "-", 1.4), "NN_m": (VIOLET, "-", 1.8)}
NAME = dict(METHODS)
SHORT = {"T1": "Threshold (baseline)", "S0": "Structure only", "RF_m": "Random forest", "GB_m": "Gradient boosting", "NN_m": "Temporal CNN"}


def T(title):
    return title if os.environ.get("SQ5_FIGURE_NUMBERS", "1") != "0" else re.sub(r"^Figure [A-Z]?\d+\. ", "", title)


SCH = [("fixed", "Fixed split: 38 test blocks"), ("lobo", "Leave-one-block-out: 18 blocks")]
# ---- figure 1
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
for ax, (sch, ttl) in zip(axes, SCH):
    p = load_scheme(sch, "background")
    for k in ("T1", "S0", "RF_m", "GB_m", "NN_m"):
        c = curve_of(p, p[k].to_numpy())
        col, ls, lw = COL[k]
        ax.plot(c.x, c.f, color=col, ls=ls, lw=lw, label=SHORT[k])
    ax.plot(c.bx, c.bf, color=AQUA, lw=1.2, ls="--", label="Best possible ranking")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="-.", label="Random order")
    ax.axvline(0.2, color="#c3c2b7", lw=0.8)
    ax.axhline(0.8, color="#c3c2b7", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(T(f"Figure 1{'a' if sch == 'fixed' else 'b'}. {ttl}"), fontsize=9)
    ax.set_xlabel("share of the effort checked (ditch length or 4 x sqrt(area))")
axes[0].set_ylabel("share of positives found")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "figure1_cost_effectiveness.png", dpi=200)
plt.close(fig)

# ---- figure 2
R = pd.read_csv(OUT / "metrics" / "metrics_all.csv")
R = R[R["train_set"] == "background"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
ks = [k for k, _ in METHODS]
for j, (sch, mk, col) in enumerate((("fixed", "o", BLUE), ("lobo", "s", ORANGE))):
    r = R[R["scheme"] == sch].set_index("method").loc[ks]
    x = np.arange(len(ks)) + (j - 0.5) * 0.25
    axes[0].plot(x, r["accuracy_topK"] * 100, mk, color=col, ms=6, label="Fixed split" if sch == "fixed" else "Leave-one-block-out")
    axes[0].hlines(r["accuracy_predict_none"].iloc[0] * 100, -0.4, len(ks) - 0.6, color=col, lw=1, ls=":")
    axes[1].plot([x, x], [r["found_20_lo"], r["found_20_hi"]], color=col, lw=1.8)
    axes[1].plot(x, r["found_20"], mk, color=col, ms=6)
axes[0].set_title(T("Figure 2a. Accuracy of the top-K call (dotted: call nothing positive)"), fontsize=9)
axes[0].set_ylabel("accuracy over the network (%)")
axes[0].set_ylim(90, 100)
axes[1].set_title(T("Figure 2b. Share of positives found at 20 % effort"), fontsize=9)
axes[1].set_ylabel("share found (95 % interval)")
axes[1].axhline(0.2, color=INK, lw=0.8, ls=":")
for ax in axes:
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([SHORT[k].replace(" ", "\n", 1) for k in ks], fontsize=8)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "figure2_two_views.png", dpi=200)
plt.close(fig)

# ---- figure 3
G = pd.read_csv(OUT / "fairness" / "groups_at_20.csv")
order = ["<=3", "3-6", "<30", "30-50", "50-100", ">=100"]
lab = {"<=3": "ditch\n<= 3 m", "3-6": "ditch\n3-6 m", "<30": "pond\n< 30", "30-50": "pond\n30-50", "50-100": "pond\n50-100", ">=100": "pond\n>= 100"}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
for ax, (sch, ttl) in zip(axes, SCH):
    g = G[(G["scheme"] == sch) & (G["method"] == "RF_m") & (G["group_by"] == "size class")].set_index("group").loc[order]
    x = np.arange(len(order))
    ax.bar(x - 0.2, g["positives_found"] * 100, 0.38, color=BLUE, label="Ranking as it is (top 20 % of the network)")
    ax.bar(x + 0.2, g["share_of_network_effort"] * 100, 0.38, color="#c3c2b7", label="Share of the network effort in the class")
    ax.axhline(g["overall_found"].iloc[0] * 100, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([lab[o] for o in order], fontsize=8)
    ax.set_title(T(f"Figure 3{'a' if sch == 'fixed' else 'b'}. {ttl}"), fontsize=9)
axes[0].set_ylabel("% (bars) of positives found / of effort")
axes[0].set_ylim(0, 100)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "figure3_coverage.png", dpi=200)
plt.close(fig)
print("figures in", FIG)
