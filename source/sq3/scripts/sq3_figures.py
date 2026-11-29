"""SQ3 figures. Run after sq3_showroom.py. Reads out/showroom, writes out/figures (override with SQ3_FIGURE_DIR; set
SQ3_FIGURE_NUMBERS=0 to drop "Figure N." from the titles).

  figure1_area_to_check.png            share of positives found against share of effort checked (rows: fixed split and leave-one-block-out,
                                       columns: trained against the background sample and against surveyed negatives)
  figure2_auc_by_method.png            AUC (same block, same size class) per method with 95 % intervals, both schemes, both training sets
  figure3_difference_to_baseline.png   paired differences to the single-image threshold (AUC and share found at 20 % effort)
  figure4_per_block.png                leave-one-block-out: AUC per held-out block for the baseline and the three time-series models
  figure5_two_jobs.png                 AUC against share found at 20 % effort per method: what changes with the training set
"""
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from sq3_common import BASE, PRIMARY_EFFORT

SHOW = BASE / "out" / "showroom"
OUT = Path(os.environ.get("SQ3_FIGURE_DIR", BASE / "out" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)


def T(title):
    return title if os.environ.get("SQ3_FIGURE_NUMBERS", "1") != "0" else re.sub(r"^Figure [A-Z]?\d+\. ", "", title)


BLUE, ORANGE, AQUA, VIOLET, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "savefig.facecolor": "#fcfcfb", "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK})
STYLE = {  # key: (colour, line style, line width, label)
    "T1": (INK, "-", 2.2, "Threshold, single image (baseline)"),
    "T1s": (GREY, ":", 1.4, "Threshold, one random year"),
    "T1r": (GREY, "-.", 1.4, "Threshold, band re-picked per fold"),
    "T2": (GREY, "--", 1.6, "Threshold, season composite"),
    "S0": (MUTED, ":", 1.8, "Logistic, structure only"),
    "S1": (AQUA, ":", 1.6, "Logistic, structure + baseline band"),
    "L1": (AQUA, "-", 1.8, "Logistic, SQ2 hand-off set"),
    "RF_m": (BLUE, "-", 1.8, "Random forest, time series"),
    "GB_m": (ORANGE, "-", 1.8, "Gradient boosting, time series"),
    "NN_m": (VIOLET, "-", 1.8, "Temporal CNN, time series"),
    "RF_p": (BLUE, "--", 1.3, "Random forest, summary features"),
    "GB_p": (ORANGE, "--", 1.3, "Gradient boosting, summary features"),
}
SCHEMES = [("fixed", "Fixed split: 38 test blocks"), ("lobo", "Leave-one-block-out: 18 blocks")]
MODES = [("background", "Trained against the background sample"), ("surveyed", "Trained against surveyed negatives")]
THRESH = ["T1", "T1s", "T1r", "T2"]
CURVE_KEYS = ["T1", "T2", "S0", "L1", "RF_m", "GB_m", "NN_m"]
ORDER = ["T1", "T1s", "T1r", "T2", "S0", "S1", "L1", "RF_m", "GB_m", "NN_m", "RF_p", "GB_p"]
pf = f"found_{int(PRIMARY_EFFORT * 100)}"


def load(kind, scheme, mode="background"):
    f = SHOW / f"{kind}_{scheme}_{mode}.csv"
    return pd.read_csv(f) if f.exists() else None


def mode_legend(fig, extra=(), ncol=2):
    fig.legend(handles=[Line2D([0], [0], marker="o", color=MUTED, markerfacecolor=MUTED, lw=2, ms=6, label="Trained against the background sample"),
                        Line2D([0], [0], marker="o", color=MUTED, markerfacecolor="#fcfcfb", lw=2, ms=6, label="Trained against surveyed negatives")] + list(extra),
               loc="lower center", ncol=ncol, frameon=False, fontsize=8.5)


def draw_pair(ax, k, i, y_est, y_lo, y_hi, horizontal=True, src_bg=None, src_sv=None, est="auc", lo="auc_lo", hi="auc_hi"):
    """One method on a forest plot: filled marker for the background-trained model, hollow for the surveyed-negatives model."""
    c = STYLE[k][0]
    for src, dy, filled in ((src_bg, -0.14 if k not in THRESH else 0, True), (src_sv, 0.14, False)):
        if src is None or (k in THRESH and not filled):
            continue
        r = src.loc[k]
        ax.plot([r[lo], r[hi]], [i + dy, i + dy], color=c, lw=2.0, solid_capstyle="round")
        ax.plot(r[est], i + dy, "o", color=c if filled else "#fcfcfb", ms=6, mec=c, mew=1.4)


# ------------------------------------------------------------------ figure 1: area-to-check curves
fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharex=True, sharey=True)
for r, (scheme, stitle) in enumerate(SCHEMES):
    for c_, (mode, mtitle) in enumerate(MODES):
        ax = axes[r][c_]
        cur = load("curves", scheme, mode)
        if cur is None:
            ax.set_axis_off()
            continue
        ax.plot([0, 0.5], [0, 0.5], color="#c3c2b7", lw=1, ls=(0, (2, 3)))
        for key in CURVE_KEYS:
            d = cur[cur["method"] == key]
            col, ls, lw, name = STYLE[key]
            if key == "T1":
                ax.fill_between(d["effort_share"], d["ci_low"], d["ci_high"], color=col, alpha=0.10, linewidth=0)
            ax.plot(d["effort_share"], d["found"], color=col, ls=ls, lw=lw)
        ax.axvline(PRIMARY_EFFORT, color="#c3c2b7", lw=0.8)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 1)
        ax.set_title(f"{stitle}. {mtitle}", loc="left", fontsize=9)
        ax.grid(color="#e6e5e1", lw=0.6)
        if r == 1:
            ax.set_xlabel("Share of effort checked")
        if c_ == 0:
            ax.set_ylabel("Share of positive pieces found")
fig.legend(handles=[Line2D([0], [0], color=STYLE[k][0], ls=STYLE[k][1], lw=STYLE[k][2], label=STYLE[k][3]) for k in CURVE_KEYS] +
           [Line2D([0], [0], color="#c3c2b7", ls=(0, (2, 3)), lw=1, label="Random order")],
           loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.suptitle(T("Figure 1. Area-to-check curves on the held-out blocks (shaded: 95 % interval of the baseline)"),
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0.08, 1, 0.95])
fig.savefig(OUT / "figure1_area_to_check.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: AUC per method
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
for ax, (scheme, title) in zip(axes, SCHEMES):
    b_bg, b_sv = load("benchmark", scheme, "background"), load("benchmark", scheme, "surveyed")
    if b_bg is None:
        ax.set_axis_off()
        continue
    b_bg = b_bg.set_index("method")
    b_sv = b_sv.set_index("method") if b_sv is not None else None
    ys = [k for k in ORDER if k in b_bg.index]
    for i, k in enumerate(ys):
        draw_pair(ax, k, i, None, None, None, src_bg=b_bg, src_sv=b_sv)
    ax.axvline(0.5, color="#c3c2b7", lw=1)
    ax.axvline(b_bg.loc["T1", "auc"], color=INK, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([b_bg.loc[k, "label"] for k in ys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("AUC, same block and size class (0.5 = no better than chance)")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color="#e6e5e1", lw=0.6)
mode_legend(fig, [Line2D([0], [0], color=INK, lw=0.8, ls=(0, (3, 3)), label="AUC of the baseline")], ncol=3)
fig.suptitle(T("Figure 2. How well each method ranks positive above negative pieces of the same block and size class"),
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0.06, 1, 0.95])
fig.savefig(OUT / "figure2_auc_by_method.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 3: paired differences to the baseline
fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), sharey=True)
for row, (scheme, title) in zip(axes, SCHEMES):
    b_bg, b_sv = load("benchmark", scheme, "background"), load("benchmark", scheme, "surveyed")
    if b_bg is None:
        for ax in row:
            ax.set_axis_off()
        continue
    b_bg = b_bg.set_index("method")
    b_sv = b_sv.set_index("method") if b_sv is not None else None
    ys = [k for k in ORDER if k in b_bg.index and k != "T1"]
    for ax, (col, lo, hi, xl) in zip(row, [("auc_minus_T1", "auc_minus_T1_lo", "auc_minus_T1_hi", "AUC minus the baseline's AUC"),
                                           (f"{pf}_minus_T1", f"{pf}_minus_T1_lo", f"{pf}_minus_T1_hi", "Share found at 20 % effort minus the baseline's")]):
        for i, k in enumerate(ys):
            draw_pair(ax, k, i, None, None, None, src_bg=b_bg, src_sv=b_sv, est=col, lo=lo, hi=hi)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(range(len(ys)))
        ax.set_yticklabels([b_bg.loc[k, "label"] for k in ys], fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e6e5e1", lw=0.6)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel(xl)
mode_legend(fig)
fig.suptitle(T("Figure 3. Difference to the single-image threshold, with 95 % intervals from the same block draws"),
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0.04, 1, 0.95])
fig.savefig(OUT / "figure3_difference_to_baseline.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ figure 4: per block (lobo)
units = pd.read_csv(BASE / "out" / "features" / "units.csv")
for mode, tag in (("surveyed", "surveyed negatives"), ("background", "the background sample")):
    pb = load("per_block", "lobo", mode)
    if pb is None:
        continue
    npos = units[units["source"] == "positive"].groupby("block_id").size()
    blocks = [b for b in npos.sort_values(ascending=False).index if b in set(pb["block_id"])]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    show = ["T1", "RF_m", "GB_m", "NN_m"]
    off = {k: o for k, o in zip(show, [-0.27, -0.09, 0.09, 0.27])}
    for k in show:
        d = pb[pb["method"] == k].set_index("block_id")["auc"]
        for i, bk in enumerate(blocks):
            if bk in d.index:
                ax.plot(d[bk], i + off[k], "o", color=STYLE[k][0], ms=5.5, mec="#fcfcfb", mew=0.8)
    ax.axvline(0.5, color="#c3c2b7", lw=1)
    ax.set_yticks(range(len(blocks)))
    ax.set_yticklabels([f"{bk}  ({int(npos[bk])} positives)" for bk in blocks], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("AUC on the held-out block (same size class)")
    ax.grid(axis="x", color="#e6e5e1", lw=0.6)
    fig.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=STYLE[k][0], markersize=6, label=STYLE[k][3]) for k in show],
               loc="lower center", ncol=2, frameon=False, fontsize=8)
    ax.set_title(T(f"Figure 4. Leave-one-block-out, models trained against {tag}: AUC per held-out block"), loc="left", fontsize=9.5)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(OUT / ("figure4_per_block.png" if mode == "surveyed" else "figureA2_per_block_background.png"), dpi=200)
    plt.close(fig)

# ------------------------------------------------------------------ figure 5: the two jobs
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True, sharex=True)
def label_point(ax, placed, text, x, y):
    """Put a small label next to a point and move it when it would sit on a label that is already there."""
    px, py = ax.transData.transform((x, y))
    for dx, dy in [(7, 4), (7, -11), (-22, 5), (-22, -12), (7, 16), (7, -23), (-22, 17), (-22, -24)]:
        box = (px + dx, py + dy, px + dx + 8 * len(text), py + dy + 10)
        if all(box[2] < o[0] or box[0] > o[2] or box[3] < o[1] or box[1] > o[3] for o in placed):
            placed.append(box)
            ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx * 0.72, dy * 0.72), fontsize=8, color=MUTED)
            return
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(7 * 0.72, 4 * 0.72), fontsize=8, color=MUTED)


for ax, (scheme, title) in zip(axes, SCHEMES):
    b_bg, b_sv = load("benchmark", scheme, "background"), load("benchmark", scheme, "surveyed")
    if b_bg is None or b_sv is None:
        ax.set_axis_off()
        continue
    b_bg, b_sv = b_bg.set_index("method"), b_sv.set_index("method")
    placed = []
    ax.set_xlim(0.42, 0.77)
    ax.set_ylim(0.0, 0.72)
    fig.canvas.draw()
    for k in ORDER:
        if k not in b_bg.index:
            continue
        col = STYLE[k][0]
        if k in THRESH:
            r = b_bg.loc[k]
            ax.plot(r["auc"], r[pf], "s", color=INK if k == "T1" else GREY, ms=7 if k == "T1" else 5, mec="#fcfcfb", mew=0.8)
            if k in ("T1", "T2"):
                label_point(ax, placed, k, r["auc"], r[pf])
            continue
        a, s = b_bg.loc[k], b_sv.loc[k]
        ax.annotate("", xy=(s["auc"], s[pf]), xytext=(a["auc"], a[pf]), arrowprops=dict(arrowstyle="->", color=col, lw=1.1, alpha=0.8))
        ax.plot(a["auc"], a[pf], "o", color=col, ms=7, mec=col, mew=1.4)
        ax.plot(s["auc"], s[pf], "o", color="#fcfcfb", ms=7, mec=col, mew=1.4)
        label_point(ax, placed, k, a["auc"], a[pf])
    ax.axvline(0.5, color="#c3c2b7", lw=1)
    ax.set_xlabel("AUC, same block and size class (ranking within a block)")
    ax.set_title(title, loc="left")
    ax.grid(color="#e6e5e1", lw=0.6)
axes[0].set_ylabel("Share of positives found at 20 % effort (whole network)")
fig.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=MUTED, markeredgecolor=MUTED, ms=7, label="Trained against the background sample"),
                    Line2D([0], [0], marker="o", color="none", markerfacecolor="#fcfcfb", markeredgecolor=MUTED, ms=7, label="Trained against surveyed negatives"),
                    Line2D([0], [0], marker="s", color="none", markerfacecolor=GREY, ms=6, label="Threshold (no training)")],
           loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.suptitle(T("Figure 5. Two jobs, two training sets: arrows run from the background-trained to the surveyed-negatives-trained model"),
             x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fig.tight_layout(rect=[0, 0.07, 1, 0.94])
fig.savefig(OUT / "figure5_two_jobs.png", dpi=200)
plt.close(fig)
print("figures written to", OUT)
