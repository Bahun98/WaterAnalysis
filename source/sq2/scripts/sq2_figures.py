"""sq2 figures, run after sq2_field.py and sq2_lab.py. Reads out/field and out/lab, writes out/figures.
fig 1 seasonal curves, fig 2 difference per month, fig 3 AUC per window (train), fig 4 train vs test,
fig 5 per block, A1 all curves (appendix)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from sq2_common import BASE, BANDS, FEATURES, MONTHS, WAVELENGTH_NM

FIELD, LAB, OUT = BASE / "out" / "field", BASE / "out" / "lab", BASE / "out" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# colours: blue, orange, aqua for the classes; blue-grey-red for the heatmaps
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#9ec5f4", "#f0efec", "#f2a09f", "#e34948"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "savefig.facecolor": "#fcfcfb", "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK})
MONTH_NAMES = ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
ORDER = BANDS + ["NDVI", "NDWI", "NDMI", "NDRE", "MNDWI", "EVI", "FAI"]


def label(f):
    return f"{f} ({WAVELENGTH_NM[f]} nm)" if f in WAVELENGTH_NM else f


# figure 1 and A1: seasonal curves
curves = pd.read_csv(FIELD / "field_monthly_curves.csv")
STYLE = {"invasive": (ORANGE, "Invasive (NDFF positive)"), "other_vegetation_matched": (BLUE, "Other vegetation (NDFF surveyed, width-matched)"),
         "open_water": (AQUA, "Open water (large lakes and ponds)")}


def curve_panel(ax, f, title=None):
    for cls, (col, name) in STYLE.items():
        d = curves[(curves["class"] == cls) & (curves["feature"] == f)].sort_values("month")
        if cls != "open_water":
            ax.fill_between(d["month"], d["p25"], d["p75"], color=col, alpha=0.13, linewidth=0)
        ax.plot(d["month"], d["median"], color=col, lw=1.8, marker="o", ms=3.5, mec="#fcfcfb", mew=0.8)
    ax.set_xticks(MONTHS)
    ax.set_xticklabels(MONTH_NAMES, fontsize=8)
    ax.set_title(title or label(f), loc="left")
    ax.grid(axis="y", color="#e6e5e1", lw=0.6)


def legend_handles():
    return [Line2D([0], [0], color=c, lw=2, marker="o", ms=4, label=n) for c, n in STYLE.values()] + \
           [Line2D([0], [0], color=GREY, lw=6, alpha=0.25, label="shaded: middle half (25th to 75th percentile) of water pieces")]


fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
for ax, f in zip(axes.ravel(), ["B04", "B08", "B12", "NDVI", "NDMI", "NDWI"]):
    curve_panel(ax, f)
fig.legend(handles=legend_handles(), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.suptitle("Figure 1. Median monthly value per class, April to October, 2018 to 2025 pooled", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0.09, 1, 0.95])
fig.savefig(OUT / "figure1_seasonal_curves.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(5, 4, figsize=(12, 13))
for ax, f in zip(axes.ravel(), ORDER):
    curve_panel(ax, f)
for ax in axes.ravel()[len(ORDER):]:
    ax.axis("off")
fig.legend(handles=legend_handles(), loc="lower right", ncol=1, frameon=False, fontsize=9, bbox_to_anchor=(0.98, 0.03))
fig.suptitle("Figure A1. Median monthly value per class for all 17 bands and indices", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0.02, 1, 0.97])
fig.savefig(OUT / "figureA1_all_curves.png", dpi=170)
plt.close(fig)

# figure 2: difference per month
diff = pd.read_csv(FIELD / "field_monthly_difference.csv").pivot(index="feature", columns="month", values="difference_in_iqr").reindex(ORDER)
fig, ax = plt.subplots(figsize=(6.2, 6.2))
im = ax.imshow(diff.to_numpy(), cmap=DIV, vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_xticks(range(len(MONTHS)))
ax.set_xticklabels(MONTH_NAMES)
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels([label(f) for f in ORDER], fontsize=8.5)
for i in range(diff.shape[0]):
    for j in range(diff.shape[1]):
        v = diff.iat[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color=INK if abs(v) < 0.45 else "white")
ax.set_title("Figure 2. Invasive minus width-matched other vegetation,\nin widths of the middle half of the reference", loc="left", fontsize=10)
cb = fig.colorbar(im, ax=ax, shrink=0.7)
cb.set_label("red: invasive higher, blue: invasive lower")
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figure2_difference_by_month.png", dpi=200)
plt.close(fig)

# figure 3: AUC heatmap on train blocks
uni = pd.read_csv(LAB / "lab_univariate_auc_train.csv")
cols = [f"m{m:02d}" for m in MONTHS] + ["early", "summer", "late", "season"]
names = MONTH_NAMES + ["Apr-May", "Jun-Aug", "Sep-Oct", "Apr-Oct"]
A = uni.pivot(index="feature", columns="window", values="auc_size_matched").reindex(index=ORDER, columns=cols)
S = uni.pivot(index="feature", columns="window", values="ci_excludes_half").reindex(index=ORDER, columns=cols)
fig, ax = plt.subplots(figsize=(10.5, 6.4))
im = ax.imshow(A.to_numpy(), cmap=DIV, vmin=0.25, vmax=0.75, aspect="auto")
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(names, fontsize=8.5)
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels([label(f) for f in ORDER], fontsize=8.5)
ax.axvline(6.5, color="#fcfcfb", lw=4)
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        v = A.iat[i, j]
        sig = bool(S.iat[i, j])
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, fontweight="bold" if sig else "normal",
                color="white" if abs(v - 0.5) > 0.17 else INK)
ax.set_title("Figure 3. Separation of positive from negative water pieces, train blocks (AUC, size-matched)", loc="left", fontsize=10)
cb = fig.colorbar(im, ax=ax, shrink=0.7)
cb.set_label("below 0.5: positives lower, above 0.5: positives higher")
ax.set_xlabel("Bold: the 95 % interval over 5 km blocks excludes 0.5.", fontsize=8.5, color=MUTED)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figure3_auc_by_window_train.png", dpi=200)
plt.close(fig)

# figure 4: train versus test
bt = pd.read_csv(LAB / "lab_train_vs_test.csv")
bt = bt[bt["best_window_on_train"]].sort_values("train_auc_oriented")
fig, ax = plt.subplots(figsize=(8.2, 6.4))
y = np.arange(len(bt))
for k, (lo, hi, v, col, off, nm) in enumerate([("train_ci_low", "train_ci_high", "train_auc_oriented", BLUE, 0.13, "Train blocks (where the window was chosen)"),
                                              ("test_ci_low", "test_ci_high", "test_auc_oriented", ORANGE, -0.13, "Test blocks (not used for any choice)")]):
    ax.hlines(y + off, bt[lo], bt[hi], color=col, lw=1.6, alpha=0.8)
    ax.plot(bt[v], y + off, "o", color=col, ms=5, mec="#fcfcfb", mew=0.8, label=nm)
ax.axvline(0.5, color=GREY, lw=1, ls="--")
ax.set_yticks(y)
WIN_NAME = dict(zip(cols, names))
ax.set_yticklabels([f"{f}  ({WIN_NAME[w]})" for f, w in zip(bt["feature"], bt["window"])], fontsize=8.5)
ax.set_xlabel("AUC, oriented to the direction found on train (0.5 = no separation)")
ax.set_xlim(0.3, 0.85)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.5)
ax.set_title("Figure 4. Best window per band/index: train versus held-out test blocks\n(dots: estimate, lines: 95 % interval over 5 km blocks)", loc="left", fontsize=10)
ax.grid(axis="x", color="#e6e5e1", lw=0.6)
fig.tight_layout()
fig.savefig(OUT / "figure4_train_versus_test.png", dpi=200)
plt.close(fig)

# figure 5: per block
pb = pd.read_csv(LAB / "lab_robustness_per_block.csv")
feats = list(dict.fromkeys(pb["feature"]))
order = pb.groupby("feature")["auc_oriented"].median().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(7.6, 4.4))
rng = np.random.default_rng(2026)
for i, f in enumerate(order):
    d = pb[pb["feature"] == f]
    for sp, col in [("train", BLUE), ("test", ORANGE)]:
        e = d[d["split"] == sp]
        ax.plot(e["auc_oriented"], i + rng.uniform(-0.17, 0.17, len(e)), "o", color=col, ms=5, mec="#fcfcfb", mew=0.6, alpha=0.9)
    ax.plot([d["auc_oriented"].median()] * 2, [i - 0.32, i + 0.32], color=INK, lw=2)
ax.axvline(0.5, color=GREY, lw=1, ls="--")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{f}  ({WIN_NAME[pb[pb.feature == f]['window'].iloc[0]]})" for f in order], fontsize=8.5)
ax.set_xlabel("AUC within one block, oriented to the train direction (0.5 = no separation)")
ax.legend(handles=[Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec="none", label="train block"),
                   Line2D([0], [0], marker="o", color="none", mfc=ORANGE, mec="none", label="test block"),
                   Line2D([0], [0], color=INK, lw=2, label="median over blocks")], frameon=False, fontsize=8.5, loc="upper center",
          bbox_to_anchor=(0.5, -0.17), ncol=3)
ax.set_title("Figure 5. Direction check per 5 km block\n(blocks with at least 5 positive and 5 negative pieces)", loc="left", fontsize=10)
ax.grid(axis="x", color="#e6e5e1", lw=0.6)
fig.tight_layout()
fig.savefig(OUT / "figure5_per_block.png", dpi=200)
plt.close(fig)
print("saved figures in", OUT)
