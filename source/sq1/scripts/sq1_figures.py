"""SQ1 figures: draws Figures 1 to 3 of the SQ1 report from the CSV files that the three analysis scripts write.

Run the three analysis scripts first (sq1_temporal.py, sq1_spatial.py, sq1_mcdm.py). This script only reads their CSV
files from out/temporal, out/spatial and out/mcdm and writes out/figures/*.png.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent  # project folder: scripts/, in/ and out/ sit next to each other
TEMPORAL, SPATIAL, MCDM = (BASE / "out" / n for n in ("temporal", "spatial", "mcdm"))
FIG = BASE / "out" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

BLUE, GREY, INK, INK2, GRID = "#2a78d6", "#c3c2b7", "#0b0b0b", "#52514e", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def spread(ys, gap, lo, hi):
    """Move label heights apart so labels at the end of a line do not overlap (keeps the order)."""
    order = np.argsort(ys); out = np.array(ys, dtype=float)
    pos = out[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos = np.clip(pos, lo, hi)
    for i in range(len(pos) - 2, -1, -1):
        pos[i] = min(pos[i], pos[i + 1] - gap)
    out[order] = pos
    return out


# ---------------------------------------------------------------- Figure 1: usable dates per location and month
m = pd.read_csv(TEMPORAL / "temporal_by_month.csv")
names = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}
fig, ax = plt.subplots(figsize=(6.5, 3.4))
x = np.arange(len(m))
ax.vlines(x, m["p10"], m["p90"], color=GREY, lw=2.2, zorder=2)
for xi, lo, hi in zip(x, m["p10"], m["p90"]):
    ax.hlines([lo, hi], xi - 0.12, xi + 0.12, color=GREY, lw=2.2, zorder=2)
ax.scatter(x, m["median"], s=60, color=BLUE, zorder=3)
for xi, med in zip(x, m["median"]):
    ax.text(xi + 0.16, med, f"{med:.0f}", va="center", ha="left", color=INK, fontsize=10)
ax.axhline(2, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
ax.text(len(m) - 0.45, 2, "minimum: 2", va="center", ha="left", color=INK2, fontsize=8.5, clip_on=False)
ax.set_xticks(x); ax.set_xticklabels([names[k] for k in m["month"]])
ax.set_ylim(-0.3, 8.6); ax.set_yticks([0, 2, 4, 6, 8]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Usable dates per month")
for xi, z in zip(x, m["share_zero"]):
    ax.text(xi, -0.205, f"{z * 100:.1f} %", transform=ax.get_xaxis_transform(), ha="center", va="top",
            color=INK if z >= 0.04 else INK2, fontsize=9, fontweight="bold" if z >= 0.04 else "normal")
ax.text(0.5, -0.31, "Row under the months: share of location-years with no usable date in that month.",
        transform=ax.transAxes, ha="center", va="top", color=INK2, fontsize=8.5)
fig.subplots_adjust(left=0.1, right=0.84, top=0.97, bottom=0.27)
fig.savefig(FIG / "figure1_usable_dates_per_month.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: share of water at least d m from the bank
a = pd.read_csv(SPATIAL / "spatial_area_interior.csv")
a = a[a["group"] != "all water areas"].copy()
label = {"6 - 12 meter": "6 to 12 m wide", "12 - 50 meter": "12 to 50 m wide", "50 - 125 meter": "50 to 125 m wide",
         "> 125 meter": "over 125 m wide", "lake or pond (no class)": "lakes and ponds"}
dist = [5, 10, 20, 30]; cols = [f"ge{d}m" for d in dist]
fig, ax = plt.subplots(figsize=(6.5, 3.5))
for d, txt, ha in [(5, "5 m: 10 m pixel fits", "right"), (10, "10 m: 10 m pixel safe,\n20 m pixel fits", "left"), (20, "20 m: 20 m pixel safe", "left")]:
    ax.axvline(d, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(d, 104, txt, ha=ha, va="bottom", color=INK2, fontsize=7.8, clip_on=False)
ends = []
for _, r in a.iterrows():
    y = (r[cols].to_numpy(dtype=float)) * 100
    hi = r["group"] == "6 - 12 meter"
    ax.plot(dist, y, color=BLUE if hi else GREY, lw=2.6 if hi else 2.0, marker="o", ms=5, zorder=3 if hi else 2)
    ends.append((label[r["group"]], y[-1], hi))
    if hi:
        for d, v in zip(dist[:3], y[:3]):
            ax.text(d + 0.7, v + 3.6, f"{v:.1f} %", color=INK, fontsize=8.5, ha="left", va="bottom")
ys = spread([e[1] for e in ends], 7.5, -2, 100)
for (txt, y0, hi), y1 in zip(ends, ys):
    ax.plot([30.4, 31.6], [y0, y1], color=GREY, lw=1, clip_on=False)
    ax.text(32, y1, txt, va="center", ha="left", color=INK, fontsize=9, fontweight="bold" if hi else "normal", clip_on=False)
ax.set_xlim(0, 30.5); ax.set_ylim(0, 100); ax.set_xticks([0, 5, 10, 20, 30]); ax.set_xticklabels(["0 m", "5 m", "10 m", "20 m", "30 m"])
ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels([f"{v} %" for v in [0, 25, 50, 75, 100]])
ax.grid(axis="x", visible=False)
ax.set_xlabel("Distance from the bank (share of the water at least this far away)"); ax.set_ylabel("Share of the water area")
fig.subplots_adjust(left=0.13, right=0.78, top=0.88, bottom=0.17)
fig.savefig(FIG / "figure2_share_of_water_from_bank.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: weighted score against the weight on pixel size
s = pd.read_csv(MCDM / "mcdm_sweep_pixel_weight.csv")
piv = s.pivot(index="weight_pixel_size", columns="candidate", values="total").sort_index()
nice = {"Pleiades Neo / WorldView-3": "Pléiades Neo / WorldView-3", "PlanetScope (free, sparse)": "PlanetScope (free but sparse)"}
fig, ax = plt.subplots(figsize=(6.5, 3.5))
for c in piv.columns:
    if c != "Sentinel-2":
        ax.plot(piv.index, piv[c], color=GREY, lw=2.0, zorder=2)
ax.plot(piv.index, piv["Sentinel-2"], color=BLUE, lw=2.8, zorder=3)
# crossover of PlanetScope (commercial) and Sentinel-2: both lines are straight, so interpolate between grid points
d = (piv["PlanetScope (commercial)"] - piv["Sentinel-2"]).to_numpy(); w = piv.index.to_numpy()
k = int(np.where(np.diff(np.sign(d)) != 0)[0][0]); xc = w[k] - d[k] * (w[k + 1] - w[k]) / (d[k + 1] - d[k])
yc = float(np.interp(xc, w, piv["Sentinel-2"].to_numpy()))
ax.scatter([xc], [yc], s=110, facecolors="none", edgecolors=INK, linewidths=2, zorder=4)
ax.annotate(f"Sentinel-2 is overtaken\nby PlanetScope\n(commercial) at {xc:.2f}", xy=(xc, yc), xytext=(xc + 0.02, 5.27), ha="right", va="top",
            fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9, shrinkA=2, shrinkB=6))
ax.axvline(0.35, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)
ax.text(0.357, 1.1, "proposed weight 0.35", color=INK2, fontsize=8.5, va="bottom")
ends = [(c, float(piv[c].iloc[-1])) for c in piv.columns]
ys = spread([e[1] for e in ends], 0.17, 1.0, 5.1)
for (c, y0), y1 in zip(ends, ys):
    ax.plot([0.805, 0.835], [y0, y1], color=GREY, lw=1, clip_on=False)
    ax.text(0.845, y1, nice.get(c, c), va="center", ha="left", color=INK, fontsize=8.4,
            fontweight="bold" if c == "Sentinel-2" else "normal", clip_on=False)
ax.set_xlim(0, 0.8); ax.set_ylim(1, 5.3); ax.set_yticks([1, 2, 3, 4, 5]); ax.grid(axis="x", visible=False)
ax.set_xlabel("Weight on pixel size (the other weights keep their proportions)"); ax.set_ylabel("Weighted score, 1 to 5")
fig.subplots_adjust(left=0.1, right=0.66, top=0.97, bottom=0.17)
fig.savefig(FIG / "figure3_weighted_score_vs_pixel_weight.png", dpi=200); plt.close(fig)

print("Wrote", *sorted(p.name for p in FIG.glob("*.png")), "to", FIG)
