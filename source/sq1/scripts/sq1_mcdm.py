"""SQ1 Workshop: weighted-sum multi-criteria scoring of candidate satellite data.

Scores (1 to 5) follow the written rules in the SQ1 doc. Outputs go to out/mcdm.
"""
import csv
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent  # project folder: scripts/, in/ and out/ sit next to each other
OUT = BASE / "out" / "mcdm"; OUT.mkdir(parents=True, exist_ok=True)
CRITERIA = ["pixel size vs width", "cloud-free observations", "bands", "free access and cost"]
BASE_W = np.array([0.35, 0.25, 0.25, 0.15])

# name, spatial, temporal, spectral, cost
CANDS = [
    ("Sentinel-2", 2, 4, 5, 5),
    ("Landsat 8/9", 1, 3, 4, 5),
    ("Sentinel-1 radar", 1, 5, 2, 5),
    ("PlanetScope (commercial)", 4, 5, 4, 1),
    ("PlanetScope (free, sparse)", 4, 2, 4, 3),
    ("EnMAP", 1, 1, 5, 3),
    ("Pleiades Neo / WorldView-3", 5, 2, 3, 2),
]
names = [c[0] for c in CANDS]
S = np.array([c[1:] for c in CANDS], dtype=float)

# 1. totals at the proposed weights
tot = S @ BASE_W
with open(f"{OUT}/mcdm_scores.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["candidate"] + CRITERIA + ["total_proposed_weights"])
    for n, row, t in zip(names, S, tot):
        w.writerow([n] + [int(v) for v in row] + [round(float(t), 3)])
print("TOTALS at", BASE_W.tolist())
for n, t in sorted(zip(names, tot), key=lambda x: -x[1]):
    print(f"  {n:32s} {t:.2f}")

# 2. random weights (uniform over the simplex)
rng = np.random.default_rng(2026)
W = rng.dirichlet(np.ones(4), size=100_000)
T = W @ S.T                      # (draws, candidates)
rank = (-T).argsort(axis=1).argsort(axis=1) + 1
first = (rank == 1).mean(axis=0)
top2 = (rank <= 2).mean(axis=0)
with open(f"{OUT}/mcdm_random_weights.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["candidate", "share_rank1", "share_top2", "median_rank"])
    for i, n in enumerate(names):
        w.writerow([n, round(float(first[i]), 4), round(float(top2[i]), 4), float(np.median(rank[:, i]))])
print("\nRANDOM WEIGHTS (100,000 draws)")
for i, n in enumerate(names):
    print(f"  {n:32s} rank1 {first[i]*100:5.1f} %  top2 {top2[i]*100:5.1f} %  median rank {np.median(rank[:, i]):.0f}")

# 3. sweep the weight on pixel size, other weights keep their proportions
rest = BASE_W[1:] / BASE_W[1:].sum()
rows = []
for ws in np.round(np.arange(0, 0.801, 0.05), 2):
    w4 = np.concatenate([[ws], (1 - ws) * rest])
    t = S @ w4
    for n, v in zip(names, t):
        rows.append([float(ws), n, round(float(v), 3)])
with open(f"{OUT}/mcdm_sweep_pixel_weight.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["weight_pixel_size", "candidate", "total"])
    w.writerows(rows)

# crossover of Sentinel-2 with each rival along the sweep (fine grid)
print("\nCROSSOVER weight on pixel size (others in proportion)")
grid = np.linspace(0, 1, 10001)
i_s2 = names.index("Sentinel-2")
for j, n in enumerate(names):
    if j == i_s2:
        continue
    d = []
    for ws in grid:
        w4 = np.concatenate([[ws], (1 - ws) * rest])
        d.append(float(S[j] @ w4 - S[i_s2] @ w4))
    d = np.array(d)
    sign = np.sign(d)
    idx = np.where(np.diff(sign) != 0)[0]
    if len(idx):
        print(f"  {n:32s} overtakes Sentinel-2 at weight {grid[idx[0]]:.3f}" if d[0] < 0 else
              f"  {n:32s} falls behind Sentinel-2 at weight {grid[idx[0]]:.3f}")
    else:
        print(f"  {n:32s} {'always ahead' if d[0] > 0 else 'never ahead'}")

# 4. leave-one-criterion-out (weight set to 0, others renormalised)
print("\nLEAVE ONE CRITERION OUT: winner")
for k, c in enumerate(CRITERIA):
    w4 = BASE_W.copy(); w4[k] = 0; w4 = w4 / w4.sum()
    t = S @ w4
    order = np.argsort(-t)
    print(f"  without {c:26s}: " + ", ".join(f"{names[o]} {t[o]:.2f}" for o in order[:3]))

# 5. the best candidate per single criterion
print("\nBEST PER CRITERION")
for k, c in enumerate(CRITERIA):
    best = S[:, k].max()
    print(f"  {c:26s}: " + ", ".join(n for n, v in zip(names, S[:, k]) if v == best) + f" ({int(best)})")
