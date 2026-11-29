"""SQ1 Field, temporal part: how many usable (not cloud, shadow or cirrus) Sentinel-2 dates a growing season gives
at the 6,514 labelled locations (April to October, 2018 to 2025). Reads the raw openEO time series of the points fetch."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
# The openEO job folders can sit in one folder or be split over several, so every folder that exists is read.
JOB_DIRS = [d for d in [BASE / "in" / "output_seasonal" / "locations_labelled" / "jobs",
                        BASE / "in" / "locations_labelled" / "jobs",
                        BASE / "in" / "output_seasonal--locations_labelled" / "jobs"] if d.exists()]
if not JOB_DIRS:
    raise SystemExit(f"No openEO job folders found under {BASE / 'in'}. Expected in/output_seasonal/locations_labelled/jobs")
OUT = BASE / "out" / "temporal"; OUT.mkdir(parents=True, exist_ok=True)
MONTHS = list(range(4, 11))
rows = []
seen = set(); skipped = []
alljobs = sorted([p for d in JOB_DIRS for p in d.glob("s2pts_*")], key=lambda p: p.name)
for jd in alljobs:
    if jd.name in seen:
        continue
    if not (jd / "timeseries.json").exists():
        skipped.append(jd.name); continue
    seen.add(jd.name)
    meta = json.loads((jd / "_meta.json").read_text())
    ids = meta["ids"]
    data = json.loads((jd / "timeseries.json").read_text())
    dates = pd.to_datetime([k[:10] for k in data])
    M = np.zeros((len(dates), len(ids)), dtype=np.float32)
    for i, k in enumerate(data):
        for g, vals in enumerate(data[k]):
            if vals:
                c = vals[-1]
                M[i, g] = 0.0 if c is None else c
    for y in sorted(set(dates.year)):
        sel = np.where((dates.year == y) & (dates.month >= 4) & (dates.month <= 10))[0]
        if len(sel) == 0:
            continue
        sub = M[sel]; dd = dates[sel]
        start = pd.Timestamp(f"{y}-04-01"); end = pd.Timestamp(f"{y}-10-31")
        off = (dd - start).days.to_numpy(); span = (end - start).days
        n50 = (sub >= 0.5).sum(0); n90 = (sub >= 0.9).sum(0)
        mon = {m: (sub[dd.month == m] >= 0.5).sum(0) for m in MONTHS}
        for g, id_ in enumerate(ids):
            use = off[sub[:, g] >= 0.5]
            pts = np.concatenate([[0], use, [span]])
            gap = int(np.diff(pts).max())
            r = {"id": id_, "year": int(y), "n_cube_dates": int(len(sel)), "n50": int(n50[g]), "n90": int(n90[g]), "gap50_days": gap}
            for m in MONTHS:
                r[f"m{m}"] = int(mon[m][g])
            rows.append(r)
    print(jd.name, len(ids), "locations", flush=True)
print("skipped (no timeseries.json):", skipped)
df = pd.DataFrame(rows)
df["kind"] = df["id"].str[0]
df.to_csv(OUT / "temporal_location_year.csv", index=False)
print(len(df), "location-years,", df["id"].nunique(), "locations")

q = lambda s: pd.Series({"p10": s.quantile(.1), "p25": s.quantile(.25), "median": s.median(), "p75": s.quantile(.75), "p90": s.quantile(.9)})
tot = pd.concat({"usable_dates_clear50": q(df.n50), "usable_dates_clear90": q(df.n90), "longest_gap_days": q(df.gap50_days)}, axis=1).T
print(tot.round(1))
tot.to_csv(OUT / "temporal_summary.csv")
by_year = df.groupby("year").agg(n=("n50", "size"), median=("n50", "median"), p10=("n50", lambda s: s.quantile(.1)),
                                  p90=("n50", lambda s: s.quantile(.9)), gap_median=("gap50_days", "median"),
                                  gap_p90=("gap50_days", lambda s: s.quantile(.9)), cube_dates=("n_cube_dates", "median"))
print(by_year.round(1)); by_year.to_csv(OUT / "temporal_by_year.csv")
mm = []
for m in MONTHS:
    s = df[f"m{m}"]
    mm.append({"month": m, "median": s.median(), "p10": s.quantile(.1), "p90": s.quantile(.9),
               "share_zero": float((s == 0).mean()), "share_ge2": float((s >= 2).mean())})
mm = pd.DataFrame(mm); print(mm.round(3)); mm.to_csv(OUT / "temporal_by_month.csv", index=False)
print(df.groupby("kind")[["n50", "gap50_days"]].median())
print("share of location-years with gap>=30 days:", float((df.gap50_days >= 30).mean()).__round__(3),
      " gap>=20:", float((df.gap50_days >= 20).mean()).__round__(3), " gap>=14:", float((df.gap50_days >= 14).mean()).__round__(3))
print("share with n50<10:", float((df.n50 < 10).mean()).__round__(3), " n50<20:", float((df.n50 < 20).mean()).__round__(3))
