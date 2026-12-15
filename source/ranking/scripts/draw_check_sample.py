"""Draw a random sample of low-ranked pieces for the field check.

The SQ5 requirements say that every season's field check should also visit a random sample of low-ranked pieces. Without
it the ranking can never be tested where it says "unlikely". This script draws that sample from the ranked list with a fixed
seed, so the same sample can be drawn again, and writes it as a work list (sorted by 5 km block, then by rank).

A listed piece is a real piece. Pieces from the random background sample also stand for other pieces of the network
(column pieces_represented), so the sample is random over the listed pieces and not over the whole network. Use
pieces_represented as a weight when you want to say something about the network.

Examples, from the ranking folder:
    python scripts/draw_check_sample.py --n 50
    python scripts/draw_check_sample.py --n 100 --seed 7 --kind line --only-no-record --out check_sample.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RANKING = Path(__file__).resolve().parent.parent
LOW_BAND = "30-100 %"                         # the rest of the network, below the first four bands
RECORD = "NDFF record of a target plant"
NO_RECORD = "no NDFF record (random sample)"
COLUMNS = ["rank", "piece_id", "score", "network_band", "band_within_kind", "kind_label", "water_type", "board", "width_class",
           "effort_m", "block_id", "ndff_status", "pieces_represented", "lon", "lat", "x_rd", "y_rd", "pdok_id"]


def load_list(path=None):
    """Read the ranked list from a csv or an xlsx file (default: out/ranked_list.csv, else ranked_list.xlsx)."""
    if path is None:
        csv, xlsx = RANKING / "out" / "ranked_list.csv", RANKING / "ranked_list.xlsx"
        path = csv if csv.exists() else xlsx
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} not found. Run scripts/rank_pieces.py first, or give the list with --list.")
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path, sheet_name="Ranked list")


def draw_sample(ranked, n, seed=2026, band=LOW_BAND, kind=None, only_no_record=False):
    """n pieces of the given band, drawn at random without replacement. Pieces with an NDFF record of a target plant are left out."""
    pool = ranked[(ranked["network_band"] == band) & (ranked["ndff_status"] != RECORD)]
    if only_no_record:
        pool = pool[pool["ndff_status"] == NO_RECORD]
    if kind:
        pool = pool[pool["kind_label"].str.startswith(kind)]
    if n > len(pool):
        raise ValueError(f"asked for {n} pieces, but only {len(pool)} pieces qualify")
    pick = np.sort(np.random.default_rng(seed).choice(len(pool), size=n, replace=False))
    out = pool.iloc[pick].sort_values(["block_id", "rank"])
    return out[[c for c in COLUMNS if c in out.columns]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", default=None, help="ranked_list.csv or ranked_list.xlsx (default: the one in this folder)")
    ap.add_argument("--n", type=int, default=50, help="number of pieces to draw (default 50)")
    ap.add_argument("--seed", type=int, default=2026, help="random seed, so the same sample can be drawn again (default 2026)")
    ap.add_argument("--band", default=LOW_BAND, help=f"band to draw from (default '{LOW_BAND}')")
    ap.add_argument("--kind", choices=["line", "area"], default=None, help="only ditches (line) or only water bodies (area)")
    ap.add_argument("--only-no-record", action="store_true", help="only pieces without any NDFF record (leave out surveyed pieces)")
    ap.add_argument("--out", default=None, help="output csv (default check_sample_seed<seed>.csv in the current folder)")
    a = ap.parse_args()
    try:
        sample = draw_sample(load_list(a.list), a.n, a.seed, a.band, a.kind, a.only_no_record)
    except ValueError as e:
        sys.exit(str(e))
    out = Path(a.out) if a.out else Path(f"check_sample_seed{a.seed}.csv")
    sample.to_csv(out, index=False)
    print(f"{len(sample)} pieces of band {a.band}, seed {a.seed}, in {sample['block_id'].nunique()} blocks -> {out}")


if __name__ == "__main__":
    main()
