# Ranked list of water pieces for manual checking

The output of the screening tool: water pieces ordered by how likely they are to hold Hydrocotyle ranunculoides, Ludwigia or
Crassula helmsii, with effort bands. It is a screening aid for deciding where to check first. It does not confirm a plant, and a low rank
does not mean the plant is absent. The scripts reuse the SQ3 and SQ4 code and tables, fetch nothing and need no login.

## What the list is

- Model: the SQ3 random forest on the monthly Sentinel-2 series (April to October, 17 bands and indices, median over 2018 to 2025) plus
  size and type of the piece. Fixed setting, no tuning. Trained on all NDFF positives against the random background sample (label
  variant A of SQ4; no other variant beat it).
- Pieces: the 6,511 pieces that have monthly satellite data (1,021 with an NDFF record of a target plant, 2,530 surveyed without one, and
  2,960 random background pieces that stand for the 110,767 other pieces of the network). The rest of the network has no monthly data yet.
- Scores: every piece is scored by a model that never saw its 5 km block (5 block folds), so the scores are honest. They reproduce the
  block-fold result of SQ4.
- Bands: pieces are ordered by score and the effort (ditch length, or four times the square root of the area) is added up, with every
  background piece counting for the pieces it stands for. `network_band` says in which band of the network effort a piece falls: 0-5 %,
  5-10 %, 10-20 %, 20-30 % and the rest. `band_within_kind` does the same inside ditches and inside areas separately (the within-kind rule
  of SQ5, because the pooled ranking finds few narrow ditches).

## Order: data preparation, SQ3, SQ4, then ranking

Put `sq1` (with `out/water/water_units.csv`), `sq3` and `sq4` next to `ranking` (`source/sq1`, `source/sq3`, `source/sq4`, `source/ranking`).
`water_units.csv` is made by `water_network.py` of the data preparation; give its path with `--water` when it is elsewhere.

## How to run

Windows (PowerShell), from the `ranking` folder:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\rank_pieces.py --water ..\preprocessing\output_water\water_units.csv
```

Mac or Linux: use `python3 -m venv .venv` and `.venv/bin/python`. It takes about 40 seconds on 2 processor cores.
The Dockerfile has not been built or run by the author (no Docker engine was available), so test it once.

To rank other pieces (for example the rest of the water network once its monthly values are fetched), add
`--new-features NEW_month_features.csv`: a table with the same columns as `sq3/out/features/month_features.csv` (id plus 119 columns).
The model is trained on all 6,511 pieces and the new pieces are put in the bands of `out/band_cutoffs.csv`. The path was tested with a
sample of the existing pieces only, not with pieces that were really new.

## Files in out/

| File | Content |
|---|---|
| `ranked_list.xlsx` | sheets About, To check (pieces in the first three bands without an NDFF record of a target plant, by either rule), Ranked list, Per block |
| `ranked_list.csv` | the same list as a plain table |
| `band_cutoffs.csv` | the lowest score inside each band, and how many network pieces the band stands for |
| `ranking_map.png` | the pieces on a map, coloured by band |
| `ranking_report.txt` | counts and the share of recorded positives found at 5, 10, 20 and 30 % effort |

## Numbers to check after a run

Share of recorded positives found at 5, 10, 20 and 30 % of the network effort: 0.294, 0.430, 0.574, 0.694 (random order: 0.05, 0.10,
0.20, 0.30). AUC of positives against surveyed negatives: 0.489. Pieces per band: 738, 631, 961, 934 and 3,247. Small differences in the
last decimals can occur on another processor or library version.

## Known gaps

- Only the sampled pieces are listed. The rest of the network needs its monthly values first (the satellite fetch needs your Copernicus login).
- Most pieces in the top bands are pieces that have an NDFF record (the positives) or that observers surveyed. The list is a ranking of
  the sample, not yet a list of unvisited places for the whole network.
- Among surveyed pieces the ranking separates positives from negatives only about as often as a coin flip (AUC 0.49). Part of the gain
  over random order reflects where observers have been and the size and type of the piece (SQ3 and SQ4).
- Narrow ditches (3 m or less) are found much less often than ponds and lakes (SQ5).
- `ndff_status` comes from NDFF records. Check the NDFF licence before sharing the list outside the team.
- The Docker image is untested.

## Data and credentials

The input files come from the data preparation, SQ3 and SQ4 and are not in git. No credentials are used or stored in these scripts.
