# SQ1: Satellite data for monitoring invasive aquatic vegetation

This folder holds the code behind the numbers, tables and figures of the SQ1 report ("SQ - 1 Intermediate Results").
SQ1 asks what role satellite data can play in monitoring invasive aquatic vegetation and which resolution is needed.
The scripts only analyse data that already exists. They do not download anything.

## Folder layout

```
sq1/
  scripts/   the Python scripts (below)
  in/        raw inputs: openEO job folders in in/output_seasonal/locations_labelled/jobs (not in the repository)
  out/
    water/water_units.gpkg                 input for sq1_spatial.py (from the main pipeline, not in the repository)
    features/raster_features_long.csv      input for sq1_spatial.py (from the main pipeline, not in the repository)
    labels_v3/unit_labels.csv              input for sq1_spatial.py (from the main pipeline, not in the repository)
    temporal/  spatial/  mcdm/             results of the three analysis scripts (CSV files)
    figures/                               Figures 1 to 3 as PNG
```

The scripts find these folders by themselves, so they can be started from any folder.

## Scripts

| Script | What it does | Reads | Writes to |
|---|---|---|---|
| `sq1_temporal.py` | Usable Sentinel-2 dates per season and month, longest gaps (Field, temporal) | openEO job folders (`timeseries.json`, `_meta.json`) | `out/temporal/temporal_*.csv` |
| `sq1_spatial.py` | Water widths against 10 m and 20 m pixels, pixels per unit, positives by width class (Field, spatial) | the three files in `out/` listed above | `out/spatial/spatial_*.csv` |
| `sq1_mcdm.py` | Weighted scoring of the candidate satellite data, random weights, pixel-size sweep, leave-one-out (Workshop) | nothing, scores and weights are set in the script | `out/mcdm/mcdm_*.csv` |
| `sq1_figures.py` | Draws Figures 1 to 3 of the report | the CSV files in `out/temporal`, `out/spatial` and `out/mcdm` | `out/figures/*.png` |

The scores and weights in `sq1_mcdm.py` are proposals. Change them after the workshop with the supervisors and rerun the script.

## How to run

Python 3.12 or newer. Set up the environment once. On Windows (PowerShell), from the `sq1` folder:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run the whole analysis with one command. It runs the four scripts in the right order and stops at the first error:

```powershell
.venv\Scripts\python.exe scripts\run_all.py
```

To run the scripts one by one instead:

```powershell
.venv\Scripts\python.exe scripts\sq1_mcdm.py
.venv\Scripts\python.exe scripts\sq1_temporal.py
.venv\Scripts\python.exe scripts\sq1_spatial.py
.venv\Scripts\python.exe scripts\sq1_figures.py
```

On Mac or Linux, set up with `python3 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`, then:

```bash
.venv/bin/python scripts/run_all.py
```

or one by one:

```bash
.venv/bin/python scripts/sq1_mcdm.py
.venv/bin/python scripts/sq1_temporal.py
.venv/bin/python scripts/sq1_spatial.py
.venv/bin/python scripts/sq1_figures.py
```

Run `sq1_figures.py` last, because it reads the CSV files of the other three. The scripts are independent of each other
apart from that.

## Numbers to check after a run

- `sq1_mcdm.py`: PlanetScope (commercial) 3.80 and Sentinel-2 3.70 at the proposed weights. Sentinel-2 ranks first for 56.4 % of 100,000 random weight sets (seed 2026).
- `sq1_temporal.py`: 46,012 location-years at 6,514 locations. Median 26 usable dates per season.
- `sq1_spatial.py`: 94,805 line units and 20,304 area units. 1,104 positive units, 512 of them line units.

## Known gaps

- Two openEO jobs have no `timeseries.json` (`x11y205_2018-2022` and `x11y206_2018-2022`). `sq1_temporal.py` skips them and says so.
  That leaves 1,220 locations without 2018 to 2022 data (5,294 locations for 2018 to 2022, 6,514 for 2023 to 2025).
- The Sentinel-2 time series were downloaded earlier with the main pipeline. There is no fetch script in this folder yet.
- The three input files in `out/` come from the main pipeline. Their steps are not part of this folder.

## Data and credentials

`in/` and the large files in `out/` are not committed. The NDFF exports in `in/` have data-use terms. Never put passwords, tokens
or openEO login details in this folder.
