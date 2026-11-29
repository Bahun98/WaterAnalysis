# SQ2: Aquatic plants and spectral bands

Question: how do invasive aquatic plants differ from other vegetation and open water in their spectral signal across the
growing season, and which Sentinel-2 bands (alone or as indices) show this best?

These scripts answer the Field part (exploratory analysis) and the Lab part (feature validation) of SQ2. The Library part
(literature study) is in the report. The scripts read the monthly Sentinel-2 values and the NDFF labels that the main pipeline
already produced. They do not fetch anything and need no login.

## Order: pipeline first, then SQ2

SQ2 uses outputs of the main pipeline, so the pipeline steps come first:

1. `water_network.py` and `label_units.py` give the water pieces and their NDFF labels (`out/labels_v3/unit_labels.csv`).
2. `make_points_input.py` and `cdse_sentinel2_points.py` give the monthly Sentinel-2 values per water piece
   (`in/output_seasonal/locations_labelled/jobs/`, one folder per tile and period).
3. Then run the SQ2 scripts below.

If this `sq2` folder has no `in` or `out` of its own, the scripts look in the `sq1` folder next to it (`source/sq1/in` and
`source/sq1/out/labels_v3`). So the data does not have to be copied twice.

## Folder layout

```
sq2/
  scripts/        the .py files
  in/             optional, only if the data is not in ../sq1/in
  out/
    spectra/      one value per water piece, window and band (rebuilt by sq2_extract.py, large, not in git)
    field/        seasonal curves and class overview (Field)
    lab/          statistical tests and the hand-off to SQ3 (Lab)
    figures/      figures for the report
  requirements.txt
```

## Scripts

| Script | What it does | Writes to |
|---|---|---|
| `sq2_common.py` | shared helpers: finds the data, defines bands, indices, windows and reference classes | (nothing) |
| `sq2_extract.py` | reads all clear dates of all water pieces, adds the derived indices, takes medians per window, picks single images | `out/spectra` |
| `sq2_field.py` | Field: monthly curves per class (invasive, other vegetation, open water) and their differences | `out/field` |
| `sq2_lab.py` | Lab: AUC per band and window with block bootstrap, train versus test, forward selection, robustness checks | `out/lab` |
| `sq2_figures.py` | the figures of the report | `out/figures` |
| `run_all.py` | runs the four steps above in order | |

## How to run

Windows (PowerShell), from the `sq2` folder:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\run_all.py
```

Mac or Linux:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_all.py
```

The whole chain takes about two to three minutes. You can also run the scripts one by one in the order of the table.
Every random choice uses seed 2026, so a rerun gives the same numbers.

## Main outputs

| File | Content |
|---|---|
| `out/field/field_monthly_curves.csv` | median and quartiles per class, band or index and month |
| `out/field/field_monthly_difference.csv` | invasive minus width-matched other vegetation, per band or index and month |
| `out/lab/lab_univariate_auc_train.csv` | AUC per band or index and window on the train blocks, with 95 % interval |
| `out/lab/lab_train_vs_test.csv` | the same checked on the held-out test blocks |
| `out/lab/lab_single_image_auc_train.csv` | the same for one single image (1 June, 15 July, 1 September) |
| `out/lab/lab_forward_selection.csv` | the feature set chosen on the train blocks |
| `out/lab/lab_model_comparison_test.csv` | chosen set versus structure only versus all candidates on the test blocks |
| `out/lab/lab_robustness_*.csv` | per species, per year, per block, per water type, other negatives, year-matched labels |
| `out/lab/sq2_selected_features.csv` | hand-off to SQ3: best single band for the threshold baseline and the chosen set |

## Numbers to check after a run

- 1,678,195 clear dates read, 1,217 dropped as outliers, 6,511 water pieces with data.
- Labelled water pieces: train 2,691 (795 positive), test 860 (226 positive).
- Best band on the train blocks: B12 in June, size-matched AUC 0.717 (95 % interval 0.609 to 0.756); on the test blocks 0.554
  (0.432 to 0.642).
- Forward selection picks B12 summer, FAI late minus summer, B02 late, NDRE summer, B08 late.

## Choices worth knowing

- A water piece value is the median over all clear dates in a window (months, early, summer, late, season) of all years 2018 to 2025.
  A date counts when at least half of the piece is clear (same rule as SQ1).
- Open water is a proxy: large area pieces (square root of the area at least 100 m) without a target record. No pure water
  pixels are available in the point fetch.
- The four fixed windows (early, summer, late, season) were named before looking at results. The best single month per band is
  chosen on the train blocks and is therefore optimistic. Both are reported.
- All choices use only the train blocks of the spatial split fixed in `label_units.py`. The test blocks are scored once.
- B01 and B09 were not fetched, B10 is not in the L2A product. Ten of the 13 bands are tested, plus 3 fetched and 4 derived indices.

## Known gaps

- The two jobs without data (tiles x11y205 and x11y206, 2018 to 2022) are still empty, so those 1,220 locations only have 2023 to 2025.
- The point fetch averages over the whole water piece, so ditches are mostly bank pixels (see SQ1). Pixel-level work is future work.
- Only 7 of the 38 test blocks hold positives, one block holds almost half of them, so test intervals are wide.

## Data and credentials

The input files come from the main pipeline and are not in git. No credentials are used or stored in these scripts.
