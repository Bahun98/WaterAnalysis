# SQ3: AI techniques for ranking water pieces

Question: which AI techniques are most suitable for identifying and ranking likely locations of invasive aquatic vegetation from
Sentinel-2 time series?

These scripts answer the Lab part (model validation) and the Showroom part (benchmark test) of SQ3. The Library part (literature
study) is in the report. The scripts read the water pieces, the NDFF labels and the monthly Sentinel-2 values that the data
preparation (SQ1) and the SQ2 scripts already produced. They do not fetch anything and need no login.

## Order: data preparation, SQ2, then SQ3

1. The data preparation of SQ1 (`water_network.py`, `label_units.py`, `make_points_input.py`, `cdse_sentinel2_points.py`) gives the water
   pieces, their NDFF labels (`out/labels_v3/unit_labels.csv`) and the monthly Sentinel-2 values.
2. The SQ2 scripts give the per-window spectra (`sq2/out/spectra/`) and the hand-off files in `sq2/out/lab/`
   (`sq2_selected_features.csv`, `lab_lobo_chosen_per_fold.csv`).
3. Then run the SQ3 scripts below.

The scripts look for their inputs first in this `sq3` folder and then in the `sq2` and `sq1` folders next to it, so the three
folders sit side by side in one parent folder (`source/sq1`, `source/sq2`, `source/sq3`) and nothing has to be copied.

## Folder layout

```
sq3/
  scripts/        the .py files
  out/
    features/     one table per input representation (rebuilt by sq3_features.py)
    lab/          a score per piece and method, tuning grids and the baseline choice per fold (Lab)
    showroom/     the benchmark tables and the text report (Showroom)
    figures/      figures for the report
    logs/         optional run logs
  requirements.txt
  Dockerfile
```

## Scripts

| Script | What it does | Writes to |
|---|---|---|
| `sq3_common.py` | shared helpers: finds the data, size classes, structure columns, training rows and weights, the AUC and the area-to-check metric | (nothing) |
| `sq3_features.py` | builds the three inputs: single image, monthly series (7 months x 17 bands and indices) and the 102 SQ2 summary features | `out/features` |
| `sq3_models.py` | the shortlisted techniques (logistic regression, random forest, gradient boosting, temporal CNN) and their tuning grids | (nothing) |
| `sq3_lab.py` | Lab: tunes every method on the training blocks and scores the held-out blocks, with the fixed split and with leave-one-block-out | `out/lab` |
| `sq3_showroom.py` | Showroom: scores all methods with the same metrics and block draws, paired differences to the baseline, the success rule | `out/showroom` |
| `sq3_figures.py` | the figures of the report | `out/figures` |
| `run_all.py` | runs the five steps above in order | |

## How to run

Windows (PowerShell), from the `sq3` folder:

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

Docker (the image only holds Python and the libraries; the data stays in your folders). From the `sq3` folder:

```
docker build -t sq3 .
docker run --rm -v "$PWD/..":/work -w /work/sq3 sq3
```

The Dockerfile has not been built or run by the author yet (no Docker engine was available while writing it), so test it once.

Options of `run_all.py` (also work after the image name in Docker):

| Option | Meaning |
|---|---|
| `--modes background,surveyed` | training sets: `background` (positives against the width-matched background sample, the screening job) and `surveyed` (positives against surveyed negatives, ranking within surveyed places). Both are reported side by side |
| `--schemes fixed,lobo` | ways of holding blocks out; `fixed` is the split fixed in the data preparation (about 5 minutes for background, 3 for surveyed), `lobo` is leave-one-block-out (about 38 minutes for background and 33 for surveyed, on 2 processor cores) |
| `--jobs 2` | processor cores for the leave-one-block-out folds |

The full run takes about 80 minutes on 2 cores (measured on the machine that produced the report). `--modes background` takes about 45 minutes, `--schemes fixed` about 8 minutes for both modes. You can also run the scripts one by one
in the order of the table. Every random choice uses seed 2026, so a rerun gives the same numbers on the same library versions.
The temporal CNN trains on the CPU (PyTorch).

## Main outputs

| File | Content |
|---|---|
| `out/lab/pred_<scheme>_<mode>.csv` | the score of every held-out piece for every method |
| `out/lab/tuning_<scheme>_<mode>.csv` | the tuning grid, the inner out-of-fold AUC and the chosen setting per fold and method |
| `out/lab/baseline_choice_<scheme>_<mode>.csv` | band, direction, train AUC and cut-off of the threshold methods per fold |
| `out/showroom/benchmark_<scheme>_<mode>.csv` | per method: AUC, share of positives found at 5, 10, 20 and 30 % effort (whole network and surveyed pieces only), the paired differences to the baseline with intervals, and the verdict |
| `out/showroom/curves_*.csv` | the full area-to-check curves with intervals |
| `out/showroom/per_block_*.csv` | the AUC per held-out block |
| `out/showroom/species_*.csv` | share found at 20 % effort per plant species |
| `out/showroom/threshold_point_*.csv` | what every method finds at the effort the baseline's own cut-off flags |
| `out/showroom/weighting_check_*.csv` | the SQ2 pair weighting against the weighting used here |
| `out/showroom/showroom_report.txt` | the same in text form, with the most suitable technique under the rule |

## Numbers to check after a run

Counts: 6,511 labelled and background pieces, 4,851 in the training blocks and 1,660 in the 38 test blocks of the fixed split, with 226 positives in 7 of those blocks.

AUC of the baseline (T1, B12 on 1 June) with its 95 % interval: 0.608 (0.446 to 0.653) on the fixed split and 0.681 (0.602 to 0.717) in leave-one-block-out.

Share of positives found at 20 % effort over the whole network (random order finds 0.20):

| Run | Baseline (T1) | Structure only (S0) | Random forest, months | Gradient boosting, months | Temporal CNN |
|---|---|---|---|---|---|
| Fixed split, background | 0.040 | 0.296 | 0.588 | 0.575 | 0.668 |
| Fixed split, surveyed | 0.040 | 0.416 | 0.310 | 0.288 | 0.301 |
| Leave-one-block-out, background | 0.207 | 0.231 | 0.480 | 0.466 | 0.469 |
| Leave-one-block-out, surveyed | 0.207 | 0.371 | 0.396 | 0.425 | 0.442 |

The same numbers are in Table A3 of the report. Small differences in the last decimals can occur on another processor or library
version, mostly for the neural network. The success rule reads these as: nothing beats the baseline in both ways of holding blocks out
for the background training set, and for the surveyed training set only the temporal CNN beats it in leave-one-block-out (not on the
fixed split), so that finding is not settled.

## Choices worth knowing

- Units, labels, blocks and the fixed split come from the data preparation and SQ2. The SQ3 scripts do not change them. They also do not use the ranking scripts
  of the first version of the code (`baseline_model.py`, `seasonal_model.py`).
- The baseline (T1) is the best single band of SQ2 (B12) on 1 June. Only the cut-off is fitted, on the training blocks. The same rule
  with the band searched again per fold (T1r) is reported next to it. In leave-one-block-out the band was named by SQ2 with all 18
  blocks in view, which is generous to the baseline.
- Background pieces stand in for the unlabelled pieces of their width class, so the network view counts what a water board would
  have to check. A piece without a record is unknown, not absent.
- Success rule (written before the full results; condition 3 was added after a two-block timing test): a method beats the baseline
  when (1) the 95 % interval of its AUC difference lies above 0, (2) it finds more positives at 20 % effort and (3) it finds more
  than structure only does at 20 % effort. The most suitable technique is the simplest one within 0.02 of the best share found and
  within 0.01 of the best AUC. Both ways of holding blocks out must name the same technique for the same training set.
- The leave-one-block-out folds are 18 neighbouring blocks of one patch. They test the next block, not another region, and they were
  designed after the fixed split results had been seen.
- The bootstrap pair weight is the square root of the draw count for each piece (SQ2 used the draw count itself, which counts a pair
  inside a block m times m). `weighting_check_*.csv` shows the difference.

## Known gaps

- Only 7 of the 38 test blocks of the fixed split hold positives, and the 18 blocks of the leave-one-block-out are one patch.
- The labels are presence-only and observer-driven (NDFF). A ranking can partly reflect where observers have looked.
- The tuning AUC is always positives against surveyed negatives of the same block and size class (the ranking view), also for background-trained models, so no model is tuned for the network view.
- The input is a monthly median over 2018 to 2025, not a series per year.
- The Docker image is untested.

## Data and credentials

The input files come from the data preparation and the SQ2 scripts and are not in git. No credentials are used or stored in
these scripts.
