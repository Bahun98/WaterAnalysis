# SQ4: turning sparse, imprecisely located field records into training and validation data

Question: how can sparse and imprecisely located field records, such as NDFF observations, be turned into reliable training and
validation data for these AI techniques?

These scripts answer the Lab part (model validation) and the Showroom part (benchmark test) of SQ4, plus a label audit that feeds the
Library part. The Library part (literature study) is in the report. The scripts reuse the SQ3 tables (water pieces, monthly Sentinel-2
values, fixed split) and the label metadata of the data preparation (SQ1). They do not fetch anything and need no login.

One model, the SQ3 random forest on the monthly series plus structure (fixed setting, no tuning), is trained with seven label variants and
scored on the same held-out pieces with the same labels, so only the label handling changes.

## Order: data preparation, SQ3, then SQ4

1. The data preparation of SQ1 gives the water pieces and `out/labels_v3/unit_labels.csv`, with the number of target records,
   other records and ambiguous matches per piece.
2. The SQ3 scripts give `sq3/out/features/` (units, background sample, monthly features).
3. Optional, for variant G: `scripts/sq4_strict_labels.py` runs the label step of the data preparation a second time with a 10 m rule
   (needs the NDFF files, the water pieces and the data preparation folder; run it in the environment of the data preparation).
4. Then run the SQ4 scripts below.

The scripts look for their inputs in `sq3` and the `sq1` folder next to it, so `sq1`, `sq3` and `sq4` sit side by side in one parent
folder and nothing has to be copied.

## Label variants

| Key | Positives used in training | Negatives used in training |
|---|---|---|
| A | all (the SQ3 setting) | background sample |
| B | only without an ambiguous record match | background sample |
| C | only with 2 or more target records | background sample |
| G | only those that stay positive when records must be within 10 m (and state at most 10 m uncertainty) | background sample |
| D | all | surveyed negatives and background together |
| E | all | surveyed negatives only |
| F | all | surveyed negatives with 3 or more other-plant records |

Test labels are either all labels or "clean" (positives with an ambiguous match left out of the scoring). Validation schemes: the SQ3
fixed split, SQ3 leave-one-block-out (18 neighbouring blocks), and on the whole data set five random folds, five block folds and five
buffered block folds (the buffer leaves out the 8 neighbouring blocks of each test block).

## Folder layout

```
sq4/
  scripts/        the .py files
  out/
    audit/        label audit (sparsity, ambiguity, 10 m rule, documentation of negatives)
    lab/          a score per held-out piece and label variant, and the training composition
    showroom/     the benchmark tables and the text report
    figures/      figures for the report
    labels_strict10/  only if you run sq4_strict_labels.py (unit_labels.csv, label_summary.csv)
  requirements.txt
  Dockerfile
```

## Scripts

| Script | What it does | Writes to |
|---|---|---|
| `sq4_common.py` | shared helpers: loads the SQ3 tables, the label metadata and the label variants, builds the training rows and weights | (nothing) |
| `sq4_audit.py` | the label audit: how many positives rest on one record, how many have an ambiguous match, how many pass the 10 m rule, documentation of surveyed negatives, clustering over blocks, record years | `out/audit` |
| `sq4_strict_labels.py` | optional: reruns the label step of the data preparation with the 10 m rule and keeps only `unit_labels.csv` and `label_summary.csv` (it deletes the record-level file, which holds coordinates) | `out/labels_strict10` |
| `sq4_lab.py` | Lab: trains the random forest per label variant and scores the held-out pieces in every validation scheme | `out/lab` |
| `sq4_showroom.py` | Showroom: scores every variant with the same metrics and block draws, paired differences to variant A, verdicts, and the validation scheme comparison | `out/showroom` |
| `sq4_figures.py` | the three figures of the report | `out/figures` |
| `run_all.py` | runs the steps above in order | |

## How to run

Windows (PowerShell), from the `sq4` folder:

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

Without the strict-position labels variant G is left out and a message says so. To include it, run the strict step first, or let
`run_all.py` do it: `python scripts/run_all.py --strict-prep ..\preprocessing` (the folder of the data preparation, with its NDFF files).
The full run takes about 10 minutes on 2 processor cores (129 model fits, about 8 minutes, plus about 1 minute for variant G, and a few seconds for the rest).

Docker (the image only holds Python and the libraries; the data stays in your folders). From the `sq4` folder:

```
docker build -t sq4 .
docker run --rm -v "$PWD/..":/work -w /work/sq4 sq4
```

The Dockerfile has not been built or run by the author (no Docker engine was available while writing it), so test it once. The strict
label step needs the geospatial libraries of the data preparation and is not meant to run inside this image.

Options of `run_all.py`: `--schemes fixed,lobo,vs` (which validation schemes the Lab step runs; do not rerun with a subset in place, it
overwrites `out/lab/pred_labels.csv`), `--jobs 2`, `--strict-prep DIR`.

## Numbers to check after a run

Label audit: positives are 0.9 % of the pieces, any NDFF label 3.1 %; 47 % of the positives rest on one record; 38.4 % have an ambiguous
match; 88.8 % (907 of 1,021) pass the 10 m rule.

Variant A (all positives, background negatives): fixed split AUC 0.548 and 0.549 of positives found at 20 % effort; leave-one-block-out
AUC 0.476 and 0.492 found. Validation schemes for A: random folds AUC 0.550 and 0.686 found; block folds 0.489 and 0.574; buffered block
folds 0.372 and 0.370 (with about 1,046 training pieces per fold against about 5,209, so it is confounded with data loss).

Under the stated rule (found-at-20 % difference interval above 0 and AUC difference not negative) no variant improves on A.

Small differences in the last decimals can occur on another processor or library version. Every random choice uses seed 2026 (the
forest uses seed 0).

## Choices worth knowing

- Units, labels, blocks and the fixed split come from the data preparation and SQ3. SQ4 does not change them.
- Variants D, E and F raise the AUC among surveyed pieces and lower the share found over the whole network. The network view counts the
  background sample as unlabelled pieces, so those variants answer a different question than the screening job.
- Variant G needs a second run of the label step. Records without a stated uncertainty count as 30 m, so the 10 m rule excludes them.
- The verdict rule was written before the results; I added labels for the trade-off cases after the first run, the rule for "improves
  on A" did not change.
- The buffered validation is confounded with the amount of training data. Read it as a warning about leakage, not as a size of it.

## Known gaps

- Only 7 of the 38 test blocks of the fixed split hold positives, and the 18 blocks of the leave-one-block-out are one patch, designed
  after the SQ3 fixed results had been seen.
- The labels are presence-only and observer-driven; a better ranking against these labels can partly reflect where observers have been.
- 65.5 % of the positives have all their target records in one year, while the images are a median over 2018 to 2025.
- No model tuning here: one fixed random forest setting.
- The Docker image is untested.

## Data and credentials

The input files come from the data preparation and the SQ3 scripts and are not in git. `label_records.csv` (record coordinates) must
not be committed or shared; `sq4_strict_labels.py` deletes the copy it makes. No credentials are used or stored in these scripts.
