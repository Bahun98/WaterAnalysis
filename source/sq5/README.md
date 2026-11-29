# SQ5: measuring the success of a screening tool

Question: how should the success of a screening tool be measured when the aim is to reduce the area that needs manual checking,
rather than to maximize accuracy?

These scripts answer the Lab part (model evaluation) and the computed part of the Showroom (ethical check: does the ranking
deprioritise groups of places?) of SQ5. The Library, Workshop and Field parts (literature study, gap analysis, interview guide) and the
design and GDPR parts of the ethical check are in the report. SQ5 trains nothing: it measures the SQ3 predictions. The scripts do not
fetch anything and need no login.

## Order: SQ3, then SQ5

The SQ3 scripts give `sq3/out/features/` and the held-out predictions `sq3/out/lab/pred_<scheme>_<mode>.csv`. Put the `sq3` folder next
to `sq5` (`source/sq3`, `source/sq5`). When the final labels of SQ4 are chosen and a new ranking exists, the same scripts can score it
by pointing `sq5_common.py` at the new prediction files.

## Folder layout

```
sq5/
  scripts/        the .py files
  out/
    metrics/      accuracy view and effort view per method, bootstrap intervals, rank agreement, per-block results
    fairness/     coverage by water kind, size class, species and documentation; the within-class rules
    figures/      figures for the report
  requirements.txt
  Dockerfile
```

## Scripts

| Script | What it does | Writes to |
|---|---|---|
| `sq5_common.py` | loads the SQ3 predictions and weights; the cost-effectiveness curve with found at fixed effort, effort at fixed recall and Popt | (nothing) |
| `sq5_metrics.py` | accuracy view (top-K accuracy, F1, AUC, average precision, accuracy of predicting nothing) and effort view (found at 5, 10, 20, 30 % effort, lift, area saved at 50 and 80 % recall, Popt), block bootstrap, per-block stability, Spearman rank agreement | `out/metrics` |
| `sq5_fairness.py` | groups the selected effort and the found positives by water kind, size class, species and documentation at 20 % effort; tests the top 20 % inside every water kind and size class (`--method RF_m --effort 0.20`) | `out/fairness` |
| `sq5_figures.py` | the three figures of the report | `out/figures` |
| `run_all.py` | runs the steps above in order | |

## How to run

Windows (PowerShell), from the `sq5` folder:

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

The run takes under a minute on 2 processor cores.

Docker (the image only holds Python and the libraries; the data stays in your folders). From the `sq5` folder:

```
docker build -t sq5 .
docker run --rm -v "$PWD/..":/work -w /work/sq5 sq5
```

The Dockerfile has not been built or run by the author (no Docker engine was available while writing it), so test it once.

## Measures

Effort of a piece is its ditch length, or four times the square root of its area for a pond or lake. Background pieces are weighted to the
unlabelled pieces they stand for, as in SQ3. Random order finds 0.20 of the positives at 20 % effort. Ties in a score are treated as random
order in expectation. The block bootstrap uses 300 draws, seed 2026, the same draws as SQ3.

| Measure | Meaning |
|---|---|
| found at 5, 10, 20, 30 % effort | share of positives found when checking from the top of the ranking |
| lift at 20 % | found at 20 % effort divided by 0.20 |
| area saved at 50 and 80 % recall | share of the effort that can be skipped before that share of positives is found |
| Popt | area under the cost-effectiveness curve, scaled between the worst and the best ranking of the same pieces |
| accuracy, F1, precision, recall of the top-K call | K is the number of positives; shown next to the accuracy of calling nothing positive |
| rank agreement | Spearman correlation between accuracy-type and effort-type measures over the five methods |

## Numbers to check after a run

Share of positives found at 20 % effort over the whole network (random order finds 0.20), rankings trained against the background sample;
these are the same numbers as in SQ3:

| Run | Threshold (T1) | Structure only (S0) | Random forest | Gradient boosting | Temporal CNN |
|---|---|---|---|---|---|
| Fixed split | 0.040 | 0.296 | 0.588 | 0.575 | 0.668 |
| Leave-one-block-out | 0.207 | 0.231 | 0.480 | 0.466 | 0.469 |

Area saved at 80 % of positives found: random forest 0.579 (fixed split) and 0.426 (leave-one-block-out); threshold 0.139 and 0.183.
Accuracy of calling nothing positive: 0.992 and 0.956, above the top-K accuracy of every method.

Small differences in the last decimals can occur on another processor or library version, mostly for the neural network.

## Choices worth knowing

- The 20 % effort and 80 % recall levels are reporting points I fixed before computing, not targets. They are meant to be replaced by the
  levels that the planners set (see the interview guide in the report).
- The within-kind and within-size-class rules were added after the first audit showed that narrow ditches are found less often.
- A group is flagged when it has at least 10 positives and its share found is below half of the overall share.
- Only SQ3 rankings are scored here. The ranking from the final SQ4 labels has to be scored again.

## Known gaps

- Few blocks: 7 test blocks of the fixed split hold positives and 5 hold 5 or more; the 18 blocks of the leave-one-block-out are one patch.
- Positives are NDFF records, so "found" counts where observers have been.
- Effort is a proxy (length, or four times the square root of the area), not hours or cost.
- The fairness audit covers four groupings, not every way a ranking could disadvantage a place.
- The Docker image is untested.

## Data and credentials

The input files come from SQ3 and are not in git. No personal data or record-level coordinates are read. No credentials are used or stored
in these scripts.
