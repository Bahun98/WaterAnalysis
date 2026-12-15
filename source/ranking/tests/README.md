# Tests of the ranking step

37 automated tests. They fetch nothing and need no login.

| File | What it checks | Needs |
|---|---|---|
| `test_ranking_logic.py` (17) | The rules the ranking is built on: share found at x % effort, AUC per block and size class, block folds (a held-out block never reaches the training rows), background weights, size classes, bootstrap draws. Small made-up tables, so every number can be worked out by hand | nothing |
| `test_ranked_list.py` (13) | The delivered list against the numbers in the README and the reports: 6,511 pieces, 1,021 / 2,530 / 2,960 per group, 738 / 631 / 961 / 934 / 3,247 per band, 0.294 / 0.430 / 0.574 / 0.694 found at 5 / 10 / 20 / 30 % effort, AUC 0.489, the share found per class (Table 5 of the Proof of Concept report), effort definition, within-kind rule, no personal columns | `ranked_list.xlsx` or `out/ranked_list.csv` |
| `test_draw_check_sample.py` (7) | `scripts/draw_check_sample.py`, the random sample of low-ranked pieces for the field check | the same list |

## Run

From the ranking folder:

```
python -m pip install -r requirements.txt -r requirements-test.txt
python -m pytest
```

Small differences in the last decimals are allowed (0.002), because the list holds rounded efforts and weights.

## Sample of low-ranked pieces

```
python scripts/draw_check_sample.py --n 50 --seed 2026
```

Writes `check_sample_seed2026.csv`: 50 pieces of the 30 to 100 % band without an NDFF record of a target plant, drawn at random with a
fixed seed, sorted by block and rank. Options: `--kind line|area`, `--only-no-record`, `--band`, `--out`.

## Docker

On a machine with Docker: `bash tests/docker_check.sh`. It builds the image, runs the tests inside it and writes `docker_check.log`.
This has not been run yet (no Docker engine was available when the tests were written).
