# How to run the pre-processing (steps 1 to 4)

Pre-processing turns the raw sources into one table with a row per water unit: a label, a train or test assignment and the
satellite features. It makes no model and no ranking. The sub-question reports (SQ2 and later) start from its outputs.

## 0. One-time setup (Windows, PowerShell)
1. Install Python 3.11 or newer from python.org (tick "Add python to PATH").
2. Make a folder, for example `preprocessing`, and put everything from the zip in it.
3. In that folder:
```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 1. Folder layout (everything next to run_pipeline.py)
```
preprocessing/
  run_pipeline.py  water_network.py  label_units.py  raster_features.py  make_points_input.py
  negative_taxa_aquatic.txt          (in the zip)
  gbif_reference_candidates.csv      (in the zip, optional, see section 4)
  nl_waterboards_aoi.geojson         (in the zip)
  ndff/                              all NDFF .gpkg files
  output_national/                   the CDSE yearly composites: nl_s2_*/openEO.tif (from the fetch, section 5)
```

## 2. Run
```
python run_pipeline.py --dry-run
python run_pipeline.py --extra-records gbif_reference_candidates.csv
```
The dry run prints the commands and checks your packages, and runs nothing. The second command runs steps 1 to 3.
To run only some steps: `python run_pipeline.py --steps 2-3`, or `--steps 4` for the optional step 4. It stops at the first step that fails.

## 3. The steps, and what to check after each

| Step | Script | What it does | Check |
|---|---|---|---|
| 1 | water_network.py | Downloads TOP10NL water from PDOK (needs internet) and cuts it into units | `output_water/water_summary.csv`: 115,109 units |
| 2 | label_units.py | NDFF records to positive / surveyed negative / unlabelled, plus the train/test split | `output_labels/label_summary.csv`: 1,103 positive units and 3,240 surveyed negatives (28 squares and the GBIF file) |
| 3 | raster_features.py | Reads the yearly satellite tifs at every unit | `output_features/raster_features_wide.csv`: 115,109 rows |
| 4 | make_points_input.py | Builds the location file for the monthly fetch (optional, run with `--steps 4`) | `output_points_input/locations_labelled.geojson`: all positive units, all surveyed negatives and 3,000 background units |

Step 2 is needed again only when NDFF files change. Step 1 only when the water map should be refreshed. The split is made from
block coordinates and a seed (750), so adding NDFF files does not move an existing block to the other side.

Step 4 draws a new background sample from the current labels. The monthly values used so far come from the earlier file, which was
built from the labels of the first 20 NDFF squares (6,514 units). Keep that file, and run step 4 again only when you also fetch
the monthly values again.

## 4. Note on the GBIF file
The labels were made with `gbif_reference_candidates.csv` (226 records of the target plants) as an extra records file. It is an
optional input, and the NDFF records alone also work. Decide with your supervisor which one you report, then keep it the same
for every later run.

## 5. The satellite fetches (not part of run_pipeline.py)
They run on the VM with Docker through `run_fetch_docker.sh`, one fetch at a time:
- `national` gives the yearly composites (NDVI and NDWI, April to October, per board and year). Step 3 reads these tifs.
- `points` gives the monthly values for the units in `locations_labelled.geojson` (returned as `s2_monthly.csv`).

The Copernicus login is interactive, so no password or token is kept in any script.

## 6. If something fails
- "Missing Python packages": run the pip line it prints.
- Step 2 says no .gpkg files: the `ndff` folder is empty or has another name. Use `--ndff FOLDER`.
- Step 3 finds no tif files: check that `output_national/nl_s2_..../openEO.tif` exists, or use `--tifs FOLDER`.
- Step 1 fails: it needs internet and the PDOK site. Run it again, it keeps what it already downloaded.
