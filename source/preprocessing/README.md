# Pre-processing code

The scripts that prepare the data for the thesis: water units, NDFF labels with the train/test split, yearly satellite features
and the location file for the monthly fetch. They make no model and no ranking. The model comparison and the ranking are made in the
sub-question folders (sq3 and later), which read the outputs of these scripts.

Start with RUN_STEPS.md (setup, folder layout, the steps and what to check after each).
One command runs steps 1 to 3: python run_pipeline.py --dry-run, then python run_pipeline.py --extra-records gbif_reference_candidates.csv

| Script | Step | Output folder |
|---|---|---|
| water_network.py | 1 | output_water/ |
| label_units.py | 2 | output_labels/ |
| raster_features.py | 3 | output_features/ |
| make_points_input.py | 4 (optional) | output_points_input/ |
