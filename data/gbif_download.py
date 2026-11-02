import os
import time
import zipfile
import pandas as pd
from dotenv import load_dotenv
from pygbif import species, occurrences as occ

load_dotenv()  # reads .env in this folder and sets GBIF_USER/GBIF_PWD/GBIF_EMAIL

# 1. Resolve each species name to its GBIF taxonKey
SPECIES_NAMES = [
    "Hydrocotyle ranunculoides",   # floating pennywort
    "Ludwigia grandiflora",        # water primrose (large)
    "Ludwigia peploides",          # water primrose (small)
    "Crassula helmsii",            # New Zealand pygmyweed
]

GBIF_BACKBONE_KEY = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"

taxon_keys = []
for name in SPECIES_NAMES:
    match = species.name_backbone(
        scientificName=name, taxonRank="species", checklistKey=GBIF_BACKBONE_KEY
    )
    usage = match["usage"]
    key = int(usage["key"])
    print(f"{name}: taxonKey {key} (matched as {usage.get('name')})")
    taxon_keys.append(key)

# 2. Build the predicate and submit the download request
taxon_key_list = ", ".join(str(k) for k in taxon_keys)

predicates = [
    "country = NL",
    "year >= 2017",
    f"taxonKey in [{taxon_key_list}]",
]

print("\nSubmitting download request...")
download_key = occ.download(
    predicates, format="SIMPLE_CSV", checklistKey=GBIF_BACKBONE_KEY
)[0]
print("Download key:", download_key)

# 3. Poll until GBIF has built the file
while True:
    meta = occ.download_meta(key=download_key)
    status = meta["status"]
    print("Status:", status)
    if status == "SUCCEEDED":
        break
    if status in ("KILLED", "FAILED", "CANCELLED"):
        raise RuntimeError(f"Download {download_key} ended with status {status}")
    time.sleep(30)

print("DOI:", meta["doi"])  # cite this exact DOI in your methods section

# 4. Fetch and unzip the result
out_dir = "gbif_export"
os.makedirs(out_dir, exist_ok=True)
occ.download_get(download_key, path=out_dir)

zip_path = os.path.join(out_dir, f"{download_key}.zip")
with zipfile.ZipFile(zip_path) as z:
    z.extractall(out_dir)
    csv_name = next(n for n in z.namelist() if n.endswith(".csv"))

# 5. Load it (SIMPLE_CSV is tab-separated, despite the name)
df = pd.read_csv(os.path.join(out_dir, csv_name), sep="\t", low_memory=False)
print(f"\n{len(df)} records loaded from {csv_name}")
print(df["species"].value_counts())