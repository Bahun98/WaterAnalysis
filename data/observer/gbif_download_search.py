import time
import pandas as pd
from pygbif import species, occurrences as occ

SPECIES_NAMES = [
    "Hydrocotyle ranunculoides",   # floating pennywort
    "Ludwigia grandiflora",        # water primrose (large)
    "Ludwigia peploides",          # water primrose (small)
    "Crassula helmsii",            # New Zealand pygmyweed
]

FIELDS = ["gbifID", "species", "scientificName", "eventDate", "year",
          "decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters",
          "datasetKey", "dataGeneralizations", "basisOfRecord",
          "identificationVerificationStatus"]

# 1. Resolve each species name to its numeric GBIF Backbone taxonKey
taxon_keys = {}
for name in SPECIES_NAMES:
    match = species.name_backbone(scientificName=name, taxonRank="species", checklistKey=None)
    key = int(match["usage"]["key"])
    print(f"{name}: taxonKey {key}")
    taxon_keys[key] = name

# 2. Page through the search API for each species (300 records per page)
rows = []
for key, name in taxon_keys.items():
    offset = 0
    while True:
        r = occ.search(taxonKey=key, country="NL", year="2017,2026", limit=300, offset=offset)
        for rec in r["results"]:
            rows.append({f: rec.get(f, "") for f in FIELDS})
        offset += 300
        if r["endOfRecords"]:
            break
        time.sleep(0.2)
    print(f"{name}: {sum(1 for row in rows if row['scientificName'] and name.split()[0] in row['scientificName'])} records found")

# 3. Save
df = pd.DataFrame(rows)
df.to_csv("data/observer/gbif_search_export.csv", index=False)
print(f"\n{len(df)} total records saved to gbif_search_export.csv")
print(df["species"].value_counts())