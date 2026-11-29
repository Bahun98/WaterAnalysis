# Field interface / dashboard: ranked water pieces

Web dashboard for the last step of the thesis "Invasive Aquatic Vegetation Screening" (De Dommel and Aa en Maas).
It shows the **ranked list** made by the ranking step on a map, so people can filter it, click a piece, plan a field day
and download the pieces they want to check.

**It is a screening aid, not a confirmation.** A high rank means "check here first". Nothing on the screen says a plant is there.

- Backend: Spring Boot 4.1 (Java 21), reads the ranking files into memory and serves a small REST API.
- Frontend: Angular 22 + Leaflet. The built site is served by the Spring Boot application itself (one process, one port).

## What you can do

| Where | What |
|---|---|
| Map | Points coloured by effort band (first 5 %, 5 to 10 %, 10 to 20 %, 20 to 30 %, rest). Black ring = NDFF record of a target plant. Click a point for the details. |
| Left panel | Ranking mode (one list, or ditches and areas ranked apart), effort bands, kind of water, water board, NDFF status, minimum score, search on piece id or 5-km block, CSV download of the current selection. |
| Piece tab | Ranks, score, band, size, block, position, links to Google Maps and OpenStreetMap for navigating there, copy position. |
| Ranked list tab | Paged table of the current selection, click a row to zoom to it. |
| Blocks tab | The 154 5-km blocks sorted by how many pieces they have in the first 5 % of effort (plan one field day per block). |
| About tab | How well the ranking worked on held-out blocks, the band limits, and the caveats. |

## Run it

You need Java 21, Maven and Node 20+ (Node 22 was used). The ranking files (`ranked_list.csv`, `band_cutoffs.csv`,
`ranking_report.txt`) come from `scripts/rank_pieces.py` of the ranking step; put them in `./data`.

```bash
./build.sh      # builds the Angular site into the Spring Boot jar (about a minute)
./run.sh        # http://localhost:8080
```

Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `RANKING_DIR` | `./data` | Folder with the three ranking files. |
| `SHOW_NDFF_STATUS` | `true` | `false` hides the NDFF status of each piece (column, filter, black ring). The scores themselves still come from a model trained on NDFF records. |
| `CORS_ORIGIN` | `http://localhost:4200` | Origin of `ng serve`, only needed in development. |
| `SERVER_PORT` | `8080` | Port. |

Development: run the backend (`./run.sh`), then in `frontend/` run `npm start` (port 4200, `/api` is proxied to 8080).

New ranking: re-run the ranking step, copy the three files to `./data` and restart the application. The list is read once at start-up.

Docker (not tested, no Docker daemon was available): `docker build -t screening-dashboard .` then
`docker run -p 8080:8080 -v "$PWD/data:/data:ro" screening-dashboard`.

## API

All GET, all JSON unless noted. Filters are the same everywhere: `ranking` (`pooled` or `kind`), `bands` (comma list of 5, 10, 20, 30, 100;
100 = the rest), `kind` (`line` or `area`), `board`, `status` (`recorded`, `surveyed`, `sample`), `minScore`, `q`, `bbox` (`minLon,minLat,maxLon,maxLat`).

| Endpoint | Returns |
|---|---|
| `/api/summary` | Counts per band, kind, board and status; band cut-offs; share found at 5/10/20/30 % effort; AUC; map bounds. |
| `/api/pieces?...&sort=rank\|score\|size&offset=0&limit=50` | One page of pieces (limit at most 500). |
| `/api/pieces.geojson?...` | Compact GeoJSON points for the map. |
| `/api/pieces/{id}` | One piece (404 if unknown). |
| `/api/blocks` | One row per 5-km block. |
| `/api/export.csv?...` | CSV of the selection. |

## Tested

- 5 JUnit tests on a small synthetic list (parsing, band filter in both ranking modes, kind and status filters, CSV quoting).
- Every endpoint called with curl on the real ranked list (6,511 pieces): counts match the ranking report (738 / 631 / 961 / 934 / 3,247 per band).
- The built site opened in headless Chrome (Playwright): filters, list, detail, blocks and zoom work, no console errors.
  Map tiles were blocked in that sandbox (no internet), so the base map itself was not seen.

## Limits (read before showing it to others)

- Only the 6,511 sampled pieces are ranked (out of about 115,000 in the network). The random-sample pieces stand for 12 to 40 network pieces each.
  The dense clusters on the map are where NDFF records exist, not necessarily where the water is densest.
- A ditch or stream is drawn as one point (its middle), not as a line.
- On held-out blocks the ranking finds 29 / 43 / 57 / 69 % of the recorded pieces at 5 / 10 / 20 / 30 % of the effort (random: 5 / 10 / 20 / 30 %).
  Against surveyed places without a record it is at coin-flip level (AUC 0.49).
- Assumption, not tested: NDFF records follow where observers look.
- Open: the NDFF licence for showing the status column outside the team has not been checked (`SHOW_NDFF_STATUS=false` hides the status per piece, not the model scores).
- The base map is OpenStreetMap and needs internet. Change `TILE_URL` in `frontend/src/app/map-view.ts` to use another tile service.
- No logging in, no field notes and no check-in of visited pieces are saved: the application only reads the list.
- Angular unit tests were not written (only the backend has tests).
