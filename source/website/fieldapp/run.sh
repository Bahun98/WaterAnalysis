#!/usr/bin/env bash
# Starts the dashboard on http://localhost:8080 . The ranking files are read from ./data (or RANKING_DIR).
# SHOW_NDFF_STATUS=false hides everything that comes from NDFF records.
set -euo pipefail
cd "$(dirname "$0")"
RANKING_DIR="${RANKING_DIR:-./data}" exec java -jar backend/target/screening-api-0.1.0.jar
