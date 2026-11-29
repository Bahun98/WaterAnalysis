#!/usr/bin/env bash
# Builds the Angular site and puts it inside the Spring Boot application, then builds the jar.
# Needs Node 20+ and Java 21 + Maven. Run from the fieldapp folder: ./build.sh
set -euo pipefail
cd "$(dirname "$0")/frontend"
npm ci
npx ng build --configuration production
OUT="dist/frontend/browser"
[ -d "$OUT" ] || OUT="dist/frontend"
rm -rf ../backend/src/main/resources/static
mkdir -p ../backend/src/main/resources/static
cp -r "$OUT"/. ../backend/src/main/resources/static/
cd ../backend
mvn -q -DskipTests package
echo "Built backend/target/screening-api-0.1.0.jar"
