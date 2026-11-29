# Python plus the pinned libraries; data is mounted, not copied in.
# Build (from the ranking folder):   docker build -t ranking .
# Run (from the ranking folder; the parent folder holds sq1, sq3, sq4 and ranking and is mounted as /work):
#   docker run --rm -v "$PWD/..":/work -w /work/ranking ranking --water /work/sq1/out/water/water_units.csv
FROM python:3.13-slim
WORKDIR /work/ranking
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts ./scripts
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/rank_pieces.py"]
