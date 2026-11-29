# SQ4 image: Python plus the pinned libraries. The data stays outside the image.
# Build (from the sq4 folder):   docker build -t sq4 .
# Run (from the sq4 folder; the parent folder holds sq1, sq3 and sq4 and is mounted as /work):
#   docker run --rm -v "$PWD/..":/work -w /work/sq4 sq4
# Options go after the image name, e.g.:  docker run --rm -v "$PWD/..":/work -w /work/sq4 sq4 --schemes fixed
FROM python:3.13-slim
WORKDIR /work/sq4
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts ./scripts
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/run_all.py"]
