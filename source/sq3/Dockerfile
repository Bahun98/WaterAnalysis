# SQ3 image: Python plus the pinned libraries. The data stays outside the image.
# Build (from the sq3 folder):   docker build -t sq3 .
# Run (from the sq3 folder; the parent folder holds sq1, sq2 and sq3 and is mounted as /work):
#   docker run --rm -v "$PWD/..":/work -w /work/sq3 sq3
# Options go after the image name, e.g.:  docker run --rm -v "$PWD/..":/work -w /work/sq3 sq3 --modes background
FROM python:3.13-slim
WORKDIR /work/sq3
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts ./scripts
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/run_all.py"]
