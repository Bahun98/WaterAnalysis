# SQ5 image: Python plus the pinned libraries. The data stays outside the image.
# Build (from the sq5 folder):   docker build -t sq5 .
# Run (from the sq5 folder; the parent folder holds sq3 and sq5 and is mounted as /work):
#   docker run --rm -v "$PWD/..":/work -w /work/sq5 sq5
FROM python:3.13-slim
WORKDIR /work/sq5
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts ./scripts
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/run_all.py"]
