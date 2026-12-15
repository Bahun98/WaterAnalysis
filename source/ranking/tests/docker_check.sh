#!/usr/bin/env bash
# Build the ranking image and run the tests inside it.
# Run it on the VM that has Docker, from the ranking folder:
#     bash tests/docker_check.sh
# The full output goes to docker_check.log (keep it as evidence that the image builds and runs).
set -euo pipefail
cd "$(dirname "$0")/.."
{
  date -u +"%Y-%m-%d %H:%M UTC"
  docker version --format 'Docker {{.Server.Version}}'
  docker build -t ranking .
  docker run --rm --entrypoint sh -v "$PWD/..":/work -w /work/ranking ranking \
    -c "python --version && pip install -q -r requirements-test.txt && python -m pytest tests -q"
  echo "docker check finished"
} 2>&1 | tee docker_check.log
