#!/usr/bin/env bash
# Build the hermetic image and run the unit + functional suites inside it.
#
#   ./functional_tests/run.sh            # build + run everything
#   ./functional_tests/run.sh functional # only the functional suite
#   ./functional_tests/run.sh unit       # only the unit suite
#
# The tests run without a network. IMAGE names the image to build.
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE=${IMAGE:-ai-houkai-functional}

case "${1:-all}" in
  functional) CMD="pytest -v functional_tests" ;;
  unit)       CMD="pytest -q tests" ;;
  all)        CMD="" ;;   # use the image's default CMD (unit + functional)
  *)          echo "usage: $0 [all|unit|functional]" >&2; exit 2 ;;
esac

echo ">> building $IMAGE …"
docker build -f functional_tests/Dockerfile -t "$IMAGE" .

echo ">> running tests in container …"
if [ -n "$CMD" ]; then
  docker run --rm --network none "$IMAGE" sh -c "$CMD"
else
  docker run --rm --network none "$IMAGE"
fi
