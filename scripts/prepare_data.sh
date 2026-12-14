#!/usr/bin/env bash
set -euo pipefail

# Example data preparation script for TDUAV and ARGUS-VQA caches.
DATA_ROOT="${DATA_ROOT:-./data}"
DATASET="${1:-tduav}"
FRAMES="${2:-8}"

python benchmarks/prepare.py \
  --protocol "${DATA_ROOT}/protocol/${DATASET}" \
  --cache "${DATA_ROOT}/cache/${DATASET}/${FRAMES}" \
  --frames "${FRAMES}"
