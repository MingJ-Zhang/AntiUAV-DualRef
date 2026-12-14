#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data}"
DATASET="${1:-tduav}"
CONFIG="${2:-full_paired}"
OUTPUT_DIR="${3:-./outputs/${DATASET}_${CONFIG}_8f}"

python benchmarks/train.py \
  --protocol "${DATA_ROOT}/protocol/${DATASET}" \
  --cache "${DATA_ROOT}/cache/${DATASET}/8" \
  --vision "${DATA_ROOT}/vision/${DATASET}/8" \
  --config "${CONFIG}" \
  --output "${OUTPUT_DIR}"
