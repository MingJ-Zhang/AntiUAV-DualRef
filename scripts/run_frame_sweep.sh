#!/usr/bin/env bash
set -euo pipefail

# Run 8/16/24/32-frame uniform sweep baselines vs. 8-frame DualRef-VQA.
DATA_ROOT="${DATA_ROOT:-./data}"
DATASET="${1:-tduav}"

for FRAMES in 8 16 24 32; do
  python benchmarks/baseline.py \
    --protocol "${DATA_ROOT}/protocol/${DATASET}" \
    --cache "${DATA_ROOT}/cache/${DATASET}/${FRAMES}" \
    --frames "${FRAMES}" \
    --output "./outputs/${DATASET}_uniform_${FRAMES}f"
done

bash scripts/train_dualref.sh "${DATASET}" full_paired "./outputs/${DATASET}_dualref_8f"
