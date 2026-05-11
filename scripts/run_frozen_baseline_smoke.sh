#!/usr/bin/env bash
# Smoke test: run a single worker on 7scenes to verify the pipeline end-to-end.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/wly/Proj/Reconstruction_TTA}"
cd "${PROJECT_ROOT}"

echo "=== Smoke Test: Frozen Baseline on 7scenes (1 worker, 1 GPU) ==="

CUDA_VISIBLE_DEVICES=0 python tools/run_frozen_baseline.py \
    --config configs/experiments/frozen_baseline_datasets.yaml \
    --dataset 7scenes \
    --output-root outputs/frozen_baseline_smoke \
    --device cuda:0 \
    --num-workers 1 --worker-rank 0 \
    --checkpoint checkpoint/model.pt

echo ""
echo "=== Aggregating results ==="
python tools/aggregate_frozen_baseline.py outputs/frozen_baseline_smoke
echo ""
echo "Smoke test passed."
