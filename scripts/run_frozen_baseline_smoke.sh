#!/usr/bin/env bash
# Smoke test: run a single worker on 7scenes to verify the pipeline end-to-end.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/wly/Proj/Reconstruction_TTA}"
cd "${PROJECT_ROOT}"

CONDA_ENV="${CONDA_ENV:-meta-tta-recon-vggt}"
if [[ "${ACTIVATE_CONDA:-1}" == "1" ]]; then
    if [[ -f "${CONDA_BASE:-/wly/miniconda3}/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "${CONDA_BASE:-/wly/miniconda3}/etc/profile.d/conda.sh"
    elif command -v conda >/dev/null 2>&1; then
        # shellcheck disable=SC1090
        source "$(conda info --base)/etc/profile.d/conda.sh"
    fi
    if command -v conda >/dev/null 2>&1; then
        conda activate "${CONDA_ENV}"
    fi
fi

echo "=== Smoke Test: Frozen Baseline on 7scenes (1 worker, 1 GPU) ==="

CUDA_VISIBLE_DEVICES=0 python tools/run_frozen_baseline.py \
    --dataset-config '{"name":"7scenes","root":"/wly/data/7-scenes","sequence_ids":["chess/seq-03"],"num_frames":8,"frame_stride":10,"sampling_strategy":"uniform","max_candidate_frames":8,"tasks":["depth","pose"]}' \
    --output-root outputs/frozen_baseline_smoke \
    --device cuda:0 \
    --num-workers 1 --worker-rank 0 \
    --checkpoint checkpoint/model.pt \
    --no-save-pred

echo ""
echo "=== Aggregating results ==="
python tools/aggregate_frozen_baseline.py outputs/frozen_baseline_smoke
echo ""
echo "Smoke test passed."
