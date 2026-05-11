#!/usr/bin/env bash
# ============================================================================
# Frozen VGGT Baseline — Single-node Multi-GPU Evaluation
# ============================================================================
# Launches 2 worker processes per GPU across all local GPUs, sharding each
# dataset's sequences across workers.  Processes datasets sequentially.
#
# Usage:
#   # Default (8 GPUs, 2 procs/GPU, all datasets):
#   bash scripts/run_frozen_baseline_all.sh
#
#   # Custom GPU count and output root:
#   NUM_GPUS=4 PROCS_PER_GPU=1 bash scripts/run_frozen_baseline_all.sh
#
#   # Only specific datasets:
#   DATASETS="7scenes,kitti_odometry" bash scripts/run_frozen_baseline_all.sh
#
#   # Skip prediction saving (faster, less disk):
#   SAVE_PRED_FLAG="--no-save-pred" bash scripts/run_frozen_baseline_all.sh
# ============================================================================

set -euo pipefail

# --- Configuration -----------------------------------------------------------
PROJECT_ROOT="${PROJECT_ROOT:-/wly/Proj/Reconstruction_TTA}"
CONDA_ENV="${CONDA_ENV:-meta-tta-recon-vggt}"
CONFIG_PATH="${CONFIG_PATH:-configs/experiments/frozen_baseline_datasets.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/frozen_baseline}"
CHECKPOINT="${CHECKPOINT:-checkpoint/model.pt}"

NUM_GPUS="${NUM_GPUS:-8}"
PROCS_PER_GPU="${PROCS_PER_GPU:-2}"
TOTAL_WORKERS=$((NUM_GPUS * PROCS_PER_GPU))

SAVE_PRED_FLAG="${SAVE_PRED_FLAG:-}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/worker_logs}"

# Comma-separated list of datasets to run (default: all from config)
DATASETS="${DATASETS:-}"

# --- Setup -------------------------------------------------------------------
cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

# Resolve Python
PYTHON_BIN="${PYTHON_BIN:-$(which python3 || echo python3)}"

echo "======================================================================"
echo "FROZEN VGGT BASELINE — SINGLE-NODE MULTI-GPU EVALUATION"
echo "======================================================================"
echo "  Project:       ${PROJECT_ROOT}"
echo "  Conda env:     ${CONDA_ENV}"
echo "  Config:        ${CONFIG_PATH}"
echo "  Output:        ${OUTPUT_ROOT}"
echo "  Checkpoint:    ${CHECKPOINT}"
echo "  GPUs:          ${NUM_GPUS}"
echo "  Procs/GPU:     ${PROCS_PER_GPU}"
echo "  Total workers: ${TOTAL_WORKERS}"
echo "  Log dir:       ${LOG_DIR}"
echo "  Save pred:     $([[ -z "${SAVE_PRED_FLAG}" ]] && echo "yes" || echo "no")"
echo "======================================================================"

# --- Resolve dataset list ----------------------------------------------------
if [[ -n "${DATASETS}" ]]; then
    IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"
else
    # Extract dataset names from the YAML config
    mapfile -t DATASET_LIST < <(
        "${PYTHON_BIN}" -c "
import yaml, sys
cfg = yaml.safe_load(open('${CONFIG_PATH}'))
for d in cfg['datasets']:
    print(d['name'])
"
    )
fi

echo ""
echo "Datasets to evaluate (${#DATASET_LIST[@]}):"
for ds in "${DATASET_LIST[@]}"; do
    echo "  - ${ds}"
done
echo ""

# --- Main loop ---------------------------------------------------------------
START_TIME=$SECONDS

for DS_IDX in "${!DATASET_LIST[@]}"; do
    DATASET="${DATASET_LIST[$DS_IDX]}"
    DS_NUM=$((DS_IDX + 1))
    DS_TOTAL="${#DATASET_LIST[@]}"

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "[${DS_NUM}/${DS_TOTAL}] Evaluating: ${DATASET}"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    DS_START=$SECONDS
    PIDS=()

    for ((w=0; w<TOTAL_WORKERS; w++)); do
        GPU_ID=$((w % NUM_GPUS))
        LOG_FILE="${LOG_DIR}/${DATASET}_worker_${w}_of_${TOTAL_WORKERS}.log"

        CUDA_VISIBLE_DEVICES=${GPU_ID} \
            "${PYTHON_BIN}" tools/run_frozen_baseline.py \
                --config "${CONFIG_PATH}" \
                --dataset "${DATASET}" \
                --output-root "${OUTPUT_ROOT}" \
                --device "cuda:0" \
                --num-workers "${TOTAL_WORKERS}" \
                --worker-rank "${w}" \
                --checkpoint "${CHECKPOINT}" \
                ${SAVE_PRED_FLAG} \
            > "${LOG_FILE}" 2>&1 &

        PIDS+=($!)
    done

    echo "  Launched ${TOTAL_WORKERS} workers (PIDs: ${PIDS[*]:0:8}...)"
    echo "  Waiting for completion..."

    # Wait for all workers and track failures
    FAILED=0
    for i in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$i]}"; then
            echo "  [FAILED] worker ${i} (PID ${PIDS[$i]}) — see ${LOG_DIR}/${DATASET}_worker_${i}_of_${TOTAL_WORKERS}.log"
            FAILED=$((FAILED + 1))
        fi
    done

    DS_ELAPSED=$((SECONDS - DS_START))
    if [[ ${FAILED} -eq 0 ]]; then
        echo "  [OK] ${DATASET} completed in ${DS_ELAPSED}s (${DS_ELAPSED} sec)"
    else
        echo "  [WARN] ${DATASET} completed with ${FAILED}/${TOTAL_WORKERS} worker failures in ${DS_ELAPSED}s"
    fi
done

TOTAL_ELAPSED=$((SECONDS - START_TIME))
echo ""
echo "======================================================================"
echo "ALL DATASETS COMPLETE — ${TOTAL_ELAPSED}s total (${TOTAL_ELAPSED} sec)"
echo "======================================================================"

# --- Aggregate results -------------------------------------------------------
echo ""
echo "Aggregating results..."
"${PYTHON_BIN}" tools/aggregate_frozen_baseline.py "${OUTPUT_ROOT}"

echo ""
echo "Done. Results: ${OUTPUT_ROOT}/summary.json"
