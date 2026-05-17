#!/usr/bin/env bash
# ============================================================================
# Frozen VGGT Baseline — 2-Node Multi-GPU Evaluation
# ============================================================================
# Extends the single-node script to span two servers (16 GPUs total).
# Launches 2 worker processes per GPU across both nodes.
#
# Usage:
#   # Default (16 GPUs across 2 nodes, 2 procs/GPU = 32 workers):
#   bash scripts/run_frozen_baseline_2node.sh
#
#   # Custom remote host:
#   REMOTE_SSH=root@192.168.1.100 bash scripts/run_frozen_baseline_2node.sh
#
#   # Only specific datasets:
#   DATASETS="7scenes,kitti_odometry" bash scripts/run_frozen_baseline_2node.sh
#
#   # Save predictions as well as metrics:
#   SAVE_PRED_FLAG="" bash scripts/run_frozen_baseline_2node.sh
# ============================================================================

set -euo pipefail

# --- Configuration -----------------------------------------------------------
PROJECT_ROOT="${PROJECT_ROOT:-/wly/Proj/Reconstruction_TTA}"
CONDA_ENV="${CONDA_ENV:-meta-tta-recon-vggt}"
CONFIG_PATH="${CONFIG_PATH:-configs/experiments/frozen_baseline_datasets.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/frozen_baseline}"
CHECKPOINT="${CHECKPOINT:-checkpoint/model.pt}"

NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
PROCS_PER_GPU="${PROCS_PER_GPU:-2}"
TOTAL_WORKERS=$((2 * NUM_GPUS_PER_NODE * PROCS_PER_GPU))  # 32 by default

REMOTE_SSH="${REMOTE_SSH:-root@172.29.157.187}"

LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/worker_logs}"

DATASETS="${DATASETS:-}"

# Metrics-only by default. Set SAVE_PRED_FLAG="" to save per-sequence preds.
SAVE_PRED_FLAG="${SAVE_PRED_FLAG---no-save-pred}"

SSH_OPTIONS=(
    -o BatchMode=yes
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
    -o LogLevel=ERROR
)

absolute_path() {
    local path="$1"
    if [[ "${path}" = /* ]]; then
        printf "%s" "${path}"
    else
        printf "%s/%s" "${PROJECT_ROOT}" "${path}"
    fi
}

REMOTE_OUTPUT_ROOT="${REMOTE_OUTPUT_ROOT:-$(absolute_path "${OUTPUT_ROOT}")}"

# --- Setup -------------------------------------------------------------------
cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

if [[ "${ACTIVATE_CONDA:-1}" == "1" ]]; then
    if [[ -f "${CONDA_BASE:-/wly/miniconda3}/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "${CONDA_BASE:-/wly/miniconda3}/etc/profile.d/conda.sh"
    elif command -v conda >/dev/null 2>&1; then
        # shellcheck disable=SC1090
        source "$(conda info --base)/etc/profile.d/conda.sh"
    else
        echo "WARN: conda not found; using current Python environment."
    fi
    if command -v conda >/dev/null 2>&1; then
        conda activate "${CONDA_ENV}"
    fi
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "ERROR: checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

EXPECTED_CUDA_DEVICE_COUNT="${NUM_GPUS_PER_NODE}" "${PYTHON_BIN}" - <<'PY'
import os
import torch

expected = int(os.environ["EXPECTED_CUDA_DEVICE_COUNT"])
count = torch.cuda.device_count()
print(f"[local preflight] python={os.sys.executable}")
print(f"[local preflight] torch={torch.__version__} cuda={torch.version.cuda}")
print(f"[local preflight] cuda_available={torch.cuda.is_available()} cuda_count={count}")
if not torch.cuda.is_available() or count < expected:
    raise SystemExit(f"expected at least {expected} CUDA devices, got {count}")
PY

echo "======================================================================"
echo "FROZEN VGGT BASELINE — 2-NODE MULTI-GPU EVALUATION"
echo "======================================================================"
echo "  Project:       ${PROJECT_ROOT}"
echo "  Conda env:     ${CONDA_ENV}"
echo "  Config:        ${CONFIG_PATH}"
echo "  Output:        ${OUTPUT_ROOT}"
echo "  Checkpoint:    ${CHECKPOINT}"
echo "  GPUs/node:     ${NUM_GPUS_PER_NODE}"
echo "  Procs/GPU:     ${PROCS_PER_GPU}"
echo "  Total workers: ${TOTAL_WORKERS}"
echo "  Remote host:   ${REMOTE_SSH}"
echo "  Remote output: ${REMOTE_OUTPUT_ROOT}"
echo "  Log dir:       ${LOG_DIR}"
echo "  Save pred:     $([[ "${SAVE_PRED_FLAG}" == *"--no-save-pred"* ]] && echo "no" || echo "yes")"
echo "======================================================================"

echo ""
echo "Checking remote connectivity..."
if ! ssh "${SSH_OPTIONS[@]}" "${REMOTE_SSH}" "echo ok" >/dev/null 2>&1; then
    echo "ERROR: Cannot SSH to ${REMOTE_SSH}"
    echo "  Verify SSH key is set up and host is reachable."
    exit 1
fi
echo "  Remote connection OK"

# Ensure remote output directories exist
ssh "${SSH_OPTIONS[@]}" "${REMOTE_SSH}" "mkdir -p ${REMOTE_OUTPUT_ROOT} ${REMOTE_OUTPUT_ROOT}/worker_logs"

REMOTE_PREFLIGHT="
set -euo pipefail
source /wly/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
cd ${PROJECT_ROOT}
test -f ${CHECKPOINT}
EXPECTED_CUDA_DEVICE_COUNT=${NUM_GPUS_PER_NODE} python - <<'PY'
import os
import torch

expected = int(os.environ['EXPECTED_CUDA_DEVICE_COUNT'])
count = torch.cuda.device_count()
print(f'[remote preflight] python={os.sys.executable}')
print(f'[remote preflight] torch={torch.__version__} cuda={torch.version.cuda}')
print(f'[remote preflight] cuda_available={torch.cuda.is_available()} cuda_count={count}')
if not torch.cuda.is_available() or count < expected:
    raise SystemExit(f'expected at least {expected} CUDA devices, got {count}')
PY
"
ssh "${SSH_OPTIONS[@]}" "${REMOTE_SSH}" "bash -lc $(printf '%q' "${REMOTE_PREFLIGHT}")"

# --- Resolve dataset list ----------------------------------------------------
if [[ -n "${DATASETS}" ]]; then
    IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"
else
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
LOCAL_WORKERS=$((NUM_GPUS_PER_NODE * PROCS_PER_GPU))  # workers per node (16)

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
    REMOTE_PIDS=()

    # --- Launch local workers (ranks 0 .. LOCAL_WORKERS-1) --------------------
    for ((w=0; w<LOCAL_WORKERS; w++)); do
        GPU_ID=$((w % NUM_GPUS_PER_NODE))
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

    echo "  Launched ${LOCAL_WORKERS} local workers (PIDs: ${PIDS[*]:0:8}...)"

    # --- Launch remote workers (ranks LOCAL_WORKERS .. TOTAL_WORKERS-1) -------
    REMOTE_SCRIPT="
set -euo pipefail
source /wly/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
cd ${PROJECT_ROOT}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}
export OMP_NUM_THREADS=${OMP_NUM_THREADS}

pids=()
for ((w=${LOCAL_WORKERS}; w<${TOTAL_WORKERS}; w++)); do
    gpu_id=\$((w % ${NUM_GPUS_PER_NODE}))
    log_file=${REMOTE_OUTPUT_ROOT}/worker_logs/${DATASET}_worker_\${w}_of_${TOTAL_WORKERS}.log

    CUDA_VISIBLE_DEVICES=\${gpu_id} \
        ${PYTHON_BIN} tools/run_frozen_baseline.py \
            --config ${CONFIG_PATH} \
            --dataset ${DATASET} \
            --output-root ${REMOTE_OUTPUT_ROOT} \
            --device cuda:0 \
            --num-workers ${TOTAL_WORKERS} \
            --worker-rank \${w} \
            --checkpoint ${CHECKPOINT} \
            ${SAVE_PRED_FLAG} \
        > \"\${log_file}\" 2>&1 &

    pids+=(\$!)
done

# Wait and report failures
failed=0
for i in \$(seq 0 \$((\${#pids[@]} - 1))); do
    if ! wait \"\${pids[\$i]}\"; then
        echo \"[REMOTE FAILED] worker \$((i + ${LOCAL_WORKERS})) — see ${REMOTE_OUTPUT_ROOT}/worker_logs/${DATASET}_worker_\$((i + ${LOCAL_WORKERS}))_of_${TOTAL_WORKERS}.log\"
        failed=\$((failed + 1))
    fi
done
echo \"REMOTE_DONE:\${failed}\"
"

    # Start remote workers in background via SSH
    ssh "${SSH_OPTIONS[@]}" "${REMOTE_SSH}" "bash -lc $(printf '%q' "${REMOTE_SCRIPT}")" \
        > "${LOG_DIR}/${DATASET}_remote.log" 2>&1 &
    REMOTE_SSH_PID=$!

    echo "  Launched remote workers via SSH (SSH PID: ${REMOTE_SSH_PID})"
    echo "  Waiting for all workers to complete..."

    # Wait for local workers
    LOCAL_FAILED=0
    for i in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$i]}"; then
            echo "  [LOCAL FAILED] worker ${i} (PID ${PIDS[$i]})"
            LOCAL_FAILED=$((LOCAL_FAILED + 1))
        fi
    done

    # Wait for remote completion
    if ! wait "${REMOTE_SSH_PID}"; then
        echo "  [WARN] Remote SSH process exited with error"
    fi

    # Parse remote status from log
    REMOTE_STATUS=$(grep "REMOTE_DONE:" "${LOG_DIR}/${DATASET}_remote.log" 2>/dev/null || echo "REMOTE_DONE:unknown")
    REMOTE_FAILED="${REMOTE_STATUS#REMOTE_DONE:}"
    if ! [[ "${REMOTE_FAILED}" =~ ^[0-9]+$ ]]; then
        REMOTE_FAILED="${LOCAL_WORKERS}"
    fi
    echo "  Remote status: ${REMOTE_FAILED} failures"

    DS_ELAPSED=$((SECONDS - DS_START))
    TOTAL_FAILED=$((LOCAL_FAILED + REMOTE_FAILED))

    if [[ ${TOTAL_FAILED} -eq 0 ]]; then
        echo "  [OK] ${DATASET} completed in ${DS_ELAPSED}s"
    else
        echo "  [WARN] ${DATASET} completed with ${TOTAL_FAILED} worker failures in ${DS_ELAPSED}s"
    fi

    # --- Sync remote results back to local output root -----------------------
    echo "  Syncing remote results..."
    rsync -az -e "ssh ${SSH_OPTIONS[*]}" \
        "${REMOTE_SSH}:${REMOTE_OUTPUT_ROOT}/" "${OUTPUT_ROOT}/" \
        || echo "  [WARN] rsync had errors (some files may not have synced)"
done

TOTAL_ELAPSED=$((SECONDS - START_TIME))
echo ""
echo "======================================================================"
echo "ALL DATASETS COMPLETE — ${TOTAL_ELAPSED}s total"
echo "======================================================================"

# --- Aggregate results -------------------------------------------------------
echo ""
echo "Aggregating results..."
"${PYTHON_BIN}" tools/aggregate_frozen_baseline.py "${OUTPUT_ROOT}"

echo ""
echo "Done. Results: ${OUTPUT_ROOT}/summary.json"
