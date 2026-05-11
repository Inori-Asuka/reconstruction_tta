#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate meta-tta-recon-vggt
python tools/run_tta.py --config configs/training/vggt_vpt_photometric.yaml
python tools/run_tta.py --config configs/training/vggt_vpt_full_partial.yaml
python tools/run_tta.py --config configs/training/vggt_vpt_consensus_consistency.yaml
