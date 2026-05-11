#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate meta-tta-recon-vggt

python tools/prepare_datasets.py --datasets kitti spring --spring-mode minimal "$@"
