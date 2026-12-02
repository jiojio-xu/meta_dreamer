#!/bin/bash
#SBATCH --job-name=ch4_route
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-metadrive}"

PYTORCH_ROOT="${PYTORCH_ROOT:-/share/home/u23516/code/meta_dreamer-main/pytorch}"
: "${EPISODES:?请设置 EPISODES 为 episode JSONL 路径}"
OUTPUT="${OUTPUT:-$(dirname "${EPISODES}")/routes.json}"
WM_THRESHOLD="${WM_THRESHOLD:-0.3}"

cd "${PYTORCH_ROOT}"
mkdir -p "$(dirname "${OUTPUT}")" logs
python route_experiments.py \
    --episodes "${EPISODES}" \
    --output "${OUTPUT}" \
    --wm-threshold "${WM_THRESHOLD}"
