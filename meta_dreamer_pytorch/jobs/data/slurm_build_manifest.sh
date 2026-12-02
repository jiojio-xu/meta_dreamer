#!/bin/bash
#SBATCH --job-name=exid_manifest
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-metadrive}"

PYTORCH_ROOT="${PYTORCH_ROOT:-/share/home/u23516/code/meta_dreamer-main/pytorch}"
DATA_DIR="${DATA_DIR:-/share/home/u23516/data/exid_dreamer_data}"
OUTPUT="${OUTPUT:-${PYTORCH_ROOT}/outputs/manifests/dataset_manifest_v2.json}"

cd "${PYTORCH_ROOT}"
mkdir -p "$(dirname "${OUTPUT}")" logs
python -m experiment_pipeline.manifest --data-dir "${DATA_DIR}" --output "${OUTPUT}"
