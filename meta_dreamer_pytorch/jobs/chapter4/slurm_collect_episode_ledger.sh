#!/bin/bash
#SBATCH --job-name=ch4_ledger
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-metadrive}"

PYTORCH_ROOT="${PYTORCH_ROOT:-/share/home/u23516/code/meta_dreamer-main/pytorch}"
: "${WM_CKPT:?请设置 WM_CKPT}"
: "${EXID_DATA_DIR:?请设置 EXID_DATA_DIR}"
: "${SELECTION_FILE:?请设置 SELECTION_FILE}"
RUN_NAME="${RUN_NAME:-learnability_seed0}"
OUTPUT_DIR="${OUTPUT_DIR:-${PYTORCH_ROOT}/outputs/chapter4/${RUN_NAME}}"
SEED="${SEED:-0}"

cd "${PYTORCH_ROOT}"
mkdir -p "${OUTPUT_DIR}/videos" logs
python -u train_online_dreamer_v2.py \
    --wm-ckpt "${WM_CKPT}" \
    --data-dir "${EXID_DATA_DIR}" \
    --selection-file "${SELECTION_FILE}" \
    --actor-init gt_buffer \
    --episode-ledger "${OUTPUT_DIR}/episodes.jsonl" \
    --logdir "${OUTPUT_DIR}" \
    --video-dir "${OUTPUT_DIR}/videos" \
    --seed "${SEED}" \
    "$@" | tee "${OUTPUT_DIR}/console.log"
