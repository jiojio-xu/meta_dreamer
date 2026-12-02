#!/bin/bash
#SBATCH --job-name=ch3_decision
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
: "${COUNTERFACTUAL_DIR:?请设置 COUNTERFACTUAL_DIR}"
RUN_NAME="${RUN_NAME:-w4_h3_seed0}"
OUTPUT_DIR="${OUTPUT_DIR:-${PYTORCH_ROOT}/outputs/chapter3/${RUN_NAME}}"
SEED="${SEED:-0}"
HIDDEN_DIM="${HIDDEN_DIM:-512}"

cd "${PYTORCH_ROOT}"
mkdir -p "${OUTPUT_DIR}" logs
python -u train_decision_head.py \
    --data-dir "${COUNTERFACTUAL_DIR}" \
    --output "${OUTPUT_DIR}/checkpoint_best.pt" \
    --hidden-dim "${HIDDEN_DIM}" \
    --seed "${SEED}" \
    "$@" | tee "${OUTPUT_DIR}/train.jsonl"
