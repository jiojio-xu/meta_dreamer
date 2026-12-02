#!/bin/bash
# 将 300x400 BEV NPZ 转换为约 31 GiB 的 H.264 4:4:4 视频数据集。
# 源目录全程只读；任务可重复提交，已通过校验的轨迹会自动跳过。

#SBATCH --job-name=exid_video
#SBATCH --partition=CPU
#SBATCH --array=0-15%4
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

source /share/home/u23516/miniforge3/etc/profile.d/conda.sh
conda activate metadrive

PROJECT_ROOT="${PROJECT_ROOT:-/share/home/u23516/code/meta_dreamer-main}"
PYTORCH_ROOT="${PYTORCH_ROOT:-${PROJECT_ROOT}/pytorch}"
INPUT_DIR="${INPUT_DIR:-/share/home/u23516/data/exid_dreamer_data}"
OUTPUT_DIR="${OUTPUT_DIR:-/share/home/u23516/data/exid_dreamer_video_h264_crf10}"
NUM_SHARDS="${NUM_SHARDS:-16}"
PILOT_PER_LOCATION="${PILOT_PER_LOCATION:-0}"

cd "${PYTORCH_ROOT}"

extra_args=()
if (( PILOT_PER_LOCATION > 0 )); then
    extra_args+=(--sample-per-location "${PILOT_PER_LOCATION}")
fi

python -u aux_data/convert_npz_to_video.py \
    --input-dir "${INPUT_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --codec h264 \
    --size 300 \
    --crf 10 \
    --pixel-format yuv444p \
    --fps 25 \
    --gop 25 \
    --threads "${SLURM_CPUS_PER_TASK:-2}" \
    --num-shards "${NUM_SHARDS}" \
    --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
    "${extra_args[@]}"
