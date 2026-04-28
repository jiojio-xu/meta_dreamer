#!/bin/bash
#SBATCH -J exid_loc
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o logs/exid_loc_%x_loc%j.out
#SBATCH -e logs/exid_loc_%x_loc%j.err

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: sbatch slurm_collect_loc.sh <loc_id> [capture_every]"
    exit 1
fi

LOC_ID="$1"
CAPTURE_EVERY="${2:-1}"

# ===== User-configurable paths on HPC =====
PROJECT_ROOT="${PROJECT_ROOT:-/share/home/u23516/metadrive}"
DATASET_ROOT="${EXID_DATASET_DIR:-/share/home/u23516/data/exiD-dataset-v2.1}"
OUT_DIR="${OUT_DIR:-/share/home/u23516/data/exid_dreamer_data}"
SUMO_HOME="${SUMO_HOME:-/share/home/u23516/sumo/share/sumo}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# ==========================================

cd "$PROJECT_ROOT"
mkdir -p logs "$OUT_DIR"

export EXID_DATASET_DIR="$DATASET_ROOT"
export SUMO_HOME
export METADRIVE_HEADLESS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_${USER}}"
mkdir -p "$MPLCONFIGDIR"

echo "==== exiD collect (loc=${LOC_ID}) ===="
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "EXID_DATASET_DIR=$EXID_DATASET_DIR"
echo "OUT_DIR=$OUT_DIR"
echo "SUMO_HOME=$SUMO_HOME"
echo "CAPTURE_EVERY=$CAPTURE_EVERY"
date

"$PYTHON_BIN" mirro_data_map/collect_merge_data.py \
    --location "$LOC_ID" \
    --capture-every "$CAPTURE_EVERY" \
    --out-dir "$OUT_DIR"

date
echo "==== done loc=${LOC_ID} ===="
