#!/bin/bash
#SBATCH --job-name=bc_base_moe
#SBATCH --comment="BC 8000 MoE-Phase on Baseline WM (step8000)."
#SBATCH --partition=A800
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=64G
#SBATCH --output=/share/home/u23516/code/meta_dreamer-main/pytorch/logs/bc_base_moe_%j.out
#SBATCH --error=/share/home/u23516/code/meta_dreamer-main/pytorch/logs/bc_base_moe_%j.err

mkdir -p /share/home/u23516/code/meta_dreamer-main/pytorch/logs

source ~/miniforge3/etc/profile.d/conda.sh
conda activate metadrive
cd /share/home/u23516/code/meta_dreamer-main/pytorch

# WANDB_API_KEY 由登录环境或密钥管理器提供，禁止写入仓库。
export WANDB_ENTITY="jiojioxu-tongji-university"
export WANDB_MODE=offline

echo "=== BC 8000 MoE: Baseline WM step8000 ==="
echo "Start: $(date)"

python -u main.py \
    --phase bc \
    --resume /share/home/u23516/code/meta_dreamer-main/pytorch/logs/df_traj_base/checkpoint_step8000.pt \
    --data-dir /share/home/u23516/data/exid_dreamer_data \
    --logdir /share/home/u23516/code/meta_dreamer-main/pytorch/logs/bc_base_moe \
    --bev-size 300 \
    --bev-downsample cnn \
    --cnn-factor 2 \
    --batch-size 16 \
    --total-steps 8000 \
    --seed 42 \
    --wandb-run-name bc_base_moe_s42

echo "Done: $(date)"
