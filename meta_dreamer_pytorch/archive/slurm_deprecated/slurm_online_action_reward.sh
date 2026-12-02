#!/bin/bash
#SBATCH --job-name=act_rwd
#SBATCH --comment="Online DreamerV3: phase+action_bonus imagination (no reward_head), advnorm off"
#SBATCH --partition=A800
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=64G
#SBATCH --output=/share/home/u23516/code/meta_dreamer-main/pytorch/logs/online_act_rwd_%j.out
#SBATCH --error=/share/home/u23516/code/meta_dreamer-main/pytorch/logs/online_act_rwd_%j.err

mkdir -p /share/home/u23516/code/meta_dreamer-main/pytorch/logs

source ~/miniforge3/etc/profile.d/conda.sh
conda activate metadrive
cd /share/home/u23516/code/meta_dreamer-main/pytorch

# WANDB_API_KEY 由登录环境或密钥管理器提供，禁止写入仓库。
export WANDB_ENTITY="jiojioxu-tongji-university"
export WANDB_MODE=offline

# Offline P2 WM only; actor from online GT buffer (no offline BC)
WM_CKPT=/share/home/u23516/code/meta_dreamer-main/pytorch/logs/df_ph/checkpoint_step14000.pt
OUTDIR=/share/home/u23516/code/meta_dreamer-main/pytorch/logs/online_act_rwd
mkdir -p "$OUTDIR"

echo "=== Online: phase + action_bonus; actor-init=gt_buffer ==="
echo "WM: $WM_CKPT"
echo "OUT: $OUTDIR"
echo "Start: $(date)"

[ ! -f "$WM_CKPT" ] && echo "ERROR: WM not found: $WM_CKPT" && exit 1

python -u train_online_dreamer_v2.py \
    --wm-ckpt "$WM_CKPT" \
    --actor-init gt_buffer \
    --gt-actor-init-steps 200 \
    --failure-reflection \
    --success-sample-ratio 0.4 \
    --data-dir /share/home/u23516/data/exiD-dataset-v2.1/data \
    --train-locs 0 2 4 5 6 \
    --eval-locs 1 3 \
    --selection-file ./logs/exid_online_training_tracks.json \
    --total-episodes 1000 \
    --gt-warmup-per-track 3 \
    --curriculum-per-track 5 \
    --episodes-per-track 66 \
    --explore-std 1.0 \
    --train-ratio 32 \
    --policy-steps 10 \
    --eval-interval 50 \
    --eval-episodes 10 \
    --batch-size 16 \
    --batch-length 50 \
    --seed 42 \
    --logdir "$OUTDIR" \
    --video-dir "$OUTDIR/videos" \
    --video-every 10 \
    --save-every 50 \
    --wandb-run-name online_action_reward_v2

echo "Done: $(date)"
