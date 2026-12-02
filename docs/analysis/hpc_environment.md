# HPC 环境文档 (hpcAmd)

> 集群: hpcAmd | 用户: u23516 | SSH: `ssh hpcAmd`

---

## 1. 硬件资源

### 分区 (Partitions)

| 分区 | GPU | 用途 | 典型资源 |
|------|-----|------|---------|
| `A800` | NVIDIA A800 80GB | 训练 (Phase 2/3/4) | 1 GPU, 7 CPU, 64G RAM |
| `L40` | NVIDIA L40 48GB | 数据收集 (需渲染) | 1 GPU, 7 CPU, 32G RAM |
| `CPU` | 无 | 数据预处理 (aux labels) | 8 CPU, 16G RAM |

### Slurm 常用资源参数

```bash
# Phase 2 WM 训练 / Phase 3 想象训练
#SBATCH --partition=A800
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=64G

# Phase 4 在线评估
#SBATCH --partition=A800
#SBATCH --time=0-04:00:00
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

# 数据收集 (需要 OpenGL 渲染)
#SBATCH -p L40
#SBATCH --gres=gpu:l40:1
#SBATCH -c 7
#SBATCH --mem=32G
#SBATCH -t 24:00:00

# CPU 任务 (aux labels, 无 GPU)
#SBATCH -p CPU
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH --array=0-6  # 按 loc 并行
```

---

## 2. 目录结构

### 用户目录
```
/share/home/u23516/
├── miniforge3/          # Conda 安装
│   └── envs/
│       ├── metadrive/   # ★ 主力训练环境
│       ├── jepadrive/   # 早期环境（已弃用）
│       └── agibot/      # 其他项目
├── code/
│   └── meta_dreamer-main/   # ★ 项目根目录
│       ├── pytorch/          # ★ 训练代码（main.py 所在）
│       │   ├── logs/         # ★ 所有实验日志/checkpoint
│       │   ├── aux_data/     # 辅助标签生成
│       │   ├── training/     # 训练逻辑（trainer.py 等）
│       │   └── ...
│       └── mirro_data_map/   # 地图/缓存文件
│           ├── exid_merge_cache.json          # ★ 轨迹筛选缓存
│           ├── exid_loc{N}_orig.net.xml        # SUMO 地图（含 internal edges）
│           └── maps/lanelet2/                  # Lanelet2 .osm 地图
└── data/
    ├── exid_dreamer_data/   # ★ 训练数据（.npz 文件）
    │   └── loc{N}/
    │       └── rec{NN}/
    │           └── track{T}.npz
    └── exiD-dataset-v2.1/   # ★ 原始 exiD 数据集
        └── data/
            └── {location_id}_{name}/
                └── *.csv
```

### 项目根目录
```
PROJECT_ROOT=/share/home/u23516/code/meta_dreamer-main
```

### 关键路径速查

| 用途 | 路径 |
|------|------|
| 项目根目录 | `/share/home/u23516/code/meta_dreamer-main` |
| 训练代码 | `/share/home/u23516/code/meta_dreamer-main/pytorch` |
| 实验日志 | `/share/home/u23516/code/meta_dreamer-main/pytorch/logs` |
| 训练数据 | `/share/home/u23516/data/exid_dreamer_data` |
| 原始 exiD | `/share/home/u23516/data/exiD-dataset-v2.1` |
| SUMO 地图 | `/share/home/u23516/code/meta_dreamer-main/mirro_data_map` |
| 轨迹缓存 | `/share/home/u23516/code/meta_dreamer-main/mirro_data_map/exid_merge_cache.json` |

---

## 3. Conda 环境

### 主力环境: `metadrive`

```bash
source ~/miniforge3/etc/profile.d/conda.sh   # 或 source /share/home/u23516/miniforge3/etc/profile.d/conda.sh
conda activate metadrive
```

- Python 3.11
- PyTorch (CUDA 版本，GPU 可用)
- 包含: numpy, opencv-python, shapely, matplotlib, wandb 等

### 早期环境: `jepadrive`（已弃用）

仅 `submit_sigreg_dreamer.sh` 使用，现已全部迁移到 `metadrive`。

---

## 4. SUMO / sumolib

### 方式1: Module 加载

```bash
module load sumo/1.20
export SUMO_HOME="${SUMO_HOME}/share/sumo"        # = /share/apps/sumo-1.20/share/sumo
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"  # sumolib: $SUMO_HOME/tools/sumolib/
```

- SUMO 安装路径: `/share/apps/sumo-1.20/`
- sumolib 路径: `/share/apps/sumo-1.20/share/sumo/tools/sumolib/`

### 方式2: Conda 自带（metadrive 环境直接可用）

```bash
export SUMO_HOME="$CONDA_PREFIX/lib/python3.11/site-packages/sumo"
```

- SUMO lib 路径: `$CONDA_PREFIX/lib/python3.11/site-packages/sumo/`
- sumolib 路径: `$CONDA_PREFIX/lib/python3.11/site-packages/sumo/tools/sumolib/`

> 在 `metadrive` conda 环境里，sumolib 可直接 import（无需 `module load` 也无需设 `PYTHONPATH`）。

### 两种方式对比

| 场景 | SUMO 来源 | SUMO_HOME |
|------|-----------|-----------|
| 数据收集 (collect_merge_data.py) | `module load sumo/1.20` | `$SUMO_HOME/share/sumo` |
| Aux labels (add_aux_labels.py) | `module load sumo/1.20` | `$SUMO_HOME/share/sumo` |
| Phase 4 在线评估 (eval_exid_phase4.py) | conda metadrive 自带 | `$CONDA_PREFIX/lib/python3.11/site-packages/sumo` |
| Phase 2/3 训练 | 不需要 SUMO | - |

---

## 5. Python 环境变量

### Phase 2/3 训练
```bash
export WANDB_API_KEY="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"
export WANDB_ENTITY="jiojioxu-tongji-university"
# WANDB_MODE 默认 online，P3 有时设 offline
```

### 数据收集
```bash
export EXID_DATASET_DIR=/share/home/u23516/data/exiD-dataset-v2.1
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"     # MetaDrive 源码路径
export METADRIVE_HEADLESS=1
export MPLCONFIGDIR="/tmp/mpl_u23516"
export DISPLAY=":${RANDOM_DISPLAY}"               # Xvfb 虚拟显示
```

### Phase 4 在线评估
```bash
export SUMO_HOME="$CONDA_PREFIX/lib/python3.11/site-packages/sumo"
```

---

## 6. 训练脚本速查

所有 SLURM 脚本在 `/share/home/u23516/code/meta_dreamer-main/pytorch/` 下。

### Phase 2: WM 离线预训练

| 脚本 | 方法 | WandB Run |
|------|------|-----------|
| `slurm_train_kl.sh` | KL (DreamerV3 baseline) | `kl_p2_s42` |
| `slurm_train_sigreg.sh` | SIGReg on continuous, with decoder | `sigreg_p2_s42` |
| `slurm_train_sigreg_deter.sh` | SIGReg on deter+logits, with decoder | `sigreg_deter_continuous_p2_s42` |
| `slurm_train_sigreg_old.sh` | SIGReg on discrete one-hot (失效) | `sigreg_old_discrete_p2_s42` |
| `slurm_train_df_barlow.sh` | Decoder-Free + Barlow Twins | `df_barlow_p2_s42` |
| `slurm_train_df_sigreg.sh` | **DF + Barlow + SIGReg (完整方法)** | `df_sigreg_p2_s42` |
| `slurm_train_df_sigreg_cnn.sh` | DF + CNN downsample | `df_sig_cnn_p2_s42` |
| `slurm_train_df_sigreg_e2e.sh` | DF + E2E (WM+AC 联合训练) | `df_sig_e2e_s42` |

### Phase 3: AC 想象训练

| 脚本 | 方法 | WandB Run |
|------|------|-----------|
| `slurm_phase3_df_sigreg.sh` | DF+SIG P3 v1 | `df_sig_p3_s42` |
| `slurm_df_sig_p3_v2.sh` | DF+SIG P3 v2 (fix lambda) | `df_sig_p3_s42_v2` |
| `slurm_dapo_p3.sh` | DAPO P3 (group-based PG) | `df_sig_dapo_p3_s42_v1` |

### Phase 4: 在线评估

| 脚本 | 方法 |
|------|------|
| `slurm_phase4_eval_p3.sh` | 评估 DF+SIG P3 AC |
| `slurm_p4_eval_df_p3.sh` | 评估 DF+SIG P3 v2 |
| `slurm_p4_eval_cnn_p3.sh` | 评估 CNN P3 v2 |
| `slurm_p4_eval_e2e.sh` | 评估 E2E v2 |
| `slurm_phase4_video.sh` | DF+SIG 闭环视频导出 |
| `slurm_dapo_p4.sh` | DAPO P4 在线微调 |

### 数据

| 脚本 | 用途 |
|------|------|
| `mirro_data_map/slurm_collect_loc.sh` | 按 loc 收集训练数据 |
| `slurm_add_aux_labels.sh` | 生成 road_mask + vehicle_heatmap (array job) |

### WandB 同步

```bash
# 本地运行，从 HPC 拉取离线 wandb 数据并上传云端
./sync_wandb.sh
```

---

## 7. 训练参数速查

### Phase 2 (WM)
```bash
python -u main.py \
    --phase phase2 \
    --reg sigreg \                    # kl | sigreg | none
    --sigreg-target deter+logits \    # deter+logits | stoch
    --use-decoder False \             # True (baseline) | False (decoder-free)
    --barlow-lambda 0.005 \           # Barlow Twins 权重
    --barlow-k 1 \
    --data-dir /share/home/u23516/data/exid_dreamer_data \
    --logdir /share/home/u23516/code/meta_dreamer-main/pytorch/logs/<name> \
    --bev-size 64 \
    --batch-size 32 \                 # CNN 用 8
    --total-steps 500000 \
    --sigreg-lambda 0.1 \
    --preload \                       # 预加载数据到内存
    --seed 42
```

### Phase 3 (AC 想象训练)
```bash
python -u main.py \
    --phase phase3 \
    --resume /path/to/phase2/checkpoint_latest.pt \
    # ... (同 Phase 2 的 WM 架构参数) ...
    --batch-size 16 \                 # P3 用 16
    --total-steps 200000
```

### Phase 4 (在线评估)
```bash
python -u eval_exid_phase4.py \
    --wm-ckpt /path/to/checkpoint_latest.pt \
    --ac-ckpt /path/to/checkpoint_latest.pt \  # 通常同文件
    --data-dir /share/home/u23516/data/exiD-dataset-v2.1/data \
    --loc 1 3 \                       # 验证集 location
    --max-episodes 50 \
    --out /path/to/phase4_results.json \
    --seed 42
```

### DAPO P4
```bash
python -u train_dapo_p4.py \
    --wm-ckpt /path/to/checkpoint_latest.pt \
    --ac-ckpt /path/to/checkpoint_latest.pt \
    --data-dir /share/home/u23516/data/exiD-dataset-v2.1/data \
    --loc 1 3 \
    --max-episodes 200 \
    --k 8 \                           # 每组采样数
    --collision-weight 5.0 \
    --lr 3e-5 \
    --seed 42 \
    --logdir /path/to/logdir
```

---

## 8. Headless 渲染 (数据收集)

数据收集需要 MetaDrive 渲染 BEV 图像，HPC 无显示器，需要 Xvfb:

```bash
XVFB_CMD=$(find /usr -name Xvfb -type f 2>/dev/null | head -1)
if [ -n "$XVFB_CMD" ]; then
    XVFB_DISPLAY=$(((RANDOM % 100) + 100))
    "$XVFB_CMD" ":$XVFB_DISPLAY" -screen 0 1024x768x24 -ac +extension GLX +render &
    XVFB_PID=$!
    export DISPLAY=":$XVFB_DISPLAY"
    trap "kill $XVFB_PID 2>/dev/null" EXIT
fi
```

每条轨迹必须在独立 Python 进程中运行（Panda3D 全局状态残留问题）。

---

## 9. GPU 信息

```bash
# 查看 GPU
nvidia-smi --query-gpu=name --format=csv,noheader

# CUDA 可用性（Python）
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

- A800: 80GB 显存，适合大 batch 训练
- L40: 48GB 显存，数据收集用（需 OpenGL 渲染）

---

## 10. 常用操作

### 提交训练任务
```bash
ssh hpcAmd
cd /share/home/u23516/code/meta_dreamer-main/pytorch
sbatch slurm_train_df_sigreg.sh
```

### 查看任务状态
```bash
squeue -u u23516
scontrol show job <JOB_ID>
```

### 查看日志
```bash
tail -f /share/home/u23516/code/meta_dreamer-main/pytorch/logs/df_sigreg_p2_<JOB_ID>.out
```

### 取消任务
```bash
scancel <JOB_ID>
```

### 从本地同步 WandB
```bash
# 本地运行
cd /Users/jiojio/metadrive/meta_dreamer_pytorch
bash sync_wandb.sh
```

### 检查 GPU 使用
```bash
ssh hpcAmd nvidia-smi
```

---

## 11. 已知问题

1. **HPC 无互联网**: pip install 不可用，已装包 + module load 满足需求
2. **Panda3D 状态残留**: 数据收集时每个 trajectory 必须独立进程
3. **WandB offline → online**: HPC 无网时用 `WANDB_MODE=offline`，本地 `sync_wandb.sh` 上传
4. **sumolib 不在 conda**: 必须 `module load sumo/1.20` + `PYTHONPATH` 设置
5. **SUMO map 必须用 `_orig.net.xml`**: 含 internal edges，否则道路有缺口
6. **Matplotlib 缓存**: 需设 `MPLCONFIGDIR=/tmp/mpl_u23516`，避免 home 目录 NFS 锁问题
