# 高速匝道汇入：决策对齐世界模型与可学习性自进化

本目录是硕士论文实验代码。当前主线不再继续堆叠旧 Phase 3/4 或 DAPO，而是围绕两个
可验证创新点组织：

1. **第三章：决策对齐的动作可控短视域世界模型**；
2. **第四章：可学习性路由的 SFT-RL 闭环自进化**。

实验事实、完成状态和停止条件以
[实验计划](../docs/analysis/experiment.md)为准；本 README 只说明当前代码如何使用。

## 论文与代码对应关系

| 论文章节 | 研究问题 | 主要代码 | 当前状态 |
|----------|----------|----------|----------|
| 第2章 数据与平台 | 数据、动作和成功判据是否可信 | `aux_data/`、`experiment_pipeline/manifest.py`、`scripts/diagnostics/` | 工具完成，完整协议未冻结 |
| 第3章 决策对齐世界模型 | latent 是否能区分候选动作后果 | `models/decision_head.py`、`train_decision_head.py` | 代码完成，真实训练未运行 |
| 第4章 自进化 | 哪些样本应进入 SFT、RL、WM 更新或修复 | `experiment_pipeline/routing.py`、`route_experiments.py`、`train_online_dreamer_v2.py` | 路由代码完成，多轮实验未运行 |
| 第5章 综合分析 | 是否泛化、是否高效、失败边界是什么 | `experiment_pipeline/metrics.py`、`scripts/figures/` | 等待主实验结果 |

旧 BC、旧 P3/P4、DAPO、reward patch 和早期 online 方案位于 `archive/`，只用于失败分析，
不得作为新实验入口。

## 目录结构

```text
meta_dreamer_pytorch/
├── main.py                       # 历史 Phase 2 checkpoint 复现入口
├── train_decision_head.py        # 第3章候选动作决策头训练
├── train_online_dreamer_v2.py    # 第4章环境交互与 episode 采集
├── route_experiments.py          # 第4章可学习性聚合与路由
├── config.py
├── experiment_pipeline/          # 数据协议、指标、反事实、路由、VLM schema
├── models/                       # WM、actor-critic、decision head
├── training/                     # offline/online buffer 与训练器
├── envs/                         # MetaDrive 环境和 WM policy
├── aux_data/                     # 仍在使用的数据清理、视频化和验收
├── scripts/
│   ├── data/                     # 轨迹筛选
│   ├── diagnostics/              # PID、地图和仿真链路诊断
│   ├── figures/                  # 当前论文数据与地图制图
│   └── tools/                    # WandB 等辅助工具
├── jobs/
│   ├── data/                     # manifest、视频转换
│   ├── chapter3/                 # 第一创新点训练
│   └── chapter4/                 # episode 采集与路由
├── tests/
└── archive/                      # 已失败或被替代的历史脚本
```

详细脚本职责见 [README_SCRIPTS.md](README_SCRIPTS.md)，各章图表清单见
[论文图表计划](../docs/analysis/thesis_figure_table_plan.md)。

## 数据与固定划分

| Location | 用途 | 完整数据审计数量 |
|----------|------|-----------------:|
| loc0/2/4/5/6 | 训练 | 6328 |
| loc1 | 验证、阈值、prompt 和模型选择 | 1377 |
| loc3 | 最终测试，只在协议锁定后运行 | 664 |

当前支持两种 BEV 存储：旧版 `bev_images` NPZ，或轻量 NPZ + H.264/HEVC 视频。新实验还会
生成两类轻量 sidecar：

```text
trackT_control_v2.npz                     # 实际控制、跟踪误差和终止事件
counterfactual/scenario_id/state_id.npz  # 同状态 K 条候选及真实后果
```

终止事件必须互斥：`merge_success`、`collision`、`out_of_road`、`timeout`。

## 从零开始的运行顺序

### E0：数据清单与专家上限

```bash
cd meta_dreamer_pytorch

python -m experiment_pipeline.manifest \
  --data-dir /path/to/exid_dreamer_data \
  --output outputs/manifests/dataset_manifest_v2.json

python scripts/diagnostics/analyze_gt_track_pid.py --help
python scripts/diagnostics/render_validation_maps.py --help
```

通过条件：选定 8-12 条训练轨迹和 held-out 轨迹上，PID true merge 不低于 90%。未通过时
不得启动模型训练。

### E1-E2：反事实数据与第三章模型

反事实采集接口、字段和校验见 `experiment_pipeline/counterfactual.py`。每个状态保存 K 条
候选动作、真实 future latent、碰撞/驶离 horizon、进度和回报。

```bash
python train_decision_head.py \
  --data-dir outputs/counterfactual \
  --output outputs/chapter3/w4_h3_seed0/checkpoint_best.pt \
  --seed 0

# W1 无动作消融，模型容量保持一致
python train_decision_head.py \
  --data-dir outputs/counterfactual \
  --output outputs/chapter3/w1_h3_seed0/checkpoint_best.pt \
  --ignore-actions --seed 0
```

只有 checkpoint 含相同 horizon 的 `jepa_predictor` 时才传 `--jepa-checkpoint`。`df_ph` 是
latent 底座，不应伪装成 JEPA predictor 权重。

### E3-E5：第四章可学习性路由

online 入口通过 `--episode-ledger` 记录纯 PID、纯策略和评测 episode；curriculum 混合控制
不会写入，以免污染 \(p_\pi\) 和 \(p_\star\)。

```bash
python train_online_dreamer_v2.py \
  --wm-ckpt /path/to/df_ph/checkpoint_step14000.pt \
  --data-dir /path/to/exiD/data \
  --selection-file /path/to/selection.json \
  --episode-ledger outputs/chapter4/round0/episodes.jsonl \
  --logdir outputs/chapter4/round0

python route_experiments.py \
  --episodes outputs/chapter4/round0/episodes.jsonl \
  --output outputs/chapter4/round0/routes.json
```

场景不足 5 次策略 rollout、缺少专家结果或缺少 WM 误差时，路由器输出 `needs_eval`，不会
提前送入 SFT/RL。

### E6-E7：多轮与跨 Location

只有单轮 H0/F0 优于固定混合 M0 后，才运行 2-3 轮动态重路由和 loc3 最终测试。loc3
结果不得反向修改阈值、prompt 或模型超参数。

## 作业提交

所有现行作业都在 `jobs/`。脚本不包含账号或密钥，数据和 checkpoint 通过环境变量传入：

```bash
# CPU：完整数据清单
sbatch --export=ALL,DATA_DIR=/data/exid,OUTPUT=/work/manifest.json \
  jobs/data/slurm_build_manifest.sh

# GPU：第三章决策头
sbatch --export=ALL,COUNTERFACTUAL_DIR=/data/counterfactual,RUN_NAME=w4_h3_seed0 \
  jobs/chapter3/slurm_train_decision_head.sh

# GPU：第四章 episode ledger
sbatch --export=ALL,WM_CKPT=/ckpt/df_ph.pt,EXID_DATA_DIR=/data/exid/data,SELECTION_FILE=/data/selection.json \
  jobs/chapter4/slurm_collect_episode_ledger.sh
```

分区和具体 GPU 型号由平台提交参数或站点配置决定；代码本身只要求单卡。完整示例见
[jobs/README.md](jobs/README.md)。

## 输出目录规范

```text
outputs/
├── manifests/
├── counterfactual/
├── chapter3/<method>_h<horizon>_seed<seed>/
│   ├── checkpoint_best.pt
│   ├── train.jsonl
│   ├── metrics.json
│   └── predictions.npz
└── chapter4/<method>_round<round>_seed<seed>/
    ├── episodes.jsonl
    ├── routes.json
    ├── metrics.json
    └── videos/
```

论文图统一写入仓库级 `docs/thesis_figures/chapterN/`，机器可读结果留在 `outputs/`。图不能
替代 JSON/NPZ 原始结果，视频不能替代闭环统计。

## 单张 4090 配置

```text
GPU：RTX 4090 24GB x 1
CPU：8-16 核
内存：至少 64GB，推荐 128GB
存储：至少 200GB SSD
```

- 不先重训完整 Phase 2，加载 `df_ph` 并冻结 encoder/RSSM；
- decision head batch 从 8-16 开始；online WM batch 从 2-4 开始；
- 使用短 horizon H=1/3/5，不做长视频生成；
- 3 seeds 串行运行；VLM 优先调用 API，不与训练争用显存。

### 3080 服务器环境

RTX 3080 可用于功能验证、小批量训练和短回合 online rollout。仓库根目录提供可重复执行的
初始化脚本，默认创建 Python 3.11、PyTorch 2.5.1 + CUDA 12.1、Eclipse SUMO 1.20.0 环境：

```bash
cd /path/to/metadrive
bash scripts/setup_3080_server.sh
```

脚本采用用户级 micromamba，不需要 root 权限；环境默认位于
`~/.local/share/metadrive/envs/metadrive-cuda`。如需覆盖路径：

```bash
METADRIVE_ENV_PREFIX=/data/xyj/envs/metadrive-cuda \
METADRIVE_PROJECT_ROOT=/data/xyj/metadrive \
bash scripts/setup_3080_server.sh
```

安装后脚本会实际执行 CUDA 矩阵计算，并检查 `torch.cuda.is_available()`、`sumo --version`、
`sumolib` 和本仓库 MetaDrive 导入。3080 通常只有 10GB/12GB 显存，建议 decision head batch
从 4-8、online batch 从 1-2 开始；最终三随机种子主结果仍优先使用 24GB 4090。

## 开发与验证

```bash
python -m unittest tests.test_experiment_pipeline -v
python -m unittest tests.test_video_dataset -v
python -m compileall -q experiment_pipeline models scripts
```

本地 Mac 可以完成 manifest、数据清理、路由、指标和制图；需要 CUDA 的训练和大规模
MetaDrive rollout 在单张 4090 或平台 GPU 上运行。

## 归档规则

- 根目录不得再新增 `train_*_v3.py` 或 `slurm_expX.sh`；
- 新论文入口进入根目录或 `experiment_pipeline/`，提交脚本进入 `jobs/chapterN/`；
- 一次性诊断放 `scripts/diagnostics/`，正式制图放 `scripts/figures/`；
- 被替代或失败的实验整体移入 `archive/`，并在归档 README 记录原因；
- API key、token、用户名密码不得写入脚本，只能使用环境变量或平台密钥管理。
