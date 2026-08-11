# SLURM 脚本索引（canonical）

> 本地：`meta_dreamer_pytorch/` · HPC：`/share/home/u23516/code/meta_dreamer-main/pytorch/`
> 同步：`rsync -avz meta_dreamer_pytorch/{train_online_dreamer_v2.py,slurm_*.sh,envs/,models/,training/} hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/`

## 数据准备

| 脚本 | 分区 | 说明 |
|------|------|------|
| `aux_data/prune_npz_fields.py` | CPU | 审计并删除零消费者的旧 mask / heatmap / phase 字段；默认只读 |
| `aux_data/convert_npz_to_video.py` | CPU | 将 BEV 图片转换为 H.264 4:4:4 视频和轻量 NPZ；支持校验、分片和断点续跑 |
| `aux_data/audit_video_dataset.py` | CPU | 验收视频数量、总容量、帧数、PSNR 和随机解码 |
| `slurm_convert_npz_to_video.sh` | CPU | 16 分片批量转换，默认最多 4 个并发任务，源数据只读 |
| `slurm_select_trajectories.sh` | CPU | 汇入轨迹筛选 → `exid_merge_cache.json` |

`slurm_add_aux_labels.sh`、`slurm_gen_surrounding.sh` 和对应辅助标签生成代码仅用于复现历史实验，
不再进入新数据链路。新实验的数据字段和动作对齐规范见
`docs/analysis/experiment.md`，视频数据格式和迁移步骤见
`docs/analysis/video_dataset.md`。

## Phase 2 世界模型（历史 checkpoint）

| 脚本 | logdir | 用途 |
|------|--------|------|
| `slurm_phase_head.sh` | `logs/df_ph` | 历史在线初始化：Traj+Veh+Curv+PhaseHead，geometric merge 标签 |
| `slurm_df_sig_cnn_traj_veh_curv.sh` | `logs/df_traj_vc` | 同上结构，phase_weight=0.1（无强 phase 监督） |
| `slurm_df_sig_cnn_traj_baseline.sh` | `logs/df_traj_base` | Traj only 消融 |
| `slurm_df_sig_cnn_jepa_traj_p2.sh` | `logs/df_sig_cnn_jepa_traj` | JEPA+Traj 早期版本 |

**兼容 checkpoint**：`df_ph/checkpoint_step14000.pt`。新在线实验只复用其 encoder/RSSM
初始化，不把 phase head 精度作为模型有效性证据。

新世界模型主对比为 `DF+Barlow+SIGReg`、`JEPA prediction+SIGReg` 和
`JEPA prediction+SIGReg+legacy heads`。新脚本应在 E0 动作对齐完成后再建立。

## Phase 3 行为克隆（已弃用于在线）

| 脚本 | 说明 |
|------|------|
| `slurm_bc_vc_base.sh` | 仅作离线消融；**在线不再加载** `bc_vc_base` |

在线 actor 初始化：`--actor-init gt_buffer`（GT warmup 后模仿 buffer 中的 PID 动作）。

## Phase 4 闭环评估（离线 MetaDrive）

| 脚本 | 说明 |
|------|------|
| `slurm_p4eval_vc.sh` | WM+BC 在 exiD 场景上 rollout（天花板 ~79% survival，0% merge） |

## 在线 DreamerV3（当前原型）

| 脚本 | 说明 |
|------|------|
| **`slurm_online_action_reward_single.sh`** | 单轨；`df_ph` WM + `gt_buffer` actor init，无 `--ac-ckpt` |
| `slurm_online_action_reward.sh` | 多轨；同上 |
| `slurm_expJ_action_bonus.sh` | 当前 action-dependent imagination reward 对照实验 |
| **`slurm_expK0_crash_smoke.sh`** | 单轨风险模型 smoke test，先验证标签和校准指标 |
| `slurm_expK_crash_detector.sh` | action bonus + RSSM feature crash detector 原型 |
| `slurm_expH_gt_traj_guidance.sh` | GT 轨迹引导历史对照，保留用于视频/奖励设计参考 |
| `slurm_expI_rewbal.sh` | reward balance 历史对照，保留用于比较 |
| `slurm_expG_pure_online.sh` | from-scratch 在线对照 |
| `slurm_warmup_video.sh` | 生成单轨 GT warmup 参考视频 |

入口：`train_online_dreamer_v2.py`
论文级设计：`docs/analysis/experiment.md`

最新整理与下一轮实验建议：
`docs/analysis/workspace_cleanup_and_next_experiments.md`

## 主 Python 入口

| 文件 | 阶段 |
|------|------|
| `main.py` | P2 WM / BC |
| `eval_exid_phase4.py` | P4 eval |
| `train_online_dreamer_v2.py` | 在线 RL |
