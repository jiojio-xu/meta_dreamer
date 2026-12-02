# 脚本索引

本文件是脚本的唯一索引。`当前` 表示仍属于论文主线；`历史` 表示只用于复现实验或解释
失败，不得直接提交新任务。

## 根目录入口

| 文件 | 状态 | 对应阶段 | 输入 | 主要输出 |
|------|------|----------|------|----------|
| `main.py` | 历史复现 | 旧 Phase 2 | 离线 BEV | 历史 WM checkpoint |
| `train_decision_head.py` | 当前 | E2 / 第3章 | 反事实 latent NPZ | decision head、验证指标 |
| `train_online_dreamer_v2.py` | 当前 | E3-E6 / 第4章 | WM、exiD 场景 | checkpoint、episode ledger、视频 |
| `route_experiments.py` | 当前 | E3-E6 / 第4章 | episode JSONL | `routes.json` |

## 数据脚本

| 文件 | 状态 | 用途 |
|------|------|------|
| `experiment_pipeline/manifest.py` | 当前 | 快速生成完整数据清单，不解压大型 `bev_images` |
| `aux_data/prune_npz_fields.py` | 当前 | 审计并删除确认无消费者的旧字段，默认只读 |
| `aux_data/convert_npz_to_video.py` | 当前 | NPZ 图像转视频，支持分片、校验和断点续跑 |
| `aux_data/audit_video_dataset.py` | 当前 | 验收数量、容量、帧数、PSNR 和随机解码 |
| `scripts/data/select_online_trajectories.py` | 当前 | 按 Location 和交通密度选取 online 轨迹 |
| `archive/aux_legacy/` | 历史 | 旧启发式字段和缓存，不进入新数据链路 |

## 诊断脚本

| 文件 | 阶段 | 产出 |
|------|------|------|
| `scripts/diagnostics/analyze_gt_track_pid.py` | E0 | PID 跟踪误差与失败原因 |
| `scripts/diagnostics/analyze_gt_track_sim_log.py` | E0 | 单轨动作、位置和终止日志 |
| `scripts/diagnostics/render_validation_maps.py` | E0 | loc1/loc3 地图渲染检查图 |

## 当前制图脚本

| 文件 | 论文章节 | 产出 |
|------|----------|------|
| `scripts/figures/visualize_merge_endpoints.py` | 第2章 | 七个 Location 的匝道与几何汇入点 |
| `scripts/figures/plot_merge_endpoints.py` | 第2章 | merge zone 与固定端点出版级图 |
| `scripts/figures/plot_trajectory_stats.py` | 第2章 | 交通密度、速度、时长和筛选分布 |

旧 BC/P2 loss 绘图已移入 `archive/figures_legacy/`。新主结果必须从机器可读
`metrics.json` 或 `predictions.npz` 生成，不能手抄日志数字。

## 作业脚本

| 文件 | 资源 | 阶段 |
|------|------|------|
| `jobs/data/slurm_build_manifest.sh` | CPU | E0 完整 manifest |
| `jobs/data/slurm_convert_npz_to_video.sh` | CPU array | 视频数据迁移 |
| `jobs/chapter3/slurm_train_decision_head.sh` | 单 GPU | W1-W5 训练 |
| `jobs/chapter4/slurm_collect_episode_ledger.sh` | 单 GPU | 策略/专家 episode 采集 |
| `jobs/chapter4/slurm_route_samples.sh` | CPU | learnability 聚合与路由 |

## 归档

| 目录 | 内容 | 使用限制 |
|------|------|----------|
| `archive/python_deprecated/` | 旧 P4、DAPO、online v1 | 只读参考，不保证与当前接口兼容 |
| `archive/slurm_deprecated/` | 旧 P2/P3/P4/online 作业 | 禁止用于新实验 |
| `archive/figures_legacy/` | 历史 loss 和 BC 图 | 只用于失败分析附录 |

## 新脚本准入规则

1. 先在 `docs/analysis/experiment.md` 中绑定 E0-E7 或消融编号；
2. 明确输入 schema、输出文件、seed 和成功判据；
3. 作业脚本只读环境变量，不写凭据；
4. 结果必须落到 `outputs/chapterN/<run>/`；
5. 同类实验通过参数控制，不复制出 `v2/v3/final2` 文件。
