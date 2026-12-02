# 实验结果记录

> 高速公路匝道汇入场景中解码器无关的隐式世界模型训练方法研究
>
> 实验开始时间: 2026-05-01 · **最后整理**: 2026-05-20

---

## 各方法最佳结果汇总（2026-05-20）

> 指标均为 **HPC 上该路线历史最好**；P4/BC 的「survival」≈ 未撞车但以 `env_done` 驶离路网（~30 步），**汇入成功率均为 0%**。

| 阶段 | 方法（缩写） | 最佳指标 | Checkpoint / Job | 结论 |
|------|-------------|----------|------------------|------|
| **P2 消融** | KL-base | KL loss ≡ 1.0 @ step100 | — | ❌ 后验坍塌，已弃用 |
| | SIG-old (离散 SIGReg) | SIGReg loss 0.03→2.43 | — | ❌ 约束对象错误 |
| | SIG-deter (+解码器) | — | — | ❌ 未优于 DF+SIG |
| | DF only (Barlow) | — | — | ❌ 被 DF+SIG 替代 |
| | **DF+SIG+CNN+JEPA+Traj** | Barlow≈0.001, SIGReg≈0.001 | `df_sig_cnn_jepa_traj/checkpoint_best.pt` | ✅ 离线表征稳定；P4 仍 79% surv |
| | **df_traj_vc** (Veh+Curv) | barlow≈0.0096, traj≈0.053 @ step14250 | `df_traj_vc/checkpoint_step14000.pt` | ✅ BC 底座 WM |
| | **df_ph** (PhaseHead) | **phase_accuracy≈99.4%** @ step14100 | `df_ph/checkpoint_step14000.pt` | ✅ **在线主用 WM** |
| **P3 BC** | CNN 300×300 BC | **best loss≈0.0036** | `bc_vc_base/checkpoint_bc_best.pt` | 离线动作 MSE 低；**闭环仍 ~30 步 env_done** |
| | BC+Traj / BC+MoE / topo | 均不如 vc_base 或未完成 | 已归档脚本 | 不再跑 |
| **P3 想象** | DF+SIG P3 / E2E / CNN P3 | **79% surv, 21% coll, avgR 18.2** | step4000–8100 | 三变体 **完全一致** → 瓶颈非 WM 结构 |
| **P4 闭环** | Random / BC / 三 WM | **79.5% surv, 20.5% coll, ~27 步** | Job 1463046 等 | 0% merge；actor 训练与否无差别 |
| **DAPO** | scratch / WM-imagination | actor_loss→-100 | 1446937 等 | ❌ 已弃用 |
| **在线** | v3 interleaved + BC | BC loss=0, 0% merge @ ep90 | 1478186 | ❌ BC/waypoint 无效 |
| | GT bug 修复后 | GT warmup **418 步** (原 ~10) | 1500741 | 物理映射修复有效 |
| | action_bonus imagination (v1) | 运行中 | Job 1522052 | 单轨 loc6_rec79；见下文 §Online |
| | **action_bonus v2 (ExpJ)** | **已提交** | **slurm_expJ_action_bonus.sh** | imagination trainer.py 内 action-dependent phase bonus |

**论文主方法命名（2026-05-21 更新）**：

| 阶段 | 训练什么 | Checkpoint |
|------|----------|------------|
| **Offline P2** | 图像理解 + 物理（WM：Barlow/SIGReg/phase/traj） | `df_ph/checkpoint_step14000.pt` |
| **Online** | 开车能力（Actor/Critic RL） | **不用** 离线 `bc_vc_base` |
| **Online GT 初始化** | 每条轨迹 GT warmup 后，用 buffer 里 **PID 动作** 做 200 步 online imitation | `--actor-init gt_buffer` |

**在线成功判据**：`step >= merge_idx + 20` 且 **无碰撞**（走完汇入区即可；之后 `out_of_road`/`env_done` 仍算汇入成功）。

---

## 代码与脚本整理（2026-05-20）

| 位置 | 路径 |
|------|------|
| 本地 | `/Users/jiojio/metadrive/meta_dreamer_pytorch/` |
| HPC | `/share/home/u23516/code/meta_dreamer-main/pytorch/` |
| 数据 | `/share/home/u23516/data/exid_dreamer_data/` |
| 日志/checkpoint | `.../pytorch/logs/` |

**Canonical 脚本**（11 个，见 `meta_dreamer_pytorch/README_SCRIPTS.md`）：

- 数据：`slurm_add_aux_labels.sh`, `slurm_select_trajectories.sh`, `slurm_gen_surrounding.sh`
- P2：`slurm_phase_head.sh`, `slurm_df_sig_cnn_traj_veh_curv.sh`, `slurm_df_sig_cnn_traj_baseline.sh`, `slurm_df_sig_cnn_jepa_traj_p2.sh`
- BC：`slurm_bc_vc_base.sh`
- P4：`slurm_p4eval_vc.sh`
- 在线：`slurm_online_action_reward_single.sh`（主）, `slurm_online_action_reward.sh`（多轨）

**已归档**（45 个）：`meta_dreamer_pytorch/archive/slurm_deprecated/` — KL/SIG-old、P3 想象、DAPO、旧在线 arm、冗余 BC/P4。

**同步命令**：

```bash
rsync -avz --exclude 'logs/' --exclude 'archive/' \
  /Users/jiojio/metadrive/meta_dreamer_pytorch/ \
  hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/
```

---

## 实验矩阵（历史全表，状态已更新）

| # | 缩写 | 方法 | 解码器 | 正则化 | SIGReg作用位置 | SLURM JobID | 状态 |
|---|------|------|--------|--------|---------------|-------------|------|
| 1 | **KL-base** | DreamerV3(KL) | ✓ CNN | KL div | — | - | ❌ killed (KL坍塌) |
| 2 | **SIG-old** | DreamerV3(SIGReg)离散 | ✓ CNN | SIGReg | 离散one-hot | - | ❌ killed (loss暴涨) |
| 3 | **SIG-deter** | SIGReg连续+解码器 | ✓ CNN | SIGReg | 连续deter+logits | - | ❌ killed |
| 4 | **DF** | Decoder-Free Barlow | ✗ | Barlow Twins | — | - | ❌ killed |
| 5 | **DF+SIG v3** | 本文完整方法 | ✗ | Barlow+SIGReg | 连续deter+logits | 1442910 | ✅ 被 df_ph / df_traj_vc 取代 |
| 6 | **DF+SIG+CNN v2** | CNN下采样前端 | ✗ | Barlow+SIGReg | 连续deter+logits | 1444483 | ✅ P3 想象 79% surv（天花板） |
| 7 | **DF+SIG+E2E v2** | WM+AC联合训练 | ✗ | Barlow+SIGReg | 连续deter+logits | 1444484 | ❌ 未优于分离训练 |
| 8 | **DF+SIG+P4** | P4 online finetune | ✗ | Barlow+SIGReg | 连续deter+logits | 1444439 | ❌ killed (env问题) |
| 9 | **DF+SIG+DAPO P4** | DAPO P4 online post-train | ✗ | Barlow+SIGReg | 连续deter+logits | 1445312 | ❌ killed |
| 10 | **Online-Dreamer v1** | exiD闭环在线Dreamer (BC actor) | ✗ | Barlow+SIGReg | 连续deter+logits | 1472449 | ❌ killed (BC actor≈0) |
| 11 | **Online-Dreamer v2** | GT+噪声采集 + 阶段感知reward + 视频 | ✗ | Barlow+SIGReg | 连续deter+logits | 1472534 | ❌ 废弃 |
| 12 | **Online-Dreamer v3 (no-wp)** | DreamerV3 interleaved + BC aux | ✗ | Barlow+SIGReg | 连续deter+logits | 1478186 | ❌ 0% merge, BC=0 |
| 13 | **Online-Dreamer v3 (wp)** | + waypoint nav | ✗ | Barlow+SIGReg | 连续deter+logits | 1478187 | ❌ BC/wp 无效 |
| 14 | **Online act-reward** | phase+action_bonus imagination | ✗ | Barlow+SIGReg | 连续deter+logits | 1521930 | ❌ 取消（多轨） |
| 15 | **Online act-reward 单轨** | loc6_rec79, PID GT, 删 compute_gt_actions | ✗ | Barlow+SIGReg | 连续deter+logits | **1522052** | 🔄 **运行中** A800 |

---
## 在线 DreamerV3 (2026-05-09, DreamerV3-style interleaved loop)

### v2 → v3 演进

| 版本 | JobIDs | 采集 | 训练循环 | GT引导 | Reward | 状态 |
|------|--------|------|---------|--------|--------|------|
| v2 | 1472534→1473434 | GT+OU noise | 每episode后50步 | 直接采集GT动作 | 阶段感知 | ❌ 废弃 |
| **v3** | — | WorldModelPolicy (真RL) | **interleaved**: 50步→train(ratio=32)→repeat | BC aux loss (MSE, decay 0.5→0.1) | 阶段+off-road+vehicle proximity | ⬜ 待提交 |

### v3 核心设计

**DreamerV3-style interleaved loop** (仿 `embodied/run/train.py`):
```
while total_episodes < 150:
    if episode_done: load scenario → del env + new ScenarioOnlineEnv → reset
    interact 50 steps (WorldModelPolicy → buffer with GT action)
    train: train_accum += 50 × 32/800 = 2.0 → train 2 steps
    eval every 30 episodes on loc1/3
```

**关键特性**:
- WorldModelPolicy 控制 ego (agent学习自身动作后果)
- BC auxiliary loss: `MSE(actor(feature), GT_action)` + 权重从0.5衰减到0.1
- 分数训练累积: `train_per_env_step = train_ratio/batch_steps = 32/800 = 0.04`
- Phase-aware reward + off-road(-2/-10) + vehicle proximity(-5/-1)
- 每个scenario del env重创建（同 Phase 1 模式）
- WandB: `online-dreamer-v2/online_dreamer_v2`
- 视频: 每条轨迹 BEV mp4

**配置**: WM=df_sig_cnn_jepa_traj step2000, BC=bc_jepa_traj best, batch=16×50, policy_steps=50, train_ratio=32, bc_weight=0.5, waypoint_dim=8 (可选)

### 当前训练状态 (2026-05-10, ep ~90)

| Job ID | 名称 | GPU | Episodes | EnvSteps | Actor loss | Barlow | SIGReg | BC loss |
|--------|------|-----|----------|-----------|------------|--------|--------|---------|
| 1478186 | online_no_wp | gpu8003 | ~90 | ~3300 | 0.11 | 0.00145 | 0.00100 | 0.00 ⚠️ |
| 1478187 | online_wp | gpu8018 | ~90 | ~3300 | -0.34 | 0.00145 | 0.00098 | 0.00 ⚠️ |

- 大部分episode以`env_done`(驶出道路)终止, R=-5~-9; 少量crash R=-98
- 0% `arrive_destination` — 尚不会汇入
- Actor loss从-3.93改善至0.11/-0.34，Barlow+SIGReg稳定
- **BC loss=0**: GT actions存储正确但actor waypoint_proj随机初始化 (旧BC ckpt用waypoint_dim=0)

### Waypoint 导航引导 (2026-05-09 NEW)

**设计**: 从 GT 轨迹计算 8-dim future relative positions → MLP 投影 → concat with WM feature → actor 输入

| 组件 | 说明 |
|------|------|
| **Waypoint 维度** | 8 = 1s/2s/5s offset (dx,dy) × 3 + merge point (dx,dy) |
| **投影** | MLP(8→512→512) → concat(WM_feature, projected_wp) = 3584-dim |
| **Imagination** | Zero embed (无GT未来位置) |
| **CLI** | `--use-waypoint --waypoint-offsets 1,2,5` |
| **涉及文件** | actor_critic.py, replay_buffer.py, world_model_policy.py, train_online_dreamer_v2.py |

---

## 共同超参数

```yaml
batch_size: 32
batch_length: 50
learning_rate: 3e-4
total_steps: 500000
bev_size: 300                  # 中心裁剪后原始分辨率
bev_downsample: cnn            # 可学习 CNN stride-2 下采样 (300→150)
cnn_factor: 2
encoder: CNN (enc_depth=64 → [128,192,256,256] + AdaptiveAvgPool2d(4))
RSSM: deter_dim=1024, stoch_dim=32, stoch_classes=64
hidden_dim: 512
seed: 42
```

---

## Phase 2 训练曲线指标

> 在训练过程中每100步记录，目标观测各方法的正则化loss趋势。

### 预期 vs 实际

| 指标 | KL-base | SIG-old | SIG-deter | DF | DF+SIG |
|------|---------|---------|-----------|----|--------|
| **正则化loss趋势** | 预期卡死1.0 | 预期上升0→3.2 | **预期下降→稳定** | N/A (Barlow) | **预期下降→稳定** |
| 实际 |  |  |  |  |  |
| **Barlow corr** | N/A | N/A | N/A | 预期高 | **预期最高** |
| 实际 |  |  |  |  |  |
| **SIGReg loss (原始)** | N/A | 预期上升 | **预期下降** | N/A | **预期下降** |
| 实际 |  |  |  |  |  |
| **重构loss (MSE)** | 预期高 | 预期高 | 预期高 | N/A | N/A |
| 实际 |  |  |  |  |  |
| **Reward loss** |  |  |  |  |  |
| 实际 |  |  |  |  |  |
| **训练速度 (steps/s)** | 预期~0.025 | 预期~0.025 | 预期~0.025 | 预期~0.04 | 预期~0.04 |
| 实际 |  |  |  |  |  |

---

## 详细训练日志

### 1. KL-base (DreamerV3标准)

- **JobID**: 1432760
- **日志路径**: `logs/kl_p2/`
- **WandB**: `sigreg-dreamer / kl_p2_s42`

| Step | KL loss | 重构loss | Dyn loss | 总loss | 备注 |
|------|---------|----------|----------|--------|------|
| 100 |  |  |  |  |  |
| 1000 |  |  |  |  |  |
| 5000 |  |  |  |  |  |
| 50000 |  |  |  |  |  |
| 100000 |  |  |  |  |  |
| 500000 |  |  |  |  |  |

**结论**:

---

### 2. SIG-old (离散one-hot SIGReg)

- **JobID**: 1432761
- **日志路径**: `logs/sigreg_old_p2/`
- **WandB**: `sigreg-dreamer / sigreg_p2_s42` (复用旧名)

| Step | SIGReg loss | 重构loss | Dyn loss | 总loss | 备注 |
|------|-------------|----------|----------|--------|------|
| 100 |  |  |  |  | 预期~0.03 |
| 1000 |  |  |  |  | 预期~3.20（上升） |
| 5000 |  |  |  |  |  |
| 50000 |  |  |  |  |  |
| 100000 |  |  |  |  |  |
| 500000 |  |  |  |  |  |

**结论**:

---

### 3. SIG-deter (连续deter+logits SIGReg)

- **JobID**: 1432762
- **日志路径**: `logs/sigreg_deter_p2/`
- **WandB**: `sigreg-dreamer / sigreg_deter_p2_s42`

| Step | SIGReg loss | 重构loss | Dyn loss | 总loss | 备注 |
|------|-------------|----------|----------|--------|------|
| 100 |  |  |  |  |  |
| 1000 |  |  |  |  |  |
| 5000 |  |  |  |  |  |
| 50000 |  |  |  |  |  |
| 100000 |  |  |  |  |  |
| 500000 |  |  |  |  |  |

**结论**:

---

### 4. DF (无解码器 + Barlow Twins)

- **JobID**: 1432763
- **日志路径**: `logs/df_barlow_p2/`
- **WandB**: `sigreg-dreamer / none_p2_s42`

| Step | Barlow loss | Dyn loss | Reward loss | Continue loss | 总loss | 备注 |
|------|-------------|----------|-------------|---------------|--------|------|
| 100 |  |  |  |  |  |  |
| 1000 |  |  |  |  |  |  |
| 5000 |  |  |  |  |  |  |
| 50000 |  |  |  |  |  |  |
| 100000 |  |  |  |  |  |  |
| 500000 |  |  |  |  |  |  |

**结论**:

---

### 5. DF+SIG (本文完整方法)

- **JobID**: 1432764
- **日志路径**: `logs/df_sigreg_p2/`
- **WandB**: `sigreg-dreamer / sigreg_p2_s42` (name冲突，需区分)

| Step | Barlow loss | SIGReg loss | Dyn loss | Reward loss | Continue loss | 总loss | 备注 |
|------|-------------|-------------|----------|-------------|---------------|--------|------|
| 100 |  |  |  |  |  |  |  |
| 1000 |  |  |  |  |  |  |  |
| 5000 |  |  |  |  |  |  |  |
| 50000 |  |  |  |  |  |  |  |
| 100000 |  |  |  |  |  |  |  |
| 500000 |  |  |  |  |  |  |  |

**结论**:

---

## Phase 3 指标（想象策略训练）

### v1 (旧参数 λ=0.95 τ=0.02 — 全部 value inflation)

| 指标 | DF+SIG v1 (1441661) | DF+SIG+CNN v1 (1442912) | E2E v1 (1442851) |
|------|---------------------|--------------------------|-------------------|
| Actor loss (终值) | ~-0.5 波动 | — | ~-1.0 |
| Critic loss (终值) | ~0.45 | — | ~1.5 |
| 想象reward均值 | ~0.117 | — | ~0.115 |
| **value_mean 峰值** | ⚠️ ~12 | ⚠️ ~10 | ⚠️ ~16.9 |
| 状态 | ❌ killed | ❌ killed | ❌ killed |

### v2 (修复参数 λ=0.5 τ=0.005)

| 指标 | DF+SIG+CNN v2 (1444483) | E2E v2 (1444484) |
|------|--------------------------|-------------------|
| value_mean (当前) | 0.42 ✅ | 0.37 ✅ |
| Critic loss (当前) | 0.63 | 0.78 |
| Actor loss (当前) | ~0.02 | ~-0.28 |
| 想象reward均值 | 0.119 | 0.115 |
| 状态 | 🔄 运行中 step4300 | 🔄 运行中 step350 |

---

## Phase 4 指标（在线微调 / 闭环评估）

| 指标 | DF+SIG P3 (1442903) | DF+SIG+CNN P3 | DF+SIG+E2E P4 | PPO参照 |
|------|---------------------|---------------|---------------|---------|
| 汇入成功率(%) | 79% (整体survival) |  |  | ~85% |
| 碰撞率(%) | 21.0% |  |  | ~5% |
| 平均episode reward | 18.2 (loc1=28.4, loc3=8.1) |  |  | ~30 |
| 平均回合长度 | 26/476 (5.5%) |  |  | |

---

## P4 Eval 结果 (2026-05-04, 1442903)

使用 DF+SIG P3 step4000 ckpt 在 loc1 + loc3 验证集上闭环评估 100 episodes：

| 指标 | loc1 (cologne_fortiib) | loc3 (bergheim_roemer) | 总体 |
|------|------------------------|------------------------|------|
| Survival | 38/50 (76.0%) | 41/50 (82.0%) | 79/100 (79.0%) |
| Collision | — | — | 21/100 (21.0%) |
| Avg Reward | 28.4 | 8.1 | 18.2 |
| Avg Steps | — | — | 26/476 (5.5%) |

**分析**: 79% survival 对 step4000 P3 来说还可以，但 21% 碰撞率偏高。loc1 的 reward (28.4) 远高于 loc3 (8.1)，场景差异大。AC 仅训练 4000 步 + value inflation→10 限制了表现。

---

## 拓扑引导世界模型 (Topology-Guided WM) — 2026-05-07

> **学术命名**: Topology-Guided Decoder-Free World Model (TopoWM)
> **核心思想**: 利用 geometric merge endpoint（SUMO 拓扑提取的固定几何汇入点）引导模型学习匝道→主路转换表征。
> **Phase 标签改进 (2026-05-11)**: 从 per-vehicle `merge_frame_idx`（每个司机的变道帧）改为 geometric merge frame（车辆距离固定端点 <25m 的首帧），每个 on-ramp 唯一。详见 `merge_endpoints.json`。

### 方案演变

| 版本 | 阶段 | 设计 | 状态 | 结论 |
|------|------|------|------|------|
| **v1 (P2Topo)** | Phase 2 | PhaseHead on RSSM features | ❌ 1453909 已停止 | Barlow+SIGReg+PhaseHead 三目标梯度冲突 |
| **v2 (P3Topo)** | Phase 3 BC | PhaseHead on Actor hidden | 🔄 1456465 运行中 | WM冻结，无正则化干扰 |

### P2Topo v1 早期结果（1453909, step 50-800）

| Step | Phase Loss | Phase Acc | Barlow | SIGReg |
|------|:----------:|:---------:|:------:|:------:|
| 100 | 0.6438 | **0.83** | 0.0023 | 0.0012 |
| 200 | 0.6912 | 0.55 | 0.0021 | 0.0011 |
| 500 | 0.7319 | 0.28 | 0.0015 | 0.0011 |
| 800 | 0.7180 | 0.43 | 0.0015 | 0.0010 |

> **结论**: phase_accuracy 从 0.83→0.28-0.55 无效震荡，loss 先降后升。Barlow（off-diagonal→0）+ SIGReg（分布→N(0,I)）合力对抗 PhaseHead 的判别梯度。phase_head_weight=1.0 不足以对抗两侧正则化。

### P3Topo v2（Actor 相位条件）

> Phase head 加在 Actor 内部：`h = actor.net(feature)` → `phase_pred = phase_head(h)`。
> WM 冻结，无 Barlow/SIGReg 干扰。L = MSE(action, GT) + λ·CE(phase, GT_phase)。

| Job ID | 名称 | 状态 |
|--------|------|------|
| 1456465 | BC+Topo (64×64, df_sigreg ckpt) | 🔄 运行中 |

## 当前状态 (2026-05-08)

### DAPO 最终结论
| Job ID | 名称 | 配置 | 结果 | 结论 |
|--------|------|------|------|------|
| 1446937 | DAPO v2 (WM想象) | K=8, collision proxy, P3 actor | actor_loss=-100, rew=0.13, 碰撞多 | ❌ WM想象训练出的actor完全不可用 |
| 1448962 | DAPO scratch (真实环境) | K=8, scratch actor, steer=0.5 | surv 0%~100%摆动, act_std不动, 120 update无收敛 | ❌ 从零在线DAPO无法学会汇入 |

> **核心结论**: 无论从 WM 想象训练的 actor 还是 scratch actor 出发，直接 DAPO 在线训练都无法收敛。
> **必须 BC 预训练**：先用 GT 行为给 actor 一个合理起点，再 DAPO 微调。
> 旧 Phase 3 任务 (1444483, 1444484, 1444599) 全部废弃。

### P4 Eval 结果汇总
| Job ID | 名称 | survival | collision | avgR |
|--------|------|----------|-----------|------|
| 1445012 | DF+SIG P3 v2 (step4000) | 79% | 21% | 18.2 |
| 1445013 | E2E v2 (step2000) | 79% | 21% | 18.2 |
| 1446816 | CNN P3 v2 (step8100) | 79% | 21% | 18.2 |

> **三个方法完全一致！** CNN frontend 和 E2E joint training 都没有带来改善。
> 瓶颈可能在 WM 质量或 reward 设计，而非编码器结构或训练范式。

### DAPO P4 Post-training
| Job ID | 名称 | 状态 | 备注 |
|--------|------|------|------|
| 1445312 | v1 | ❌ | `agent_policy=None` → WorldModelPolicy |
| 1446817 | v2 (第一次) | ❌ | state batch dim 错误，squeeze 修复 |
| 1446937 | v2 (WM想象) | ❌ | actor_loss=-100, rew=0.13, 碰撞多 |
| 1448962 | scratch (真实环境) | ❌ | surv摆动, 从零学不会 |

### In-place Autograd Bug (重要修复)
`action[:, 0] *= steer_scale` 是 in-place 操作，导致 autograd 图破坏。
所有 DAPO update 静默失败，训练21h无任何学习。
修复: `torch.cat([action[:, 0:1] * steer_scale, action[:, 1:2]], dim=1)`

### Bug 修复记录
1. **CNN P3 eval shape mismatch**: `WorldModel.encode()` CNN frontend 64→300 上采样
2. **DAPO P4 env 初始化**: `agent_policy=None` → `WorldModelPolicy` + `setup_wm_policy()`
3. **DAPO state 维度**: `_GLOBAL_LAST_STATE` squeeze(0) 去掉 batch=1
4. `lambda_gae=0.95→0.5`, `slow_value_tau=0.02→0.005`, `WANDB_MODE=offline`

## DAPO 论文优化策略 (arXiv:2503.14476)

> DAPO: An Open-Source LLM RL System at Scale (ByteDance × Tsinghua AIR, 2025)
> 将 Naive GRPO 在 AIME 2024 上从 30→50 分，超越 DeepSeek-R1-Zero-Qwen-32B(47) 且仅用一半步数。

**四阶段提升：**

| 配置 | AIME avg@32 | 我们的对应 |
|------|:-----------:|-----------|
| Naive GRPO | 30 | ❌ 基础 group PG |
| + Overlong Filtering | 36 | — (LLM 特有) |
| + Clip-Higher | 38 | ✅ 非对称裁剪（pos→max3, neg→min-1） |
| + Soft Overlong Punishment | 41 | — (LLM 特有) |
| + Token-level Loss | 42 | ✅ 步级 log_prob 求和（已默认） |
| + Dynamic Sampling | 50 | ✅ 过滤 std<1e-4 的无信号组 |

**应用到我们的 P4 DAPO：**
1. **Dynamic Sampling** — 跳过组内 K 条轨迹 reward 方差极低的 batch（无梯度信号）
2. **Clip-Higher** — 非对称 advantage 裁剪：正向 max=3.0（鼓励探索），负向 min=-1.0（限制惩罚）
3. **Collision proxy** — continue_head 预测 < 0.3 视为碰撞风险，减去 `dapo_collision_weight=5.0`

---

## 路线修正 (2026-05-06): 废弃 P3 想象训练, 改用 BC→DAPO 框架 (2026-05-07 更新: 300×300 输入, 无语义辅助监督)

### 为什么废弃旧 Phase 3 (WM 想象训练)

旧 Phase 3 在 WM 冻结后，用 critic + actor 在 imagination 中训练策略。三个关键问题：

1. **WM 无法模拟危险状态**：WM 在安全离线数据上训练，从未见过碰撞/出界的 latent state。actor 在 imagination 中探索到 WM 未见过的状态时，WM 的 rollout 退化，critic 给出错误 value 估计。结果：actor 学会 hard left + full throttle 的破坏性策略，且 value inflation 无法根除。

2. **Critic 是脆弱环节**：即使调低 λ 和 τ，value inflation 仍缓慢上升。DAPO 论文 (arXiv:2503.14476) 也指出 critic-based advantage 在小样本在线 RL 中不稳定，group-based advantage 是更鲁棒的替代。

3. **P4 eval 结果天花板**：三种 WM 变体 (DF+SIG, DF+SIG+CNN, E2E) 的 P4 eval 结果完全一致 (79% survival, 21% collision)，说明瓶颈在 pipeline 设计而非模型结构。

### 新框架: 表征 → 模仿 → 群组对比微调

```
Phase 2 (WM 训练) → Phase 3 (BC 预训练) → Phase 4 (DAPO 在线微调)
    已完成              NEW!                  框架修复后
```

**Phase 3 - BC 预训练 (新增)**：
- 在 WM 特征空间上用 GT 动作做行为克隆（Behavior Cloning）
- 目标：让 actor 学会一个合理的初始策略（不碰撞、能行驶）
- 损失：`L_BC = MSE(action_pred, action_gt)` 或 `-log_prob(action_gt)`
- 数据：训练集 GT 轨迹，WM 编码后提取 RSSM feature
- 预期效果：actor 输出接近人类驾驶的动作分布

**Phase 4 - DAPO 在线微调 (修复后)**：
- 从 BC 初始化的 actor 出发，在真实环境中用 DAPO 微调
- K=8 条轨迹组内对比，无需 critic，自然避免 value inflation
- Clip-Higher: 正向 advantage 放大 (max=3.0)，负向限制 (min=-1.0)
- 碰撞惩罚代理：continue_head 预测 < 0.3 视为碰撞风险

### 对比管线

不同 WM 变体 → 相同 BC→DAPO 下游管线 → 对比最终 survival rate：

| WM 变体 | 核心创新 | Phase 2 状态 | BC 预训练 | DAPO 微调 | 最终 survival |
|---------|---------|-------------|----------|----------|--------------|
| **DF+SIG** | Barlow+SIGReg (本文完整) | ✅ step4000 | ⬜ | ⬜ | — |
| **KL-base** | DreamerV3 标准 KL | ⬜ 需重训 | ⬜ | ⬜ | — |
| **SIG-deter** | SIGReg + 解码器 | ⬜ 需重训 | ⬜ | ⬜ | — |
| **DF only** | 仅 Barlow (消融 SIGReg) | ⬜ 需重训 | ⬜ | ⬜ | — |

> 核心逻辑：通过相同的下游管线，隔离出 WM 质量对最终策略的影响，验证 decoder-free + SIGReg 的优势。

### BEV 输入改进 (2026-05-07)

- **旧方案**: BEV 400×300 → 中心裁剪 300×300 → bilinear resize → 64×64 输入
- **新方案**: BEV 400×300 → 中心裁剪 300×300 → CNNFrontend(s=2) → 150×150 → BEVEncoder → embed
- **原因**: bilinear resize 均匀平均所有像素，小型车辆（~2px）和空白路面权重相同。可学习 CNN 前端自主保留任务关键信息（车辆位置、车道线）。
- **文献支持**: 近 2 年驾驶世界模型综述 (arXiv:2501.11260, arXiv:2502.10498) 显示隐式世界模型（World4Drive, LAW, InDRiVE）无需显式语义辅助监督即可完成端到端规划任务。语义 mask 不是必需的。

### WM 辅助监督 (已弃用)

经过文献调研（World4Drive ICCV 2025, LAW ICLR 2025, InDRiVE 2025, SEM² TITS, DriveWorld CVPR 2024），决定 **不在 Phase 2 加入 road_head / vehicle_head 辅助监督**。原因：

1. 近 2 年 SOTA 驾驶世界模型均使用纯自监督（JEPA/BYOL/decoder-free），不依赖语义标签
2. 事后投影 SUMO polygon 做 road mask 对齐不可靠（坐标系/内外参/多边形采样多环节累积偏差）
3. 匝道汇入场景中汇入决策依赖的是动态交互（车辆速度、间隙），而非静态道路布局

论文中可作为消融讨论：隐式表征 vs 显式语义辅助监督。

### 实验待办

| # | 任务 | 依赖 | 状态 |
|---|------|------|------|
| 1 | 300×300 + CNN 前端 WM 训练 (DF+SIG) | — | ⬜ 代码已更新 |
| 2 | 实现 BC 预训练脚本 | #1 | ⬜ |
| 3 | DF+SIG: BC pretrain + DAPO finetune | #2 | ⬜ |
| 4 | 其他变体重训 (KL/SIG-deter/DF) | #3 | ⬜ |
| 5 | 全变体 P4 eval 消融对比 | #3,#4 | ⬜ | |

### 当前在线 DAPO 探索 (保留观察)

| Job ID | 配置 | 状态 | 备注 |
|--------|------|------|------|
| 1448962 | scratch actor, steer=0.5, K=8, real env | 🔄 运行中 | update 120, surv摆动, 待观察 |
| 1446937 | DAPO v2 (WM imagination) | ❌ 已结束 | actor_loss=-100, 不可用 |

---

## Speed 辅助监督实验 (2026-05-08 更新)

> **动机**: reward prediction (loss≈0.01) 信号太弱，用 speed 替换为主要监督信号。

| # | 缩写 | 前端 | 辅助头 | speed head | SLURM JobID | 状态 |
|---|------|------|--------|------------|-------------|------|
| 10a | **DF+SIG+Speed v1** | CNN s=2 | speed_head (MSE raw) | λ=1.0 | 1462794 | ❌ killed (loss震荡3-42) |
| 10b | **DF+SIG+Speed v2** | CNN s=2 | speed_head (MSE symlog) | λ=0.1 | 1464967 | 🔄 运行中 |
| 11 | **DF+SIG+JEPA** | CNN s=2 | JEPA (k=1, λ=0.1) + speed_head | λ=0.1 | 1465170 | 🔄 运行中 |

### v1 训练指标 (1462794, step 50-2250)

speed_loss 在 3.23 到 42.20 之间剧烈震荡，无下降趋势。barlow 从 0.09 缓慢降至 0.07，sigreg 从 0.40 降至 0.09。

**v1 失败原因**：
1. MSE 直接预测 0-30 m/s 物理量，对大值极其敏感（30²=900 vs 3²=9）
2. speed_head_weight=1.0 使 speed loss 占 total loss 98%，挤压 Barlow/SIGReg 表征学习
3. 25fps 位置差分放大噪声（0.1m 误差 → 2.5 m/s 速度误差）

**v2 修复**：
- symlog 压缩速度标签（同 reward head）
- clamp(0, 50) 去异常值
- speed_head_weight 1.0 → 0.1

### 预期效果

| 指标 | v1 (MSE raw) | v2 (MSE symlog, λ=0.1) |
|------|-------------|----------------------|
| speed_loss | 3-42 震荡, 无趋势 | 稳定下降 |
| barlow | 0.07-0.09 | 正常收敛（不被挤压）|
| sigreg | 0.09-0.40 | 正常收敛 |

---

## JEPA 未来特征预测 (2026-05-08 NEW)

> **核心思路**: 3 个标量信号（reward+speed+continue=3维）无法引导 3072 维特征学习。
> JEPA（Joint Embedding Predictive Architecture）在 latent 空间预测未来特征：
> `predictor(feature[t], action[t]) → feature[t+1]`，提供 3072 维密集自监督信号。

### 设计

| 组件 | 说明 |
|------|------|
| **输入** | feature[t] (3072-dim) + action[t] (2-dim) |
| **Predictor** | MLP(3074→1024→1024→3072) with LayerNorm+SiLU |
| **目标** | feature[t+1] with **stop-gradient** (BYOL-style 防坍塌) |
| **损失** | MSE(pred, target) — mean reduction |
| **参数量** | +1.7M (WM total 29.7M) |
| **k 值** | 1 (预测下一帧) |

### 为什么有效

- 只有编码了**车辆位置、速度、道路几何**等物理信息的维度，才能通过 action 预测到下一帧对应状态
- 编码了 BEV 噪声/空白路面的维度无法被 action 预测 → 模型被迫**遗忘无关信息**
- 文献支撑: AD-L-JEPA (2025), BYOL-Drive (2025) 均使用 latent-space prediction 替代像素重建

### 与现有组件的协同

| 组件 | 作用 | 类型 |
|------|------|------|
| Barlow | 维度间去冗余 | 结构约束 |
| SIGReg | 分布→N(0,I) | 边界约束 |
| **JEPA** | **内容必须能预测未来** | **内容引导** |
| Speed | 显式标量监督 (ego speed) | 弱监督 |

| Job ID | 配置 | 状态 |
|--------|------|------|
| 1465170 | DF+SIG+CNN+JEPA(k=1,λ=0.1)+Speed(λ=0.1) | 🔄 运行中 |

---

## 轨迹预测辅助头 (TrajHead, 2026-05-08 NEW)

> **核心思路**: 汇入的本质是 ~10m 横向位移，这在轨迹空间是 100x SNR 于 steer 信号。
> WM 特征预测自车坐标系下的未来 (Δx, Δy)，迫使 WM 编码道路几何和自车运动。

### 设计

| 组件 | 说明 |
|------|------|
| **输入** | feature[t] (3072-dim) |
| **TrajHead** | MLP(3072→512→512→H*2) with SiLU |
| **输出** | ego-centric (Δx, Δy) for H=10 frames (0.4s) |
| **标签** | positions[t+k] - positions[t], rotated by -heading[t] |
| **损失** | MSE in symlog space |
| **参数量** | +2.7M (WM total 32.4M) |

### 为什么有效

- 匝道上 road curves right → Δy≈+1-2m/0.4s；主路上 straight → Δy≈0
- 如果 WM 特征只看惯性 (速度+朝向) → 预测 Δy≈0 → 在匝道上有大误差 → 梯度逼迫 WM 学道路几何
- **Ego-centric 坐标系**: 消除 absolute location 信息，天然 location-invariant
- **与 Barlow/SIGReg 不冲突**: 每个维度独立预测自己 (连续回归)，不要求维度间协同

### 代价权衡

| | Steer (BC target) | TrajHead (WM aux) |
|---|---|---|
| 信号强度 | 0.035 | **10m** |
| SNR | 0.6 | **~100** |
| 汇入可检测性 | 不可检测 | **强可检测** |

### 损耗协同

| 组件 | 类型 | 维度 | 引导什么 |
|------|------|------|---------|
| Barlow | 结构 | 标量 | 维度去冗余 |
| SIGReg | 结构 | 标量 | 分布→N(0,I) |
| JEPA | 内容 | 3072-dim | 时序可预测性 |
| **TrajHead** | **内容** | **20-dim (H×2)** | **空间位移强监督** |
| Speed | 内容 | 1-dim | 速度回归 |

| Job ID | 配置 | 状态 |
|--------|------|------|
| 1465335 | DF+SIG+CNN+JEPA+Traj(H=10)+Speed | 🔄 运行中 |

---

| Job ID | 配置 | 步数 | 帧数 | Best loss | 速度 |
|--------|------|------|------|-----------|------|
| 1462967 | CNN P2 step4000, seq_len=50 | 2000 | 1.6M | 0.0036 | 46 f/s |

BC loss 在 0.0015-0.0096 之间波动，无明显下降趋势。但 loss 绝对值已极低（tanh 空间 [-1,1] 内 RMSE≈0.06），actor 已学会从 WM 特征预测接近 GT 的动作分布。

> BC loss 低不代表闭环可用。关键是 actor 在 P4 真实环境中的表现。

---

## P4 Eval 结果 (2026-05-08)

### Random Actor vs BC Actor

| 评估 | Job ID | Actor | survival | collision | avgR | avg steps | 终止原因 |
|------|--------|-------|----------|-----------|------|-----------|---------|
| **Direct** | 1463046 | random | 79.5% | 20.5% | 21.4 | 27/464 | env_done |
| **BC→P4** | 1464968 | BC trained | 评估中 | — | — | — | 全部 env_done (31-33步) |

### ⚠️ 关键发现：Random 和 BC Actor 表现一致

两次评估的 episode 都在 ~30 步左右以 `env_done` 终止（非碰撞、非到达目的地）。这意味着无论 actor 是否训练，**车辆都在 30 步内驶出道路网络，被环境强制终止**。

**与旧结果完全一致**：

| 旧 (64×64, P3 想象训练) | 新 (300×300 CNN, BC) | Random |
|--------------------------|----------------------|--------|
| 79% survival | 79.5% survival | 79.5% survival |
| 26/476 steps | 评估中 | 27/464 steps |

> 三个完全不同训练方式（旧 P3 想象、新 BC、未训练）得到一致的 P4 表现。
> **瓶颈不在 actor 训练方式，在 WM 表征质量。**

---

## 🔴 核心反思：为什么 WM 表征无法支撑驾驶决策 (2026-05-08)

### 问题

P4 eval 一致显示：不管 actor 怎么训练，闭环表现都等于随机。WM 特征中不包含足够的驾驶信息。

### 根因链

**1. 正则化≠任务引导**

Barlow+SIGReg 防止了表征坍塌，但没有告诉模型"该编码什么"：
- Barlow: 维度解耦（每个维度独立）→ 好的特征空间形状
- SIGReg: 分布约束（N(0,I)）→ 好的特征空间边界
- 但都没有提供"哪些信息对驾驶重要"的信号

```python
# 模型优化的是:
total_loss = 0.005*barlow + 0.1*sigreg + 1.0*reward + 0.1*speed
#               ↑ 解耦      ↑ 分布       ↑ ~0.01     ↑ 标量,太弱
```

**2. 监督信号太弱**

| 信号 | 维度 | loss 量级 | 能引导多少维度 |
|------|------|----------|--------------|
| reward | 1 | ~0.01 (饱和) | ~1/3072 |
| speed | 1 | symlog ~0.5 | ~1/3072 |
| continue | 1 | ~0.0001 | ~1/3072 |
| **有效信号合计** | **3维** | | **~0.1% 的特征维度** |

模型只需用 3/3072 维编码 reward/speed/continue，剩余 3069 维只需满足 Barlow+SIGReg 约束即可——它们可以编码任意无关信息。

**3. 解码器并非无用**

原始 DreamerV3 用像素重建虽然"浪费"（重建空白路面），但提供了密集的监督信号——3072 维特征都必须编码可解码为 300×300×3=270K 像素的信息。Decoder-free 删掉了这个密集信号，但没找到等强度的替代品。

**4. 训练严重不足**

300×300 CNN WM 在 A800 上仅 0.1 fps。3 天只能训练 ~26k 步（5% 的目标 500k）。即使在更长训练中找到好表征，当前时间预算也不允许。

### 可能的方向

| 方向 | 做法 | 风险 |
|------|------|------|
| **A. 多头密集监督** | 预测多车辆相对位置、距离、速度、lane offset 等 | 需要重新采集数据 |
| **B. 对比学习/未来预测** | JEPA-style：预测未来 RSSM 特征 | 理论正确但实现复杂 |
| **C. 恢复部分解码器** | 低分辨率 decoder（32×32 替代 300×300） | 偏离 decoder-free 论文定位 |
| **D. 降低训练成本** | batch=8, 更小 encoder, 加速到 0.5+ fps | 需验证损失下降趋势 |
| **E. 用旧版 64×64 bilinear** | 减小 BEV 分辨率加速训练 | 信息损失大，但旧管线已验证可行 |

### 建议优先级

1. **等 BC→P4 和 speed v2 结果**：如果 speed symlog 让 loss 稳定下降，说明方向对；如果 BC→P4 仍然 30 步终止，确认瓶颈在 WM
2. **尝试 D（降低训练成本）**：batch=8 或更小 encoder，先让训练快到能看趋势
3. **认真考虑 C 或 A**：decoder-free 可能对驾驶场景不够——驾驶需要精细的时空动态理解

---

## 实验矩阵（新 300×300 CNN 管线）

| # | 缩写 | 配置 | WM JobID | BC JobID | P4 Eval |
|---|------|------|----------|----------|---------|
| 1 | DF+SIG+CNN | Barlow+SIGReg, CNN s=2 | 1452527 (step5050) | 1462967 (best 0.0036) | 1464968 (评估中) |
| 2 | DF+SIG+Speed v2 | + speed head symlog | 1464967 (运行中) | ⬜ | ⬜ |
| 3 | DF+SIG+Unsh | PixelUnshuffle s=2 | 1452528 (step5050) | ⬜ | ⬜ |

---

## 🔴 P4 Eval 最终诊断 (2026-05-09): 为什么总是79.5% survival

### 代码层面确认

`agent_manager.py:187-191` 确认 `WorldModelPolicy.act()` 被正确调用（非replay策略在before_step执行），`env.step([0.0, 0.0])` 的dummy动作未被使用。

### 根因

1. WM特征坍塌 → 所有actor（random/BC/P3）输出≈0（steering≈0, accel≈0）
2. 车辆直行 → ~27步后驶出道路 → MetaDrive `done=True` → `env_done`
3. "79.5% survival" = 79.5%以off-road终止（未撞车），20.5%先撞到其他车辆，**0%汇入成功**

### 证据

| 评估 | Actor | survival | 终止原因 | avg steps |
|------|-------|----------|---------|-----------|
| 1463046 | random | 79.5% | env_done | 27/464 |
| 1469725 | JEPA+Traj (NO BC) | 79.5% | env_done | — |
| 1464968 | BC trained | 79.5% | env_done | 31-33/464 |

> 三种完全不同actor（随机、WM特征上的BC、JEPA特征上的BC）得到完全一致的结果。
> **瓶颈在WM表征质量，不在actor训练方式。**

---

## 🔑 Phase-Conditional RSSM + MoE WM 实验 (2026-05-09)

> **Phase 标签更新 (2026-05-11)**: Plan A 使用的 phase_labels 来源已从 per-vehicle `merge_frame_idx` 改为 geometric merge endpoint（距离最近 merge endpoint <25m 的首帧）。merge endpoint 从 SUMO 拓扑提取，固定每匝道唯一。

### 设计

| 方案 | JobID | 配置 | GPU | 状态 |
|------|-------|------|-----|------|
| Plan A | 1472091 | PhaseCond RSSM+JEPA(k=125)+Traj+Speed+PhaseHead | gpu8010 | 🔄 running |
| Plan B | 1472092 | MoE RSSM(3exp)+JEPA(k=125)+Traj+Speed | gpu8010 | 🔄 running |

**共同**: batch=4, batch_length=130, bev=300×300, CNN s=2, Barlow λ=0.005, SIGReg λ=0.1

### 早期训练指标 (step ~7500)

| 指标 | Plan A (PhaseCond) | Plan B (MoE) | 解读 |
|------|-------------------|-------------|------|
| barlow | 正常收敛 | 正常收敛 | |
| **JEPA loss** | 0.0356 | **0.00178** | **MoE 20x better** |
| phase loss | 0.6453 | N/A (隐式) | |
| speed loss | 正常下降 | 正常下降 | |
| fps | 0.2 | 0.2 | |

> **关键发现**: MoE soft routing 前期所有 expert 共享梯度 → 自然分化分工。
> Phase-Conditional hard routing 每个 expert 仅见 ~1/3 数据，早期 JEPA 学习慢 20x。

### 修复记录

| 问题 | 修复 | 文件 |
|------|------|------|
| Phase label bug (post-merge未赋值) | swap赋值顺序 | offline_buffer.py |
| JEPA k=125 silently skipped (seq_len=50<125) | --batch-length 130 | main.py + slurm |
| `--batch-length` CLI缺失 | 添加argparse | main.py |
| batch=16+len=130 OOM (68 GiB) | batch=4 | slurm |
| trainer.py 未打印jepa/traj | 添加aux_str | trainer.py (已sync)

---

## 🆕 密集回归监督 + SIGReg 消融 (2026-05-11)

### 动机

PhaseHead (分类头) 在 Phase 2 失败（Barlow+SIGReg+PhaseHead 三目标梯度冲突），但回归头 (连续值预测) 理论上不冲突：
- SIGReg → N(0,I)：不禁止单峰结构
- 回归头：只需特征某方向携带方差，单峰分布即可线性映射任意值
- PhaseHead：需要三模态聚类 → 与 N(0,I) 互斥

### 新增回归头

| 头 | 输出维度 | Weight | 动机 |
|----|:---:|:---:|------|
| VehicleHead | 10 (5车×2坐标) | 0.1 | 强制编码交通状态 |
| CurvatureHead | 1 (标量) | 0.15 | 强制编码匝道几何 |

### SIGReg target 消融

SIGReg 默认推 h_t (GRU确定性状态, 1024-dim) → N(0,I)。h_t 理应编码全部历史结构，推白噪声与回归头"保留信息"需求对撞。

| target | h_t受干扰？ | 设计理念 |
|--------|:---:|------|
| `deter+logits` (当前默认) | ✅ 弱推 | 原始论文 |
| **`logits`** (新) | ❌ 不碰 | 仅管随机层，h_t 自由编码结构 |

### 实验

| JobID | 名称 | 配置 | sigreg_target | GPU | 状态 |
|-------|------|------|:---:|-----|------|
| 1478738 | df_traj_base | TrajH125 基线 (无Veh/Curv) | deter+logits | gpu8002 | 🔄 |
| 1480109 | df_traj_vc | TrajH125+Veh+Curv | deter+logits | gpu8002 | 🔄 |
| 1482759 | df_sigL | TrajH125+Veh+Curv | **logits** | gpu8014 | 🔄 |

**SLURM**:
```bash
python main.py --phase phase2 --reg sigreg --sigreg-target logits \
    --barlow-lambda 0.005 --bev-downsample cnn --cnn-factor 2 --batch-size 16 \
    --use-traj-head --traj-head-weight 0.1 --traj-horizon 125 \
    --use-vehicle-head --vehicle-head-weight 0.1 --n-surrounding-vehicles 5 \
    --use-curvature-head --curvature-head-weight 0.15 \
    --sigreg-lambda 0.1 --total-steps 500000 --seed 42
```

### 关键观察

- 对比 1480109 vs 1478738：Vehicle+Curvature 是否改善 JEPA/Barlow 收敛
- 对比 1482759 vs 1480109：`logits` 消融是否改善回归头 loss + SIGReg loss 是否下降

---

## Online DreamerV3 Bug 修复记录 (2026-05-10)

经过多轮迭代修复，两任务 (no-wp + wp) 均正常运行（0 engine errors, ~90 episodes）。

### 修复记录

| Job ID 轮次 | 问题 | 症状 | 修复 |
|------------|------|------|------|
| 1475000/01 | MetaDrive engine singleton re-init | scenario切换后全部"Can not call this API" | `force_reset_engine()`: 直接清零`BaseEngine.singleton`+`EngineCore.global_config` |
| 1476756 | `buffer.sample()`返回waypoints (5值) | `ValueError: too many values to unpack` | 5处调用改用`[:4]`索引/`sample_result[0]` |
| 1476756 | `waypoint_proj[-1]`是SiLU | WP任务启动即崩溃 | 改为`[-2]`访问最后Linear层 |
| 1476775/98 | `env.close()`抛异常→engine未重置 | 前30ep正常→此后全部engine error | `force_reset_engine()` with try/finally |
| 1478167/68 | BC loss用两次独立`buffer.sample()` | BC loss始终0.0 (数据不匹配) | 单次采样复用obs+actions+GT |
| 1478167/68 | `is_first`从未设为True | 序列跨越episode边界 | `buffer.add(is_first=(start_step==0 and i==0))` |
| 1478167/68 | Eval env未关闭 | 最后一个eval env泄漏 | finally+except加env close |

### 当前已知问题

1. **BC loss=0**: 旧BC ckpt用`waypoint_dim=0`训练 → waypoint_proj层随机初始化 → actor输出无意义 → BC约束无效
   - **修复方案**: 写对齐版P3 (waypoint_dim=8, 同WM ckpt, CSV计算waypoints)
2. **0%汇入成功**: ep90+仍全部env_done/crash, actor尚未学会汇入
   - 观察中待更多训练步数
3. **WP vs No-WP无差异**: 两任务表现几乎相同 (waypoint_proj层未训练, WP无法发挥作用)

---
## 🔴 关键修复: GT动作物理匹配bug (2026-05-17)

### 问题诊断

之前所有在线实验(phase_reward / failure_reflection / phase_moe)的GT warmup episode都在~10步crash。根因是**两个物理匹配错误**：

| Bug | 原值 | 修复 | 影响 |
|-----|------|------|------|
| `decision_repeat` | 5 (10fps) | 2 (25fps) | 每步action被应用0.1s而非0.04s，2.5x过长 |
| throttle公式 | 无物理参数 | PID速度追踪 | open-loop无阻力补偿 → 速度漂移 → crash |

### 修复

- `decision_repeat=2`：匹配exiD数据25fps
- PID throttle：`throttle = Kp*(v_desired - v) + Ki*∫err + Kd*derr`，Kp=0.6, Ki=0.15, Kd=0.1
- 修改文件：`envs/world_model_policy.py`, `train_online_dreamer_v2.py`

### 验证

- 本地：200帧完整运行，速度误差<0.2 m/s，零crash
- HPC Job 1500741：GT warmup从10步→418步 (42x提升)

### 结论

所有episode仍在step 418 crash（bc_loss=0→actor无行为先验）。

---
## 🔴 关键修复: offline/online action分布不匹配 + 移除BC (2026-05-17)

### 发现

离线.npz actions 与在线 MetaDrive 控制空间不一致（**2026-05-20 起在线已删除 `compute_gt_actions`，不再用反推 action 开车**）：

| | offline .npz (P2 训练) | 在线 buffer / 仿真 |
|---|---|---|
| 控制方式 | 采集时标签（exiD 原始尺度） | **GT warmup: exiD 速度 → PID → steer/throttle**；RL: actor |
| steering mean_abs | ~0.01 | PID/actor 输出 [-1,1] |
| throttle mean_abs | **~0.07** | PID 跟速可达更大 throttle |

离线数据存的是 exiD CSV 原始尺度，不是 MetaDrive `[-1,1]`。BC 与在线不兼容 → 已移除 BC loss。

### 修复

1. **移除waypoint_dim**: BC checkpoint用waypoint_dim=0训练，在线代码用waypoint_dim=8 → net.0.weight形状不匹配
2. **移除BC辅助loss**: BC checkpoint的action分布与在线RL不兼容
3. **纯在线RL**: P2 WM (df_ph step14000, phase_head 99% acc) + 随机初始化actor
   - `explore_std=5.0` (随机探索，非BC的1.0)
   - `gt_warmup_per_track=5` (更充足的buffer种子)
   - `curriculum_per_track=5` → 纯RL

### 涉及文件

- `envs/world_model_policy.py`: 移除waypoint全局状态和注入
- `models/actor_critic.py`: 移除waypoint_dim和waypoint_proj
- `training/replay_buffer.py`: 移除waypoint存储
- `train_online_dreamer_v2.py`: 移除compute_waypoints()、BC loss、waypoint CLI args

### 结论

BC checkpoint与在线MetaDrive环境动作空间不同，不能直接作为先验。纯在线RL+GT warmup seeding是更合理的起点。

之前3个在线arm全部60% surv / 0% merge的**根因是动作→物理映射错误，而非学习算法问题**。`decision_repeat` 是最隐蔽的bug——之前从未怀疑过。

---

## Online DreamerV3: Actor Collapse → Action-Dependent Imagination Reward (2026-05-20)

### 背景

多轮 online 实验（A800/L40，`phase_reward` / `online_v2` 等）在 ~10–20 ep 后出现 **actor collapse**：
- `act=[+1.00±0.00]` 或 `act=[+0.00±0.00]`，0% merge
- 想象回报中 `reward_head`（offline 速度启发式预训练）early online ≈ 常数
- `phase_head` 的 phase progress 对**同一步所有 action 相同** → REINFORCE 无偏好

设计文档：`docs/analysis/online_reward_redesign.md`

### 实验 #14 配置

| 项 | 值 |
|----|-----|
| SLURM | `slurm_online_action_reward.sh` |
| Job name | `act_rwd` |
| 分区 | A800, 2d, 64G |
| WM | `logs/df_ph/checkpoint_step14000.pt` |
| AC init | `logs/bc_vc_base/checkpoint_bc_best.pt` |
| 日志 | `logs/online_act_rwd/` |
| WandB | `online_action_reward_v2` (offline sync) |

**Imagination 改动**（`train_ac_dreamer`）：
- 去掉 `reward_head`（有 `phase_head` 时）
- `r = r_base + action_bonus - 10×crash`（v2 系数见 redesign doc）
- 关闭 `advnorm`
- 新增 metrics: `imag_reward_std`, `act_steer_std`, `act_throttle_std`, `p0/1/2_bonus_mean`

**Env / WM 不变**：buffer 仍用 `compute_merge_reward()`；WM online-only 仍训 `reward_head`。

### 提交命令

```bash
# 本地同步
rsync -avz meta_dreamer_pytorch/train_online_dreamer_v2.py \
  meta_dreamer_pytorch/slurm_online_action_reward.sh \
  hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/

ssh hpcAmd 'cd /share/home/u23516/code/meta_dreamer-main/pytorch && sbatch slurm_online_action_reward.sh'
```

### 成功判据

| 指标 | 失败（历史） | 目标 |
|------|-------------|------|
| `act_throttle_std` | →0 | >0.1 |
| phase0 throttle | +1.0 饱和 | 0.3–0.8 分布 |
| eval merge | 0% | >0% |
| `imag_reward_std` | ~0 | >0.05 |

### 当前局限与改法

| # | 局限 | 原因 | 如何改 |
|---|------|------|--------|
| 1 | **双 reward 不对齐** | AC 优化 imagination shaping；WM 学 env `compute_merge_reward` | buffer 足够后加 **online-only reward head** 进 imagination，或 `α·r_head + (1-α)·shaping` 衰减 |
| 2 | **Action bonus 是启发式** | 无 TTC/gap/邻车；Phase1 只奖 `\|steer\|` 不奖方向 | 在 WM latent 上接轻量 **online reward MLP**；或有 merge 侧向先验时用 **有符号 steer** |
| 3 | **无 ∂r/∂a 反传** | reward 在 `no_grad` 内 | 正常 Dreamer 设计；靠 REINFORCE + 多步 dynamics；若仍塌可加长 **wm-warmup** 再开 AC |
| 4 | **`continue_head` offline 迁移** | crash penalty 可能不准 | 用 online buffer 微调 continue；或加大 crash weight |
| 5 | **想象动力学误差** | RSSM 在线分布偏移 | 提高 `train_ratio`、更长 `batch_length`；eval 以 **真实 env** 为准 |
| 6 | **Phase 边界依赖 `merge_idx`** | env 与 phase_head 可能不一致 | 监控 phase 混淆矩阵；必要时 hard phase from frame |
| 7 | **BC ckpt 动作空间不一致** | 仅作 init，非 BC loss | 已移除 BC；若仍差可 **from-scratch actor** + 更高 `explore_std` |

### 调参旋钮（`train_online_dreamer_v2.py` imagination 块）

| 旋钮 | 默认 | 过强/过弱时 |
|------|------|------------|
| Phase0 `speed_bonus` | `0.2 * throttle.clamp(0,0.7)` | 饱和 +1.0 → 降到 0.1 或 clamp 0.5 |
| Phase1 `lane_change` | `0.12 * steer.clamp(0,0.6)` | 蛇形 → 减半 |
| Phase1 `brake_penalty` | `0.2` | 仍撞 → 提到 0.3 |
| `crash_penalty` | `10.0` | 不敢并线 → 降到 7；仍撞 → 15 |
| `explore_std` | 1.0 | 仍塌 → 1.5；太随机 → 0.8 |

### 结果

| Job ID | Episodes | act_std | imag_reward_std | eval merge% | 备注 |
|--------|----------|---------|-----------------|-------------|------|
| 1521920 | 0 | — | — | — | ❌ `unrecognized arguments: --bc-weight` |
| 1521930 | — | — | — | — | ❌ 已取消（多轨 15 条，非单轨调试） |
| 1521983 | — | — | — | — | ❌ 已 cancel（旧代码） |
| **1522052** | 启动中 | — | — | — | 🔄 **当前** 单轨 500 ep；`slurm_online_action_reward_single.sh`；GT 视频已生成 |

**1522052 已确认产出**（2026-05-20 22:40 起）：
- `logs/online_act_loc6_rec79/videos/gt_loc6_rec79_t97.mp4`（PID GT warmup）
- `ep010_*.mp4`, `ep020_*.mp4`（`--video-every 10`）
- 训练指标待 job 结束后从 `.out` / WandB `online_act_loc6_rec79` 补全

**单轨历史**：`slurm_single_test2.sh` / `slurm_single_test2_l40.sh` 均为 **loc6_rec79_t97**（merge_idx=59，LOW 密度）；日志目录 `online_single_test`、`online_single_l40`。

---

## Online GT 控制与视频路径（2026-05-20 确认）

### GT 视频是什么？

**是。** GT 参考视频 = **exiD 速度曲线 + 车道 PID 生成 action → 控制 MetaDrive 车辆 → 每步拍 BEV → 拼成 mp4**。

不是 CSV 反推 action 回放，也不是 RL actor。

```
exiD tracks.csv  (xVelocity, yVelocity)
        ↓ 合成为 gt_speeds[t] (m/s)
        ↓
WorldModelPolicy (gt_speeds != None 时)
  · throttle: PID( desired_speed - current_speed )
  · steering: 车道横向偏差 + 航向误差 PID
        ↓
MetaDrive 物理步 (decision_repeat=2, 25fps)
        ↓
capture_bev() → frames[]
        ↓
save_video → gt_{loc}_rec{rid}_t{tid}.mp4
```

触发条件：`track_ep == 0` 且 `--save-gt-video`（每条轨迹只存 **1 个** GT 参考视频）。

### PID 路径是否有问题？

**作为 GT warmup 方案，当前 PID 路径是合理且与代码一致的**（已删除错误的 `compute_gt_actions` 直接/间接控制）：

| 项 | 状态 |
|----|------|
| 速度来源 | exiD CSV 真实速度序列 ✅ |
| 油门 | PID 跟速（含积分，可维持高速阻力）✅ |
| 转向 | 车道 geometry 反馈（非全局 heading 回放）✅ |
| buffer 标签 | 存 **实际执行的** PID action（`_GLOBAL_PREV_ACTION`）✅ |
| 局限 | 非像素级复现 exiD 轨迹；地图/初始位姿误差仍存在 ⚠️ |

日志中 `[WM Policy] PID mode ON`、`[epN][GT]` 即该路径。

### 训练视频（actor / curriculum / RL）

`--video-every 10`：第 10、20、30… 个**完整 episode** 存盘（`total_episodes` 计数）。  
此时仿真由 **actor** 控制（`gt_speeds=None`），标签 `[CURR]` 或 `[RL]`。

### 视频保存路径

| 运行 | SLURM 脚本 | HPC 目录（`--video-dir`） |
|------|------------|---------------------------|
| **单轨 loc6_rec79（当前）** | `slurm_online_action_reward_single.sh` | `/share/home/u23516/code/meta_dreamer-main/pytorch/logs/online_act_loc6_rec79/videos/` |
| 多轨 15 条 | `slurm_online_action_reward.sh` | `.../logs/online_act_rwd/videos/` |
| 本地调试 | 命令行默认 | `meta_dreamer_pytorch/online_videos/` 或 `--video-dir` 指定 |

**单轨文件名示例**（loc6_rec79_t97）：

| 文件 | 内容 |
|------|------|
| `gt_loc6_rec79_t97.mp4` | 第 1 次 GT warmup（PID） |
| `ep010_loc6_rec79_t97.mp4` | 第 10 个完成 episode 的画面 |
| `ep020_...` | 第 20 个 episode（多为 actor） |
| `eval_loc6_rec79_t97.mp4` | eval 时生成（`--eval-same-track`） |

拉取示例：

```bash
scp hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/logs/online_act_loc6_rec79/videos/gt_loc6_rec79_t97.mp4 .
```

### 实验 #14b 单轨（action_bonus + 视频）

| 项 | 值 |
|----|-----|
| SLURM | `slurm_online_action_reward_single.sh` |
| Job | **1522052**（2026-05-20 重提，含 PID-only GT + 删 compute_gt_actions） |
| 轨迹 | loc6_rec79_t97, merge_idx=59 |
| 视频 | `--save-gt-video` + `--video-every 10` |

---

### 实验 #15 (ExpJ): Action-Dependent Phase Bonus in Imagination (2026-05-24)

**与 #14b 的关键区别**：action bonus 移到 `training/trainer.py` 的 imagination 循环中（而不是 `train_online_dreamer_v2.py` 环境reward）。通过 phase_probs 软路由。

**Imagination reward 公式**（两处：标准 P3 + DAPO 变体）：
```python
base_reward = (phase_probs × [-0.3, 0.5, 1.0]).sum(-1)

# Phase 0 (匝道): 鼓励加速 + 车道保持
p0_bonus = 0.3 * throttle.clamp(min=0) - 0.1 * |steer|

# Phase 1 (汇入): 鼓励换道 + 禁止刹车
p1_bonus = 0.2 * |steer| - 0.1 * |brake|

# Phase 2 (主路): 鼓励巡航 + 车道保持
p2_bonus = 0.1 * throttle.clamp(min=0) - 0.05 * |steer|

reward = base_reward + 0.3 × Σ(phase_probs[i] × pX_bonus)
```

| 项 | 值 |
|----|-----|
| SLURM | `slurm_expJ_action_bonus.sh` |
| 分支 | `feat/action-bonus` |
| Job | **1552879** |
| 轨迹 | loc6_rec79_t97, merge_idx=59 |
| Episodes | 500 |
| WM | `logs/df_ph/checkpoint_step14000.pt` |
| 日志 | `logs/expJ_action_bonus/` |
