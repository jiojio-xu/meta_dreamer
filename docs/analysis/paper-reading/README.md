---
title: "Paper Reading Overview: 世界模型 + 自动驾驶汇入决策论文综述"
type: overview
created: 2026-04-28
updated: 2026-05-16
---

# 世界模型 + 自动驾驶汇入决策 —— 论文阅读综述

> 硕士毕设方向：Decoder-Free World Model for Highway Merge-in

---

## 论文阅读地图

本目录收集了与毕设密切相关的论文笔记，按照与毕设的相关性和距离分为五层：

### 第一层：核心方法（直接复现/改进的对象）

| 论文 | 笔记 | 核心要点 | 与本文关系 |
|------|:---:|----------|------------|
| **DreamerV3** | [DreamerV3.md](DreamerV3.md) | RSSM + KL 正则化 + 想象训练 | 架构基础 |
| **LeWorldModel** | [LeWorldModel.md](LeWorldModel.md) | SIGReg 正则化的 JEPA，仅 2 项损失 | SIGReg 的来源 |
| **LeJEPA** | [LeJEPA.md](LeJEPA.md) | JEPA + 表示学习正则化，防止坍塌 | SIGReg 正则化的理论来源 |

### 第二层：核心对比基线（必须的实验对比）

| 论文 | 笔记 | 核心要点 | 与本文关系 |
|------|:---:|----------|------------|
| **TD-MPC2** | [TD-MPC2.md](TD-MPC2.md) | 隐式世界模型 + MPPI 规划, 317M | 核心对比：隐式 vs 显式世界模型 |
| **PLDM** | [PLDM.md](PLDM.md) | JEPA + VICReg 3项正则化 + MPPI | VICReg vs SIGReg 消融 |

### 第三层：互补性方法（启发但不直接比较）

| 论文 | 笔记 | 核心要点 | 与本文关系 |
|------|:---:|----------|------------|
| **DINO-WM** | [DINO-WM.md](DINO-WM.md) | 冻结 DINOv2 + ViT 预测 + CEM | 互补范式 |
| **MILE** | [MILE.md](MILE.md) | Model-based Imitation Learning 驾驶 | 驾驶世界模型的先驱 |
| **OccWorld** | [OccWorld.md](OccWorld.md) | 3D Occupancy VQ-VAE + GPT | 自动驾驶世界模型的另一种表示 |
| **RACE-SM** | [RACE-SM.md](RACE-SM.md) | 竞赛场景的世界模型 + RL | 世界模型 + 驾驶的已有验证 |

### 第四层：大型视频生成世界模型（不采用，仅供参考）

| 论文 | 笔记 | 核心要点 | 为什么不用 |
|------|:---:|----------|------------|
| **GAIA-1** | [GAIA-1.md](GAIA-1.md) | 6.5B Transformer + Diffusion | 训练需 64×A100，无法闭环 RL |
| **DriveDreamer** | [DriveDreamer.md](DriveDreamer.md) | SD + HDMap/3DBox 条件扩散 | 扩散推理慢，无 RL 闭环 |
| **Vista / Drive-WM / UniSim** | [Large-Video-WM-Survey.md](Large-Video-WM-Survey.md) | 大规模视频生成世界模型总览 | 计算开销巨大，无法闭环 |

### 第五层：Offline→Online Finetune & 探索引导 (2026-05 新增)

| 论文 | 笔记 | 核心要点 | 与本文关系 |
|------|:---:|----------|------------|
| **Guiding World Models** | [guiding_world_models_2025.md](guiding_world_models_2025.md) | Experience Rehearsal + Execution Guidance, offline→online 防遗忘 | **直接采用**: GT warmup = Execution Guidance |
| **DEMO (ICML 2024)** | [demo_icml2024.md](demo_icml2024.md) | 示范增强 reward/policy/WM 三端, stage discriminator 密集化 reward | **可操作**: phase head 输出 → dense reward |
| **Dreamer 4** | [dreamer4_2025.md](dreamer4_2025.md) | Transformer WM + shortcut forcing，纯离线 imagination RL | 验证"离线 WM + 想象 RL"可行性 |
| **Offline vs Online MBRL** | [offline_vs_online_mbrl_2025.md](offline_vs_online_mbrl_2025.md) | 系统对比 offline/online/tandem 三模式 DreamerV3 | 验证在线交互的必要性 |
| **Self-adapting WM** | [self_adapting_wm_2025.md](self_adapting_wm_2025.md) | WM 预测残差 (OPR/RPR) 自动检测 OOD，触发 online finetune | **可操作**: RPR 过滤不可靠的 imagination reward |

---

## 毕设方法在相关工作中的定位

### 与三大学派的差异

```
世界模型方法谱系:

【像素生成派】          【隐式动力学派】        【JEPA 预测派】
GAIA-1                 TD-MPC2                LeWM (SIGReg)
DriveDreamer           无 decoder              PLDM (VICReg)
Vista                  潜在空间规划             DINO-WM
UniSim                 MPPI/MPC               I-JEPA
│                      │                      │
│ 高保真, 但:          │ 高效, 但:             │ 理论保证好, 但:
│ - 无法闭环 RL        │ - 无法生成可视化       │ - 无 decoder 不可视化
│ - 推理慢 (秒/帧)     │ - 需要状态观测         │ - 未用于 RL 策略学习
│ - 计算开销巨大       │ - 未在驾驶验证         │ - 驾驶场景未验证
└──────────────────────┴───────────────────────┘
           ↓                    ↓
      ┌──────────────────────────────────┐
      │      本文: SIGReg-Dreamer         │
      │                                  │
      │  DreamerV3 架构 (RSSM + decoder)  │
      │  + SIGReg 正则化 (代替 KL)        │
      │  → 闭环 RL 训练 ✓                │
      │  → 可视化 decoder ✓               │
      │  → 理论反坍塌保证 ✓               │
      └──────────────────────────────────┘
```

### 核心创新点

1. **首次将 SIGReg 引入驾驶世界模型**: 前人已证明 SIGReg 在 JEPA 架构中优于 VICReg（LeWM），但尚未在 RSSM/RL 世界模型中验证
2. **BEV 语义图 + RSSM + SIGReg**: 三者的组合是全新的
3. **闭环评估**: 与 OccWorld/DriveDreamer 等仅开环评估不同，本文在 MetaDrive 中闭环测试

---

## 关键消融对比矩阵

| 对比线 | 本文方法 | 对比方法 | 预期结论 |
|--------|----------|----------|----------|
| 正则化方式 | **SIGReg** (1 超参数) | KL divergence (DreamerV3) | SIGReg 更稳定, 超参数更鲁棒 |
| 正则化方式 | **SIGReg** (1 超参数) | VICReg (PLDM, 3 超参数) | SIGReg 更好调参, 至少匹敌 VICReg |
| 世界模型架构 | **RSSM + decoder** | 隐式 WM (TD-MPC2 式) | 解码器带来可视化, 性能不低于隐式 |
| 策略学习 | **想象中训练 actor-critic** | MPPI/CEM 在线规划 (TD-MPC2) | 想象训练推理更快, 精度相当 |

---

## 待读论文（与毕设高度相关）

以下论文尚未详细阅读，但对毕设有参考价值：

1. **VICReg** (Bardes et al., ICLR 2022): 原始 VICReg 论文 —— 理解其与 SIGReg 的差异需要读原论文
2. **MuZero** (Schrittwieser et al., Nature 2020): 搜索 + 学习范式 —— 与 Dreamer 是两条路线
3. **DreamerV4** (if released): 监控 Hafner 最新工作
4. **DayDreamer** (Wu et al., 2023): Dreamer 在真实机器人上的部署经验
5. **HarmonyDream** (2024): DreamerV3 的改进 —— 动态损失平衡
6. **exiD Dataset** (Bock et al., 2023): 我们使用的数据集原文 —— 需要读原文以准确引用

---

## 论文关键决策记录

### 为什么用 RSSM 而不是 JEPA 架构？

- JEPA (LeWM, PLDM) 优势在表示学习，但无 decoder 无法可视化世界模型的预测
- RSSM 的 decoder 让我们可以**可视化 rollout** —— 对论文的实验分析很重要
- RSSM 已在闭环 RL 中验证（Dreamer 系列），JEPA 尚未被用于 RL 策略训练
- **折中方案**：RSSM 架构 + JEPA 的正则化 (SIGReg) = 取其精华

### 为什么用 BEV 语义图而不是 raw pixels？

- Raw pixels 建模困难（Dreamer 在 complex visual scenes 不如 state-based）
- BEV 语义图过滤了无关纹理，聚焦于驾驶相关的结构信息
- 在自动驾驶中，道路拓扑 + 车辆位置是真正重要的信息
- 1024 个离散类别 vs 几百万像素值 —— 学习难度大幅降低

### 为什么不用大规模视频生成世界模型？

- 训练成本: GAIA-1 需 64×A100 × 15 天，我们只有 1-2×A800
- 闭环问题: 视频生成模型**不是**交互式模拟器 —— 无法接收 RL agent 的探索动作并返回 reward
- 推理速度: 扩散模型数秒/帧，无法满足 ≥10Hz 的闭环控制
- **根本性矛盾**: 视频生成模型追求"视觉保真度"，RL 世界模型追求"动态预测准确度 + 可微性"

---

*综述创建时间: 2026-04-28*
