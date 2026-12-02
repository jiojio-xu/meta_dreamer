---
title: "PLDM: Planning with Latent Dynamics Models — JEPA + VICReg 世界模型规划"
method_name: "PLDM"
authors: [Vlad Sobal, Mark Z. Zang, Wancong Zhang, Yann LeCun, Emmanuel Abbe, Alessandro Rinaldo]
year: 2025
venue: "ICML 2025 (Best Paper)"
tags: [world-model, jepa, vicreg, offline-rl, zero-shot-planning, mppi]
image_source: none
arxiv_html: https://arxiv.org/abs/2502.14819
created: 2026-04-28
---

# 论文笔记：PLDM: Planning with Latent Dynamics Models

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Meta FAIR, NYU, CMU |
| 日期 | Feb 2025, ICML 2025 Best Paper |
| 对比基线 | I-JEPA, DreamerV3, TD-MPC2 |
| 链接 | [arXiv](https://arxiv.org/abs/2502.14819) |

---

## 一句话总结

> PLDM 使用 JEPA + VICReg 在 reward-free 离线数据上训练潜在动力学模型，通过 MPPI 在潜在空间规划实现零样本目标导航，系统性地验证了 model-based 相比 model-free 的数据效率优势。

---

## 核心贡献

1. **JEPA + VICReg 世界模型**: 第一次将 VICReg 正则化（方差-协方差-不变性）用于训练潜在动力学模型，防止表示坍塌
2. **Reward-free 离线训练**: 仅使用 state-action 轨迹（无 reward label），世界模型在潜在空间学习环境动力学
3. **零样本目标导航**: MPPI 在潜在空间规划，将到达目标的成本定义为潜在特征的距离
4. **系统性消融**: 严谨比较了 different data quality / quantity 下 model-based vs model-free 的性能

---

## 方法详解

### 整体架构

```
┌──────────────────────────────────────────────┐
│                 PLDM                          │
│                                               │
│  训练:                                        │
│  ┌──────────────────────────────┐             │
│  │ JEPA 架构:                    │             │
│  │ s_t → Encoder → z_t          │             │
│  │ s_{t+1} → Target Encoder → z_{t+1}        │
│  │                               │             │
│  │ Predictor: ẑ_{t+1} = P(z_t, a_t)          │             │
│  │                               │             │
│  │ VICReg 正则化:                │             │
│  │  - Variance: var(z) ≥ v_min   │             │
│  │  - Invariance: ‖ẑ_{t+1} - z_{t+1}‖²       │             │
│  │  - Covariance: cov(z) → 0     │             │
│  └──────────────────────────────┘             │
│                                               │
│  推理:                                        │
│  ┌──────────────────────────────┐             │
│  │ MPPI 规划:                   │             │
│  │ cost = ‖ẑ_{pred} - z_goal‖²  │             │
│  │ 采样动作序列 → 潜在空间 rollout → 评估     │
│  │ → 加权平均最优动作           │             │
│  └──────────────────────────────┘             │
└──────────────────────────────────────────────┘
```

### VICReg 三重正则化

这是本文方法论的核心：

| 正则化项 | 公式 | 作用 |
|----------|------|------|
| **Variance** | $v(z) = \frac{1}{d}\sum_j \max(0, \gamma - \sqrt{\text{Var}(z_j) + \epsilon})$ | 防止所有样本映射到同一点（坍塌） |
| **Invariance** | $s(z, z') = \|z - z'\|^2$ | 约束预测的特征接近目标特征 |
| **Covariance** | $c(z) = \frac{1}{d}\sum_{i\neq j} \text{Cov}(z)_{ij}^2$ | 去相关不同维度，最大化信息量 |

总损失：$\mathcal{L} = \lambda s(z, z') + \mu [v(z) + v(z')] + \nu [c(z) + c(z')]$

### 与 LeWM/SIGReg 的关系

| 维度 | VICReg (PLDM) | SIGReg (LeWM) |
|------|:---:|:---:|
| 正则化项数 | 3 (var + inv + cov) | 2 (inv + SIGReg) |
| 坍塌防止机制 | 显式方差最小化 + 协方差去相关 | Epps-Pulley 正态性检验 |
| 理论保证 | 经验性 | 基于 Cramér-Wold 定理 |
| 超参数数量 | 3 (λ, μ, ν) | 1 (λ) |
| 训练稳定性 | 需要调参 | 更鲁棒（方差仅为 PLDM 的 1/12） |

---

## 实验

### 核心结果

PLDM 在多种数据质量和数量条件下系统性地对比了 model-free vs model-based：

| 数据分析 | Model-free RL | PLDM (Model-based) |
|---------|:---:|:---:|
| 高质量专家数据 | 接近 SOTA | 媲美，零样本 |
| 随机数据 | 完全失败 | 可规划（轨迹拼接能力） |
| 专家+随机混合 | 中等 | 良好 |
| 小数据量 | 过拟合 | 数据高效 |
| 新环境布局 | 需要重新训练 | 零样本泛化 |

---

## 批判性思考

### 优点
1. ICML 2025 Best Paper，理论和实验都很扎实
2. JEPA + VICReg 的组合是防止表示坍塌的有效方案
3. 系统性的 model-based vs model-free 对比，结论有说服力
4. 轨迹拼接 (trajectory stitching) 是 model-based 方法的独特优势

### 局限性
1. 仅在 state-based 环境中验证（如 Point Maze, Ant Maze），未扩展到像素观测
2. 需要目标状态作为输入，不适合 reward-maximization 类任务
3. MPPI 规划在推理时较慢
4. 3 项正则化超参数比 SIGReg 的 1 项更难调

### 对本文毕设的启示
1. PLDM 的 VICReg 正则化是我们 SIGReg 的正交对比方法
2. 3 项超参数 vs 1 项超参数是重要的实验对比点（在我们的消融中 SIGReg vs VICReg）
3. 轨迹拼接能力在 highway merge 场景中可能很重要（拼接匝道+主路轨迹）

### 可复现性评估
- [x] 代码开源
- [x] 训练细节完整
- [x] 数据集可获取
- [ ] 预训练模型

---

## 关联笔记

### 与本文毕设关系
- **VICReg vs SIGReg**: 两种世界模型正则化方法，是我们的核心消融对比（thesis plan 4.4 节）
- **JEPA 范式**: PLDM 和 LeWM 都基于 JEPA 架构，我们不使用 JEPA（使用 RSSM + decoder）
- **规划 vs 想象训练**: PLDM 的 MPPI 规划类似于 TD-MPC2，与我们 Actor-Critic 想象训练形成对比

### 对比
- [[LeWorldModel]]: SIGReg 正则化（1 项超参数）vs VICReg（3 项超参数）
- [[DreamerV3]]: KL 散度正则化 + 想象训练
- [[DINO-WM]]: 冻结编码器 + CEM 规划

---

## 速查卡片

> [!summary] PLDM
> - **核心**: JEPA + VICReg 三重正则化 + 潜在空间 MPPI 零样本规划
> - **方法**: Encoder → VICReg 防止坍塌 → Predictor → MPPI 规划
> - **结果**: ICML 2025 Best Paper, 系统性验证 model-based 优势
> - **与本文关系**: VICReg vs SIGReg 是核心消融对比（thesis plan 4.4 节）

---

*笔记创建时间: 2026-04-28*
