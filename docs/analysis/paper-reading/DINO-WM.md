---
title: "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning"
method_name: "DINO-WM"
authors: [Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto]
year: 2025
venue: "ICML 2025"
tags: [world-model, zero-shot-planning, pre-trained-features, dinov2, mpc, jepa]
image_source: none
arxiv_html: https://arxiv.org/abs/2411.04983
created: 2026-04-28
---

# 论文笔记：DINO-WM: World Models on Pre-trained Visual Features

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | NYU, Meta FAIR |
| 日期 | Nov 2024, ICML 2025 |
| 项目主页 | https://dino-wm.github.io |
| 对比基线 | DreamerV3, TD-MPC2, I-JEPA |
| 链接 | [arXiv](https://arxiv.org/abs/2411.04983) |

---

## 一句话总结

> DINO-WM 冻结 DINOv2 提取的 patch 特征作为表示空间，用 ViT 预测未来特征（不重建像素），通过 CEM-MPC 在潜在空间实现零样本任务规划。

---

## 核心贡献

1. **冻结预训练视觉特征**: 使用 DINOv2 的 spatial patch features 作为世界模型的表示空间，训练时不更新编码器
2. **无重建世界模型**: ViT 在特征空间直接预测未来，无需 decoder 生成像素 —— 解决了 Dreamer 系世界模型在复杂视觉场景下重建质量差的问题
3. **零样本规划**: CEM (Cross-Entropy Method) + MPC 在潜在空间中优化动作序列，无需奖励模型、无需专家演示、无需任务特定训练
4. **任务无关泛化**: 同模型可泛化到训练中未见过的任务目标、环境布局、物体配置

---

## 问题背景

### 要解决的问题
传统世界模型（Dreamer, TD-MPC2）在复杂视觉场景中面临：
- 像素重建质量差（高维信号建模困难）
- 需要大量任务特定交互数据
- 无法零样本泛化到新任务

### 核心洞察
DINOv2 预训练特征已经编码了丰富的语义和几何信息（不需要像素重建），直接在其中做世界模型是更高效的方案。

### 本文的动机
将世界模型从"重建像素"中解放出来，聚焦于"在好的表示空间中预测动态"，实现数据高效、任务无关的世界模型。

---

## 方法详解

### 整体架构

```
┌──────────────────────────────────────────────────────┐
│                   DINO-WM                             │
│                                                       │
│  训练阶段 (离线):                                      │
│  ┌──────────────────────────────┐                     │
│  │ 图像 o_t                     │                     │
│  │   → DINOv2 (冻结)            │  patch features     │
│  │   → z_t = {p_1, ..., p_N}    │  p_i ∈ R^D         │
│  │   → ViT 预测 z_{t+1}         │  自回归预测         │
│  │                              │                     │
│  │  L = MSE(z_{t+1}, ẑ_{t+1})   │  仅在特征空间训练  │
│  └──────────────────────────────┘                     │
│                                                       │
│  推理阶段 (测试时):                                    │
│  ┌──────────────────────────────┐                     │
│  │ 目标图像 o_goal              │                     │
│  │ 初始图像 o_0                 │                     │
│  │   ↓                         │                     │
│  │  CEM 采样动作序列 {a_0, ...}  │                     │
│  │   → 世界模型 rollout 预测特征 │                     │
│  │   → 计算与目标的特征距离      │                     │
│  │   → 迭代优化动作序列          │                     │
│  │   → 执行第一个动作            │                     │
│  └──────────────────────────────┘                     │
└──────────────────────────────────────────────────────┘
```

### 核心模块

#### 模块1: 表示空间（DINOv2, 冻结）

- 使用 ViT-B/14 DINOv2 提取 spatial patch features
- **不更新编码器**：保留了预训练特征的泛化性，避免了 fine-tune 时的坍塌风险
- 每张图像 → N 个 D 维 patch 特征向量
- DINOv2 特征自带语义一致性（同语义区域特征相似），这是零样本泛化的关键

#### 模块2: 动力学模型（ViT 预测）

- 输入：动作 + 当前 DINOv2 patch 特征
- ViT 自回归预测下一帧的 patch 特征
- 训练目标：$\mathcal{L} = \|z_{t+1} - \hat{z}_{t+1}\|^2$
- 动作也嵌入为 patch tokens，与特征 token 混合通过 self-attention

#### 模块3: 规划器（CEM + MPC）

- 在潜在空间中定义目标：$\text{cost} = -\|z_{\text{pred}} - z_{\text{goal}}\|^2$
- CEM 迭代优化：采样 → rollout → 评估 → 重采样
- 输出动作序列的第一个动作给环境执行
- 零样本：无需训练 reward model，用特征距离直接作为目标成本

---

## 关键公式

### 特征预测损失

$$
\mathcal{L}_{\text{WM}} = \sum_{t=1}^{T} \| \hat{z}_{t+1} - z_{t+1} \|^2, \quad z_t = \text{DINOv2}(o_t)
$$

### CEM 规划目标

$$
a^* = \arg\min_{a_{0:H}} \| \text{WM}(z_0, a_{0:H}) - z_{\text{goal}} \|^2
$$

---

## 实验

### 评估环境

| Environment | 任务类型 | 指标 |
|-------------|----------|------|
| Point Maze | 2D 导航 | Goal success rate |
| Push-T | Block pushing | Success rate |
| Wall | 避障规划 | Success rate |
| Rope Manipulation | 绳索操作 | Success rate |
| Granular Manipulation | 颗粒物操作 | Success rate |
| **共 6 个环境套件** | | |

### 核心结果

| 指标 | 先前 SOTA | DINO-WM | 提升 |
|------|:---:|:---:|:---:|
| LPIPS (预测质量) | - | - | **↑ 56%** |
| 最困难任务成功率 | ~40% | ~85% | **↑ 45%** |
| 新环境泛化 | 接近 0 | 显著 | 质的提升 |

### 关键发现

1. **无奖励模型可行**：CEM 用特征距离作目标即可有效规划
2. **DINOv2 是关键**：换成 MAE 或监督预训练特征后性能大幅下降
3. **冻结编码器更好**：finetune 编码器会导致坍塌，失去零样本能力
4. **泛化到新环境**：新迷宫布局、新物体形状上仍有效

---

## 批判性思考

### 优点
1. 概念简洁优美：冻结的好表示 + 简单 ViT 预测 + CEM 规划 = 零样本世界模型
2. 不需要像素重建、不需要 reward model、不需要任务特定数据
3. DINOv2 自监督特征的语义一致性是零样本泛化的理论基础
4. 训练效率高：不需要 RL 交互，纯离线数据训练

### 局限性
1. 仅在与训练数据分布接近的环境中有效（分布外会退化）
2. DINOv2 在驾驶场景中的 patch 特征质量待验证（主要在桌面机器人上测试）
3. CEM 规划在高维动作空间中效率低
4. 需要提供 goal image 作为目标，不适合 reward-based 任务
5. 无长期规划能力（horizon 有限）
6. **无法闭环在线学习**：训练后世界模型固定，不能随着新交互优化

### 对本文毕设的启示
1. DINO-WM 的"冻结编码器 + 特征空间预测" 思路与我们的 BEV 语义图编码器有共通点
2. CEM 规划 vs 想象训练是一个有意义的对比维度
3. 核心区别：DINO-WM 纯零样本 + 无 reward model，我们需要 reward + RL 学习最优策略
4. 启示：可以考虑用 DINOv2 特征增强我们的 encoder

### 可复现性评估
- [x] 代码开源 (https://dino-wm.github.io)
- [x] 训练细节完整
- [x] 数据集可获取
- [ ] 预训练模型

---

## 关联笔记

### 与本文毕设关系
- **表示学习**: DINO-WM 冻结预训练特征 vs 我们从零训练 CNN encoder + SIGReg
- **规划 vs 学习**: DINO-WM 零样本 CEM 规划 vs 我们的 Actor-Critic 想象训练
- **共同点**: 都在潜在空间中做世界模型预测，避免像素重建

### 对比
- [[DreamerV3]]: 从零训练 encoder + KL 正则化 + 想象训练
- [[TD-MPC2]]: 隐式世界模型 + MPPI 规划
- [[LeWorldModel/LeJEPA]]: SIGReg 正则化 + JEPA 预测

---

## 速查卡片

> [!summary] DINO-WM
> - **核心**: 冻结 DINOv2 特征 + ViT 动力学预测 + CEM 零样本规划
> - **方法**: 预训练视觉表示 → 特征空间 ViT 预测（不重建像素）→ CEM-MPC
> - **结果**: LPIPS ↑56%, 困难任务成功率 ↑45%, 任务无关泛化
> - **局限**: 需要 goal image, 无闭环学习, 驾驶场景未验证
> - **与本文关系**: 互补性的世界模型范式，无奖励 vs 有奖励，零样本规划 vs RL 学习

---

*笔记创建时间: 2026-04-28*
