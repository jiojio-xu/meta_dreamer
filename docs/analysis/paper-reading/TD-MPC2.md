---
title: "TD-MPC2: Scalable, Robust World Models for Continuous Control"
method_name: "TD-MPC2"
authors: [Nicklas Hansen, Hao Su, Xiaolong Wang]
year: 2024
venue: "ICLR 2024 (Spotlight)"
tags: [world-model, model-based-rl, continuous-control, latent-dynamics, mpc, planning]
image_source: none
arxiv_html: https://arxiv.org/abs/2310.16828
created: 2026-04-28
---

# 论文笔记：TD-MPC2: Scalable, Robust World Models for Continuous Control

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | UC San Diego |
| 日期 | Oct 2023, ICLR 2024 Spotlight |
| 项目主页 | https://tdmpc2.com |
| 代码 | https://github.com/nicklashansen/tdmpc2 |
| 对比基线 | [[DreamerV3]], TD-MPC, SAC, PPO |
| 链接 | [arXiv](https://arxiv.org/abs/2310.16828) |

---

## 一句话总结

> TD-MPC2 在隐式世界模型的潜在空间中执行 MPC 规划，单一 317M 参数 agent 在 104 个连续控制任务上达到 SOTA，架构可扩展至 300× 参数且性能持续提升。

---

## 核心贡献

1. **架构可扩展性**: 世界模型参数从 1M 扩展到 317M（300×），性能随模型规模单调提升（与以往 scaling hurts performance 相反）
2. **算法鲁棒性**: 单一超参数集合在 104 个任务、4 个领域（DMControl, Meta-World, ManiSkill2, MyoSuite）上无需调整即达到 SOTA
3. **大规模多任务 Agent**: 单一 317M agent 在 80 个任务上联合训练，覆盖不同 embodiments 和 action spaces（最高 39 维）
4. **隐式世界模型 + MPC**: 无解码器的隐式世界模型，在潜在空间中通过 MPPI 进行局部轨迹优化

---

## 问题背景

### 要解决的问题
Model-based RL 长期以来不如 model-free RL 的原因：
- 世界模型难以扩展（更多参数 ≠ 更好性能）
- 每个任务需要单独调参
- 在多任务/多 embodiments 上缺乏验证

### 现有方法的局限
- **DreamerV3**: 基于重建的世界模型，需要 decoder，计算开销大；在连续控制上不如 TD-MPC2
- **TD-MPC**: 前作，768K 参数，在单任务上有效但不可扩展
- **Model-free RL (PPO/SAC)**: 样本效率低，无法跨任务泛化

### 本文的动机
证明 model-based RL 可以像 LLM 一样受益于 scaling —— 更大的世界模型 + 更多数据 → 更好的性能。

---

## 方法详解

### 核心架构

TD-MPC2 由三个核心组件构成，均在其隐式世界模型的**潜在空间**中运行：

```
┌──────────────────────────────────────────────┐
│                 TD-MPC2                       │
│                                               │
│  输入: state s_t (或 image obs)               │
│       ↓                                       │
│  ┌───────────────────────────┐                │
│  │  Encoder h_t = E_θ(s_t)   │ → 潜在表征 z_t │
│  └───────────────────────────┘                │
│       ↓                                       │
│  ┌───────────────────────────┐                │
│  │  World Model              │                │
│  │  z_{t+1} = d_θ(z_t, a_t)  │ 隐式动力学     │
│  │  r_t = R_θ(z_t, a_t)      │ 奖励预测       │
│  │  q_t = Q_θ(z_t, a_t)      │ Q值预测        │
│  └───────────────────────────┘                │
│       ↓                                       │
│  ┌───────────────────────────┐                │
│  │  Planner (MPPI)           │                │
│  │  在潜在空间中采样动作序列   │                │
│  │  用世界模型 rollout 评估   │                │
│  │  选 Q 值最高的轨迹         │                │
│  └───────────────────────────┘                │
└──────────────────────────────────────────────┘
```

### 与 DreamerV3 的核心区别

| 维度 | DreamerV3 | TD-MPC2 |
|------|-----------|---------|
| 世界模型类型 | RSSM (显式重建, 有decoder) | 隐式 (无decoder) |
| 策略学习 | Actor-Critic 在想象中训练 | MPPI 在线规划 |
| 潜在状态 | 离散 (categorical) | 连续 |
| 正则化 | KL 散度 | 无显式正则化 (隐式防止坍塌) |
| 推理方式 | Actor 直接输出动作 | 每次决策都做规划 |
| 闭环能力 | ✓ (在仿真中闭环) | ✓ (在线规划) |

### 关键设计

1. **隐式世界模型**：不重建观测，直接预测下一潜在状态 + 奖励 + Q 值
2. **MPPI (Model Predictive Path Integral)**：在潜在空间中采样轨迹，用 Q 值选择最优动作序列
3. **架构缩放**：Encoder 的宽度/深度、MLP 层数可等比缩放（使用固定的 aspect ratio）
4. **多任务训练**：使用 trajectory-level 的 one-hot task embedding
5. **无 KL 正则化**：隐式世界模型通过 Q 值引导学习，不需要 Dreamer 式的 KL 约束防止坍塌

---

## 实验

### 数据集

| 领域 | 任务数 | 特点 |
|------|:------:|------|
| DMControl | 28 | 复杂运动控制 (Dog, Humanoid), 高维状态/动作 |
| Meta-World | 50 | 多样机器人操作，稀疏奖励 |
| ManiSkill2 | 20 | 多物体操作，含 "Pick YCB" 困难子集 |
| MyoSuite | 6 | 生理精确的肌肉骨骼运动控制 |

### 核心结果

| Benchmark | TD-MPC2 (317M) | DreamerV3 | SAC | PPO |
|-----------|:---:|:---:|:---:|:---:|
| DMControl (28 tasks) | **SOTA** | ~70% | ~40% | ~50% |
| Meta-World (50 tasks) | **SOTA** | ~60% | ~30% | ~35% |
| ManiSkill2 (20 tasks) | **SOTA** | - | ~25% | ~35% |
| MyoSuite (6 tasks) | **SOTA** | - | - | ~30% |
| **80-task joint** | **SOTA** | N/A | N/A | N/A |

### Scaling 实验

- 317M 模型在 80 个任务上的 aggregate score 是 1M 模型的 **~2×**
- 性能随参数量单调递增，未观察到性能饱和
- 更大的模型在新任务上 fine-tune 更快（sample efficiency 更高）

### 实现细节

- 硬件：TPU v3 (单任务), TPU v4 (多任务)
- 单任务训练：~1M steps, 约 12-24h
- 多任务 317M：~10B steps, 约 30 天 (TPU v4 pod)

---

## 关键公式

### 目标函数

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \underbrace{\|z' - d_\theta(z, a)\|_2^2}_{\text{潜在动力学}} + \underbrace{(r - R_\theta(z, a))^2}_{\text{奖励预测}} + \underbrace{\|q - Q_\theta(z, a)\|_2^2}_{\text{TD-learning}} \right]
$$

其中 $z = E_\theta(s), z' = E_\theta(s')$ 是编码的潜在状态。

### MPPI 规划

$$
a_t^* = \frac{\sum_{i=1}^{N} \exp(\tau \cdot G^{(i)}) \cdot a_t^{(i)}}{\sum_{i=1}^{N} \exp(\tau \cdot G^{(i)})}
$$

- $N$: 采样轨迹数
- $G^{(i)} = \sum_{t} \gamma^t Q(z_t^{(i)}, a_t^{(i)})$: 轨迹累积 Q 值
- $\tau$: 温度参数控制 exploration/exploitation

---

## 批判性思考

### 优点
1. 证明了 model-based RL 可以像 LLM 一样 scaling，这是概念性的重要进展
2. 单一超参数跨 104 个任务，展现了工业级的鲁棒性
3. 隐式世界模型比 DreamerV3 更高效（无需 decoder 和 KL 正则化）
4. 开源 300+ checkpoint + 数据集，可复现性强
5. MPPI 规划天然支持 safety constraints（可通过 cost 函数加入）

### 局限性
1. 需要状态观测（或低维特征），未验证端到端像素观测
2. MPPI 在线规划比直接 actor 推理慢，不适合高频控制（>50Hz）
3. 训练计算量极大（多任务 317M 需要 10B steps）
4. 未在自动驾驶场景验证，运动控制 vs 驾驶决策有 gap
5. 隐式世界模型无法生成未来视频/图像，缺乏可解释性

### 对本文毕设的启示
1. TD-MPC2 是重要的 model-based 基线，与 DreamerV3 形成互补对比
2. 隐式世界模型的无 decoder 设计值得借鉴，但 BEV 语义图的可解释性也很重要
3. MPPI 规划 vs Actor-Critic 想象训练的对比是好的实验设计
4. 隐式世界模型在 high-dim observation 上的局限性是我们工作的定位点

### 可复现性评估
- [x] 代码开源
- [x] 预训练模型 (300+ checkpoints)
- [x] 训练细节完整
- [x] 数据集公开

---

## 关联笔记

### 与本文毕设关系
- **DreamerV3**: 核心架构基础，本文用 SIGReg 替换 KL 正则化
- **TD-MPC2**: 核心对比基线 —— model-based SOTA，代表了与 Dreamer 不同的技术路线
- 对比维度：隐式 vs 显式世界模型，规划 vs 想象训练，无正则化 vs SIGReg

### 对比
- [[DreamerV3]]: 显式世界模型 + Actor-Critic 想象训练
- [[LeWorldModel]]: SIGReg 正则化的 JEPA 世界模型
- [[DINO-WM]]: 冻结预训练特征 + 潜在空间规划

---

## 速查卡片

> [!summary] TD-MPC2
> - **核心**: 隐式世界模型 + 潜在空间 MPPI 规划，scalable model-based RL
> - **方法**: Encoder → 隐式动力学 + Q 值预测 → MPPI 在线规划
> - **结果**: 317M 模型在 104 任务上 SOTA，性能随参数单调提升
> - **数据**: DMControl + Meta-World + ManiSkill2 + MyoSuite, 80 任务联合训练
> - **与本文关系**: 核心对比基线 —— 隐式vs显式世界模型，规划vs想象训练

---

*笔记创建时间: 2026-04-28*
