---
title: "DreamerV3: Mastering Diverse Domains through World Models"
method_name: "DreamerV3"
authors: [Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap]
year: 2023
venue: "arXiv Preprint (DeepMind / Toronto)"
tags: [world-model, reinforcement-learning, model-based-RL, RSSM, latent-dynamics, scaling, Dreamer-series]
image_source: online
arxiv_html: https://ar5iv.labs.arxiv.org/html/2301.04104
created: 2026-04-28
---

# 论文笔记：DreamerV3: Mastering Diverse Domains through World Models

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | DeepMind, University of Toronto |
| 日期 | Jan 2023 |
| 项目主页 | https://danijar.com/dreamerv3 |
| 对比基线 | [[DreamerV2]], [[Rainbow]], [[IQN]], [[IMPALA]], [[DrQ-v2]] |
| 链接 | [arXiv](https://arxiv.org/abs/2301.04104) / [Code](https://github.com/NM512/dreamerv3) |

---

## 一句话总结

> DreamerV3 是首个固定超参数跨多领域（连续/离散、视觉/本体感觉、2D/3D）的通用 RL 算法，首个在 Minecraft 从零收集钻石的算法。

---

## 核心贡献

1. **通用性**: 固定超参数跨 7 个 benchmark（150+ 任务）超越专用算法
2. **Symlog 预测**: 简单有效的信号幅度压缩方法，替代奖励归一化
3. **Scaling Law**: 模型规模从 8M 到 200M 参数，性能和样本效率单调提升
4. **Minecraft 钻石**: 首个从稀疏奖励零基础学会收集钻石的算法

---

## Dreamer 系列演进

### DreamerV1 (ICML 2020, arxiv 1912.01603)
- **核心**: 首个通过潜在想象学习长期行为的 agent
- **架构**: [[RSSM]] + 图像重建 + 重参数化梯度通过动力学回传
- **随机状态**: 对角高斯分布 + 重参数化梯度
- **Actor 训练**: 纯动力学回传（无 Reinforce）
- **KL 正则化**: Free nats（clip 至 3 nats）
- **结果**: 20 个 DMC 视觉控制任务超越 D4PG 和 PlaNet

### DreamerV2 (ICLR 2021, arxiv 2010.02193)
- **核心**: 首个在 Atari 达到人类水平的世界模型 agent
- **关键改进**: 离散类别潜在变量替代高斯变量；KL Balancing；Reinforce 梯度用于离散动作
- **随机状态**: 32 个类别变量 × 32 类 = 1024 维稀疏表示
- **KL 正则化**: KL Balancing ($\alpha=0.8$ for prior, $1-\alpha$ for posterior)
- **结果**: Atari 55 游戏 Gamer Median 2.15（首个基于世界模型达到人类水平）

### DreamerV3 (2023, arxiv 2301.04104)
- **核心**: 固定超参数的通用世界模型 RL 算法
- **关键改进**: Symlog 预测；Two-hot 离散回归 Critic；百分位回报归一化；Unimix 分类变量
- **结果**: 7 个 benchmark SOTA + Minecraft 钻石

---

## 方法详解 (DreamerV3)

### 模型架构

DreamerV3 采用 **3 网络解耦** 架构：
- **输入**: 视觉/本体感觉观测 $x_t$ + 动作 $a_t$
- **World Model (RSSM)**: 编码器 + 序列模型 (GRU) + 动力学预测器 + 奖励/继续预测器 + 解码器
- **Critic**: Two-hot 离散回归值网络
- **Actor**: 策略网络
- **模型规模**: 8M ~ 200M 参数 (5 档)

### 核心模块

#### 模块1: Symlog 预测

$$
\operatorname{symlog}(x) \doteq \operatorname{sign}(x) \ln(|x| + 1), \quad \operatorname{symexp}(x) \doteq \operatorname{sign}(x)(\exp(|x|) - 1)
$$

**含义**: 双对称对数变换，压缩大值保留小值，替代非平稳的奖励归一化

#### 模块2: World Model (RSSM)

$$
\begin{cases}
\text{Sequence model:} & h_t = f_\phi(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{Encoder:} & z_t \sim q_\phi(z_t | h_t, x_t) \\
\text{Dynamics predictor:} & \hat{z}_t \sim p_\phi(\hat{z}_t | h_t) \\
\text{Reward predictor:} & \hat{r}_t \sim p_\phi(\hat{r}_t | h_t, z_t) \\
\text{Continue predictor:} & \hat{c}_t \sim p_\phi(\hat{c}_t | h_t, z_t) \\
\text{Decoder:} & \hat{x}_t \sim p_\phi(\hat{x}_t | h_t, z_t)
\end{cases}
$$

**训练损失**:

$$
\mathcal{L}(\phi) \doteq \mathbb{E}_{q_\phi}\Big[\sum_{t=1}^{T}(\beta_{\text{pred}} \mathcal{L}_{\text{pred}} + \beta_{\text{dyn}} \mathcal{L}_{\text{dyn}} + \beta_{\text{rep}} \mathcal{L}_{\text{rep}})\Big]
$$

其中 $\beta_{\text{pred}}=1, \beta_{\text{dyn}}=0.5, \beta_{\text{rep}}=0.1$。动力学和表征损失使用 Free bits (1 nat) + KL Balancing:

$$
\mathcal{L}_{\text{dyn}} \doteq \max(1, \operatorname{KL}[\operatorname{sg}(q_\phi(z_t|h_t,x_t)) \| p_\phi(z_t|h_t)])
$$

$$
\mathcal{L}_{\text{rep}} \doteq \max(1, \operatorname{KL}[q_\phi(z_t|h_t,x_t) \| \operatorname{sg}(p_\phi(z_t|h_t))])
$$

#### 模块3: Two-hot 离散回归 Critic

- 将 symlog 变换后的回报离散化为 $K=255$ 个等距桶 $B = [-20, ..., +20]$
- Critic 输出 softmax 分布，值估计为桶值的期望
- 训练目标：two-hot 编码的 soft label

#### 模块4: Actor 学习

$$
\mathcal{L}(\theta) \doteq \sum_{t=1}^{T} \mathbb{E}_{\pi_\theta, p_\phi}[\operatorname{sg}(R_t^\lambda) / \max(1, S)] - \eta \operatorname{H}[\pi_\theta(a_t | s_t)]
$$

- $S = \operatorname{Per}(R_t^\lambda, 95) - \operatorname{Per}(R_t^\lambda, 5)$: 百分位回报范围
- $\max(1, S)$: 只缩放大回报，不放大零回报附近噪声
- $\eta = 3 \times 10^{-4}$: 固定熵系数

---

## 关键图表

### Figure 1: Overview

![Figure 1](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x1.png)

![Figure 2](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x2.png)

**说明**: DreamerV3 在 7 个 benchmark 上用固定超参数超越专用算法，并首次从零学会 Minecraft 钻石。

### Figure 3: Training Process

![Figure 3a](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x3.png)

![Figure 3b](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x4.png)

**说明**: 训练流程。(a) 世界模型将感官输入编码为离散表征，序列模型预测未来；(b) Actor-Critic 从想象轨迹学习。

### Figure 4: Symlog Function

![Figure 4](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x5.png)

**说明**: symlog 函数 vs 对数 vs 恒等。对称压缩正负大值，原点附近近似恒等。

### Figure 5: Video Predictions

![Figure 5](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x6.png)

**说明**: DMLab 和 Control Suite 的多步视频预测（5 帧上下文，预测 45 步）。

### Figure 6: Scaling Properties

![Figure 6b](https://ar5iv.labs.arxiv.org/html/2301.04104/assets/x9.png)

**说明**: 模型规模从 8M 到 200M 参数，性能和样本效率单调提升。

---

## 实验

### 数据集与 Benchmark

| Benchmark | 任务数 | 环境步数 | 特点 |
|-----------|:---:|:---:|------|
| DMC Proprio | 18 | 500K | 低维输入连续控制 |
| DMC Vision | 20 | 1M | 图像输入连续控制 |
| Atari 100K | 26 | 400K | 极少数据 At- Atari |
| Atari 200M | 55 | 200M | 标准 Atari 基准 |
| BSuite | 23 | -- | 信用分配/记忆/泛化 |
| Crafter | 1 | 1M | 程序生成生存环境 |
| DMLab | 8 | 50M | 3D 空间推理 |
| Minecraft | 1 | 100M | 程序生成开放世界 |

### 关键结果

| Benchmark | DreamerV3 | 次优方法 | 提升 |
|-----------|:---:|:---:|------|
| DMC Proprio (Median) | 845.5 | D4PG 787.2 | +7.4% |
| DMC Vision (Median) | 808.5 | DrQ-v2 734.9 | +10.0% |
| Atari 200M (Gamer Median) | 302% | DreamerV2 219% | +38% |
| Crafter (Score) | 14.5% | LSTM-SPCNN 12.1% | +20% |
| DMLab (Norm. Mean) | 54.2% | IMPALA 51.3% | (200x fewer steps) |

### Minecraft 结果
- 40 个 seed 中 24 个至少收集到 1 颗钻石
- 首次收集钻石：29.3M 步
- 训练总计：17 GPU 天（vs VPT 720 GPU 天 + 人类数据）

### 消融实验

| 配置 | 影响 |
|------|------|
| No Free Bits | 简单环境过拟合 |
| No KL Balancing | 学习显著变慢 |
| No Symlog | 本体感觉输入学习变慢 |
| No Categorical Latents (V2) | Atari Gamer Median 从 1.64 降至 1.08 |
| No KL Balancing (V2) | 从 1.64 降至 0.84 |

### 超参数 (全部 Benchmark 统一)

| 名称 | 值 |
|------|------|
| Batch size | 16 |
| Batch length | 64 |
| Number of latents | 32 |
| Classes per latent | 32 |
| Imagination horizon | 15 |
| Discount $\gamma$ | 0.997 |
| $\lambda$-return | 0.95 |
| Actor entropy scale | $3 \times 10^{-4}$ |
| KL weights ($\beta_{\text{pred}}, \beta_{\text{dyn}}, \beta_{\text{rep}}$) | 1.0, 0.5, 0.1 |

---

## 批判性思考

### 优点
1. 真正的通用算法：固定超参数跨所有领域，无需调参
2. Scaling Law 清晰：更大模型直接带来更好性能
3. 代码完全开源，可复现
4. Minecraft 钻石是里程碑式结果

### 局限性
1. 训练时间仍较长（Minecraft 17 GPU 天）
2. 仅在 Minecraft 中偶尔收集钻石，非每次都成功
3. 使用 break speed multiplier 修改 Minecraft 环境
4. 未探索多任务迁移学习

### 可复现性评估
- [x] 代码开源 (https://github.com/NM512/dreamerv3)
- [x] 预训练模型
- [x] 训练细节完整
- [x] 数据集可获取 (公开 benchmark)

---

## 关联笔记

### 基于
- [[DreamerV2]]: 直接前身，引入离散潜在变量和 KL Balancing
- [[DreamerV1]]: 系列开山之作，提出潜在想象学习
- [[PlaNet]]: 最早的 RSSM 潜在动力学模型

### 对比
- [[MILE]]: 世界模型用于驾驶模仿学习（无奖励）
- [[TD-MPC2]]: 另一种通用 model-based RL 方法
- [[GAIA-1]]: 驾驶世界模型，生成式而非控制导向

### 方法相关
- [[RSSM]]: 循环状态空间模型，Dreamer 系列的核心
- [[变分推断]]: 世界模型训练的理论基础
- [[Model-Based RL]]: 基于模型的强化学习

---

## 速查卡片

> [!summary] Dreamer Series (V1/V2/V3)
> - **V1**: 首个潜在想象学习长期行为，RSSM + 高斯潜在 + 动力学回传，20 DMC 任务 SOTA
> - **V2**: 离散类别潜在 + KL Balancing + Reinforce，首个 Atari 人类水平世界模型
> - **V3**: Symlog 预测 + Two-hot Critic + 百分位归一化，固定超参跨 150+ 任务 SOTA + Minecraft 钻石
> - **核心演进**: V1 重参数化 $\to$ V2 离散化 + KL 平衡 $\to$ V3 信号归一化 + 分布式 Critic
> - **代码**: https://github.com/NM512/dreamerv3

---

*笔记创建时间: 2026-04-28*
