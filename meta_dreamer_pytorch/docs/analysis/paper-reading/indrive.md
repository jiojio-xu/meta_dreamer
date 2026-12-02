---
title: "InDRiVE: Reward-Free World-Model Pretraining for Autonomous Driving via Latent Disagreement"
method_name: "InDRiVE"
authors: [Feeza Khan Khanzada, Jaerock Kwon]
year: 2025
venue: arXiv
tags: [world-model, autonomous-driving, intrinsic-motivation, model-based-rl, carla, dreamerv3]
zotero_collection:
image_source: local
arxiv_html: https://arxiv.org/html/2512.18850v1
created: 2026-05-06
---

# 论文笔记：InDRiVE: Reward-Free World-Model Pretraining for Autonomous Driving via Latent Disagreement

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | University of Michigan-Dearborn |
| 日期 | December 2025 |
| 项目主页 | - |
| 对比基线 | [[DreamerV3]], [[ICM]], [[RND]] |
| 链接 | [arXiv](https://arxiv.org/abs/2512.18850) / [-](Code not released) |

---

## 一句话总结

> 用 [[DreamerV3]] 做 reward-free 预训练，利用 latent ensemble 的方差作为内在探索奖励，在 CARLA 上学到可迁移的驾驶世界模型，zero-shot 和 few-shot 都优于 ICM/RND 基线。

---

## 核心贡献

1. **Reward-free 驾驶预训练**: 在 CARLA 中使用 [[DreamerV3]] 世界模型骨干 + latent ensemble disagreement 作为唯一学习信号，不依赖任何任务奖励。
2. **严格的迁移评估协议**: (i) 冻结全部参数的 true zero-shot 部署; (ii) 只有 10k step 的 few-shot 微调，且保持 dynamics 模型冻结。
3. **受控的内在目标对比实验**: 在相同 backbone、replay buffer、interaction budget 下比较 disagreement vs. [[ICM]] vs. [[RND]]，量化了跨城镇泛化差距和下游安全行为。

---

## 问题背景

### 要解决的问题
[[自动驾驶]] 中的 [[Model-Based RL|MBRL]] 通常依赖精心设计的任务奖励函数，这些奖励难以设计，且在小分布偏移下容易失效。如何让智能体在不依赖任务奖励的情况下预训练出可迁移的驾驶世界模型？

### 现有方法的局限
- [[DreamerV3]] 等 world-model 方法虽然减少了交互需求，但仍需任务奖励全程指导
- [[ICM]] 和 [[RND]] 作为内在探索信号，在驾驶场景中主要用作辅助奖励而非唯一训练信号
- 之前的研究没有在 "冻结全部参数 + zero-shot 跨城镇/路线评估 + 受控 interaction budget" 的严格协议下比较不同内在探索方法

### 本文的动机
内在探索中的 ensemble disagreement 可以作为 epistemic uncertainty 的代理，引导智能体探索 under-explored 的驾驶场景。通过 reward-free 预训练 + 少量微调，可以实现可迁移的驾驶世界模型。

---

## 方法详解

### 模型架构

InDRiVE 采用 **DreamerV3 风格的 [[RSSM]]（Recurrent State-Space Model）** 架构：

- **输入**: 128x128 前视语义分割图像 $o_t$（3-channel RGB-coded mask，归一化到 [0,1]）
- **Backbone**: [[DreamerV3]] Recurrent State-Space Model
- **核心模块**: [[Ensemble Disagreement|Latent Ensemble Disagreement]] 用于内在探索奖励
- **动作空间**: 离散控制 $a_t \in \mathcal{A}_{steer} \times \mathcal{A}_{throttle}$，其中 $\mathcal{A}_{throttle} = \{0.0, 0.2, 0.3\}$，$\mathcal{A}_{steer} = \{-0.3, 0.0, 0.3\}$
- **控制频率**: 10 Hz
- **总参数量**: 未明确给出

### 核心模块

#### 模块1: DreamerV3 World Model

**具体实现**:
- 使用 [[RSSM]] 建模 latent dynamics: deterministic hidden state $h_t$ + stochastic latent state $s_t$（32 categorical variables x 32 classes = 1024 维）
- 特征向量 $u_t = [h_t; s_t]$
- 世界模型参数记为 $\phi_{wm}$（encoder, RSSM dynamics, decoder, continuation head）
- 外在奖励预测头参数 $\phi_r$ 仅在 Phase II 微调时训练

#### 模块2: Latent Ensemble Disagreement（内在探索）

**设计动机**: 通过 ensemble 预测方差量化 [[Epistemic Uncertainty|认知不确定性]]，方差高的状态 = under-explored = 应该探索

**具体实现**:
- 训练 K=8 个轻量级 predictor $\{w_k\}_{k=1}^K$，以 $(u_t, a_t)$ 为输入，预测下一个随机隐变量 $s_{t+1}$ 的分类分布
- 使用 cross-entropy 训练 predictors，梯度 stop 到 world model
- 内在奖励 = mean per-dimension ensemble variance

#### 模块3: ICM 基线实现

**具体实现**:
- 逆模型: 从 $(u_t, u_{t+1})$ 预测 $a_t$
- 前向模型: 从 $(u_t, a_t)$ 预测 $u_{t+1}$
- 内在奖励 = 归一化的前向预测误差

#### 模块4: RND 基线实现

**具体实现**:
- 固定随机 target network $f$ + 可训练 predictor network $p$
- 内在奖励 = 归一化的 prediction error $\|p(x_t) - f(x_t)\|_2^2$

### 两阶段训练协议

| 阶段 | 内容 | 更新参数 |
|------|------|---------|
| **Reward-free 预训练** (Phase I) | 仅用内在奖励探索 CARLA Town01，50万步 | 世界模型 $\phi_{wm}$ + ensemble predictors + exploration policy |
| **Zero-shot 迁移** | 冻结全部参数，在未见过的 Town02 和路线上评估 | 无（全部冻结） |
| **Few-shot 微调** (Phase II) | 1万步外在奖励微调，下游任务（车道保持 + 碰撞避免） | 仅任务 policy/value + 外在奖励头 $\phi_r$（世界模型冻结） |

---

## 关键公式

### 公式1: World Model 预训练损失

$$
\mathcal{L}^{\text{pre}}_{\text{model}}(\phi_{wm}) = \mathbb{E}_{q_{\phi_{wm}}} \left[ -\ln p_{\phi_{wm}}(o_t | h_t, s_t) \right] + \beta_{\text{KL}} \mathbb{E}_{q_{\phi_{wm}}} \left[ D_{\text{KL}} \left( q_{\phi_{wm}}(s_t | h_t, e_t) \| p_{\phi_{wm}}(s_t | h_t) \right) \right] + \lambda_c \mathbb{E}_{q_{\phi_{wm}}} \left[ -\ln p_{\phi_{wm}}(c_t | s_t, h_t) \right]
$$

**含义**: [[ELBO|变分下界]] 目标函数，包含 reconstruction loss、KL 正则项（free-bits）和 continuation prediction loss。

**符号说明**:
- $o_t$: 观测（语义分割图像）
- $h_t$: 确定性隐藏状态
- $s_t$: 随机隐变量（1024 维分类分布）
- $e_t = e_{\phi}(o_t)$: encoder 输出
- $c_t \in \{0, 1\}$: continuation label（1=episode 继续，0=终止）
- $\beta_{\text{KL}}$: KL 缩放/clip 系数（free-bits heuristic）
- $\lambda_c$: continuation loss 权重

### 公式2: 微调时外在奖励头损失

$$
\mathcal{L}^{\text{fine}}_{\text{model}}(\phi_r; \phi_{wm}) = \lambda_r \mathbb{E}_{q_{\phi_{wm}}} \left[ -\ln p_{\phi_r}(r^{\text{ext}}_t | s_t, h_t) \right]
$$

**含义**: 在 Phase II 微调时，仅训练外在奖励预测头 $\phi_r$，$\phi_{wm}$ 保持冻结，梯度 stop 通过 $(h_t, s_t)$。

**符号说明**:
- $r^{\text{ext}}_t$: 外在任务奖励
- $\phi_r$: 奖励预测头参数（Phase II 唯一更新的参数）

### 公式3: Latent Disagreement 内在奖励

$$
r^{\text{int}}_t = \frac{1}{d} \sum_{i=1}^{d} \text{Var}_k \left[ s^{(i)}_{t+1, k}(u_t, a_t) \right]
$$

**含义**: K 个 ensemble predictors 对下一个 latent 预测的 per-dimension 方差均值，作为内在探索奖励。

**符号说明**:
- $d = 32 \times 32 = 1024$: 隐变量总维度
- $K = 8$: ensemble 数量
- $s^{(i)}_{t+1,k}(u_t, a_t)$: 第 k 个 predictor 对第 i 维的分类概率
- $u_t = [h_t; s_t]$: 特征向量

### 公式4: ICM 内在奖励

$$
\mathcal{L}^{\text{ICM}}_{\text{inv}} = \text{CE}(\hat{a}_t(u_t, u_{t+1}), a_t)
$$

$$
\mathcal{L}^{\text{ICM}}_{\text{fwd}} = \| \hat{u}_{t+1}(u_t, a_t) - u_{t+1} \|_2^2
$$

$$
r^{\text{int}}_{\text{ICM}, t} = \eta \cdot \text{Norm} \left( \| \hat{u}_{t+1} - u_{t+1} \|_2^2 \right)
$$

**含义**: ICM 的内在奖励 = 归一化的 forward prediction error。

### 公式5: RND 内在奖励

$$
\mathcal{L}^{\text{RND}} = \| p(x_t) - f(x_t) \|_2^2
$$

$$
r^{\text{int}}_{\text{RND}, t} = \text{Norm} \left( \| p(x_t) - f(x_t) \|_2^2 \right)
$$

**含义**: RND 的内在奖励 = 归一化的 predictor-target 输出差异。

**符号说明**:
- $p$: 可训练的 predictor network
- $f$: 固定随机 target network
- $x_t = u_t = [h_t; s_t]$

### 公式6: Normalization（内在奖励归一化）

$$
\text{Norm}(g_t) = \frac{g_t - \mu_t}{\sigma_t + \epsilon}
$$

$$
\mu_t \leftarrow (1 - \rho) \mu_{t-1} + \rho g_t
$$

$$
\sigma_t^2 \leftarrow (1 - \rho) \sigma_{t-1}^2 + \rho (g_t - \mu_t)^2
$$

**含义**: 使用指数移动平均的 running statistics 对原始内在信号进行归一化。

**符号说明**:
- $g_t$: 原始未归一化的内在信号（如 disagreement 值、prediction error 等）
- $\rho \in (0, 1)$: EMA 更新率
- $\epsilon$: 数值稳定常数

### 公式7: 探索策略优化目标

$$
J^{\text{explore}} = \mathbb{E} \left[ \sum_{\tau=t}^{t+H-1} \gamma^{\tau-t} r^{\text{int}}_{\tau} \right]
$$

**含义**: Phase I 预训练时，在 RSSM 的 imagined rollout 上最大化 intrinsic return。

### 公式8: 任务策略优化目标

$$
J^{\text{task}} = \mathbb{E} \left[ \sum_{\tau=t}^{t+H-1} \gamma^{\tau-t} r^{\text{ext}}_{\tau} \right]
$$

**含义**: Phase II 微调时，在 RSSM 的 imagined rollout 上最大化 extrinsic task return。

**符号说明**:
- $H = 15$: imagination rollout horizon
- $\gamma = 0.99$: discount factor

---

## 关键图表

### Figure 1: InDRiVE 系统概览

![InDRiVE 系统概览](assets/indrive_fig1_overview.png)

**说明**: InDRiVE 的整体架构。DreamerV3 世界模型 + RSSM 动力学，三种内在模块（LD/ICM/RND）任选其一。Phase I reward-free 预训练只用内在奖励，Phase II 微调引入外在奖励。Zero-shot 冻结全部参数直接评估。

### Figure 2: Actor-Critic 架构与 Latent Disagreement 机制

![InDRiVE Actor-Critic 与 Latent Disagreement](assets/indrive_fig2_architecture.png)

**说明**: (a) InDRiVE 的 actor-critic policy 架构，raw image 编码为 stochastic latent $s_t$，与 deterministic hidden state $h_t$ 拼接为 $u_t = [s_t, h_t]$ 输入 policy。 (b) Latent Disagreement (LD) 奖励：K 个 forward models 预测下一状态 $\hat{s}^{(k)}_{t+1}$，方差作为内在奖励。

### Figure 3: CARLA 评估路线

![CARLA 评估路线](assets/indrive_fig3_routes.png)

**说明**: (a) Town01（训练/微调）和 (b) Town02（未见过的测试）的四种固定路线：Straight（绿色）、Right-Turn loop（蓝色）、Left-Turn loop（黄色）、Two-Turn loop（红色）。路线仅在评估时用于计算进度和判断逆向行驶，不作为 policy 输入。

### 表1: 微调奖励权重（Lane Following 和 Collision Avoidance）

| 参数/权重 | LF | CA |
|-----------|-----|-----|
| Waypoint progress weight $w_{\text{waypt}}$ | 1.0 | 0.5 |
| Target speed $v^*$ [m/s] | 5.0 | 3.0 |
| Speed reward scale $\alpha_{\text{speed}}$ | 0.05 | 0.03 |
| Lane-keeping penalty weight $w_{\text{lane}}$ | 2.0 | 1.0 |
| Collision penalty weight $w_{\text{coll}}$ | 30.0 | 80.0 |
| Destination bonus $w_{\text{dest}}$ | 100 | 100 |
| Per-step time penalty $w_{\text{time}}$ | 0.01 | 0.01 |

**说明**: Lane Following 和 Collision Avoidance 两个下游任务使用不同的奖励权重。CA 任务更侧重碰撞惩罚（80 vs 30）和更慢的目标速度（3 m/s vs 5 m/s）。

### 表2: 超参数配置

| 超参数 | 内在预训练 | Few-shot 微调 |
|---------|------------|---------------|
| Ensemble size (K; InDRiVE) | 8 | 8 (冻结) |
| Batch size | 64 | 64 |
| Replay buffer size | $10^5$ | $10^5$ |
| Discount factor ($\gamma$) | 0.99 | 0.99 |
| Intrinsic weight ($\alpha$) | 1.0 (仅内在) | 0.0 (仅外在) |
| Randomize cadence / rollout | 10k / 1k steps | -- |
| Env. steps (per phase) | 500k | 10k |
| Normalization epsilon | 1.00 | 1.00 |
| Imagination horizon H | 15 | 15 |

### 表3: Zero-shot 迁移结果（SR/FR %）

| Method | Straight (T01 | T02) | Right Turn (T01 | T02) | Left Turn (T01 | T02) | Two Turn (T01 | T02) |
|--------|----------------------|-------------------------|------------------------|------------------------|
| **InDRiVE** | 76.5 / 23.5 | 75.0 / 25.0 | 85.5 / 14.5 | 82.1 / 17.9 | 75.4 / 24.6 | 70.9 / 29.1 | 65.2 / 34.8 | 64.8 / 35.2 |
| ICM | 68.7 / 31.3 | 45.2 / 54.8 | 61.2 / 38.8 | 44.9 / 55.1 | 63.0 / 37.0 | 55.1 / 44.9 | 57.4 / 42.6 | 49.2 / 50.8 |
| RND | 71.5 / 28.5 | 62.9 / 37.1 | 79.2 / 20.8 | 60.2 / 39.8 | 65.5 / 34.5 | 53.1 / 46.9 | 58.1 / 41.9 | 47.1 / 52.9 |

**说明**: InDRiVE 在 zero-shot 设置下所有路线上表现最好，尤其是跨城镇迁移时 degradation 最小。Town01 到 Town02 平均 SR 仅下降 2.5 个百分点（75.7% -> 73.2%），而 ICM 下降 14.0 个百分点，RND 下降 12.7 个百分点。

### 表4: Few-shot Lane Following 结果（10k 步微调）

| Method | Straight (T01 | T02) | Right Turn (T01 | T02) | Left Turn (T01 | T02) | Two Turn (T01 | T02) |
|--------|----------------------|-------------------------|------------------------|------------------------|
| **InDRiVE** | 100.0 / 0.0 | 99.0 / 1.0 | 97.5 / 2.6 | 92.2 / 7.8 | 98.2 / 1.8 | 95.1 / 4.9 | 94.7 / 5.3 | 88.4 / 11.6 |
| ICM | 89.7 / 10.3 | 89.5 / 10.5 | 83.1 / 16.9 | 80.2 / 19.8 | 80.1 / 19.9 | 78.5 / 21.5 | 74.0 / 26.0 | 70.2 / 29.8 |
| RND | 100.0 / 0.0 | 100.0 / 0.0 | 98.6 / 1.4 | 98.0 / 2.0 | 94.2 / 5.8 | 91.9 / 8.1 | 90.0 / 10.0 | 90.0 / 10.0 |
| DreamerV3 | 100.0 / 0.0 | 94.2 / 5.8 | 100.0 / 0.0 | 90.0 / 10.0 | 100.0 / 0.0 | 88.4 / 11.6 | 100.0 / 0.0 | 83.4 / 16.6 |

**说明**: InDRiVE 在 Lane Following 任务上微调后表现优异，Town01 接近完美（94.7-100%），Town02 泛化良好（88.4-99%）。DreamerV3 在 Town01 完美但在 Town02 下降明显，InDRiVE 泛化性更好。

### 表5: Few-shot Collision Avoidance 结果（10k 步微调）

| Method | Straight (T01 | T02) | Right Turn (T01 | T02) | Left Turn (T01 | T02) | Two Turn (T01 | T02) |
|--------|----------------------|-------------------------|------------------------|------------------------|
| **InDRiVE** | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 | 95.7 / 4.3 | 93.6 / 6.4 | 90.0 / 10.0 | 85.6 / 14.5 |
| ICM | 98.0 / 2.0 | 89.5 / 10.5 | 95.5 / 4.5 | 83.1 / 16.9 | 90.0 / 10.0 | 89.4 / 10.6 | 88.3 / 11.7 | 78.2 / 21.8 |
| RND | 100.0 / 0.0 | 95.2 / 4.8 | 100.0 / 0.0 | 91.2 / 8.8 | 92.5 / 7.5 | 88.5 / 11.6 | 82.0 / 18.0 | 80.3 / 19.7 |
| DreamerV3 | 100.0 / 0.0 | 92.7 / 7.3 | 98.3 / 1.7 | 97.3 / 2.7 | 88.7 / 11.3 | 85.5 / 14.5 | 81.5 / 18.5 | 78.0 / 22.0 |

**说明**: InDRiVE 在 Collision Avoidance 任务上表现最强，Straight 和 Right-Turn 路线达到完美 100% SR，在 Two-Turn 等复杂路线上也最优。这表明 disagreement 预训练对安全关键行为特别有效。

### 表6: 各方法平均 SR 与泛化差距

| Setting | Method | Town01 | Town02 | Gap |
|---------|--------|--------|--------|-----|
| Zero-shot | **InDRiVE** | 75.65 | 73.20 | **2.45** |
| Zero-shot | ICM | 62.58 | 48.61 | 13.97 |
| Zero-shot | RND | 68.58 | 55.83 | 12.75 |
| Few-shot LF | **InDRiVE** | 97.59 | 93.67 | 3.92 |
| Few-shot LF | ICM | 81.72 | 79.59 | 2.13 |
| Few-shot LF | RND | 95.71 | 94.98 | **0.73** |
| Few-shot LF | DreamerV3 | 100.00 | 89.01 | 10.99 |
| Few-shot CA | **InDRiVE** | 96.43 | 94.78 | **1.65** |
| Few-shot CA | ICM | 92.95 | 85.03 | 7.92 |
| Few-shot CA | RND | 93.64 | 88.79 | 4.85 |
| Few-shot CA | DreamerV3 | 92.12 | 88.38 | 3.74 |

**关键发现**: InDRiVE 在 zero-shot 设置下泛化差距最小（2.45 分），在 few-shot Collision Avoidance 下差距也最小（1.65 分）。DreamerV3 在 Lane Following 上 Town01 完美但在 Town02 大幅下降（差距 10.99 分），说明其对训练环境的 overfitting。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| [[CARLA]] Town01 | 训练和微调 | 含河流和小桥的小城镇 | 预训练 + 微调 |
| [[CARLA]] Town02 | 未见过的测试 | 住宅+商业混合小城镇 | Zero-shot 和 few-shot 评估 |

**评估路线**: 4 种固定路线（Straight/Right-Turn/Left-Turn/Two-Turn），每种在 3 种交通密度（5/10/20 vehicles within 150m）下评估。每个配置 50 个 episode，5 个随机种子。

### 实现细节

- **观测**: 128x128 前视语义分割图像，3-channel RGB-coded mask（[[CARLA]] palette），归一化到 [0,1]
- **动作**: 离散控制，3x3 = 9 种组合，10 Hz
- **Backbone**: [[DreamerV3]] RSSM，32 categorical variables x 32 classes = 1024 维 latent
- **优化器**: Adam（DreamerV3 默认配置）
- **Batch Size**: 64
- **预训练步数**: 500,000 env steps
- **微调步数**: 10,000 env steps
- **回放缓冲区**: $10^5$ steps，prefill 1000 random steps
- **硬件**: CARLA 0.9.15，synchronous mode，10 Hz

### 终止条件

- Collision（碰撞）
- Wrong Direction（逆向行驶）
- Off-Road Driving（驶离可驾驶区域）
- Vehicle Stall（速度 < 1 km/h 持续 1 分钟）
- Destination Reached（到达终点）
- Time limit（1000 步）
- Lane violation（压线，首次即终止）

### 可视化结果

InDRiVE 在 zero-shot 跨城镇迁移时表现最稳定，尤其是复杂转弯路线（Right-Turn、Left-Turn）上明显优于 ICM 和 RND。在 few-shot Collision Avoidance 任务中，InDRiVE 在 Straight 和 Right-Turn 路线实现完美 100% SR，说明 disagreement 驱动的探索对学习安全行为特别有效。

---

## 批判性思考

### 优点
1. **严格的实验协议**: zero-shot 评估冻结全部参数，排除任何形式的任务泄露；few-shot 设置极小的 10k 步预算，强调预训练质量
2. **公平的比较**: ICM 和 RND 在完全相同 backbone、replay buffer、interaction budget 下实现，控制了所有混淆变量
3. **清晰的差异验证**: 消融分析显示 K=8 是最佳 ensemble 大小，K=0 退化为 DreamerV3 欠探索，K=4 噪声大，K>=16 收益递减
4. **场景相关性**: 选择自动驾驶这一个安全关键、reward design 困难的领域做 reward-free 预训练验证，实践意义强

### 局限性
1. **简化的观测空间**: 仅使用语义分割图像（128x128），没有 RGB、LIDAR、深度图等更丰富的传感器模态
2. **简化的动作空间**: 仅 9 种离散控制组合，没有连续控制，没有刹车（brake fixed to 0.0）
3. **有限的泛化测试**: 只有 Town01 -> Town02 的跨城镇迁移，没有测试跨天气、昼夜、sim-to-real 等更具挑战性的分布偏移
4. **仅 CARLA 模拟**: 结果需要在真实世界或更真实的模拟器中验证

### 潜在改进方向
1. 扩展到 RGB 观测和连续控制空间
2. 在更多样化的场景中测试（跨天气、更多城镇、新传感器模态）
3. 将内在探索与任务相关先验结合，避免探索与任务无关的 "noisy TV" 问题
4. Sim-to-real 迁移验证

### 可复现性评估
- [ ] 代码未开源
- [ ] 预训练模型未提供
- [x] 训练细节完整（超参数表详细）
- [x] 数据集可获取（CARLA 公开可用）

---

## 关联笔记

### 基于
- [[DreamerV3]]: 世界模型骨干网络
- [[Planning to Explore]]: Latent ensemble disagreement 的核心思想来源
- [[ICM]]: 内在探索对比基线
- [[RND]]: 内在探索对比基线

### 对比
- [[DreamerV3]]: 本文验证了在自动驾驶中 reward-free 预训练优于从头开始 task-specific 训练
- [[World4Drive]]: 另一个驾驶世界模型工作，对比架构差异

### 方法相关
- [[RSSM]]: 核心动力学建模方法
- [[Ensemble Disagreement]]: 核心内在奖励信号
- [[Model-Based RL]]: 方法论框架
- [[Epistemic Uncertainty]]: 被量化的不确定性类型
- [[Intrinsic Motivation]]: 探索的理论基础

---

## 速查卡片

> [!summary] InDRiVE: Reward-Free World-Model Pretraining
> - **核心**: 用 DreamerV3 + latent ensemble disagreement 做 reward-free 驾驶预训练，Zero-shot 跨城镇迁移仅降 2.5%
> - **方法**: 8 个 ensemble predictors 预测 next latent 的方差作为内在奖励，10k 步微调适应下游任务
> - **结果**: Zero-shot 平均 73.2% SR (Town02)，few-shot CA 平均 94.8% SR (Town02)，优于 ICM/RND/DreamerV3
> - **代码**: 未开源

---

*笔记创建时间: 2026-05-06*
