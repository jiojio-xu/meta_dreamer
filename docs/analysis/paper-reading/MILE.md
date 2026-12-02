---
title: "MILE: Model-Based Imitation Learning for Urban Driving"
method_name: "MILE"
authors: [Anthony Hu, Gianluca Corrado, Nicolas Griffiths, Zak Murez, Corina Gurau, Hudson Yeo, Alex Kendall, Roberto Cipolla, Jamie Shotton]
year: 2022
venue: "NeurIPS 2022 (Wayve / Cambridge)"
tags: [world-model, autonomous-driving, imitation-learning, variational-inference, bird-eye-view, latent-dynamics, CARLA]
image_source: online
arxiv_html: https://ar5iv.labs.arxiv.org/html/2210.07729
created: 2026-04-28
---

# 论文笔记：MILE: Model-Based Imitation Learning for Urban Driving

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Wayve, University of Cambridge |
| 日期 | Oct 2022 |
| 项目主页 | https://github.com/wayveai/mile |
| 对比基线 | [[CILRS]], [[LBC]], [[TransFuser]], [[Roach]], [[LAV]] |
| 链接 | [arXiv](https://arxiv.org/abs/2210.07729) / [Code](https://github.com/wayveai/mile) |

---

## 一句话总结

> MILE 首个 camera-only 的驾驶世界模型，利用 3D 几何归纳偏导从离线专家数据联合学习世界模型和驾驶策略。

---

## 核心贡献

1. **首个驾驶世界模型**: 首个同时建模静态场景、动态场景和 ego 行为的 camera-only 城市驾驶世界模型，从离线专家数据学习
2. **3D 几何归纳偏导**: 利用 Lift-Splat 将图像特征提升到 3D 再池化到 BEV，压缩为紧凑 1D 向量，显著提升性能
3. **想象驾驶**: 模型可在完全不观察图像的情况下，从想象中预测未来状态和动作执行复杂驾驶操作

---

## 问题背景

### 要解决的问题
从离线专家驾驶数据中联合学习世界模型和驾驶策略，无需在线环境交互或奖励信号。

### 现有方法的局限
- 传统世界模型（Dreamer, [[DreamerV2]]）假设有奖励信号和在线交互
- 之前世界模型只在简单视觉环境（64x64）上验证，无法处理城市驾驶的视觉复杂性
- 生成式视频模型缺乏对交通结构约束和 3D 几何的理解
- [[World on Rails]] 假设 ego 行为不影响环境，在城市驾驶中不成立

### 本文的动机
利用 3D 几何作为归纳偏导，通过 [[RSSM|循环状态空间模型]] 建模环境动态，从高分辨率驾驶视频中学习紧凑的潜在空间，实现基于模型的模仿学习。

---

## 方法详解

### 模型架构

MILE 采用 **[[RSSM|循环状态空间模型]]** 架构：
- **输入**: 前视相机图像 $\mathbf{o}_t \in \mathbb{R}^{3 \times 600 \times 960}$ + 路线图 $\mathbf{route}_t$ + 车速 $\mathbf{speed}_t$
- **Observation Encoder $e_\phi$**: [[ResNet18]] + Lift-Splat 到 BEV + 压缩为 1D 512 维向量
- **Posterior Network**: 估计后验分布 $q(\mathbf{s}_t | \mathbf{o}_{\leq t}, \mathbf{a}_{<t})$
- **Prior Network**: 估计先验分布 $p(\mathbf{s}_t | \mathbf{h}_{t-1}, \mathbf{s}_{t-1})$
- **GRU Recurrent Cell**: 1024 维确定性状态 $\mathbf{h}_t$
- **BEV Decoder**: [[StyleGAN]] 式 AdaIN 解码器
- **Policy $\pi_\theta$**: MLP 输出动作
- **输出**: BEV 语义分割 $\hat{\mathbf{y}}_t$ + 驾驶动作 $\hat{\mathbf{a}}_t \in \mathbb{R}^2$

### 核心模块

#### 模块1: Observation Encoder $e_\phi$

**设计动机**: 将高分辨率图像压缩为低维向量，同时保留 3D 几何信息

**具体实现**:
- [[ResNet18]] 编码图像提取特征 $\mathbf{u}_t \in \mathbb{R}^{64 \times 40 \times 104}$
- 预测深度概率分布 $\mathbf{d}_t \in \mathbb{R}^{37 \times 40 \times 104}$，使用 [[Lift-Splat]] 将特征提升到 3D
- Sum-pool 3D 特征到 BEV 空间 $\mathbf{b}_t \in \mathbb{R}^{64 \times 48 \times 48}$
- 使用卷积将 BEV 特征压缩为 1D 向量 $\mathbf{x}_t' \in \mathbb{R}^{480}$
- 路线图经 [[ResNet18]] 编码为 $\mathbf{r}_t \in \mathbb{R}^{16}$，速度经全连接层编码为 $\mathbf{m}_t \in \mathbb{R}^{16}$
- 最终观测嵌入 $\mathbf{x}_t = [\mathbf{x}_t', \mathbf{r}_t, \mathbf{m}_t] \in \mathbb{R}^{512}$

#### 模块2: Posterior & Prior Networks

**设计动机**: 通过 [[变分推断]] 学习紧凑潜在空间，使先验匹配后验

**具体实现**:
- **Posterior**: $q(\mathbf{s}_t | \mathbf{o}_{\leq t}, \mathbf{a}_{<t}) \sim \mathcal{N}(\mu_\phi(\mathbf{h}_t, \mathbf{a}_{t-1}, \mathbf{x}_t), \sigma_\phi \mathbf{I})$，输入为确定性状态、动作和观测嵌入
- **Prior**: $p(\mathbf{s}_t | \mathbf{h}_{t-1}, \mathbf{s}_{t-1}) \sim \mathcal{N}(\mu_\theta(\mathbf{h}_t, \hat{\mathbf{a}}_{t-1}), \sigma_\theta \mathbf{I})$，使用策略预测的动作 $\hat{\mathbf{a}}_{t-1}$
- 随机状态维度为 512
- KL 散度匹配先验和后验分布

#### 模块3: GRU Recurrent Cell & Decoders

**设计动机**: 建模时序动态，解码潜在状态用于可视化和监督

**具体实现**:
- **GRU**: 确定性状态更新 $\mathbf{h}_{t+1} = f_\theta(\mathbf{h}_t, \mathbf{s}_t)$，维度 1024
- **BEV Decoder**: [[StyleGAN]] 式架构，从 learned constant 通过 [[AdaIN]] 逐级上采样至 $192 \times 192$
- **Policy**: MLP，输入 $[\mathbf{h}_t, \mathbf{s}_t]$，输出 2D 动作 (加速 + 转向)

---

## 关键公式

### 公式1: [[生成模型|MILE 概率生成模型]]

$$
\begin{cases}
\mathbf{h}_1 \sim \delta(\mathbf{0}), \quad \mathbf{s}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \\
\mathbf{h}_{t+1} = f_\theta(\mathbf{h}_t, \mathbf{s}_t) \\
\mathbf{s}_{t+1} \sim \mathcal{N}(\mu_\theta(\mathbf{h}_{t+1}, \mathbf{a}_t), \sigma_\theta(\mathbf{h}_{t+1}, \mathbf{a}_t) \mathbf{I}) \\
\mathbf{o}_t \sim \mathcal{N}(g_\theta(\mathbf{h}_t, \mathbf{s}_t), \mathbf{I}) \\
\mathbf{y}_t \sim \mathrm{Categorical}(l_\theta(\mathbf{h}_t, \mathbf{s}_t)) \\
\mathbf{a}_t \sim \mathrm{Laplace}(\pi_\theta(\mathbf{h}_t, \mathbf{s}_t), \mathbf{1})
\end{cases}
$$

**含义**: MILE 的完整概率生成模型，$\mathbf{h}_t$ 为确定性状态，$\mathbf{s}_t$ 为随机状态，$\mathbf{o}_t$ 为观测，$\mathbf{y}_t$ 为 BEV 标签，$\mathbf{a}_t$ 为动作

**符号说明**:
- $f_\theta$: GRU 循环单元
- $g_\theta$: 图像解码器
- $l_\theta$: BEV 解码器
- $\pi_\theta$: 策略网络

### 公式2: [[变分推断|联合概率分解]]

$$
p(\mathbf{o}_{1:T}, \mathbf{y}_{1:T}, \mathbf{a}_{1:T}, \mathbf{h}_{1:T}, \mathbf{s}_{1:T}) = \prod_{t=1}^{T} p(\mathbf{h}_t, \mathbf{s}_t | \mathbf{h}_{t-1}, \mathbf{s}_{t-1}, \mathbf{a}_{t-1}) \, p(\mathbf{o}_t, \mathbf{y}_t, \mathbf{a}_t | \mathbf{h}_t, \mathbf{s}_t)
$$

**含义**: 联合概率分解为状态转移和观测生成两部分

### 公式3: [[变分分布|推断模型]]

$$
q_{H,S} \triangleq q(\mathbf{h}_{1:T}, \mathbf{s}_{1:T} | \mathbf{o}_{1:T}, \mathbf{a}_{1:T-1}) = \prod_{t=1}^{T} q(\mathbf{h}_t | \mathbf{h}_{t-1}, \mathbf{s}_{t-1}) \, q(\mathbf{s}_t | \mathbf{o}_{\leq t}, \mathbf{a}_{<t})
$$

**含义**: 变分分布的因子化，确定性状态 $\mathbf{h}_t$ 通过 GRU 确定，随机状态 $\mathbf{s}_t$ 由后验网络推断

### 公式4: [[ELBO|变分下界]]

$$
\log p(\mathbf{o}_{1:T}, \mathbf{y}_{1:T}, \mathbf{a}_{1:T}) \geq \mathcal{L} = \sum_{t=1}^{T} \mathbb{E}_{q} \Big[ \underbrace{\log p(\mathbf{o}_t | \mathbf{h}_t, \mathbf{s}_t)}_{\text{image recon.}} + \underbrace{\log p(\mathbf{y}_t | \mathbf{h}_t, \mathbf{s}_t)}_{\text{BEV seg.}} + \underbrace{\log p(\mathbf{a}_t | \mathbf{h}_t, \mathbf{s}_t)}_{\text{action}} \Big]
$$

$$
- \sum_{t=1}^{T} \mathbb{E}_{q} \Big[ \underbrace{D_{\mathrm{KL}}(q(\mathbf{s}_t | \mathbf{o}_{\leq t}, \mathbf{a}_{<t}) \| p(\mathbf{s}_t | \mathbf{h}_{t-1}, \mathbf{s}_{t-1}))}_{\text{posterior-prior matching}} \Big]
$$

**含义**: 变分下界包含图像重建（MSE）、BEV 分割（CE）、动作预测（L1）和 KL 散度四项损失

### 公式5: Observation Dropout

**含义**: 训练时以概率 $p_{\text{drop}} = 0.25$ 从先验而非后验采样 $\mathbf{s}_t$，使先验优化为鲁棒的多步预测。未滚步数 $X$ 服从几何分布 $\text{Geom}(1 - p_{\text{drop}})$

---

## 关键图表

### Figure 1: Architecture / 模型架构

![Figure 1](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/model_diagram_active_inference.png)

**说明**: MILE 整体架构。(i) 推断潜在动态 $(\mathbf{h}_{1:T}, \mathbf{s}_{1:T})$；(ii) 推断网络 $\phi$ 估计后验分布；(iii) 生成网络 $\theta$ 估计先验分布并解码观测；(iv) 支持想象未来状态和动作。

### Figure 2: Multi-modal Future Predictions

![Figure 2a](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/multimodal_future1.png)

![Figure 2b](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/multimodal_future2.png)

**说明**: 多模态未来预测示例（预测 8 秒）。上行：通过绿灯继续行驶；下行：因想象红灯变红而停车。注意交通灯从绿变黄变红的过渡。

### Figure 3: Latent State Dimension Analysis

**说明**: 潜在状态维度分析。1D 512 维的潜在状态在 reset state 和 fully recurrent 两种部署方式下性能几乎一致，而高维空间潜在状态（40k-160k）在 fully recurrent 下性能大幅下降。

### Figure 4: Driving in Imagination

**说明**: 想象驾驶性能分析。(a) 模型可在 30% 时间想象而不影响驾驶性能；(b) 即使大量想象，BEV 分割预测仍保持较高精度。

### Figure 5: Roundabout Imagination Example

![Figure 5](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/dreaming_while_driving/roundabout.jpg)

**说明**: 模型通过想象成功通过环岛的示例。想象时模型不观察图像帧，完全依赖潜在状态预测。

### Figure 6: Image Resolution - Traffic Light

![Traffic light 600x960](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/image_resolution/traffic_light_1.0.jpg)

![Traffic light 75x120](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/image_resolution/traffic_light_0.125.png)

**说明**: 不同分辨率下的交通灯可视化。红绿灯在低分辨率下几乎无法分辨。

### Figure 7: Image Resolution - Pedestrian

![Pedestrian 600x960](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/image_resolution/pedestrian_1.0.jpg)

![Pedestrian 75x120](https://ar5iv.labs.arxiv.org/html/2210.07729/assets/figures/image_resolution/pedestrian_0.125.png)

**说明**: 不同分辨率下的行人可视化。行人随分辨率降低越来越难识别。

### Figure 8: Graphical Models

**说明**: 生成模型和推断模型的图模型表示。方形为确定性状态，圆形为随机状态，灰色为观测状态。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| CARLA 训练集 | 2.9M 帧 / 32 小时 | 4 个城镇, 4 种天气, 25Hz 采集, 5Hz 采样 | 训练 |
| CARLA 测试集 | Town05, 10 路线 | 未见过城镇 + 未见过天气 | 测试 |

### 实现细节

- **图像编码器**: ResNet18 (11.2M)
- **BEV 压缩**: ResNet18 (11.5M)
- **后验网络**: 3.9M
- **先验网络**: 2.1M
- **GRU**: 6.9M (1024 维)
- **BEV 解码器**: 34.2M (StyleGAN AdaIN)
- **策略**: 5.9M
- **总参数**: ~88M
- **优化器**: AdamW, lr=1e-4, weight_decay=0.01
- **Batch Size**: 64
- **训练迭代**: 50,000
- **序列长度**: T=12 (2.4 秒 @ 5Hz)
- **硬件**: 8x V100 GPU
- **KL 权重**: 1e-3, KL balancing=0.75
- **BEV 分割权重**: 0.1, 动作权重: 1.0, 图像重建权重: 0.0
- **Observation dropout**: $p_{\text{drop}} = 0.25$

### Table 1: 驾驶性能（新城镇 + 新天气）

| Method | Driving Score | Route Comp. | Infraction | Reward | Norm. Reward |
|--------|:---:|:---:|:---:|:---:|:---:|
| CILRS | 7.8 | 10.3 | 76.2 | - | - |
| LBC | 12.3 | 31.9 | 66.0 | - | - |
| TransFuser | 31.0 | 47.5 | 76.8 | - | - |
| Roach | 41.6 | 96.4 | 43.3 | 4236 | 0.34 |
| LAV | 46.5 | 69.8 | 73.4 | - | - |
| **MILE** | **61.1** | **97.4** | **63.0** | **7621** | **0.67** |
| Expert | 88.4 | 97.6 | 90.5 | 8694 | 0.70 |

**说明**: MILE 在所有指标上超越前作，Driving Score 相对 LAV 提升 31%。仅使用前视相机 RGB 图像，超越需要 LiDAR 的方法。

### Table 2: 消融实验

| 配置 | Driving Score | Reward | Norm. Reward |
|------|:---:|:---:|:---:|
| Single frame, no 3D | 51.8 | 1878 | 0.20 |
| Single frame | 59.6 | 6630 | 0.60 |
| No 3D | 63.0 | 4564 | 0.40 |
| No prior/post. matching | 63.3 | 6084 | 0.55 |
| No segmentation | 55.0 | 7183 | 0.64 |
| **MILE (Full)** | **61.1** | **7621** | **0.67** |

**关键发现**: 3D 几何归纳偏导至关重要（去掉 3D 后 reward 从 7621 降至 4564）；概率建模（KL 匹配）也很重要（去掉后 reward 降至 6084）。

### Table 3: 部署方式对比

| 部署方式 | Driving Score | Reward | Norm. Reward | Freq. (Hz) |
|----------|:---:|:---:|:---:|:---:|
| Reset state (T=12) | 61.1 | 7621 | 0.67 | 6.2 |
| **Fully recurrent** | **62.1** | **7532** | **0.67** | **43.0** |
| Recurrent + noise | 48.8 | 3603 | 0.35 | 43.0 |

**说明**: Fully recurrent 部署匹配 Reset state 性能，且快 7 倍 (43.0 vs 6.2 Hz)。加噪声后性能下降，证明模型确实利用了历史信息。

### Table 4: 图像分辨率分析

| 分辨率 | Driving Score | Reward | Red Lights/km | Vehicles/km | Pedestrians/km |
|--------|:---:|:---:|:---:|:---:|:---:|
| 75x120 | 20.9 | 5674 | 3.07 | 0.77 | 0.07 |
| 150x240 | 27.9 | 5017 | 2.39 | 0.35 | 0.03 |
| 300x480 | 43.3 | 5814 | 0.99 | 0.31 | 0.05 |
| **600x960** | **61.1** | **7621** | **0.13** | **0.24** | **0.01** |

**说明**: 高分辨率对检测交通灯、车辆和行人至关重要。低分辨率下闯红灯次数急剧增加。

### Table 9: 模型参数

| 模块 | 参数量 |
|------|--------|
| Observation encoder $e_\phi$ | 34.9M |
| Posterior network | 3.9M |
| Prior network | 2.1M |
| GRU recurrent cell | 6.9M |
| BEV decoder | 34.2M |
| Policy | 5.9M |

---

## 批判性思考

### 优点
1. 首个 camera-only 的城市驾驶世界模型，同时建模静态/动态场景和 ego 行为
2. 3D 几何归纳偏导（Lift-Splat 到 BEV 再压缩为 1D）设计巧妙且有效
3. 仅从离线数据学习，不需要在线交互或奖励信号
4. 想象驾驶能力展示世界模型真正理解了场景动态
5. 代码和预训练权重完全开源

### 局限性
1. 依赖 BEV 语义分割标签作为监督，无法完全自监督训练
2. 仅在 CARLA 仿真器上验证，未在真实驾驶数据上测试
3. 单目前视相机，缺乏多相机 BEV 全局感知
4. 潜在状态维度固定为 512，可能限制复杂场景的表达能力

### 潜在改进方向
1. 引入自监督学习放松对 BEV 分割标签的依赖
2. 在真实驾驶数据（nuScenes, Waymo）上验证
3. 扩展到多相机输入以获得全局 BEV 感知
4. 结合强化学习实现闭环策略优化

### 可复现性评估
- [x] 代码开源 (https://github.com/wayveai/mile)
- [x] 预训练模型
- [x] 训练细节完整
- [x] 数据集可获取 (CARLA)

---

## 关联笔记

### 基于
- [[DreamerV1]]: RSSM 架构的直接灵感来源
- [[Lift-Splat]]: 图像特征到 BEV 的 3D lifting 方法
- [[StyleGAN]]: BEV 解码器的 AdaIN 设计灵感

### 对比
- [[GAIA-1]]: 同一团队 Wayve 的后续工作，用自回归 Transformer 替代 RSSM
- [[DriveDreamer]]: 同期驾驶世界模型，使用扩散模型而非 RSSM
- [[Roach]]: 使用相同训练数据，但基于 RL 教练的监督方法

### 方法相关
- [[RSSM]]: 循环状态空间模型，MILE 的核心架构
- [[变分推断]]: 后验-先验匹配的 KL 散度优化
- [[Bird's-Eye View|BEV]]: 3D 几何表示和监督空间

---

## 速查卡片

> [!summary] MILE
> - **核心**: 首个 camera-only 驾驶世界模型，RSSM + 3D 几何归纳偏导
> - **方法**: ResNet18 + Lift-Splat-Compress 到 512 维 + GRU (1024) + StyleGAN BEV 解码器
> - **结果**: CARLA Driving Score 61.1 (+31% vs LAV), Reward 7621, 可 30% 时间想象驾驶
> - **代码**: https://github.com/wayveai/mile

---

*笔记创建时间: 2026-04-28*
