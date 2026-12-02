---
title: "DriveWorld: 4D Pre-trained Scene Understanding via World Models for Autonomous Driving"
method_name: DriveWorld
authors: [Chen Min, Dawei Zhao, Liang Xiao, Jian Zhao, Xinli Xu, Zheng Zhu, Lei Jin, Jianshu Li, Yulan Guo, Junliang Xing, Liping Jing, Yiming Nie, Bin Dai]
year: 2024
venue: CVPR 2024
tags: [world-model, autonomous-driving, 4d-representation, self-supervised-learning, occupancy-prediction, bev-perception]
zotero_collection: Autonomous Driving/World Models
image_source: local
arxiv_html: https://arxiv.org/html/2405.04390v1
created: 2026-05-06
---

# 论文笔记：DriveWorld: 4D Pre-trained Scene Understanding via World Models for Autonomous Driving

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Peking University, Defense Innovation Institute, China Telecom AI, HKUST, GigaAI, BUPT, Ant Group, SYSU, THU, BJTU |
| 日期 | May 2024 |
| 项目主页 | https://zhaoj9014.github.io (作者主页) |
| 对比基线 | [[UniAD]], [[OccNet]], [[BEVFormer]], [[BEVDistill]] |
| 链接 | [arXiv](https://arxiv.org/abs/2405.04390) / Code: 未开源 |

---

## 一句话总结

> DriveWorld 提出基于记忆状态空间模型的 4D 世界模型预训练框架，通过时空建模学习 BEV 表征，在 6 个自动驾驶下游任务上取得全面提升。

---

## 核心贡献

1. **Memory State-Space Model (MSSM)**: 将时空建模分解为 Dynamic Memory Bank（时序动态）和 Static Scene Propagation（空间静态）两个并行模块，分别处理 aleatoric uncertainty 和 epistemic uncertainty。
2. **Task Prompt**: 利用预训练文本编码器（如 BERT/CLIP）生成任务描述嵌入，通过 AdaIN 适配不同下游任务的特征解耦。
3. **4D Occupancy Pre-training**: 以 3D 占据栅格重建为预文本任务，扩展到时域 (4D)，在 OpenScene 上预训练后在 nuScenes 上微调，6 个任务全面超越 2D/3D 预训练方法。

---

## 问题背景

### 要解决的问题
视觉为中心的自动驾驶需要从多摄像头视频中学习**4D (3D+时间) 场景理解**表征。现有方法主要依赖 2D（图像分类/深度估计）或 3D（场景重建/3D 检测）预文本任务，忽略了**时间维度**。

### 现有方法的局限
- **2D 预训练**（如 ImageNet 分类、DD3D 深度估计）：处理的是单目图像，没有 3D 几何先验。
- **3D 预训练**（如 OccNet、UniScene、UniPAD）：仅重建当前帧的 3D 场景，不能建模动态变化。
- **世界模型方法**（如 DreamerV3、MILE）：要么用于 RL 需在线交互，要么重建 2D 图像缺乏几何先验。

### 本文的动机
自动驾驶需要同时处理两类不确定性：
- **Aleatoric uncertainty**（随机性）：源自世界的内在随机性，需要预测未来状态。
- **Epistemic uncertainty**（认知不确定性）：源自对环境信息的不完全了解，需要全面的场景上下文。

作者认为通过世界模型在 4D 时空进行预训练，可以同时解决这两类不确定性。

---

## 方法详解

### 模型架构

DriveWorld 采用 **Encoder-World Model-Decoder** 架构：
- **输入**: 多摄像头图像序列 $o_{1:T}$ + 专家动作 $a_{1:T}$ + 3D 占据标签 $y_{1:T}$
- **Image Encoder**: [[ResNet|ResNet101-DCN]] 提取多视图图像特征
- **2D to 3D View Transform**: [[BEVFormer|Transformer]] 或 [[LSS]] 转换为 [[BEV]] 特征 $b_t$
- **核心模块**: [[Memory State-Space Model|MSSM]] 包含 [[Dynamic Memory Bank|DMB]] 和 [[Static Scene Propagation|SSP]]
- **Decoder**: 3D 卷积网络重建当前和未来的 [[3D Occupancy|3D 占据]] $y_t$ 和动作 $\hat{a}_t$
- **总参数**: 与 BEVFormer/UniAD 一致

### 核心模块

#### 模块1: Dynamic Memory Bank (DMB) — 时序动态建模

**设计动机**: 利用 [[Recurrent State-Space Model|RSSM]] 的变分推理框架建模时序潜在动态，同时通过跨注意力机制维护长期记忆。

**具体实现**:
- 引入两个潜在变量：$h_t$（确定性历史状态）和 $s_t$（随机状态）
- $h_t$ 通过动态记忆库 $h_{1:t}$ 的跨注意力机制更新：$\tilde{h}_t = \text{CrossAttn}(h_t, \text{DynamicMemoryBank})$
- 使用 [[Motion-aware Layer Normalization|MLN]] 编码运动属性（速度 $v$, 相对时间间隔 $\Delta t$）到随机状态 $s_t$
- 状态转移：$h_{t+1} = f_\theta(\tilde{h}_t, \tilde{s}_t)$

**后验分布**（观察到图像时）:
$$
q(s_t \mid o_{\le t}, a_{<t}) \sim \mathcal{N}(\mu_\phi(h_t, a_{t-1}, x_t),\; \sigma_\phi(h_t, a_{t-1}, x_t) \mathbf{I})
$$
其中 $x_t \in \mathbb{R}^{512}$ 是 BEV 特征转换到 1D 后的向量。

**先验分布**（预测未来时，无图像输入）:
$$
p(s_t \mid h_{t-1}, s_{t-1}) \sim \mathcal{N}(\mu_\theta(h_t, \hat{a}_{t-1}),\; \sigma_\theta(h_t, \hat{a}_{t-1}) \mathbf{I})
$$

#### 模块2: Static Scene Propagation (SSP) — 空间静态建模

**设计动机**: 连续帧中的场景主体（道路、建筑、交通标志）变化很小。将 BEV 特征压缩为 1D 会丢失重要空间信息，因此保留 BEV 形式的静态表征。

**具体实现**:
- 从 $1$ 到 $T$ 帧中随机选取一帧 $o'$，使用其 BEV 特征 $b'$ 构建静态潜变量 $\hat{b} = z_\theta(b')$
- $\hat{b}$ 与时序动态 $s_t$ 按通道拼接，输入 decoder
- 不使用 warping 操作，让模型自主学习稳健的全局场景表征

#### 模块3: Task Prompt — 任务特征解耦

**设计动机**: 不同下游任务需要不同的特征信息——3D 检测关注当前空间信息，运动预测关注时序信息，应避免任务之间的特征干扰。

**具体实现**:
- 使用预训练文本编码器 $g_\phi(\cdot)$（如 [[BERT]]、[[CLIP]]）编码任务描述文本
- 示例：*"The task is to predict the 3D occupancy of the current scene"*
- 通过 [[Adaptive Instance Normalization|AdaIN]] 和 CNN 将文本嵌入扩展到 BEV 维度
- 生成的 Task Prompt $q_\phi(g_\phi(p_{\text{text}}))$ 与 MSSM 输出的时空特征融合
- 在微调阶段，不同下游任务使用各自的 Task Prompt 解耦特征

---

## 关键公式

### 公式1: [[Memory State-Space Model|DriveWorld 模型组件]]

$$
\begin{aligned}
{\rm BEV\ Representation\ Model}:\, &b_t \sim q_\phi(b_t \mid o_t) \\
{\rm Stochastic\ State\ Model}:\, &s_t \sim q_\phi(s_t \mid h_t, a_{t-1}, o_t) \\
{\rm Dynamic\ Transition\ Model}:\, &s_t \sim p_\theta(s_t \mid h_t, \hat{a}_{t-1}) \\
{\rm Static\ Propagation\ Model}:\, &\hat{b} \sim p_\theta(\hat{b} \mid b') \\
{\rm Action\ Decoder}:\, &\hat{a}_t \sim p_\theta(\hat{a}_t \mid h_t, s_t) \\
{\rm 3D\ Occupancy\ Decoder}:\, &\hat{y}_t \sim p_\theta(\hat{y}_t \mid h_t, s_t, \hat{b})
\end{aligned}
$$

**含义**: DriveWorld 的五个核心概率模型组件，分别负责 BEV 特征提取、随机状态推断、动态转移预测、静态传播、动作解码和占据栅格解码。

### 公式2: [[Evidence Lower Bound|联合概率分布]]

$$
\begin{aligned}
p(h_{1:T}, s_{1:T}, y_{1:T+L}, a_{1:T+L}) =& \\
&\prod_{t=1}^{T} p(h_t, s_t|h_{t-1}, s_{t-1}, a_{t-1}) p(y_t, a_t|h_t, s_t, \hat{b}) \\
&\prod_{k=1}^{L} p(h_k, s_k|h_T, s_T, a_{k-1}) p(y_k, a_k|h_T, s_T, \hat{b})
\end{aligned}
$$

**含义**: 定义了过去 $T$ 步和未来 $L$ 步的联合概率生成过程。

### 公式3: [[Variational Inference|变分分布]]

$$
q_{H,S} \triangleq q(h_{1:T}, s_{1:T}|o_{1:T}, y_{1:T+L}, a_{1:T+L}) = \prod_{t=1}^{T} q(h_t|h_{t-1}, s_{t-1}) q(s_t|o_{\le t}, a_{<t})
$$

**含义**: 引入变分分布 $q_{H,S}$ 来近似真实的潜在变量后验，其中 $h_t$ 是确定性的（由 $f_\theta$ 更新），$s_t$ 是随机性的。

### 公式4: [[ELBO|预训练损失函数 (ELBO)]]

$$
\begin{aligned}
\log p(y_{1:T+L}, a_{1:T+L}) \ge &
\sum_{t=1}^{T} \mathbb{E}_{h_{1:t}, s_{1:t} \sim q}[\underbrace{\log p(y_t|h_t, s_t, \hat{b})}_{\text{过往占据损失}} + \underbrace{\log p(a_t|h_t, s_t)}_{\text{过往动作损失}}] \\
&+ \sum_{k=1}^{L} \mathbb{E}_{h_T, s_T \sim q}[\underbrace{\log p(y_{T+k}|h_T, s_T, \hat{b})}_{\text{未来占据损失}} + \underbrace{\log p(a_{T+k}|h_T, s_T)}_{\text{未来动作损失}}] \\
&- \sum_{t=1}^{T} \mathbb{E}_{h_{1:t-1}, s_{1:t-1} \sim q}[\underbrace{D_{\text{KL}}(q(s_t|o_{\le t}, a_{<t}) \parallel p(s_t|h_{t-1}, s_{t-1}))}_{\text{状态一致性 KL 损失}}]
\end{aligned}
$$

**含义**: 这是 DriveWorld 的完整预训练目标（ELBO），包含三项：
- **Occupancy Reconstruction**: 交叉熵损失（3D 占据被建模为类别分布）
- **Action Prediction**: L1 损失（动作被建模为 Laplace 分布）
- **KL Regularization**: 后验和先验状态的 KL 散度（闭式可计算 Gaussian KL）

**符号说明**:
- $T=4$: 观测时间步数
- $L=4$: 未来预测步数
- $q(s_t|o_{\le t}, a_{<t})$: 后验状态分布（观测到图像）
- $p(s_t|h_{t-1}, s_{t-1})$: 先验状态分布（仅从历史预测）

---

## 关键图表

### Figure 1: 不同预训练方法对比

**说明**（图片从 PDF 提取不完整）: 比较三种预训练范式。(a) 单目 2D 预训练（2D 分类/深度估计）；(b) 多摄像头 3D 预训练（3D 场景重建/检测）；(c) 本文提出的 4D 世界模型预训练，学习统一的时空表征。

### Figure 2: 整体框架

![[DriveWorld_fig2_overview.png]]

**说明**: DriveWorld 的整体架构。多摄像头图像经过 Image Encoder 和 2D to 3D View Transform 得到 BEV 特征，送入 MSSM（DMB + SSP），Decoder 重建当前和未来的 3D 占据和动作。Task Prompt 通过预训练文本编码器生成任务特定提示。

### Figure 3: 记忆状态空间模型 (MSSM) 架构

![[DriveWorld_fig3_mssm.png]]

**说明**: MSSM 的详细结构。DMB 使用 MLN 编码运动属性并通过跨注意力维护动态记忆库；SSP 从随机选取帧的 BEV 特征提取静态潜变量。两者通道拼接后输入 decoder。模型训练最小化后验和先验状态的 KL 散度。

### Figure 4: 可视化对比（UniAD vs DriveWorld）

![[DriveWorld_fig4_visualization.png]]

**说明**: UniAD (上) 和 DriveWorld (下) 的定性对比。UniAD 在远距离物体检测和转弯车辆轨迹预测上存在误检/错误，DriveWorld 通过 4D 预训练显著改进。

### Figure 5: BEV 特征图（Task Prompt 可视化）

![[DriveWorld_fig5_bev_features_a.png]]

![[DriveWorld_fig5_bev_features_b.png]]

![[DriveWorld_fig5_bev_features_c.png]]

**说明**: (a) 无 Task Prompt 的 BEV 特征；(b) 在线地图任务 prompt 引导；(c) 运动预测任务 prompt 引导。不同 Task Prompt 让模型关注不同的特征区域。4D 预训练后的 BEV 特征已经包含了丰富的当前和未来场景信息，Task Prompt 用于去除冗余信息。

### Figure 6: MSSM 图模型

![[DriveWorld_fig6_graphical_model.png]]

**说明**: Memory State-Space Model 的图模型表示。方块 = 确定性状态，圆圈 = 随机状态，灰色 = 观测状态。实线 = 生成模型，虚线 = 变分推断。

### Figure 7: 3D 占据预测定性结果（未来 2 秒）

![[DriveWorld_fig7_occupancy_1.png]]
![[DriveWorld_fig7_occupancy_2.png]]
![[DriveWorld_fig7_occupancy_3.png]]

**说明**: DriveWorld 对未来 2 秒的 3D 占据预测展示（从 $t$ 到 $t+2s$，每 0.5s 一帧）。展示了模型重建当前 3D 场景和预测未来物体运动变化的能力。

### Table 1: 消融实验 — 各组件分析

| RSSM | MSSM | Task Prompt | Detection | Tracking | Mapping |
|:----:|:----:|:-----------:|:---------:|:--------:|:-------:|
| SSP | DMB | MLN | mAP | NDS | AMOTA | AMOTP | IoU-lane | IoU-road |
|     |     |     | 0.416 | 0.517 | 0.355 | 1.336 | 0.301 | 0.671 |
| RSSM only |     |     | 0.381 | 0.494 | - | - | - | - |
|   | SSP |     | 0.429 | 0.528 | 0.365 | 1.327 | 0.319 | 0.688 |
|   | SSP | DMB | 0.425 | 0.524 | 0.370 | 1.320 | 0.312 | 0.686 |
|   | SSP | DMB | MLN | 0.432 | 0.531 | 0.373 | 1.312 | 0.326 | 0.698 |
|   | SSP | DMB | MLN | TP | **0.436** | **0.534** | **0.379** | **1.308** | **0.329** | **0.705** |

**关键发现**: RSSM 单独使用（1D 潜在张量）导致检测性能下降（mAP 0.381 vs 0.416 baseline），因为 1D 向量无法有效保留上下文信息。加入 SSP 后提升约 1%，完整 MSSM + Task Prompt 取得最佳结果。

### Table 2: 数据规模消融

| Pre-train | Fine-tune | mAP | NDS | AMOTA | AMOTP |
|:---------:|:---------:|:---:|:---:|:-----:|:-----:|
| 0% | 100% | 0.416 | 0.517 | 0.355 | 1.336 |
| 50% | 100% | 0.425 | 0.523 | 0.364 | 1.323 |
| 100% | 75% | 0.418 | 0.518 | 0.358 | 1.331 |
| 100% | 100% | **0.436** | **0.534** | **0.379** | **1.308** |

**关键发现**: 用 100% 数据预训练 + 75% 数据微调即可达到与全量微调相当的性能，减少 25% 标注成本。

### Table 3: 3D 物体检测

| Method | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE |
|--------|:---:|:---:|:----:|:----:|:----:|:----:|:----:|
| DETR3D | 0.349 | 0.434 | 0.716 | 0.268 | 0.379 | 0.842 | 0.200 |
| UVTR | 0.379 | 0.483 | 0.731 | 0.267 | 0.350 | 0.510 | 0.200 |
| BEVFormer* | 0.377 | 0.477 | 0.708 | 0.280 | 0.450 | 0.433 | 0.198 |
| + FCOS3D | 0.416 | 0.517 | 0.673 | 0.274 | 0.372 | 0.394 | 0.198 |
| + OccNet | 0.436 | 0.532 | 0.655 | 0.273 | 0.372 | 0.349 | 0.182 |
| + UniScene | 0.438 | 0.534 | 0.656 | 0.271 | 0.371 | 0.348 | 0.183 |
| + BEVDistill | 0.439 | 0.536 | 0.653 | 0.271 | 0.372 | 0.343 | 0.180 |
| + DriveWorld | 0.442+6.5% | 0.536+5.9% | 0.650 | 0.268 | 0.370 | 0.342 | 0.183 |
| + DriveWorld | **0.452+7.5%** | **0.545+6.8%** | **0.642** | **0.264** | **0.359** | **0.324** | **0.176** |

*注: BEVFormer 使用 2D ImageNet 预训练； 表示 nuScenes 预训练； 表示 OpenScene 预训练。*

### Table 4: 在线地图构建

| Method | Lanes | Drivable | Divider | Crossing |
|--------|:-----:|:--------:|:-------:|:--------:|
| BEVFormer | 23.9 | 77.5 | - | - |
| BEVerse | - | - | 30.6 | 17.2 |
| UniAD | 31.3 | 69.1 | 25.7 | 13.8 |
| + OccNet | 32.1 | 70.2 | 26.3 | 14.2 |
| + UniScene | 32.5 | 70.5 | 26.9 | 14.9 |
| + BEVDistill | 32.7 | 70.4 | 26.8 | 14.7 |
| + DriveWorld | 33.4+2.1% | 71.3+2.2% | 27.9+2.2% | 15.2+1.4% |
| + DriveWorld | **34.2+2.9%** | **73.7+4.6%** | **29.5+3.8%** | **17.2+3.4%** |

### Table 5: 多目标跟踪 (MOT)

| Method | AMOTA | AMOTP | Recall | IDS |
|--------|:-----:|:-----:|:------:|:---:|
| QD3DT | 0.242 | 1.518 | 0.399 | - |
| MUTR3D | 0.294 | 1.498 | 0.427 | 3822 |
| UniAD | 0.359 | 1.320 | 0.467 | 906 |
| + OccNet | 0.363 | 1.315 | 0.474 | 950 |
| + UniScene | 0.373 | 1.312 | 0.484 | 832 |
| + BEVDistill | 0.376 | 1.310 | 0.489 | 812 |
| + DriveWorld | 0.385+2.6% | 1.303-1.7% | 0.511+4.4% | 710-196 |
| + DriveWorld | **0.412+5.3%** | **1.266-5.4%** | **0.545+7.8%** | **701-205** |

### Table 6: 运动预测

| Method | minADE(m) | minFDE(m) | MR | EPA |
|--------|:---------:|:---------:|:--:|:---:|
| PnPNet | 1.15 | 1.95 | 0.226 | 0.222 |
| ViP3D | 2.05 | 2.84 | 0.246 | 0.226 |
| UniAD | 0.71 | 1.02 | 0.151 | 0.456 |
| + OccNet | 0.70 | 1.02 | 0.146 | 0.459 |
| + UniScene | 0.69 | 1.01 | 0.148 | 0.457 |
| + BEVDistill | 0.70 | 0.99 | 0.146 | 0.460 |
| + DriveWorld | 0.67-0.04 | 0.94-0.08 | 0.140-0.011 | 0.468+0.012 |
| + DriveWorld | **0.61-0.10** | **0.91-0.11** | **0.136-0.025** | **0.503+0.047** |

### Table 7: 占据预测

| Method | IoU-n | IoU-f | VPQ-n | VPQ-f |
|--------|:-----:|:-----:|:-----:|:-----:|
| ST-P3 | - | 38.9 | - | 32.1 |
| BEVerse | 61.4 | 40.9 | 54.3 | 36.1 |
| UniAD | 63.4 | 40.2 | 54.7 | 33.5 |
| + OccNet | 63.9 | 40.8 | 55.1 | 34.2 |
| + UniScene | 64.3 | 41.2 | 55.3 | 34.9 |
| + BEVDistill | 64.1 | 40.9 | 54.9 | 33.8 |
| + DriveWorld | 65.3+1.9% | 42.4+2.2% | 56.7+2.0% | 35.3+1.8% |
| + DriveWorld | **66.2+2.8%** | **45.2+5.0%** | **58.1+3.4%** | **36.9+3.4%** |

### Table 8: 规划 (Planning)

| Method | L2 (m) ↓ | Collision Rate (%) ↓ |
|--------|:--------:|:--------------------:|
| | 1s | 2s | 3s | Avg | 1s | 2s | 3s | Avg |
| ST-P3 | 1.33 | 2.11 | 2.90 | 2.11 | 0.23 | 0.62 | 1.27 | 0.71 |
| BEVGPT | 0.39 | 0.88 | 1.70 | 1.22 | - | - | - | - |
| UniAD | 0.48 | 0.96 | 1.65 | 1.03 | 0.05 | 0.17 | 0.71 | 0.31 |
| + OccNet | 0.49 | 0.95 | 1.64 | 1.02 | 0.07 | 0.15 | 0.69 | 0.30 |
| + UniScene | 0.47 | 0.91 | 1.56 | 0.98 | 0.05 | 0.16 | 0.64 | 0.28 |
| + BEVDistill | 0.46 | 0.92 | 1.60 | 0.99 | 0.05 | 0.16 | 0.67 | 0.29 |
| + DriveWorld | 0.47 | 0.86 | 1.42 | 0.92 | 0.05 | 0.13 | 0.59 | 0.26 |
| + DriveWorld | **0.34** | **0.67** | **1.07** | **0.69** | **0.04** | **0.12** | **0.41** | **0.19** |

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| nuScenes | 700/150/150 sequences | Boston + Singapore, 多模态 | 预训练 + 微调 |
| OpenScene | 120+ 小时 | 最大 3D 占据数据集，含占据流 | 大规模预训练 |

### 实现细节

- **Backbone**: ResNet101-DCN
- **Voxel Size**: $16 \times 200 \times 200$
- **优化器**: Adam, 学习率 $2 \times 10^{-4}$
- **预训练步数**: $T=4$（观测）, $L=4$（预测）
- **轮数**: 预训练 24 epochs, 微调 20 epochs
- **硬件**: 8 NVIDIA Tesla A100 GPUs
- **微调策略**: 3D 检测使用 BEVFormer 框架；其他任务使用 UniAD 框架（Stage 1: 6 epochs, Stage 2: 20 epochs）

### 关键结果总结

| 任务 | 指标 | 提升幅度 |
|------|:----:|:--------:|
| 3D 物体检测 | mAP | **+7.5%** |
| 3D 物体检测 | NDS | **+6.8%** |
| 在线地图 | IoU (Lanes) | **+2.9%** |
| 在线地图 | IoU (Drivable) | **+4.6%** |
| 多目标跟踪 | AMOTA | **+5.3%** |
| 运动预测 | minADE | **-0.10m** |
| 占据预测 | IoU-far | **+5.0%** |
| 规划 | Avg L2 Error | **-0.34m** |
| 规划 | Avg Collision Rate | **-0.12** |

### 可视化结果

DriveWorld 相比 UniAD 的主要定性改进：
- 减少远距离物体的误检（false positives）
- 改进转弯车辆的轨迹预测
- 未来 2 秒的 3D 占据预测质量更高

---

## 批判性思考

### 优点
1. **全面的任务覆盖**: 在 6 种不同自动驾驶下游任务（检测、地图、跟踪、预测、占据、规划）上均取得提升，证明 4D 预训练的表征泛化能力强。
2. **时空解耦设计**: 逻辑清晰地将时间动态（DMB）和空间静态（SSP）分离，既符合驾驶场景的物理直觉，又通过消融实验验证了各自的有效性。
3. **Task Prompt 创新**: 利用语言模型的语义能力进行特征解耦，比传统多头输出更灵活，且在不同任务上均有帮助。

### 局限性
1. **代码未开源**: 截至目前官方代码未公开，可复现性差。
2. **依赖 LiDAR 标注**: 3D 占据标签仍依赖 LiDAR 点云融合生成，未能实现纯视觉的自监督预训练。
3. **Task Prompt 设计简单**: 论文自承当前 Task Prompt 设计相对简单，且自动驾驶任务数量有限，可能限制了其潜力。
4. **计算开销**: 需要在 8 个 A100 上训练 24+20 epochs，资源需求高。
5. **与 SOTA 差距有限**: 在 nuScenes 检测任务上，DriveWorld 相比 OccNet/UniScene 的增益主要在 OpenScene 大规模预训练下体现，nuScenes 自预训练的边际增益有限。

### 潜在改进方向
1. **纯视觉自监督**: 探索不依赖 LiDAR 的 3D 占据标签生成方法（如 NeRF、3DGS）。
2. **更长的时序建模**: 目前 T=4, L=4 的窗口较小，可以尝试更长的时序范围。
3. **扩散世界模型**: 结合扩散模型进行生成式 4D 预训练（类似 GAIA-1）。
4. **在线适应**: 将预训练的世界模型用于在线微调或 RL 训练。

### 可复现性评估
- [ ] 代码开源（未开源）
- [ ] 预训练模型（未提供）
- [x] 训练细节完整（架构、超参数、数据均有详细描述）
- [x] 数据集可获取（nuScenes 和 OpenScene 均为公开数据集）

---

## 关联笔记

### 基于
- [[Recurrent State-Space Model|RSSM]]: 基础概率生成框架，来自 DreamerV2/Plas
- [[BEVFormer]]: BEV 特征提取的主干网络
- [[OccNet]]: 3D 占据预训练的基线方法
- [[UniAD]]: 端到端自动驾驶的微调框架

### 对比
- [[OccNet]] / [[UniScene]] / [[UniPAD]]: 3D 占据预训练，无时序建模
- [[DD3D]]: 2D 深度估计预训练
- [[BEVDistill]]: 跨模态知识蒸馏预训练
- [[MILE]]: 在 CARLA 中的世界模型方法，重建 BEV 分割而非 3D 占据
- [[GAIA-1]] / [[DriveDreamer]]: 扩散世界模型，生成式而非表征学习

### 方法相关
- [[Memory State-Space Model|MSSM]]: 核心时空建模方法
- [[Dynamic Memory Bank]]: 时序动态建模
- [[Static Scene Propagation]]: 空间静态传播
- [[Task Prompt]]: 任务特征解耦

### 硬件/数据相关
- [[nuScenes]]: 微调数据集
- [[OpenScene]]: 大规模预训练数据集

---

## 速查卡片

> [!summary] DriveWorld: 4D Pre-trained Scene Understanding via World Models for Autonomous Driving
> - **核心**: 基于 MSSM 的 4D 世界模型预训练，分解时序动态和空间静态
> - **方法**: DMB（动态记忆库+MLN）+ SSP（BEV 静态传播）+ Task Prompt（语言引导特征解耦）
> - **结果**: 6 个自动驾驶任务全面提升，检测 mAP +7.5%，规划 L2 -0.34m
> - **代码**: 未开源

---

*笔记创建时间: 2026-05-06*
