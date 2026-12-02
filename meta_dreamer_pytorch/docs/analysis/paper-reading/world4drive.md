---
title: "World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model"
method_name: World4Drive
authors: [Yupeng Zheng, Pengxuan Yang, Zebin Xing, Qichao Zhang, Yuhang Zheng, Yinfeng Gao, Pengfei Li, Teng Zhang, Zhongpu Xia, Peng Jia, Dongbin Zhao]
year: 2025
venue: ICCV 2025
tags: [autonomous-driving, world-model, end-to-end, perception-free, latent-world-model]
zotero_collection:
image_source: online
arxiv_html: https://arxiv.org/html/2507.00603v1
created: 2025-07-01
---

# 论文笔记：World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Chinese Academy of Sciences, Horizon Robotics, Baidu |
| 日期 | Jul 2025 |
| 项目主页 | - |
| 对比基线 | [[LAW]] (Latent World Model), [[UniAD]], [[VAD]] |
| 链接 | [arXiv](https://arxiv.org/abs/2507.00603) / [Code](https://github.com/ucaszyp/World4Drive) |

---

## 一句话总结

World4Drive 提出利用视觉基础模型增强的隐空间世界模型，通过自监督对齐实现无需感知标注的端到端自动驾驶规划。

---

## 核心贡献

1. **意图感知隐世界模型 (Intention-aware Latent World Model)**: 将多模态驾驶意图与隐空间世界模型耦合，在隐空间中预测多种意图驱动的未来状态。

2. **物理世界隐编码模块 (Physical World Latent Encoding)**: 引入视觉基础模型（Metric3D v2 + Grounded-SAM）提取空间-语义先验，增强对物理世界的整体理解。

3. **世界模型选择器 (World Model Selector)**: 通过比较预测隐变量与实际隐变量的特征距离，评估和选择最优轨迹，实现无需感知标注的自监督对齐。

4. **SOTA 性能**: 在 nuScenes 和 NavSim 上实现无感知标注的 SOTA，L2 误差降低 18.1%，碰撞率降低 46.7%，训练收敛速度提升 3.75 倍。

---

## 问题背景

### 要解决的问题

端到端自动驾驶通常依赖昂贵的感知标注（3D 边界框、HD 地图等）来提取场景信息。如何构建信息丰富的驾驶世界模型，通过[[自监督学习]]实现无需感知标注的端到端规划？

### 现有方法的局限

- [[UniAD]]、[[VAD]]、SparseDrive 等方法需要 3D 检测框和 HD 地图标注，标注成本高、泛化受限
- VADv2、Hydra-MDP 虽建模了[[多模态规划|多模态驾驶意图]]，但仍需感知标注
- LAW 提出隐世界模型消除感知标注依赖，但仅预测单模态隐特征，缺乏空间-语义场景信息，难以捕捉多模态不确定性

### 本文的动机

利用 [[Vision Foundation Model|视觉基础模型]] 提供空间-语义先验，构建能够理解物理世界的隐空间世界模型，将驾驶意图与隐世界模型耦合以实现多模态轨迹生成与评估。

---

## 方法详解

### 模型架构

World4Drive 采用 **端到端隐世界模型** 架构：
- **输入**: 多视图 RGB 图像 $I_t$
- **Backbone**: ResNet-50/34（nuScenes/NavSim 配置不同）
- **核心模块**:
  1. **Driving World Encoding**: 提取驾驶意图 + 物理世界隐表示
  2. **Intention-aware World Model**: 在隐空间中预测多模态未来状态
  3. **World Model Selector**: 评估并选择最优轨迹
- **输出**: 多模态规划轨迹 $T \in \mathbb{R}^{K \times S \times 2}$（K 种意图，S 个 waypoints）
- **无需感知标注**: 通过自监督隐空间对齐实现

### 核心模块

#### 模块1: Driving World Encoding

**设计动机**: 同时提取[[驾驶意图]]和蕴含空间-语义先验的物理世界[[隐空间表示]]

**具体实现**:

包含两个子模块：

1. **Intention Encoder**:
   - 对轨迹词表 $\mathcal{V} \in \mathbb{R}^{N \times S \times 2}$ 的终点执行 [[K-means Clustering]]
   - 得到意图点 $P_I \in \mathbb{R}^{3 \times K \times 2}$（3 种指令类型 × K 种意图/类型）
   - 通过 Self-Attention 融合 ego query $Q_{ego}$ 和意图 query $Q_I$：
     $$Q_{plan} = \text{SelfAttention}(Q_{ego} + Q_I)$$

2. **Physical World Latent Encoder** (Context Encoder):
   - **空间编码 (3D Spatial Encoding)**: 使用 [[Metric3D v2]] 估计 metric depth $D_t$，生成 3D 点云 $P_t$，通过 Sinusoidal Positional Encoding + MLP 提取空间特征 $E_t$
   - **语义编码 (Semantic Encoding)**: 使用 [[Grounded-SAM]] 提取语义分割 $S_t$，通过 Cross-Attention 将语义注入图像特征
   - **时间聚合 (Temporal Aggregation)**: Cross-Attention 融合当前帧和前一帧特征，得到世界隐表示 $L_t$

#### 模块2: Intention-aware World Model (Dreamer)

**设计动机**: 根据多模态驾驶意图预测未来世界的隐表示

**具体实现**:
- **Action Encoding**: 将规划 query $Q_{plan}$ 与场景上下文 $L_t$ 做 Cross-Attention，通过 MLP 解码出多模态轨迹 $T = \{T^1, ..., T^K\}$
- **Future Prediction**: 将未来 query $Q_{future}$ 与 action 编码 $A$ 和当前隐 $L$ 拼接，通过 Cross-Attention 预测未来隐表示 $L_{t+n}$

#### 模块3: World Model Selector

**设计动机**: 评估多模态轨迹并选择最优一条

**具体实现**:
- 计算每个模态预测隐 $L_{t+n}$ 与实际隐 $\hat{L_{t+n}}$ 的特征距离
- 选择距离最小的模态 $j$ 对应的轨迹 $T^j$ 作为最终输出
- ScoreNet $\mathcal{C}$ 预测分数 $\mathbb{S} = \text{Softmax}(\mathcal{C}(L_{t+n}))$，用 cross-entropy 训练

---

## 关键公式

### 公式1: Intention Query 生成

$$
Q_{plan} = \text{SelfAttention}(Q_{ego} + Q_I)
$$

**含义**: 将随机初始化的 ego query 与聚类得到的意图 query 融合，生成多模态规划 query。

**符号说明**:
- $Q_{ego}$: 随机初始化的 ego query
- $Q_I$: 通过 K-means 聚类得到的意图 query

### 公式2: 语义特征提取

$$
S_t = \text{GroundedSAM}(F_t)
$$

**含义**: 使用 Grounded-SAM 从图像特征中提取语义分割结果。

### 公式3: 3D 空间特征编码

$$
E_t = \text{MLP}(\text{SPE}(P_t))
$$

**含义**: 将 metric depth 生成的 3D 点云通过 Sinusoidal Positional Encoding 和 MLP 编码为空间特征。

**符号说明**:
- $P_t$: 由 metric depth 生成的 3D 点云
- $\text{SPE}$: Sinusoidal Positional Encoding

### 公式4: 世界隐表示生成

$$
L_t = \text{CrossAttention}(\hat{F_t}, \hat{F}_{t-1})
$$

**含义**: 通过 Cross-Attention 融合当前帧和前一帧的空间-语义增强特征，得到时间感知的世界隐表示。

### 公式5: 多模态轨迹解码

$$
T = \text{MLP}(\text{CrossAttention}(Q_{plan}, L_t))
$$

**含义**: 规划 query 与场景隐表示交互后，解码出多模态规划轨迹。

### 公式6: 未来隐状态预测

$$
L_{t+n} = \text{CrossAttention}(Q_{future}, \text{Concat}(A, L))
$$

**含义**: 用未来 query 与 action 编码和当前隐表示的拼接进行 Cross-Attention，预测未来 t+n 时刻的隐状态。

**符号说明**:
- $Q_{future}$: 未来时间步的 query
- $A$: action 编码（来自轨迹的 embedding）

### 公式7: 轨迹得分预测

$$
\mathbb{S} = \text{Softmax}(\mathcal{C}(L_{t+n}))
$$

**含义**: ScoreNet 根据预测的未来隐表示为每个模态轨迹预测分数。

### 公式8: 总训练损失

$$
\mathcal{L} = \alpha \mathcal{L}_{sem} + \beta \mathcal{L}_{recon} + \gamma \mathcal{L}_{score} + \eta \mathcal{L}_{traj}
$$

**含义**: 端到端训练的联合损失函数，平衡语义对齐、隐空间重建、轨迹评分和轨迹拟合。

**符号说明**:
- $\alpha = 0.2, \beta = 0.2, \gamma = 0.5, \eta = 1.0$: 各损失权重
- $\mathcal{L}_{sem}$: [[语义损失]]（Grounded-SAM 输出与 GT 分割的蒸馏损失）
- $\mathcal{L}_{recon}$: 隐空间[[重建损失]]（预测隐与真实隐的特征距离）
- $\mathcal{L}_{score}$: [[评分损失]]（ScoreNet 的 cross-entropy 损失）
- $\mathcal{L}_{traj}$: [[轨迹损失]]（L1 损失，最终轨迹与专家轨迹 T^ 的误差）

---

## 关键图表

### Figure 1: 收敛效率对比

![World4Drive Figure 1](assets/world4drive_fig1.png)

**说明**: World4Drive 与 LAW (PerAct) 在 nuScenes 上的收敛曲线对比。横轴为训练 epoch，纵轴为归一化性能（最小 L2 误差与当前 epoch L2 误差的比值）。World4Drive 仅需 3.75 倍更少的 epoch 即达到同等性能，最终峰值性能提升 1.18 倍。

### Figure 2: 整体架构

![World4Drive Figure 2](assets/world4drive_fig2.png)

**说明**: World4Drive 整体框架。输入多视图 RGB 图像，通过 [[Driving World Encoding]] 提取驾驶意图和物理世界隐表示，经 [[Intention-aware World Model]] 预测多模态未来状态，最后由 [[World Model Selector]] 评估选择最优轨迹。

### Figure 3: Context Encoder 细节

![World4Drive Figure 3](assets/world4drive_fig3.png)

**说明**: Context Encoder 由 3D Spatial Encoding Module 和 Semantic Understanding Module 组成。左路通过 Metric3D v2 估计深度 → 3D 点云 → SPE → MLP 提取空间特征；右路通过 Grounded-SAM 语义分割 → Cross-Attention 注入语义信息；最后 Temporal Aggregation 融合时序上下文。

### Figure 4: World Model Selector

![World4Drive Figure 4](assets/world4drive_fig4.png)

**说明**: World Model Selector 计算 K 个模态预测隐 $L_{t+n}$ 与实际隐 $\hat{L_{t+n}}$ 的特征距离，选择距离最小的模态对应轨迹作为最终规划路径。ScoreNet 为各模态预测分数并用 cross-entropy 优化。

### Figure 5: 可视化结果

![World4Drive Figure 5](assets/world4drive_fig5.png)

**说明**: 上半部分展示 World4Drive 在转弯场景中比 LAW 做出更安全的规划；下半部分展示 World Model Selector 在不同场景下从多模态规划意图中有效选择最合理的轨迹。

### Table 1: nuScenes 开放环规划结果

| Method | L2 (m) ↓ 1s | L2 (m) ↓ 2s | L2 (m) ↓ 3s | L2 Avg. ↓ | Collision (%) ↓ 1s | Collision (%) ↓ 2s | Collision (%) ↓ 3s | Collision Avg. ↓ |
|--------|-------------|-------------|-------------|-----------|-------------------|-------------------|-------------------|------------------|
| ST-P3 | 1.33 | 2.11 | 2.90 | 2.11 | 0.23 | 0.62 | 1.27 | 0.71 |
| OccNet | 1.29 | 2.13 | 2.99 | 2.13 | 0.21 | 0.59 | 1.37 | 0.72 |
| UniAD | 0.48 | 0.96 | 1.65 | 1.03 | 0.05 | 0.17 | 0.71 | 0.31 |
| VAD | 0.41 | 0.70 | 1.05 | 0.72 | 0.07 | 0.18 | 0.43 | 0.23 |
| PPAD | 0.31 | 0.56 | 0.87 | 0.58 | 0.08 | 0.12 | 0.38 | 0.19 |
| VADv2 | 0.28 | 0.49 | 0.78 | 0.52 | 0.08 | 0.14 | 0.34 | 0.19 |
| **World4Drive (Ours)** | 0.24 | 0.46 | 0.76 | 0.49 | 0.08 | 0.10 | 0.39 | **0.19** |
| LAW (Perception-free) | 0.30 | 0.52 | 0.83 | 0.55 | 0.10 | 0.37 | 1.30 | 0.59 |

**说明**: World4Drive 在无需感知标注的方法中达到 SOTA，L2 Avg 0.49 vs LAW 0.55（降低 18.0%），碰撞率 0.19% vs LAW 0.59%（降低 46.7%）。蓝色背景方法需感知标注，红色背景为无需感知标注。

### Table 2: NavSim 闭合环规划结果

| Method | Input | NC ↑ | DAC ↑ | TTC ↑ | Comf. ↑ | EP ↑ | PDMS ↑ |
|--------|-------|------|-------|-------|---------|------|--------|
| UniAD | C | 97.8 | 91.9 | 92.9 | 100.0 | 78.8 | 83.4 |
| PARA-Drive | C | 97.9 | 92.4 | 93.0 | 99.8 | 79.3 | 84.0 |
| LTF | C | 97.4 | 92.8 | 92.4 | 100.0 | 79.0 | 83.8 |
| Transfuser | C&L | 97.7 | 92.8 | 92.8 | 100.0 | 79.2 | 84.0 |
| VADv2 | C&L | 97.2 | 89.1 | 91.6 | 100.0 | 76.0 | 80.9 |
| Hydra-MDP | C&L | 97.9 | 91.7 | 92.9 | 100.0 | 77.6 | 83.0 |
| DiffusionDrive | C&L | 98.2 | 96.2 | 94.7 | 100.0 | 82.2 | 88.1 |
| Ego-MLP | E | 93.0 | 77.3 | 83.6 | 100.0 | 62.8 | 65.6 |
| LAW (Perception-free) | C | 97.2 | 93.3 | 91.9 | 100.0 | 78.8 | 83.8 |
| **World4Drive (Ours)** | C | **98.2** | **96.8** | **94.3** | **99.8** | **81.1** | **87.0** |

**说明**: World4Drive 在闭合环 PDMS 指标上达到竞争性能（87.0），TTC 和 DAC 显著提升，表明空间感知和可行驶区域理解能力增强。

### Table 3: 消融实验

| Depth Prior | Semantic Prior | World Model | Intentions | L2 (m) ↓ | Collision (%) ↓ |
|:-----------:|:--------------:|:-----------:|:----------:|:--------:|:---------------:|
|             |                | ✓ |   | 0.61 | 0.30 |
|             |                | ✓ | ✓ | 0.55 | 0.25 |
| ✓ |                | ✓ | ✓ | 0.51 | 0.29 |
| ✓ | ✓ | ✓ |   | 0.49 | 0.26 |
| ✓ | ✓ |   | ✓ | 0.61 | 0.36 |
| ✓ | ✓ | ✓ | ✓ | **0.50** | **0.16** |

**说明**: 意图、深度先验、语义先验三者缺一不可。Row 4 vs 6 说明意图必须与世界模型耦合才能发挥最大效果（仅意图无世界模型时碰撞率高达 0.36）。

### Table 4: 不同驾驶条件性能

| Condition | World4Drive L2 ↓ | World4Drive Collision ↓ | LAW L2 ↓ | LAW Collision ↓ |
|-----------|:----------------:|:----------------------:|:--------:|:---------------:|
| All | **0.50** | **0.16** | 0.61 | 0.30 |
| Day | **0.47** | **0.16** | 0.56 | 0.26 |
| Night | 0.76 | **0.08** | 0.67 | 0.22 |
| Sunny | **0.50** | **0.18** | 0.58 | 0.29 |
| Rainy | 0.49 | **0.05** | 0.54 | 0.16 |

**说明**: 在夜晚和雨天等挑战条件下，World4Drive 碰撞率分别降低 63.7% 和 68.8%，归功于视觉基础模型的先验增强了光照和天气鲁棒性。

### Table 5: 不同驾驶操作性能

| Maneuver | World4Drive L2 ↓ | World4Drive Collision ↓ | LAW L2 ↓ | LAW Collision ↓ |
|----------|:----------------:|:----------------------:|:--------:|:---------------:|
| Left | **0.63** | **0.40** | 0.67 | 0.54 |
| Right | **0.69** | **0.20** | 0.71 | 0.23 |
| Straight | **0.48** | **0.14** | 0.58 | 0.29 |
| **All** | **0.50** | **0.16** | 0.61 | 0.30 |

### Table 6: 可扩展性消融

| ID | Backbone | Dimension | L2 (m) ↓ | Collision (%) ↓ |
|:--:|:--------:|:---------:|:--------:|:---------------:|
| 1 | ResNet-34 | 256 | 0.52 | 0.25 |
| 2 | ResNet-50 | 128 | 0.55 | 0.27 |
| 3 | ResNet-50 | 256 | **0.50** | **0.16** |
| 4 | ResNet-50 | 384 | **0.49** | **0.10** |
| 5 | ResNet-101 | 256 | **0.47** | **0.14** |

**说明**: World4Drive 在 backbone 和 hidden dimension 两个维度上都表现出良好的可扩展性，两种缩放策略都能有效提升性能。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| [[nuScenes]] | 1000 驾驶视频 | 多城市、多环境 | 开放环训练/测试 |
| [[NavSim]] | 1192 训练 + 136 测试场景 (OpenScene) | 闭合环评估，>100K keyframes | 闭合环测试 |

### 实现细节

**nuScenes Benchmark**:
- **Backbone**: ResNet-50
- **输入**: 6 路环视 360×640 分辨率
- **意图**: 3 种指令（左/右/直行），每种 6 条轨迹
- **优化器**: AdamW
- **Batch Size**: 8 (8× NVIDIA 3090 GPU)
- **学习率**: 5e-5
- **训练轮数**: 12 epochs

**NavSim Benchmark**:
- **Backbone**: ResNet-34
- **输入**: 前/左前/右前三视图拼接，256×1024
- **Batch Size**: 64 (8× NVIDIA 3090 GPU)
- **训练轮数**: 60 epochs
- **视觉基础模型**: Metric3D v2 (giant) + Grounded-SAM

### 可视化结果

World4Drive 在转弯场景中比 LAW 做出更安全的规划，世界模型选择器能够有效从多模态规划意图中选择最合理的轨迹。由于 World4Drive 不预测明确的感知结果，可视化中渲染了 GT 标注作为参考。

---

## 批判性思考

### 优点
1. **消除感知标注依赖**: 通过自监督隐空间对齐实现真正的 perception-free 规划，显著降低标注成本
2. **空间-语义先验的有效利用**: Metric3D v2 的深度先验 + Grounded-SAM 的语义先验在夜晚/雨天等困难条件下显著降低碰撞率（63.7%/68.8%）
3. **意图与隐世界模型耦合**: 相比 LAW 的单模态隐表示，多模态意图驱动的未来状态预测更符合驾驶不确定性
4. **良好可扩展性**: backbone 和 hidden dimension 两种缩放策略都能提升性能

### 局限性
1. **依赖外部视觉基础模型**: Metric3D v2 和 Grounded-SAM 作为固定先验引入，其自身局限可能成为瓶颈（如 Grounded-SAM 的开放词汇识别错误）
2. **隐空间可解释性差**: 相比显式感知方法，隐空间表示难以直接解释和调试
3. **与显式感知方法的差距**: L2 误差 0.49 vs SOTA 显式方法仍有约 2% 差距（文中承认"unavoidable gap"）
4. **仅在 nuScenes/NavSim 验证**: 真实自动驾驶场景的泛化性和闭环部署安全性尚未充分评估

### 潜在改进方向
1. 用更轻量的深度/语义先验模型替代 Metric3D v2 和 Grounded-SAM，降低推理成本
2. 引入可学习的先验融合机制替代固定权重，根据光照/天气自适应调整
3. 结合显式场景表示（如 occupancy）进行混合建模，兼顾可解释性和免标注优势

### 可复现性评估
- [x] 代码开源（https://github.com/ucaszyp/World4Drive）
- [ ] 预训练模型（未提及）
- [x] 训练细节完整
- [x] 数据集可获取（nuScenes, OpenScene）

---

## 关联笔记

### 基于
- [[LAW]]: 隐世界模型基线，World4Drive 在其基础上引入意图和多模态预测
- [[VADv2]]: 概率规划方法，启发了 World4Drive 的意图建模
- [[Metric3D v2]]: 提供 metric depth 先验
- [[Grounded-SAM]]: 提供开放词汇语义先验

### 对比
- [[UniAD]]: 需要感知标注的端到端基线，World4Drive 在不需标注下超越
- [[VAD]]: 向量化端到端方法，World4Drive 避免其感知标注依赖
- [[DiffusionDrive]]: 扩散模型规划方法，World4Drive 在 NavSim 闭合环上表现接近

### 方法相关
- [[隐空间世界模型]]: 核心方法，在隐空间而非像素空间预测未来
- [[多模态规划]]: 通过多意图生成多条轨迹
- [[自监督学习]]: 通过隐空间对齐实现感知标注无关训练

### 硬件/数据相关
- [[nuScenes]]: 开放环评估基准
- [[NavSim]]: 闭合环评估基准

---

## 速查卡片

> [!summary] World4Drive
> - **核心**: 用视觉基础模型增强的隐世界模型实现 perception-free 端到端规划
> - **方法**: Intention-aware Latent World Model + World Model Selector
> - **结果**: nuScenes L2 0.49 [↓18%], Collision 0.19 [↓46.7%], 训练收敛 3.75x 加速
> - **代码**: https://github.com/ucaszyp/World4Drive

---

*笔记创建时间: 2025-07-01*
