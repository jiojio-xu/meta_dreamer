---
title: "Enhance Sample Efficiency and Robustness of End-to-end Urban Autonomous Driving via Semantic Masked World Model"
method_name: "SEM2"
authors: [Zeyu Gao, Yao Mu, Chen Chen, Jingliang Duan, Ping Luo, Yanfeng Lu, Shengbo Eben Li]
year: 2022
venue: IEEE Transactions on Intelligent Transportation Systems (NeurIPS Deep RL Workshop 2022)
tags: [autonomous driving, world model, reinforcement learning, semantic mask, sample efficiency, robustness]
zotero_collection: ""
image_source: local
arxiv_html: https://arxiv.org/html/2210.04017
created: 2026-05-06
---

# 论文笔记：Enhance Sample Efficiency and Robustness of End-to-end Urban Autonomous Driving via Semantic Masked World Model

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Institute of Automation CAS / University of Hong Kong / Tsinghua University / University of Science and Technology Beijing |
| 日期 | October 2022 (v1), May 2024 (v4) |
| 项目主页 | - |
| 对比基线 | [[DreamerV2]], [[SAC]] |
| 链接 | [arXiv](https://arxiv.org/abs/2210.04017) |

---

## 一句话总结

> 在 [[DreamerV2|RSSM]] 中引入语义滤波器提取驾驶相关特征 + 多源数据采样器平衡场景分布，提升端到端自动驾驶的样本效率和鲁棒性。

---

## 核心贡献

1. **语义滤波器 (Semantic Filter)**: 在 [[RSSM]] 的隐空间中引入一个 MLP 滤波器，通过重建 [[语义BEV掩码]] 来提取驾驶相关特征，过滤掉云、雨、建筑等无关信息，提升对输入扰动的鲁棒性。
2. **多源数据采样器 (Multi-source Sampler)**: 将 replay buffer 分为 common/collision/outlane 三类，自适应调整各类数据采样比例，防止 corner case 下的模态崩塌。
3. **CARLA 实验验证**: 在 CARLA Town 3 复杂城市环境中，SEM2 在样本效率、驾驶成功率 (79.7% vs DreamerV2 51.0%) 和鲁棒性方面全面超越 SOTA。

---

## 问题背景

### 要解决的问题

端到端自动驾驶在复杂城市环境中的**样本效率低**和**对输入扰动鲁棒性差**的问题。

### 现有方法的局限

1. 基于 [[RSSM]] 的 [[DreamerV2]] 等世界模型虽然可以将高维观测压缩到隐空间，但隐状态中仍包含大量**驾驶无关信息**（天空、云、建筑、天气变化等），导致：
   - 低样本效率：模型浪费容量在无关信息上
   - 对输入扰动敏感：天气变化或传感器噪声会显著改变隐状态，影响策略
2. 训练数据分布**严重不平衡**：直行场景占比过高，转弯、近碰撞等 corner case 数据稀缺，导致对极端场景处理能力差。

### 本文的动机

如果能让世界模型学习**只关注驾驶相关特征**的隐状态转移动力学，同时通过平衡的 corner case 训练数据来增强模型对极端场景的适应能力，就能同时提升样本效率和鲁棒性。

---

## 方法详解

### 模型架构

SEM2 采用 **语义掩码世界模型** 架构，在 [[RSSM]] (DreamerV2) 基础上引入语义滤波器：

- **输入**: 前视相机图像 $o_t \in \mathbb{R}^{128\times128\times3}$ + 激光雷达点云 + 动作 $a_{t-1}$
- **Backbone**: CNN 编码器 (5层卷积) + GRU 循环网络
- **核心模块**: [[语义滤波器|Semantic Filter]] 用于提取 [[驾驶相关特征]]，[[语义BEV掩码]] 用于监督
- **输出**: 动作 $a_t$ (油门+转向)
- **总参数**: 未明确给出

### 核心模块

#### 模块1: 语义滤波器 (Semantic Filter)

**设计动机**: 利用 [[语义BEV掩码]] 重建作为监督信号，强制滤波器学习只保留与驾驶任务相关的隐特征。

**具体实现**:
- 输入为 [[RSSM]] 的隐状态 $h_t$ 和 $z_t$，输出为过滤后的特征 $s^m_t = \{h^m_t, z^m_t\}$
- 2层 MLP (1024维, ELU激活) + 解耦头 (FC head 用于确定性状态 + categorical head 用于随机状态)
- 过滤特征用于重建语义掩码和预测奖励，形成信息瓶颈

#### 模块2: 多源数据采样器 (Multi-source Sampler)

**设计动机**: 针对数据分布不平衡问题，将 replay buffer 分类管理并自适应调整采样比例。

**具体实现**:
- 划分三个 replay buffer：
  - **Common buffer**: 正常结束的 episode
  - **Collision buffer**: 发生碰撞的 episode 末尾 $4\times L$ 步
  - **Outlane buffer**: 驶出车道的 episode 末尾 $4\times L$ 步
- 自适应数据分布调整（每 20,000 步评估后更新）：
  - $P_{cor} = r_{suc} \times P_{maxcor}$，其中 $P_{maxcor}=0.5$
  - $P_{com} = 1 - P_{cor}$
  - $P_{col} = \frac{r_{col}}{r_{col}+r_{out}} P_{cor}$，$P_{out} = \frac{r_{out}}{r_{col}+r_{out}} P_{cor}$
- 每个 batch 从三个 buffer 分别采样，batch size $B=16$，序列长度 $L=16$

### 整体流程

SEM2 学习过程分为两个阶段：

1. **世界模型学习**: 使用多源数据采样器采样 batch，通过最大化变分下界来联合优化 RSSM + 语义滤波器 + 各预测器
2. **行为学习**:
   - 从后验状态开始，通过世界模型在隐空间展开 $I=8$ 步想象轨迹
   - Actor-Critic 框架通过 [[TD-lambda]] 目标函数优化策略
   - Actor 以过滤特征 $s^m_t$ 为输入，Critic 估计状态价值

---

## 关键公式

### 公式1: [[RSSM|变分下界]]

$$
\begin{aligned}
\ln p(o_{1:T}, m_{1:T}, r_{1:T})
&\geq \mathcal{L}(o_{1:T}, m_{1:T}, r_{1:T}; \phi) \\
&= \mathbb{E}_{h_{1:T}, z_{1:T} \sim q_\phi, s^m_{1:T} \sim S_\phi}
\Bigg[ \sum_{t=1}^T \Big(
\underbrace{-\ln p_\phi(o_t | h_t, z_t)}_{\text{observation loss}} \\
&\qquad + \underbrace{-\ln p_\phi(m_t | s^m_t)}_{\text{mask loss}}
+ \underbrace{-\ln p_\phi(r_t | s^m_t)}_{\text{reward loss}} \\
&\qquad + \underbrace{\text{KL}[q_\phi(z_t | h_t, o_t) \| p_\phi(z_t | h_t)]}_{\text{KL loss}}
\Big) \Bigg]
\end{aligned}
$$

**含义**: SEM2 的联合训练目标函数，最大化观测、语义掩码、奖励的对数似然下界。

**符号说明**:
- $o_t$: 时刻 $t$ 的传感器观测（相机+激光雷达）
- $m_t$: 语义 BEV 掩码（道路、路径、周围车辆、自车状态）
- $r_t$: 环境奖励
- $h_t$: GRU 确定性隐状态
- $z_t$: 随机隐状态（32个 one-hot categorical 分布）
- $s^m_t = S_\phi(h_t, z_t)$: 语义滤波器提取的驾驶相关特征
- $\phi$: 模型参数

### 公式2: SEM2 模型组件

$$
\begin{aligned}
\text{Recurrent model:} &\quad h_t = f_\phi(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{Representation model:} &\quad z_t \sim q_\phi(z_t | h_t, o_t) \\
\text{Transition predictor:} &\quad \hat{z}_t \sim p_\phi(\hat{z}_t | h_t) \\
\text{Semantic filter:} &\quad s^m_t \sim S_\phi(s^m_t | h_t, z_t) \\
\text{Mask predictor:} &\quad \hat{m}_t \sim p_\phi(\hat{m}_t | s^m_t) \\
\text{Observation predictor:} &\quad \hat{o}_t \sim p_\phi(\hat{o}_t | h_t, z_t) \\
\text{Reward predictor:} &\quad \hat{r}_t \sim p_\phi(\hat{r}_t | s^m_t)
\end{aligned}
$$

**含义**: SEM2 的七个神经网络组件及其输入输出关系。语义滤波器从原始隐特征中提取驾驶相关特征，并用于掩码重建和奖励预测。

### 公式3: [[TD-lambda|Actor-Critic 目标函数]]

$$
\begin{aligned}
L(\varphi) &= \mathbb{E}_{p_\phi, \pi_\theta}
\left[ \sum_{t=1}^{I-1} \frac{1}{2} \left\| v_\varphi(\hat{s}^m_t) - V^\lambda_t \right\|^2 \right] \\
L(\theta) &= \mathbb{E}_{p_\phi, \pi_\theta}
\left[ \sum_{t=1}^{I-1} \left( V^\lambda_t - \eta H[a_t | \hat{s}^m_t] \right) \right] \\
V^\lambda_t &=
\begin{cases}
\hat{r}_t + \hat{\gamma}_t \left( (1-\lambda)v_\varphi(\hat{s}^m_{t+1}) + \lambda V^\lambda_{t+1} \right) & \text{if } t < I \\
v_\varphi(\hat{s}^m_I) & \text{if } t = I
\end{cases}
\end{aligned}
$$

**含义**: Critic 通过 TD-lambda 目标学习价值函数，Actor 最大化 TD-lambda 回报并加入熵正则项鼓励探索。

**符号说明**:
- $I=8$: 想象轨迹长度
- $\lambda=0.95$: TD-lambda 参数
- $\eta=10^{-4}$: 熵正则系数
- $v_\varphi$: Critic 价值网络
- $\pi_\theta$: Actor 策略网络

### 公式4: [[Reward Function|CARLA 奖励函数]]

$$
r = 200 r_{col} + v_{lon} + 10 r_{fast} + r_{out} - 5\alpha^2 + 0.2 r_{lat} + r_{cte} + 10 r_{safe} - 0.1
$$

**含义**: CARLA 环境中的综合奖励函数，涵盖碰撞惩罚、纵向速度奖励、偏离车道惩罚、舒适性惩罚和安全距离奖励。

**符号说明**:
- $r_{col}$: 碰撞指示 (碰撞=-1)
- $v_{lon}$: 纵向速度 (m/s)
- $r_{fast}$: 超速惩罚 (>8m/s 时=-1)
- $r_{out}$: 驶出车道惩罚 (CTE>2m 时=-1)
- $\alpha$: 转向角 (弧度)，用于平滑性惩罚
- $r_{lat}$: 横向加速度舒适性惩罚
- $r_{cte}$: 横向跟踪误差惩罚
- $r_{safe}$: 前车安全距离惩罚

---

## 关键图表

### Figure 1: RSSM 结构

![RSSM Structure](assets/sem2_fig1_rssm.png)

**说明**: [[RSSM]] 的结构，隐状态 $s_t$ 分为确定性变量 $h_t$ 和随机变量 $z_t$，通过确定路径和随机路径组合来学习历史信息并建模随机动力学。

### Figure 2: SEM2 整体架构

![SEM2 Overview](assets/sem2_fig2_overview.png)

**说明**: SEM2 的整体架构。输入 $o_t$ 通过 CNN 编码器和 GRU 得到隐状态 $(h_t, z_t)$。原始特征用于重建观测，语义滤波器提取驾驶相关特征 $s^m_t$，用于重建语义 BEV 掩码 $\hat{m}_t$ 和预测奖励 $\hat{r}_t$。

### Figure 3: 语义滤波器工作流程

![Semantic Filter](assets/sem2_fig3_semantic_filter.png)

**说明**: 语义滤波器是一个两层 MLP，输入为 $(h_t, z_t)$ 的拼接，输出通过 FC head 和 categorical head 分别输出确定性和随机性的过滤特征。

### Figure 4: 多源数据采样器

![Multi-source Sampler](assets/sem2_fig4_multisource_sampler.png)

**说明**: 除 common replay buffer 外，额外维护 collision buffer 和 outlane buffer 保存 corner case 数据。每次训练迭代从三个 buffer 分别采样组成 batch。

### Figure 5: 隐空间想象过程

![Latent Imagination](assets/sem2_fig5_latent_imagination.png)

**说明**: SEM2 在隐空间展开想象轨迹，从后验状态开始，通过世界模型预测未来隐状态、过滤特征、动作和奖励，用于 Actor-Critic 更新。

### Figure 6: CARLA Town 3 地图

![Town 3 Map](assets/sem2_fig6_town3_map.png)

**说明**: CARLA Town 3 的鸟瞰图，包含隧道、交叉路口、环岛、弯道等复杂城市路况。

### Figure 7: 多源数据采集

![Data Collection](assets/sem2_fig7_data_collection.png)

**说明**: 异常结束的 episode 数据被分类到 collision 和 outlane replay buffer 中，用于多源训练。

### Figure 8: 评估曲线

![Evaluating Curves](assets/sem2_fig8_evaluating_curves.png)

**说明**: SAC、DreamerV2、SEM2 w/o multi-source、SEM2 在 Town 3 上的平均回报评估曲线。SEM2 样本效率最高，最终回报最大（约 2700 vs DreamerV2 约 1650）。

### Figure 9: 选定交叉路口

![Selected Intersection](assets/sem2_fig9_intersection.png)

**说明**: 用于 selected road sections 测试的交叉路口鸟瞰图。

### Figure 10: 不同天气 + 椒盐噪声的鲁棒性测试

![Robustness 1](assets/sem2_fig10_robustness_1.png)

![Robustness 2](assets/sem2_fig10_robustness_2.png)

![Robustness 3](assets/sem2_fig10_robustness_3.png)

**说明**: 在不同天气条件（clear noon, hard rain noon, wet sunset）下加入椒盐噪声的测试。左侧为 CARLA 截图，中间为相机输入，右侧为隐状态热力图。可以看到 SEM2 的过滤特征在不同天气下变化很小（蓝色热力图差异小），而 DreamerV2 的特征变化明显，说明语义滤波器能有效过滤天气相关干扰。

### Figure 11: 语义滤波器消融研究

![Semantic Filter Ablation](assets/sem2_fig11_semantic_ablation.png)

**说明**: 语义滤波器和表示形式的消融研究。使用 one-hot 离散表示比 Gaussian 连续表示更好；语义滤波器对性能提升至关重要，而仅添加 mask predictor（不接滤波器）对提升性能帮助不大。

### Figure 12: 多源数据分布消融

![Multi-source Distribution Ablation](assets/sem2_fig12_multisource_ablation.png)

**说明**: 不同多源数据分布的评估曲线。自适应 (adaptive) 分布和 25%、50% 固定 corner 数据分布都能提升性能，75% 固定 corner 数据因普通数据不足导致性能下降。

### Figure 13: 复杂城市环境中的驾驶案例

![Straight](assets/sem2_fig13_straight.png)
![Curve](assets/sem2_fig13_curve.png)
![Vehicle Following](assets/sem2_fig13_following.png)
![Intersection](assets/sem2_fig13_intersection.png)

**说明**: SEM2 在不同道路场景下的表现。每行从左到右：激光雷达输入、相机输入、语义掩码（上行为 GT，下行为重建）。涵盖直线、弯道、跟车、交叉路口四种典型场景。

### Table 1: 随机路段驾驶性能

| Algorithm | Success rate | Collision rate | Outlane rate | Incomplete rate | Avg driving distance |
|-----------|-------------|---------------|-------------|-----------------|-------------------|
| SAC | 18.0 +/- 1.0% | 8.0 +/- 1.0% | 33.0 +/- 3.0% | 41.0 +/- 3.0% | 55.5 +/- 4.2m |
| DreamerV2 | 51.0 +/- 2.9% | 29.0 +/- 5.9% | 19.3 +/- 3.9% | 0.7 +/- 0.5% | 209.1 +/- 10.5m |
| SEM2 w/o multi-source | 64.7 +/- 2.9% | 26.3 +/- 1.3% | 8.0 +/- 2.9% | 1.0 +/- 1.0% | 234.4 +/- 19.0m |
| **SEM2** | **79.7 +/- 2.6%** | **14.3 +/- 3.3%** | **5.3 +/- 0.5%** | **0.3 +/- 0.5%** | **243.5 +/- 3.2m** |

**说明**: SEM2 在随机路段测试中以 79.7% 的成功率全面超越 DreamerV2 (51.0%) 和 SAC (18.0%)，碰撞率和驶出率也显著降低。

### Table 2: 选定交叉路口驾驶性能

| Algorithm | Success rate | Collision rate | Outlane rate | Incomplete rate | Avg driving distance |
|-----------|-------------|---------------|-------------|-----------------|-------------------|
| DreamerV2 | 71.0 +/- 5.7% | 29.0 +/- 5.7% | 0.0 +/- 0.0% | 0.0 +/- 0.0% | 55.5 +/- 2.7m |
| SEM2 w/o multi-source | 90.3 +/- 4.1% | 9.7 +/- 4.1% | 0.0 +/- 0.0% | 0.0 +/- 0.0% | 67.8 +/- 1.6m |
| **SEM2** | **96.7 +/- 1.7%** | **3.3 +/- 1.7%** | **0.0 +/- 0.0%** | **0.0 +/- 0.0%** | **70.8 +/- 0.3m** |

**说明**: 在特定交叉路口测试中，SEM2 达到 96.7% 的成功率，碰撞率仅 3.3%，而 DreamerV2 碰撞率高达 29.0%。

### Table 3: 不同天气 + 椒盐噪声下的平均回报

| Algorithm | Clear Noon | Hard Rain Noon | Wet Sunset |
|-----------|-----------|---------------|-----------|
| SAC | 534.9 +/- 122.3 | 436.8 +/- 95.1 (-18.3%) | 461.1 +/- 105.5 (-13.8%) |
| DreamerV2 | 1655.9 +/- 314.8 | 1435.1 +/- 255.0 (-13.3%) | 1390.4 +/- 338.6 (-16.0%) |
| SEM2 w/o multi-source | 2017.1 +/- 127.1 | 2081.1 +/- 176.4 (+3.9%) | 2098.2 +/- 163.5 (+4.9%) |
| **SEM2** | **2719.1 +/- 158.4** | **2757.6 +/- 156.0 (+1.4%)** | **2775.9 +/- 120.2 (+2.1%)** |

**说明**: 在未见过的天气条件 + 椒盐噪声下，SEM2 的平均回报不仅没有下降反而略有上升（+1.4%~+2.1%），而 DreamerV2 下降 13-16%，SAC 下降 14-18%。这说明语义滤波器有效过滤了视觉干扰信息。

### Table 4: 不同制动效率下的平均回报 (Hard Rain + 椒盐噪声)

| Algorithm | 100% | 90% | 80% | 70% |
|-----------|------|-----|-----|-----|
| SAC | 436.5 +/- 95.1 | 473.6 +/- 96.3 (+8.0%) | 482.2 +/- 90.7 (+9.9%) | 501.1 +/- 91.9 (+14.0%) |
| DreamerV2 | 1435.1 +/- 255.0 | 1444.9 +/- 299.9 (+0.1%) | 1386.5 +/- 256.0 (-3.3%) | 1384.5 +/- 264.1 (-3.6%) |
| SEM2 w/o multi-source | 2081.1 +/- 176.4 | 2046.4 +/- 221.6 (-1.6%) | 1858.2 +/- 233.9 (-10.7%) | 1790.5 +/- 139.3 (-14.0%) |
| **SEM2** | **2757.6 +/- 156.0** | **2729.8 +/- 179.1 (-1.0%)** | **2681.4 +/- 118.9 (-2.7%)** | **2700.9 +/- 171.7 (-2.1%)** |

**说明**: 在恶劣天气下降低制动效率测试鲁棒性。SEM2 在制动效率从 100% 降至 70% 时仅下降 2.1%，而 SEM2 w/o multi-source 下降 14.0%，说明多源数据训练对保持安全跟车距离至关重要。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| CARLA Town 3 | 300,000 环境步 / trial | 复杂城市环境（隧道、环岛、交叉路口等） | 训练 + 评估 |

### 实现细节

- **观测**: 相机 128x128x3 (110 FOV) + 64线激光雷达 (50m 范围)
- **Backbone**: CNN 编码器 5 层卷积 [(32,4,2), (64,4,2), (128,4,2), (256,4,2), (256,4,2)]
- **GRU**: 200 units
- **隐状态**: $z_t \in \mathbb{R}^{32} \times 32$ (categorical), $h_t \in \mathbb{R}^{2048}$
- **语义滤波器**: 2层MLP, 1024维, ELU激活
- **优化器**: AdamW
- **学习率**: 世界模型 $3\times10^{-5}$, actor-critic $1\times10^{-5}$
- **Batch Size**: 16 (序列长度 16)
- **想象长度**: 8 步
- **硬件**: NVIDIA RTX 4090 + Intel i7-13700KF
- **Discount**: $\gamma=0.99$
- **TD-$\lambda$**: $\lambda=0.95$
- **熵系数**: $\eta=10^{-4}$
- **最大 corner 数据比例**: $P_{maxcor}=0.5$
- **评估间隔**: 每 20,000 步评估 30 episodes
- **每 trial**: 300,000 环境步, 3 trials 取平均

### 可视化结果

- 语义掩码重建准确，语义滤波器有效过滤天气和建筑物等无关信息
- 隐状态热力图显示 SEM2 在不同天气下特征变化极小，DreamerV2 变化显著
- 四类驾驶场景（直行、弯道、跟车、交叉路口）均能正确处理

---

## 批判性思考

### 优点

1. **创新性**: 在 [[DreamerV2|RSSM]] 中引入语义滤波器的思路简洁有效，通过语义掩码重建提供强监督信号，解决了世界模型隐空间包含无关信息的核心问题
2. **实验全面性**: 在随机路段、选定路段、不同天气、椒盐噪声、制动效率退化等多种条件下进行了充分的对比和消融实验，验证了各组件的贡献
3. **多源采样设计合理**: 自适应调整 corner case 数据比例的设计很实用，避免手动调参的麻烦，而且固定比例实验也验证了自适应的合理性

### 局限性

1. **依赖模拟器 GT**: 语义 BEV 掩码 $m_t$ 直接从 CARLA 模拟器获取，无法直接应用于真实世界，限制了方法的泛化性
2. **计算开销**: 需要同时编码和重建 lidar + camera + 语义掩码三种输入，训练成本较高
3. **CARLA 限界**: 仅在 Town 3 一个地图上验证，泛化性存疑；Town3 虽然复杂但仍是人工设计的城市环境，与真实世界的多样性有差距
4. **缺少代码开源**: 论文未提供代码和预训练模型，复现困难
5. **Causality 问题**: 语义滤波器通过重建掩码来学习"驾驶相关特征"，但重建损失无法保证学到的真正是因果关系而非相关性

### 潜在改进方向

1. 用 [[SAM]] 等预训练分割模型替代模拟器 GT，迁移到真实驾驶场景
2. 将语义滤波器的概念扩展到时序预测任务，例如 [[world model]] 中的多步预测一致性约束
3. 结合 [[Diffusion World Model]] 在像素空间做更精细的预测和规划
4. 在更多地图和真实驾驶数据集（如 [[nuScenes]]）上验证

### 可复现性评估

- [ ] 代码开源
- [ ] 预训练模型
- [x] 训练细节完整
- [x] 数据集可获取 (CARLA 开源)

---

## 关联笔记

### 基于
- [[DreamerV2]]: SEM2 以 RSSM 为 backbone，叠加语义滤波器
- [[World Model]]: 隐空间世界模型范式的基础
- [[SAC]]: 作为无模型 RL baseline 对比

### 对比
- [[DreamerV2]]: 世界模型基线，无语义滤波，隐状态含无关信息
- [[World on Rails]]: 另一种自动驾驶世界模型方法
- [[MILE]]: 端到端自驾的 model-based IL 方法

### 方法相关
- [[Semantic Filter]]: 核心创新，提取驾驶相关特征
- [[RSSM]]: 循环状态空间模型基础架构
- [[VAE]]: 训练目标本质上是序列 VAE 的变分下界
- [[TD-lambda]]: Actor-Critic 中的价值估计方法

### 硬件/数据相关
- [[CARLA]]: 实验平台，Town 3 地图
- [[Lidar]]: 64线，50m范围
- [[BEV]]: 鸟瞰视角的语义掩码

---

## 速查卡片

> [!summary] SEM2: Semantic Masked World Model
> - **核心**: 在 RSSM 中引入语义滤波器 + 多源数据采样器
> - **方法**: 通过重建语义 BEV 掩码训练滤波器，过滤驾驶无关信息；分类 replay buffer 自适应平衡场景分布
> - **结果**: CARLA Town 3 上 79.7% 成功率 (DreamerV2 51.0%)，鲁棒性显著提升
> - **代码**: 未开源

---

*笔记创建时间: 2026-05-06*
