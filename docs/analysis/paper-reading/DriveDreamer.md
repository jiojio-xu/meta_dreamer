---
title: "DriveDreamer: Towards Real-world-driven World Models for Autonomous Driving"
method_name: "DriveDreamer"
authors: [Xiaofeng Wang, Zheng Zhu, Guan Huang, Xinze Chen, Jiagang Zhu, Jiwen Lu]
year: 2023
venue: "arXiv Preprint (GigaAI / Tsinghua)"
tags: [world-model, autonomous-driving, diffusion-model, video-generation, controllable-generation, nuScenes]
image_source: online
arxiv_html: https://ar5iv.labs.arxiv.org/html/2309.09777
created: 2026-04-28
---

# 论文笔记：DriveDreamer: Towards Real-world-driven World Models for Autonomous Driving

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | GigaAI, Tsinghua University |
| 日期 | Sep 2023 |
| 项目主页 | https://drivedreamer.github.io |
| 对比基线 | [[DriveGAN]], [[GAIA-1]], [[MILE]] |
| 链接 | [arXiv](https://arxiv.org/abs/2309.09777) |

---

## 一句话总结

> DriveDreamer 首个基于真实驾驶数据的世界模型，利用结构化交通条件引导的扩散模型生成可控驾驶视频和驾驶策略。

---

## 核心贡献

1. **首个真实驾驶世界模型**: 首个完全从真实驾驶场景构建的世界模型，能联合生成高质量驾驶视频和合理驾驶策略
2. **Autonomous-driving Diffusion Model (Auto-DM)**: 引入结构化交通条件 (HDMap + 3D Box) 引导的扩散模型，显著提升采样效率和场景理解
3. **两阶段训练管线**: 第一阶段学习交通结构约束理解，第二阶段通过视频预测建立世界模型的预测能力

---

## 问题背景

### 要解决的问题
从真实驾驶数据构建世界模型，实现可控的驾驶视频生成和驾驶策略预测。

### 现有方法的局限
- 传统世界模型（Dreamer, MILE）主要在仿真环境中验证，缺乏真实驾驶场景的复杂性
- 生成式视频模型缺乏对交通结构约束的理解
- DriveGAN 虽能关联动作与像素，但不利用结构化交通信息

### 本文的动机
利用扩散模型的强大生成能力和结构化交通信息（HDMap, 3D Box）作为条件，构建可理解、可预测、可交互的真实驾驶世界模型。

---

## 方法详解

### 模型架构

DriveDreamer 采用 **Auto-DM + ActionFormer** 双模块架构：
- **输入**: 参考帧 $I_0$ + HDMap $H_0$ + 3D Box $B_0$ + 文本 prompt + 动作序列
- **Auto-DM**: 基于 [[Stable Diffusion|Stable Diffusion v1.4]] 的驾驶扩散模型
- **ActionFormer**: 基于自注意力和 GRU 的动作条件预测器
- **输出**: 未来驾驶视频 $\hat{I}_{i=0}^{N-1}$ + 未来驾驶动作 $\hat{A}_{i=N}^{N+M}$

### 核心模块

#### 模块1: Auto-DM (Autonomous-driving Diffusion Model)

**设计动机**: 利用 [[Diffusion Model|扩散模型]] 的强大生成能力，结合结构化交通条件压缩搜索空间

**具体实现**:
- 空间对齐条件 $H$ (HDMap) 通过卷积编码后与噪声 latent 拼接
- 位置条件 $B$ (3D Box) 通过 Fourier 嵌入 + gated self-attention 注入
- 文本条件通过 cross-attention 控制 style（天气、时间）
- 时序注意力层确保帧间一致性
- 基于 [[Stable Diffusion]] v1.4，冻结原始参数，仅训练新增条件编码层

#### 模块2: ActionFormer

**设计动机**: 基于驾驶动作迭代预测未来交通结构条件，实现环境交互

**具体实现**:
- 初始结构条件编码为 1D latent，经 self-attention 聚合为 hidden state $\mathbf{h}_0$
- Cross-attention 关联 hidden state 与驾驶动作
- 潜变量 $\mathbf{s}_t$ 参数化为高斯分布
- [[GRU]] 迭代更新 hidden state: $\mathbf{h}_{t+1} = \mathcal{F}_{\text{GRU}}(\mathbf{h}_t, \mathbf{s}_t)$
- 在特征级预测未来结构条件（非像素级），更鲁棒

---

## 关键公式

### 公式1: [[Diffusion Model|Auto-DM 噪声预测损失]]

$$
\min_{\phi}\mathcal{L}=\mathbb{E}_{\mathcal{Z}_0,\epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I}),t,c}\left[\|\epsilon-\epsilon_{\phi}(\mathcal{Z}_t,t,c)\|_{2}^{2}\right]
$$

**含义**: 标准扩散模型去噪损失，$\phi$ 为 gated self-attention、temporal attention、cross-attention 的可训练参数

**符号说明**:
- $\mathcal{Z}_t$: 加噪后的 latent 特征
- $\epsilon$: 添加的噪声
- $c$: 条件输入（HDMap, 3D Box, 文本）

### 公式2: 位置条件嵌入

$$
H^{p}=\mathcal{F}_{\alpha}([C_{e},\text{Fourier}(B)])
$$

**含义**: 将 3D Box 条件编码为位置嵌入，通过 Fourier 嵌入处理坐标，CLIP 嵌入处理类别

**符号说明**:
- $\mathcal{F}_{\alpha}$: MLP 层
- $C_{e}$: CLIP 嵌入的 box 类别特征
- $\text{Fourier}(\cdot)$: Fourier 位置编码

### 公式3: Gated Self-Attention 融合

$$
v=v+\text{tanh}(\eta)\cdot\text{TS}(\mathcal{F}_{s}([v,H^{p}]))
$$

**含义**: 通过可学习门控参数 $\eta$ 控制位置条件对视觉特征的影响程度

**符号说明**:
- $v$: UNet 视觉特征
- $\eta$: 可学习标量门控
- $\text{TS}(\cdot)$: token selection 操作

### 公式4: ActionFormer 潜变量参数化

$$
\mathbf{s}_t\sim\mathcal{N}\left(\mu_\theta(\mathcal{F}_{ca}(\mathbf{h}_t,A_t)),\sigma_\theta(\mathcal{F}_{ca}(\mathbf{h}_t,A_t))\boldsymbol{I}\right)
$$

**含义**: 驾驶动作通过 cross-attention 影响潜变量分布

### 公式5: 联合概率分解（世界模型生成模型）

$$
p(I_{0:T},A_{0:T+N},\mathbf{h}_{0:T},\mathbf{s}_{0:T-1}) = p(I_{1:T},A_{T:T+N}\mid\mathbf{h}_{0:T},\mathbf{s}_{0:T-1},A_{0:T-1},I_0) \prod_{t=0}^{T}p(\mathbf{h}_t,\mathbf{s}_t\mid\mathbf{h}_{t-1},\mathbf{s}_{t-1},A_t)
$$

**含义**: 联合概率分解为视频/动作预测和状态转移两部分

### 公式6: 变分下界

$$
\log p(I_{1:T},A_{T:T+N}) \geq \mathbb{E}_{q}\left[\underbrace{\log p(I_{1:T}\mid\cdots)}_{\text{video prediction}} + \underbrace{\log p(A_{T:T+N}\mid\cdots)}_{\text{action prediction}}\right]
$$

**含义**: 简化的变分下界（省略 KL 项），经验发现与完整版效果相当

---

## 关键图表

### Figure 1: Overview / 多模态生成能力

![Figure 1](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x1.png)

**说明**: DriveDreamer 的核心能力展示：结构化条件可控视频生成、动作条件未来预测、动作策略生成。

### Figure 2: Two-stage Training Pipeline

![Figure 2](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x2.png)

**说明**: 两阶段训练流程。第一阶段 Step 1: 单帧结构条件生成图像；Step 2: 多帧视频生成。第二阶段: 视频预测 + 动作交互。

### Figure 3: Overall Framework

![Figure 3](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x3.png)

**说明**: DriveDreamer 整体架构。ActionFormer 预测未来结构条件 → Auto-DM 生成视频 → 动作解码器预测未来动作。

### Figure 4: Auto-DM Architecture

![Figure 4](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x4.png)

**说明**: Auto-DM 的三种条件注入方式：空间对齐条件（concatenation）、位置条件（gated self-attention）、文本条件（cross-attention）+ 时序注意力。

### Figure 5: ActionFormer Architecture

![Figure 5](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x5.png)

**说明**: ActionFormer 结构：初始条件编码 → self-attention → cross-attention 关联动作 → GRU 迭代更新 → 解码未来结构条件。

### Figure 6: Multi-view Generation

![Figure 6](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x6.png)

**说明**: 多视角图像生成结果，展示多视角一致性（红框和黄圈标注区域）。

### Figure 7: Multi-view Architecture Comparison

![Figure 7](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x7.png)

**说明**: 视频生成 vs 多视角图像生成 vs 多视角视频生成的架构对比。

### Figure 8: Multi-view Video Visualization

![Figure 8](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x8.png)

**说明**: 生成的多视角视频可视化，展示视角一致性和时序一致性。

### Figure 9: Structured Condition Generation

![Figure 9](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x9.png)

**说明**: 结构化交通条件 (HDMap + 3D Box) 引导的驾驶视频生成，可通过文本 prompt 调整天气和光照。

### Figure 10: Action-conditioned Future Generation

![Figure 10](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x10.png)

**说明**: 不同驾驶动作（左转/右转）生成不同未来视频，展示世界模型的交互能力。

### Figure 11: Action Prediction Visualization

![Figure 11](https://ar5iv.labs.arxiv.org/html/2309.09777/assets/x11.png)

**说明**: 预测的未来驾驶动作可视化，与 ground truth 对比展示合理性。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| nuScenes | 700 训练 / 150 验证视频 | 6 环视相机, 12Hz, ~20s/视频, ~1M 帧 | 训练+验证 |

### 实现细节

- **基础模型**: Stable Diffusion v1.4（冻结原始参数）
- **优化器**: AdamW, lr=5e-5
- **Step 1**: 40 epochs, batch=16
- **Step 2**: 10 epochs, batch=1, N=32 帧, 448x256
- **第二阶段**: 预测 16 帧视频 + 16 步未来动作, 10 epochs, batch=1
- **硬件**: A800 GPUs
- **图像分辨率**: 448x256（标准）/ 768x448（高分辨率合成数据）

### Table 1: 合成数据增强 3D 检测

| Method | Resolution | Data | mAP | NDS |
|--------|-----------|------|-----|-----|
| FCOS3D | 1600x900 | w/o synthetic | 30.2 | 38.1 |
| FCOS3D | 1600x900 | w/ 4K synthetic | 30.9 (+0.7) | 38.3 (+0.2) |
| BEVFusion | 704x256 | w/o synthetic | 32.8 | 37.6 |
| BEVFusion | 704x256 | w/ 4K synthetic | 35.8 (+3.0) | 39.5 (+1.9) |

**说明**: 生成的合成数据显著提升 3D 检测性能，BEVFusion 的 mAP 提升 3.0。

### Table 2: 视频生成质量

| Methods | 1st-stage | 2nd-stage | FID | FVD |
|---------|----------|----------|-----|------|
| DriveGAN | - | - | 27.8 | 390.8 |
| DriveDreamer | | | 15.9 | 363.3 |
| DriveDreamer | ✓ | | 15.3 | 349.6 |
| DriveDreamer | ✓ | ✓ | 14.9 | 340.8 |

**关键发现**: 两阶段训练逐步提升生成质量，ActionFormer 进一步改善结果。

### Table 3: 开环规划性能

| Method | Visual | Action | L2 Avg. (m) | Col. Avg. (%) |
|--------|--------|--------|-------------|---------------|
| ST-P3 | ✓ | | 2.11 | 0.71 |
| UniAD | ✓ | | 1.65 | 0.31 |
| AD-MLP | | ✓ | 0.29 | 0.19 |
| VAD | ✓ | ✓ | 0.37 | 0.14 |
| DriveDreamer | ✓ | ✓ | 0.29 | 0.15 |

**说明**: DriveDreamer 的 L2 误差仅 0.29m，碰撞率相对 AD-MLP 降低 21%。

---

## 批判性思考

### 优点
1. 首个基于真实驾驶数据（nuScenes）的世界模型，实用价值高
2. 结构化交通条件（HDMap + 3D Box）引导的生成质量高且可控
3. 两阶段训练策略合理，先理解结构再预测未来
4. 同时支持视频生成和动作预测，功能全面

### 局限性
1. 依赖 nuScenes 标注的 HDMap 和 3D Box 作为条件，实际部署需额外感知模块
2. 未进行闭环驾驶评估（仅在开环规划上测试）
3. 扩散模型推理速度慢，无法实时运行
4. 视频长度有限（16 帧），长期预测能力未验证

### 潜在改进方向
1. 结合更高效的扩散采样方法（如 DDIM、LCM）加速推理
2. 引入闭环评估和强化学习训练策略
3. 端到端集成感知和世界模型

### 可复现性评估
- [ ] 代码开源
- [ ] 预训练模型
- [x] 训练细节完整
- [x] 数据集可获取（nuScenes）

---

## 关联笔记

### 基于
- [[Stable Diffusion]]: Auto-DM 的基础扩散模型
- [[ControlNet]]: 条件控制生成的设计灵感
- [[MILE]]: 同为驾驶世界模型，基于 [[RSSS|RSSM]] 而非扩散模型

### 对比
- [[GAIA-1]]: 同期驾驶世界模型，使用自回归 Transformer 而非扩散模型
- [[DriveGAN]]: 前作，GAN-based 驾驶视频生成

### 方法相关
- [[Diffusion Model]]: 核心生成方法
- [[Bird's-Eye View|BEV]]: HDMap 和结构化条件的表示空间

---

## 速查卡片

> [!summary] DriveDreamer
> - **核心**: 首个真实驾驶世界模型，结构化交通条件引导的扩散模型
> - **方法**: Auto-DM (SD v1.4 + HDMap/3DBox/Text 条件) + ActionFormer (GRU 预测未来结构)
> - **结果**: FID 14.9, 规划 L2 0.29m, 合成数据提升 BEVFusion mAP +3.0
> - **数据**: nuScenes, ~1M 帧

---

*笔记创建时间: 2026-04-28*
