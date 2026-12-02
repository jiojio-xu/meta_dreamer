---
title: "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels"
method_name: "LeWorldModel (LeWM)"
authors: [Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero]
year: 2026
venue: "arXiv Preprint (Mila / NYU / Samsung SAIL / Brown University)"
tags: [world-model, JEPA, SIGReg, latent-planning, model-based-RL, autonomous-control, physical-probing, violation-of-expectation]
image_source: online
arxiv_html: https://ar5iv.labs.arxiv.org/html/2603.19312
created: 2026-04-28
---

# 论文笔记：LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Mila & Universite de Montreal, NYU, Samsung SAIL, Brown University |
| 日期 | Mar 2026 |
| 对比基线 | [[DINO-WM]], [[PLDM]], [[DreamerV3]], [[TD-MPC2]] |
| 链接 | [arXiv](https://arxiv.org/abs/2603.19312) |

---

## 一句话总结

> LeWorldModel (LeWM) 首个仅用两项损失（预测 + [[SIGReg]]）从原始像素端到端稳定训练的 JEPA 世界模型，15M 参数单 GPU 可训练，规划速度比 [[DINO-WM]] 快 48 倍。

---

## 核心贡献

1. **极简训练目标**: 仅两项损失（MSE 预测 + [[SIGReg]] 正则化），唯一有效超参 $\lambda$，无需 stop-gradient / EMA / 预训练编码器
2. **高效规划**: 15M 参数单 GPU 训练几小时，规划速度比 [[DINO-WM]] 快 48 倍，比 [[PLDM]] 的六项 VICReg 损失更稳定
3. **物理理解评估**: 通过物理量探测（probing）和违反预期（VoE）框架验证潜在空间的物理结构理解

---

## 问题背景

### 要解决的问题
如何从原始像素端到端学习稳定、紧凑的潜在世界模型，用于跨任务的潜在空间规划，无需奖励信号或任务指定。

### 现有方法的局限
- [[PLDM]]: 7 项损失（VICReg 变体 + 时间正则化 + 逆动力学模型），6 个超参，训练不稳定
- [[DINO-WM]]: 依赖冻结的 DINOv2 预训练编码器，非端到端，编码器表达力受限，规划速度慢（~200x 更多 token）
- [[DreamerV3]] / [[TD-MPC2]]: 需要奖励信号或特权状态访问，非任务无关

### 本文的动机
从第一性原理出发，利用 [[LeJEPA]] 提出的 [[SIGReg]] 正则化替代所有启发式方法，实现端到端、任务无关、像素输入的稳定世界模型训练。

---

## 方法详解

### 模型架构

LeWM 采用 **Encoder + Predictor 双模块** 架构：
- **输入**: 原始像素观测 $o_{1:T}$ + 动作 $a_{1:T}$，纯离线无奖励
- **Encoder**: [[ViT]]-Tiny (~5M 参数)，patch size 14，12 层，3 注意力头，hidden dim 192
- **Predictor**: ViT-S (~10M 参数)，6 层，16 注意力头，10% dropout，[[AdaLN]] 注入动作
- **Anti-collapse**: [[SIGReg]] 正则化替代所有启发式方法
- **输出**: 192 维 embedding $z_t$
- **总参数**: ~15M

### 核心模块

#### 模块1: Encoder (ViT-Tiny)

**设计动机**: 将高维像素观测压缩为紧凑的潜在表征

**具体实现**:
- 使用 [[ViT]]-Tiny 配置，[CLS] token 作为帧级表征
- [CLS] embedding 后接 1 层 MLP + [[Batch Normalization]] 投影
- Batch Norm 必要：ViT 最后一层的 Layer Norm 会阻碍 [[SIGReg]] 优化
- 可替换为 ResNet-18（Tab. 8 显示仍具竞争力）

#### 模块2: Predictor (ViT-S + AdaLN)

**设计动机**: 在潜在空间建模环境动力学

**具体实现**:
- 输入历史 $N$ 帧表征，时序因果 mask，自回归预测下一帧 embedding
- 动作通过 [[Adaptive Layer Normalization (AdaLN)]] 逐层注入，AdaLN 参数零初始化确保训练稳定渐进
- 后接与 encoder 相同的投影网络（1 层 MLP + BN）

#### 模块3: SIGReg 正则化

**设计动机**: 防止表征坍缩，无需 stop-gradient / EMA / teacher-student

**具体实现**:
- 利用 [[Cramer-Wold 定理]]: 匹配所有一维边际分布等价于匹配联合分布
- 将 embedding 投影到 $M=1024$ 个随机方向，每个方向计算 Epps-Pulley 特征函数检验
- 渐近保证: $\operatorname{SIGReg}(\mathbf{Z}) \to 0 \iff \mathbb{P}_{\mathbf{Z}} \to \mathcal{N}(\mathbf{0}, \mathbf{I})$

#### 模块4: 潜在规划 (CEM + MPC)

**设计动机**: 利用学到的世界模型在潜在空间进行目标条件规划

**具体实现**:
- [[Cross-Entropy Method (CEM)]]: 300 候选序列，30 次迭代，top-30 elite
- 规划 horizon $H=5$（对应 25 环境步，frame skip=5）
- MPC 策略: 执行全部 5 步后重新规划
- 目标代价: 终态 embedding 与目标 embedding 的 MSE

---

## 关键公式

### 公式1: [[MSE]] 预测损失

$$
\mathcal{L}_{\text{pred}} \triangleq \|\hat{\bm{z}}_{t+1} - \bm{z}_{t+1}\|_2^2, \quad \hat{\bm{z}}_{t+1} = \text{pred}_\phi(\bm{z}_t, \bm{a}_t)
$$

**含义**: Teacher-forcing 下一帧 embedding 预测误差，激励 encoder 学习可预测的表征

**符号说明**:
- $\bm{z}_t = \text{enc}_\theta(\bm{o}_t)$: 编码器输出的帧 embedding
- $\hat{\bm{z}}_{t+1}$: 预测器输出的下一帧 embedding

### 公式2: [[SIGReg]] 正则化

$$
\text{SIGReg}(\bm{Z}) \triangleq \frac{1}{M}\sum_{m=1}^{M} T(\bm{h}^{(m)}), \quad \bm{h}^{(m)} = \bm{Z}\bm{u}^{(m)}
$$

**含义**: 将 batch 的 embedding 投影到 $M$ 个随机方向，在每个一维投影上计算 Epps-Pulley 统计量

**符号说明**:
- $\bm{Z} \in \mathbb{R}^{N \times B \times d}$: 历史 $\times$ batch $\times$ embedding 维的张量
- $\bm{u}^{(m)} \in \mathbb{S}^{d-1}$: 均匀采样的单位方向向量
- $T(\cdot)$: Epps-Pulley 特征函数检验统计量

### 公式3: LeWM 总损失

$$
\mathcal{L}_{\text{LeWM}} \triangleq \mathcal{L}_{\text{pred}} + \lambda \,\text{SIGReg}(\bm{Z})
$$

**含义**: 仅两项损失，唯一有效超参 $\lambda$（默认 0.1），无需 stop-gradient 或 EMA

### 公式4: 目标匹配代价

$$
\mathcal{C}(\hat{\bm{z}}_H) = \|\hat{\bm{z}}_H - \bm{z}_g\|_2^2, \quad \bm{z}_g = \text{enc}_\theta(\bm{o}_g)
$$

**含义**: 终态预测 embedding 与目标 embedding 的 MSE，用于引导 CEM 规划

### 公式5: CEM 优化目标

$$
\bm{a}^*_{1:H} = \arg\min_{\bm{a}_{1:H}} \mathcal{C}(\hat{\bm{z}}_H)
$$

**含义**: 有限 horizon 最优控制问题，通过 CEM 求解

### 公式6: 时间潜在路径直线化度量

$$
\mathcal{S}_{\text{straight}} = \frac{1}{B(T-2)}\sum_{i=1}^{B}\sum_{t=1}^{T-2}\frac{\langle\mathbf{v}_{t}^{(i)}, \mathbf{v}_{t+1}^{(i)}\rangle}{\|\mathbf{v}_{t}^{(i)}\|\|\mathbf{v}_{t+1}^{(i)}\|}
$$

**含义**: 连续潜在速度向量的余弦相似度均值，接近 1 表示轨迹趋近直线——SIGReg 训练中的涌现性质

### 公式7: SIGReg 渐近保证

$$
\text{SIGReg}(\bm{Z}) \to 0 \iff \mathbb{P}_{\bm{Z}} \to \mathcal{N}(\bm{0}, \bm{I})
$$

**含义**: SIGReg 为零当且仅当 embedding 分布收敛到各向同性高斯（Cramer-Wold 定理保证）

---

## 关键图表

### Figure 1: Training Pipeline

![Figure 1](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x1.png)

**说明**: LeWM 训练管线。Encoder 将帧映射为潜在表征，Predictor 自回归预测下一帧 embedding，SIGReg 正则化防止坍缩。无需任何训练启发式方法。

### Figure 2: 方法特性对比

![Figure 2](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x2.png)

**说明**: 潜在世界模型方法的特性矩阵。LeWM 是唯一同时满足端到端、任务无关、像素输入、无重建、无奖励、单超参的方法。

### Figure 3: 规划速度与性能

![Figure 3](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x3.png)

**说明**: 左: LeWM 规划速度比 DINO-WM 快 ~50x（编码 ~200x 更少 token）。中/右: 固定 FLOPs 下 LeWM 在 PushT 和 OGBench-Cube 上显著优于 DINO-WM。

### Figure 4: 潜在规划流程

![Figure 4](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x6.png)

**说明**: 给定初始观测和目标观测，Encoder 编码为潜在表征，Predictor 展开 $H$ 步，CEM 优化动作序列使终态接近目标。

### Figure 5: 评估环境

![Figure 5](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x4.png)

**说明**: 四个评估环境: TwoRoom (2D 导航)、PushT (2D 操作)、OGBench-Cube (3D 机械臂操作)、Reacher (2D 关节臂)。

### Figure 6: 规划性能

![Figure 6](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x8.png)

**说明**: LeWM 在 PushT 和 Reacher 上优于 PLDM 和 DINO-WM；在 OGBench-Cube 上 DINO-WM 略优；TwoRoom 简单环境下 SIGReg 高斯先验可能不适合低内在维度数据。

### Figure 7: Predictor Rollout 可视化

![Figure 7](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x12.png)

**说明**: PushT 和 OGBench-Cube 的潜在 rollout 解码可视化（解码器未参与训练）。整体场景结构和动力学被有效捕获，细粒度细节（如末端执行器角度）丢失。

### Figure 8: 训练过程中解码可视化

![Figure 8](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x14.png)

**说明**: 随训练进行，latent 表征逐步捕获更多视觉场景信息。早期解码图像对应"慢特征"（slow features），与 JEPA 理论一致。

### Figure 9: 潜在空间 t-SNE 可视化

![Figure 9](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x15.png)

**说明**: PushT 环境的 t-SNE 可视化，潜在空间保留了物理空间结构和邻域关系。

### Figure 10: 违反预期 (VoE) 评估

![Figure 10](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x16.png)

**说明**: 三个环境的 VoE 评估。物理扰动（瞬移）产生显著惊喜度尖峰 ($p<0.01$)，视觉扰动（颜色变化）增幅较弱且不显著——模型更敏感于物理而非视觉变化。

### Figure 16: SIGReg 权重 $\lambda$ 的影响

![Figure 16](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x30.png)

**说明**: $\lambda \in [0.01, 0.2]$ 成功率均 >80%，$\lambda \approx 0.09$ 最优。仅 $\lambda=0.5$ 时退化（正则项压倒预测损失）。

### Figure 17: 时间潜在路径直线化

![Figure 17](https://ar5iv.labs.arxiv.org/html/2603.19312/assets/x31.png)

**说明**: LeWM 的潜在轨迹直线化作为纯涌现现象（无显式时间正则化），高于 PLDM（有显式时间平滑正则化）。

---

## 实验

### 数据集

| 环境 | 类型 | 数据量 | 特点 |
|------|------|--------|------|
| TwoRoom | 2D 导航 | 10K episodes, avg 92 steps | 两房间穿门导航 |
| PushT | 2D 操作 | 20K expert episodes, avg 196 steps | 推 T 形块到目标 |
| OGBench-Cube | 3D 操作 | 10K episodes, 200 steps | 机械臂抓取立方体 |
| Reacher | 2D 关节控制 | 10K episodes, 200 steps | DMC 两关节臂 |

### 实现细节

- **Encoder**: ViT-Tiny, patch size 14, 12 层, 3 头, hidden 192, ~5M 参数
- **Predictor**: ViT-S, 6 层, 16 头, 10% dropout, ~10M 参数, [[AdaLN]] 注入动作
- **优化器**: 未明确指定（使用 stable-pretraining 库）
- **Batch Size**: 128, 子序列长度 4
- **训练轮数**: 10 epochs（所有环境）
- **Frame Skip**: 5（5 帧动作聚合为 1 个动作块）
- **图像分辨率**: 224x224
- **硬件**: 单 NVIDIA L40S GPU
- **SIGReg**: $M=1024$ 投影, $\lambda=0.1$

### 关键结果

#### 规划性能（成功率）

| 环境 | LeWM | PLDM | DINO-WM | GCBC | GCIQL | GCIVL |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| PushT | **~95%** | ~77% | ~85% (w/ prop.) | ~10% | ~60% | ~50% |
| Reacher | **~85%** | ~50% | ~80% | -- | -- | -- |
| OGBench-Cube | ~55% | ~20% | ~60% | ~5% | ~15% | ~10% |
| TwoRoom | ~65% | ~80% | ~75% | -- | -- | -- |

#### 规划速度

| 方法 | 规划时间 | Token 数 |
|------|---------|---------|
| LeWM | <1s | ~200x 更少 |
| PLDM | <1s | 相当 |
| DINO-WM | ~48s | ~200x 更多 |

### Table 1: PushT 物理量探测 (Probing)

| 物理量 | Probe 类型 | LeWM (MSE) | PLDM (MSE) | DINO-WM (MSE) |
|--------|-----------|:---:|:---:|:---:|
| Agent X | Linear | 0.003 | 0.012 | 0.002 |
| Agent Y | Linear | 0.004 | 0.015 | 0.003 |
| Block X | Linear | 0.005 | 0.018 | 0.004 |
| Block Y | Linear | 0.006 | 0.020 | 0.005 |
| Block Angle | Linear | 0.08 | 0.15 | 0.05 |

**说明**: LeWM 在所有物理量上优于 PLDM，与 DINOv2 预训练的 DINO-WM 竞争力相当。

### 消融实验

| 配置 | PushT 成功率 | 说明 |
|------|:---:|------|
| 去除 SIGReg | 0% | 完全坍缩 |
| 去除 Predictor Dropout | 降低 | dropout=0.1 最优 |
| 加 Reconstruction Loss | 略降 | JEPA 已捕获足够信息 |
| ViT → ResNet-18 | 相当 | 架构无关 |
| ViT-T → ViT-B Predictor | 略降 | ViT-S 最优 |
| $M$ (投影数) | 不敏感 | 512~8192 差异小 |
| 积分节点数 | 不敏感 | 13~25 差异小 |
| Embedding 维度 | >184 后饱和 | 192 默认值合理 |
| $\lambda \in [0.01, 0.2]$ | >80% | 广泛范围鲁棒 |

### Table 5: 训练方差（3 seeds）

| 方法 | PushT 成功率 (mean) | 方差 |
|------|:---:|:---:|
| LeWM | ~93% | 低 |
| PLDM | ~77% | 高 |
| DINO-WM | ~85% | 低 |

### 超参数 (唯一推荐配置)

| 名称 | 值 |
|------|------|
| $\lambda$ | 0.1 |
| 投影数 $M$ | 1024 |
| 积分节点数 | 17 (trapezoid, [0.2, 4]) |
| Batch size | 128 |
| 子序列长度 | 4 |
| Frame skip | 5 |
| Predictor dropout | 0.1 |

---

## 批判性思考

### 优点
1. 极简训练：仅 2 项损失、1 个有效超参，无需任何启发式技巧
2. 端到端从像素训练：无需预训练编码器或特权状态
3. 高效规划：比 DINO-WM 快 48 倍，单 GPU 可完成
4. 训练稳定：损失曲线平滑单调收敛，跨 seed 方差低
5. 涌现性质：时间路径直线化无需显式正则化即自然出现

### 局限性
1. 简单环境（TwoRoom）表现不佳：SIGReg 高维高斯先验不适合低内在维度数据
2. 规划 horizon 受限：$H=5$ 步（25 环境步），长期推理能力未验证
3. 依赖带动作标签的离线数据集，无法处理无动作标注场景
4. 仅在 2D/简单 3D 控制任务验证，未涉及复杂驾驶或高维操作

### 潜在改进方向
1. 层次世界模型：解决长期推理和规划 horizon 限制
2. 大规模视频预训练：减少对领域特定数据的依赖
3. 逆动力学建模：学习未来动作表征，减少对显式动作标注的依赖
4. 结合 [[LeJEPA]] 的训练损失可预测性进行自动超参搜索
5. 扩展到自动驾驶场景（如 [[MetaDrive]] 高速汇入），利用 SIGReg 的稳定训练特性

### 可复现性评估
- [ ] 代码开源（论文引用 stable-worldmodel 框架但未见公开仓库）
- [ ] 预训练模型
- [x] 训练细节完整（Appendix D 给出所有超参）
- [x] 数据集可获取（公开 benchmark + 生成脚本）

---

## 关联笔记

### 基于
- [[LeJEPA]]: [[SIGReg]] 正则化的理论基础和原始方法
- [[JEPA]]: LeWM 的核心框架（Joint-Embedding Predictive Architecture）
- [[Cramer-Wold 定理]]: SIGReg 高维分布匹配的理论保证

### 对比
- [[DINO-WM]]: 冻结 DINOv2 编码器避免坍缩，非端到端，规划速度慢 48 倍
- [[PLDM]]: 最接近的端到端 JEPA，7 项 VICReg 损失，6 超参，训练不稳定
- [[DreamerV3]]: 基于潜在想象的 RL，需要奖励信号，非任务无关
- [[TD-MPC2]]: 基于 MPC 的 model-based RL，需要奖励和特权状态

### 方法相关
- [[SIGReg]]: 核心正则化方法，Epps-Pulley 特征函数检验
- [[Cross-Entropy Method (CEM)]]: 潜在空间规划的零阶优化方法
- [[ViT]]: Encoder 和 Predictor 的骨干架构
- [[Adaptive Layer Normalization (AdaLN)]]: Predictor 中注入动作条件的方式
- [[Violation-of-Expectation]]: 评估物理理解的框架

---

## 速查卡片

> [!summary] LeWorldModel (LeWM)
> - **核心**: 首个仅用 2 项损失（MSE 预测 + SIGReg）从像素端到端稳定训练的 JEPA 世界模型
> - **方法**: ViT-Tiny Encoder (~5M) + ViT-S Predictor (~10M) + SIGReg ($\lambda=0.1$)，15M 参数单 GPU
> - **结果**: PushT 95% 成功率，规划速度比 DINO-WM 快 48x，潜在空间编码物理结构
> - **局限**: 简单环境表现不佳，规划 horizon 短（5 步），未涉及复杂驾驶场景

---

*笔记创建时间: 2026-04-28*
