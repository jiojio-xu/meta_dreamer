---
title: "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics"
method_name: "LeJEPA"
authors: [Randall Balestriero, Yann LeCun]
year: 2025
venue: "arXiv Preprint (Brown University / NYU / Meta-FAIR)"
tags: [self-supervised-learning, JEPA, SIGReg, isotropic-Gaussian, representation-learning, foundation-model, distribution-matching]
image_source: online
arxiv_html: https://ar5iv.labs.arxiv.org/html/2511.08544
created: 2026-04-28
---

# 论文笔记：LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Brown University, NYU, Meta-FAIR |
| 日期 | Nov 2025 |
| 对比基线 | [[DINOv2]], [[I-JEPA]], [[VICReg]] |
| 链接 | [arXiv](https://arxiv.org/abs/2511.08544) / [Code](https://github.com/facebookresearch/LeJEPA) |

---

## 一句话总结

> LeJEPA 证明各向同性高斯分布是 JEPA embedding 的最优分布，提出 SIGReg 正则化方法，用单超参、无启发式技巧实现稳定训练。

---

## 核心贡献

1. **最优嵌入分布理论**: 证明各向同性高斯分布唯一最小化下游任务的期望风险（线性/非线性 probe 均成立）
2. **SIGReg 正则化**: 基于 Epps-Pulley 特征函数检验的分布式匹配方法，线性复杂度、有界梯度、DDP 友好
3. **启发式消除**: 无需 stop-gradient、teacher-student、EMA、predictor，单超参 $\lambda$ 即可稳定训练
4. **训练损失可预测下游性能**: 首个训练损失与下游准确率相关性达 99% 的 SSL 方法

---

## 问题背景

### 要解决的问题
[[JEPA]] 框架虽能学习有用表征，但训练高度依赖启发式技巧（stop-gradient、EMA teacher、不对称架构等）防止表征坍缩，缺乏理论指导。

### 现有方法的局限
- [[VICReg]]: 6 个超参的 7 项损失，训练不稳定
- [[DINOv2]] / [[I-JEPA]]: 依赖 teacher-student 架构和 stop-gradient，理论理解有限
- 所有方法: 训练损失与下游性能相关性差，无法做无标签模型选择

### 本文的动机
从第一性原理出发，建立 JEPA 的理论基础：(1) 证明最优 embedding 分布；(2) 设计可证明的正则化目标；(3) 消除所有启发式技巧。

---

## 方法详解

### 模型架构

LeJEPA 采用 **标准 JEPA + SIGReg** 架构：
- **输入**: 图像的多视角变换 $\{\mathbf{x}_{n,v}\}_{v=1}^{V}$
- **Encoder**: 任意 backbone (ViT, ResNet, ConvNeXt 等)，无需特殊设计
- **Anti-collapse**: [[SIGReg]] 正则化替代所有启发式方法
- **输出**: $K$ 维 embedding $\mathbf{z}$
- **总参数**: 0.3B (ViT-L) ~ 1.8B (ViT-g)

### 核心模块

#### 模块1: 各向同性高斯最优性证明

**设计动机**: 从理论上确定 JEPA embedding 应遵循的最优分布

**具体实现**:
- **线性 Probe**: 各向异性协方差导致 OLS 估计量偏差和方差均增大（Section 3.1）
- **非线性 Probe (k-NN)**: 偏差包含 Fisher 信息项 $\tau_g^2 J(p)$，各向同性高斯最小化 Fisher 信息（Section A.1）
- **非线性 Probe (Kernel)**: Nadaraya-Watson 估计量的偏差同样被 Fisher 信息主导（Section A.2）
- **结论**: 在固定总方差约束下，各向同性高斯分布唯一最小化所有 probe 的期望风险

#### 模块2: SIGReg (Sketched Isotropic Gaussian Regularization)

**设计动机**: 在高维空间中高效匹配各向同性高斯目标分布

**具体实现**:
- 利用 [[Cramer-Wold 定理]]: 匹配所有一维边际分布等价于匹配联合分布
- 将高维 embedding 投影到 $M$ 个随机方向 $\mathbf{u}^{(m)} \in \mathbb{S}^{d-1}$
- 在每个一维投影上计算 Epps-Pulley 特征函数检验统计量
- 选择特征函数检验（而非矩检验或 CDF 检验）的原因:
  - 矩检验: 高阶矩梯度无界，训练不稳定
  - CDF 检验: 需要排序操作，不可微，不兼容 DDP
  - ECF 检验: 梯度有界 $\|\nabla_{\theta} EP(\mathbf{a})\| \leq \frac{4\sigma^2}{N}\sum_i \|\mathbf{a}^\top \nabla_{\theta} f_\theta(\mathbf{x}_i)\|$，线性复杂度

#### 模块3: 维度灾难的规避

**具体实现**:
- **Sobolev 光滑性**: 实际 embedding 分布具有高 Sobolev 正则性 $\alpha$，使 SIGReg 误差以 $|A|^{-2\alpha/(D-1)}$ 衰减
- **SGD 重采样**: 每步重新采样 $M$ 个方向，累积方向数线性增长，16 个方向即优于固定数千方向
- **实际仅需**: $M=1024$ 个投影，17 个积分点，梯形积分

---

## 关键公式

### 公式1: [[SIGReg]] 正则化目标

$$
\operatorname{SIGReg}(\mathbf{Z}) \triangleq \frac{1}{M}\sum_{m=1}^{M} T\left(\mathbf{h}^{(m)}\right), \quad \mathbf{h}^{(m)} = \mathbf{Z}\mathbf{u}^{(m)}
$$

**含义**: 将高维 embedding 投影到 $M$ 个随机方向，在每个一维投影上计算 Epps-Pulley 统计量，取平均

**符号说明**:
- $\mathbf{Z} \in \mathbb{R}^{N \times K}$: batch 的 embedding 矩阵
- $\mathbf{u}^{(m)} \in \mathbb{S}^{K-1}$: 随机单位方向向量
- $T(\cdot)$: Epps-Pulley 特征函数检验统计量

### 公式2: Epps-Pulley 统计量

$$
T^{(m)} = \int_{-\infty}^{\infty} w(t)\left|\phi_N(t; \mathbf{h}^{(m)}) - \phi_0(t)\right|^2 dt
$$

**含义**: 比较经验特征函数与标准高斯特征函数的加权 $\ell_2$ 距离

**符号说明**:
- $\phi_N(t; \mathbf{h}) = \frac{1}{N}\sum_{n=1}^{N} e^{it h_n}$: 经验特征函数
- $\phi_0(t) = e^{-t^2/2}$: 标准高斯特征函数
- $w(t) = e^{-t^2/(2\lambda^2)}$: 高斯权重函数

### 公式3: LeJEPA 总损失

$$
\mathcal{L}_{\text{LeJEPA}} = \frac{\lambda}{V}\sum_{v=1}^{V} \operatorname{SIGReg}(\{\mathbf{z}_{n,v}\}_{n=1}^{B}) + \frac{1-\lambda}{B}\sum_{n=1}^{B} \mathcal{L}_{\text{pred}}^{(V_g)}(\{\mathbf{z}_{n,v}\}_{v=1}^{V})
$$

**含义**: SIGReg 正则化 + 视角间预测损失，仅一个超参 $\lambda$ 平衡两项

**符号说明**:
- $\lambda$: 正则化权重，推荐默认值 0.05
- $V$: 总视角数，$V_g$: 全局视角数
- $\mathcal{L}_{\text{pred}}$: 所有视角预测全局视角中心的 MSE

### 公式4: 预测损失

$$
\mathcal{L}_{\text{pred}} = \frac{1}{V}\sum_{v'=1}^{V} \left\|\boldsymbol{\mu}_n - \mathbf{z}_{n,v'}\right\|_2^2, \quad \boldsymbol{\mu}_n = \frac{1}{V_g}\sum_{v=1}^{V_g} \mathbf{z}_{n,v}
$$

**含义**: 所有视角的 embedding 应接近全局视角 embedding 的均值

### 公式5: SIGReg 渐近保证

$$
\operatorname{SIGReg}(\mathbf{Z}) \to 0 \iff \mathbb{P}_{\mathbf{Z}} \to \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

**含义**: SIGReg 为零当且仅当 embedding 分布收敛到各向同性高斯（Cramer-Wold 定理保证）

### 公式6: 训练损失-下游性能的 Scaling Law

$$
C^{(\alpha)} = \rho_s\left(\frac{\text{train\_loss}}{\lambda^\alpha}, \text{test\_accuracy}\right)
$$

**含义**: 通过对训练损失做 $\lambda$ 的幂次缩放，可实现与下游准确率 99% 的 Spearman 相关

---

## 关键图表

### Figure 1: Overview

![Figure 1](https://ar5iv.labs.arxiv.org/html/2511.08544/assets/x1.png)

**说明**: LeJEPA 概览。训练损失与下游线性 probe 性能高度相关；1.8B ViT-g 模型稳定训练；PCA 特征展现语义关系；Galaxy10 域内预训练超越 DINOv2/v3 迁移学习。

### Figure 2: SIGReg 原理

![Figure 2](https://ar5iv.labs.arxiv.org/html/2511.08544/assets/toy_figures/teaser/teaser_manifold_0.png)

**说明**: SIGReg 通过随机方向投影将高维分布匹配分解为一维统计检验。embedding 投影到多个方向后与标准高斯的一维边际比较。

### Figure 6: SIGReg 优化过程

![Figure 6](https://ar5iv.labs.arxiv.org/html/2511.08544/assets/x5.png)

**说明**: 在合成数据上，SIGReg 通过梯度优化将退化的 "X" 形分布恢复为各向同性高斯，即使维度 1024、投影数仅 16。

### Figure 10: 训练损失与下游性能关系

![Figure 10](https://ar5iv.labs.arxiv.org/html/2511.08544/assets/x9.png)

**说明**: (SIGReg, 预测损失) 2D 平面中，下游准确率呈现清晰的趋势面，训练损失能有效预测模型质量。

### Figure 12: 域内预训练 vs 迁移学习

![Figure 12](https://ar5iv.labs.arxiv.org/html/2511.08544/assets/x13.png)

**说明**: Galaxy10 域内 LeJEPA 预训练在所有数据规模下均超越 DINOv2/v3 迁移学习，证明域内 SSL 的有效性。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| ImageNet-1K | 1.28M 图像 | 自然图像分类标准 | 主实验 |
| ImageNet-100 | 130K 图像 | IN-1K 子集 | 消融实验 |
| Galaxy10 | 11K 图像 | 10 类星系形态 | 域内预训练 |
| Flowers102 | 1K~8K 图像 | 102 类花卉 | 小数据域内预训练 |
| DTD/Aircraft/Cars/CIFAR 等 | 各异 | 细粒度/纹理/通用 | Few-shot 迁移 |

### 实现细节

- **Backbone**: ViT-L/14 (304M), ConvNeXtV2-H (660M), ViT-g (1.8B) 等 60+ 架构
- **优化器**: AdamW, lr 通过 cross-validation
- **Batch Size**: 128~1024 (推荐 512+)
- **训练轮数**: 100 epochs (IN-1K), vs I-JEPA 的 300 epochs
- **视角配置**: $V_g=2$ 全局 + $V_l=8$ 局部 = 10 视角
- **SIGReg 参数**: $M=1024$ 投影, 17 积分点, $[-5,5]$ 积分域
- **硬件**: 单 GPU 可训练；大规模用多 GPU

### 关键结果

| 配置 | LeJEPA | I-JEPA | 说明 |
|------|:---:|:---:|------|
| ViT-L IN-1K 100ep (Linear) | 77.1% | - | 仅 100 epochs |
| ConvNeXtV2-H IN-1K 100ep (Linear) | 78.5% | - | 100 epochs |
| ViT-H IN-1K 300ep (Full FT, avg) | 79.48% | 78.50% | 1/3 训练时间 |
| Galaxy10 域内 (ResNet-34) | 77.29% | 62.93% (迁移) | 域内 SSL 远超迁移 |
| 1-shot Galaxy10 (ResNet-34) | 24.27% | 21.05% (DINOv2) | 小数据优势 |

### 消融实验

| 配置 | 影响 |
|------|------|
| 去除 SIGReg | 完全坍缩 |
| 去除 SWA | 性能略降 (ViT 可选) |
| 去除 predictor | 无影响 (SIGReg 替代其功能) |
| $\lambda \in [0.01, 0.2]$ | 性能稳定，推荐 0.05 |
| $M$ (投影数) | 512~8192 性能差异小 |
| Encoder 架构 | 50+ 架构均稳定训练 |

### 超参数 (唯一推荐配置)

| 名称 | 值 |
|------|------|
| $\lambda$ | 0.05 |
| 视角数 $V_g + V_l$ | 2 + 8 = 10 |
| 投影数 $M$ | 1024 |
| 积分点数 | 17 |
| 积分域 | $[-5, 5]$ |
| Batch size | $\geq$ 128 |

---

## 批判性思考

### 优点
1. 理论严谨：首次证明各向同性高斯的最优性，从第一性原理推导
2. 极简实现：核心代码约 50 行，单超参
3. 消除所有启发式：无 stop-gradient、EMA、teacher-student、predictor
4. 架构无关：60+ 架构均可稳定训练
5. 域内预训练可行：小数据集上超越大规模迁移学习

### 局限性
1. 主要在图像分类上验证，未涉及视频、多模态等场景
2. 线性 probe 最佳性能 79% (ViT-H)，略低于 DINOv2 在更长训练下的表现
3. SIGReg 的投影方向采样策略未充分探索（准 Monte Carlo 等）
4. 未与最新的对比学习方法 (如 DINOv3) 做全面对比

### 潜在改进方向
1. 扩展到视频 [[JEPA]] (V-JEPA) 和动作条件世界模型
2. 结合 [[LeWorldModel]] 的 SIGReg 用于 latent dynamics 学习
3. 探索 SIGReg 在多模态 (vision-language) 预训练中的应用
4. 利用训练损失的可预测性进行自动超参搜索

### 可复现性评估
- [x] 代码开源 (https://github.com/facebookresearch/LeJEPA)
- [ ] 预训练模型 (部分)
- [x] 训练细节完整
- [x] 数据集可获取 (公开 benchmark)

---

## 关联笔记

### 基于
- [[JEPA]]: LeJEPA 的核心框架
- [[VICReg]]: SIGReg 在退化统计检验下可恢复 VICReg
- [[Cramer-Wold 定理]]: SIGReg 的理论基础

### 对比
- [[DINOv2]]: 大规模 teacher-student 架构，需要 EMA 和 stop-gradient
- [[I-JEPA]]: 最接近的 JEPA 方法，依赖 predictor 和 masking 策略
- [[LeWorldModel]]: 将 SIGReg 应用于动作条件世界模型

### 方法相关
- [[SIGReg]]: 核心正则化方法，Epps-Pulley 特征函数检验
- [[Epps-Pulley 检验]]: 特征函数空间的高斯性检验
- [[各向同性高斯分布]]: 理论最优的 embedding 分布
- [[Fisher 信息]]: 度量 embedding 分布质量的关键量

---

## 速查卡片

> [!summary] LeJEPA
> - **核心**: 证明各向同性高斯是 JEPA embedding 的最优分布，SIGReg 正则化实现之
> - **方法**: SIGReg (随机投影 + Epps-Pulley 检验) + 视角预测损失，单超参 $\lambda=0.05$
> - **结果**: 60+ 架构稳定训练，ImageNet-1K 79% (ViT-H)，域内预训练超越 DINOv2 迁移
> - **代码**: https://github.com/facebookresearch/LeJEPA

---

*笔记创建时间: 2026-04-28*
