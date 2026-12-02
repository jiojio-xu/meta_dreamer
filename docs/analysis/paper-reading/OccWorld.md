---
title: "OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving"
method_name: "OccWorld"
authors: [Wenzhao Zheng, Weiliang Chen, Yuanhui Huang, Borui Zhang, Yueqi Duan, Jiwen Lu]
year: 2024
venue: "ECCV 2024"
tags: [world-model, autonomous-driving, 3d-occupancy, scene-prediction, motion-planning, transformer]
image_source: none
arxiv_html: https://arxiv.org/abs/2311.16038
created: 2026-04-28
---

# 论文笔记：OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Tsinghua University, UC Berkeley |
| 日期 | Nov 2023, ECCV 2024 |
| 代码 | https://github.com/wzzheng/OccWorld |
| 对比基线 | UniAD, VAD, ST-P3 |
| 链接 | [arXiv](https://arxiv.org/abs/2311.16038) |

---

## 一句话总结

> OccWorld 将自动驾驶世界模型建立在 3D 语义占用网格上，用 VQ-VAE 压缩 + GPT 自回归预测未来三维场景和 ego 轨迹，无需3D检测标注即可端到端做运动规划。

---

## 核心贡献

1. **3D 占用世界模型**: 首个使用 3D semantic occupancy 作为世界模型表示的自动驾驶预测方法
2. **VQ-VAE + GPT 架构**: 两阶段框架 —— 场景 tokenizer 压缩 + 时空自回归 Transformer 预测
3. **无实例标注训练**: 仅需 3D 占用标注（dense voxel labels），无需 3D bounding boxes 或 HDMap
4. **同时预测场景和规划**: 一个模型同时输出未来 4D occupancy 预测和 ego planning trajectory

---

## 问题背景

### 要解决的问题
自动驾驶需要预测场景的未来演变来做决策。传统方法依赖 3D 检测 + 跟踪 + 预测的流水线，级联误差大。

### 3D Occupancy 的优势
作者论证 3D 占用是理想的世界模型表示：

| 特性 | 3D Occupancy | 3D Box | BEV Segment |
|------|:---:|:---:|:---:|
| 表达细粒度 3D 结构 | ✓ | ✗ (粗糙) | ✗ (2D) |
| 获取效率 | 高 (LiDAR sparse) | 低 (标注) | 中 |
| 多模态兼容 (Vision/LiDAR) | ✓ | ✓ | ✗ |
| 统一动/静态表示 | ✓ | ✗ (分开处理) | 部分 |

### 本文的动机
利用 3D occupancy 的表达力和效率，构建一个端到端的世界模型，跳过传统感知-预测-规划流水线的信息瓶颈。

---

## 方法详解

### 整体架构

```
┌──────────────────────────────────────────────────────┐
│                   OccWorld                            │
│                                                       │
│  Stage 1: Scene Tokenizer (VQ-VAE)                    │
│  ┌─────────────────────────────────────┐              │
│  │ 3D Occupancy (X,Y,Z, semantics)     │              │
│  │   → BEV projection                  │              │
│  │   → CNN Encoder                     │              │
│  │   → Codebook (discrete tokens)      │              │
│  │   → Quantized tokens w_t            │              │
│  └─────────────────────────────────────┘              │
│                                                       │
│  Stage 2: Spatial-Temporal Generative Transformer     │
│  ┌─────────────────────────────────────┐              │
│  │ Input:  w_{t-T}, ..., w_t           │              │
│  │   + ego trajectory tokens e_t       │              │
│  │                                     │              │
│  │ Spatial Mixing: token 间 attention  │              │
│  │ Temporal Mixing: 时间步间 attention │              │
│  │                                     │              │
│  │ Output: ŵ_{t+1}, ..., ŵ_{t+K}       │              │
│  │         + ê_{t+1}, ..., ê_{t+K}     │              │
│  └─────────────────────────────────────┘              │
└──────────────────────────────────────────────────────┘
```

### 核心模块

#### 模块1: VQ-VAE Scene Tokenizer

- 输入：3D 语义占用网格 $O_t \in \{0,1,...,C\}^{X×Y×Z}$
- 投影为 BEV 特征图 → 2D CNN 编码器 → 下采样
- 通过 learnable codebook $C \in \mathbb{R}^{K×D}$ 量化 → 离散 token 序列 $w_t$
- 解码器重建 occupancy + semantic labels
- 训练：重建损失 + VQ 承诺损失

#### 模块2: GPT-like 时空 Transformer

- 将每帧 $T$ 个时间步的 tokens 铺平为序列
- 使用因式化的 spatial + temporal attention
- **Spatial mixing**: 同一帧内 token 间 self-attention
- **Temporal mixing**: 跨帧同一空间位置 causal attention
- 同时预测未来场景 token + ego 轨迹 token
- 多尺度预测（coarse-to-fine）：先预测低分辨率 tokens，逐步细化

---

## 实验

### 数据集

| 数据集 | 规模 | 标注 | 用途 |
|--------|------|------|------|
| nuScenes | 700/150 train/val | 3D occupancy (Occ3D) | 训练+验证 |
| Occ3D | 基于 nuScenes 的 3D 占用标注 | 17 类语义, 0.4m voxel | 监督 |

### 4D Occupancy 预测结果 (nuScenes)

| Method | IoU | mIoU | 说明 |
|--------|:---:|:---:|------|
| Copy-paste baseline | 15.2 | 7.0 | 直接复制最后一帧 |
| OccWorld | **26.63** | **17.13** | 预测 3s 未来 |

### 运动规划结果 (nuScenes)

| Method | Supervision | L2 (m) ↓ | Col. Rate (%) ↓ |
|--------|:-----------:|:-----:|:---:|
| ST-P3 | Map + Box + Track | 2.11 | 0.71 |
| UniAD | Map + Box + Track | 1.65 | 0.31 |
| VAD | Map + Box + Track | 0.37 | 0.14 |
| OccWorld | **仅 3D Occupancy** | **1.17** | **0.60** |

**关键发现**: OccWorld 仅需 3D occupancy 标注即可达到有竞争力的规划性能，L2 误差 1.17m，碰撞率 0.60%。

### 后续改进：DFIT-OccWorld (2024.12)

| 问题 | OccWorld | DFIT-OccWorld |
|------|----------|---------------|
| 训练效率 | 两阶段 (VQ-VAE + Transformer) | 端到端单阶段 |
| 结构一致性 | 隐式学习 | 解耦动态流 + 静态 warping |
| 视觉语义 | 纯潜在空间 | 图像辅助训练 (可微分渲染) |

DFIT-OccWorld 在 nuScenes 和 OpenScene 上实现 SOTA 4D 占用预测和规划结果。

---

## 关键公式

### VQ-VAE 目标

$$
\mathcal{L}_{\text{VQ}} = \|\hat{O} - O\|^2 + \|\text{sg}[E(O)] - C_w\|^2 + \beta \|E(O) - \text{sg}[C_w]\|^2
$$

### GPT 时空预测

$$
p(w_{t+1},...,w_{t+K}) = \prod_{k=1}^{K} \prod_{i=1}^{N} p(w_{t+k,i} | w_{<t+k}, w_{t+k,<i}, e_{<t+k})
$$

其中 $w$ 是场景 token, $e$ 是 ego trajectory token。

---

## 批判性思考

### 优点
1. 3D occupancy 是自然的自动驾驶世界模型表示，比传统检测 box 更 dense 更全面
2. 无需实例级标注（3D box, track ID），数据标注成本低
3. 统一建模场景和 ego 轨迹，端到端可微分
4. GPT 范式具有 scaling 潜力

### 局限性
1. nuScenes 速度低（城市道路），未见高速场景验证
2. 3D occupancy 标注仍较昂贵（需要 multi-frame point cloud aggregation + segmentation）
3. 两阶段训练（VQ-VAE + Transformer）管线复杂
4. GPT 自回归推理速度慢，无法实时
5. **无闭环评估**: 仅开环 L2 + collision rate，未在仿真中闭环测试
6. 离散 token 化丢失细粒度几何信息

### 可复现性评估
- [x] 代码开源
- [x] 训练细节完整
- [x] 数据集可获取 (nuScenes + Occ3D)
- [ ] 预训练模型

---

## 关联笔记

### 与本文毕设关系
- **表示学习**: OccWorld 的 3D occupancy vs 我们的 BEV 语义图 —— 两种自动驾驶世界模型表示
- **GPT vs RSSM**: OccWorld 使用离散 token + GPT 预测, 我们使用 RSSM + 连续潜在变量
- **闭环差距**: OccWorld 仅开环评估，我们的创新在于闭环 RL 训练
- **监督信号**: OccWorld 需要 3D occupancy 标注，我们用 exiD 轨迹 + MetaDrive 回放数据

### 对比
- [[DreamerV3]]: 另一种世界模型架构，潜在空间想象，支持闭环
- [[DriveDreamer]]: 扩散模型驾驶世界模型，生成高保真视频
- [[GAIA-1]]: 大规模视频生成世界模型

---

## 速查卡片

> [!summary] OccWorld
> - **核心**: 3D occupancy VQ-VAE + GPT 预测未来场景和 ego 轨迹
> - **方法**: VQ-VAE 场景 tokenizer → 时空 GPT → 多尺度 occupancy + trajectory 预测
> - **结果**: nuScenes occupancy IoU 26.63, L2 1.17m, 碰撞率 0.60%
> - **局限**: 两阶段训练，无闭环评估，推理速度慢
> - **与本文关系**: 自动驾驶世界模型的另一种范式 —— 离散 token + generative vs 我们 RSSM + RL

---

*笔记创建时间: 2026-04-28*
