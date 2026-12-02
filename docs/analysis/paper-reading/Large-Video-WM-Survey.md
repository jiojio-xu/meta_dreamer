---
title: "大规模视频生成世界模型综述 (Vista / Drive-WM / UniSim / ADriver-I)"
method_name: "Large-Scale Video Generation World Models"
authors: [Multiple]
year: 2024
venue: "Survey Note"
tags: [world-model, autonomous-driving, video-generation, diffusion-model, large-scale-pretraining]
image_source: none
arxiv_html: ""
created: 2026-04-28
---

# 大规模视频生成世界模型：简要评述

> **态度**: 这些工作代表了世界模型在视觉保真度上的巅峰，但**不适合我们毕设方向** —— 计算开销巨大、推理无法实时、**无法在仿真环境中闭环 RL 训练**。

---

## 为什么不在毕设中采用？

| 问题 | 详情 |
|------|------|
| **计算开销不可承受** | GAIA-1 训练需 64×A100 15天, 推理需多 GPU。我们的 HPC 仅 1-2×A800 |
| **无法闭环 RL** | 这些模型设计目标是"生成视频"，不是"模拟交互"。无法接收 RL agent 的探索性动作，无法回传 step reward |
| **推理延迟极高** | 扩散模型去噪需数秒/帧，而驾驶控制需要 ≥10Hz。自回归解码也无法实时 |
| **不可微的模拟器** | 无法像 Dreamer 的 RSSM 那样在潜在空间端到端可微地训练 actor-critic |
| **专有数据不可复现** | GAIA-1 和 UniSim 均使用未开源的企业专有数据 |

---

## 各模型简述

### Vista (Xiaomi / CAS, 2024)
- 基于 Stable Video Diffusion 微调
- 从 nuScenes 数据学习驾驶世界模型
- 通过动作条件生成未来视频帧
- 可生成多模态未来（不同 steering/throttle 产生不同未来）
- **局限**: 扩散模型推理慢，无 RL 闭环验证

### Drive-WM (Tsinghua / Huawei, 2024)
- 轨迹条件扩散模型 + 多视角视频生成
- 条件输入：HDMap + 3D Box + 未来轨迹
- nuScenes 上更优的 FID/FVD
- **局限**: 依赖 HDMap 和 3D Box 条件输入，扩散推理慢

### UniSim (Google DeepMind / UC Berkeley, 2024)
- 大规模视频生成世界模型（nuPlan + Waymo + 内部数据）
- 统一视觉模拟器：视频条件下一帧预测 + 动作交互
- 展示了在多种驾驶场景下的泛化
- **局限**: 专有数据无法复现，无开源计划，训练成本极高

### ADriver-I (Huawei / Sensetime, 2024)
- MLLM + 扩散模型驱动的驾驶世界模型
- 视频 prompt + 文本控制指令 → 未来驾驶视频 + 控制信号
- **局限**: 推理链路过长（LLM → Diffusion），延迟极高

---

## 我们为什么选择 Dreamer 路线

| 维度 | 大规模视频生成 WM | Dreamer + SIGReg (本文) |
|------|:---:|:---:|
| 视觉保真度 | 极高（photo-realistic） | 中等（BEV 语义图） |
| 闭环 RL | ❌ 不支持 | ✅ 端到端可微 |
| 推理速度 | 秒级/帧 | 毫秒级/帧 |
| RL 训练 | ❌ 无法在想象中训练 | ✅ 想象中训练 actor-critic |
| 训练成本 | 64×A100 数周 | 1×A800 数天 |
| 可复现性 | 多数不可复现 | 完全可复现 |
| 策略学习 | 无法 | 可以在世界模型中搜索最优策略 |
| 安全性验证 | 无法 | 可通过碰撞惩罚约束 |

---

## 这些模型的潜在参考价值

尽管不采用，但这些工作的以下方向值得关注：

1. **扩散模型作为 World Model Decoder**: 如果未来需要高保真可视化，可以考虑用轻量扩散 decoder 替换 MSE decoder
2. **多模态控制**: GAIA-1 的 video/text/action 条件机制启发了世界模型的通用输入设计
3. **Scaling Law**: GAIA-1 的 scaling law 实验验证了世界模型同样遵循幂律规模规律
4. **表示学习**: DriveDreamer 的结构化条件机制启发了如何将交通约束注入世界模型

---

*笔记创建时间: 2026-04-28*
