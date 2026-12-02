---
title: "Self-adapting Robotic Agents through Online Continual Reinforcement Learning with World Model Feedback"
method_name: "Self-adapting World Model Agents"
authors: [Fabian Domberg, Georg Schildbach]
year: 2025
venue: "arXiv:2603.04029 (University of Lübeck)"
tags: [world-model, continual-learning, out-of-distribution, finetuning, DreamerV3]
image_source: none
arxiv_html: https://ar5iv.labs.arxiv.org/html/2603.04029
created: 2026-05-16
---

# 论文笔记：Self-adapting Robotic Agents via World Model Feedback

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | University of Lübeck |
| 日期 | Mar 2025 |
| 关键贡献 | 用 WM 预测残差自动检测 OOD，触发在线 finetune |
| 与我们的关系 | OOD 检测 → 何时 trust WM reward head 做想象训练 |

---

## 一句话总结

> 基于 DreamerV3，引入 OPR (Observation Prediction Residual) 和 RPR (Reward Prediction Residual) 自动检测 distribution shift，当检测到 OOD 时自动触发 WM + policy 的在线 finetune。在 DMC + ANYmal (Isaac Sim) + 真实世界模型车上验证。

---

## 方法

### 1. 离线预训练 → 部署 → 检测 → 在线 finetune
```
Step 1: 离线数据训练 WM → 收敛
Step 2: 部署 WM + policy 到真实环境
Step 3: 每步计算 prediction residual:
         OPR = ||obs_pred - obs_real||   (观测预测误差)
         RPR = |reward_pred - reward_real| (reward 预测误差)
Step 4: OPR/RPR 超过阈值 → 自动触发在线 finetune
Step 5: 批量收集在线数据 → 更新 WM + policy → 回 Step 2
```

### 2. 双缓冲机制
- **Offline buffer** (永久): 存储所有 pre-deployment 数据
- **Online buffer** (循环): 存储最近的在线交互数据
- 训练时 50/50 混合，防止 catastrophic forgetting

### 3. Prediction Residual 阈值
- 用 offline 训练集上 residual 的 95th percentile 作为阈值
- 简单有效: 不需要额外网络，直接复用 WM 已有组件

## 实验结果

| 环境 | 结果 |
|------|------|
| DMC Walker | policy 收敛快 2× vs 纯 offline |
| ANYmal 四足 | successful sim-to-real transfer |
| 真实模型车 (1:28) | 自动适应新地面材质 (地毯 → 硬地) |

## 与我们的关联

- **RPR (Reward Prediction Residual)** 可以直接用于我们的在线训练：
  - 在 imagination rollout 中，检测哪些步骤 reward head 预测不准
  - 高 RPR → 不信任该步的 imagination reward → 降权或跳过
- 双缓冲机制与我们当前 online-only 思路相反——这篇论文主张**保留 offline 数据防止遗忘**
- **关键可操作性**: 可以在 `train_ac_imagination` 中加 reward head 置信度 mask，过滤不可靠的 imagination reward

---

## 笔记时间

2026-05-16
