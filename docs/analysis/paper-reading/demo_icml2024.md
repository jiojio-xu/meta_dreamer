---
title: "Multi-Stage Manipulation with Demonstration-Augmented Reward, Policy, and World Model Learning"
method_name: "DEMO"
authors: [Adrià López Escoriza]
year: 2024
venue: "ICML 2024"
tags: [world-model, demonstration, model-based-rl, sparse-reward, manipulation, dense-reward]
image_source: none
arxiv_html: https://bytez.com/docs/icml/46087/paper
created: 2026-05-16
---

# 论文笔记：DEMO — Demonstration-Augmented World Model RL

## 元信息

| 项目 | 内容 |
|------|------|
| 日期 | ICML 2024 |
| 关键贡献 | 用 demonstration 同时增强 reward / policy / world model 三端 |
| 与我们的关系 | **方法思路直接可复用**: 三端增强 vs 我们当前的三阶段课程 |

---

## 一句话总结

> DEMO 用 demonstrations 从三个方面增强 model-based RL：学习 **dense stage-discriminator reward**（替代稀疏 reward）、提供 policy 先验、增强 world model 训练。在 16 个稀疏 reward 操作任务上平均提升 40%。

---

## 核心问题

多阶段操作任务中 reward 极度稀疏（阶段切换才有 +1），agent 难以探索到任何正 reward。

## 方法（三重增强）

### 1. Demonstration-Augmented Reward（密集化 reward）
- 训练一个 **stage discriminator**：给定 state，预测当前处于第几个阶段
- 用 demonstration 数据中的 ground-truth stage 训练
- 在线时，d(s) 输出当前阶段概率 → 作为 dense reward
- **关键**: 将稀疏的阶段 reward 转化为每步都有的密集信号

### 2. Demonstration-Augmented Policy（策略先验）
- BC 在 demonstration 上预训练 policy
- 在线 RL 时 BC loss 作为 auxiliary loss（类似我们）
- **不同**: 将 demonstration 放入 replay buffer，与在线数据混合训练

### 3. Demonstration-Augmented World Model（模型增强）
- 将 demonstration 数据混入 WM 训练
- 确保 WM 见过成功 trajectory 的状态分布
- 防止 WM 只在失败区域过拟合

## 实验结果

| 任务集 | 提升 |
|--------|------|
| Meta-World | +45% success rate |
| Robosuite | +35% |
| ManiSkill3 | +40% |
| **平均** | **+40%** |

关键发现：Reward augmentation > Policy augmentation > WM augmentation（但三者结合最好）

## 与我们的关联

- 我们的 **GT warmup (Phase A)** = WM augmentation + Policy augmentation 的组合
- DEMO 的 stage discriminator 思路可以直接用于我们的 phase-aware reward：
  - 训一个 phase classifier（我们已经有 `phase_head`！）
  - 输出 phase probability 作为 dense reward 成分
- 我们完全不需要新增模块——现有的 phase head (df_ph) 精度已达 99%
- **操作可行性**: 将 phase head 输出概率映射为 reward bonus 加到 reward 函数中

---

## 笔记时间

2026-05-16
