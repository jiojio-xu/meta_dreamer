---
title: "Efficient Reinforcement Learning by Guiding Generalist World Models with Non-Curated Data"
method_name: "Guiding World Models"
authors: [Yi Zhao, Aidan Scannell, Wenshuai Zhao]
year: 2025
venue: "OpenReview, arXiv:2502.19544"
tags: [world-model, offline-to-online, reinforcement-learning, distribution-shift, experience-rehearsal]
image_source: none
arxiv_html: https://arxiv.org/abs/2502.19544
created: 2026-05-16
---

# 论文笔记：Guiding Generalist World Models with Non-Curated Data

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | ETH Zürich |
| 日期 | Feb 2025 |
| 代码 | 未公开 |
| 关键贡献 | 解决 offline→online 的 distribution shift 问题 |
| 与我们的关系 | **直接相关**: 离线WM预训练 → 在线finetune |

---

## 一句话总结

> 识别出 distribution shift 是 naive offline→online finetune 失败的关键，提出 **Experience Rehearsal (经验回放)** + **Execution Guidance (执行引导)** 两个技术，在 72 个 visuomotor 任务上相对从头训练提升 103%。

---

## 核心问题

- 离线数据通常是 mixed-quality, non-curated, reward-free 的
- 直接 load checkpoint → online RL：策略会 exploit WM 的 OOD 预测误差，导致快速崩溃
- 在线采集的数据分布与离线训练分布不同 → WM 预测不准 → actor 梯度错误

## 方法

### 1. Experience Rehearsal (ER)
- 在线 buffer 中始终保持 offline 数据的子集（随机采样保留）
- 每步训练混合 offline + online batch
- 防止 WM 遗忘离线知识，缓解 catastrophic forgetting

### 2. Execution Guidance (EG)
- 当 WM 对当前 state-action 的预测不确定性高时，用参考策略（BC 或其他先验）替代 RL 策略
- 不确定性度量：ensemble 预测方差 或 prediction residual
- 只在 WM 可靠的区域使用 RL 策略，否则 fallback 到安全策略

## 实验结果

| 配置 | 性能提升 (vs. from-scratch) |
|------|---------------------------|
| Naive finetune | ~20% 退化 |
| + Experience Rehearsal | +60% |
| + Execution Guidance | +103% |
| ER + EG combined | **+103%** (72 tasks avg) |

## 与我们的关联

- 我们离线 Phase 2 学 WM → 在线 P4 finetune，正是 offline→online 场景
- 我们的 **GT warmup** 就是 Execution Guidance 的简化版：buffer 预热 + 课程退火
- 可以考虑进一步：在 imagination rollout 中检测 WM 预测不确定性，高时不信任 reward head
- **关键操作可行性**: 可以在训练时用离线 buffer sample 做 ER（目前我们的 `train_wm_online` 去掉了）

---

## 笔记时间

2026-05-16
