---
title: "Offline vs. Online Learning in Model-based RL: Lessons for Data Collection Strategies"
method_name: "Offline vs Online MBRL"
authors: [Jiaqi Chen, Ji Shi, Cansu Sancaktar, Jonas Frey, Georg Martius]
year: 2025
venue: "RLC 2025"
tags: [world-model, offline-rl, online-rl, data-collection, tandem-training, DreamerV3]
image_source: none
arxiv_html: https://openreview.net/forum?id=AjiDxC7aIi
created: 2026-05-16
---

# 论文笔记：Offline vs Online Learning in Model-based RL

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Max Planck Institute |
| 日期 | RLC 2025 |
| 代码 | https://github.com/swsychen/Offline_vs_Online_in_MBRL |
| 关键贡献 | 系统对比 offline/online/tandem 三模式的 DreamerV3 训练 |
| 与我们的关系 | 验证在线交互对 WM 的必要性 |

---

## 一句话总结

> 用 DreamerV3 对比了 passive (offline)、active (online)、tandem (双胞胎) 三种训练模式，发现 **online 在 state coverage 和 final performance 上显著优于 offline**，但 offline 也能学到有意义的行为。

---

## 核心实验设计

### 三种训练模式
1. **Passive (offline)**: 只训 WM，imagination RL，无环境交互
2. **Active (online)**: 标准 DreamerV3 在线交互
3. **Tandem**: 两个 agent 共享同一数据序列—一个 active 交互，另一个被动学习相同数据（控制变量，消除 exploration 差异）

### 任务
- DeepMind Control Suite (DMC)
- Multiworld, Metaworld（目标条件操作）
- MinAtar（Atari 简化版）
- ExORL tasks（state coverage 分析）

## 关键发现

1. **Online 显著优于 offline**: 在大部分任务上 online RL 最终性能比 offline RL 高 30-50%
2. **Tandem agent 与 Active agent 性能几乎相同**: 说明性能差距主要来自 **数据覆盖**，不是 exploration strategy 本身
3. **Offline 也能学到非平凡策略**: 但会 suboptimal，尤其在稀疏 reward 任务上
4. **State coverage**: online 探索覆盖了 offline 数据从未见过的状态，这些状态对最优策略至关重要

## 与我们的关联

- 直接验证了我们需要 online 交互的必要性
- 但也说明 **offline 数据质量决定上限**：我们的 GT warmup 就是在改善 offline 数据质量
- Tandem 实验的启示：如果我们的 WM 在 offline 数据上能准确预测，那 imagination RL 应该能学到东西 → 我们需要更多、更多样的 offline 数据
- **关键**: 当前 exiD 数据虽然不少（6329 条 merge），但多样性可能不够（全是德国高速汇入场景）

---

## 笔记时间

2026-05-16
