---
title: "Dreamer 4: Training Agents Inside of Scalable World Models"
method_name: "Dreamer 4"
authors: [Danijar Hafner, Wilson Yan, Timothy Lillicrap]
year: 2025
venue: "arXiv:2509.24527 (Google DeepMind)"
tags: [world-model, offline-RL, imagination-training, transformer, shortcut-forcing, Minecraft]
image_source: none
arxiv_html: https://arxiv.org/abs/2509.24527
created: 2026-05-16
---

# 论文笔记：Dreamer 4: Training Agents Inside of Scalable World Models

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Google DeepMind |
| 日期 | Sep 2025 |
| 关键贡献 | 首个纯离线（无环境交互）获得 Minecraft 钻石的 agent |
| 与我们的关系 | 离线 WM → 想象 RL 的范式验证 |

---

## 一句话总结

> Dreamer 4 用 **Transformer world model + shortcut forcing** 替代 DreamerV3 的 GRU-RSSM，三阶段纯离线训练：WM 预训练 → BC 微调 → Imagination RL，在 Minecraft 纯离线获得钻石。

---

## 核心创新

### 1. 可扩展的 Transformer World Model
- DreamerV3 的 GRU 在长序列上瓶颈明显（每步 O(d²)）
- Dreamer 4 用 Transformer（self-attention），序列长度可扩展到 256+
- **Shortcut forcing**: 在预测 future latent zₜ 时，将输入 token 直接连接到输出（残差 + 门控），加速收敛

### 2. 三阶段纯离线训练
```
Phase 1: WM pretraining（无标签视频 2500+ 小时）
Phase 2: BC finetune（~100 小时 action-labeled 数据）
Phase 3: Imagination RL（世界模型内纯想象训练）
```
- 全程不需要环境交互
- 在 imagination 中训练的 policy 直接 zero-shot 部署到 Minecraft

### 3. 数据效率
- 仅需 ~100 小时 action-labeled 数据（vs DreamerV3 需要 ~100M env steps）
- 但需要大量无标签视频预训练（2500+ 小时）

## 实验结果

| 指标 | DreamerV3 (online) | Dreamer 4 (offline) |
|------|-------------------|---------------------|
| 获得钻石 | ~100M env steps | 0 env steps |
| 所需数据 | 在线交互 | 100h 标签 + 2500h 无标签视频 |

## 与我们的关联

- Dreamer 4 验证了 **"离线 WM + 想象 RL"** 路径可行性
- 我们 pipeline: Phase 2 (WM) → Phase 3 (BC) → Phase 4 (online RL)
- 差异：我们没有大规模无标签视频，用 Barlow/JEPA 自监督替代
- **启示**: Imagination RL 本身可行，但需要 WM 足够准确。我们的 WM 在 reward prediction 上不行 → 需要 online calibration
- 未来方向：如果能收集更多 offline 多样性数据，可以增加 imagination training 比重

---

## 笔记时间

2026-05-16
