# BYOL-Drive: Representation Learning via Probabilistic World Modeling

> MDPI Machines 13(3):231, 2025 | [DOI](https://www.mdpi.com/2075-1702/13/3/231)

## 核心问题

DreamerV3 类世界模型依赖 decoder 重建图像，计算开销大。BYOL 可以无解码做表征学习，但缺少时序建模。

## 方法

**RSSM + BYOL 融合**：将 Dreamer 的 RSSM 时序建模与 BYOL 的无解码自监督表征结合。

```
BEV → Encoder → RSSM (时序建模)
                    ↓
              projector → latent
                    ↓
          BYOL-style 对比损失（在线网络 vs target 网络）
```

- 完全 **decoder-free**，不在像素空间重建
- BYOL 提供表征去相关（与 Barlow Twins 同族方法）
- RSSM 提供时序一致性

## 与我们工作的关系

- **最强关联**：Barlow Twins 和 BYOL 是同族方法（都通过特征去相关避免坍缩）
- **我们的区别**：
  1. 我们额外用 SIGReg（信息正则化）
  2. 我们加入 road/vehicle 稀疏监督
  3. 我们的下游是 policy 而非纯 planning
- **可引用**：作为 "decoder-free + 自监督表征学习" 路线的直接先例

## 核心引用点

> "BYOL + RSSM fusion demonstrates that decoder-free representation learning is viable for autonomous driving world models, eliminating the need for pixel-space reconstruction."
