# World4Drive: Intention-aware Physical Latent World Model

> ICCV 2025 | Yupeng Zheng et al. (CASIA + Li Auto + NUS + THU) | [arXiv:2507.00603](https://arxiv.org/abs/2507.00603)

## 核心问题

现有世界模型缺乏物理感知，预测未来时忽略场景几何约束。

## 方法

**Auxiliary supervision via Vision Foundation Models**:

```
BEV → Encoder → RSSM
                  ↓
    ┌─────────────┼─────────────┐
    │             │             │
未来预测    semantic_head   depth_head
              ↑              ↑
         Grounded-SAM    Metric3D v2
         (伪语义标签)    (度量深度)
```

- Grounded-SAM 生成开放词汇语义伪标签 → cross-entropy loss
- Metric3D v2 估计度量深度 → 3D 几何感知位置编码
- Intention-aware: 多模态意图 + 物理潜在表征

## 关键结果

- 相比 LAW：L2 误差降低 18.1%，碰撞率降低 46.7%
- 训练收敛快 3.75×

## 与我们工作的关系

- **同**：都使用 auxiliary supervision 增强表征质量
- **异**：他们用 VFM（Grounded-SAM, Metric3D）生成伪标签，我们用 SUMO 地图 + GT 轨迹（更精确）
- **异**：他们监督语义+深度，我们监督道路+车辆（更面向安全关键）
- **核心论据**：World4Drive 证明了 "auxiliary supervision on world model" 的价值，我们的 road/vehicle 监督是这条路线的自然延伸

## 核心引用点

> "World4Drive shows that adding auxiliary supervision heads to the world model (semantic labels, depth) significantly improves prediction accuracy and planning safety. Our road boundary + vehicle supervision follows the same principle but targets safety-critical elements specifically."
