# LAW: Enhancing End-to-End Autonomous Driving with Latent World Model

> ICLR 2025 | Yingyan Li et al. (CASIA) | [arXiv:2406.08481](https://arxiv.org/abs/2406.08481)

## 核心问题

端到端自动驾驶需要预测未来场景演化。现有方法要么依赖像素重建（计算量大），要么缺乏对未来动态的显式建模。

## 方法

**Decoder-free 隐式世界模型**：不在像素空间预测，而在 latent space 直接预测未来特征。

```
当前帧 → Encoder → latent feature[t]
                         ↓ (action-conditioned predictor)
                    latent feature[t+1] ← 用未来帧真实 feature 监督
```

- **Perception-free 模式**：预测 perspective-view features
- **Perception-based 模式**：预测 BEV feature map

完全不需要 decoder / 图像重建，训练和推理都在 latent space。

## 关键结果

- nuScenes: avg L2=0.62m, avg Collision=0.21%
- NAVSIM: PDMS SOTA
- CARLA Town05 Long: 超越 ThinkTwice, DriveAdapter

## 与我们工作的关系

- **同**：都是 decoder-free 隐式世界模型，不在像素空间预测
- **异**：LAW 定位为 planning 模型（预测轨迹），我们是 world model + 下游 policy
- **异**：LAW 纯自监督，我们加入 road/vehicle 稀疏监督确保表征质量
- **可引用**：作为 decoder-free world model 在自动驾驶中有效性的证据

## 核心引用点

> "Decoder-free latent world models can achieve SOTA planning without reconstructing images, validating the feasibility of implicit representation for autonomous driving."
