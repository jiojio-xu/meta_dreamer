---
title: "RACE-SM: Reinforcement Learning Based Autonomous Control for Social On-Ramp Merging"
method_name: "RACE-SM"
authors: [Jordan Poots]
year: 2024
venue: "arXiv Preprint (Queen's University Belfast)"
tags: [reinforcement-learning, autonomous-driving, on-ramp-merging, social-value-orientation, PPO, SUMO, highway-merging]
image_source: online
arxiv_html: https://ar5iv.labs.arxiv.org/html/2403.03359
created: 2026-04-28
---

# 论文笔记：RACE-SM: Reinforcement Learning Based Autonomous Control for Social On-Ramp Merging

## 元信息

| 项目 | 内容 |
|------|------|
| 机构 | Queen's University Belfast, School of Mechanical and Aerospace Engineering |
| 日期 | Mar 2024 |
| 对比基线 | [[Triest et al.]], [[Lin et al.]], [[Wang et al.]] |
| 链接 | [arXiv](https://arxiv.org/abs/2403.03359) |

---

## 一句话总结

> RACE-SM 提出基于 [[Social Value Orientation]] 的 DRL 奖励函数，通过显式考虑周围车辆效用实现社交礼貌的平行式匝道合流控制。

---

## 核心贡献

1. **SVO 奖励函数**: 基于 [[Social Value Orientation]] 的奖励函数，显式考虑自车和周围车辆的效用，通过角度 $\varphi$ 控制社交合作程度
2. **社交礼貌驾驶**: 证明 prosocial SVO ($\varphi=\pi/4$) 在所有交通密度下实现零碰撞、低冲突、合理间隙定位的社交礼貌合流行为
3. **平行式匝道**: 针对较少研究的平行式 (parallel-style) 匝道合流，支持在合流区域内任意位置合流

---

## 问题背景

### 要解决的问题
自动驾驶车辆在混合交通中完成平行式匝道合流的决策控制，既要安全高效，又要社交礼貌。

### 现有方法的局限
- 现有 DRL 方法奖励函数只关注自车目标，忽略对周围车辆的影响
- 仅关注碰撞率等指标，不考虑近距冲突 (near miss)、间隙定位等社交指标
- 多数研究仅考虑 taper-style 匝道（固定合流点），忽略更常见的 parallel-style 匝道
- 假设所有驾驶员不合作或使用不切实际的交通流假设

### 本文的动机
通过在奖励函数中显式建模周围车辆的效用，结合 [[Social Value Orientation]] 理论，使智能体学习到社交可接受的合流行为。

---

## 方法详解

### 模型架构

RACE-SM 采用 **PPO + SVO Reward** 架构：
- **输入**: 14 维状态向量 $s_t = [V_{EGO}, V_{T1}, V_{T2}, V_{L1}, V_{L2}, V_{AD}, G_{T1}, G_{T2}, G_{L1}, G_{L2}, X, Y, C, N]$
- **Actor-Critic**: 双隐藏层 MLP (width=64), ReLU 激活
- **算法**: [[PPO]]-clip (Stable Baselines3)
- **动作空间**: 14 个离散动作 (13 个加速度 $\pm 3$ m/s$^2$ + 变道)
- **模拟器**: [[SUMO]] 微观交通仿真

### 核心模块

#### 模块1: SVO 奖励函数

**设计动机**: 基于 [[Social Value Orientation]] 理论平衡自车效用与周围车辆效用

**具体实现**:
- 自车效用: $U_{EGO} = w_1 \cdot V_{EGO} + w_2 \cdot \min(V_{L1} - V_{EGO}, 0)$
- 周围车辆效用: $U_{SV} = w_3 \cdot G_0 - w_4 \cdot G_c + w_5 \cdot \min(V_{EGO} - V_{T1}, 0)$
- 合并奖励: $r = U_{EGO}\cos(\varphi) + U_{SV}\sin(\varphi)$
- $\varphi=0$: 纯利己; $\varphi=\pi/4$: prosocial; $\varphi=\pi/2$: 纯利他

#### 模块2: 状态空间设计

**具体实现**:
- 纵向/横向间隙: 前/后车、前前车、后后车共 4 个间隙
- 车辆速度: 自车 + 前1/前2/后1/后2/相邻共 6 个速度
- 自车状态: 纵向位置 $X$、横向位置 $Y$、当前车道索引 $C$、车道总数 $N$
- 10 Hz 采样，归一化处理

#### 模块3: 道路网络

**具体实现**:
- 双车道高速公路 + 渐变式 + 平行式匝道
- 渐变段 75m，平行段 200m，两侧各 150m 高速路段
- 训练交通流: 左道 360 veh/hr，右道 1080 veh/hr
- 50% 不合作驾驶员（训练），25%（测试）

---

## 关键公式

### 公式1: 自车效用

$$
U_{EGO} = w_1 \cdot V_{EGO} + w_2 \cdot \min(V_{L1} - V_{EGO}, 0)
$$

**含义**: 自车追求高速度，但不超过前车速度（否则合流后需要刹车）

**符号说明**:
- $V_{EGO}$: 自车速度
- $V_{L1}$: 前车速度

### 公式2: 周围车辆效用

$$
U_{SV} = w_3 \cdot G_0 - w_4 \cdot G_c + w_5 \cdot \min(V_{EGO} - V_{T1}, 0)
$$

**含义**: 周围车辆偏好大间隙、间隙中心定位、自车速度不低于后车

**符号说明**:
- $G_0$: 合流间隙大小
- $G_c$: 自车偏离间隙中心的距离
- $V_{T1}$: 后车速度

### 公式3: SVO 奖励函数

$$
r = \begin{cases} 0 & \text{before merging zone} \\ C & \text{if crashed} \\ U_{EGO}\cos(\varphi) + U_{SV}\sin(\varphi) & \text{otherwise} \end{cases}
$$

**含义**: 通过 SVO 角度 $\varphi$ 加权自车与周围车辆效用

**符号说明**:
- $\varphi$: [[Social Value Orientation]] 角度
- $C$: 碰撞惩罚常数（负值）

### 公式4: PPO Actor 目标

$$
L_t^{ACTOR}(\theta) = \mathbb{E}_\pi \left[\min\left(z_t(\theta)\hat{A}_t, \text{clip}(z_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]
$$

**含义**: PPO-clip 目标函数，限制策略更新幅度

### 公式5: TTC (Time-To-Collision)

$$
TTC_{T1} = \frac{G_{T1}}{V_{T1} - V_{EGO}}, \quad TTC_{L1} = \frac{G_{L1}}{V_{EGO} - V_{L1}}
$$

**含义**: 与后车/前车的时间碰撞指标，负值或零表示安全

---

## 关键图表

### Figure 1: 匝道类型对比

![Figure 1](https://ar5iv.labs.arxiv.org/html/2403.03359/assets/x1.png)

**说明**: Taper-style（固定合流点）vs Parallel-style（合流区域内任意位置）匝道对比。后者更常见但更复杂。

### Figure 2: SVO 环形模型

![Figure 2](https://ar5iv.labs.arxiv.org/html/2403.03359/assets/x2.png)

**说明**: Social Value Orientation 环形模型。$[0, \pi/2]$ 象限中，$\varphi$ 从 0 到 $\pi/2$ 表示从纯利己到纯利他。

### Figure 4: 观测空间可视化

![Figure 4](https://ar5iv.labs.arxiv.org/html/2403.03359/assets/x4.png)

**说明**: 环境观测空间可视化，包含间隙 $G$、速度 $V$、纵向位置 $X$、横向位置 $Y$ 等 14 维状态。

### Figure 5: SVO 奖励象限

![Figure 5](https://ar5iv.labs.arxiv.org/html/2403.03359/assets/x5.png)

**说明**: SVO 奖励函数使用的 $[0, \pi/2]$ 象限，$\varphi$ 控制利己-利他权重。

### Figure 9: 合流示例轨迹

![Figure 9](https://ar5iv.labs.arxiv.org/html/2403.03359/assets/x9.png)

**说明**: 两个典型合流示例：(1) 找到间隙后立即合流；(2) 让行后车，跟随前车在车道末端合流。

---

## 实验

### 数据集

| 数据集 | 规模 | 特点 | 用途 |
|--------|------|------|------|
| SUMO 仿真 | 100 merges/评估 | 3 种交通密度 (easy/medium/hard) | 训练+评估 |

### 实现细节

- **算法**: [[PPO]]-clip (Stable Baselines3)
- **网络**: 2 隐藏层, width=64, ReLU
- **训练步数**: 15M timesteps
- **采样率**: 10 Hz
- **并行环境**: 20
- **超参**: lr=0.0003, horizon=2048, minibatch=64, epochs=10, $\gamma=0.99$, clip=0.2
- **硬件**: Intel Xeon E3-1240 V6 + NVIDIA Quadro P2000
- **交通模型**: [[Intelligent Driver Model]] (IDM)

### 关键结果

#### Table IV: 不同 SVO 值的驾驶行为对比 (中等密度)

| 指标 | $\varphi=0$ (利己) | $\varphi=\pi/4$ (prosocial) | $\varphi=\pi/2$ (利他) |
|------|:---:|:---:|:---:|
| 碰撞率 (%) | 1 | **0** | 0 |
| 冲突率 (%) | 9 | **2** | 7 |
| 平均合流速度 (m/s) | 21.4 | **24.1** | 24.7 |
| $TTC_{L1}<10$s (%) | 0 | 3 | 9 |
| $TTC_{T1}<10$s (%) | 5 | **0** | 0 |
| $G_c/G_0>0.5$ (%) | 19 | **6** | 36 |

**关键发现**: Prosocial SVO ($\pi/4$) 在所有社交指标上最优，兼顾安全和效率。

#### Table V: Prosocial 模型跨交通密度评估

| 指标 | Easy | Medium | Hard |
|------|:---:|:---:|:---:|
| 碰撞率 (%) | **0** | **0** | **0** |
| 冲突率 (%) | 2 | 2 | 5 |
| 平均合流速度 (m/s) | 23.4 | 24.1 | 23.3 |
| $TTC_{T1}<10$s (%) | 1 | 0 | 2 |
| $G_c/G_0>0.5$ (%) | 6 | 6 | 2 |

**关键发现**: Prosocial 模型在所有密度下保持零碰撞和稳定性能。

### 消融实验

| 配置 | 说明 |
|------|------|
| $\varphi=0$ (无 SV 效用) | 最危险：1% 碰撞，9% 冲突，19% 差间隙定位 |
| $\varphi=\pi/2$ (纯 SV 效用) | 自车受苦：36% 差间隙定位，9% 前车 TTC<10s |
| $\varphi=\pi/4$ (prosocial) | 最佳平衡：零碰撞，2% 冲突，6% 差间隙定位 |

### Table VI: 与文献方法碰撞率对比

RACE-SM 在碰撞率上匹配或超越文献方法 (Triest 4.2%, Wang 0%, Lubars ~0%)，同时引入社交指标评估。

### 超参数

| 名称 | 值 |
|------|------|
| SVO 角度 $\varphi$ | $\pi/4$ (推荐) |
| 权重 $w_1 \sim w_5$ | 0.8, 0.1, 0.5, 0.3, 0.5 |
| 碰撞惩罚 $C$ | -30 |
| 间隙阈值 $d$ | 25m |
| PPO lr | 0.0003 |
| 折扣因子 $\gamma$ | 0.99 |

---

## 批判性思考

### 优点
1. 首次在匝道合流奖励函数中显式建模周围车辆效用
2. SVO 提供可解释的行为调节机制（一个角度参数）
3. 引入社交指标（TTC, 间隙定位, 冲突率）评估驾驶质量
4. 在所有交通密度下实现零碰撞

### 局限性
1. 仅在 [[SUMO]] 仿真验证，未涉及真实数据或高保真度仿真器
2. 单智能体框架，假设周围车辆遵循 IDM 模型
3. 假设完美感知（所有车辆均可观测）
4. 网络规模小 (2x64)，可能限制复杂场景泛化能力
5. 仅验证一种道路拓扑（双车道 + 单匝道）

### 潜在改进方向
1. 结合 [[MetaDrive]] 高保真仿真器验证
2. 多智能体扩展，考虑周围车辆对自车行为的反应
3. 从真实数据（如 [[exiD]] / [[NGSIM]] / [[highD]]）学习交通行为模型
4. 将 SVO 概念扩展到基于世界模型的 RL 框架

### 可复现性评估
- [ ] 代码开源
- [ ] 预训练模型
- [x] 训练细节完整
- [x] 数据集可获取（SUMO 仿真配置）

---

## 关联笔记

### 基于
- [[Social Value Orientation]]: 奖励函数的核心理论框架
- [[PPO]]: 基础 RL 算法
- [[Intelligent Driver Model]]: 周围车辆的行为模型

### 对比
- [[Human-aligned Safe RL for On-Ramp Merging]]: 同为匝道合流 RL 方法，使用 CMDP + 动作屏蔽而非 SVO 奖励
- [[Wang et al.]]: DQN 匝道合流，假设所有驾驶员不合作
- [[Triest et al.]]: A2C 匝道合流，奖励函数仅关注自车目标

### 方法相关
- [[Social Value Orientation]]: 社会心理学概念，描述个体在资源分配中对自身和他人结果的偏好
- [[Time-To-Collision]]: 评估驾驶安全性的关键指标
- [[SUMO]]: 微观交通仿真平台

---

## 速查卡片

> [!summary] RACE-SM
> - **核心**: 基于 SVO 的 DRL 奖励函数显式考虑周围车辆效用，实现社交礼貌合流
> - **方法**: PPO + SVO 奖励 ($U_{EGO}\cos\varphi + U_{SV}\sin\varphi$)，prosocial $\varphi=\pi/4$
> - **结果**: 零碰撞，2% 冲突率，平均合流速度 24.1 m/s，所有密度稳定
> - **环境**: SUMO 仿真，平行式匝道，混合合作/不合作交通

---

*笔记创建时间: 2026-04-28*
