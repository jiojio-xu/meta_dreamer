# 毕设实验方案

> 高速公路匝道汇入场景中解码器无关的隐式世界模型训练方法研究

---

## 〇、叙事逻辑：问题发现 → 根因分析 → 方案设计 → 实验验证

### 0.1 问题发现

**现象一：DreamerV3(KL)后验坍塌**

| 训练步数 | KL loss | 特征含义 |
|----------|---------|---------|
| step 100 | 1.00 | posterior已退化 |
| step 1000 | 1.00 | 持续卡死在free_bits地板 |

KL loss精确等于free_bits下限(β=1.0)，posterior q(s_t|h_t,e_t)携带场景信息量为0。

**现象二：SIGReg on 离散 one-hot loss反向暴涨**

| step 100 | step 1000 | 趋势 |
|----------|-----------|------|
| 0.03 | 2.43 | **暴涨81倍** |

SIGReg作用于离散one-hot(n_classes=64, dim=32)→稀疏离散分布被强行对齐到连续高斯N(0,I)，数学上不可能收敛。

**现象三：原始Barlow Twins on-diagonal约束失效**

实验验证：Barlow loss≈3.16，>90%来自对角线不匹配(1-C_ii)²。驾驶场景中t和t+k帧之间车辆真实移动，特征理应不同。强制对角线→1等于逼迫模型忽略时序动态。

### 0.2 根因分析

#### KL坍塌的加速机制

```
KL( q(s_t | h_t, e_t) || p(s_t | h_t) )
     ↑ 后验（有观测）       ↑ 先验（无观测）
```

两个分布**都在学习**，可以"合谋"坍缩：

1. 重建loss → 要求q编码BEV视觉细节
2. KL loss → 要求q不偏离p
3. p只看h_t（无观测e_t）→ 能力不足以预测64×64所有像素
4. 双方的纳什均衡 → q≈p≈常数分布

**关键洞察**：KL是**相对约束**——度量q和p之间的距离。当p弱时，q被拉着一起弱。free_bits=1.0只是兜底，不解决根本问题。

#### 离散→高斯矛盾

RSSM的stochastic state经过Gumbel-softmax后是one-hot向量（32×64类，每32维1个1其余63个0）——稀疏离散分布。SIGReg通过Cramér-Wold定理要求匹配N(0,I)的所有1D边缘——这需要连续、对称、单峰的分布。

loss不降反升恰恰证明模型在**正常学习**——学到了更sharp的one-hot（信息更多），反而偏离高斯假设。问题不在优化器，在**约束对象选错了**。

#### 像素重建与决策的错配

64×64 BEV图中车辆占~20像素，道路占~30%面积。模型>70%算力重建"空白路面"。决策需要的时空因果结构（车辆相对位置、速度、gap大小）被视觉噪声稀释。

### 0.3 方案：三项改进

```
传统 DreamerV3:
BEV → Encoder → RSSM → Decoder → pixel_MSE  ← 重建所有像素
                         ↓
                   KL(q||p)  ← 相对约束，可合谋

本文:
BEV → Encoder → RSSM → Barlow(off-diag only) ← 仅维度解耦
                   SIGReg(deter, logits)     ← 绝对约束，无处可逃
                         ↓
                   Actor/Critic
```

**改进1**：删掉CNN解码器（~12M参数，~30%计算量）

**改进2**：Barlow Twins仅非对角线解耦——去掉on-diagonal时间不变性约束，只保留维度去冗余。驾驶场景中t帧和t+k帧的差异是真实的，不应惩罚。

**改进3**：SIGReg作用于连续状态——deter(GRU 1024-dim连续) + stoch_logits(Gumbel采样前2048-dim连续值)，而非离散one-hot。

#### SIGReg数学原理

**Cramér-Wold定理**：两个d维分布的联合分布相同 ⟺ 所有方向上的1D投影相同。

利用此定理，SIGReg只需在随机投影方向上检验：
```
T = Σ_{投影方向v} ∫ |(1/N)Σ exp(it·⟨x_j,v⟩) - exp(-t²/2)|² · w(t) dt
```

- 将隐状态投影到1024个随机高斯方向
- 每方向用Epps-Pulley检验比较经验特征函数与N(0,1)的CF
- 64个积分节点、权重exp(-t²/2)

loss→0 ⟺ 分布→N(0,I)（Cramér-Wold保证）。

#### KL vs SIGReg 本质区别

| | KL | SIGReg |
|------|------|------|
| 约束对象 | q和p之间的**相对**距离 | 隐状态与N(0,I)的**绝对**距离 |
| 目标 | 可学习的p(s_t\|h_t) | 固定的N(0,I) |
| 是否能合谋 | ✅ 两者可同时退化 | ❌ N(0,I)不会让步 |
| 超参数 | β, free_bits, KL balancing | 仅λ∈[0.01,0.2] |
| 作用域 | 离散categorical分布 | 连续实值状态 |

#### Barlow 新设计：仅非对角线

```
原始: L = mean((1-diag)²) + λ·mean(off_diag²)
           ↑ 时间不变性       ↑ 维度解耦

本文: L = mean(off_diag²)
           ↑ 仅维度解耦

原因: 驾驶场景中 t 和 t+k 之间车辆真实移动，
     特征理应不同。强制对角线→1 等于逼模型
     忽略时序动态（实验验证此约束占比>90%loss）。
```

---

## 一、Phase 1：离线数据收集 ✓

### 1.1 已完成

- exiD 7个Location高速匝道汇入场景 → **6329条成功汇入轨迹**
- 7个Location的地图转换 + MetaDrive BEV渲染验证
- 4步数据清洗 + 轨迹索引缓存 (`exid_merge_cache.json`)
- 奖励函数设计（return 均值 96.3）
- HPC批量收集（3× L40 GPU并行），npz自动同步

### 1.2 数据统计

| Location | npz条数 | 用途 |
|----------|---------|------|
| loc0 | 607 | 训练 |
| loc2 | 1411 | 训练 |
| loc4 | 1982 | 训练 |
| loc5 | 1783 | 训练 |
| loc6 | 546 | 训练 |
| **Train合计** | **6329** | |
| loc1 + loc3 | 3850 | 验证（保留分布） |

### 1.3 数据格式

```
track{T}.npz:
  bev_images:  (T, 300, 400, 3) uint8    → 中心裁剪 → 300×300 (原始分辨率)
  actions:     (T, 2) float32            # [steering, throttle]
  rewards:     (T,)  float32
  dones:       (T,)  bool
  positions:   (T, 2) float32            # [x, y] (CSV 原始坐标)
  lanelet_ids: (T,)  int32               # Lanelet2 ID
```

---

## 二、Phase 2：世界模型训练

### 2.1 实验矩阵

| # | 缩写 | 方法 | 解码器 | 正则化 | SIGReg作用位置 | JobID |
|---|------|------|--------|--------|---------------|-------|
| 1 | **KL-base** | DreamerV3(KL) | ✓ CNN | KL div | — | 1432883 |
| 2 | **SIG-old** | SIGReg离散one-hot | ✓ CNN | SIGReg | 离散one-hot | 1432884 |
| 3 | **SIG-deter** | SIGReg连续+解码器 | ✓ CNN | SIGReg | 连续deter+logits | 1432885 |
| 4 | **DF** | Decoder-Free Barlow | ✗ | Barlow(off-diag) | — | 1432886 |
| 5 | **DF+SIG** | 本文完整方法 | ✗ | Barlow+SIGReg | 连续deter+logits | 1432887 |

### 2.2 共同超参数

```yaml
batch_size: 32
batch_length: 50
learning_rate: 3e-4
total_steps: 500000
bev_size: 300                   # 中心裁剪后原始分辨率，不 resize
bev_downsample: cnn             # 可学习 CNN stride-2 下采样 (300→150→encoder)
cnn_factor: 2                   # 下采样因子
encoder: CNN (enc_depth=64 → [128,192,256,256] + AdaptiveAvgPool2d(4))
RSSM: deter_dim=1024, stoch_dim=32, stoch_classes=64
hidden_dim: 512
log_every: 50
save_every: 2000
seed: 42
```

### 2.3 本文方法特有超参数

```yaml
# Barlow (仅非对角线解耦)
barlow_lambda: 0.005
barlow_k: 1

# SIGReg (作用于连续状态)
sigreg_lambda: 0.1
sigreg_projections: 1024
sigreg_target: "deter+logits"
```

### 2.4 SIGReg 作用对象详解

| 被约束的向量 | 维度 | 含义 | 离散/连续 |
|-------------|------|------|-----------|
| deter | 1024 | GRU确定性状态 | **连续** |
| stoch_logits (后验) | 2048 | Gumbel采样前logits | **连续** |
| prior_logits (先验) | 2048 | 先验网络输出的logits | **连续** |

SIGReg对齐三者到N(0,I)。先验贡献权重×0.5。

### 2.5 Barlow 作用对象

RSSM feature = concat(deter, stoch_flat) = 3072维连续向量

互相关矩阵 C(3072×3072) = z_t^T · z_{t+k} / N

仅惩罚 off-diagonal²，不对对角线施加任何约束。

### 2.6 评估指标

| 指标 | 适用模型 | 含义 |
|------|----------|------|
| **KL loss** | KL-base | 是否卡死在1.0（坍塌） |
| **SIGReg loss** | SIG-* | 是否下降→稳定（健康）vs 上升（问题）|
| **Barlow off-diag** | DF, DF+SIG | 特征维度解耦程度，低=无冗余 |
| **Reward/Continue loss** | 全部 | 监督任务精度 |
| **训练速度** | 全部 | 有无解码器的速度差异 |

### 2.7 预期结果

| 指标 | KL-base | SIG-old | SIG-deter | DF | DF+SIG |
|------|---------|---------|-----------|----|--------|
| 正则化趋势 | 卡死1.0 | 上升 | **下降→稳定** | N/A | **下降→稳定** |
| 训练速度 | 基准 | 基准 | 基准 | **更快** | **更快** |
| 参数量 | 42.5M | 42.5M | 42.5M | **~30M** | **~30M** |

---

## 三、BEV 图像处理管线

RGBCamera 采集 400×300 俯视图 → 中心裁剪为 300×300 正方形 → **可学习 CNN 下采样**。

```
RGBCamera 400×300 (H×W)  →  center-crop H=300,W=300  →  CNNFrontend(s=2)  →  150×150  →  BEVEncoder(4 conv s=2, AdaptivePool)
```

- 全分辨率输入，无 bilinear resize（信息保留）
- CNNFrontend：stride-2 可学习下采样 (300→150)，比固定 bilinear 更好地保留车辆、车道线等任务关键信息
- BEVEncoder：4 层 stride-2 卷积 + AdaptiveAvgPool2d(4×4)，固定 linear 层参数量
- 最终输入模型：(batch, 3, 300, 300) float [0,1]
- 也可用 PixelUnshuffleFrontend（无损空间→通道重排，消融 A8）

---

## 四、Phase 3：BC 预训练

在冻结世界模型的特征空间中，用 GT 动作做行为克隆（Behavior Cloning），给 actor 一个合理起点。

**关键设计决策（2026-05-07 修正）**：使用**序列训练**而非单帧训练。

```
旧方案（单帧，已废弃）:
  obs[t] + dummy_action[0,0] → RSSM init → feature[t]
  → RSSM 无真实动作历史 → 分布错配 → 废弃

新方案（序列，正确）:
  obs[0:L] + real_actions[0:L] → RSSM observe → features[0:L]
  → RSSM 接收真实 GT 动作 → 与 WM 训练分布一致
  → 对所有 L 帧: MSE(actor(feature[t]), GT_action[t])
  → 单次 WM 前向，L× 训练信号
```

| | 旧（单帧） | 新（序列） |
|---|---------|---------|
| RSSM 输入动作 | dummy `[0,0]` | **真实 GT actions** |
| 每步训练帧数 | 1 | **50** (seq_len) |
| 与 WM 训练一致性 | ❌ 不匹配 | ✅ 完全相同 |
| 瓶颈 | per-frame I/O | preload 消除 |

**设计动机**（来自 DAPO 实验教训）：
- 从零开始的 DAPO 在线训练无法学会汇入（actor 无合理先验）
- WM 想象训练出的 actor 完全不可用（WM 无法模拟危险状态）
- BC 用 GT 数据给 actor 注入基本驾驶能力，DAPO 在此基础上微调

Phase 3 输出指标：BC loss, action MSE。**不可输出汇入成功率/碰撞率**（不接触真实环境）。

---

## 五、Phase 4：DAPO 在线微调与闭环评估

使用与训练数据**相同的环境设置**，在验证集（loc1, loc3）上闭环评估。

从 BC 初始化的 actor 出发，在真实 MetaDrive 环境中用 DAPO 微调。K=8 条轨迹组内对比 advantage，无需 critic。

```
验证环境：exiD loc1 + loc3 SUMO 地图 + 真实交通流回放
  - ScenarioOnlineEnv + ScenarioDescription（与 Phase 1 数据收集完全一致）
  - 自车由 WorldModelPolicy 控制
  - 背景车辆按 exiD 轨迹回放
  - WM 冻结，仅更新 actor
```

### DAPO 核心设计（参考 arXiv:2503.14476）

```
每个 start state: actor 采样 K=8 条 action 序列
  → WM 推演 H=15 步 → 累计 reward
  → advantage = (Ri - mean(R_group)) / std(R_group)
  → Clip-Higher: pos_adv clamp(3.0), neg_adv clamp(-1.0)
  → Dynamic Sampling: 过滤 std<1e-4 的无信号组
  → Collision proxy: continue_head 预测 < 0.3 视为碰撞风险, weight=5.0
```

| 指标 | 目标 |
|------|------|
| 汇入成功率 | > 80% |
| 碰撞率 | < 5% |
| 平均episode reward | > PPO baseline |

### Phase 4 与 Phase 1 的环境一致性

| | Phase 1 数据收集 | Phase 4 闭环评估 |
|---|---|---|
| 地图 | exiD SUMO .net.xml | **相同** |
| 背景车流 | exiD ScenarioDescription 回放 | **相同** |
| BEV 渲染 | RGBCamera 400×300 + crop | **相同** |
| 自车控制 | ReplayEgoCarPolicy（轨迹回放） | **WorldModelPolicy（WM + DAPO 策略）** |
| 输出 | npz (BEV + action + reward) | 汇入成功率 / 碰撞率 / episode reward |

---

## 六、消融实验

| 编号 | 消融项 | 变量 | 目的 |
|------|--------|------|------|
| A1 | 正则化方法 | SIGReg / KL / none | 对比正则化贡献 |
| A2 | SIGReg作用位置 | 离散one-hot / 连续logits / deter / deter+logits | 定位最优作用点 |
| A3 | λ_sigreg | {0.01, 0.05, 0.1, 0.2, 0.5} | 敏感度分析 |
| A4 | 解码器 | 有/无 | 检验重建必要性 |
| A5 | Barlow on-diagonal | 有/无 | 检验时间不变性约束害处 |
| A6 | Barlow k步长 | {1, 2, 5} | 时序范围 |
| A7 | 想象horizon H | {5, 10, 15, 20} | 规划视野 |
| A8 | BEV前端架构 | CNNFrontend vs PixelUnshuffleFrontend vs bilinear resize | 信息保留对比 |
| A9 | 拓扑引导世界模型 | 相位预测辅助头（3类：ramp/merge/main） | 是否增强WM对匝道→主路拓扑转换的感知 |

---
## 七、拓扑引导世界模型（Topology-Guided WM）

### 7.1 设计动机

匝道汇入天然是三阶段过程：匝道加速 → 汇入换道 → 主路巡航。

**Phase 标签来源（2026-05-11 更新）**：从 SUMO 地图拓扑提取每个 location 的 **geometric merge endpoint**（匝道 lane 在 junction 处连接到主路的固定几何点）。不再使用 per-vehicle `merge_idx`（每个司机的变道帧，同一匝道可有 184 个不同值），改用车辆位置与固定 merge endpoint 的空间距离划分阶段。

每个 location 的 geometric merge endpoint 在 `merge_endpoints.json` 中：
| Loc | Name | 匝道数 | Merge Endpoint |
|-----|------|--------|---------------|
| 0 | cologne_butzweiler | 1 | (379.3, -228.6) |
| 1 | cologne_fortiib | 2 | (413.6, -229.9), (539.0, -333.3) |
| 2 | aachen_brand | 1 | (762.4, -249.9) |
| 3 | bergheim_roemer | 1 | (206.3, -117.4) |
| 4 | cologne_klettenberg | 2 | (266.6, -135.1), (476.1, -253.2) |
| 5 | aachen_laurensberg | 1 | (396.2, -222.6) |
| 6 | merzenich_rather | 1 | (202.4, -190.1) |

**初始方案（Phase 2, 已废弃）**：在 RSSM 特征上添加三分类相位预测辅助头，强制 WM 学习拓扑转换表征。

**废弃原因**（实验验证）：
- Barlow（off-diagonal→0）+ SIGReg（分布→N(0,I)）与 PhaseHead（需要维度协同编码"merge zone"）梯度对抗
- 训练指标：phase_accuracy 从 step100 的 0.83 降至 0.28-0.55 波动，loss_phase 先降后升（0.64→0.72）
- **三目标博弈无解**：两个正则化推→无结构，分类头推→有结构，phase_head_weight=1.0 被压制

**修正方案（Phase 3）**：将相位头从 WM 移至 Actor 内部。

```
理由: WM = "世界是什么样的"（纯自监督，不干扰表征）
     Actor = "在哪个阶段该怎么做"（拓扑引导决策，不是感知）

Phase 3 BC: actor 内部特征 → 同时预测 action + phase
            L = MSE(action_pred, GT) + λ · CrossEntropy(phase_pred, GT_phase)
            ↑ WM冻结，无Barlow/SIGReg干扰
```

**优势**：
- WM 不受干扰，Barlow+SIGReg 正常收敛
- Actor 内化 phase-conditioned policy，DAPO 微调起点更结构化
- 与论文叙事一致：WM 负责表征，Actor 负责阶段感知决策

### 7.2 实现方案

```python
# Phase 3 BC: actor 内部添加相位头
feature = WM.get_feature(state).detach()
h = actor.net(feature)                         # actor backbone (512-dim)
action_pred = actor.mean_head(h)
phase_pred = phase_head(h)                     # MLP(512→256→3)

L_BC = MSE(action_pred, action_gt) + λ_phase * CrossEntropy(phase_pred, phase_label)
```

| 相位 | 标签 | 定义 | 时长（中位） |
|------|:----:|------|-------------|
| Pre-merge (匝道) | 0 | `distance(ego, merge_endpoint) > radius` | ~6.4s (160f) |
| Merge zone (汇入区) | 1 | `distance ≤ radius` (首次进入 + merge_zone_frames) | ~0.8s (20f) |
| Post-merge (主路) | 2 | `merge_frame + merge_zone_frames` 之后 | ~2s+ (50f+) |

- **merge_endpoint**：每个 on-ramp 的唯一几何汇入终点（固定物理位置，从 SUMO 拓扑提取）
- **radius**：`merge_zone_radius = 25.0m`（可配置），车辆距终点 <25m = 进入汇入区
- **geometric merge frame**：offline_buffer 在加载时用 npz `positions` 自动计算首帧进入 25m 范围的帧号，不再依赖 per-vehicle `merge_frame_idx`
- **Fallback**：若 npz 无 positions 数据，回退到原有的 `merge_frame_idx`
- **极轻量**：PhaseHead 仅 ~0.2M 参数（MLP(512→256→3)，加在 actor 内部）
- **Phase 4 扩展**：阶段条件奖励函数可在 DAPO 微调时使用

### 实现细节（offline_buffer.py）

```python
# _compute_geometric_merge_frame(positions):
# 对所有 location 的 merge endpoints 计算距离
# 返回首次进入 merge_zone_radius (25m) 的帧号
dists = np.linalg.norm(positions[:, None, :] - endpoints[None, :, :], axis=-1)
in_zone = dists.min(axis=1) < radius
merge_frame = np.argmax(in_zone)

# Phase labeling:
phase = zeros(seq_len)
phase[frames >= merge_frame]                      = 1  # merge-zone
phase[frames >= merge_frame + merge_zone_frames]  = 2  # post-merge
```

### 7.3 实验命名

| 缩写 | 完整名称 | 阶段 | 说明 |
|------|----------|------|------|
| **DF+SIG+P2Topo** | Phase 2 拓扑辅助头（消融） | P2 | 🔄 1453909，梯度冲突观察中 |
| **DF+SIG+P3Topo** | Phase 3 Actor 相位条件 | P3 | ⬜ 待实现 |
| DF+SIG | 本文完整方法（无拓扑辅助） | 基线 | — |

### 7.4 评估指标

- **P2Topo**（消融）：监控 phase_accuracy vs Barlow/SIGReg 的对抗趋势
- **P3Topo**（主方案）：BC 中 phase accuracy + 最终 P4 survival 对比基线

## 八、辅助监督信号：速度预测 + 空间布局预测

### 8.1 动机：reward 预测信号太弱

当前 Phase 2 decoder-free world model 唯一的监督信号是 reward prediction（MSE）。问题是：
- Reward 是人工设计的标量函数（W_SPEED_FRAC + W_ACCEL + …），不可从单帧 BEV 直接观测
- Reward loss 在 step 100 就降到 ~0.01，之后不再下降 → 没有提供持续的学习信号
- Barlow+SIGReg 防止了表征坍塌，但没有迫使 WM 学习丰富的场景动态

**改进**：添加更强的监督信号 —— ego speed（从 position 差值计算）和 coarse spatial layout（低分辨率 BEV）。

### 8.2 设计

| 头 | 输出 | 标签来源 | 损失 | 维度 |
|---|------|---------|------|------|
| **SpeedHead** | ego speed (m/s) | positions Δ/Δt (npz 已有) | MSE | 1 |
| **SpatialHead** | coarse BEV (R×R×3) | 下采样 BEV 帧 (R=32) | MSE symlog | 32×32×3=3072 |

- SpeedHead: MLP(feature_dim → 256 → 1)，预测自车速度
- SpatialHead: MLP(feature_dim → 512 → 3×R×R)，预测低分辨率 BEV 布局
- 两个头都从 RSSM feature（deter+stoch_flat）预测
- **零额外数据成本**：speed 从已有 positions 计算，spatial 从已有 BEV 下采样

### 8.3 与解码器重建的本质区别

| | 全解码器 | SpatialHead (本文) |
|---|---------|-------------------|
| 输出分辨率 | 300×300 (90k px) | 32×32 (1k px) |
| 参数量 | ~12M (CNN decoder) | ~2M (MLP) |
| 计算量 | ~30% 总 FLOPs | <5% 总 FLOPs |
| 目标 | 像素级重建 | 空间布局摘要 |
| 论文定位 | DreamerV3 baseline | 轻量替代 |

### 8.4 训练范式：表征学习 + 模仿 ≠ 离线 RL

```
Phase 2 (表征学习): Barlow + SIGReg + speed → WM 编码场景动态
Phase 3 (模仿学习): 序列 BC → Actor 模仿人类驾驶
Phase 4 (在线 RL):  DAPO → Actor 在真实环境中微调

离线阶段 = 表征学习 + 模仿（非 RL），只有 Phase 4 是 RL。
```

> 论文定位：**面向 model-based RL 的解码器无关世界模型**。
> 核心贡献在表征学习（decoder-free + Barlow + SIGReg），下游 BC→DAPO 管线是验证表征质量的手段。

---

## 九、实验状态

| Phase | 内容 | 状态 |
|-------|------|------|
| Phase 1 | 数据收集 | ✅ 完成（6329条npz） |
| Phase 2 | 300×300 + CNN/unshuffle 前端世界模型训练 | ✅ step5050 |
| Phase 2 | 300×300 + speed 辅助监督 v1 (MSE raw, λ=1.0) | ❌ speed loss震荡3-42 |
| Phase 2 | 300×300 + speed 辅助监督 v2 (symlog, λ=0.1) | 🔄 1464967 running |
| Phase 2 | 300×300 拓扑引导世界模型 (DF+SIG+P2Topo) | ❌ 停止（梯度冲突） |
| Phase 2 | Plan A: Phase-Conditional RSSM + JEPA(k=125) | 🔄 1472091, gpu8010 |
| Phase 2 | Plan B: MoE RSSM(3exp) + JEPA(k=125) | 🔄 1472092, gpu8010 |
| Phase 2 | **Traj+Veh+Curv** (密集回归头: TrajH125 + Vehicle N=5 + Curvature) | 🔄 1480109, gpu8002 |
| Phase 2 | Traj 基线 (TrajH125 only, 无Veh/Curv) | 🔄 1478738, gpu8002 |
| Phase 2 | **SIGReg logits消融** (同上+Vehicle+Curv, sigreg_target=logits, 不推h_t) | 🔄 1482759, gpu8014 |
| Phase 3 | BC 序列预训练（CNN WM, 2000步） | ✅ 1462967 (best=0.0036) |
| Phase 3 | BC 旧版（单帧64×64, vanilla + Topo） | ❌ 停止（单帧RSSM分布错配） |
| Phase 4 | P4 直接 eval (CNN P2, random actor) | ✅ 1463046 (79.5% surv, 27/464步) |
| Phase 4 | P4 eval (CNN P2 → BC actor) | ✅ 1464968 (79.5% surv, BC actor≈0) |
| Phase 4 | **Online DreamerV3 v3** (DreamerV3 interleaved: WorldModelPolicy + BC aux + off-road/vehicle proximity reward + waypoint nav) | 🔄 1478186(no-wp) 1478187(wp) gpu8003/8018 |
| 反思 | WM 表征为什么不够 | ✅ 已完成分析（见 experiment_results.md）|
| **修复** | **GT动作物理匹配 (decision_repeat+throttle)** | ✅ 2026-05-17 (本地验证通过, HPC Job 1500741) |

### 训练速度优化

| 阶段 | 瓶颈 | 解决方案 |
|------|------|----------|
| Phase 2 (原) | ~27s/step CPU 磁盘 I/O（每步随机读32个npz） | --preload：6329条npz加载到~8GB内存 |
| Phase 2 (优化后) | 预期 5-8s/step | 10-15x 提速 |
| Phase 3 | 仅采样1帧起始观测 | ~1.2 fps（无需磁盘瓶颈） |

---

## 九、论文图表规划

| 图表 | 内容 |
|------|------|
| Fig 1 | 7个Location BEV场景 + 汇入轨迹叠加 |
| Fig 2 | KL-base后验坍塌 vs DF+SIG正常训练 t-SNE对比 |
| Fig 3 | 方法框架图（无解码器架构） |
| Fig 4 | 训练曲线对比（5组正则化loss + Barlow + rec） |
| Fig 5 | 消融结果表 |
| Fig 6 | 互相关矩阵可视化（Barlow前/后对比） |
| Tab 1 | 主实验结果 |
| Tab 2 | 消融结果 |

---

## 十、方案修正 (2026-05-09): 密集监督 + 阶段感知 Dynamics

### 10.1 动机

3标量(reward+speed+continue)无法引导3072维特征。P4 eval 一致显示79.5% "survival"（实为驶出道路，非汇入成功）。

### 10.2 JEPA k=125 (5秒预测)

| 组件 | 说明 |
|------|------|
| **输入** | feature[t] (3072-dim) + actions[t:t+125] (250-dim) |
| **Predictor** | MLP(3072+250→1024→1024→3072) with LayerNorm+SiLU |
| **目标** | feature[t+125] with stop-gradient (BYOL-style) |
| **设计动机** | 5s后的feature必须编码道路曲率、他车速度、汇入间隙 |

vs k=1: 40ms特征几乎不变 → JEPA trivial → 无梯度信号。

### 10.3 Phase-Conditional RSSM (Plan A)

三套独立dynamics head，GT phase标签路由（标签来自 geometric merge endpoint 距离判断）：

```python
phase_idx = phase_labels[t]  # 0=pre-merge, 1=merge-zone, 2=post-merge
h, s_post, s_prior = prior_nets[phase_idx](h), post_nets[phase_idx](h, embed)
```

Imagination: 用 `phase_classifier(h)` 预测phase并路由。

### 10.4 MoE RSSM (Plan B)

Router + 3 Experts自发现phase分工：

```python
router_probs = softmax(MLP(h))           # (B, 3)
prior = Σ router_probs[i] * prior_expert_i(h)
post  = Σ router_probs[i] * post_expert_i(h, embed)
L_lb = 0.01 · KL(mean(router_probs) || uniform)
```

### 10.5 实验矩阵（Plan A/B）

| # | 缩写 | 配置 | WM JobID | 状态 |
|---|------|------|----------|------|
| 14 | **PhaseCond** | Plan A: PhaseCond RSSM+JEPA(k=125)+Traj+Speed+PhaseHead | 1472091 | 🔄 gpu8010 |
| 15 | **MoE** | Plan B: MoE RSSM(3exp)+JEPA(k=125)+Traj+Speed | 1472092 | 🔄 gpu8010 |

**早期结果 (step ~7500)**:

| 指标 | Plan A (PhaseCond) | Plan B (MoE) | 解读 |
|------|-------------------|-------------|------|
| **JEPA loss** | 0.0356 | **0.00178** | MoE 20x better，soft routing 共享梯度 |
| Phase acc | ~70% | N/A (无显式phase head) | MoE 隐式发现阶段分工 |
| barlow | 正常 | 正常 | 均收敛 |
| sigreg | 正常 | 正常 | 均收敛 |

> **MoE 优势**: Router softmax 保持所有 expert 梯度流动，前期共享表征基础后自然分化。
> Phase-Conditional hard routing 每个 expert 仅见 ~1/3 数据，早期训练慢 20x。

**共同参数**: batch=4, batch_length=130, bev=300×300, CNN s=2, Barlow λ=0.005, SIGReg λ=0.1, Speed λ=1.0, JEPA λ=0.1, Traj λ=0.1, H=10

**共同修复**:
- Phase label bug (post-merge从未赋值) — offline_buffer.py 修复
- `--batch-length` CLI参数缺失 — main.py 添加

### 10.6 SLURM 命令

```bash
# Plan A: Phase-Conditional RSSM
python main.py --phase phase2 --reg sigreg --sigreg-target deter+logits \
    --use-decoder False --barlow-lambda 0.005 --barlow-k 1 \
    --bev-downsample cnn --cnn-factor 2 \
    --batch-size 4 --batch-length 130 \
    --use-speed-head --speed-head-weight 1.0 \
    --use-jepa --jepa-weight 0.1 --jepa-k 125 \
    --use-traj-head --traj-head-weight 0.1 --traj-horizon 10 \
    --rssm-phase-conditional --use-phase-head --phase-head-weight 1.0 \
    --data-dir /share/home/u23516/data/exid_dreamer_data \
    --logdir logs/df_phase_cond --wandb-run-name "df_phase_cond_p2"

# Plan B: MoE RSSM
python main.py --phase phase2 --reg sigreg --sigreg-target deter+logits \
    --use-decoder False --barlow-lambda 0.005 --barlow-k 1 \
    --bev-downsample cnn --cnn-factor 2 \
    --batch-size 4 --batch-length 130 \
    --use-speed-head --speed-head-weight 1.0 \
    --use-jepa --jepa-weight 0.1 --jepa-k 125 \
    --use-traj-head --traj-head-weight 0.1 --traj-horizon 10 \
    --rssm-moe --rssm-moe-experts 3 --rssm-moe-lb-weight 0.01 \
    --data-dir /share/home/u23516/data/exid_dreamer_data \
    --logdir logs/df_moe --wandb-run-name "df_moe_p2"
```



---

### 10.7 密集回归头 + SIGReg 消融实验 (2026-05-11)

**动机**: 3标量(speed)不够引导3072维特征。在JEPA+Traj基础上增加更多密集回归信号，同时解决SIGReg可能过度正则化确定性状态的问题。

**回归头扩展**:

| 头 | 类型 | 输入 | 输出 | Weight |
|----|------|------|------|:---:|
| JEPA | 特征自预测 | feature[t] + actions[t:t+125] | feature[t+125] | 0.1 |
| TrajHead | 位置回归 | feature[t] | positions[t+1:t+11] (10步×2) | 0.1 |
| SpeedHead | 标量回归 | feature[t] | speed[t] | 0.1 |
| **VehicleHead** (NEW) | 位置回归 | feature[t] | 5辆周围车相对位置(5×2) | 0.1 |
| **CurvatureHead** (NEW) | 标量回归 | feature[t] | 道路曲率[t] | 0.15 |

**为什么回归头不冲突于SIGReg（而PhaseHead冲突）**:
- SIGReg推特征→N(0,I)，但不禁止单峰结构
- PhaseHead需要特征形成**三模态聚类** → 与N(0,I)互斥
- 回归头只需要特征**某方向携带方差** → 单峰分布也能线性映射任意值
- Barlow要求维度间独立 → **有利于回归**（避免共线维度）

**SIGReg target 消融**:

| 变量 | `deter` (默认) | `deter+logits` | `logits` (新) |
|------|:---:|:---:|:---:|
| 正则化对象 | h_t (GRU 1024-dim) | h_t + z_logits | z_logits (2048-dim) |
| h_t被推→N(0,I) | ✅ 强推 | ✅ 弱推 | ❌ **不碰** |
| 设计理念 | 原始SIGReg论文 | — | 仅管随机层logits，确定性状态自由编码结构 |

**为什么`logits`更合理**: 确定性GRU状态h_t理应编码全部历史结构（道路几何、速度、周围车辆）。推h_t→N(0,I)=推向白噪声，与回归头"保留信息"的需求对撞。只推z_logits→N(0,I)等价于推categorical倾向均匀——这是合理的（随机状态不应该偷记信息）。

**实验矩阵**:

| # | JobID | 配置 | sigreg_target | GPU | 状态 |
|---|-------|------|:---:|-----|------|
| 16 | 1478738 | TrajH125 基线 (无Veh/Curv) | deter+logits | gpu8002 | 🔄 |
| 17 | 1480109 | **TrajH125+Veh+Curv** | deter+logits | gpu8002 | 🔄 |
| 18 | 1482759 | **TrajH125+Veh+Curv (logits消融)** | **logits** | gpu8014 | 🔄 |

**SLURM (实验18)**:
```bash
python main.py --phase phase2 --reg sigreg --sigreg-target logits \
    --use-decoder False --barlow-lambda 0.005 --barlow-k 1 \
    --bev-downsample cnn --cnn-factor 2 --batch-size 16 \
    --use-traj-head --traj-head-weight 0.1 --traj-horizon 125 \
    --use-vehicle-head --vehicle-head-weight 0.1 --n-surrounding-vehicles 5 \
    --use-curvature-head --curvature-head-weight 0.15 \
    --sigreg-lambda 0.1 --total-steps 500000 \
    --data-dir /share/home/u23516/data/exid_dreamer_data \
    --logdir logs/df_sigL --wandb-run-name "df_sigL_logits_s42"
```

**关键观察指标**: Barlow收敛性、JEPA loss、各回归头loss、SIGReg loss绝对值变化

---

## 十一、Phase 4 在线 DreamerV3 (2026-05-09)

### 11.1 动机

离线 P4 全部 79.5% "survival"（实为直行出界）。离线 WM 训练完就冻结，分布偏移永远无法纠正。在线 Dreamer 用真实环境反馈持续修正 WM + AC。

### 11.2 v2 → v3 演进

| | v2 (GT replay, 已废弃) | v3 (True online RL, 当前) |
|---|---|---|
| **采集** | GT expert + OU noise | **WorldModelPolicy 控制 ego** (agent学习自身动作后果) |
| **训练循环** | 每episode后50步训练 | **DreamerV3原版 interleaved**: interact 50步 → train(ratio=32) → repeat |
| **GT引导** | 直接采集GT动作 | **BC auxiliary loss**: MSE(actor(feature), GT_action) + 权重衰减 |
| **Reward** | 阶段感知 | 阶段感知 + **off-road penalty** + **vehicle proximity penalty** |
| **训练触发** | buffer ≥ batch_length 后 | 分数累积: `train_accum += steps × 32/800`, ≥1.0时训练一步 |

### 11.3 v3 核心设计 (DreamerV3-style interleaved loop)

```
while total_episodes < 150:
    if episode_done:
        load next scenario → del env + new ScenarioOnlineEnv → env.reset()
    interact 50 env steps (WorldModelPolicy → buffer.add with GT action)
    if episode_done: save video + log
    train: train_accum += 50 × 32/800 = 2.0 → train 2 steps (WM mixed + AC imagination + BC aux)
    eval every 30 episodes on loc1/3
```

**分数训练累积**（仿 `embodied/run/train.py` 的 `Ratio` 机制）:
- `batch_steps = 16 × 50 = 800`, `train_ratio = 32`
- `train_per_env_step = 32/800 = 0.04` 训练信用/环境步
- interact 50步 → 累积 2.0 信用 → 执行 2 次训练
- 200帧episode → 总计约 8 次训练（分布在整个episode中）

### 11.4 BC Auxiliary Loss

```python
# On real buffer transitions:
feature[t] = RSSM.observe(obs[t], action[t])
pred_action, _ = actor(feature[t])
bc_loss = MSE(pred_action, GT_action[t])

# Total actor loss:
a_loss = REINFORCE(imag_rewards, imag_log_probs) + bc_weight × bc_loss

# BC weight decay: 0.5 → 0.1 over 50% of total episodes
cur_bc_weight = 0.5 × (1.0 - 0.8 × min(episodes/75, 1.0))
```

### 11.5 阶段感知 Reward

| 阶段 | 帧范围 | 奖励 |
|------|--------|------|
| Pre-merge (匝道) | `[0, merge_frame)` | 速度逼近30m/s +0.2, 加速bonus +0.3 |
| Merge-zone (汇入) | `[merge_frame, merge_frame+20]` | 速度维持 +0.3 |
| Post-merge (主路) | `merge_frame+20+` | 速度匹配(离30m/s越近越好) +0.1 |
| 全部 | — | 碰撞 -100, 到达 +10, off-road -2/-10 |
| 全部 | — | vehicle proximity: <2m→-5, <5m→-1 |
| 全部 | — | 步成本 -0.05 |

### 11.6 Waypoint 导航引导 (2026-05-09 NEW)

**动机**: 离线 BC 训练中 actor 输出≈0，在线 DreamerV3 的 actor 需要更强的空间导航引导。从 GT 轨迹计算 future relative positions 作为 actor 输入，使 actor 在 ramp curve 处知道该转多少度。

**Waypoint 设计**:

| 组件 | 说明 |
|------|------|
| **输入维度** | 8-dim: 1s/2s/5s 偏移 (dx,dy) × 3 + merge point (dx,dy) |
| **计算方式** | GT positions[t+k] - positions[t], k ∈ {25, 50, 125} frames |
| **Merge point** | 如果 merge_frame > t, 用 positions[merge_frame] - positions[t]; 否则 (0,0) |
| **投影** | MLP(8→512→512), concat with WM feature (3072→3584) |
| **Imagination** | Zero embed (无GT未来位置) |
| **Actor 改动** | `waypoint_dim=8`, 可选, `--use-waypoint` flag 控制 |

**设计动机**:
- 8 个标量提供 100x SNR 于 2-dim action 信号（10m vs 0.035 steer）
- 匝道曲线处未来 5s 位置包含道路曲率信息
- Merge point 告诉 actor 汇入目标位置
- Zero waypoint during imagination = actor 学习从 WM 特征推断导航（而非依赖 GT cheat）

**CLI**:
```bash
--use-waypoint --waypoint-offsets 1,2,5
```

### 11.7 实验配置

```yaml
WM: df_sig_cnn_jepa_traj/checkpoint_step2000.pt
AC: bc_jepa_traj/checkpoint_bc_best.pt
训练Loc: 0, 2, 4, 5, 6 (每Location 15条, 车流量3档分层)
验证Loc: 1, 3 (每30ep eval 5条)
轨迹选取: 按主路同方向车流量分低/中/高3档, 均匀采样
batch_size: 16, batch_length: 50
policy_steps: 50                          # env步/interaction chunk
train_ratio: 32                           # DreamerV3默认: 训练步/batch_steps
total_episodes: 150
bc_weight: 0.5 (decay to 0.1)
waypoint_dim: 8 (可选, --use-waypoint)    # 1s/2s/5s + merge point 导航引导
waypoint_offsets: 1,2,5
video: logs/online_videos/{loc,rec,track}.mp4
wandb: online-dreamer-v2/online_dreamer_v2
```

### 11.8 当前状态 (2026-05-10)

| Job ID | 名称 | GPU | Episodes | 状态 |
|--------|------|-----|----------|------|
| 1478186 | online_no_wp (baseline) | gpu8003 | ~90 | 🔄 running |
| 1478187 | online_wp (waypoint nav) | gpu8018 | ~90 | 🔄 running |

**早期指标 (ep ~90)**:

| 指标 | No-WP | WP |
|------|-------|----|
| Barlow | 0.00145 | 0.00145 |
| SIGReg | 0.00100 | 0.00098 |
| Actor loss | 0.11 | -0.34 |
| BC loss | 0.00 ⚠️ | 0.00 ⚠️ |
| Env steps | ~3300 | ~3300 |

### 11.9 已修复的关键 Bug (2026-05-10)

| # | 问题 | 症状 | 修复 |
|---|------|------|------|
| 1 | MetaDrive engine singleton re-init | scenario切换时全部报错 | `force_reset_engine()`: 直接清零`BaseEngine.singleton`+`EngineCore.global_config` |
| 2 | `buffer.sample()`返回5值(含waypoints) | `ValueError: too many values to unpack` | 5处调用改用`[:4]`索引或`sample_result[0]` |
| 3 | BC loss两次独立`buffer.sample()` | 特征batch A, GT batch B → BC无意义 | 单次采样复用obs+actions+GT |
| 4 | `is_first`从未设True | 序列跨越episode边界 | `buffer.add(is_first=(start_step==0 and i==0))` |
| 5 | `waypoint_proj[-1]`是SiLU非Linear | `'SiLU' has no attribute 'out_features'` | 改为`[-2]` |
| 6 | Eval env泄漏 | 最后eval env未关闭 | finally+except加env close |

### 11.10 待办: 对齐版P3 BC预训练

当前BC ckpt用`waypoint_dim=0`训练 → online中waypoint_proj层随机初始化，BC loss始终为0。
需写对齐版: waypoint_dim=8, 同WM ckpt, 从CSV计算GT waypoints, 序列RSSM+GT actions训练。

### 11.11 🔑 核心发现: Online-Offline Reward Distribution Gap (2026-05-17)

**根因**: 3个在线实验 (phase_reward / failure_reflection / phase_moe) 全部60% survival, 0% merge success。诊断发现imagination rollout中 reward_head 预测≈常数，导致advantage全是噪声，actor收敛到输出≈0（直行→出界）。

**为什么reward_head失效**: 离线WM用heuristic reward训练（speed/20 + alive - 0.5×|action|），在线环境用phase-aware reward（-10 crash, +10 arrive, phase条件速度奖励）。两个分布截然不同。WM虽在线微调，但RSSM dynamics loss主导 → reward_head被拉回离线分布。

**解决方案: Phase-Conditional Imagination Reward（无需reward_head）**:
- Phase head 在离线训练中达到99%准确率（self-supervised, 无reward依赖）
- Imagination中直接用phase_head提供dense progress signal:
  - phase 0 (匝道): -0.3/步 → 激励加速推进
  - phase 1 (汇入区): +0.5/步 → 激励安全通过
  - phase 2 (主路): +1.0/步 → 最高奖励
- Continue_head检测失败: c<0.3 且 phase<2 → 推断crash/出界 → -10.0惩罚

**论文贡献点**: 前人方法 (DreamerV3, DEMO, Guiding World Models) 隐式假设离线/在线reward同分布。本文首次指出这一分布gap，并提出用self-supervised phase signal在imagination中替代reward_head，无需re-labeling离线数据。

**验证方案** (3 arm):
| Arm | 功能 | 预期 |
|-----|------|------|
| phase_reward | phase_head only imagination reward | 基线: 修复后应有>0% merge |
| failure_reflection | + 失败状态回放 + negative margin loss | 加速crash avoidance |
| phase_moe | + 3 actor-critic pairs + phase soft routing | Phase 1汇入能力最强 |

**Per-Phase Reward 重设计** (2026-05-17):
- 新增 `_compute_vehicle_distances()`: 同向车辆纵/横向距离 + TTC
- Phase 0 (匝道): 加速 + 间隙匹配 + 横向进度 + 低速惩罚 + 后车距离
- Phase 1 (汇入): TTC安全(前/后车) + 横向重叠惩罚 + 速度 + 进度 + 紧急gap
- Phase 2 (主路): 速度保持+稳定 + 跟车安全距离 + 车道保持 + 平滑

### 离线/在线Action分布不匹配 (2026-05-17) — 重大发现

**问题**: BC checkpoint训练的actions和在线`compute_gt_actions()`在完全不同空间:
- 离线.npz存exiD CSV原始值(转向角弧度~0.005, 油门踏板%~0.07)
- `compute_gt_actions()`输出MetaDrive归一化[-1, 1] (throttle mean_abs=0.66)

BC学的是前者, 在线buffer存的是后者 → BC loss永远不收敛。BC输出也无法控制MetaDrive (steering≈0.2°直行)。

**解决**:
1. 移除BC辅助loss: BC checkpoint与在线RL不兼容
2. 纯在线RL: P2 WM + 随机初始化actor + GT warmup seeding
3. 移除waypoint_dim: phase_head已提供等效导航信号, 同时修复BC ckpt维度不匹配bug

**当前配置**: `df_ph/step14000` WM + 随机actor + `explore_std=5.0` + `gt_warmup_per_track=5` + phase_head imagination reward
