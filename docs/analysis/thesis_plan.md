# 硕士毕业设计计划

> **历史阶段稿**：旧 ExpK/phase 路线仅保留作失败背景。当前论文题目、两个创新点、
> E0-E7 实验和图表交付分别以 `experiment.md` 与 `thesis_figure_table_plan.md` 为准。

> **题目**：基于有模型强化学习的汇入场景自动驾驶决策研究
>
> **英文**：Model-Based Reinforcement Learning for Highway On-Ramp Merge Decision-Making

---

## 一、研究背景与意义

### 1.1 高速公路匝道汇入问题

高速公路匝道汇入（on-ramp merge）是自动驾驶中最具挑战性的交互场景之一。自车在有限加速距离内，需要在动态交通流中找到安全间隙完成换道。该决策需要同时考虑：

- **时间约束**：加速段长度有限，必须在到达终点前完成汇入
- **交互推理**：主路车辆的让行/加速行为不可预测，自车需要推断他车意图
- **安全约束**：任何碰撞不可接受
- **舒适性**：急刹/急转影响乘员体验

### 1.2 现有方法局限

| 方法类型 | 代表 | 优势 | 局限 |
|---------|------|------|------|
| 规则方法 | MOBIL + IDM | 可解释、安全 | 场景泛化差、难以覆盖长尾 |
| Model-free RL | PPO / SAC | 端到端最优 | 样本效率低、需海量交互 |
| 模仿学习 | BC / DAgger | 利用专家数据 | 分布偏移、无法超越专家 |
| 预测+规划 | 轨迹预测+优化 | 模块化可解释 | 预测误差传播、保守策略 |

### 1.3 有模型强化学习的优势

有模型RL通过**学习环境动态的世界模型**，在想象中进行策略训练，显著降低真实环境交互需求：

- 离线数据上学习世界模型 → 想象中训练策略 → 在线微调
- 与纯离线方法不同，具备闭环在线适应能力
- Dreamer系列在Atari、Minecraft、机器人操控等任务上达到SOTA [1]
- TD-MPC2在104个连续控制任务上超越model-free RL，证明世界模型缩放有效 [2]

### 1.4 驾驶世界模型的现有方案与局限

目前驾驶世界模型可归纳为四类：

**（1）RSSM+重建范式（Dreamer系列、MILE）**

MILE [3] 是首个仅用相机输入的驾驶世界模型，采用RSSM+BEV解码器架构。**关键发现**：MILE将图像重建权重显式设为0.0，仅训练BEV语义分割解码器——说明在复杂驾驶场景中，像素重建对世界模型训练无益甚至有害。DreamerV4 [4] 将RSSM替换为2B参数Transformer，但H100上推理仅~20FPS，不适合实时控制。

**（2）视频生成范式（GAIA-1、DriveDreamer、OccWorld）**

GAIA-1 [5]（9.4B参数，64×A100训练15天）、DriveDreamer [6] 等采用扩散/自回归模型生成驾驶视频。**核心矛盾**：视频生成追求视觉逼真度，而RL世界模型需要动力学预测精度+可微性。这些模型：(a) 无法接收RL探索动作并返回奖励，(b) 推理延迟>100ms，无法达到≥10Hz控制，(c) 不可微，无法端到端训练策略，(d) 仅做开环评估，无闭环RL实验 [7]。

**（3）解码器无关范式（DINO-WM、TD-MPC2、LeWorldModel）**

DINO-WM [8] 用冻结的DINOv2特征替代像素重建——证明**重建对世界模型训练并非必要**。TD-MPC2 [2] 隐式世界模型完全无解码器，在MoJoCo/Meta-World上超越DreamerV3。LeWorldModel [9] 进一步证明加入重建loss反而轻微降低规划性能——"JEPA already captures sufficient information"。

**（4）匝道汇入决策**

RACE-SM [10] 针对parallel式匝道汇入提出社会价值导向(SVO)奖励，在SUMO中验证。但采用PPO (model-free)，无世界模型，且仅单车环境感知。匝道汇入场景在现有世界模型文献中几乎未涉及——OccWorld/DriveDreamer限于nuScenes城区低速，无高速汇入验证。

### 1.5 Research Gap

基于以上文献分析，现有驾驶世界模型存在**五个核心缺口**：

1. **像素重建与后验坍塌**：DreamerV3的KL散度是相对约束，q(s_t|h_t,e_t)和p(s_t|h_t)可"合谋"坍缩。MILE已发现重建有害（权重=0），LeWM证实重建降低性能，DINO-WM完全回避重建——但尚无工作系统分析**KL坍塌的数学机制**与**解码器移除后的替代训练目标**。

2. **SIGReg作用空间错配**：LeJEPA [11] 从理论上证明各向同性高斯是最优嵌入分布，SIGReg提供反坍塌保证。但RSSM的随机状态是离散one-hot——SIGReg约束连续分布匹配N(0,I)与离散隐空间存在根本矛盾。**将SIGReg正确作用于连续状态（deter + logits）尚未被探索。**

3. **时序自监督目标的设计缺陷**：原始Barlow Twins强制时间不变性（对角线→1），在驾驶场景中t帧和t+k帧之间车辆真实移动——强迫特征相同等于逼模型忽略动态。**仅保留维度解耦（off-diagonal）的Barlow目标未见报道。**

4. **闭环评估缺失**：绝大多数驾驶世界模型（OccWorld、DriveDreamer、GAIA-1）仅做开环评估，不检验世界模型在策略训练中的闭环效用。

5. **离线到在线的自适应缺失**：离线世界模型和离线actor在闭环控制中会立刻遭遇分布偏移。若世界模型冻结、actor只在想象中更新，早期错误动作会被不断放大，表现为直行出界、碰撞或动作退化。现有驾驶世界模型较少讨论如何把失败交互转化为后续策略改进信号。

**本文核心假设**：去掉像素解码器，用仅非对角线解耦的Barlow Twins替代重建，用SIGReg作用于连续状态替代KL，可以获得稳定的隐式驾驶世界模型；在此基础上引入在线自进化闭环训练，让策略从真实失败轨迹中更新世界模型、奖励和动作分布，缓解离线预训练到闭环驾驶之间的分布偏移。

---

## 二、相关工作

### 2.1 世界模型与RSSM

RSSM（Recurrent State Space Model）是Dreamer系列 [1] 的核心架构，将状态建模分为确定性路径（GRU）和随机路径（离散categorical latent）。标准DreamerV3用KL散度正则化后验-先验距离：L_dyn = β·KL(q(s_t|h_t,e_t)||p(s_t|h_t))。free_bits=1 nat作为最低信息量防线，KL balancing (α=0.8) 控制梯度分配。但KL**本质上是相对约束**——两个分布均可学习，存在非平凡纳什均衡使两者同时退化 [1]。

### 2.2 表示学习正则化

**LeJEPA** [11] 从理论上证明各向同性高斯分布是最优嵌入分布（最大化下游任务互信息下界）。**LeWorldModel** [9] 将此应用于世界模型，用SIGReg（Epps-Pulley特征函数检验 + Cramér-Wold定理保证）替代KL，仅需2项损失、1个超参数。PLDM [12]（ICML 2025最佳论文）采用VICReg（方差+协方差+不变性三重正则化），但需6个超参数、7项损失、训练方差是SIGReg的12倍。

**SIGReg数学原理**：Cramér-Wold定理指出两个d维分布相同⟺所有方向上的1D投影相同。SIGReg在1024个随机高斯方向上投影，每方向用Epps-Pulley检验比较经验特征函数与N(0,1)的CF。SIGReg→0⟺分布→N(0,I)（理论保证）。

### 2.3 解码器无关的世界模型

**DINO-WM** [8] 用冻结的DINOv2 patch特征作为世界模型表示空间，ViT直接在特征空间预测——完全无解码器。**TD-MPC2** [2] 采用隐式世界模型+MPPI规划，无需任何重建损失。**MILE** [3] 在驾驶场景中显式设置图像重建权重=0，仅保留BEV语义分割解码器。LeWorldModel [9] 消融证实加入重建loss轻微降低规划性能。这些工作共同指向：**像素重建对世界模型训练非必要甚至有害**。

### 2.4 驾驶世界模型

**GAIA-1** [5]（Wayve, 9.4B参数）：VQ-VAE+DINO蒸馏+6.5B自回归Transformer+2.6B扩散解码器。DINO蒸馏将tokenizer导向语义而非像素级信息——从侧面验证"语义特征>像素"。但无法闭环RL、推理延迟高、不可复现。

**DriveDreamer** [6]：HDMap+3DBox条件扩散模型，在nuScenes上做开环视频生成。**OccWorld** [7]：首个3D占用世界模型，VQ-VAE+GPT架构预测未来占用和规划轨迹。但仅开环评估L2距离+碰撞率，无闭环仿真。

**关键区分**：视频生成模型追求视觉逼真度，RL世界模型追求动力学预测精度+可微性。前者不可微分、不可闭环交互、推理延迟高——与策略学习存在根本矛盾。

### 2.5 匝道汇入决策

**RACE-SM** [10] 针对parallel式匝道（可任意位置汇入，与taper式需定点汇入不同），提出SVO奖励函数平衡自车与他车利益。在SUMO中PPO训练，prosocial策略(φ=π/4)实现零碰撞。但采用model-free RL、单智能体框架、仅两车道公路拓扑。exiD数据集 [13] 提供了7个Location、25fps的欧州高速公路无人机航拍，是本文的数据基础。

### 2.6 在线自进化与失败驱动学习

DreamerV3证明了世界模型可以通过“真实交互-模型更新-想象训练”循环持续提升策略，但其标准实验多发生在可重复、低成本的控制环境中。自动驾驶任务的难点在于：离线数据来自专家轨迹，在线策略早期动作却可能迅速偏离专家分布，导致世界模型在关键失败状态上缺少监督。

近期自进化方法（如语言模型中的self-improvement和world-model based self-training）共同强调一个思想：系统不应只消费离线数据，而应把失败样本重新纳入训练闭环。对应到本文的匝道汇入任务，自进化不是泛泛地“多训练几轮”，而是一个可落地的闭环：

1. 用离线exiD数据训练隐式世界模型，得到对道路几何、交通状态和动作后果的初始表征。
2. 在线交互时记录碰撞、驶离道路、未汇入等失败片段，并用失败检测器给出更密集的安全信号。
3. 将在线buffer与少量专家动作锚点混合训练，避免actor完全漂移，同时允许其探索不同于原始轨迹的安全汇入动作。
4. 通过课程学习从GT warmup逐步过渡到纯策略控制，使系统从“模仿专家”转向“根据真实闭环反馈自我改进”。

因此，本文第二个核心章节可以被表述为：**面向匝道汇入的在线自进化驾驶决策**。它承接第一章的隐式世界模型，但研究问题从“如何学到稳定表征”进一步推进到“如何让表征服务于闭环决策，并从失败中继续进化”。

---

## 三、数据来源与处理

### 3.1 exiD数据集

**exiD**（Bock et al., 2023）是德国高速公路无人机航拍数据集，覆盖7个Location、93条Recording、25fps，包含约69,000条车辆轨迹的精确GPS坐标和Lanelet2地图标注。

### 3.2 匝道汇入轨迹筛选

4步数据清洗流程：

```
exiD原始数据 (93 recordings, 7 locations, ~69,000条车辆轨迹)
    │
    ▼ Step 1: Lanelet2地面真值分类
    从.osm地图读取onramp=yes / subtype=highway标注
    │
    ▼ Step 2: Ramp→Main转换检测
    扫描每条轨迹的laneletId序列，检测匝道→主路转换 → 11,285条
    │
    ▼ Step 3: Location 0起始位置过滤
    排除从主路edge出发的车辆，排除加速车道非lane0出发 → 10,542条
    │
    ▼ Step 4: 最短轨迹过滤
    匝道段≥20帧(0.8s)，汇入后段≥20帧(0.8s) → 10,179条
```

### 3.3 数据统计

| Location | 名称 | 汇入数 | 分割 |
|----------|------|:------:|:----:|
| 0 | cologne_butzweiler | 607 | 训练 |
| 2 | aachen_brand | 1,411 | 训练 |
| 4 | cologne_klettenberg | 1,982 | 训练 |
| 5 | aachen_laurensberg | 1,783 | 训练 |
| 6 | merzenich_rather | 546 | 训练 |
| **训练集合计** | | **6,329** | |
| 1 | cologne_fortiib | 3,186 | 验证 |
| 3 | bergheim_roemer | 664 | 验证 |
| **验证集合计** | | **3,850** | |
| **总计** | | **10,179** | |

### 3.4 BEV数据渲染

1. 将exiD轨迹的OpenDRIVE地图转为SUMO .net.xml（含internal edges补全连接段）
2. SUMO地图导入MetaDrive仿真器，通过RoadLaneJunctionGraph构建道路拓扑
3. 回放每条汇入轨迹，ReplayEgoCarPolicy驱动自车，MetaDrive渲染BEV俯视图
4. 以自车为中心，渲染300×400 RGB图像，中心裁剪300×300，CNNFrontend(s=2)下采样至150×150，经BEVEncoder(4层stride-2 conv + AdaptiveAvgPool2d)编码为512维embedding
5. 同步记录动作标签[steering, throttle]和奖励信号

### 3.5 动作空间

2维连续动作 `[steering, throttle]`：

```python
steering ≈ (heading_{t+1} - heading_t) / dt
throttle ≈ (v_{t+1} - v_t) / dt
```

### 3.6 奖励函数

| 组件 | 公式 | 权重 | 含义 |
|------|------|------|------|
| 基础成本 | -0.2/step | -0.2 | 鼓励快速完成 |
| 速度进步 | min(v/v_main, 1.0) | 0.5 | 逼近主路速度 |
| 加速奖励 | +0.2 if dv>0 | 0.2 | 鼓励加速 |
| 减速惩罚 | -0.3 if dv<0 | -0.3 | 不对称惩罚 |
| 汇入奖励 | +5.0 | 5.0 | 汇入瞬间 |
| 成功完成 | +10.0 | 10.0 | episode结束 |

---

## 四、方法

### 4.1 整体框架

```
训练阶段:
  exiD BEV数据 → Encoder(CNN) → RSSM(GRU+离散随机状态)
                                     ↓
                         { Barlow时序解耦 (无解码器)
                         { SIGReg连续正则化 (防坍塌)
                         { Reward/Continue预测头
                                     ↓
                         想象中训练Actor-Critic

评估阶段:
  MetaDrive SSrSS → BEV感知 → 世界模型 → Actor策略 → 闭环控制
```

### 4.2 世界模型结构

遵循DreamerV3的RSSM架构，输入为300×300原始BEV：

- **CNNFrontend**：可学习stride-2卷积下采样 (300→150×150)，保留任务关键信息
- **BEVEncoder**：4层stride-2 CNN（depth=[128,192,256,256]）+ AdaptiveAvgPool2d(4×4)，embed维度512
- **RSSM**：GRU确定性路径(deter_dim=1024) + 离散随机路径(stoch_dim=32, stoch_classes=64)
- **Reward Head**：2层MLP(3072→512→1)，预测Symlog变换后的奖励
- **Continue Head**：2层MLP(3072→512→1)，预测episode是否继续
- 总参数量：~22.4M（无解码器），barlow_lambda=0.005, sigreg_lambda=0.1

### 4.3 实验矩阵

| # | 缩写 | 解码器 | 正则化 | 目的 |
|---|------|--------|--------|------|
| 1 | KL-base | ✓ CNN | KL divergence | 复现后验坍塌（确保问题存在） |
| 2 | SIG-old | ✓ CNN | SIGReg(离散one-hot) | 验证离散→高斯分布矛盾 |
| 3 | SIG-deter | ✓ CNN | SIGReg(连续deter+logits) | 验证连续空间SIGReg有效性 |
| 4 | DF | ✗ | Barlow(off-diag) | 单独验证解码器无关训练 |
| 5 | DF+SIG | ✗ | Barlow + SIGReg(连续) | 本文完整方法 |

### 4.4 KL散度的坍塌机制（Research Gap 1）

```
KL( q(s_t | h_t, e_t) || p(s_t | h_t) )
     ↑ 后验（有BEV观测）   ↑ 先验（仅有确定性状态）
```

KL是两个**可学习**分布之间的**相对**约束。当先验p能力不足以预测64×64像素级BEV变化时，q和p存在一个非平凡的纳什均衡：**同时坍缩为常数分布**。

此时：
- q不再编码观测信息 → 信息走GRU确定性路径（躲过KL惩罚）
- p坍缩到均匀分布 → free_bits=1.0 nat（兜底防线）
- KL loss精确卡死在1.0，随机路径完全退化

### 4.5 SIGReg连续正则化（解决方案1）

#### 数学原理

**Cramér-Wold定理**（1936）：两个d维随机向量的联合分布相同 ⟺ 它们在所有方向上的1D投影分布相同。

基于此定理，SIGReg只需在随机投影方向上检验1D边缘分布是否匹配标准正态：

```
T = (1/M) Σ_{m=1}^{M} ∫ |(1/N)Σ exp(it·⟨x_j,w_m⟩) - exp(-t²/2)|² · w(t) dt
```

其中w_m是随机高斯方向（单位向量），积分离散化为64个节点，权重w(t)=exp(-t²/2)。

#### 作用对象

直接约束**连续**隐状态，而非离散one-hot：

| 被约束向量 | 维度 | 含义 |
|-----------|------|------|
| deter | 1024 | GRU确定性状态（连续） |
| stoch_logits | 2048 | Gumbel-softmax采样前的logits（连续） |
| prior_logits | 2048 | 先验logits（权重×0.5） |

#### 与KL的本质区别

| | KL | SIGReg |
|------|------|------|
| 约束类型 | 相对（q和p之间的距离） | 绝对（连续状态与N(0,I)的距离） |
| 目标 | 可学习的p(s_t\|h_t) | 固定的N(0,I) |
| 能否合谋坍缩 | ✅ 两者可同时退化 | ❌ N(0,I)不会让步 |
| 超参数 | β, free_bits, KL balancing | 仅λ∈[0.01,0.2] |

### 4.6 Barlow时序解耦（解决方案2）

#### 设计动机

去掉解码器后，需要替代目标防止RSSM特征退化。原始Barlow Twins约束两个视图的互相关矩阵趋近单位阵：

```
L_original = mean((1-diag)²) + λ·mean(off_diag²)
```

其中对角线项强制时间不变性——要求t和t+k帧特征完全相同。但在驾驶场景中，车辆真实移动（自车前进、他车变位），特征**理应**反映这种变化。

#### 本文设计：仅非对角线解耦

```
L_Barlow = mean(off_diag²)     仅惩罚冗余，不强制不变性
```

互相关矩阵C_ij = corr(feature_t[i], feature_{t+k}[j])。约束C_ij→0（i≠j）意味着3072维特征各维度之间没有冗余信息——每个维度独立的承载场景信息。对角线的任何值都是合法的。

#### 与SIGReg的互补关系

| 损失 | 作用 | 防止 |
|------|------|------|
| Barlow (off-diag) | 特征多样性 | 所有维退化到常数 |
| SIGReg (连续) | 分布正则化 | 后验q坍缩到先验p |

两者独立计算、独立梯度、互不干扰。

---

## 五、实验设计

### 5.1 Phase 1：离线数据收集 ✓

- 使用MetaDrive仿真器回放exiD轨迹
- 渲染以汇入车辆为中心的BEV图像
- 记录(action, reward, done)用于世界模型训练
- 输出：6,329条npz文件（训练集5个Location），每条包含完整轨迹

### 5.2 Phase 2：世界模型离线预训练 🔄

- 5组实验 × 500,000步，300×300 BEV + CNN前端输入
- 共用超参数：batch_size=32, batch_length=50, lr=3e-4
- 评估指标：KL趋势（坍塌验证）/ SIGReg趋势（收敛验证）/ Barlow off-diag值 / 训练速度

### 5.3 Phase 3：离线actor尝试与失败诊断 ✓

- 早期方案：加载Phase 2最优世界模型，冻结Encoder+RSSM，在WM特征空间用GT动作做行为克隆。
- 诊断结果：离线action与MetaDrive在线action不在同一物理空间，BC actor闭环后近似直行，无法完成汇入。
- 论文定位：该阶段不作为最终方法主线，而作为反例说明“离线表征好”并不等价于“闭环策略可用”。

### 5.4 Phase 4：在线自进化闭环微调 ⏳

- 从Phase 2世界模型初始化，在线交互中同时更新WM、actor和critic，而不是冻结WM只训练actor。
- 采用DreamerV3-style interleaved loop：环境交互若干步后立即训练，减少在线分布偏移累积。
- 用GT warmup和GT action anchor提供早期安全约束，再通过课程学习逐步过渡到策略自主控制。
- 引入failure reflection与crash detector，把碰撞、驶离道路、未汇入等失败片段转化为更密集的训练信号。
- 当前实验入口：`meta_dreamer_pytorch/slurm_expK0_crash_smoke.sh`，用于在单条真实汇入轨迹上验证失败检测与在线更新是否先于大规模实验收敛。

### 5.5 评估指标

| 指标 | 定义 |
|------|------|
| 汇入成功率 | 成功换道至目标车道的episode比例 |
| 碰撞率 | 发生碰撞的episode比例 |
| 平均奖励 | Episode累积奖励 |
| 样本效率 | 达到目标成功率所需交互步数 |

### 5.6 消融实验

| 消融项 | 变量 | 目的 |
|--------|------|------|
| 正则化方法 | KL / SIGReg(连续) / 无 | 对比正则化贡献 |
| SIGReg作用位置 | 离散one-hot / 连续logits / deter / deter+logits | 定位最优作用点 |
| λ_sigreg | {0.01, 0.05, 0.1, 0.2, 0.5} | 敏感度分析 |
| 解码器 | 有/无 | 检验重建的必要性 |
| Barlow on-diagonal | 有/无 | 检验时间不变性约束的害处 |
| **拓扑引导（Topology-Guided）** | DF+SIG ± 三阶段相位预测辅助头 | **强制WM学习匝道→主路拓扑转换表征** |
| **自进化组件** | failure reflection / crash detector / GT anchor / curriculum | 判断失败驱动学习是否改善闭环安全性 |

### 5.7 对比基线

| 方法 | 类型 | 备注 |
|------|------|------|
| DreamerV3(KL) | Model-based | 核心对照 |
| PPO | Model-free | model-free上界参照 |
| SAC | Model-free | 连续控制基线 |

---

## 六、当前实验结果

### 6.1 旧方案初步发现（64×64 bilinear resize，step 1000-4000）

| # | 实验 | 关键指标 | 趋势 | 结论 |
|---|------|----------|------|------|
| 1 | KL-base | KL=1.00卡死 | 🔴 坍塌 | KL相对约束无法防御后验坍塌 |
| 2 | SIG-old | SIGReg 0.03→2.43 | 🔴 暴涨81倍 | 离散one-hot→高斯矛盾确证 |
| 3 | SIG-deter | SIGReg稳在0.0044 | 🟢 收敛 | 连续SIGReg有效，低550倍 |
| 4 | DF | Barlow off-diag训练中 | 🟡 进行中 | 解码器无关训练可行 |
| 5 | DF+SIG | Barlow=0.00085, SIGReg=0.0036 | 🟢 协同最优 | step3150，本文方法验证 |

### 6.2 早期闭环评估与失败归因

- DF+SIG P3: survival 79%, collision 21% (step4000 AC ckpt)
- CNN P3 v2: 同 79%/21%
- E2E v2: 同 79%/21%
- **三种变体完全一致** — 瓶颈在 pipeline 设计，不在模型结构
- **根因**: 79.5% "survival" = 直行出界 (env_done), 0% 汇入成功
- **阶段性结论**: 冻结WM后只在想象中训练actor不可用；失败根源不是单个网络结构，而是离线动作、在线物理和闭环反馈三者未对齐。

### 6.3 离线 WM 优化 (2026-05-09)

**根因**: 3标量(reward+speed+continue)无法引导3072维特征。

**两个竞争方案**:

| 方案 | 简称 | 设计 | JobID | 状态 |
|------|------|------|-------|------|
| **Plan A** | Phase-Conditional RSSM | 3套独立dynamics head，GT phase标签路由 | 1472091 | 🔄 gpu8010 |
| **Plan B** | MoE RSSM | Router + 3 Experts自发现phase分工 | 1472092 | 🔄 gpu8010 |

**早期结果 (step ~7500)**:

| 指标 | Plan A (PhaseCond) | Plan B (MoE) | 解读 |
|------|-------------------|-------------|------|
| **JEPA loss** | 0.0356 | **0.00178** | MoE 20x better，soft routing共享梯度 |
| Phase acc | ~70% | N/A (无显式phase head) | MoE隐式发现阶段分工 |

> 关键发现: MoE soft routing 前期共享所有expert梯度，自然分化后分工。Phase-Conditional hard routing 每expert仅见~1/3数据，早期训练慢20x。

**共同组件**: JEPA k=125 (5s), TrajHead H=10, SpeedHead, batch_length=130, batch_size=4

### 6.3.5 密集回归监督 + SIGReg 消融 (2026-05-11)

**动机**: PhaseHead (分类) 不适合 Phase 2，但回归头 (连续值) 可以——回归头不要求特征多模态，与 SIGReg N(0,I) 兼容。

**新增回归头**:

| 头 | 类型 | 输出 | 动机 |
|----|------|------|------|
| JEPA k=125 | 特征预测 | feature[t+125] | 5s后特征必须编码道路几何 |
| TrajHead H=125 | 位置 | 未来125步轨迹 | 位置预测强制编码空间结构 |
| SpeedHead | 标量 | 当前速度 | 动力学基础信号 |
| **VehicleHead** (NEW) | 位置 | 5辆周围车相对位置 | 强制编码交通状态 |
| **CurvatureHead** (NEW) | 标量 | 道路曲率 | 强制编码匝道几何 |

**SIGReg 目标消融**: `sigreg_target` 决定SIGReg推哪一层 → N(0,I)

| target | 正则化对象 | h_t推白噪声？ | 设计理念 |
|--------|-----------|:---:|------|
| `deter` | GRU确定性状态 h_t (1024-dim) | ❌ 是 | 原始SIGReg论文 |
| `deter+logits` | h_t + z_logits | ✅ 弱推 | 当前默认 |
| **`logits`** | z_logits (2048-dim, softmax前) | ❌ **不碰** | h_t自由编码结构 |

**为什么`logits`更合理**: h_t理应编码全部结构化信息；推h_t→N(0,I)=推白噪声=与回归头对撞。只推logits等价于推categorical倾向均匀——合理（随机状态不应偷记）。

**实验**:

| # | JobID | 配置 | sigreg_target | GPU | 状态 |
|---|-------|------|:---:|-----|------|
| 16 | 1478738 | TrajH125 基线 | deter+logits | gpu8002 | 🔄 |
| 17 | 1480109 | TrajH125+Veh+Curv | deter+logits | gpu8002 | 🔄 |
| 18 | 1482759 | TrajH125+Veh+Curv | **logits** | gpu8014 | 🔄 |

### 6.4 在线 DreamerV3 (2026-05-09)

**动机**: 离线 WM 训练完就冻结，分布偏移无法纠正。BC actor 输出≈0 → 直行出界。在线 Dreamer 用真实环境反馈持续修正 WM+AC。

**v2 (已废弃)**: GT+OU噪声采集, 训练后置(每episode 50步)

**v3 设计 (当前, DreamerV3-style interleaved loop)**:

| 组件 | 设计 |
|------|------|
| **训练循环** | DreamerV3原版: interact 50步 → train(ratio=32 fractional) → repeat (episode内交替) |
| **采集策略** | **WorldModelPolicy 控制 ego** (真RL, agent学习自身动作后果) |
| **GT引导** | **BC auxiliary loss**: MSE(actor(feature), GT_action) 防止与专家偏离 |
| **BC权重衰减** | 初始0.5 → 50% episodes后降到20%初始值 |
| **Reward** | 阶段感知: pre-merge加速 / merge-zone换道 / post-merge速度匹配 |
| | + 驶离道路惩罚 (nav.current_lane=None → -2) |
| | + 车辆邻近惩罚 (min_dist<2m → -5, <5m → -1) |
| **阶段划分** | geometric merge endpoint → 3阶段 (距离<25m=汇入区), 20帧merge-zone |
| **轨迹选取** | 按主路同方向车流量分低/中/高3档, 每Location 15条 |
| **场景设置** | 同 Phase 1: del env重创建 + location_id metadata + ScenarioOnlineEnv |
| **WM训练** | 混合离线npz + 在线buffer (各半) |
| **AC训练** | DreamerV3 AC: λ-return + categorical critic + REINFORCE + BC aux loss |
| **Waypoint导航** | 8-dim relative positions (1s/2s/5s+merge point) → MLP投影 → concat with WM feature |
| | Imagination: zero embed (无GT未来位置，actor学习从WM特征推断) |
| **训练累积** | 分数累积: train_accum += steps × train_ratio/batch_steps, ≥1.0时训练一步 |
| **评估** | WorldModelPolicy闭环 on loc1/3 |
| **视频** | 每条轨迹保存BEV mp4 |

**训练配置**: WM=df_sig_cnn_jepa_traj step2000, BC=bc_jepa_traj best, batch=16×50, policy_steps=50, train_ratio=32, bc_weight=0.5→0.1, waypoint_dim=8, 150 episodes, A800

**历史任务 (2026-05-10)**:

| Job ID | 名称 | GPU | Episodes | 状态 |
|--------|------|-----|----------|------|
| 1478186 | online_no_wp (baseline) | gpu8003 | ~90 | 🔄 running |
| 1478187 | online_wp (waypoint nav) | gpu8018 | ~90 | 🔄 running |

**早期训练指标 (ep ~90)**:

| 指标 | No-WP | WP | 趋势 |
|------|-------|----|------|
| Barlow loss | 0.00145 | 0.00145 | 稳定 |
| SIGReg loss | 0.00100 | 0.00098 | 稳定 |
| Actor loss | -3.93→0.11 | -3.93→-0.34 | 改善中 |
| BC loss | 0.0000 | 0.0000 | ⚠️ 待修复 |
| BC weight | 0.50→0.10 | 0.50→0.10 | 衰减正常 |
| Env steps | ~3300 | ~3300 | |
| Eval | 待首次评估 (ep30的倍数) | 待首次评估 | |

**已修复的关键 Bug (2026-05-10)**:

| # | 严重 | 问题 | 症状 | 修复 |
|---|------|------|------|------|
| 1 | 致命 | MetaDrive engine re-init | 第2个scenario起全部报错 | `force_reset_engine()`: 直接清零 `BaseEngine.singleton` + `EngineCore.global_config` |
| 2 | 致命 | `buffer.sample()` 返回waypoints | 5值→4变量解包 `ValueError` | 全部5处调用改用`[:4]`索引解包 |
| 3 | 致命 | BC loss两次独立采样 | 特征来自batch A, GT来自batch B → BC无意义 | 单次采样，obs+actions+GT同源 |
| 4 | 致命 | `is_first`从未设True | 序列跨越episode边界，训练数据污染 | `buffer.add(..., is_first=(start_step==0 and i==0))` |
| 5 | 高 | Actor `waypoint_proj[-1]`是SiLU | `'SiLU' has no attribute 'out_features'` | 改为`[-2]` (最后一个Linear层) |
| 6 | 高 | Eval env泄漏 | 最后一个eval env未关闭 + except块不清理 | 加finally+except env close |

**待办: 与Online对齐的P3 BC预训练**

当前BC ckpt (`bc_jepa_traj`) 用 `waypoint_dim=0` 训练 → online中waypoint_proj层随机初始化，BC loss始终为0。
需写一个对齐版P3: waypoint_dim=8, 同WM ckpt, 从CSV计算waypoints, 序列RSSM+GT actions训练。

### 6.5 GT动作物理匹配修复 (2026-05-17)

**问题**: 所有在线实验GT warmup均~10步crash。**根因**: `decision_repeat=5`(10fps vs 数据25fps) + throttle无阻力补偿。**修复**: `decision_repeat=2` + PID速度追踪。**验证**: 本地200帧零crash, HPC GT warmup 418步(42x提升)。**结论**: 之前3个在线arm根因是动作→物理映射错误，非学习算法。

### 6.6 自进化实验计划 (2026-06-28)

在前述失败诊断基础上，后续实验不再重新训练Phase 2大规模npz世界模型，而是以`df_ph/checkpoint_step14000.pt`作为可复用初始化，集中验证在线闭环是否能从失败中改进。

| 实验 | 目的 | 最小配置 | 成功判据 |
|------|------|----------|----------|
| ExpK0 smoke | 单轨迹验证failure reflection与crash detector是否能跑通 | loc6/rec79/tid97，80 episodes，单卡A800或4090 | GT warmup稳定、crash detector loss下降、无工程崩溃 |
| ExpK full | 多轨迹低/中/高密度课程学习 | train locs 0/2/4/5/6，按密度分层采样 | 碰撞率下降，汇入成功率高于无自进化基线 |
| ExpK ablation | 拆解自进化贡献 | 去掉failure reflection / crash detector / GT anchor | 证明每个组件对安全性或样本效率有贡献 |
| Cross-location eval | 验证泛化 | 在loc1/loc3闭环评估 | 不只记忆单条轨迹，能迁移到未见Location |

**论文解释口径**：Phase 2回答“如何得到稳定可用的隐式世界模型”；ExpK回答“当离线世界模型进入真实闭环后，如何利用失败样本继续自我修正”。这两个问题分别支撑毕业论文的两个核心章节。

---

## 七、论文结构与章节规划

1. **绪论**：高速匝道汇入的安全决策问题、离线驾驶世界模型的闭环落差、本文贡献。
2. **相关工作**：Dreamer系列、解码器无关世界模型、驾驶世界模型、在线自进化强化学习。
3. **核心章节一：解码器无关的隐式驾驶世界模型**：RSSM架构、KL坍塌分析、SIGReg连续正则化、Barlow时序解耦、Phase 2消融。
4. **核心章节二：面向匝道汇入的在线自进化决策**：离线actor失败诊断、动作物理匹配修复、GT锚点课程学习、failure reflection、crash detector、ExpK实验。
5. **实验与分析**：exiD数据处理、MetaDrive闭环评估、单轨迹smoke、多轨迹训练、跨Location泛化、消融实验。
6. **讨论与结论**：为什么重建不是必要条件、为什么闭环反馈不可省略、方法局限与未来工作。

---

## 八、参考文献

**核心方法引用**
1. Hafner et al., "Mastering Diverse Domains through World Models" (DreamerV3), arXiv 2023
2. Hansen et al., "TD-MPC2: Scalable, Robust World Models for Continuous Control" (TD-MPC2), ICLR 2024 Spotlight
3. Hu et al., "Model-Based Imitation Learning for Urban Driving" (MILE), NeurIPS 2022
4. Hafner et al., "DreamerV4: Mastering Predictive World Models" (DreamerV4), arXiv 2025

**驾驶世界模型**
5. Hu et al., "GAIA-1: A Generative World Model for Autonomous Driving", Wayve 2023
6. Wang et al., "DriveDreamer: Towards Real-World Driving World Models", arXiv 2023
7. Zheng et al., "OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving", ECCV 2024
8. Min et al., "DriveWorld: 4D Pre-trained Scene Understanding via World Models for Autonomous Driving", CVPR 2024
9. Gao, Mu et al., "SEM2: Enhance Sample Efficiency and Robustness of End-to-end Urban Autonomous Driving via Semantic Masked World Model", IEEE TITS 2024
10. Zheng et al., "World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model", ICCV 2025
11. "LAW: Enhancing End-to-End Autonomous Driving with Latent World Model", ICLR 2025
12. Khanzada & Kwon, "InDRiVE: Reward-Free World-Model Pretraining for Autonomous Driving via Latent Disagreement", arXiv 2025
13. Feng, Wang & Yang, "A Survey of World Models for Autonomous Driving", arXiv:2501.11260, 2025

**隐式世界模型与自监督**
14. Zhou et al., "DINO-WM: World Models on Pre-trained Visual Features enable Zero-Shot Planning", ICML 2025
15. Maes et al., "LeWorldModel: Stable End-to-End JEPA from Pixels" (LeWM), arXiv 2026
16. Balestriero & LeCun, "LeJEPA: Theoretical Foundations for JEPA Representation Learning", arXiv 2025

**正则化与表示学习**
17. Sobal et al., "PLDM: Potential-Based Latent Dynamics Models for Zero-Shot Planning" (PLDM), ICML 2025 Best Paper
18. Zbontar et al., "Barlow Twins: Self-Supervised Learning via Redundancy Reduction", ICML 2021
19. Epps & Pulley, "A Test for Normality Based on the Empirical Characteristic Function", Biometrika 1983
20. Cramér & Wold, "Some Theorems on Distribution Functions", J. London Math. Soc. 1936

**汇入决策与数据**
21. Poots, "RACE-SM: Reinforcement Learning for Autonomous and Connected Vehicle Eco-Driving through Socially Polite Merging", SUMO 2024
22. Bock et al., "exiD: A Real-World Dataset for Highway Exit Scenarios", 2023
23. Li et al., "MetaDrive: Composing Diverse Driving Scenarios for Generalizable RL", NeurIPS 2022

**在线自进化与闭环学习**
24. Hafner et al., "Mastering Diverse Domains through World Models" (DreamerV3 online RL loop), arXiv 2023
25. Gandhi et al., "Stream of Search (SoS): Learning to Search in Language", arXiv 2024
26. Kumar et al., "Self-Improving Language Models with Synthetic Data", arXiv 2024
27. AD-R1 related work: closed-loop reasoning and reinforcement learning for autonomous driving, 2025

---

## 九、时间规划

```
第1-2周  ExpK0 smoke：单轨迹验证failure reflection与crash detector
第3-4周  ExpK full：多轨迹在线自进化训练
第5周    消融实验：无failure reflection / 无crash detector / 无GT anchor
第6周    loc1/loc3跨Location评估与视频整理
第7-8周  两个核心章节初稿：隐式WM + 在线自进化
第9-10周 图表制作、全文串联、导师反馈修改
第11-12周 定稿与答辩准备
```

## 十、关键文件索引

| 文件 | 说明 |
|------|------|
| `docs/analysis/thesis_plan.md` | 毕设主线：隐式世界模型 + 在线自进化 |
| `docs/analysis/workspace_cleanup_and_next_experiments.md` | 文件整理、现有结果反思与下一步实验 |
| `docs/analysis/experiment.md` | 早期详细实验方案 |
| `docs/analysis/experiment_results.md` | 早期实验结果记录 |
| `meta_dreamer_pytorch/` | PyTorch实现代码 |
| `meta_dreamer_pytorch/train_online_dreamer_v2.py` | 在线DreamerV3、自进化训练主入口 |
| `meta_dreamer_pytorch/envs/world_model_policy.py` | 在线策略控制、GT动作、物理匹配相关逻辑 |
| `meta_dreamer_pytorch/models/crash_detector.py` | 失败检测器 |
| `meta_dreamer_pytorch/slurm_expK0_crash_smoke.sh` | 单轨迹自进化smoke实验 |
| `mirro_data_map/exid_merge_cache.json` | 筛选后轨迹列表 |
| HPC: `/share/home/u23516/code/meta_dreamer-main/pytorch/` | HPC部署代码 |
| HPC: `/share/home/u23516/data/exid_dreamer_data/` | 训练数据(6329 npz) |
| HPC: `/share/home/u23516/code/meta_dreamer-main/pytorch/logs/df_ph/checkpoint_step14000.pt` | 当前推荐复用的Phase 2世界模型checkpoint |
