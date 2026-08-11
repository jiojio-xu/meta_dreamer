# 毕设实验设计：少标签隐式世界模型与风险校准闭环自适应

> 当前版本：2026-08-09
> 适用场景：exiD 高速公路匝道汇入 + MetaDrive 闭环仿真
> 历史方案：`docs/analysis/archive/experiment_legacy_2026-05.md`
> 历史结果：`docs/analysis/experiment_results.md`

## 一、论文方向与核心故事

### 1.1 推荐题目

**面向高速公路匝道汇入的少标签隐式世界模型与风险校准闭环自适应方法研究**

### 1.2 一句话主线

离线驾驶数据可以训练稳定的隐式世界模型，但启发式动作、奖励和阶段标签会造成监督污染，且离线模型进入闭环后会产生动力学与策略分布错配；本文先学习少标签、动作对齐的预测表征，再利用真实失败事件校准风险并选择性更新世界模型或策略，使驾驶系统在闭环交互中持续改进。

### 1.3 两个核心章节

1. **少标签的动作条件隐式驾驶世界模型**：去掉像素解码器和启发式辅助标签，用未来潜变量预测与分布正则化学习道路几何、交通交互和时序动力学。
2. **风险校准的闭环自适应与自进化**：从真实碰撞、驶离道路和未完成汇入事件学习风险模型，利用反事实动作采样扩充失败数据，并根据模型错配程度选择更新世界模型或 actor-critic。

这两个章节的关系不是“先做一个模型，再附加一个在线模块”，而是一条完整因果链：

```text
启发式标签污染与动作空间错配
        ↓
少标签、动作对齐的隐式世界模型
        ↓
离线模型进入闭环后仍存在分布偏移
        ↓
真实失败监督 + 风险校准 + 选择性在线更新
        ↓
未见 Location 上的安全汇入能力
```

### 1.4 不再作为论文主线的内容

- 不再用 `phase_accuracy≈99%` 证明世界模型适合控制。阶段标签来自几何阈值，且高分类精度没有带来闭环汇入成功。
- 不再把离线 BC action MSE 当作策略有效性证据。旧 `actions` 与 MetaDrive 在线控制量不在同一物理空间。
- 不再使用 DAPO 作为主要算法。它面向语言模型组内相对优化，与连续驾驶控制的时序信用分配并不匹配。
- 不再新增 road mask、ramp mask、vehicle heatmap 或 ramp phase 等永久伪标签。
- 不再仅报告 Barlow、SIGReg、JEPA 等训练 loss；世界模型必须通过多步预测、动作敏感性和下游闭环指标验证。

## 二、近期文献给出的关键启示

| 工作 | 与本文直接相关的结论 | 本文吸收方式 |
|------|----------------------|--------------|
| [DINO-WM, ICML 2025](https://arxiv.org/abs/2411.04983) | 世界模型可以直接预测预训练视觉特征，无需像素重建，并可用于规划 | 保留“无像素解码器”主张；增加多步潜变量预测与规划相关评估 |
| [LeWorldModel, 2026](https://arxiv.org/abs/2603.19312) | 未来嵌入预测与 SIGReg 可以构成稳定的端到端 JEPA | 将 `预测损失 + SIGReg` 作为主目标；Barlow off-diagonal 降为消融项 |
| [Raw2Drive, 2025](https://arxiv.org/abs/2505.16394) | 原始传感器世界模型中，标量 reward/continue 监督可能妨碍收敛；特权世界模型可用于对齐 | 不再让旧 heuristic reward 主导视觉表征；地图和轨迹真值只作为评估或教师信号 |
| [AdaWM, 2025](https://arxiv.org/abs/2501.13072) | 离线到在线退化同时来自策略错配和动力学模型错配，更新策略应由错配类型决定 | 设计“模型误差门控”：决定更新 WM、策略或两者 |
| [AD-R1, 2025](https://arxiv.org/abs/2511.20325) | 普通世界模型对危险结果存在乐观偏差；反事实危险样本可训练更诚实的风险预测器 | 在 MetaDrive 中对失败前状态扰动动作并真实 rollout，构建风险校准数据 |
| [DreamerV3, 2023](https://arxiv.org/abs/2301.04104) | 真实交互、世界模型更新和潜空间想象训练应交替进行 | 保留 interleaved online loop，但重做数据语义、风险监督和评估协议 |

本文不复现大规模视频生成世界模型，也不把 LLM 式“自进化”直接移植到驾驶。硕士论文的可行切入点是：**在单卡可训练的 RSSM/JEPA 框架中，解决动作对齐、危险乐观偏差和离线到在线错配。**

## 三、数据审计与字段治理

### 3.1 服务器数据现状

2026-08-09 对 HPC `/share/home/u23516/data/exid_dreamer_data` 的只读审计结果：

| Location | 用途 | 主 NPZ 数量 | 体积 |
|----------|------|------------:|-----:|
| loc0 | 训练 | 607 | 50 GB |
| loc1 | 测试 | 1377 | 111 GB |
| loc2 | 训练 | 1411 | 130 GB |
| loc3 | 测试 | 664 | 61 GB |
| loc4 | 训练 | 1982，含 1 个损坏文件 | 163 GB |
| loc5 | 训练 | 1783 | 171 GB |
| loc6 | 训练 | 546 | 42 GB |
| 合计 | | 8370 | 约 728 GB |

训练 Location 的数量与旧文档中的 6329 条一致。测试集实际只有 2041 条，而旧文档声称 3850 条，主要差异来自 loc1 仅收集了 1377 条而不是 3186 条。后续论文必须按实际可读文件报告数据规模。

损坏文件 `loc4/rec68/track1005.npz` 已移至：

```text
/share/home/u23516/data/exid_dreamer_data_quarantine/loc4/rec68/track1005.npz
```

在重新收集该轨迹前，loc4 的有效样本数为 1981，训练集有效样本总数为 6328。

#### 3.1.1 BEV 视频化存储

旧主 NPZ 中超过 99.9% 的空间来自 `(T, 300, 400, 3) uint8` 的连续 BEV 图片，
动作、奖励和轨迹字段几乎可以忽略。新格式将中心裁剪后的 BEV 保存为同名 MP4，
结构化字段保留在轻量 NPZ 中：

```text
track{tid}.mp4              # 300x300、25 fps、H.264 4:4:4、CRF 10
track{tid}.npz              # actions/positions/索引字段和视频元数据
track{tid}_surrounding.npz  # legacy 兼容，可选
```

2026-08-11 在本地 30 条均匀抽样轨迹上的实测压缩比例为 4.28%，逐条抽查
PSNR 为 44.26--45.51 dB。按服务器 723.62 GiB 主 NPZ 外推，视频数据集约
31 GiB；该数字必须由 HPC 每个 Location 的试转结果再次确认，目标上限为 60 GiB。

训练加载器同时兼容旧 NPZ 和新视频格式。旧数据在完成全量帧数校验、质量抽查和
短训练 smoke test 前不得删除。详细迁移命令见 `docs/analysis/video_dataset.md`。

### 3.2 字段分层

#### A. 核心事实字段：保留

| 字段 | 来源 | 用途 |
|------|------|------|
| `bev_images` | MetaDrive 对 exiD 场景回放渲染 | 旧 NPZ 字段；新版本中心裁剪到 300×300 后写入同名 MP4 |
| `positions` | exiD `xCenter/yCenter` | 轨迹评估、速度和几何量重算 |
| `lanelet_ids` | exiD Lanelet2 匹配 | 数据筛选与评估，不作为主训练标签 |
| `lon_velocities` | exiD 纵向速度 | 物理 probe 与轨迹质量检查 |
| `recording_id` | exiD 元数据 | 唯一样本索引 |
| `track_id` | exiD 元数据 | 唯一样本索引 |
| `location_id` | exiD 元数据 | 严格训练/测试划分 |

重新收集时还应增加 `frame_ids`、`headings` 和 `timestamps`，避免通过最近邻匹配恢复时间轴。

#### B. 已确认无消费者的旧字段：删除

| 字段 | 问题 | 处理 |
|------|------|------|
| `road_mask` | 后处理渲染，训练代码没有读取 | 已从本地 3 个受影响样本删除 |
| `ramp_mask` | 依赖 SUMO/Lanelet 映射，训练代码没有读取 | 已删除 |
| `vehicle_heatmap` | 当前实现是 placeholder，训练代码没有读取 | 已删除 |
| `ramp_phase` | 由 `merge_frame_idx` 二值切分，语义过粗 | 已删除 |

HPC 8370 个主 NPZ 中没有发现上述四个字段，因此服务器无需批量重写。清理工具：

```bash
python3 meta_dreamer_pytorch/aux_data/prune_npz_fields.py \
  --data-dir /path/to/exid_dreamer_data

# 只有审计确认后才执行
python3 meta_dreamer_pytorch/aux_data/prune_npz_fields.py \
  --data-dir /path/to/exid_dreamer_data --apply
```

#### C. 旧链路仍读取、但不能作为真值的字段：降级为 legacy

| 字段 | 当前生成方式 | 风险 | 新方案 |
|------|--------------|------|--------|
| `actions` | 航向帧差除以 3、速度帧差除以 5 后裁剪 | 不是 MetaDrive 实际 steering/throttle | 仅用于复现旧 checkpoint；新控制实验使用真实 applied action |
| `rewards` | 人工速度、加速度、阶段和终点加权 | 权重主观，且与在线 reward 分布不同 | 从核心数据移出；在线按真实事件计算 |
| `dones` | 轨迹最后一帧设为 True | 不区分成功、碰撞、驶离道路和截断 | 从序列边界推导，闭环事件单独记录 |
| `merge_frame_idx` | ramp lanelet 到 main lanelet 的首次转换 | 依赖地图连接和离散匹配 | 只用于评估；由轨迹和地图按需重算 |

### 3.3 新数据链路

新实验不重写 728 GB 旧数据，而是分成两层：

1. **大规模表征层**：复用 BEV、位置、速度和样本 ID，忽略 legacy action/reward/phase 字段。
2. **小规模动作对齐层**：选择 8-12 条轨迹，在动态 MetaDrive 环境中用 PID 跟踪参考轨迹，保存环境真正执行的归一化 `applied_actions`、实际事件标签和跟踪误差。

建议动作对齐 sidecar：

```text
track{tid}_control_v2.npz
├── applied_actions   (T, 2) float32
├── action_valid      (T,) bool
├── tracking_error    (T, 3) float32  # 横向、航向、速度
├── collision         (T,) bool
├── out_of_road       (T,) bool
└── merge_success     (T,) bool
```

只有横向误差、航向误差和速度误差均低于阈值的帧才参与动作条件动力学训练。这样不需要重新收集全部 NPZ，也避免把错误 inverse action 扩散到全量数据。

## 四、研究问题与可证伪假设

### RQ1：去掉启发式监督后，隐式世界模型能否学到决策相关动力学？

**H1**：LeWM 风格的未来潜变量预测与 SIGReg，在不使用 heuristic reward、phase、mask 的情况下，多步预测和物理线性 probe 不低于当前 DF+SIG+PhaseHead。

反证条件：潜变量预测稳定但动作敏感性接近零，或下游闭环不优于冻结随机 actor，则不能声称模型学到了可控动力学。

### RQ2：动作空间对齐是否是闭环失败的主要原因？

**H2**：用 MetaDrive 实际 applied action 训练或微调动力学后，动作条件下一步预测误差和闭环汇入率显著优于旧帧差 action。

反证条件：动作对齐后多步预测和闭环控制均无改善，则主要瓶颈可能是观测、奖励或策略优化。

### RQ3：风险校准与选择性更新能否提高在线自进化的安全性？

**H3**：真实失败事件 + 反事实动作 rollout 训练的风险模型，比 continue head 更早、更准确地识别碰撞和驶离道路；以模型错配门控更新 WM/actor，比“全部联合更新”获得更高成功率和更低安全违规率。

反证条件：风险模型只会识别已发生碰撞，或显著降低 progress；选择性更新不优于简单联合更新，则应弱化自进化贡献。

## 五、核心章节一：少标签动作条件隐式世界模型

### 5.1 模型结构

```text
BEV o_t ── Encoder ── z_t
                       │
实际动作 a_t ── RSSM ─┼── 预测未来潜变量 z_(t+k)
                       └── 提供闭环策略状态
```

主训练目标：

```text
L_WM = L_pred(z_hat_(t+k), stopgrad(z_(t+k)))
     + lambda_sig * L_SIGReg(z)
```

- `L_pred`：余弦距离或归一化 MSE，k 取 1、5、10 步。
- `L_SIGReg`：约束连续嵌入分布，防止表示坍塌。
- Barlow off-diagonal 不再默认加入完整模型，而作为“是否仍有额外收益”的消融。
- reward、continue、phase、mask、vehicle heatmap 不参与核心表征训练。

### 5.2 对比方法

| 编号 | 方法 | 作用 |
|------|------|------|
| W0 | DreamerV3 KL + decoder | 标准重建式世界模型基线 |
| W1 | DINO 特征 + action predictor | 冻结预训练特征基线 |
| W2 | 当前 DF+Barlow+SIGReg | 已有方法复现 |
| W3 | JEPA prediction + SIGReg | 少标签主模型 |
| W4 | W3 + Barlow off-diagonal | 检验 Barlow 是否必要 |
| W5 | W3 + legacy phase/reward heads | 检验启发式监督是否有害 |

### 5.3 世界模型评估

| 维度 | 指标 | 说明 |
|------|------|------|
| 多步预测 | latent cosine ↑、normalized MSE ↓ | k=1/5/10/25 |
| 动作敏感性 | 不同动作下预测 latent 方差 ↑ | 排除“模型忽略动作” |
| 物理可读性 | speed/position/heading linear probe | 只做 probe，不反向训练 encoder |
| 风险预见 | AUROC/AUPRC/Brier/ECE | 预测未来 1-2 秒失败事件 |
| 下游控制 | 相同 actor 预算下的 merge success | 最终有效性证据 |
| 效率 | 参数量、显存、step/s | 证明单 4090 可复现 |

## 六、核心章节二：风险校准闭环自适应

### 6.1 失败定义

全部标签来自 MetaDrive 实际闭环事件，不使用手工 phase 标签：

- `collision`：与车辆、护栏或其他物体发生碰撞。
- `out_of_road`：自车驶离有效道路拓扑。
- `merge_failure`：在最大时限内未进入目标主路 lanelet。
- `merge_success`：进入目标主路并连续安全行驶至少 20 帧。

风险标签定义为未来 H 步内是否出现 `collision` 或 `out_of_road`，H 取 25/50 帧。

### 6.2 反事实失败采样

对失败前 1-2 秒的真实 latent 状态生成候选动作：

```text
a_cf = clip(a_policy + epsilon_steer + epsilon_throttle, -1, 1)
```

候选动作必须在 MetaDrive 中真实 rollout 后再标注结果，不使用世界模型自己的预测作为伪真值。采样同时包含：

- 导致碰撞或驶离道路的危险动作；
- 能从同一状态恢复的安全动作；
- 当前策略动作附近的小扰动，用于校准局部决策边界。

### 6.3 风险模型

风险头输入 RSSM feature 与候选动作，输出未来 H 步失败概率：

```text
p_fail = RiskHead(feature_t, action_t, horizon)
```

训练时使用类别平衡 BCE 或 focal loss，并报告 AUPRC、Brier score 和 ECE。accuracy 不能作为主要指标，因为失败样本天然不平衡。

### 6.4 选择性更新

每个在线窗口计算模型错配：

```text
mismatch = 1 - cosine(z_pred_next, z_real_next)
```

- `mismatch > tau_high`：优先更新 encoder/RSSM/risk head，暂缓大幅更新 actor。
- `mismatch <= tau_low` 且任务回报差：世界模型基本可信，更新 actor-critic。
- 中间区间：小学习率联合更新，并保留 PID 安全锚点样本。

阈值不按单条轨迹手调，而由训练集 mismatch 分位数确定，并在 held-out Location 固定。

## 七、实验矩阵与执行顺序

### E0：数据完整性与动作语义审计

目标：先证明数据链路可靠，再训练新模型。

1. 统计每个 Location 的文件数、字段、shape、dtype、可读性和轨迹长度分布。
2. 隔离损坏文件并重收集 `loc4/rec68/track1005`。
3. 随机抽取 20 条轨迹，对比 legacy action 与 PID applied action 的相关性、尺度和一步动力学误差。
4. 确认 loc1 缺失样本是否需要补收；若不补收，论文按 1377 条报告。

通过标准：所有进入训练清单的文件均可读，训练/测试 Location 无交叉，动作字段的物理含义有明确版本号。

### E1：少标签世界模型主对比

- 数据：训练 loc0/2/4/5/6，验证 loc1，最终测试 loc3。
- 先在固定 10% 子集上筛选，再对 W0/W2/W3 进行完整训练。
- 每个主方法 3 个随机种子；同一数据、步数、encoder 容量和动作版本。
- 主指标：多步潜变量预测、动作敏感性、线性 probe 和相同预算下的闭环结果。

### E2：动作对齐消融

| 组别 | 动作输入 |
|------|----------|
| A0 | legacy 帧差 action |
| A1 | 不输入 action |
| A2 | PID applied action |
| A3 | PID applied action + tracking-valid mask |

若 A2/A3 没有明显优于 A0，则不扩大动作对齐数据规模，先检查动态 ego 回放误差。

### E3：单轨风险模型 smoke test

- 场景：loc6/rec79/track97。
- 60-100 episodes，前 5 个 episode 使用 PID warmup。
- 记录正负样本数、AUPRC、Brier、ECE、失败前 50 帧风险曲线和动作标准差。

通过标准：风险分数在失败前上升，不坍缩为全正或全负；AUPRC 高于失败基率；actor 仍有有效 progress。

### E4：小规模多轨闭环自适应

选择 8-12 条低/中/高密度轨迹，比较：

| 组别 | 世界模型更新 | 风险监督 | 反事实采样 | 更新门控 |
|------|--------------|----------|------------|----------|
| C0 | 冻结 | continue proxy | 无 | 无 |
| C1 | 全部联合更新 | learned risk | 无 | 无 |
| C2 | 全部联合更新 | learned risk | 有 | 无 |
| C3 | 选择性更新 | learned risk | 有 | 有 |

主张“自进化有效”必须由 C3 相对 C0/C1 的提升支持，不能只展示训练曲线或视频。

### E5：跨 Location 泛化

- 训练只使用 loc0/2/4/5/6。
- 模型选择使用 loc1 的实际可读样本。
- loc3 只在最终评估时使用一次，不参与阈值和超参数选择。
- 按道路几何和交通密度分层报告，不只给总体平均值。

## 八、评价指标与统计规范

### 8.1 闭环任务指标

| 指标 | 方向 |
|------|------|
| 真正汇入成功率 | ↑ |
| 碰撞率 | ↓ |
| 驶离道路率 | ↓ |
| 汇入后安全存活 20/50 帧比例 | ↑ |
| 平均最小 TTC | ↑ |
| 完成汇入时间 | ↓ |
| 横向 jerk / 加速度 jerk | ↓ |
| 达到目标成功率所需在线步数 | ↓ |

### 8.2 统计要求

- 主结果至少 3 个随机种子，报告均值、标准差和 95% bootstrap CI。
- 每种方法使用完全相同的轨迹清单、episode 数量、环境版本和评估 seed。
- success、collision、out-of-road 和 timeout 必须互斥计数并给出总数。
- 视频只用于定性解释，不能代替数值指标。
- 失败实验保留，并说明失败来自数据、模型、优化还是环境链路。

## 九、单卡 4090 可行配置

- 图像在写入新数据时中心裁剪为 300×300；训练时可降到 150×150。
- 使用 AMP、gradient checkpointing 和 batch size 8-16。
- 序列长度先用 32 做筛选，主实验再用 50。
- 冻结 DINO encoder 时预缓存 feature，避免每个 epoch 重复前向。
- 先做 10% 数据与单轨 smoke，通过停止条件后再扩展。
- 本方向不要求多卡；多卡只缩短完整消融的墙钟时间。

## 十、停止条件与风险控制

| 风险 | 停止条件 | 处理 |
|------|----------|------|
| 动作仍不对齐 | PID 跟踪误差超阈值或 A2 不优于 A0 | 修复动态 ego 回放，不扩数据 |
| 风险模型只学类别频率 | AUPRC 不高于失败基率 | 增加安全反事实和类别平衡 |
| 风险惩罚过于保守 | collision 降低但 progress 同时明显下降 | 做校准后 soft penalty，不做硬屏蔽 |
| 在线模型遗忘 | held-out latent error 持续恶化 | 降低 WM 学习率，混合离线核心样本 |
| 单轨过拟合 | same-track 提升、cross-track 无提升 | 尽快进入多轨 curriculum |
| 算力不足 | 10% 数据筛选已无差异 | 停止全量训练，集中闭环章节 |

## 十一、主张—证据映射

| 论文主张 | 当前证据 | 状态 |
|----------|----------|------|
| 旧 heuristic action 与在线控制空间不匹配 | 离线/在线 action 统计差异；BC 低 MSE 但 0% merge | 已有证据，但需 E0 系统量化 |
| 无像素解码器可以获得稳定潜变量 | 现有 DF+SIG 的 Barlow/SIGReg loss 稳定 | 部分支持；缺少多步预测和公平基线 |
| phase head 高精度不等价于闭环有效 | `df_ph` phase accuracy 高但闭环 0% merge | 已支持 |
| 少标签 JEPA+SIGReg 优于启发式多头监督 | 尚无 W3/W5 公平对比 | 需要 E1 |
| applied action 能改善可控动力学 | 尚无动作对齐消融 | 需要 E2 |
| 反事实风险模型优于 continue proxy | 尚无校准指标 | 需要 E3/E4 |
| 选择性在线更新提高安全和泛化 | 尚无多轨、跨 Location 结果 | 需要 E4/E5 |

在 E1-E5 完成前，摘要和绪论不得使用“显著提升”“解决分布偏移”“实现安全自进化”等确定性措辞。

## 十二、论文写作自审

### 贡献

- [x] 两个核心章节由同一问题链连接，而不是相互独立的模块堆叠。
- [ ] 少标签世界模型必须给出强基线和闭环收益。
- [ ] 自进化贡献必须区别于普通 online Dreamer 联合训练。

### 写作清晰度

- [x] 将原始事实字段、派生字段和闭环事件标签分开定义。
- [x] 统一使用“少标签隐式世界模型”“风险模型”“选择性更新”。
- [ ] 方法实现后补充网络规模、阈值计算和训练伪代码。

### 实验强度

- [ ] 主方法至少 3 seeds。
- [ ] 每个核心贡献都有 remove/replace 消融。
- [ ] 同时报告平均性能、长尾失败和计算开销。

### 评估完整性

- [x] 训练、验证、测试按 Location 隔离。
- [ ] 补收或明确排除 loc1 未完成数据。
- [ ] 重收损坏的 loc4/rec68/track1005。

### 方法合理性

- [x] 不再把启发式 phase/reward 当作真实世界监督。
- [x] 反事实样本由真实 simulator rollout 标注，不自举世界模型伪标签。
- [ ] 验证选择性更新阈值可以跨轨迹固定，而非逐场景调参。

## 十三、下一步执行顺序

1. 完成 E0 数据清单，重收损坏轨迹，固定 `dataset_manifest_v2.json`。
2. 在 20 条轨迹上生成 `control_v2` sidecar，完成动作对齐消融。
3. 用 10% 数据运行 W2/W3/W5，筛掉无效目标函数。
4. 在 loc6/rec79/track97 完成风险模型 smoke test。
5. 进入 8-12 条多轨 C0-C3 对比。
6. 最后才运行 loc1/loc3 泛化评估和完整论文表格。
