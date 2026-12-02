# 阶段性汇报主线稿

> 题目：基于有模型强化学习的高速公路匝道汇入决策研究  
> 当前版本：2026-06-16  
> 用途：阶段性汇报 / 后续 PPT 大纲  
> 核心口径：**当前工作已经完成真实数据闭环管线和稳定离线世界模型；历史离线 BC 已弃用，当前在线主线通过人类驾驶先验约束与阶段条件动作正则继续推进闭环汇入。**

---

## 1. 一句话故事

高速匝道汇入不是一个“看懂图片”问题，而是一个需要在真实交通交互中连续决策的闭环控制问题。我的工作先从 exiD 真实无人机轨迹构建 MetaDrive 闭环环境，再发现标准 DreamerV3 在该场景中会出现 KL 后验坍塌和错误 SIGReg 约束失效，因此改成解码器无关的连续隐状态正则化世界模型。离线世界模型已经训练稳定，但旧离线 BC 和 P3 imagination 不能带来真实 merge success，所以当前阶段将重点转向在线 RL：不再加载离线 BC actor，而是利用人类驾驶轨迹流形先验、阶段条件动作正则和 curriculum 训练来打开闭环汇入能力。

---

## 2. 汇报结构

| 页 | 标题 | 这一页要回答的问题 |
|---:|---|---|
| 1 | 研究问题 | 为什么高速匝道汇入值得做？ |
| 2 | 数据来源 | 数据从哪里来，为什么是真实场景？ |
| 3 | 数据处理 | 如何从 exiD 变成可训练的 MetaDrive BEV episode？ |
| 4 | 训练流程 | 整个系统分哪几阶段训练？ |
| 5 | 技术路线 | 系统从数据到在线策略如何闭环？ |
| 6 | 方法设计 | 为什么要做解码器无关世界模型？ |
| 7 | 数学目标 | 训练目标和正则项如何定义？ |
| 8 | 问题发现 | KL baseline 和错误 SIGReg 为什么失败？ |
| 9 | 最好离线结果 | 当前世界模型到底学好了什么？ |
| 10 | 消融对比 | 哪些方向被实验排除了？ |
| 11 | 闭环断点 | 为什么离线 loss 好不等于会汇入？ |
| 12 | 当前在线方案 | 现在没有离线 BC 后，在线训练怎么做？ |
| 13 | 阶段性创新点 | 本阶段有哪些可包装成贡献的方法设计？ |
| 14 | 视频与曲线证据 | 用哪些 WandB 曲线和视频支撑结论？ |
| 15 | 阶段总结与计划 | 现在完成了什么，下一步做什么？ |

---

## 3. 汇报风格建议

这次汇报建议少用“文字解释”，多用 **技术路线图 + 公式 + 曲线对比 + 视频证据**。每一页最好只承担一个功能：

| 类型 | 放什么 | 目的 |
|---|---|---|
| 技术路线图 | Mermaid pipeline / block diagram | 让老师先看到系统闭环 |
| 数学公式 | RSSM、Barlow、SIGReg、online reward | 体现方法不是工程堆叠 |
| 可视化曲线 | WandB loss/accuracy/action std/eval merge | 让消融结果可验证 |
| 结果表格 | 方法、指标、结论三列 | 快速对齐实验结论 |
| 视频截图/短视频 | GT vs ExpH episode 460 | 展示真实闭环行为 |

---

## 4. 第 1 页：研究问题

**标题**：高速公路匝道汇入中的闭环决策

**要讲清楚的点**：

- 自车从匝道进入主路，需要在有限加速距离内找到可用 gap。
- 主路车辆速度高、相对距离变化快，决策错误会导致碰撞或驶出道路。
- 规则方法可解释但泛化有限，纯 model-free RL 样本效率低，离线模仿会遇到分布偏移。
- 有模型强化学习的价值在于：先学世界模型，再在想象中训练策略，最后用真实闭环交互修正。

**建议图**：

- `docs/thesis_figures/fig1_scenes/loc6_merge_scene.png`
- `docs/thesis_figures/fig1_trajectories/loc6_merge_trajectories.png`

**讲稿**：

> 这个课题聚焦高速匝道汇入。它比普通车道保持更难，因为自车必须在有限距离内加速、观察主路车辆、选择汇入时机，并且整个过程是闭环的。我的目标不是只预测下一帧，也不是只复现人类轨迹，而是训练一个能支撑闭环决策的世界模型和在线策略。

---

**学术化建模**：

可以把任务表述为部分可观测马尔可夫决策过程：

```math
\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{O}, T, R, \gamma),
\quad
o_t \in \mathbb{R}^{300 \times 300 \times 3},
\quad
a_t = [\delta_t, u_t] \in [-1,1]^2
```

其中 `o_t` 是 ego-centric BEV 观测，`a_t` 是转向和油门/制动控制，目标是在无碰撞条件下最大化汇入成功回报：

```math
\pi^\star = \arg\max_\pi
\mathbb{E}_{\pi, T}
\left[\sum_{t=0}^{H}\gamma^t r_t\right],
\quad
\mathrm{success}= \mathbf{1}[t \ge m + 20 \land \neg \mathrm{collision}]
```

这里 `m` 是真实轨迹中的 merge index。

---

## 5. 第 2 页：数据来源

**标题**：exiD 真实无人机轨迹数据

| 项目 | 内容 |
|---|---|
| 数据集 | exiD dataset v2.1 |
| 采集方式 | 德国高速公路无人机航拍 |
| 场景规模 | 7 个 location，93 段 recording |
| 原始频率 | 25 FPS |
| 原始信息 | 车辆位置、速度、heading、尺寸、trackId、laneletId |
| 地图信息 | Lanelet2 + OpenDRIVE |
| 任务场景 | 从匝道 lanelet 到主路 lanelet 的真实汇入轨迹 |

**数据规模**：

| 数据 | 数量 |
|---|---:|
| 清洗后有效汇入轨迹 | 10,179 |
| 训练轨迹 loc0/2/4/5/6 | 6,329 |
| 验证轨迹 loc1/3 | 3,850 |

**训练集 location 分布**：

| Location | 轨迹数 | 平均密度 | 汇入前均速 | 汇入后均速 |
|---|---:|---:|---:|---:|
| loc0 | 607 | 12.81 | 22.34 m/s | 25.07 m/s |
| loc2 | 1,411 | 6.65 | 19.66 m/s | 25.33 m/s |
| loc4 | 1,982 | 19.81 | 18.35 m/s | 22.89 m/s |
| loc5 | 1,783 | 10.13 | 20.53 m/s | 26.07 m/s |
| loc6 | 546 | 7.88 | 22.20 m/s | 26.43 m/s |

**建议图**：

- `docs/thesis_figures/fig2_merge_statistics.png`
- `docs/thesis_figures/fig3_trajectory_distributions.png`
- `docs/thesis_figures/merge_endpoints/all_locations_merge_endpoints.png`

**讲稿**：

> 数据不是手工规则生成的简单场景，而是 exiD 的真实高速无人机轨迹。训练和验证按 location 划分，避免同一地点泄漏。loc4 交通密度最高，loc6 更稀疏，后续在线单轨调试先从 loc6_rec79_t97 开始。

---

## 6. 第 3 页：数据处理方式

**标题**：从 exiD CSV 到 MetaDrive BEV episode

**建议流程图**：

```mermaid
flowchart LR
    A["exiD CSV<br/>tracks / tracksMeta / recordingMeta"] --> B["Lanelet2 标签<br/>ramp / main lane"]
    A --> C["OpenDRIVE 地图<br/>xodr"]
    C --> D["SUMO net.xml<br/>offset.disable-normalization"]
    B --> E["Ramp -> Main<br/>汇入轨迹筛选"]
    E --> F["MetaDrive Scenario<br/>ego + surrounding vehicles"]
    D --> F
    F --> G["BEV 渲染<br/>300x400 RGB"]
    G --> H["中心裁剪<br/>300x300"]
    H --> I["track*.npz<br/>obs/action/reward/done/pos/lanelet"]
```

| 步骤 | 输入 | 处理 | 输出 |
|---|---|---|---|
| 1. 地图转换 | OpenDRIVE `.xodr` | `netconvert --offset.disable-normalization` | SUMO `.net.xml` |
| 2. 坐标对齐 | exiD 轨迹 + OpenDRIVE offset | 直接使用本地米制坐标，叠加 MetaDrive 居中偏移 | 轨迹落在路网上 |
| 3. 汇入筛选 | tracks CSV + laneletId | 检测 ramp -> main lanelet 转换，过滤过短轨迹 | 10,179 条有效汇入 |
| 4. 场景回放 | SUMO 路网 + 车辆轨迹 | MetaDrive 构建道路拓扑，回放 ego 和周车 | 可闭环仿真的 scenario |
| 5. BEV 渲染 | MetaDrive camera | 300 x 400 RGB，以 ego 为中心裁剪 300 x 300 | 世界模型视觉输入 |
| 6. 训练样本 | 图像、动作、奖励、位置 | 保存为 `track*.npz` | 离线 WM / 历史 BC / 在线 warmup |

**样本字段**：

| 字段 | 形状 | 作用 |
|---|---|---|
| `bev_images` | `(T, 300, 400, 3)` | BEV 视觉输入，训练时中心裁剪 |
| `actions` | `(T, 2)` | steering / throttle |
| `rewards` | `(T,)` | reward head 与在线 buffer |
| `dones` | `(T,)` | continue head |
| `positions` | `(T, 2)` | 轨迹辅助头、人类轨迹流形先验 |
| `lanelet_ids` | `(T,)` | phase / merge 标签 |

**讲稿**：

> 数据处理的关键不是只把 CSV 转成图像，而是构造一个 **trajectory-conditioned closed-loop benchmark**。同一条真实轨迹既可以作为离线监督，也可以作为在线初始化和视频评估场景，从而让离线表示学习与闭环策略学习共享同一数据基底。

---

## 7. 第 4 页：训练流程

**标题**：从离线表征到在线闭环

**训练阶段流程图**：

```mermaid
flowchart TD
    D["Phase 1<br/>exiD -> MetaDrive BEV dataset"] --> W["Phase 2<br/>Decoder-Free RSSM World Model"]
    W --> A["Phase 3 historical<br/>BC / imagination ablations"]
    A --> E["Phase 4<br/>closed-loop evaluation"]
    E --> O["Online RL<br/>GT buffer init + guidance/reward shaping"]
    W --> O
    O --> V["Evidence<br/>WandB curves + videos + merge metrics"]

    A -. "negative result: 0% merge" .-> O
    E -. "survival != merge success" .-> O
```

| 阶段 | 训练/处理内容 | 目的 | 当前状态 |
|---|---|---|---|
| Phase 1 | 数据清洗、地图转换、BEV 回放 | 构建真实汇入训练集 | 已完成 |
| Phase 2 | 离线世界模型预训练 | 学习 BEV -> RSSM latent 动力学 | 当前最好结果 |
| Phase 3 | 历史离线 BC / imagination 消融 | 检查开环动作拟合和想象策略是否足够 | 作为负结果保留 |
| Phase 4 | 闭环评估 | 在 MetaDrive 真实场景里测 survival / collision / merge | 揭示闭环断点 |
| Online | GT buffer 初始化 + 在线 RL | 让策略真正学会闭环汇入 | 当前主线 |

**关键口径**：

- 当前在线主线 **不加载离线 BC actor checkpoint**。
- `--ac-ckpt` 已废弃；脚本使用 `--actor-init gt_buffer`。
- ExpH/ExpJ 中的 `bc_anchor_weight` / `gt_bc_weight` 是在线 buffer 或 GT/PID 动作上的轻量 anchor，不是离线 BC actor。

**讲稿**：

> 实验经历了一个很自然的收敛过程：先做数据和离线世界模型，再尝试离线 BC 和 imagination，发现它们闭环失败后，才转向在线 RL。现在的主线已经不是“加载一个 BC actor 去跑”，而是用 GT buffer 给 actor 一个初始方向，再通过在线奖励和真实环境交互继续训练。

---

## 8. 第 5 页：技术路线

**标题**：从真实轨迹到隐式世界模型再到在线策略

**建议技术路线图**：

```mermaid
flowchart LR
    subgraph Data["真实交通数据"]
        A["exiD tracks"] --> B["merge trajectory mining"]
        M["OpenDRIVE / Lanelet2"] --> C["MetaDrive road graph"]
        B --> C
        C --> D["ego-centric BEV episodes"]
    end

    subgraph WM["离线世界模型"]
        D --> E["CNN encoder"]
        E --> F["RSSM<br/>deter + categorical stoch"]
        F --> G["Decoder-Free objectives"]
        G --> H["Barlow off-diag"]
        G --> I["SIGReg on deter/logits"]
        G --> J["phase / traj / reward / continue heads"]
    end

    subgraph Policy["闭环策略"]
        F --> K["Actor-Critic imagination"]
        J --> K
        K --> L["MetaDrive online rollout"]
        L --> N["GT buffer / success replay"]
        N --> K
    end

    subgraph Eval["证据"]
        L --> P["merge success / collision / survival"]
        L --> Q["BEV videos"]
        K --> R["WandB curves"]
    end
```

**讲稿**：

> 这张图是整套工作的技术路线。上半部分负责从真实数据构造可闭环的汇入环境；中间是解码器无关世界模型，核心是让 RSSM latent 保留交通阶段和轨迹动力学；下半部分是在线 actor-critic，在真实 MetaDrive rollout 中用 GT buffer 和 reward shaping 修正策略。

---

## 9. 第 6 页：方法设计

**标题**：解码器无关的连续正则世界模型

```text
BEV image
  -> CNN frontend
  -> RSSM latent state
  -> Barlow off-diagonal decorrelation
  -> SIGReg on continuous deter/logits
  -> reward / continue / phase / trajectory auxiliary heads
  -> actor-critic imagination and online RL
```

**为什么不是标准 DreamerV3**：

| 标准 DreamerV3 | 当前设计 |
|---|---|
| CNN decoder 重建像素 | 去掉 decoder，避免重建空白路面 |
| KL 约束后验和先验 | SIGReg 约束连续状态到固定高斯 |
| 重建 loss 关注视觉细节 | Barlow / phase / traj 关注决策相关结构 |
| 适合通用视觉控制 | 针对高速汇入 BEV 和交通阶段做辅助监督 |

**三个关键改动**：

1. 删除像素解码器：避免模型容量被道路背景和视觉细节占用。
2. Barlow 只保留 off-diagonal：只做维度去冗余，不强迫相邻帧不变。
3. SIGReg 作用于连续状态：约束 deter 和 logits，不约束离散 one-hot。

**讲稿**：

> 标准世界模型喜欢通过重建来学习表示，但在驾驶 BEV 里，重建好看不等于能决策。我的设计把训练目标转向隐状态本身：特征维度不要冗余，连续状态不要坍塌，同时用 phase 和 trajectory 辅助头保留汇入相关几何信息。

---

## 10. 第 7 页：数学目标

**标题**：用显式分布正则替代像素重建和相对 KL

### RSSM latent dynamics

世界模型使用 RSSM 将历史动作和观测压缩到 latent state：

```math
h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}), \quad
z_t \sim q_\theta(z_t \mid h_t, e_t), \quad
\hat{z}_t \sim p_\theta(z_t \mid h_t)
```

其中 `h_t` 是 GRU deterministic state，`z_t` 是 stochastic state，`e_t = Enc(o_t)` 是 BEV embedding。

### Decoder-free objective

当前离线世界模型不优化像素重建，而优化：

```math
\mathcal{L}_{WM}
= \mathcal{L}_{reward}
+ \mathcal{L}_{continue}
+ \lambda_B \mathcal{L}_{Barlow}^{off}
+ \lambda_S \mathcal{L}_{SIGReg}
+ \lambda_{aux}\mathcal{L}_{aux}
```

其中辅助项包括 phase、trajectory、vehicle、curvature 等与驾驶几何相关的监督。

### Barlow off-diagonal decorrelation

传统 Barlow Twins 包含对角线不变性项，但驾驶序列中相邻帧车辆确实在运动，因此只保留 off-diagonal 去冗余：

```math
C_{ij} =
\frac{\sum_b \tilde{y}^{(t)}_{b,i}\tilde{y}^{(t+k)}_{b,j}}
{\sqrt{\sum_b(\tilde{y}^{(t)}_{b,i})^2}
 \sqrt{\sum_b(\tilde{y}^{(t+k)}_{b,j})^2}}
```

```math
\mathcal{L}_{Barlow}^{off}
= \sum_{i \ne j} C_{ij}^2
```

这相当于只约束 latent dimensions 之间去相关，而不强制 `t` 和 `t+k` 的同维特征相等。

### SIGReg on continuous states

SIGReg 基于 Cramér-Wold 定理：高维分布相等当且仅当任意一维投影分布相等。对连续隐状态 `x` 随机投影：

```math
u_m \sim \mathcal{N}(0, I), \quad
s_{b,m} = \langle x_b, \frac{u_m}{\|u_m\|}\rangle
```

用经验特征函数匹配标准高斯：

```math
\mathcal{L}_{SIGReg}
= \frac{1}{M}\sum_{m=1}^{M}
\int
\left|
\frac{1}{B}\sum_{b=1}^{B}\exp(i t s_{b,m})
- \exp(-t^2/2)
\right|^2
w(t) dt
```

本工作只对连续 `deter` 和 pre-sampling `logits` 施加 SIGReg，而不对离散 one-hot `z_t` 施加高斯约束。

**讲稿**：

> 这一页可以讲得更学术一点：核心不是“删 decoder”这么简单，而是把世界模型从像素重建目标转成隐状态分布约束。Barlow 控制维度冗余，SIGReg 控制整体分布退化，二者共同替代原 DreamerV3 中容易合谋坍塌的 KL 项。

---

## 11. 第 8 页：问题发现与根因

**标题**：两个 baseline 失败说明问题不是调参

### KL baseline：后验坍塌

| Step | KL loss | 现象 |
|---:|---:|---|
| 100 | 1.0000 | 直接卡在 free bits 下限 |
| 500 | 1.0000 | 随机状态未提供有效信息 |
| 1,100 | 1.0000 | 坍塌持续存在 |

**建议 WandB 曲线**：

| Run | 曲线 | 讲法 |
|---|---|---|
| `sigreg-dreamer / kl_p2_s42` | `wm/kl_loss` | KL 从早期开始恒为 1.0 |
| `sigreg-dreamer / kl_p2_s42` | `wm/loss_rec`, `wm/loss_rew` | 其他 head 可下降，但不代表 latent 健康 |

### SIG-old：作用空间错配

| Step | SIGReg loss |
|---:|---:|
| 100 | 0.0336 |
| 200 | 0.7971 |
| 500 | 2.0506 |
| 1,000 | 3.2021 |

**建议 WandB 曲线**：

| Run | 曲线 | 讲法 |
|---|---|---|
| `sigreg-dreamer / sigreg_old_discrete_p2_s42` 或旧 `sigreg_p2_s42` | `wm/sigreg_loss` | loss 反向上升，说明 one-hot 不适合匹配连续高斯 |

**讲稿**：

> 这两个失败非常关键。KL 失败说明标准 DreamerV3 的相对约束会让后验和先验一起弱化；SIG-old 失败说明 SIGReg 不能直接套在离散 one-hot 上。它们共同指向同一个结论：要约束连续隐状态，而不是重建像素或约束离散采样结果。

**建议可视化**：

| 图 | 横轴 | 纵轴 | 视觉结论 |
|---|---|---|---|
| KL collapse 曲线 | training step | `wm/kl_loss` | 水平线卡在 1.0 |
| SIG-old 发散曲线 | training step | `wm/sigreg_loss` | 从 0.03 上升到 3.2 |
| DF+SIG 稳定曲线 | training step | `wm/loss_barlow`, `wm/sigreg_deter+logits_loss` | 下降并稳定 |

---

## 12. 第 9 页：当前最好离线世界模型

**标题**：离线表征已经稳定

| 模型 | 关键指标 | 结论 |
|---|---:|---|
| DF+SIG+CNN+JEPA+Traj | Barlow ≈ 0.001，SIGReg ≈ 0.001 | 早期稳定离线表征 |
| df_traj_vc | Barlow ≈ 0.0096，traj ≈ 0.053 @ step14250 | 轨迹/车辆/曲率辅助监督有效 |
| df_ph | phase accuracy ≈ 99.4% @ step14100 | 当前在线主用 WM |

**建议放的曲线/图**：

| 素材 | 用途 |
|---|---|
| `meta_dreamer_pytorch/plots/df_traj_vc_vs_base_key.png` | Traj base vs Veh+Curv 对比 |
| `meta_dreamer_pytorch/plots/df_traj_p2_key.png` | P2 关键训练曲线 |
| WandB `df_ph` 的 `phase_accuracy` | 证明 phase head 可以可靠区分汇入阶段 |
| `docs/thesis_figures/fig5_trajectory_detail.png` | 展示轨迹几何细节 |

**建议可视化版式**：

| 位置 | 图形 | 信息 |
|---|---|---|
| 左上 | `phase_accuracy` 曲线 | `df_ph` 训练到约 99.4% |
| 右上 | Barlow/SIGReg 双曲线 | 表征没有坍塌 |
| 左下 | Traj base vs VC 曲线 | 辅助头对几何预测的贡献 |
| 右下 | trajectory detail 图 | 定性展示预测/轨迹几何 |

**讲稿**：

> 到这里可以给出一个正结果：世界模型不是没学起来。Barlow 和 SIGReg 都稳定到低值，phase head 接近饱和，说明模型已经能在离线数据上形成稳定的汇入阶段和轨迹表征。真正的问题出现在下一步：如何把这个表征转化为闭环动作。

---

## 13. 第 10 页：消融与对比实验

**标题**：每个消融都排除一个错误方向

| 实验 | 目的 | 结果 | 结论 |
|---|---|---|---|
| KL-base | 检查标准 DreamerV3 | KL 恒为 1.0 | 后验坍塌 |
| SIG-old | 检查离散 SIGReg | SIGReg 0.0336 -> 3.2021 | 作用空间错误 |
| SIG-deter + decoder | 连续 SIGReg 但保留 decoder | 未优于 DF+SIG | decoder 收益有限 |
| DF only | 只去 decoder + Barlow | 被 DF+SIG 替代 | 还需要连续正则 |
| DF+SIG | 完整离线 WM | Barlow/SIGReg 低值稳定 | 表征训练可行 |
| 旧离线 BC | 冻结 WM 后模仿动作 | best loss ≈ 0.0036 | 开环拟合好，闭环仍失败 |
| P3 imagination | 三个 WM 变体 | survival 约 79%，merge 0% | 想象训练未解决闭环 |
| P4 closed-loop | 随机/旧 BC/WM actor | survival 约 79.5%，merge 0% | 瓶颈转到在线策略 |

**建议 PPT 布局**：

| 区域 | 内容 |
|---|---|
| 左侧 | 上面的消融总结表 |
| 右上 | KL vs SIG-old vs DF+SIG 正则曲线 |
| 右下 | 旧离线 BC loss 曲线 + P4 merge 0% 表格 |

**讲稿**：

> 这一页的重点不是说所有实验都成功，而是说明实验排除了哪些路。标准 KL 不行，离散 SIGReg 不行，单纯开环 BC 也不行。这样故事自然推进到在线 RL：离线世界模型可用，但策略必须在真实闭环环境里继续学习。

---

## 14. 第 11 页：闭环断点

**标题**：离线 loss 好，不等于闭环会汇入

| 方法组 | Survival | Collision | Merge success | 解读 |
|---|---:|---:|---:|---|
| Random / 旧离线 BC / 三 WM actor | 约 79.5% | 约 20.5% | 0% | 多数 episode 未撞但驶离路网 |
| P3 imagination variants | 约 79% | 约 21% | 0% | 三个变体几乎一致 |
| Online v3 历史版 + BC aux | 0% merge @ ep90 | 少量 crash | 0% | 旧 BC / waypoint 引导不足 |

**根因解释**：

- survival 指标会误导：未撞车但驶离路网，不等于完成汇入。
- 旧离线 BC 只拟合专家分布内动作，闭环一偏离专家轨迹就失效。
- 早期在线 imagination reward 对 action 不敏感，actor 容易塌到零动作或饱和动作。
- 真实目标必须改成 `step >= merge_idx + 20` 且无碰撞的 merge success。

**指标定义**：

```math
\mathrm{MergeSuccess}
= \mathbf{1}\left[
t_{end} \ge m + \Delta
\land \neg \mathrm{collision}
\right], \quad \Delta=20
```

```math
\mathrm{Survival}
= \mathbf{1}[\neg \mathrm{collision}]
```

因此 `Survival` 高只能说明没撞车，不能说明完成汇入。PPT 里建议用一个 2x2 confusion-style 示意图区分：

| | 未碰撞 | 碰撞 |
|---|---|---|
| 完成汇入 | 真成功 | 不可接受 |
| 未完成汇入 | survival 假阳性 | 失败 |

**建议 WandB 曲线**：

| Run | 曲线 | 看什么 |
|---|---|---|
| `online-dreamer-v2 / online_dreamer_v2` | actor loss, BC loss, eval reward | 历史版 BC loss 低但 merge 仍 0 |
| `online-dreamer-v2 / online_act_loc6_v2` | action std, episode reward, eval merge | action 是否摆脱塌缩 |
| `online-dreamer-v2 / expH_gt_traj_guidance` | lateral deviation, heading error, eval reward | 人类轨迹流形先验是否约束策略偏离 |
| `online-dreamer-v2 / expJ_action_bonus` | phase bonus, action std, eval merge | action-dependent reward 是否改善探索 |

**讲稿**：

> 这个阶段最重要的认识是评价指标要改。之前 survival 看起来不低，但其实 merge success 是 0%。所以当前在线训练不再追求离线 BC loss，而是直接围绕闭环 merge success、动作多样性和视频行为来判断。

---

## 15. 第 12 页：当前在线方案

**标题**：没有离线 BC 后，在线策略怎么训练？

**当前主线**：

| 模块 | 设置 |
|---|---|
| 世界模型 | `df_ph/checkpoint_step14000.pt` |
| Actor 初始化 | `--actor-init gt_buffer` |
| 离线 BC checkpoint | 不加载，`--ac-ckpt` 已废弃 |
| warmup | 每条轨迹先用 PID / GT buffer 采集成功片段 |
| online anchor | `bc_anchor_weight` / `gt_bc_weight`，只使用在线 buffer 或 GT/PID 动作 |
| ExpH | 人类驾驶轨迹流形正则：cross-track + heading deviation penalty |
| ExpJ | 阶段条件动作正则：让 imagination reward 对动作敏感 |
| 单轨调试 | loc6_rec79_t97，merge_idx=59，LOW density |

**ExpH 的正式包装：人类驾驶轨迹流形正则**

- 不直接把专家动作作为最终策略，而是把真实驾驶轨迹看作局部可行行为流形。
- 通过横向偏差和航向偏差约束策略不要过早脱离人类可行汇入走廊。
- 这更接近 **demonstration-conditioned geometric regularization**，不是简单的 imitation learning。

这个先验约束可写成：

```math
r_t^{geo}
= r_t^{env}
- \alpha \cdot d_{\perp}(p_t, \tau^{GT})
- \beta \cdot |\Delta\psi_t|
```

其中 `d_perp` 是 ego 到 GT 轨迹最近点的横向偏差，`\Delta\psi_t` 是 heading deviation。

**ExpJ 的正式包装：阶段条件动作正则**

- 解决 actor collapse：旧 reward 对同一状态下不同动作区分不够。
- Phase 0 奖励适度加速与车道保持。
- Phase 1 奖励汇入转向、惩罚刹车。
- Phase 2 奖励平稳巡航。

阶段条件动作正则可写成：

```math
r_t^{imag}
= r_t^{phase}
+ r_t^{action}(a_t, \phi_t)
- \lambda_c \cdot \mathrm{CrashRisk}_t
```

其中 `\phi_t` 是 phase head 输出的汇入阶段分布。动作项按阶段路由：

```math
r_t^{action}
= \sum_{k \in \{0,1,2\}} P(\phi_t=k \mid h_t, z_t)
\cdot b_k(a_t)
```

例如 phase 0 奖励适度正 throttle 并惩罚大 steering，phase 1 奖励汇入转向并惩罚 braking，phase 2 奖励平稳巡航。

**讲稿**：

> 当前在线方案的核心变化是：不再相信一个离线 BC actor 能直接闭环，而是把真实人类轨迹提升为几何可行域先验，把动作奖励改成阶段条件正则。前者约束策略不要偏离可行汇入走廊，后者避免 actor 在想象训练中塌缩到零动作或饱和动作。两者都服务于一个目标：真实闭环 merge success。

---

## 16. 第 13 页：阶段性创新点

**标题**：从工程尝试包装成方法贡献

这一页建议放在方法和实验之间，或者作为答辩备份页。不要说“我加了 GT 轨迹引导”，而要说“我引入了人类驾驶轨迹流形先验”。

| 创新点 | 学术包装 | 对应实现 / 证据 |
|---|---|---|
| 真实数据闭环环境构建 | 基于真实无人机轨迹的 trajectory-conditioned closed-loop benchmark | exiD -> MetaDrive BEV episode，10,179 条汇入轨迹 |
| 解码器无关世界模型 | Decoder-free RSSM representation learning for driving decision | 去除 pixel decoder，用 Barlow/SIGReg/aux heads 训练 latent |
| 连续隐状态分布正则 | Continuous-state distribution regularization under Cramér-Wold projections | SIGReg 作用于 deter/logits，而非离散 one-hot |
| 时序去冗余目标改造 | Dynamics-preserving off-diagonal decorrelation | Barlow 只保留 off-diagonal，避免强制相邻帧不变 |
| 汇入阶段辅助表征 | Phase-aware latent supervision for maneuver understanding | `df_ph` phase accuracy ≈ 99.4% |
| 人类驾驶轨迹流形先验 | Demonstration-conditioned geometric regularization | ExpH：lateral deviation / heading deviation 约束 |
| 阶段条件动作正则 | Phase-conditioned action-sensitive imagination reward | ExpJ：按 ramp/merge/cruise 阶段路由动作奖励 |
| 闭环指标重定义 | Merge-success-centered evaluation protocol | `step >= merge_idx + 20` 且无碰撞 |

**可视化建议**：

```mermaid
flowchart LR
    A["真实人类轨迹<br/>trajectory manifold"] --> B["几何可行域先验<br/>lateral + heading regularization"]
    C["Phase-aware latent<br/>ramp / merge / cruise"] --> D["阶段条件动作正则<br/>action-sensitive reward"]
    B --> E["Online actor"]
    D --> E
    E --> F["Closed-loop merge success"]
```

**讲稿**：

> 这里可以把创新点讲得更集中。第一类贡献是世界模型训练目标的改造：不再依赖像素重建，而是用连续分布正则和时序去冗余学 latent。第二类贡献是在线决策的先验注入：不直接复制专家动作，而是把真实驾驶轨迹抽象成人类可行行为流形，再结合阶段条件动作正则提高在线探索质量。

---

## 17. 第 14 页：视频与曲线证据

**标题**：视频看行为，WandB 看训练过程

**主视频**：

| 用途 | 文件 | 时长 | 说明 |
|---|---|---:|---|
| GT 真实轨迹 | `meta_dreamer_pytorch/warmup_videos/gt_loc6_rec79_t97.mp4` | 26.0s | 证明地图和轨迹回放正确 |
| ExpH episode 460 | `docs/thesis_presentation_assets/videos/ep460_loc6_rec79_t97_expH_gt_traj_guidance.mp4` | 16.0s | 来自 HPC `logs/expH_gt_traj_guidance` |

**备选视频**：

| 文件 | 用途 |
|---|---|
| `meta_dreamer_pytorch/warmup_videos/ep002_loc6_rec79_t97.mp4` | 在线早期行为 |
| `meta_dreamer_pytorch/warmup_videos/ep003_loc6_rec79_t97.mp4` | 在线早期行为 |
| `meta_dreamer_pytorch/logs/online_videos/loc4_rec66_t781.mp4` | 高密度 location 片段 |
| `meta_dreamer_pytorch/logs/online_videos/loc6_rec82_t1310.mp4` | loc6 测试片段 |

**曲线索引**：

| 结论 | WandB run / 本地素材 | 曲线 |
|---|---|---|
| KL 坍塌 | `sigreg-dreamer / kl_p2_s42` | `wm/kl_loss` |
| 离散 SIGReg 错误 | `sigreg_old_discrete_p2_s42` 或旧 `sigreg_p2_s42` | `wm/sigreg_loss` |
| DF+SIG 稳定 | `df_sigreg_p2_s42`, `df_sig_cnn_p2_s42`, `df_ph` | `wm/loss_barlow`, `wm/sigreg_deter+logits_loss` |
| 辅助头有效 | `df_traj_base`, `df_traj_vc`, `df_ph` | `wm/loss_traj`, `wm/loss_vehicle`, `phase_accuracy` |
| 旧 BC 只是开环拟合 | `bc_vc_base` 或 `bc_traj_vc_training_log.jsonl` | `bc_loss` |
| 人类轨迹流形先验 | `online-dreamer-v2 / expH_gt_traj_guidance` | lateral deviation, heading error, eval reward |
| 阶段条件动作正则 | `online-dreamer-v2 / expJ_action_bonus` | action std, phase bonus, eval merge |

**建议结果可视化矩阵**：

| 页内图 | 图形类型 | 目的 |
|---|---|---|
| GT vs ExpH | 并排视频或关键帧 | 展示人类轨迹流形先验后的行为趋势 |
| KL/SIG-old/DF+SIG | 三曲线对比 | 显示正则设计差异 |
| phase accuracy | 单曲线 + 最优点标注 | 支撑 `df_ph` 作为在线 WM |
| P4 闭环结果 | 堆叠柱状图 | survival / collision / merge success 一眼对比 |
| Online ExpH/ExpJ | 多曲线 panel | action std、reward、eval merge 联动 |

**讲稿**：

> 视频和曲线要配合讲。视频回答“车到底怎么开”，WandB 回答“训练过程中为什么会这样”。例如 ExpH 的视频不要讲成“GT 带着车走”，而要讲成“策略在真实驾驶轨迹流形附近探索”，对应曲线看 lateral deviation、heading error 和 eval merge。

---

## 18. 第 15 页：阶段性结论与下一步

**标题**：当前完成了表征，下一步打开闭环成功率

**已经完成**：

1. exiD 到 MetaDrive 的真实数据闭环管线。
2. 10,179 条有效汇入轨迹清洗，6,329 条训练轨迹。
3. KL baseline 后验坍塌和离散 SIGReg 失败的复现。
4. 解码器无关连续正则世界模型稳定训练。
5. Phase / trajectory / vehicle / curvature 辅助监督。
6. 旧离线 BC、P3 imagination、P4 闭环负结果定位。
7. 当前在线主线：GT buffer 初始化、人类驾驶轨迹流形先验、阶段条件动作正则。
8. 每个关键结论都有 WandB 曲线、日志或视频素材可追溯。

**下一步优先级**：

| 优先级 | 实验 | 目标 |
|---:|---|---|
| P0 | 复核 ExpH episode 460 的日志和 WandB 曲线 | 验证人类轨迹流形先验是否降低偏离 |
| P0 | 复核 ExpJ action bonus 最新 HPC 结果 | 看阶段条件动作正则是否改善 action std 和 eval merge |
| P0 | 固定 loc6_rec79_t97 单轨调参 | 快速判断策略是否学会汇入方向 |
| P1 | 低密度 loc6 -> 中密度 loc0/2 -> 高密度 loc4 curriculum | 降低在线探索难度 |
| P1 | 统一 merge success 判据 | `step >= merge_idx + 20` 且无碰撞 |
| P2 | 在线 anchor 权重消融 | 比较 scratch / gt_buffer / anchor weight |

**最终收束句**：

> 阶段性结论是：离线世界模型已经能稳定理解真实汇入场景，但闭环策略还不能只靠离线拟合得到。后续工作的关键是利用已经稳定的世界模型，把人类轨迹流形先验、阶段条件动作正则和 curriculum 对齐到真正的 merge success。

---

## 19. 备份页：不要讲错的口径

**可以说**：

- 当前在线主线不加载离线 BC actor checkpoint。
- `bc_anchor_weight` / `gt_bc_weight` 是在线 buffer 或 GT/PID 动作 anchor，不是旧 BC actor。
- 旧离线 BC best loss 低，但闭环 merge success 为 0%，所以只作为负结果。
- 世界模型离线表征稳定，但闭环策略仍需要在线 RL。
- ExpH/ExpJ 是内部实验代号；正式讲法用“人类驾驶轨迹流形先验”和“阶段条件动作正则”。

**不要说**：

- “当前已经学会自动汇入。”
- “BC 已经解决策略初始化。”
- “survival 高就代表汇入成功。”
- “ExpH 视频就是最终成功结果。”
- “我直接用了 GT 轨迹引导策略。”
