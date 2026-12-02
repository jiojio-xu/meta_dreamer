# 阶段性汇报内容草稿

> **阶段性历史材料**：脚本名和“最新实验”描述对应当时状态，不作为当前提交入口。
> 当前代码导航见 `meta_dreamer_pytorch/README.md`。

> 题目：基于有模型强化学习的高速公路匝道汇入决策研究  
> 时间：2026-06-16  
> 用途：毕设阶段性汇报，后续可直接拆成 PPT

---

## 0. 汇报主线

本阶段工作的核心结论是：**在高速匝道汇入场景中，离线世界模型表征已经稳定，传统 DreamerV3/KL 与错误 SIGReg 设计的问题也被实验定位；但从离线表征到闭环汇入策略仍存在明显断点，下一阶段重点应放在在线 RL 奖励、动作初始化和真实闭环成功率提升。**

建议汇报不要包装成“端到端成功”，而要讲成一条更可信的科研故事：

1. 真实 exiD 匝道汇入数据已经完成清洗、渲染和统计。
2. 标准 DreamerV3 的 KL 正则在该任务上发生后验坍塌。
3. 直接把 SIGReg 用在离散 one-hot stochastic state 上会反向发散。
4. 解码器无关的连续状态正则化世界模型训练稳定，是当前最好结果。
5. 历史离线 BC 与 P3 imagination 不能解决闭环汇入；当前在线主线已移除离线 BC actor checkpoint，改用 GT buffer 初始化和在线轨迹约束。
6. 目前已完成 GT warmup 修复、真实视频验证、GT trajectory guidance 和 action-dependent online reward 方案。

---

## 1. PPT 页 1：研究问题

**页面标题**：高速公路匝道汇入中的闭环决策问题

**核心内容**：

- 场景：自车从匝道进入主路，需要在有限加速距离内完成安全汇入。
- 难点：交互车辆速度高、可用 gap 动态变化、碰撞代价高、纯离线模仿容易分布偏移。
- 目标：学习一个可用于闭环策略训练的隐式世界模型，减少真实环境交互成本。

**建议图**：

- `docs/thesis_figures/fig1_scenes/loc6_merge_scene.png`
- `docs/thesis_figures/fig1_trajectories/loc6_merge_trajectories.png`

**讲稿要点**：

> 本课题不是做单帧预测，也不是只做轨迹回放，而是希望在真实无人机轨迹构建的 MetaDrive 场景中，让智能体学会闭环完成汇入。核心挑战在于世界模型既要理解 BEV 场景，又要服务于动作决策。

---

## 2. PPT 页 2：数据管线与规模

**页面标题**：exiD 真实交通数据到 MetaDrive BEV 的转换

**数据来源**：

| 项目 | 内容 |
|---|---|
| 数据集 | exiD dataset v2.1 |
| 采集方式 | 德国高速公路无人机航拍轨迹 |
| 场景类型 | 高速公路匝道汇入 / 主路交互 |
| 原始频率 | 25 FPS |
| 地图格式 | Lanelet2 + OpenDRIVE |
| 使用字段 | `xCenter`, `yCenter`, `heading`, `xVelocity`, `yVelocity`, `laneletId`, `trackId`, vehicle size |

**核心结果**：

| 项目 | 数量 / 设置 |
|---|---:|
| exiD 原始地点 | 7 个高速公路 location |
| 清洗后汇入轨迹 | 10,179 条 |
| 训练轨迹 | 6,329 条 |
| 验证轨迹 | 3,850 条 |
| BEV 输入 | 300 x 300 中心裁剪 RGB |
| 动作空间 | steering, throttle 二维连续动作 |

**训练集分布**：

| Location | 训练轨迹数 | 平均密度 | 汇入前平均速度 | 汇入后平均速度 |
|---|---:|---:|---:|---:|
| loc0 | 607 | 12.81 | 22.34 m/s | 25.07 m/s |
| loc2 | 1,411 | 6.65 | 19.66 m/s | 25.33 m/s |
| loc4 | 1,982 | 19.81 | 18.35 m/s | 22.89 m/s |
| loc5 | 1,783 | 10.13 | 20.53 m/s | 26.07 m/s |
| loc6 | 546 | 7.88 | 22.20 m/s | 26.43 m/s |

**处理流程**：

| 步骤 | 输入 | 处理 | 输出 |
|---|---|---|---|
| 1. 地图转换 | exiD OpenDRIVE `.xodr` | `netconvert --offset.disable-normalization` 转 SUMO `.net.xml` | 与轨迹同坐标系的路网 |
| 2. 汇入轨迹筛选 | tracks CSV + lanelet 标签 | 检测 ramp -> main lanelet 转换，过滤过短轨迹 | 10,179 条有效汇入 |
| 3. 数据划分 | 7 个 location | loc0/2/4/5/6 训练，loc1/3 验证 | location-level 泛化划分 |
| 4. MetaDrive 回放 | 轨迹 + SUMO 路网 | 构建道路拓扑，ReplayEgoCarPolicy 回放 | BEV 图像和周车交互 |
| 5. 样本保存 | 每条轨迹 episode | 记录图像、动作、奖励、done、位置、lanelet id | `track*.npz` 离线训练样本 |

**单条训练样本格式**：

| 字段 | 形状 / 类型 | 用途 |
|---|---|---|
| `bev_images` | `(T, 300, 400, 3)` uint8，训练时中心裁剪到 300 x 300 | 世界模型视觉输入 |
| `actions` | `(T, 2)` float32 | steering / throttle 监督与 replay |
| `rewards` | `(T,)` float32 | reward head / online buffer |
| `dones` | `(T,)` bool | continue head |
| `positions` | `(T, 2)` float32 | 轨迹辅助头、GT guidance |
| `lanelet_ids` | `(T,)` int32 | phase / merge 标签 |

**建议图**：

- `docs/thesis_figures/fig2_merge_statistics.png`
- `docs/thesis_figures/fig3_trajectory_distributions.png`
- `docs/thesis_figures/merge_endpoints/all_locations_merge_endpoints.png`

**讲稿要点**：

> 当前数据不是人工规则生成的 toy scenario，而是来自 exiD 的真实高速无人机轨迹。loc4 密度最高，loc6 较稀疏，能够覆盖不同难度的汇入场景。

---

## 3. PPT 页 3：训练流程总览

**页面标题**：从离线世界模型到在线闭环策略

**训练阶段**：

| 阶段 | 训练内容 | 数据 / 环境 | 主要输出 |
|---|---|---|---|
| Phase 1 | 数据清洗与 BEV 回放 | exiD CSV + OpenDRIVE + MetaDrive | 训练/验证 npz，轨迹统计图 |
| Phase 2 | 离线世界模型预训练 | 6,329 条训练汇入轨迹 | RSSM + phase/traj/vehicle/curvature heads |
| Phase 3 | 历史行为克隆 / imagination 消融 | 离线动作标签 + WM latent rollout | 旧 BC actor / P3 actor，仅作负结果对照 |
| Phase 4 | 闭环评估 | MetaDrive exiD 场景 | survival / collision / merge success |
| Online | 当前主线：真实环境交互式微调 | 单轨 loc6_rec79_t97 -> 多轨 curriculum | 无离线 BC checkpoint；GT warmup、gt_buffer 初始化、ExpH/ExpJ、视频与 WandB 曲线 |

**关键训练配置**：

| 项目 | 设置 |
|---|---|
| 输入分辨率 | 300 x 300 BEV RGB |
| Encoder | CNN frontend + BEV encoder |
| RSSM | deter_dim=1024, stoch_dim=32, stoch_classes=64 |
| Batch | batch_size=32, batch_length=50 |
| 优化器 | learning_rate=3e-4 |
| 核心正则 | Barlow off-diagonal + SIGReg on deter/logits |
| 在线主 WM | `logs/df_ph/checkpoint_step14000.pt` |
| 在线 actor | 不加载离线 BC checkpoint；`--actor-init gt_buffer` |

**WandB 使用方式**：

| 类别 | Project / Run |
|---|---|
| Phase 2 / P3 历史实验 | `sigreg-dreamer / <run_name>` |
| Online 实验 | `online-dreamer-v2 / <run_name>` |
| HPC 模式 | `WANDB_MODE=offline`，实验结束后同步到云端 |

**讲稿要点**：

> 这套实验不是单次训练，而是一个分阶段闭环系统。前半部分解决“看懂真实汇入过程”，后半部分解决“在仿真环境里做出动作并完成汇入”。

---

## 4. PPT 页 4：方法框架

**页面标题**：解码器无关的隐式世界模型

**方法结构**：

```text
exiD BEV image
   -> CNN frontend / BEV encoder
   -> RSSM hidden state
   -> Barlow off-diagonal decorrelation
   -> SIGReg on continuous states
   -> reward / continue / phase / trajectory auxiliary heads
   -> actor-critic imagination and online RL
```

**设计动机**：

- 删除像素解码器：避免把容量浪费在重建空白路面和视觉细节上。
- Barlow 只保留 off-diagonal：只做维度去冗余，不强迫相邻帧表示不变。
- SIGReg 作用于连续状态：约束 deter 和 logits，而不是离散 one-hot。
- Phase / trajectory 辅助头：给汇入阶段和运动几何提供更直接监督。

**讲稿要点**：

> 我们的关键改动不是简单换一个 loss，而是把世界模型的监督目标从“重建像素”转向“保留对控制有用的隐状态结构”。

---

## 5. PPT 页 5：为什么 KL baseline 失败

**页面标题**：DreamerV3 KL 在该任务中发生后验坍塌

**实验结果**：

| Step | KL loss | 现象 |
|---:|---:|---|
| 100 | 1.0000 | 直接卡在 free bits 下限 |
| 500 | 1.0000 | 随机状态未提供有效信息 |
| 1,100 | 1.0000 | 坍塌持续存在 |

**建议放的 WandB 曲线**：

| 曲线 | Run | 要观察的现象 |
|---|---|---|
| `wm/kl_loss` | `sigreg-dreamer / kl_p2_s42` | 从 step100 起恒等于 1.0 |
| `wm/loss_rec` | `sigreg-dreamer / kl_p2_s42` | 重建 loss 仍在优化，但随机状态信息退化 |
| `wm/loss_rew` | `sigreg-dreamer / kl_p2_s42` | reward head 可学习不等于 latent 健康 |

**解释**：

KL 是后验 `q(s_t | h_t, e_t)` 与先验 `p(s_t | h_t)` 之间的相对约束。当两者都可学习时，它们可以同时退化到低信息量分布。free bits 只能把数值托在 1.0，不能保证后验真正编码 BEV 观测。

**可讲结论**：

> 标准 DreamerV3 的失败不是调参偶然，而是这个驾驶 BEV 任务中“像素重建 + 相对 KL 约束”的结构性问题。

---

## 6. PPT 页 6：为什么旧 SIGReg 失败

**页面标题**：SIGReg 必须作用于连续状态，而不是离散 one-hot

**实验结果**：

| Step | SIGReg loss |
|---:|---:|
| 100 | 0.0336 |
| 200 | 0.7971 |
| 500 | 2.0506 |
| 800 | 3.2019 |
| 1,000 | 3.2021 |

**建议放的 WandB 曲线**：

| 曲线 | Run | 要观察的现象 |
|---|---|---|
| `wm/sigreg_loss` | `sigreg-dreamer / sigreg_old_discrete_p2_s42` 或旧 `sigreg_p2_s42` | loss 从约 0.03 上升到约 3.2 |
| `wm/loss_dyn` | 同上 | 正则项成为主要损失 |
| `wm/loss_rec` | 同上 | 有 decoder 也无法修复分布错配 |

**解释**：

RSSM 的 stochastic state 是 Gumbel-softmax 后的 one-hot 离散向量；SIGReg 的目标是让连续表示匹配各向同性高斯。把连续分布正则硬套到稀疏离散 one-hot 上，会使模型越学习越偏离高斯目标。

**可讲结论**：

> SIGReg 本身不是问题，问题在作用空间。后续最好结果都使用连续的 deter 和 logits 作为正则对象。

---

## 7. PPT 页 7：当前最好离线世界模型

**页面标题**：DF + SIGReg + auxiliary heads 获得稳定表征

**推荐主结果**：

| 模型 | 关键指标 | 结论 |
|---|---:|---|
| DF+SIG+CNN+JEPA+Traj | Barlow ≈ 0.001, SIGReg ≈ 0.001 | 早期稳定离线表征 |
| df_traj_vc | Barlow ≈ 0.0096, traj ≈ 0.053 @ step 14250 | 历史离线动作拟合消融底座 |
| df_ph | phase accuracy ≈ 99.4% @ step 14100 | 当前在线主用世界模型 |

**建议图**：

- `meta_dreamer_pytorch/plots/df_traj_vc_vs_base_key.png`
- `meta_dreamer_pytorch/plots/df_traj_p2_key.png`
- `docs/thesis_figures/fig5_trajectory_detail.png`

**建议放的 WandB / 本地曲线**：

| 对比 | 曲线或图片 | 说明 |
|---|---|---|
| DF+SIG vs KL / SIG-old | `wm/loss_barlow`, `wm/sigreg_deter+logits_loss`, `wm/kl_loss`, `wm/sigreg_loss` | 展示连续正则稳定，KL/离散 SIGReg 失败 |
| Traj base vs Veh+Curv | `meta_dreamer_pytorch/plots/df_traj_vc_vs_base_key.png` | 展示加入车辆/曲率辅助监督后的训练差异 |
| PhaseHead | WandB run 对应 `df_ph`，曲线看 `phase_accuracy` | 作为在线主用 WM 的选择依据 |

**讲稿要点**：

> 当前最有价值的正结果是离线世界模型：Barlow 和 SIGReg 都能稳定到低值，phase head 对汇入阶段的识别接近饱和。这说明感知与阶段表征已经不是主要瓶颈。

---

## 8. PPT 页 8：消融实验总结

**页面标题**：从失败消融定位真实瓶颈

| 实验 | 目的 | 最好/典型结果 | 结论 |
|---|---|---|---|
| KL-base | 标准 DreamerV3 baseline | KL loss 恒为 1.0 | 后验坍塌 |
| SIG-old | SIGReg on one-hot | 0.0336 -> 3.2021 | 作用空间错误 |
| SIG-deter + decoder | 连续 SIGReg 但保留 decoder | 未优于 DF+SIG | 解码器收益有限 |
| DF only | 无解码器 + Barlow | 被 DF+SIG 替代 | 需要连续正则防坍塌 |
| DF+SIG+JEPA+Traj | 完整离线表征 | Barlow/SIGReg 约 0.001 | 离线表征稳定 |
| 旧离线 BC actor | 冻结 WM 后模仿动作 | best loss ≈ 0.0036 | 仅作历史负结果；当前在线不再加载 |
| P3 imagination | 三个 WM 变体 | 79% survival, 21% collision | 结构变化不能解决闭环 |
| P4 closed-loop | 随机/旧离线 BC/WM actor | 79.5% survival, 20.5% collision, 0% merge | 瓶颈转向在线策略学习 |

**建议 PPT 放法**：

| 页内元素 | 内容 |
|---|---|
| 左侧表格 | 上面的消融总结表，突出每个实验回答的问题 |
| 右侧曲线 1 | KL vs SIG-old vs DF+SIG 的正则项曲线 |
| 右侧曲线 2 | 旧离线 BC loss 曲线，说明开环动作拟合可以很低但不能闭环 |
| 页脚结论 | “离线 loss 下降 ≠ 闭环 merge 成功” |

**WandB 对比曲线清单**：

| 对比问题 | Runs | 曲线 | 预期视觉效果 |
|---|---|---|---|
| KL 是否坍塌 | `kl_p2_s42` | `wm/kl_loss` | 水平卡在 1.0 |
| 离散 SIGReg 是否错误 | `sigreg_old_discrete_p2_s42` / `sigreg_p2_s42` | `wm/sigreg_loss` | 快速上升到约 3.2 |
| 完整 WM 是否稳定 | `df_sigreg_p2_s42`, `df_sig_cnn_p2_s42`, `df_ph` | `wm/loss_barlow`, `wm/sigreg_deter+logits_loss` | 下降并稳定到低值 |
| 辅助头是否有帮助 | `df_traj_base`, `df_traj_vc`, `df_ph` | `wm/loss_traj`, `wm/loss_vehicle`, `phase_accuracy` | traj/phase 指标稳定 |
| 旧离线 BC 是否只是开环拟合 | `bc_vc_base` 或本地 `bc_traj_vc_training_log.jsonl` | `bc_loss` | loss 很低，但闭环 0% merge；当前在线已弃用该 actor |
| 在线奖励是否改善行为 | `online_act_loc6_v2`, `expH_gt_traj_guidance`, `expJ_action_bonus` | `episode_reward`, `eval/success`, `eval/merge_success`, action std | 用来解释视频行为变化 |

**讲稿要点**：

> 这些消融最重要的价值是排除错误方向：继续堆离线 BC loss 或换一个世界模型小变体，都不能自然产生闭环汇入能力。

---

## 9. PPT 页 9：闭环评估结果与问题定位

**页面标题**：离线表征到闭环汇入之间仍有断点

**闭环结果**：

| 方法组 | Survival | Collision | Merge success | 平均步数 | 解读 |
|---|---:|---:|---:|---:|---|
| Random / 旧离线 BC / 三种 WM actor | 约 79.5% | 约 20.5% | 0% | 约 27 步 | 多数 episode 未撞但驶离路网 |
| P3 imagination variants | 79% | 21% | 0% | 约 30 步 | 变体几乎一致 |
| Online v3 历史版 + BC aux | 0% merge @ ep90 | 少量 crash | 0% | 约 3300 env steps | 旧 BC / waypoint 引导不足 |

**问题定位**：

- 历史离线 BC loss 低并不代表闭环稳定，因为闭环状态分布会迅速偏离专家轨迹。
- P3 imagination 在错误奖励或错误终止条件下会学到“活着但不汇入”的局部策略。
- 在线 actor 初始化和 reward shaping 比世界模型结构更关键。

**建议放的 WandB 曲线**：

| 实验 | Run | 曲线 | 讲法 |
|---|---|---|---|
| Online v3 历史版 | `online_dreamer_v2` / `online_no_wp` / `online_wp` | actor loss, BC loss, eval reward | BC loss 到 0 但 merge 仍 0%，说明旧 BC/waypoint 不够 |
| 单轨 action reward | `online_act_loc6_v2` | action std, episode reward, eval merge | 看 actor 是否摆脱零动作或饱和动作 |
| ExpH | `expH_gt_traj_guidance` | lateral deviation, heading error, eval reward, success | 证明 GT trajectory guidance 是否让行为接近人类轨迹 |
| ExpJ | `expJ_action_bonus` | phase bonus, action std, eval merge | 证明 action-dependent reward 是否带来有效探索 |

**可讲结论**：

> 当前阶段的负结果很清楚：离线学会“看懂汇入过程”不等于闭环学会“做出汇入动作”。下一阶段要把评估指标直接对齐到 merge success。

---

## 10. PPT 页 10：真实视频验证素材

**页面标题**：真实轨迹回放与在线策略测试视频

**推荐主视频**：

| 用途 | 视频 | 时长 | 说明 |
|---|---|---:|---|
| GT 真实轨迹基准 | `meta_dreamer_pytorch/warmup_videos/gt_loc6_rec79_t97.mp4` | 26.0s | loc6, rec79, tid97，真实汇入轨迹 |
| ExpH GT trajectory guidance | `docs/thesis_presentation_assets/videos/ep460_loc6_rec79_t97_expH_gt_traj_guidance.mp4` | 16.0s | 来自 HPC `/share/home/u23516/code/meta_dreamer-main/pytorch/logs/expH_gt_traj_guidance`，episode 460 |
| 在线策略 episode 2 | `meta_dreamer_pytorch/warmup_videos/ep002_loc6_rec79_t97.mp4` | 26.0s | 同一轨迹上的在线尝试 |
| 在线策略 episode 3 | `meta_dreamer_pytorch/warmup_videos/ep003_loc6_rec79_t97.mp4` | 26.0s | 对比策略行为变化 |
| 在线策略 episode 4 | `meta_dreamer_pytorch/warmup_videos/ep004_loc6_rec79_t97.mp4` | 26.0s | 对比稳定性 |
| 在线策略 episode 5 | `meta_dreamer_pytorch/warmup_videos/ep005_loc6_rec79_t97.mp4` | 26.0s | 对比稳定性 |

**补充多地点测试视频**：

| 视频 | 时长 | 说明 |
|---|---:|---|
| `meta_dreamer_pytorch/logs/online_videos/loc0_rec1_t80.mp4` | 2.5s | loc0 测试片段 |
| `meta_dreamer_pytorch/logs/online_videos/loc0_rec5_t200.mp4` | 2.5s | loc0 测试片段 |
| `meta_dreamer_pytorch/logs/online_videos/loc0_rec11_t549.mp4` | 2.8s | loc0 测试片段 |
| `meta_dreamer_pytorch/logs/online_videos/loc4_rec66_t781.mp4` | 2.2s | loc4 高密度 location 测试片段 |
| `meta_dreamer_pytorch/logs/online_videos/loc6_rec82_t1310.mp4` | 4.6s | loc6 测试片段 |

**建议讲法**：

> PPT 中主放 `gt_loc6_rec79_t97.mp4` 与 `ep460_loc6_rec79_t97_expH_gt_traj_guidance.mp4` 的并排对比。GT 视频用于证明地图、坐标、道路和车辆回放已经对齐；ExpH 视频用于展示加入 GT trajectory guidance 后，在线策略在同一真实轨迹上的阶段性行为。若视频仍未完成稳定汇入，讲法应保持为“指导信号让策略更接近真实轨迹，但闭环 merge success 仍需量化提升”。

---

## 11. PPT 页 11：关键工程修复

**页面标题**：GT warmup 修复让在线训练具备可用起点

**关键进展**：

- 修复 GT 物理映射后，warmup 轨迹从原先约 10 步提升到 **418 步**。
- 在线主策略不再加载旧 `bc_vc_base` actor，而是使用 `--actor-init gt_buffer`：
  - 先用真实轨迹 / PID 行为填充 buffer。
  - 再用 buffer 中的 PID action 做短程 online imitation。
  - 避免旧 BC checkpoint 与在线输入结构不匹配。
- 注意：ExpH/ExpJ 脚本中的 `--bc-anchor-weight 0.05` 和 `--gt-bc-weight 0.3` 不是离线 BC checkpoint，而是在线 buffer / GT 轨迹上的轻量 actor anchor。

**当前在线方案**：

| 组件 | 设置 |
|---|---|
| 世界模型 | `df_ph/checkpoint_step14000.pt` |
| Actor 初始化 | `gt_buffer`，不加载离线 BC checkpoint |
| 在线 imitation anchor | `bc_anchor_weight` / `gt_bc_weight`，仅使用在线 buffer 或 GT/PID 动作 |
| 轨迹引导 | ExpH `gt_traj_guidance`，视频见 `docs/thesis_presentation_assets/videos/ep460_loc6_rec79_t97_expH_gt_traj_guidance.mp4` |
| 奖励 | action-dependent phase bonus / GT trajectory guidance 消融对比 |
| 单轨脚本 | `meta_dreamer_pytorch/slurm_online_action_reward_single.sh` |
| 多轨脚本 | `meta_dreamer_pytorch/slurm_online_action_reward.sh` |
| GT trajectory guidance 脚本 | `meta_dreamer_pytorch/slurm_expH_gt_traj_guidance.sh` |
| 最新实验脚本 | `meta_dreamer_pytorch/slurm_expJ_action_bonus.sh` |

**讲稿要点**：

> 这一页可以强调工程意义：如果 GT warmup 本身都走不远，在线 RL 没有可靠起点；修复后才真正进入“策略学习问题”。

---

## 12. PPT 页 12：Job / WandB / 素材索引

**页面标题**：每个实验都能追到曲线、日志和视频

| 实验 | SLURM / 日志目录 | WandB project / run | 建议放的曲线 | 对应素材 |
|---|---|---|---|---|
| KL baseline | `logs/kl_p2/` | `sigreg-dreamer / kl_p2_s42` | `wm/kl_loss`, `wm/loss_rec`, `wm/loss_rew` | `meta_dreamer_pytorch/logs/kl_p2_training_log.jsonl` |
| SIG-old | `logs/sigreg_old_p2/` | `sigreg-dreamer / sigreg_old_discrete_p2_s42` 或旧 `sigreg_p2_s42` | `wm/sigreg_loss`, `wm/loss_dyn` | `meta_dreamer_pytorch/logs/sigreg_p2_training_log.jsonl` |
| DF+SIG early | `logs/df_sig_cnn_jepa_traj/` | `sigreg-dreamer / df_sig_cnn_p2_s42` | `wm/loss_barlow`, `wm/sigreg_deter+logits_loss` | `checkpoint_step2000.pt` |
| Traj/VC 消融 | `logs/df_traj_base`, `logs/df_traj_vc` | 对应 P2 runs | `wm/loss_traj`, `wm/loss_vehicle`, `wm/loss_curvature` | `meta_dreamer_pytorch/plots/df_traj_vc_vs_base_key.png` |
| PhaseHead WM | `logs/df_ph` | 对应 `df_ph` run | `phase_accuracy`, `wm/loss_phase`, `wm/loss_barlow` | `checkpoint_step14000.pt` |
| 旧离线 BC 消融 | `logs/bc_vc_base` / `logs/bc_jepa_traj` | 对应 BC run | `bc_loss` | `meta_dreamer_pytorch/plots/bc_p3_traj_vc_vs_base.png` |
| P4 closed-loop | `eval_exid_phase4.py` 输出 | 可用表格展示 | survival, collision, avg steps, merge success | P4 结果表 |
| Online action reward | `logs/online_act_loc6_rec79_v2` | `online-dreamer-v2 / online_act_loc6_v2` | action std, episode reward, eval merge | warmup videos |
| ExpH GT guidance | `logs/expH_gt_traj_guidance` | `online-dreamer-v2 / expH_gt_traj_guidance` | lateral deviation, heading error, eval reward, merge success | `docs/thesis_presentation_assets/videos/ep460_loc6_rec79_t97_expH_gt_traj_guidance.mp4` |
| ExpJ action bonus | `logs/expJ_action_bonus` | `online-dreamer-v2 / expJ_action_bonus` | phase bonus, action std, eval merge | 待 HPC 复核 |

**讲稿要点**：

> 这一页不一定正式汇报时细讲，但可以作为备份页。老师问“这个结论从哪里来”时，可以直接定位到对应 job、WandB 曲线和视频。

---

## 13. PPT 页 13：阶段性结论

**页面标题**：目前已经完成什么，证明了什么

**已经完成**：

1. exiD 到 MetaDrive 的数据、地图、BEV、动作、奖励管线。
2. 10,179 条真实汇入轨迹清洗，其中 6,329 条用于训练。
3. KL baseline 和错误 SIGReg baseline 的失败复现。
4. 解码器无关连续正则世界模型的稳定训练。
5. PhaseHead / Traj / Vehicle / Curvature 辅助监督实验。
6. 旧离线 BC、P3 imagination、P4 closed-loop 的负结果定位。
7. GT warmup 修复、GT trajectory guidance 与真实视频回放验证。
8. 每组关键实验都有 WandB 曲线或本地曲线图可追溯。

**核心阶段结论**：

> 世界模型表征已经可用，但闭环汇入成功率尚未打开。下一阶段不应继续只优化离线 loss，而应围绕 online reward、actor 初始化、merge-success 判据和闭环 curriculum 做针对性实验。

---

## 14. PPT 页 14：下一阶段计划

**页面标题**：从“看懂汇入”到“完成汇入”

**优先级最高的实验**：

| 优先级 | 实验 | 目标 |
|---:|---|---|
| P0 | 复核 `ExpJ action_bonus` 最新 HPC 结果 | 确认 action-dependent reward 是否提升 merge success |
| P0 | 复核 `ExpH gt_traj_guidance` episode 460 日志 | 将视频行为和数值指标对应起来 |
| P0 | 固定单轨 loc6_rec79_t97 做在线调参 | 用可视化视频快速判断策略是否学会汇入方向 |
| P1 | 多轨 curriculum：低密度 loc6 -> 中密度 loc0/2 -> 高密度 loc4 | 避免一开始就被复杂交通击穿 |
| P1 | reward 对齐 merge success：`step >= merge_idx + 20` 且无碰撞 | 避免 survival 被误当成成功 |
| P2 | actor init 消融：scratch / gt_buffer / short PID imitation / online anchor 权重 | 找到稳定起点 |
| P2 | 在线评估自动产出视频 + 表格 | 汇报和论文结果统一 |

**提交前复核**：

- 本次本地尝试连接 `logina.tongji.edu.cn` 和 `hpcAmd` 均因 DNS 无法解析失败。
- 汇报前建议在校园网 / VPN 环境下复核 HPC 最新 job，尤其是 `slurm_expJ_action_bonus.sh` 的日志和 checkpoint。

---

## 15. 可直接放进 PPT 的结果表

| 类别 | 最好结果 | 是否适合作主结果 |
|---|---|---|
| 数据规模 | 10,179 条真实汇入轨迹；6,329 train / 3,850 val | 是 |
| KL baseline | KL loss 从 step100 起恒为 1.0 | 是，作为问题发现 |
| SIG-old 消融 | SIGReg loss 0.0336 -> 3.2021 | 是，作为错误作用空间证明 |
| 离线 WM | `df_ph` phase accuracy ≈ 99.4% | 是，作为当前最好离线模型 |
| 离线表征 | Barlow/SIGReg 可稳定到约 0.001 量级 | 是，作为表征稳定证据 |
| 旧离线 BC | best loss ≈ 0.0036 | 可放，但必须说明当前在线已弃用、仅作历史负结果 |
| P4 | survival 约 79.5%，collision 约 20.5%，merge 0% | 可放，作为瓶颈定位 |
| GT warmup | 修复后 418 步 | 是，作为工程修复亮点 |
| ExpH 视频 | `ep460_loc6_rec79_t97_expH_gt_traj_guidance.mp4` | 是，作为 GT trajectory guidance 阶段展示 |
| WandB 曲线 | KL / SIG-old / DF+SIG / 旧 BC / ExpH / ExpJ | 是，作为消融和训练证据 |

---

## 16. 自检：汇报中哪些话可以说，哪些话不要说

**可以说**：

- “我们已经稳定训练出解码器无关的离线世界模型。”
- “KL baseline 在该任务上出现明显后验坍塌。”
- “SIGReg 必须作用于连续隐状态，而不是离散 one-hot。”
- “历史离线 BC 低 loss 无法保证闭环汇入，当前在线已不加载 BC checkpoint。”
- “真实轨迹回放和 GT warmup 已经修复，可支撑在线训练。”
- “每个关键结论都可以回到 WandB 曲线、日志或视频素材验证。”

**暂时不要说**：

- “系统已经学会自动汇入。”
- “当前方法在闭环成功率上优于 baseline。”
- “旧 BC 或 P3 imagination 已经解决决策问题。”
- “视频展示的是最终成功策略。”

**最终汇报定位**：

> 这是一个阶段性进展汇报：重点展示数据管线、世界模型正结果、关键消融和闭环问题定位；把在线汇入成功率提升作为下一阶段明确目标。
