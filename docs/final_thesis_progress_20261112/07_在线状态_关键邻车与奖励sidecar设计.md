# 在线状态、关键邻车与安全/奖励 Sidecar 设计

> 目的：为 MetaDrive 闭环、候选动作真值与自进化路由提供与最终地图语义标签一致的状态和监督；不把旧 NPZ 的 `actions/rewards/dones` 误作在线真值。

## 1. 数据使用边界

最终实验清单为 `outputs/data_audit/final_onramp_experiment_manifest_v1.json`：训练 loc0/2/4/5/6 有 5,339 条验证完成轨迹，验证 loc1 有 586 条，测试 loc3 有 659 条。另有训练 146 条、测试 1 条主路进入观测截断轨迹，只能提供无终点监督的前缀动态；208 条严格待复核轨迹隔离。

现有全量阶段判定 NPZ 使用 `--no-context` 提取，周边车数组为空。因此关键邻车、间隙和 TTC 必须从原始 exiD CSV 按上述 manifest 重新提取，不能通过插值或伪造补全。

## 2. 观测 sidecar（每帧）

将输出与原轨迹帧一一对齐的轻量 `.npz`/Parquet sidecar，而不复制 RGB/BEV。建议字段：

| 字段组 | 核心字段 | 作用 |
|---|---|---|
| ego state | `v_long, v_lat, a_long, a_lat, heading, length, width` | 低维动力学状态 |
| map-relative state | `phase, lane_id, s_to_drop, s_since_entry, lateral_offset` | 对齐汇入过程而非全局坐标 |
| action contract | `reference_action, applied_action, action_valid, tracking_error` | 只在 MetaDrive 回放后填写 |
| neighbour state | 当前车道前车、目标主路前车、目标主路后车的相对纵横向距离/相对速度/候选掩码 | 描述间隙选择，而不丢失相邻车道车辆 |
| safety | `ttc_front, ttc_rear, min_ttc, headway_front, headway_rear` 及横向冲突掩码 | 风险头和安全评估的几何输入 |
| labels | `phase, completion_frame, censored, review_status` | 训练掩码与终局解释 |

关键邻车不按欧氏距离简单选取。首先将 ego 和其他车辆投影到目标汇入走廊/接收主路的纵向坐标 \(s\)，在有效冲突区内选择：当前车道最近前车、目标主路最近前车和目标主路最近后车。每类车均输出 mask；不存在时填零并置 mask=0，避免将“没有车”误认为“零距离车辆”。

对于有效前车和后车，使用相对闭合速度计算 TTC：

\[
\mathrm{TTC}_{front}=\frac{g_f}{\max(v_e-v_f,\epsilon)},\quad
\mathrm{TTC}_{rear}=\frac{g_r}{\max(v_r-v_e,\epsilon)},
\]

只在分母为正时有效；否则记为 \(+\infty\) 并以 mask 区分。还必须满足车辆包络在横向上可能重叠，才将候选邻车激活为 TTC 冲突对：

\[
|d_{lat}| \leq \frac{w_e+w_j}{2}+0.5\ \mathrm{m}.
\]

因此“目标主路前/后车”仍会保留给间隙接受状态，即使其 `ttc_valid=0`；不会把平行车道、横向相距很远的车误报为即将碰撞。最终 `min_ttc` 只取同时满足同向、正在闭合、横向冲突的对。离线几何 TTC 用于诊断和 reward shaping；碰撞、越界和实际终止仍以 MetaDrive 回放为准。

当前服务器产物为 `key_neighbor_sidecar_v2_lateral_gated`：105 条流量平衡小集、50,273 帧。审计后低于 1.5 s 的样本从旧版的 54 条降为 1 条；保留的 `loc3_rec57_track499` 是实际横向包络重叠且后车逼近的困难交互，不应再通过放宽规则消除。旧 `v1` 仅保留作错误对照，不进入训练或 reward 标注。

## 3. Reward：标注原则，而非启发式真值替代

奖励不应从旧 `rewards` 列直接继承，也不应仅因跨越 lane drop 就给成功。在线环境每一步返回环境奖励并记录真实碰撞/越界；sidecar 同时定义可审计的 shaping 分量：

\[
r_t = w_p\Delta s_t - w_\tau\phi(\mathrm{TTC}_{min,t}) - w_c a_t^2
      - w_j\|a_t-a_{t-1}\|_2^2 - w_{time}
      + r_{terminal}.
\]

- \(\Delta s_t\)：沿固定汇入走廊/目标主路的正向进度，须裁剪以避免地图跳变；
- \(\phi(\mathrm{TTC})=\max(0,(T_{safe}-\mathrm{TTC})/T_{safe})^2\)：仅在有效、正在闭合的冲突对上施加风险代价；
- `collision`、`out_of_road`：大额真实终止惩罚；
- `verified completion`：仅在阶段标签已验证的主路稳定进入帧，或 MetaDrive 回放满足同一条件时给一次性成功奖励；
- `timeout`：小于成功奖励的失败终止；
- 观测截断、严格待复核轨迹：没有终局成功/失败奖励，不训练 success/reward terminal head。

首轮建议把权重固定为可解释的基线：`w_p=1.0, w_tau=2.0, T_safe=3.0 s, w_c=0.05, w_j=0.05, w_time=0.01, r_success=5.0, r_collision=r_out=-10.0, r_timeout=-2.0`。它们不是论文结论，需在验证集用安全优先的消融调整；主结果同时报告未塑形的成功/碰撞/TTC 指标，以防 reward hacking。

## 4. 实施顺序

1. 从最终 manifest 在服务器原始 CSV 重提取所有帧的周边车辆；
2. 计算相对状态、关键邻车、横向冲突掩码、TTC 与几何 reward 分量，输出 sidecar；
3. 抽样可视化每 loc 的 ego—关键邻车关系与 TTC 曲线，人工检查；
4. 在 MetaDrive 进行少量**真实闭环** PID 回放，记录真实 applied action、tracking error、碰撞/越界和环境 reward，校验 sidecar 语义；单纯 `ReplayEgoCarPolicy` 只用于地图、初始位置与渲染核验，不能报告为 PID 结果；
5. 冻结 data hash，先运行小型动作条件 decision-head/低维世界模型基线，再决定是否微调完整视觉世界模型。

### PID 结果的使用边界

第一轮固定速度 PID 的历史输出位于 `outputs/data_audit/pid_outcome_sidecar_v1.json`：103 条通过、2 条纵向滞后导致的追尾、0 条真正越界。它用于定位问题，但不是当前控制标签版本。

当前冻结候选为 `outputs/data_audit/pid_outcome_sidecar_v2_progress015.json`：在相同的 105 条流量平衡小集上，保持前视距离 8 m 与速度 PID \(`Kp=0.45, Ki=0.10, Kd=0.05`\)，增加有界的路径进度速度修正 \(\Delta v=\mathrm{clip}(0.15e_s,-2,2)\) m/s。其完整结果为 **105/105** `pid_diagnostic_pass`、**0** 碰撞、**0** 真正越界、**105/105** 跑过参考稳定进入帧，平均/平均 P95 时间对齐位置误差为 **0.626/1.233 m**。该修正只补偿物理回放相对参考时钟的纵向相位差；它不是学习策略，也不包含碰撞预测或间隙接受逻辑。

因此每条样本有三个彼此独立的使用掩码：

- `eligible_for_offline_human_trajectory_learning`：全部保留；
- `eligible_for_pid_applied_action_imitation`：仅保留 PID 诊断通过样本；
- `eligible_for_risk_or_collision_learning`：保留 PID 碰撞案例，作为风险/corner-case 数据。

这样不会把 PID 控制误差误写成“人类汇入失败”，也不会因过滤掉困难案例而让安全头只看到容易样本。v2 的 `applied_action` 可作为小集上真实闭环的候选动作监督；旧 v1 的两条碰撞仍保留在风险/corner-case 回归集中，不能因 v2 修复而被删除。

## 5. 10 GB RTX 3080 的训练边界

RTX 3080（10,240 MiB）适合低维风险/进度/决策头和短序列视觉微调；不适合沿用旧配置的 `batch=16, sequence=50`、300×300 RGB、带全分辨率重建的大视觉 Dreamer。实测当前 `metadrive-cuda` 环境、300×300 CNN frontend 与像素重建目标：`batch=2, sequence=16` 单次前反向峰值约 **6.7 GiB**；`batch=2, sequence=24` 在反向阶段 OOM（还需约 2.06 GiB）。

现已将输入链路改为可配置的方形 BEV：数据集先从原始 400×300 裁剪并 resize，再送入 CNN frontend；此前 CNN 模式跳过 resize，因而实际被隐式固定为 300×300。首轮紧凑配置固定为 **160×160、batch=4、sequence=32**，真实前反向峰值约 **7.0 GiB**；等价的 **160×160、batch=8、sequence=16** 同样约 7.0 GiB。前者保留更长时间上下文，作为视觉世界模型默认。每次改变模型/分辨率都重新实测。

可复现实测脚本为 `meta_dreamer_pytorch/scripts/diagnostics/probe_world_model_vram.py`，不会读取数据或改动 checkpoint。首轮应优先使用已验证 checkpoint 做冻结编码器/短程微调，并在正式训练前运行该脚本；服务器 `metadrive-cuda` 环境现已具备可用 CUDA PyTorch。
