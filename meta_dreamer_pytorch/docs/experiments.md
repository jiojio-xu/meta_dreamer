# 实验执行索引

> 论文级实验设计以 `docs/analysis/experiment.md` 为唯一准则。  
> 本文件只说明代码侧当前应运行什么，不再保存历史实验流水账。

## 当前研究主线

1. 数据审计和动作语义校准。
2. 少标签的动作条件隐式世界模型。
3. 真实失败监督下的风险校准。
4. 基于模型错配的选择性在线更新。

旧 BC、P3 imagination、DAPO、phase-head 主导方案只用于失败分析，脚本位于
`archive/slurm_deprecated/`，不得作为新实验入口。

## 数据字段规则

核心事实字段：

- `bev_images`
- `positions`
- `lanelet_ids`
- `lon_velocities`
- `recording_id`
- `track_id`
- `location_id`

不再写入或使用的旧辅助字段：

- `road_mask`
- `ramp_mask`
- `vehicle_heatmap`
- `ramp_phase`

`actions`、`rewards`、`dones`、`merge_frame_idx` 仅兼容旧 checkpoint。新实验必须使用
MetaDrive 实际执行的 `applied_actions` 和真实闭环事件标签，不得把旧字段称为真值。

## 数据审计

```bash
python3 aux_data/prune_npz_fields.py \
  --data-dir /share/home/u23516/data/exid_dreamer_data
```

脚本默认只读。只有审计确认后才能加 `--apply` 删除零消费者字段。

已知数据问题：

- `loc4/rec68/track1005.npz` 已损坏并移入
  `/share/home/u23516/data/exid_dreamer_data_quarantine/loc4/rec68/`。
- loc1 实际只有 1377 条主 NPZ，不是旧文档记录的 3186 条。
- 损坏轨迹重收前，训练集有效样本数为 6328。

## 最小实验顺序

### E0：动作对齐

在 20 条轨迹上比较 legacy 帧差 action 与 PID applied action。若 applied action 不能降低
一步动力学误差，先修复动态 ego 回放，不进入大规模训练。

### E1：少标签世界模型

优先比较：

- 当前 DF+Barlow+SIGReg；
- JEPA prediction + SIGReg；
- JEPA prediction + SIGReg + legacy phase/reward heads。

先用 10% 数据和 3 个 seeds 筛选。主要指标是多步潜变量预测、动作敏感性和相同预算的
闭环汇入率，不再以 phase accuracy 或单个训练 loss 排名。

### E2：风险模型 smoke test

先在 `loc6/rec79/track97` 运行 60-100 episodes，报告 AUPRC、Brier、ECE、失败前风险曲线
和动作标准差。风险模型必须优于失败基率且不能让 progress 坍缩。

### E3：多轨闭环自适应

在 8-12 条低/中/高密度轨迹上比较：

- 冻结 WM + continue proxy；
- 全量联合更新 + learned risk；
- learned risk + 反事实动作；
- learned risk + 反事实动作 + 选择性更新。

最后在 loc1 做模型选择，在 loc3 做一次最终测试。

## 算力约束

所有最小实验按单张 24 GB RTX 4090 设计：AMP、batch size 8-16、序列长度 32-50，
冻结视觉 encoder 时预缓存 feature。多卡只用于缩短完整消融时间，不是方法前提。
