# 实验流水线

该目录只保留新论文主线所需的轻量协议，不接管旧训练脚本。

## 1. 数据清单

```bash
cd meta_dreamer_pytorch
python -m experiment_pipeline.manifest \
  --data-dir /data/exid_dreamer_data \
  --output outputs/dataset_manifest_v2.json
```

扫描过程不解压 `bev_images`，输出固定的 `train=loc0/2/4/5/6`、`val=loc1`、
`test=loc3` 划分及无效文件原因。

## 2. 反事实数据

使用 `generate_action_candidates()` 生成 K 条短视域动作。调用方必须让每条候选从同一
仿真状态开始。Gym/MetaDrive 环境可直接使用 `collect_gym_candidates()`；最后调用
`save_counterfactual_sample()` 保存结果。

## 3. 训练决策头

```bash
python train_decision_head.py \
  --data-dir outputs/counterfactual \
  --output outputs/decision_head.pt
```

决策头沿用现有 JEPA predictor 结构，只训练候选未来、风险、进度、价值和不确定性。
只有 checkpoint 确实包含相同 horizon 的 `jepa_predictor` 时才传 `--jepa-checkpoint`；
`df_ph` 用于提取 latent，不应伪装成 JEPA 权重。
W1 无动作消融使用相同命令并增加 `--ignore-actions`。

## 4. 自进化路由

online 脚本增加 `--episode-ledger outputs/episodes.jsonl` 后，会自动记录纯 PID、纯策略和
评测 episode；curriculum 混合控制不会写入。随后运行：

```bash
python route_experiments.py \
  --episodes outputs/episodes.jsonl \
  --output outputs/routes.json
```

信息不足时路由为 `needs_eval`；阈值只能用 loc1 调整，loc3 只做最终测试。
