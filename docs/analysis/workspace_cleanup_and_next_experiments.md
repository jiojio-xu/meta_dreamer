# 工作区整理与下一轮实验设计

> **历史阶段文档**：其中 ExpJ/ExpK 和旧 online 脚本已移入 `meta_dreamer_pytorch/archive/`。
> 当前入口以 `experiment.md`、`thesis_figure_table_plan.md` 和代码 README 为准。

整理日期：2026-06-28

## 当前主线

当前研究主线已经不是“继续训练离线 BC”。根据 `experiment_results.md`、
`online_reward_redesign.md` 和当前分支上的代码，主线应当收敛到下面几件事：

1. 离线世界模型表征已经足够稳定，可以作为控制实验的底座。当前主用
   checkpoint 是 `df_ph/checkpoint_step14000.pt`。
2. 历史 BC、P3 imagination、DAPO 都没有解决闭环汇入。它们最好的结果大约是
   79% survival，但真实 merge success 仍为 0%。
3. 在线训练才是当前有意义的方向。主线是 action-dependent imagination reward
   加上 `gt_buffer` actor 初始化。
4. 最新本地代码在这条线上继续加入了基于 RSSM feature 的在线 crash detector，
   对应脚本是 `slurm_expK_crash_detector.sh`。

## 本次整理内容

已经把根目录下的历史产物移走，避免继续污染项目根目录：

- `ppo_training_*` 和 `quick_ppo_model_*` -> `archive/legacy_root_artifacts/ppo_2025/`
- 教学 / demo / 临时脚本 -> `archive/legacy_root_artifacts/demo_scripts/`
- 带尾随空格的异常重复 trainer 文件、旧 `on-ramp-map.py` 原型 ->
  `archive/legacy_root_artifacts/prototypes/`
- NAVSIM merge mining 脚本和产物 -> `docs/analysis/navsim_merge_mining/`
- 旧 standalone HTML 汇报页 -> `outputs/legacy_presentations/`
- 废弃 online/debug Slurm 入口 -> `meta_dreamer_pytorch/archive/slurm_deprecated/`

直接删除的内容：

- `.DS_Store`
- 指向本机旧路径的失效 `dataset` 软链

## 为什么前面的实验效果不好

### 1. 离线表征已经不是主要瓶颈

最好的 P2 模型（`df_ph`、`df_traj_vc`、DF+SIG 系列）已经获得稳定的 Barlow /
SIGReg loss，并且 phase head 精度很高。但 P3 / P4 变体仍然表现出同一类闭环行为：
episode 很短、没有真正 merge、或者发生碰撞。

这说明瓶颈已经从“latent 是否稳定”转移到了“闭环控制和 reward credit assignment”。

### 2. BC 离线 MSE 很低，但闭环分布偏移严重

`bc_vc_base` 的离线 action loss 很低，但闭环 rollout 仍然约 30 步结束，merge
success 为 0%。最可能的失败模式是 compounding error：actor 一旦离开示范轨迹分布，
单步 BC 没有纠偏机制，也没有安全探索能力。

### 3. 早期 imagination reward 对动作不敏感

ExpJ 之前，imagination reward 主要由 phase 或 reward head 给出。对同一个 latent
feature，不同动作得到的即时 reward 差异很小，advantage diversity 不够，actor 容易坍缩到：

- 全 0 动作
- throttle 饱和
- steering 饱和

ExpJ 的 action-dependent phase bonus 是对这个问题的直接修复。

### 4. Continue head 不是可靠的 crash proxy

continue head 训练自 episode termination 标签，但它不一定是校准良好的近碰撞分类器。
`relu(0.3 - continue)` 可能漏掉即将碰撞的状态，也可能惩罚正常终止模式。

ExpK 的思路是合理的：从真实失败 episode 的 RSSM feature 中在线训练一个专门的 crash
detector，用它替代或校准 continue-head crash penalty。

### 5. 当前实验过于单轨化

最近很多脚本集中在 `loc6_rec79_t97`。这对 debugging 很有价值，但也容易把 reward
shaping 过拟合到单一几何。下一步应当让单轨实验只承担 smoke test 角色，然后尽快进入小规模多轨 curriculum。

## 下一轮实验建议

### ExpK0：Crash Detector Smoke Test

目标：在消耗完整 A800-day 之前，先确认新 crash detector 能学到非平凡信号。

提交方式：

```bash
cd /share/home/u23516/code/meta_dreamer-main/pytorch
sbatch slurm_expK_crash_detector.sh
```

建议先把脚本改成 60-100 episodes，并额外记录：

- crash detector 正 / 负样本数量
- detector loss 和 accuracy
- normal frame 与 crash 前最后 20 帧的 detector score 均值
- actor action std 和 `imag_reward_std`

成功标准：

- detector 能 ready
- 不坍缩成全 positive 或全 negative
- actor std 不低于最小探索下限

### ExpK1：Crash Detector vs ExpJ 消融

目标：隔离 crash detector 是否真的比 action bonus + continue-head proxy 更好。

同一个 seed、同一条单轨比较：

- ExpJ：action bonus + continue-head crash proxy
- ExpK：action bonus + learned crash detector

核心指标：

- `step >= merge_idx + 20` 且无碰撞的 merge success
- crash / out-of-road rate
- 平均 episode length
- 分 phase 的 action 分布
- episode 0、25、50、100 的视频

如果 ExpK 降低 crash 但明显降低 progress，说明 detector 过于保守。此时应把 detector
score 作为校准后的 soft penalty，而不是直接替换 crash penalty。

### ExpL：小规模多轨 Curriculum

目标：避免单轨过拟合，同时保持调试难度可控。

建议使用 8-12 条轨迹：

- loc6 低密度轨迹
- loc0 / loc2 中等密度轨迹
- 至少保留两条 loc1 / loc3 的验证式几何做 held-out eval

训练设置：

- 继续使用 `df_ph` WM
- 继续使用 `--actor-init gt_buffer`
- 使用 ExpJ action bonus
- 只有当 ExpK1 视频确实改善时，才加入 ExpK crash detector
- 冻结 phase head
- online 训练 WM reward / continue，但早期 AC 不依赖 reward head

评估方式：

- same-track eval：每 25 episodes
- held-out track eval：每 100 episodes
- 分开报告 true merge、collision、env_done、post-merge survival

### ExpM：带方向的汇入引导

目标：把 phase-1 的 `abs(steer)` bonus 改成带方向的 lateral objective。

当前 phase-1 奖励任意方向的 steering magnitude，可能鼓励 zigzag。可以利用 GT centerline
或 merge-side direction 构造：

```text
signed_steer_bonus = k * steer * merge_direction
lateral_error_bonus = -alpha * abs(current_lateral_error_to_gt)
```

这样可以区分“朝汇入方向打方向”和“随便大幅打方向”。

## 当前应视为主线的文件

- `meta_dreamer_pytorch/train_online_dreamer_v2.py`
- `meta_dreamer_pytorch/envs/world_model_policy.py`
- `meta_dreamer_pytorch/training/trainer.py`
- `meta_dreamer_pytorch/models/crash_detector.py`
- `meta_dreamer_pytorch/slurm_expJ_action_bonus.sh`
- `meta_dreamer_pytorch/slurm_expK_crash_detector.sh`
- `meta_dreamer_pytorch/slurm_online_action_reward_single.sh`
- `meta_dreamer_pytorch/slurm_online_action_reward.sh`

`meta_dreamer_pytorch/archive/slurm_deprecated/` 下的内容只保留为历史参考，不再作为新实验入口。
