# Online DreamerV3: Phase-Guided Action Reward Redesign

> **历史失败分析**：本文件记录旧 reward patch 设计，不是当前论文主线。相关作业已归档，
> 新实验使用仿真可验证候选后果和可学习性路由，见 `experiment.md`。

**Date:** 2026-05-21 (rev. 2026-05-20)
**Status:** Implemented in `train_online_dreamer_v2.py` (2026-05-20); HPC job `slurm_online_action_reward.sh`

## 1. Problem: Actor Collapse During Online RL

### 1.1 Observed Behavior

All 3 online training runs (A800 pretrained, A800 from-scratch, L40) show the same actor collapse pattern after ~10-20 RL episodes:

| Episode | Actor Output | Episode Outcome |
|---------|-------------|-----------------|
| early | `act=[+0.00±0.80]` exploring | crash/out_of_road |
| mid | `act=[+1.00±0.00]` saturated | crash at ~124 steps |
| mid | `act=[+0.00±0.00]` zeros | timeout 499 steps |
| late | alternating between ±1.0 and 0.0 | no merge success |

### 1.2 Root Cause Analysis

The imagination reward used for actor training is **action-independent at each latent step**:

```python
# train_online_dreamer_v2.py line 1232-1240 (current)
r = wm.reward_head(feature).squeeze()       # offline-pretrained, predicts ≈constant early online
if wm.phase_head is not None:
    r_phase = (-0.3 * phase_probs[:, 0]     # same for all actions at this feature
               + 0.5 * phase_probs[:, 1]
               + 1.0 * phase_probs[:, 2])
    r = r + 0.5 * r_phase
```

**Per phase, every action gets the same immediate scalar** (given the same `feature`):
- Phase 0: throttle +1 and throttle -1 → same `r_phase` → no preference in that step
- Phase 1 / 2: same issue

Policy gradient is `E[adv · ∇ log π(a|s)]`. If `adv` barely changes with `a` at the same state, updates are noise → collapse to 0 or ±1.

**Note on gradients:** Imagination rewards are computed under `torch.no_grad()`. Action bonus does **not** backprop through `∂r/∂a`. It helps via **REINFORCE**: different sampled actions get different per-step `r_t`, hence different returns / advantage **as constants** in the loss. Multi-step credit still comes from RSSM `imagine` changing future `feature` → `phase_probs` / `continue`.

### 1.3 Offline vs Online Gap

| Component | Offline | Online |
|-----------|---------|--------|
| WM `reward_head` target | npz speed heuristic | `compute_merge_reward()` (TTC, gap, phase) |
| AC imagination (trainer.py) | phase + crash only | **current:** `reward_head` + 0.5×phase |
| Env interaction | none | MetaDrive + surrounding traffic |

We already train WM **online-only** (`train_wm_online`) to avoid mixing reward distributions. Actor imagination must **not** rely on offline `reward_head` until it has recalibrated on enough online buffer data (often too late; actor collapses first).

### 1.4 Why Vanilla DreamerV3 Avoids This

Original DreamerV3 trains `reward_head` on the **same** online reward from step 0. Different imagined actions → different states → different `reward_head(feature)` → different returns.

Our case:
1. `reward_head` starts on offline speed heuristic (not phase-aware).
2. Online WM slowly retargets it to `compute_merge_reward`, but actor trains from episode ~1.
3. Early `reward_head` ≈ constant → actor collapse before adaptation.

## 2. Proposed Fix: Action-Dependent Phase Bonus (v2)

### 2.1 Design Principle

1. **Imagination (AC):** `r_base` (phase progress) + **small action shaping** + crash penalty. **No `reward_head`.**
2. **Env + WM:** unchanged — buffer stores `compute_merge_reward`; WM still trains `reward_head` for dynamics / metrics.
3. **Align with offline AC:** same structure as `training/trainer.py` phase imagination + crash, plus action bonus for online collapse.

**Magnitudes:** shaping ~0.05–0.25/step; `r_base` ∈ [-0.3, 1.0]; crash -10.

**Limitation (explicit):** Shaping is a **heuristic**, not TTC/gap-aware. It stops collapse; **merge success** must be judged via eval env reward and videos, not `imag_reward_mean` alone.

### 2.2 Per-Phase Action Bonus (revised)

#### Phase 0 (匝道): Accelerate, avoid saturation

Observed failure: `0.3 * max(throttle,0)` alone encourages `throttle → +1.0` always.

```python
steer = action[:, 0]   # [-1, 1]
throttle = action[:, 1]

# Positive throttle, capped to reduce +1.0 saturation
speed_bonus = 0.2 * throttle.clamp(0, 0.7)          # max +0.14 at throttle=0.7
steer_penalty = -0.1 * steer.abs().clamp(max=0.5)   # cap steer penalty magnitude
phase_0_bonus = speed_bonus + steer_penalty           # ~[-0.05, +0.14]
```

#### Phase 1 (汇入区): Steer for merge, keep speed, no braking

**Removed:** `-0.2 * abs(throttle)` — conflicts with maintaining speed during merge.

```python
# Reward moderate steering (not huge zigzag)
lane_change_bonus = 0.12 * steer.abs().clamp(max=0.6)   # max +0.072
# Only penalize braking (throttle < 0), not acceleration
brake_penalty = -0.2 * (-throttle).clamp(min=0)          # max -0.2
phase_1_bonus = lane_change_bonus + brake_penalty         # ~[-0.2, +0.072]
```

Optional later: signed steer toward merge side if latent encodes lateral offset.

#### Phase 2 (主路): Smooth cruise

```python
steer_smooth = -0.05 * steer.abs()
throttle_dev = -0.05 * (throttle - 0.3).abs()   # prefer ~0.3 for speed hold
phase_2_bonus = steer_smooth + throttle_dev        # ~[-0.10, 0]
```

### 2.3 Full Imagination Reward

```python
c_raw = wm.continue_head(feature).squeeze()
c = torch.sigmoid(c_raw) * contdisc_factor

phase_logits = wm.phase_head(feature)
phase_probs = torch.softmax(phase_logits, dim=-1)  # (B, 3), frozen head

r_base = (-0.3 * phase_probs[:, 0]
          + 0.5 * phase_probs[:, 1]
          + 1.0 * phase_probs[:, 2])

steer, throttle = action[:, 0], action[:, 1]
p0_bonus = 0.2 * throttle.clamp(0, 0.7) - 0.1 * steer.abs().clamp(max=0.5)
p1_bonus = 0.12 * steer.abs().clamp(max=0.6) - 0.2 * (-throttle).clamp(min=0)
p2_bonus = -0.05 * steer.abs() - 0.05 * (throttle - 0.3).abs()

action_bonus = (phase_probs[:, 0] * p0_bonus
                + phase_probs[:, 1] * p1_bonus
                + phase_probs[:, 2] * p2_bonus)

crash_penalty = F.relu(0.3 - c) * (1.0 - phase_probs[:, 2])
r = r_base + action_bonus - 10.0 * crash_penalty
```

Still computed inside `torch.no_grad()` together with `c`; `action` is the sampled actor output for this imagination step.

### 2.4 Why This Should Help

1. **Per-step adv diversity:** same `feature`, different `a` → different `action_bonus` → different `rets` / `adv` (REINFORCE).
2. **Phase routing:** frozen `phase_head` ~99% → correct shaping most of the time.
3. **No offline reward_head** in AC path → no constant offline prior.
4. **Anti-saturation:** Phase 0 cap reduces `+1.0±0.00` mode; Phase 1 no longer punishes all throttle.
5. **Safety:** crash -10 unchanged; `continue_head` still gates pre-merge crashes.

### 2.5 Dual-Reward Structure (intentional)

```
Env step     → compute_merge_reward()  → buffer → WM trains reward_head + RSSM
Imagination  → r_base + action_bonus - crash   → actor + critic (Dreamer AC)
```

Critic fits imagination returns, not env reward directly. Acceptable as **short-term** fix; medium-term consider online-only small reward head on `feature` once buffer > N episodes.

## 3. Implementation

### 3.1 File: `meta_dreamer_pytorch/train_online_dreamer_v2.py`

Function `train_ac_dreamer()`, imagination loop (~1231–1244).

**Replace** old block with Section 2.3. **Move** `action, lp = sel_actor(...)` so `action` is available before reward (already is).

**Also:** remove `advnorm` (~1306) — match DreamerV3 `advnorm: none`:

```python
adv = rets - sv.detach()
# adv_normed = advnorm(adv, update=True)  # REMOVE
a_loss = -(weight.detach() * imag_log_probs * adv.detach()).mean()  # use adv, not adv_normed
```

### 3.2 Logging (add to AC metrics)

```python
"p0_bonus_mean": ..., "p1_bonus_mean": ..., "p2_bonus_mean": ...,
"act_steer_std": ..., "act_throttle_std": ...,
"imag_reward_std": imag_rewards.std().item(),
```

### 3.3 No Changes

- `models/world_model.py` — WM loss unchanged
- `compute_merge_reward()` — env reward unchanged
- `config.py` — weights inline unless we add `--imag-action-bonus-scale` later

## 4. Verification

### 4.1 Success Criteria

| Metric | Before | Target |
|--------|--------|--------|
| Actor std | → 0 by ~10 ep | stay ≥ 0.1 (minstd) |
| throttle in phase 0 | often +1.0±0.00 | mostly (0.3, 0.8) spread |
| phase 1 steer | 0 or random | abs(steer) moderate, not always max |
| Eval merge / arrive | 0% | any improvement on loc 1/3 eval |
| `imag_reward_std` | ~0 | > 0.05 |

**Do not** treat high `imag_reward_mean` alone as success.

### 4.2 Smoke Test (local or HPC short job)

Single track: `loc6_rec79_t97` (or loc0 from selection json), `--total-episodes 30`, `--eval-interval 10`.

### 4.3 Fallback

| Symptom | Action |
|---------|--------|
| Still throttle → 1.0 | halve phase 0 `speed_bonus` (0.2→0.1) or lower clamp 0.7→0.5 |
| Zigzag / high steer crash | halve phase 1 `lane_change_bonus` |
| Actor still flat | raise phase 1 steer bonus slightly; check `adv` not zeroed by `weight` |
| Shaping dominates safety | increase crash weight 10→15 |

## 5. HPC Submission (hpcAmd)

### 5.1 Paths

| | Local (Mac) | HPC |
|--|-------------|-----|
| Code | `~/metadrive/meta_dreamer_pytorch/` | `/share/home/u23516/code/meta_dreamer-main/pytorch/` |
| Logs | `meta_dreamer_pytorch/logs/` | `.../pytorch/logs/` |
| Conda | — | `conda activate metadrive` |

SSH: `ssh hpcAmd` (user `u23516`). See `docs/analysis/hpc_environment.md`.

### 5.2 Workflow

**Step 1 — Sync code to HPC** (from local Mac, after implementing §3):

```bash
rsync -avz --exclude 'logs/' --exclude '__pycache__/' --exclude '*.pt' \
  /Users/jiojio/metadrive/meta_dreamer_pytorch/ \
  hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/
```

Or sync only changed files:

```bash
rsync -avz /Users/jiojio/metadrive/meta_dreamer_pytorch/train_online_dreamer_v2.py \
  hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/
rsync -avz /Users/jiojio/metadrive/meta_dreamer_pytorch/slurm_online_action_reward.sh \
  hpcAmd:/share/home/u23516/code/meta_dreamer-main/pytorch/
```

**Step 2 — SSH and submit**

```bash
ssh hpcAmd
cd /share/home/u23516/code/meta_dreamer-main/pytorch
sbatch slurm_online_action_reward.sh
```

**Step 3 — Monitor**

```bash
squeue -u u23516
tail -f logs/online_act_rwd_<JOBID>.out
# stderr
tail -f logs/online_act_rwd_<JOBID>.err
```

**Step 4 — WandB** (HPC has no internet)

Jobs use `WANDB_MODE=offline`. After job runs, on **local Mac**:

```bash
cd /Users/jiojio/metadrive/meta_dreamer_pytorch
bash sync_wandb.sh   # pulls offline runs from HPC and uploads
```

### 5.3 Experiment Script

`meta_dreamer_pytorch/slurm_online_action_reward.sh`:

- Partition: **A800**, 2 days, 1×A800, 64G
- WM: `logs/df_ph/checkpoint_step14000.pt` (phase_head)
- AC init: `logs/bc_vc_base/checkpoint_bc_best.pt`
- Out: `logs/online_act_rwd/`
- WandB run: `online_action_reward_v2`
- Requires **code change in §3** before submit; otherwise job runs old reward.

### 5.4 Cancel / resubmit

```bash
scancel <JOB_ID>
sbatch slurm_online_action_reward.sh
```

## 6. Appendix: Reward Flow

```
Online episode:
  env.step → compute_merge_reward() → buffer
  train_wm_online() → WM + reward_head on buffer rewards

Imagination (AC):
  feature = WM.get_feature(state)
  action, log_prob = actor(feature)
  r = r_base + action_bonus(action) - crash_penalty   # no reward_head
  state = RSSM.imagine(action, state)
  → lambda returns → adv = rets - slow_value → policy loss (no advnorm)
```

---

## 7. GT 视频与 PID 控制（确认）

GT 参考 mp4 **不是**反推 action 回放，流程为：

1. 从 exiD `tracks.csv` 读取速度 → `gt_speeds`（m/s）
2. `setup_wm_policy(..., gt_speeds=...)` → `WorldModelPolicy` 进入 PID 模式
3. 每步：`throttle = PID(gt_speed[t] - v_ego)`，`steer = f(车道横向, 航向误差)`
4. `env.step` 后 `capture_bev` 入 `frames`，episode 结束写 `gt_{name}.mp4`

训练视频 `ep010_...` 等为 **actor 控制**（每 `--video-every N` 个完成 episode）。

**路径（HPC 单轨）**: `logs/online_act_loc6_rec79/videos/`

**代码（2026-05-20）**: 已删除 `compute_gt_actions`；buffer 只存实际执行 action。

---

**Video:** `--video-every 10` → `ep010`, `ep020`, …；`--save-gt-video` → `gt_{name}.mp4`

**Jobs:** 多轨 `slurm_online_action_reward.sh`；单轨 `slurm_online_action_reward_single.sh` → `logs/online_act_loc6_rec79/`
