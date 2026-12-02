# 作业提交说明

所有脚本都从环境变量读取站点路径。默认值适配原 HPC，但可通过 `sbatch --export` 覆盖。

## 数据阶段

```bash
sbatch --export=ALL,DATA_DIR=/share/home/u23516/data/exid_dreamer_data \
  jobs/data/slurm_build_manifest.sh

# 先每个 Location 试转 2 条
sbatch --export=ALL,PILOT_PER_LOCATION=2 \
  jobs/data/slurm_convert_npz_to_video.sh
```

## 第三章

```bash
sbatch --export=ALL,COUNTERFACTUAL_DIR=/data/counterfactual,RUN_NAME=w4_h3_seed0,SEED=0 \
  jobs/chapter3/slurm_train_decision_head.sh

# W1 无动作消融
sbatch --export=ALL,COUNTERFACTUAL_DIR=/data/counterfactual,RUN_NAME=w1_h3_seed0,SEED=0 \
  jobs/chapter3/slurm_train_decision_head.sh --ignore-actions
```

先用 seed 0 筛选；通过 Go/No-Go 后再串行补 seed 1 和 2。

## 第四章

```bash
sbatch --export=ALL,WM_CKPT=/ckpt/df_ph.pt,EXID_DATA_DIR=/data/exid/data,SELECTION_FILE=/data/selection.json \
  jobs/chapter4/slurm_collect_episode_ledger.sh --total-episodes 200

sbatch --export=ALL,EPISODES=/work/round0/episodes.jsonl \
  jobs/chapter4/slurm_route_samples.sh
```

Slurm 参数之后的额外参数会原样传给 Python。分区、GPU 型号和账户参数由提交命令或平台
配置补充，避免把某一台机器写死进仓库。

## 凭据

WandB、VLM 和其他 API 凭据必须由登录环境、`~/.netrc` 或平台 secret 注入。脚本中禁止
出现 `WANDB_API_KEY=...`、token 或密码。
