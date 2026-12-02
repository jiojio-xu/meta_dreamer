# 硕士论文分阶段图表交付计划

> 版本：2026-08-23
> 论文主线：决策对齐世界模型 + 可学习性路由自进化
> 实验编号与状态以 `experiment.md` 为准

## 一、总原则

### 1.1 优先级

| 等级 | 含义 | 使用位置 |
|------|------|----------|
| A | 核心证据，缺失则对应论点不能成立 | 正文章节主图/主表 |
| B | 增强解释力和完整性 | 正文次图、分析小节 |
| C | 复现、补充或失败分析 | 附录、答辩备用 |

### 1.2 统一规范

- 所有主结果由 `metrics.json`、`episodes.jsonl` 或 `predictions.npz` 生成，不从终端手抄；
- 主表使用 3 seeds，报告均值、标准差和 95% bootstrap CI；
- 闭环 outcome 固定为互斥的 success、collision、out-of-road、timeout；
- loc1 用于阈值和模型选择，loc3 只出最终测试图表；
- 同一指标跨章节保持颜色一致：success 绿色、collision 红色、out-of-road 橙色、timeout 灰色；
- 图中必须标明样本数、seed、Location 和 horizon；
- 正文图优先 PDF/SVG，案例图和 BEV 使用 300 dpi PNG；
- 每张图保留生成脚本、输入文件和命令，最终登记到 `docs/thesis_figures/manifest.json`。

### 1.3 建议规模

| 章节 | A 级图 | B/C 级图 | A 级表 | B/C 级表 |
|------|-------:|---------:|-------:|---------:|
| 第2章 数据与平台 | 5 | 4 | 4 | 2 |
| 第3章 决策对齐世界模型 | 8 | 4 | 6 | 2 |
| 第4章 自进化 | 9 | 4 | 7 | 2 |
| 第5章 综合分析 | 3 | 1 | 2 | 1 |
| 合计候选池 | 25 | 13 | 19 | 7 |

正文不必放完全部候选。答辩前按篇幅保留 A 级图表，B/C 级用于补充解释或附录。

## 二、第2章：数据、场景与实验平台

本章任务不是介绍软件，而是证明后续实验的输入、控制语义和成功判据可信。

### 2.1 图

| 编号 | 级别 | 图名与形式 | 主要内容 | 数据/入口 | 生成时点 |
|------|------|------------|----------|-----------|----------|
| 图2-1 | A | 高速匝道汇入任务定义图 | 原始轨迹、BEV、匝道、主路、候选动作和目标区域同屏 | 代表轨迹 + 地图 | E0 |
| 图2-2 | A | 七个 Location 地图小多图 | 每个 Location 标出 on-ramp、主路、merge endpoint 和 train/val/test | `scripts/figures/visualize_merge_endpoints.py` | E0 |
| 图2-3 | A | 数据处理与验证流水线 | 原始 exiD → 地图 → NPZ/视频 → control_v2 → counterfactual → manifest | draw.io 方法图 | E0 |
| 图2-4 | A | 数据划分与样本数量 | train/loc1/loc3 堆叠条形图，标明 6328/1377/664 | manifest | E0 |
| 图2-5 | A | PID 控制链路校准图 | 目标/实际速度、横向误差、steer/throttle、merge 时刻四联图 | `scripts/diagnostics/analyze_gt_track_pid.py` | E0 |
| 图2-6 | B | 轨迹长度与交通密度分布 | 各 Location 的 violin + ECDF，标出选中轨迹 | `scripts/figures/plot_trajectory_stats.py` | E0 |
| 图2-7 | B | 代表轨迹时空图 | ego 与邻车纵向位置、速度、可用 gap 随时间变化 | control_v2 | E0 |
| 图2-8 | B | 终止事件判据示意 | true merge、collision、out-of-road、timeout 的 BEV 案例四宫格 | 固定评测样例 | E0 |
| 图2-9 | C | 存储方案比较 | 原 NPZ、裁剪 NPZ、H.264 的容量/PSNR/解码速度三轴点图 | 视频审计结果 | E0 |

### 2.2 表

| 编号 | 级别 | 表名 | 必需列 | 数据来源 |
|------|------|------|--------|----------|
| 表2-1 | A | exiD 数据划分 | Location、用途、轨迹数、帧数、时长、是否用于调参 | manifest |
| 表2-2 | A | 数据字段与动作语义 | 字段、shape、dtype、单位、生成方式、消费者 | NPZ/control_v2 schema |
| 表2-3 | A | 专家控制上限 | Location、轨迹数、true merge、collision、驶离、平均跟踪误差 | PID ledger |
| 表2-4 | A | 评测指标与成功判据 | 指标、公式、统计单位、方向、使用章节 | metrics 协议 |
| 表2-5 | B | 数据质量审计 | 损坏、缺字段、NaN、动作越界、地图失败、处理方式 | manifest errors |
| 表2-6 | C | 软硬件与复现环境 | CPU、GPU、内存、CUDA、PyTorch、MetaDrive、SUMO、seed | 环境快照 |

### 2.3 本章最小交付

- 图2-2、图2-4、图2-5；
- 表2-1、表2-2、表2-3；
- 只有表2-3 的 PID true merge 达到门槛，才能进入第三章训练。

## 三、第3章：决策对齐的动作可控短视域世界模型

本章证据链必须从“预测更准”走到“候选排序更准”再走到“闭环选择更安全”。

### 3.1 方法与数据图

| 编号 | 级别 | 图名与形式 | 主要内容 | 数据/入口 | 生成时点 |
|------|------|------------|----------|-----------|----------|
| 图3-1 | A | 第三章方法总览 | encoder/RSSM、K 候选、future latent、risk/progress/value/uncertainty、动作选择 | `decision_head.py` + draw.io | E2 前 |
| 图3-2 | A | 同状态反事实分支示意 | 同一 BEV 下 5-9 条动作序列及真实后果，突出 safe/risky hard negative | counterfactual NPZ | E1 |
| 图3-3 | B | 反事实数据覆盖 | steer-throttle 候选网格、状态密度和 outcome 分布 | counterfactual manifest | E1 |
| 图3-4 | C | latent 空间可视化 | UMAP/t-SNE 按动作和真实 outcome 着色，仅作解释，不作主证据 | sampled latent | E2 |

### 3.2 训练、预测与校准图

| 编号 | 级别 | 图名与形式 | 主要内容 | 核心比较 | 生成时点 |
|------|------|------------|----------|----------|----------|
| 图3-5 | B | 训练稳定性四联图 | total、latent、risk、ranking loss，显示 3 seeds 阴影 | W1/W3/W4/W5 | E2 |
| 图3-6 | A | 多 horizon latent 误差 | H=1/3/5 的 normalized MSE 与 cosine，折线或分组点图 | W1-W5 | E2 |
| 图3-7 | A | 候选排序能力 | top-1 与 safe-over-risky accuracy，带 bootstrap CI | W1-W5 | E2 |
| 图3-8 | A | 风险识别曲线 | ROC 与 PR 双图，明确正类比例 | W3/W4/W5 | E2 |
| 图3-9 | A | 风险可靠性图 | reliability diagram + 预测概率直方图 + ECE/Brier | W4/W5 | E2 |
| 图3-10 | A | 不确定性有效性 | uncertainty 与真实 latent error 散点/分箱曲线，标出门控阈值 | W5 | E2 |

### 3.3 闭环与案例图

| 编号 | 级别 | 图名与形式 | 主要内容 | 核心比较 | 生成时点 |
|------|------|------------|----------|----------|----------|
| 图3-11 | A | 闭环 outcome 组成 | success/collision/out-of-road/timeout 100% 堆叠条形图 | W0/W3/W4/W5 | E2 |
| 图3-12 | A | 安全-效率权衡 | true merge 对 collision 的散点，点大小表示环境步数 | W0-W5 | E2 |
| 图3-13 | B | 候选选择时序 | 单 episode 中候选分数、风险、uncertainty 和最终动作随时间变化 | W5 | E2 |
| 图3-14 | B | 成功与失败案例 | 2 个成功、2 个 collision、2 个错误高置信案例，叠加候选轨迹 | W5 | E2 |
| 图3-15 | C | 误差随场景难度 | 按交通密度、初始 gap、道路曲率分层的 ranking/error | W5 | E7 |

### 3.4 表

| 编号 | 级别 | 表名 | 必需列 |
|------|------|------|--------|
| 表3-1 | A | W0-W5 模型定义 | action condition、risk、progress、uncertainty、horizon、参数量 |
| 表3-2 | A | 反事实数据统计 | split、状态数、候选数、safe/risky 比例、H、Location |
| 表3-3 | A | latent 与候选排序主结果 | nMSE、cosine、top-1、pairwise accuracy，3 seeds |
| 表3-4 | A | 风险校准结果 | AUROC、AUPRC、Brier、ECE、阈值、召回率 |
| 表3-5 | A | 闭环主结果 | true merge、collision、out-of-road、timeout、最小 TTC |
| 表3-6 | A | 第三章消融 | 无动作、无 risk、无 hard negative、固定 horizon、无门控 |
| 表3-7 | B | 跨 Location 泛化 | loc1/loc3 分层结果与性能下降比例 |
| 表3-8 | B | 资源开销 | 参数、显存、训练时长、推理延迟、候选数 K |

### 3.5 本章结论门槛

1. W3 候选排序显著优于 W1/W2；
2. W4/W5 至少改善 true merge、collision 或选择准确率之一；
3. W5 uncertainty 与真实误差正相关且门控后安全性不下降；
4. 若只改善 latent loss 而不改善排序/闭环，本章创新点不成立。

## 四、第4章：可学习性路由的 SFT-RL 闭环自进化

本章必须展示“样本如何迁移”和“为什么不同样本需要不同训练方式”，不能只给最终成功率。

### 4.1 方法与路由图

| 编号 | 级别 | 图名与形式 | 主要内容 | 数据/入口 | 生成时点 |
|------|------|------------|----------|-----------|----------|
| 图4-1 | A | 自进化闭环总览 | evaluate → stats → route → SFT/RL/WM/repair → re-evaluate | routing + draw.io | E3 前 |
| 图4-2 | A | 可学习性平面 | x=\(p_\pi\)，y=\(p_\star\)，点色为 route，点大小为样本数 | routes.json | E3 |
| 图4-3 | A | WM 可信度门控 | \(u_{wm}\) 分布、误差阈值和 WM-update 样本 | ledger + routes | E3 |
| 图4-4 | B | 路由判定树 | needs_eval/repair/SFT/RL/mastered/WM 的条件和优先级 | routing.py | E3 |

### 4.2 单轮路由与 VLM 图

| 编号 | 级别 | 图名与形式 | 主要内容 | 核心比较 | 生成时点 |
|------|------|------------|----------|----------|----------|
| 图4-5 | A | 初始数据池组成 | 各 Location、难度、outcome 下六类 route 的堆叠条形图 | H0 | E3 |
| 图4-6 | A | 单轮方法主结果 | S0/R0/M0/H0/F0 的 outcome + CI | 五种方法 | E5 |
| 图4-7 | A | 样本效率曲线 | true merge 随真实环境步数变化，显示 3 seeds 阴影 | M0/H0/F0 | E5 |
| 图4-8 | A | VLM 诊断混淆矩阵 | failure type 与 recommended route 的人工标注混淆矩阵 | V0/F0 | E4 |
| 图4-9 | B | VLM 置信度与成本 | reliability、准确率-coverage、token/样本三联图 | VLM 结果 | E4 |
| 图4-10 | B | VLM 增量价值 | 仿真统计正确/VLM纠正/VLM引入错误的 UpSet 或分组条形图 | H0 vs F0 | E5 |

### 4.3 多轮自进化与泛化图

| 编号 | 级别 | 图名与形式 | 主要内容 | 核心比较 | 生成时点 |
|------|------|------------|----------|----------|----------|
| 图4-11 | A | 多轮性能演化 | round0-3 的 success、collision、环境步数折线 | F0 | E6 |
| 图4-12 | A | 数据池迁移 Sankey | SFT→RL→mastered、失败→repair/WM 的样本流 | route history | E6 |
| 图4-13 | A | 全失败样本回收 | all-zero 比例、回收后可学比例和恢复成功率 | 有/无 recycling | E6 |
| 图4-14 | A | 遗忘与保持 | mastered 样本各轮成功率，对比有/无 mastered replay | 消融 | E6 |
| 图4-15 | A | 跨 Location 泛化 | loc1/loc3 的主结果 forest plot | M0/H0/F0 | E7 |
| 图4-16 | B | 路由稳定性 | 相邻两轮 route 转移矩阵和错误路由累积 | F0 | E6 |
| 图4-17 | B | 自进化案例时间线 | 同一难例从失败、SFT 恢复、RL 改善到 mastered 的 4 帧组图 | F0 | E6 |

### 4.4 表

| 编号 | 级别 | 表名 | 必需列 |
|------|------|------|--------|
| 表4-1 | A | 可学习性变量与路由规则 | \(p_\pi,p_\star,g,u_{wm},Var(R)\)、阈值来源、路由 |
| 表4-2 | A | E3 场景统计 | route、样本数、策略上限、专家上限、回报方差、WM 误差 |
| 表4-3 | A | 单轮自进化主结果 | S0/R0/M0/H0/F0 的任务、安全、样本效率 |
| 表4-4 | A | VLM 诊断评估 | failure accuracy、route accuracy、ECE、coverage、token、费用 |
| 表4-5 | A | 多轮结果 | 每轮池大小、迁移率、true merge、collision、环境步数 |
| 表4-6 | A | 第四章消融 | 二路/六路、无重路由、无 WM gate、无 VLM、仅 VLM、无 replay |
| 表4-7 | A | loc1/loc3 泛化 | 各方法均值、标准差、CI、相对下降 |
| 表4-8 | B | 失败样本回收 | failure type、原 route、新 route、恢复率、平均轮数 |
| 表4-9 | B | 资源与成本 | GPU 小时、真实步数、VLM token、存储、单样本延迟 |

### 4.5 本章结论门槛

1. H0 或 F0 至少在成功率、安全性或样本效率上稳定优于固定混合 M0；
2. 多轮实验必须展示样本迁移，不允许只重复训练同一池；
3. VLM 必须通过人工核验和消融证明增量价值，否则删除 VLM 主张；
4. loc3 不成立时降低泛化表述，不隐藏负结果。

## 五、第5章：综合分析、局限与复现

### 5.1 图

| 编号 | 级别 | 图名 | 内容 |
|------|------|------|------|
| 图5-1 | A | 两个创新点证据链 | 动作后果可信度如何支撑样本路由和自进化 |
| 图5-2 | A | 综合 Pareto 图 | success、collision、真实环境步数和 GPU 小时的二维/气泡比较 |
| 图5-3 | A | 最终失败类型分布 | 数据、地图、WM、策略、VLM 五类残余失败及占比 |
| 图5-4 | B | 适用边界图 | 交通密度、gap、曲率上的可靠区域与失效区域 |

### 5.2 表

| 编号 | 级别 | 表名 | 内容 |
|------|------|------|------|
| 表5-1 | A | 全文核心结论与证据 | 每条 claim、对应图表、是否支持、限制条件 |
| 表5-2 | A | 最终方法综合比较 | 任务、安全、泛化、样本效率、资源五类指标 |
| 表5-3 | B | 复现清单 | commit、环境、数据版本、seed、命令、checkpoint、结果哈希 |

## 六、按实验阶段交付

| 阶段 | 完成后必须立即生成 | 不应提前生成 |
|------|--------------------|--------------|
| E0 | 图2-2/4/5，表2-1/2/3/5 | 模型效果结论图 |
| E1 | 图3-2/3，表3-2 | 闭环优越性图 |
| E2 | 图3-5 至 3-14，表3-3 至 3-6/8 | loc3 最终图 |
| E3 | 图4-2/3/5，表4-1/2 | VLM 增量结论 |
| E4 | 图4-8/9，表4-4 | 多轮自进化结论 |
| E5 | 图4-6/7/10，表4-3/6 | Sankey 和泛化结论 |
| E6 | 图4-11 至 4-14/16/17，表4-5/8/9 | loc3 最终图 |
| E7 | 图3-15、图4-15，表3-7、表4-7、表5-1/2 | 无 |

## 七、结果文件到图表的映射

| 结果文件 | 最少字段 | 主要图表 |
|----------|----------|----------|
| `dataset_manifest_v2.json` | split、Location、frames、bytes、errors | 图2-4/6/9，表2-1/5 |
| `control_v2.npz` | actions、tracking_error、events、timestamps | 图2-5/7，表2-3 |
| `counterfactual/*.npz` | actions、future latent、risk horizon、progress、returns | 图3-2/3，表3-2 |
| `chapter3/*/metrics.json` | latent、ranking、risk、calibration、closed-loop | 图3-6 至 3-12，表3-3 至 3-6 |
| `chapter3/*/predictions.npz` | score、risk、uncertainty、target、metadata | 图3-7 至 3-10/13/14 |
| `episodes.jsonl` | scenario、controller、outcome、return、wm_error、seed | 图4-2/3/6/7/11，表4-2/3/5 |
| `routes.json` | stats、gap、route、reason | 图4-2/5/12/16，表4-1/2/5 |
| `vlm_diagnosis.jsonl` | diagnosis、route、confidence、tokens、latency | 图4-8/9/10，表4-4/9 |

## 八、制图脚本实施顺序

后续只建立四个聚合制图入口，避免再次产生大量一次性 `plot_xxx_final2.py`：

```text
scripts/figures/build_chapter2_data.py
scripts/figures/build_chapter3_decision.py
scripts/figures/build_chapter4_evolution.py
scripts/figures/build_chapter5_summary.py
```

每个入口读取一个章节级 YAML/JSON 配置，统一颜色、字体、seed 聚合和输出命名。当前没有
真实主实验数据，因此这些脚本在对应结果 schema 冻结后实现，不提前用假数据占位。
