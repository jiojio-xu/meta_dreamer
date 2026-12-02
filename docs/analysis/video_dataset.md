# exiD BEV 视频数据集迁移说明

## 一、目标与结论

当前服务器共有 8369 个可读主 NPZ，主数据约 723.62 GiB。抽查结果表明，超过
99.9% 的空间来自连续 BEV RGB 图片。迁移目标是：

1. 将完整训练数据控制在 60 GiB 以内；
2. 保留 300x300 输入分辨率和 25 fps 时间轴；
3. 不改变动作、奖励、轨迹和样本索引；
4. 支持随机连续窗口训练、断点续跑和逐条质量校验；
5. 验证完成前不修改、不删除旧 NPZ。

最终采用 **H.264、YUV 4:4:4、全色域、CRF 10、GOP 25**。与 H.265 4:2:0
相比，这一配置利用剩余空间保留彩色车道和车辆边界，并具有更快的随机解码速度。

## 二、数据格式

每条轨迹由两个核心文件组成：

```text
locN/recNN/trackT.mp4
locN/recNN/trackT.npz
```

视频固定为 300x300、25 fps。轻量 NPZ 不再包含 `bev_images`，保留原有非图片
字段，并新增：

| 字段 | 含义 |
|------|------|
| `bev_storage` | `h264_video` |
| `bev_format_version` | 当前为 1 |
| `video_file` | 同目录视频文件名 |
| `video_frame_count` | 视频帧数，必须等于 actions 长度 |
| `video_fps` | 25 fps |
| `video_height/video_width` | 300x300 |
| `video_crf/video_gop` | 10 / 25 |
| `video_pixel_format` | `yuv444p` |
| `video_verify_psnr_db` | 转换后抽帧 PSNR |
| `video_verify_mae` | 转换后抽帧平均绝对误差 |

若存在 `trackT_surrounding.npz`，转换器默认原样复制，以兼容历史 vehicle head；
它只占约 0.26 GiB，不是空间瓶颈。

## 三、本地验证结果

2026-08-11 对 30 条均匀抽样轨迹进行真实转换：

| 指标 | 结果 |
|------|------|
| 源数据 | 2.47 GiB |
| 新数据 | 0.11 GiB |
| 平均压缩比例 | 4.28% |
| PSNR 范围 | 44.26--45.51 dB |
| 服务器全量估计 | 约 31 GiB |
| 预算 | 不超过 60 GiB |

训练兼容性已验证：随机读取连续 51 帧、整段 episode 加载、64x64 预加载和
300x300 CNN 输入均能正常工作。自动化测试位于
`meta_dreamer_pytorch/tests/test_video_dataset.py`。

## 四、HPC 迁移流程

### 4.1 环境预检

```bash
source /share/home/u23516/miniforge3/etc/profile.d/conda.sh
conda activate metadrive
ffmpeg -hide_banner -encoders | grep libx264
python -c "import cv2; print(cv2.__version__)"
```

如果找不到 `libx264`，不得提交全量任务，应先在 conda 环境补齐 ffmpeg。

### 4.2 每个 Location 试转 10 条

```bash
cd /share/home/u23516/code/meta_dreamer-main/pytorch

sbatch \
  --array=0-6%4 \
  --export=ALL,NUM_SHARDS=7,PILOT_PER_LOCATION=10,OUTPUT_DIR=/share/home/u23516/data/exid_dreamer_video_pilot \
  jobs/data/slurm_convert_npz_to_video.sh
```

试转完成后检查：

```bash
python aux_data/audit_video_dataset.py \
  --data-dir /share/home/u23516/data/exid_dreamer_video_pilot \
  --expected-tracks 70 \
  --decode-samples 70
```

只有 7 个 Location 均无失败、PSNR 不低于 40 dB、外推结果不超过 60 GiB，才进入
全量转换。

### 4.3 全量转换

```bash
cd /share/home/u23516/code/meta_dreamer-main/pytorch

sbatch \
  --array=0-15%4 \
  --export=ALL,NUM_SHARDS=16,PILOT_PER_LOCATION=0,OUTPUT_DIR=/share/home/u23516/data/exid_dreamer_video_h264_crf10 \
  jobs/data/slurm_convert_npz_to_video.sh
```

任务支持断点续跑。再次提交相同命令时，已有且帧数校验通过的输出会自动跳过。
全量完成后执行：

```bash
python aux_data/audit_video_dataset.py \
  --data-dir /share/home/u23516/data/exid_dreamer_video_h264_crf10 \
  --expected-tracks 8369 \
  --max-size-gib 60 \
  --min-psnr 40 \
  --decode-samples 100
```

## 五、训练使用

`OfflineDataset` 会自动识别旧 NPZ 和新视频格式，训练命令只需替换数据目录：

```bash
python -u main.py \
  --phase phase2 \
  --data-dir /share/home/u23516/data/exid_dreamer_video_h264_crf10 \
  --bev-size 300 \
  --bev-downsample cnn
```

视频采用每 25 帧一个关键帧。随机读取训练窗口时最多回溯约一秒，OpenCV 解码器
由 LRU 缓存复用，不会每次从视频起点解码。

## 六、旧数据处理门槛

满足以下条件后，旧 NPZ 才能从主数据目录移到归档盘；首次迁移不直接删除：

1. 新目录包含 8369 个主 NPZ 和 8369 个同名 MP4；
2. 所有 `video_frame_count` 与 `actions` 长度一致；
3. 转换清单没有失败项，随机抽查至少 100 条且 PSNR 不低于 40 dB；
4. 使用新目录完成至少 100 步训练 smoke test，损失有限且吞吐可接受；
5. 原始 exiD、代码、数据清单和 checkpoint 已有独立备份。

源 NPZ 的批量删除不包含在转换脚本中，这是刻意设置的安全边界。
