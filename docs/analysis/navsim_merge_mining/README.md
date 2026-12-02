# NAVSIM Merge Mining 归档说明

这个目录保存 2026 年 4 月的 NAVSIM merge 场景挖掘原型。它可以作为 map-first 和
image-first 场景发现的历史证据，但不是当前 exiD online-RL 训练主线。

## 文件说明

- `map_first_merge_extractor.py`：从 NAVSIM map GeoPackage 中挖掘 merge /
  lane-reduction 拓扑，并根据 roadblock traversal 匹配 scene。
- `image_first_merge_miner.py`：用前视相机图像启发式对 merge 候选帧排序。
- `artifacts/direction_validated_samples.csv`：4 个通过方向验证的 map-first merge 样本。
- `artifacts/image_first_merge_candidates.csv`：image-first 排序候选。
- `artifacts/merge_scene_candidates_map_first.json`：map-first 匹配到的 scene。
- `artifacts/merge_roadblocks_by_city.json`：按 city 保存的 merge roadblock。
- `artifacts/merge_segments_map_first.png` 和
  `artifacts/merge_segments_individual/`：拓扑可视化结果。

## 复现实验注意事项

原脚本默认数据路径是本机 Mac 路径：

```bash
/Users/jiojio/navsim_workspace/dataset
```

如果在 `hpcAmd` 上重跑，需要显式传入 HPC 上的 NAVSIM mini 数据路径，或者整理出一个兼容
下面结构的 dataset root：

```text
maps/
navsim_logs/mini/mini/
sensor_blobs/mini/
```

当前毕设 / 实验主线使用的是 exiD 数据：

```text
/share/home/u23516/data/exid_dreamer_data/
/share/home/u23516/data/exiD-dataset-v2.1/
```

因此，本目录应作为历史辅助材料，而不是新的训练入口。
