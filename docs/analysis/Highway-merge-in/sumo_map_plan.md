# Highway-merge-in 地图处理方式

## 概述

基于 Trajectory.csv 和 TrackIDstate.csv 数据，通过 SUMO `.net.xml` 构建路网，再由 MetaDrive 的 `SumoMapManager` 加载生成仿真场景。车辆轨迹从 CSV 数据直接构建。

---

## 1. 坐标系

**数据坐标（说明文档 / Road.jpg）：**
- `localY`：沿道路方向（水平轴），交通从右到左（localY 大→小）
- `localX`：横向（垂直轴），负方向为车道方向

**SUMO 坐标映射：**

| SUMO | 数据列 | 说明 |
|------|--------|------|
| X | `localY` | 沿道路方向 |
| Y | `-localX` | 横向（翻转使匝道在上方） |

翻转 `localX` → `-localX` 是因为匝道在 localX 负方向（localX ≈ -8.64），取负后 Y ≈ 8.64 > 主路 Y ≈ 5.625，匝道显示在主路上方。

**MetaDrive 居中偏移：** `RoadLaneJunctionGraph` 会自动将地图居中到原点（`move(-center_x, -center_y)`），车辆轨迹坐标需要加上相同的偏移量。

---

## 2. 路网拓扑

```
           Lane 1 (SUMO lane 2, Y=1.88)
X=220 ════════════════╗
           Lane 2 (SUMO lane 1, Y=5.62)   ║ 三车道段
                   ╦═══════════════════╬══ X=-10
X=175 ── Ramp ─────╩ (SUMO lane 0, Y=9.38)
           (SUMO lane 0, Y=9.59→8.83)
```

**SUMO 节点：**
- `main_start` (220, 0) — 主路起点
- `merge_begin` (145, 0) — 三车道段起点（zipper 类型）
- `merge_end` (10, 0) — 三车道→两车道缩减点（zipper 类型）
- `main_end` (-10, 0) — 主路终点
- `ramp_start` (175, 9.59) — 匝道起点（延伸到 ego 起始位置之外）

**SUMO 边：**
- `main_upstream`: main_start → merge_begin, 2 车道, 3.75m, 120 km/h
- `main_merge`: merge_begin → merge_end, 3 车道, 3.75m, 120 km/h
- `main_downstream`: merge_end → main_end, 2 车道, 3.75m, 120 km/h
- `ramp`: ramp_start → merge_begin, 1 车道, 3.75m, 60 km/h（数据驱动 shape）

**SUMO 连接：**
- ramp:0 → main_merge:0（匝道 → 三车道段最外侧车道）
- main_upstream:0 → main_merge:1（主路外侧 → 三车道段中间）
- main_upstream:1 → main_merge:2（主路内侧 → 三车道段内侧）
- main_merge:0 → main_downstream:0（车道缩减，最外侧汇入）
- main_merge:1 → main_downstream:0（中间车道汇入）
- main_merge:2 → main_downstream:1（内侧直行）

---

## 3. 构建 SUMO 地图

### 3.1 从数据提取匝道 shape

```python
# 将 Lane 3 轨迹沿 localY 按 10m 分段，取 localX 中位数
# SUMO shape = (localY, -localX) 序列
shape = "175.0,9.59 165.0,9.59 155.0,9.18 145.0,8.83"
```

### 3.2 用 netconvert 生成 .net.xml

```bash
export PATH="/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/bin:$PATH"

netconvert \
    --node-files highway_merge.nod.xml \
    --edge-files highway_merge.edg.xml \
    --connection-files highway_merge.con.xml \
    --output-file highway_merge.net.xml \
    --offset.disable-normalization
```

**注意事项：**
- **必须加 `--offset.disable-normalization`**，否则 netconvert 会自动平移坐标（加 netOffset），导致与轨迹数据坐标不一致
- junction 类型用 `zipper` 实现合流
- ramp_start 节点需放在 ego 起始位置之外（如 x=175 > ego 的 x=159），因为 SUMO junction 会占用 ~3m 空间，实际 ramp edge 会被截短
- 使用 netedit 可视化检查：`netedit highway_merge.net.xml`

---

## 4. MetaDrive 加载 SUMO 地图

### 4.1 环境配置

```python
import sys, os
SUMO_HOME = "/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/share/sumo"
SUMO_TOOLS = os.path.join(SUMO_HOME, "tools")
sys.path.insert(0, SUMO_TOOLS)
os.environ["SUMO_HOME"] = SUMO_HOME
```

### 4.2 加载地图 + 计算偏移

```python
import sumolib
from metadrive.utils.sumo.map_utils import extract_map_features, RoadLaneJunctionGraph

# 1. 计算居中偏移（与 RoadLaneJunctionGraph 内部逻辑一致）
raw_net = sumolib.net.readNet(NET_XML, withInternal=True,
                              withPedestrianConnections=True, withPrograms=True)
xmin, ymin, xmax, ymax = raw_net.getBoundary()
offset_x = -(xmax + xmin) / 2
offset_y = -(ymax + ymin) / 2

# 2. 加载地图（内部自动居中）
graph = RoadLaneJunctionGraph(NET_XML)
map_features = extract_map_features(graph)
```

### 4.3 车辆轨迹坐标变换

```python
# 轨迹坐标需要加上与地图相同的偏移
pos[fi, 0] = float(r["localY"]) + offset_x   # SUMO X + offset
pos[fi, 1] = -float(r["localX"]) + offset_y   # SUMO Y + offset
pos[fi, 2] = 0.0
```

---

## 5. 标线渲染问题（重要）

### 5.1 问题描述

MetaDrive 通过 terrain shader 的语义贴图渲染 lane divider。渲染 broken line（虚线）时，要求 polyline 有足够多的点（≥ 4 个）才能画出至少一段虚线。SUMO `extract_map_features` 生成的 lane divider polyline 只有 2 个点（起点和终点），导致 **所有 broken lane line 在 3D 视图中都不会渲染**。

相关代码（`metadrive/component/map/base_map.py` 第 219-227 行）：
```python
if MetaDriveType.is_broken_line(obj["type"]):
    for index in range(0, len(obj["polyline"]) - 1, points_to_skip * 2):
        if index + points_to_skip < len(obj["polyline"]):  # 2点时: 0+3 < 2 = False!
            # 永远不会执行
```

### 5.2 修复方法

对所有 broken lane line 的 polyline 进行重采样，插入中间点：

```python
SPACING = 2.0  # 米
for k, v in features.items():
    if v.get("type") in (MT.LINE_BROKEN_SINGLE_WHITE, MT.LINE_BROKEN_SINGLE_YELLOW):
        pl = np.array(v["polyline"], dtype=np.float32)
        if len(pl) < 4:
            pts = [pl[0]]
            d = pl[-1] - pl[0]
            length = float(np.hypot(d[0], d[1]))
            n = max(int(length / SPACING), 4)
            for i in range(1, n):
                pts.append(pl[0] + (i / n) * d)
            pts.append(pl[-1])
            v["polyline"] = np.array(pts, dtype=np.float32)
```

### 5.3 三车道段缺失的标线

SUMO `_compute_traffic_dividers` 对每个 edge 生成 `lanes-1` 条 divider。三车道段 `main_merge` 会自动生成 lane 0↔1 和 lane 1↔2 两条 divider。但如果 junction 连接区域导致 divider 覆盖范围不完整，可能需要手动补充。

---

## 6. 仿真运行

### 使用 replay_with_sumo_map.py

```bash
# 3D 渲染（需要显示器）
python3 mirro_data_map/replay_with_sumo_map.py --render

# Chase camera 前视角（无头模式，保存帧和视频）
python3 mirro_data_map/replay_with_sumo_map.py --chase

# BEV 截图
python3 mirro_data_map/replay_with_sumo_map.py --bev --bev-every 20

# 选择不同的 ego 车辆
python3 mirro_data_map/replay_with_sumo_map.py --render --track-id 1283
```

### 车辆密度

不同 ramp vehicle 的时间窗口内车辆数量差异较大：

| trackId | 帧范围 | 步数 | 车辆数 |
|---------|--------|------|--------|
| 1283 | [4106, 4487] | 382 | 13 |
| 1726 | [4972, 5189] | 218 | 12 |
| 210 | [934, 1148] | 215 | 11 |
| 132 | [528, 801] | 274 | 5 |

---

## 7. 文件结构

```
mirro_data_map/
├── replay_with_sumo_map.py   # SUMO 地图 + 轨迹回放（主脚本）
├── build_scenario_with_polygon.py  # 旧版：手动 shapely polygon
├── capture_chase_view.py     # 旧版：chase camera 捕获
├── replay_simulation.py      # 旧版：手动 map_features 回放
├── plot_trajectory_on_bev.py # 轨迹对齐验证
├── highway_merge.net.xml     # SUMO 路网文件（当前版本）
├── sumo_map_plan.md          # 本文档
└── sumo_replay/              # 输出目录
    ├── bev_map.png           # BEV 地图
    ├── frame_*.png           # Chase view 帧
    └── chase_h264.mp4        # Chase view 视频
```

---

## 8. 注意事项

1. **SUMO_HOME 环境变量**：必须设置，否则 `sumolib` 无法加载
2. **坐标偏移**：`RoadLaneJunctionGraph` 自动居中地图，车辆轨迹必须加相同偏移
3. **`--offset.disable-normalization`**：netconvert 必须加此参数，否则坐标会被平移
4. **标线重采样**：broken lane line polyline 必须有 ≥4 个点才能在 3D 渲染中显示
5. **ramp 起点**：必须延伸到 ego 起始位置之外，因为 SUMO junction 会截短 ~3m
6. **Junction 类型**：用 `zipper` 实现合流，junction 会生成内部连接段（需保留，不能 `--no-internal-links`）
