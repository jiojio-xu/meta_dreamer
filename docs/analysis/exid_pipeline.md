# exiD 数据集处理流程

## 概述

exiD 数据集包含 93 段高速公路出口匝道（exit ramp）录像，分布在 7 个地点。每个地点有 Lanelet2 和 OpenDRIVE 地图，轨迹数据格式统一。相比 mirro 数据集，exiD 有现成地图、数据字段更丰富、坐标对齐更简单。

---

## 1. 数据集结构

```
exiD-dataset-v2.1/
├── data/
│   ├── 01_tracks.csv          # 轨迹数据（每帧每车一条记录）
│   ├── 01_tracksMeta.csv      # 车辆元数据（类型、帧范围、尺寸）
│   ├── 01_recordingMeta.csv   # 录像元数据（地点、帧率、UTM原点）
│   ├── 02_tracks.csv
│   ├── ...
│   └── 92_recordingMeta.csv
└── maps/
    ├── lanelet2/              # Lanelet2 格式地图（.osm，lat/lon 坐标）
    │   ├── 0_cologne_butzweiler/location0.osm
    │   ├── 1_cologne_fortiib/location1.osm
    │   └── ...
    └── opendrive/             # OpenDRIVE 格式地图（.xodr，本地米制坐标）
        ├── 0_cologne_butzweiler/cologne_butzweiler.xodr
        ├── 1_cologne_fortiib/cologne_fortiib.xodr
        └── ...
```

### 7 个地点

| locationId | 名称 | 录像数 | 车辆总数 |
|------------|------|--------|----------|
| 0 | cologne_butzweiler | 19 | 8769 |
| 1 | cologne_fortiib | 20 | 12436 |
| 2 | aachen_brand | 14 | 10545 |
| 3 | bergheim_roemer | 8 | 6943 |
| 4 | cologne_klettenberg | 12 | 15924 |
| 5 | aachen_laurensberg | 5 | 5303 |
| 6 | merzenich_rather | 15 | 9433 |

---

## 2. 坐标系

### 关键结论：**无需坐标变换**

exiD 的轨迹坐标和 OpenDRIVE 地图坐标使用同一参考系：

- **UTM 偏移量**：`recordingMeta.csv` 中的 `xUtmOrigin` / `yUtmOrigin` = OpenDRIVE `<offset>` 的 `x` / `y`
- **轨迹坐标**：`xCenter` / `yCenter` = 相对于 UTM 原点的本地米制坐标
- **地图坐标**：OpenDRIVE 几何坐标 = 相对于同一 UTM 原点的本地米制坐标

**验证**（location 0, recording 01）：
- 轨迹范围：x ∈ [292.8, 577.2]，y ∈ [-456.5, -118.3]
- SUMO 转换后路网范围：(86.5, -687.6) to (744.6, 179.7)
- 轨迹完全落在路网范围内 → **直接对齐**

### 与 mirro 数据集对比

| | mirro (highway-merge-in) | exiD |
|---|---|---|
| 坐标变换 | `SUMO_X=localY, SUMO_Y=-localX`（翻转） | **无变换**，直接使用 xCenter/yCenter |
| 地图偏移 | MetaDrive 自动居中，需手动计算偏移量 | 同样自动居中，需加偏移量 |
| heading | 数据中无 heading，从轨迹推算 | 数据直接提供，需角度转换 |

---

## 3. 数据字段映射

### 3.1 tracks.csv → MetaDrive track state

| exiD 字段 | MetaDrive 字段 | 说明 |
|-----------|---------------|------|
| `xCenter`, `yCenter` | `position[i, 0:2]` | 直接使用 + 居中偏移 |
| `heading` (度) | `heading` (弧度) | `md_heading = math.radians(exid_heading)` (标准数学角度，0=东，逆时针) |
| `xVelocity`, `yVelocity` | `velocity` | 全局坐标系速度，需转车体方向 |
| `lonVelocity` | 速度大小 | 沿车道方向速度 ≈ 车速 |
| `width`, `length` | `width`, `length` | 直接使用，无需缩放 |
| `frame` | 帧索引 | 从 0 开始，25fps |
| `trackId` | `object_id` | 车辆唯一 ID |

### 3.2 tracksMeta.csv

| 字段 | 说明 |
|------|------|
| `trackId` | 车辆 ID |
| `initialFrame`, `finalFrame` | 车辆出现/消失的帧号 |
| `numFrames` | 总帧数 |
| `width`, `length` | 车辆尺寸（米） |
| `class` | `car` / `van` / `truck` / `motorcycle` |

### 3.3 recordingMeta.csv

| 字段 | 说明 |
|------|------|
| `recordingId` | 录像编号 |
| `locationId` | 地点编号（0~6） |
| `frameRate` | 25 fps（所有录像统一） |
| `speedLimit` | 限速 m/s（100km/h=27.78, 120km/h=33.33, 负值表示未知） |
| `xUtmOrigin`, `yUtmOrigin` | UTM 原点（与 OpenDRIVE offset 一致） |
| `duration` | 总帧数 |

---

## 4. 处理流程

### 4.1 地图转换：OpenDRIVE → SUMO .net.xml

每个地点一条命令（7 个地点只需 7 次）：

```bash
export PATH="/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/bin:$PATH"
export SUMO_HOME="/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/share/sumo"

# 示例：location 0
netconvert \
    --opendrive-files exiD-dataset-v2.1/maps/opendrive/0_cologne_butzweiler/cologne_butzweiler.xodr \
    --output-file mirro_data_map/exid_loc0.net.xml \
    --offset.disable-normalization
```

**注意事项：**
- **必须加 `--offset.disable-normalization`**，否则 netconvert 会平移坐标
- 转换可能有 warning（sharp turns、unconnected lanes），不影响主要路网
- 每个地点生成一个 `.net.xml`，同一地点的所有录像共用

### 4.2 地图加载 + 偏移计算

```python
import sumolib
from metadrive.utils.sumo.map_utils import extract_map_features, RoadLaneJunctionGraph

NET_XML = "mirro_data_map/exid_loc0.net.xml"

# 计算居中偏移（与 RoadLaneJunctionGraph 内部逻辑一致）
raw_net = sumolib.net.readNet(NET_XML, withInternal=True,
                              withPedestrianConnections=True, withPrograms=True)
xmin, ymin, xmax, ymax = raw_net.getBoundary()
offset_x = -(xmax + xmin) / 2
offset_y = -(ymax + ymin) / 2

# 加载地图
graph = RoadLaneJunctionGraph(NET_XML)
map_features = extract_map_features(graph)
```

### 4.3 轨迹构建

```python
import math
import numpy as np

def build_exid_tracks(tracks_csv, tracks_meta_csv, recording_id,
                      offset_x=0.0, offset_y=0.0):
    """Build MetaDrive tracks from exiD CSV data.

    Args:
        tracks_csv: DataFrame from 01_tracks.csv
        tracks_meta_csv: DataFrame from 01_tracksMeta.csv
        recording_id: int, recording number (e.g. 1)
        offset_x, offset_y: Centering offset from SUMO map
    """
    from metadrive.type import MetaDriveType as MT

    t = tracks_csv[tracks_csv['recordingId'] == recording_id]
    tm = tracks_meta_csv[tracks_meta_csv['recordingId'] == recording_id]

    # 全局帧范围
    f0 = 0
    f1 = int(t['frame'].max())
    t_len = f1 - f0 + 1
    ts_arr = np.arange(t_len, dtype=np.float32) / 25.0  # 25fps

    # 选择车辆（全部或子集）
    selected = sorted(t['trackId'].unique())[:50]

    tracks = {}
    for tid in selected:
        meta_row = tm[tm['trackId'] == tid].iloc[0]
        vclass = str(meta_row['class'])
        sub = t[t['trackId'] == tid].sort_values('frame')

        pos = np.zeros((t_len, 3), dtype=np.float32)
        heading = np.zeros(t_len, dtype=np.float32)
        vel = np.zeros((t_len, 2), dtype=np.float32)
        valid = np.zeros(t_len, dtype=bool)
        length = np.full(t_len, float(meta_row['length']), dtype=np.float32)
        width_arr = np.full(t_len, float(meta_row['width']), dtype=np.float32)
        height_arr = np.ones(t_len, dtype=np.float32) * 1.5

        for _, r in sub.iterrows():
            fi = int(r['frame']) - f0
            if fi < 0 or fi >= t_len:
                continue
            # 坐标：直接使用 + 居中偏移
            pos[fi, 0] = float(r['xCenter']) + offset_x
            pos[fi, 1] = float(r['yCenter']) + offset_y
            pos[fi, 2] = 0.0  # 后续需修正为 HEIGHT/2

            # heading：exiD 标准数学角度(0=东,逆时针,度) → MetaDrive 弧度(0=东,逆时针)
            heading[fi] = math.radians(float(r['heading']))

            # 速度：xVelocity/yVelocity → 沿 heading 方向分解
            vx = float(r['xVelocity'])
            vy = float(r['yVelocity'])
            spd = math.hypot(vx, vy)
            h = heading[fi]
            vel[fi, 0] = spd * math.cos(h)
            vel[fi, 1] = spd * math.sin(h)

            valid[fi] = True

        if not valid.any():
            continue

        tracks[str(tid)] = {
            "type": MT.VEHICLE,
            "state": {
                "position": pos, "velocity": vel, "heading": heading,
                "valid": valid, "length": length, "width": width_arr,
                "height": height_arr,
            },
            "metadata": {
                "type": MT.VEHICLE, "object_id": str(tid),
                "dataset": "exiD",
            },
        }

    return tracks, t_len, ts_arr
```

### 4.4 Heading 转换详解

```
exiD v2.1: 标准数学角度（0°=东, 逆时针, 范围 [0, 360)）
MetaDrive: 标准数学弧度（0=东, 逆时针）

转换: md_heading = math.radians(exid_deg)

验证 (track 6, heading=307.48°):
  math.radians(307.48) = 5.3665 rad ≈ -0.9166 rad (等价)
  cos(5.3665) = 0.609, sin(5.3665) = -0.794
  实际行驶方向: atan2(Δy, Δx) ≈ -52.5°, 完全吻合 ✓

注意: 早期版本文档误将 exiD heading 描述为"0=北,顺时针",
实际 v2.1 数据使用标准数学角度。
```

---

## 5. Ego 车辆选择：匝道汇入车辆筛选

### 5.1 数据清洗总体流程

```
exiD 原始数据 (93 recordings, 7 locations)
    │
    ▼ Step 1: Lanelet2 地面真值分类
    从 .osm 地图读取 onramp=yes / subtype=highway 标注
    划分每个 lanelet 为「匝道」或「主路」
    │
    ▼ Step 2: Ramp→Main 转换检测
    扫描每条轨迹的 laneletId 序列
    找出发生 匝道→主路 转换的车辆
    │
    ▼ Step 3: Location 0 起始位置过滤
    排除从主路 edge (-9#0~-9#3) 出发的车辆
    排除 -9#4 加速车道 lane>=1 出发的车辆
    │
    ▼ Step 4: 最短轨迹过滤
    要求匝道段 >= 20 帧 (0.8s)
    要求汇入后段 >= 20 帧 (0.8s)
    │
    ▼ Step 5: 缓存 + 收集
    筛选结果存入 exid_merge_cache.json
    按缓存列表逐条收集 BEV + actions + rewards
```

### 5.2 各步骤数据量变化

| 步骤 | 操作 | 训练集 (loc 0,2,4,5,6) | 测试集 (loc 1,3) | 合计 |
|------|------|----------------------|----------------|------|
| 原始轨迹 | 93 段录像所有车辆 | — | — | ~69,000 |
| Step 1-2 | Ramp→Main 转换检测 | 7,424 | 3,861 | 11,285 |
| Step 3 | Loc 0 起始位置过滤 | -743 | 0 | -743 |
| Step 1-3 合计 | | 6,681 | 3,861 | 10,542 |
| Step 4 | 最短轨迹过滤 (≥20帧) | -352 | -11 | -363 |
| **最终** | | **6,329** | **3,850** | **10,179** |

### 5.3 各地点统计（最终）

| Location | 名称 | 原始 | 过滤后 | 排除 | 分割 |
|----------|------|------|--------|------|------|
| 0 | cologne_butzweiler | 681 | 607 | 74 | train |
| 1 | cologne_fortiib | 3197 | 3186 | 11 | test |
| 2 | aachen_brand | 1412 | 1411 | 1 | train |
| 3 | bergheim_roemer | 664 | 664 | 0 | test |
| 4 | cologne_klettenberg | 1999 | 1982 | 17 | train |
| 5 | aachen_laurensberg | 1861 | 1783 | 78 | train |
| 6 | merzenich_rather | 548 | 546 | 2 | train |
| **合计** | | **10,862** | **10,179** | **183** | |
| **训练集** | loc 0,2,4,5,6 | 7,424 | 6,329 | | train |
| **测试集** | loc 1,3 | 3,861 | 3,850 | | test |

### 5.4 Location 0 起始位置过滤

Location 0 的 SUMO 主路 edge `-9#4` 有 5 条车道。Lanelet2 将部分主路 acceleration lane 标注为 `onramp=yes`，导致车辆虽然标注为匝道，实际已在主路行驶。

**过滤规则** (`MAIN_ROAD_FILTER_EDGES`)：
- 车辆起始位置在 edge `-9#0` ~ `-9#3`（任何车道）→ 排除（主路行驶）
- 车辆起始位置在 edge `-9#4` 且 lane index >= 1 → 排除（加速车道内侧）
- 车辆起始位置在 edge `-9#4` lane _0（最外侧，汇入区）→ 保留
- 车辆起始位置在匝道 edge（如 `-39#0`）→ 保留

```python
MAIN_ROAD_FILTER_EDGES = {
    0: {
        "-9#0": 0,   # 主路: 全部排除
        "-9#1": 0,
        "-9#2": 0,
        "-9#3": 0,
        "-9#4": 1,   # 加速车道: lane >= 1 排除
    },
}
```

其他 Location 不做此过滤。

### 5.5 轨迹缓存

筛选结果保存在 `exid_merge_cache.json`，格式：

```json
{
  "0": [
    {"rid": 0, "tid": 54, "merge_idx": 346, "loc_id": 0},
    ...
  ],
  "1": [...],
}
```

- `loc_id`: 地图编号 (0-6)
- `rid`: 场景/录像编号
- `tid`: 车辆编号
- `merge_idx`: 匝道→主路转换帧索引

构建/重建缓存：
```bash
python3 mirro_data_map/plot_merge_scenes.py --build-cache
```

### 5.6 数据收集方式

从缓存读取轨迹列表，每条轨迹独立 Python 进程运行。

```bash
# 批量训练集（推荐）
./mirro_data_map/collect_all_train.sh

# 只跑某个 location
./mirro_data_map/collect_all_train.sh 0

# 查看统计
./mirro_data_map/collect_all_train.sh --list

# 同步已有 npz 到 HPC
./mirro_data_map/collect_all_train.sh --sync
```

输出：
- `.npz`：训练数据（BEV 图像 + actions + rewards），同步到 HPC 后本地删除
- `_bev.mp4`：BEV 视频，仅本地保留

---

## 6. 标线渲染修复

与 mirro 相同的问题：SUMO 生成的 broken lane line polyline 只有 2 个点，MetaDrive 3D 渲染需要 ≥4 个点。

复用 mirro 的修复代码：

```python
from metadrive.type import MetaDriveType as MT
SPACING = 2.0
for k, v in map_features.items():
    if v.get("type") in (MT.LINE_BROKEN_SINGLE_WHITE, MT.LINE_BROKEN_SINGLE_YELLOW):
        pl = v.get("polyline", [])
        if len(pl) < 4:
            pl = np.array(pl, dtype=np.float32)
            pts = [pl[0]]
            d = pl[-1] - pl[0]
            length = float(np.hypot(d[0], d[1]))
            n = max(int(length / SPACING), 4)
            for i in range(1, n):
                pts.append(pl[0] + (i / n) * d)
            pts.append(pl[-1])
            v["polyline"] = np.array(pts, dtype=np.float32)
```

---

## 7. 完整 Pipeline 步骤

### Step 1: 地图转换（OpenDRIVE → SUMO）

```bash
export PATH="/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/bin:$PATH"
export SUMO_HOME="/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO/share/sumo"

LOCATIONS=(
    "0_cologne_butzweiler"
    "1_cologne_fortiib"
    "2_aachen_brand"
    "3_bergheim_roemer"
    "4_cologne_klettenberg"
    "5_aachen_laurensberg"
    "6_merzenich_rather"
)

XODR_BASE="exiD-dataset-v2.1/maps/opendrive"
OUT_DIR="mirro_data_map"

for loc_entry in "${LOCATIONS[@]}"; do
    loc_id="${loc_entry%%_*}"
    xodr_file=$(ls "$XODR_BASE/$loc_entry/"*.xodr 2>/dev/null | head -1)
    if [ -n "$xodr_file" ]; then
        netconvert \
            --opendrive-files "$xodr_file" \
            --output-file "$OUT_DIR/exid_loc${loc_id}.net.xml" \
            --offset.disable-normalization
        echo "Converted: $loc_entry → exid_loc${loc_id}.net.xml"
    fi
done
```

### Step 2: SUMO 地图手动编辑

netconvert 自动转换后的 `.net.xml` 可能存在连接段缺失、车道数不对、changeLeft/changeRight 缺失等问题。需要用 **netedit** 手动检查和修正。

```bash
# 用 netedit 打开地图进行编辑
netedit exid_loc0.net.xml
```

**常见需要修正的问题：**
- **连接段缺失**：junction 处车道连接不全，车辆无法从匝道汇入主路
- **changeLeft / changeRight 属性**：控制实线/虚线渲染，需在 XML lane 元素上手动添加
- **内部边（internal edge）**：**不要使用 `--no-internal-links`**，会导致 junction 处出现缝隙

**编辑完成后保存为 `_orig` 版本：**

```bash
# 保留带内部边的原始版本（代码优先加载 _orig）
cp exid_loc0.net.xml exid_loc0_orig.net.xml
```

代码中的加载优先级（`get_map_file()`）：
1. `exid_loc{N}_orig.net.xml`（带内部边，手动编辑后）← **优先使用**
2. `exid_loc{N}.net.xml`（备选）

### Step 3: 地图加载 + 偏移计算

每个录像根据其 `locationId` 加载对应的 `.net.xml`，计算居中偏移量。

```python
net_xml = get_map_file(loc_id)       # 优先加载 _orig 版本
raw_net = sumolib.net.readNet(net_xml, withInternal=True)
xmin, ymin, xmax, ymax = raw_net.getBoundary()
off_x = -(xmax + xmin) / 2
off_y = -(ymax + ymin) / 2

graph = RoadLaneJunctionGraph(net_xml)
map_features = extract_map_features(graph)
# + broken line 重采样（详见第 6 节）
```

### Step 4: 汇入车辆筛选 + 缓存

```bash
# 构建/重建缓存
python3 mirro_data_map/plot_merge_scenes.py --build-cache

# 验证：绘制各 Location 的汇入场景图
python3 mirro_data_map/plot_merge_scenes.py
```

输出：`docs/thesis_figures/fig1_scenes/` 和 `fig1_trajectories/`

### Step 5: 数据收集（Daemon 模式）

使用 `collect_daemon.sh` 后台批量收集，支持断点续跑和 HPC 自动同步。

```bash
# 跑全部（训练集 + 测试集，训练优先）
nohup bash mirro_data_map/collect_daemon.sh > mirro_data_map/exid_dreamer_data/daemon.log 2>&1 &

# 只跑某个 location
bash mirro_data_map/collect_daemon.sh 0

# 查看进度
tail -20 mirro_data_map/exid_dreamer_data/daemon.log
```

**Daemon 特性：**
- 跳过已完成的轨迹（检测 mp4/npz 是否存在）
- 失败不中断，记录到 `failed_*.log`
- 每个 recording 完成后自动 rsync npz 到 HPC，本地只保留 mp4
- 每 50 条报告进度

**处理顺序：** Loc 0 → 2 → 4 → 5 → 6（训练集）→ Loc 1 → 3（测试集）

输出：
- `exid_dreamer_data/rec{NN}/track{T}.npz`：训练数据（BEV + actions + rewards），同步到 HPC 后本地删除
- `exid_dreamer_data/rec{NN}/track{T}_bev.mp4`：BEV 视频，仅本地保留

---

## 8. 车辆 z 高度修正（车轮着地）

`set_static=True` 模式下，车辆位置由 replay policy 每帧直接设置，物理引擎不更新 z 坐标。若 z 设置不当，车轮会悬空或陷入地面。

### 8.1 车辆 height 按类型设置

exiD `tracksMeta.csv` 提供了 `class` 字段（`car`/`van`/`truck`/`motorcycle`），不同类型的车辆 height 必须匹配 MetaDrive 对应的 vehicle class：

| exiD class | MetaDrive vehicle class | DEFAULT_HEIGHT | 说明 |
|------------|----------------------|----------------|------|
| car | SVehicle / MVehicle / DefaultVehicle | 1.19 – 1.7 | 按长度自动选择 |
| van | LVehicle | 1.85 | |
| truck | XLVehicle | 2.8 | |
| motorcycle | SVehicle | 1.37 | |

**代码中的映射**（`collect_merge_data.py`）：

```python
_CLASS_HEIGHT = {"car": 1.5, "van": 1.85, "truck": 2.8, "motorcycle": 1.37}
```

> 注：car 用 1.5（近似值），因为 MetaDrive 会根据 length 自动选择具体 vehicle class。

### 8.2 NPC 车辆 spawn 时设 z

MetaDrive 的 `scenario_traffic_manager.py` 在 spawn NPC 车辆时，需要将 z 设为 `height/2` 才能让车轮着地。默认只在 `use_bounding_box` 模式下才设 z，已改为始终设置：

```python
# scenario_traffic_manager.py, spawn_vehicle()
position = list(state["position"])
assert len(position) == 2
position.append(state['height'] / 2)  # 始终设 z，不再仅限 bounding_box
```

### 8.3 Ego 车辆每步修正 z

replay policy 每步用 2D position 调用 `set_position()`，z 保持不变。但 `env.reset()` 后的初始 z 可能不正确，且车辆移动后地形高度可能变化。因此在每步 `env.step()` 后重新修正：

```python
# collect_one_trajectory()
for i in range(t_len):
    env.step([0.0, 0.0])
    # 每步修正 z，防止车轮悬空
    if ego is not None:
        p = ego.position
        ego.set_position([float(p[0]), float(p[1])], height=float(ego.HEIGHT) / 2)
```

---

## 9. 与 mirro 处理的差异总结

| 步骤 | mirro | exiD |
|------|-------|------|
| 地图来源 | 手动构建 SUMO .nod/.edg/.con.xml | netconvert 转换 .xodr → .net.xml + **netedit 手动修正** |
| 坐标变换 | `X=localY, Y=-localX` | **无需变换** |
| Heading | 从轨迹差分推算 | 数据直接提供，需度→弧度转换 |
| 车辆尺寸 | 需要按参考值缩放 | **直接使用** width/length，**height 按类型映射** |
| 帧率 | 10 fps | 25 fps |
| Ego 选择 | `RampVehicle` 标记 | 需按 laneletId 或行为筛选 |
| 地图数量 | 1 个 | 7 个（每地点一个） |

---

## 10. 注意事项

1. **`--offset.disable-normalization`**：netconvert 必须加此参数
2. **SUMO 地图手动编辑**：转换后务必用 netedit 检查连接段、车道属性，保存为 `_orig.net.xml`
3. **`--no-internal-links`**：**不要使用**，会导致 junction 处渲染缝隙
4. **Heading 转换**：`md_heading = math.radians(exid_deg)`，exiD v2.1 使用标准数学角度
5. **帧率**：25fps，timestamp 间隔 0.04s（不是 0.1s）
6. **车辆 z 坐标**：track 中 z=0；spawn 时设 `height/2`；ego 每步修正（详见第 8 节）
7. **车辆 height**：按 exiD `class` 字段映射（car=1.5, van=1.85, truck=2.8, motorcycle=1.37）
8. **speedLimit 负值**：location 2,3,5,6 的 speedLimit 为负值，使用 Lanelet2 GT 代替速度分类
9. **Panda3D 状态残留**：ScenarioOnlineEnv 不能跨轨迹复用，每条轨迹必须独立 Python 进程
10. **SUMO 转换 warning**：`sharp turn`、`unconnected lane` 等警告可忽略
11. **BEV 相机 heading**：必须用 `ego.origin.getHpr().getX()` 获取，不要手动从 heading_theta 换算
12. **Location 0 车道过滤**：主路 edge `-9#0`~`-9#3` 全部排除，`-9#4` 仅 lane _0 保留
13. **height_scale=0.01**：减少地形高程伪影
