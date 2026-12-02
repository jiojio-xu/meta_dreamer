# MetaDrive 上匝道汇入高速公路场景

本指南详细介绍如何创建和使用上匝道汇入的高速公路场景，这对于训练自动驾驶车辆的汇入技能非常重要。

## 快速开始

### 运行上匝道汇入演示
```bash
# 启动演示启动器
python examples/run_highway_demo.py
# 选择选项 6: 上匝道汇入场景

# 或者直接运行
python examples/on_ramp_highway_scenario.py
```

## 场景类型

### 1. 简单上匝道汇入
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",  # 主路-匝道-主路
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
}
```

**特点:**
- 基础的上匝道汇入场景
- 适合学习汇入技能
- 低交通密度，降低难度

### 2. 复杂上匝道汇入
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSSrSS",  # 多个匝道
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.3,
}
```

**特点:**
- 包含多个匝道
- 需要连续汇入技能
- 中等交通密度

### 3. 高密度交通汇入
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",
        "lane_num": 4,  # 4车道
        "lane_width": 3.5,
    },
    "traffic_density": 0.4,  # 高交通密度
}
```

**特点:**
- 高密度交通环境
- 挑战性更高
- 需要精确的汇入时机

### 4. 安全汇入训练
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
    "accident_prob": 0.05,
    "crash_vehicle_done": True,
    "crash_object_done": True,
    "cost_to_reward": True,
}
```

**特点:**
- 包含安全约束
- 成本函数监控
- 适合安全驾驶训练

### 5. 多车道汇入
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",
        "lane_num": 4,
        "lane_width": 3.5,
    },
    "traffic_density": 0.3,
}
```

**特点:**
- 多车道高速公路
- 需要选择合适车道
- 复杂的汇入决策

## 配置参数

### 地图配置
```python
"map_config": {
    "type": "block_sequence",    # 块序列类型
    "config": "SSrSS",          # 主路-匝道-主路
    "lane_num": 3,              # 车道数
    "lane_width": 3.5,          # 车道宽度
}
```

### 交通配置
```python
"traffic_density": 0.25,        # 交通密度
"traffic_mode": "Trigger",      # 交通模式
"random_traffic": True,         # 随机交通
```

### 安全配置
```python
"accident_prob": 0.05,          # 事故概率
"crash_vehicle_done": True,     # 碰撞车辆结束
"crash_object_done": True,      # 碰撞对象结束
"cost_to_reward": True,         # 成本转奖励
```

### 车辆配置
```python
"vehicle_config": {
    "show_lidar": True,         # 显示激光雷达
    "show_navi_mark": True,     # 显示导航标记
    "show_side_detector": True, # 显示侧面检测器
    "lidar": {
        "num_lasers": 240,      # 激光数量
        "distance": 100,        # 检测距离
    },
    "side_detector": {
        "num_lasers": 24,       # 侧面检测器
        "distance": 50,         # 检测距离
    }
}
```

## 汇入技巧

### 1. 观察主路车流
- 使用激光雷达检测周围车辆
- 观察侧面检测器数据
- 判断汇入时机

### 2. 选择合适的汇入点
- 寻找主路车流间隙
- 避免与主路车辆碰撞
- 保持安全距离

### 3. 控制汇入速度
- 加速到与主路车辆相近的速度
- 避免急刹车或急加速
- 保持平稳的汇入过程

### 4. 使用导航信息
- 观察导航标记
- 跟随导航线
- 保持正确的汇入路径

## 训练策略

### 基础训练
```python
# 简单的汇入动作序列
demo_actions = [
    ([0.3, 0.0], 40),   # 主路直行
    ([0.2, 0.2], 20),   # 右转进入匝道
    ([0.3, 0.0], 30),   # 匝道直行
    ([0.2, -0.2], 20),  # 左转汇入主路
    ([0.3, 0.0], 40),   # 主路直行
]
```

### 高级训练
```python
# 复杂的汇入动作序列
demo_actions = [
    ([0.3, 0.0], 30),   # 主路直行
    ([0.2, 0.2], 15),   # 右转进入第一个匝道
    ([0.3, 0.0], 20),   # 匝道直行
    ([0.2, -0.2], 15),  # 左转汇入主路
    ([0.3, 0.0], 25),   # 主路直行
    ([0.2, 0.2], 15),   # 右转进入第二个匝道
    ([0.3, 0.0], 20),   # 匝道直行
    ([0.2, -0.2], 15),  # 左转汇入主路
    ([0.3, 0.0], 30),   # 主路直行
]
```

### 安全训练
```python
# 谨慎的汇入动作序列
demo_actions = [
    ([0.15, 0.0], 40),  # 谨慎直行
    ([0.1, 0.2], 20),   # 缓慢右转进入匝道
    ([0.15, 0.0], 30),  # 匝道直行
    ([0.1, -0.2], 20),  # 缓慢左转汇入主路
    ([0.15, 0.0], 40),  # 主路直行
]
```

## 评估指标

### 成功指标
- 无碰撞汇入
- 无偏离道路
- 到达目的地
- 低成本值

### 失败指标
- 车辆碰撞
- 偏离道路
- 汇入失败
- 高成本值

### 性能指标
- 汇入成功率
- 平均汇入时间
- 碰撞次数
- 偏离道路次数

## 常见问题

### Q: 如何提高汇入成功率？
A: 
- 降低交通密度
- 增加传感器检测距离
- 使用更谨慎的动作策略
- 增加训练时间

### Q: 如何处理高密度交通？
A:
- 使用多车道配置
- 增加侧面检测器
- 降低汇入速度
- 寻找更大的车流间隙

### Q: 如何避免碰撞？
A:
- 启用碰撞检测
- 使用安全配置
- 监控成本函数
- 及时调整策略

## 使用示例

### 创建简单汇入场景
```python
from metadrive import MetaDriveEnv

config = {
    "use_render": True,
    "manual_control": True,
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
    "vehicle_config": {
        "show_lidar": True,
        "show_side_detector": True,
    }
}

env = MetaDriveEnv(config)
```

### 创建安全汇入场景
```python
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv

config = {
    "use_render": True,
    "manual_control": True,
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
    "accident_prob": 0.05,
    "crash_vehicle_done": True,
    "crash_object_done": True,
    "cost_to_reward": True,
}

env = SafeMetaDriveEnv(config)
```

## 参考资料

- [MetaDrive文档](https://metadrive-simulator.readthedocs.io)
- [汇入技能训练](https://metadrive-simulator.readthedocs.io/en/latest/training.html)
- [安全驾驶指南](https://metadrive-simulator.readthedocs.io/en/latest/safety.html)
