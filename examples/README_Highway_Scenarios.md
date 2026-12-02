# MetaDrive 高速公路场景创建指南

本指南详细介绍如何在MetaDrive中创建各种高速公路场景。

## 快速开始

### 运行示例
```bash
python examples/custom_highway_scenario.py
```

## 场景类型

### 1. 简单直线高速公路
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSSS",  # S = Straight block
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
}
```

### 2. 带匝道高速公路
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSS",  # r = ramp block
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.15,
}
```

### 3. 多车道高速公路
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSSSS",
        "lane_num": 4,      # 4车道
        "lane_width": 3.5,
    },
    "traffic_density": 0.3,
}
```

## 块类型说明

### 基本块类型
- **S**: Straight block (直线块)
- **r**: Ramp block (匝道块)
- **X**: Intersection block (交叉口块)
- **T**: T-junction block (T型路口块)
- **L**: Left turn block (左转块)
- **R**: Right turn block (右转块)

### 块序列示例
```python
# 简单高速公路
"config": "SSSS"

# 带匝道高速公路
"config": "SSrSS"

# 复杂高速公路网络
"config": "SSrSSrSS"

# 带交叉口高速公路
"config": "SSXSS"

# 高速公路立交
"config": "SSrSSXSSrSS"
```

## 配置参数

### 地图配置
```python
"map_config": {
    "type": "block_sequence",    # 块序列类型
    "config": "SSSS",           # 块序列
    "lane_num": 3,              # 车道数 (2-6)
    "lane_width": 3.5,          # 车道宽度 (3.0-4.5)
    "exit_length": 50,          # 出口长度
    "start_position": [0, 0],    # 起始位置
}
```

### 交通配置
```python
"traffic_density": 0.2,         # 交通密度 (0.0-1.0)
"traffic_mode": "Trigger",      # 交通模式
"random_traffic": True,         # 随机交通
"need_inverse_traffic": False,   # 反向交通
```

### 环境配置
```python
"horizon": 2000,                # 最大步数
"accident_prob": 0.0,           # 事故概率
"static_traffic_object": True,  # 静态交通对象
"crash_vehicle_done": True,     # 碰撞车辆结束
"crash_object_done": True,      # 碰撞对象结束
```

### 车辆配置
```python
"vehicle_config": {
    "show_lidar": True,         # 显示激光雷达
    "show_navi_mark": True,     # 显示导航标记
    "show_line_to_navi_mark": True,  # 显示导航线
    "show_dest_mark": True,     # 显示目标标记
    "lidar": {
        "num_lasers": 240,      # 激光数量
        "distance": 100,         # 检测距离
    },
    "side_detector": {
        "num_lasers": 24,       # 侧面检测器
        "distance": 50,
    }
}
```

## 高级配置

### 自定义高速公路网络
```python
def create_custom_highway_network():
    """创建自定义高速公路网络"""
    config = {
        "use_render": True,
        "manual_control": True,
        
        # 复杂地图配置
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSSXSSrSS",  # 复杂网络
            "lane_num": 4,
            "lane_width": 3.8,
            "exit_length": 100,
        },
        
        # 高级交通配置
        "traffic_density": 0.3,
        "traffic_mode": "Trigger",
        "random_traffic": True,
        
        # 环境配置
        "horizon": 5000,
        "accident_prob": 0.05,
        "static_traffic_object": False,
        
        # 奖励配置
        "out_of_route_done": True,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "cost_to_reward": True,
    }
    
    return MetaDriveEnv(config)
```

### 安全高速公路环境
```python
def create_safe_highway():
    """创建安全高速公路环境（包含成本函数）"""
    config = {
        "map_config": {
            "type": "block_sequence",
            "config": "SSSS",
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        # 安全环境特有配置
        "accident_prob": 0.1,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "cost_to_reward": True,
        
        "traffic_density": 0.2,
        "horizon": 2000,
    }
    
    return SafeMetaDriveEnv(config)
```

## 性能优化建议

### 1. 渲染优化
```python
config = {
    "use_render": False,        # 训练时关闭渲染
    "image_observation": False, # 关闭图像观察
    "sensors": {},             # 减少传感器
}
```

### 2. 交通优化
```python
config = {
    "traffic_density": 0.1,    # 降低交通密度
    "static_traffic_object": True,  # 使用静态对象
    "random_traffic": False,   # 关闭随机交通
}
```

### 3. 地图优化
```python
config = {
    "map_config": {
        "lane_num": 2,         # 减少车道数
        "exit_length": 30,     # 减少出口长度
    },
    "horizon": 1000,           # 减少最大步数
}
```

## 常见问题

### Q: 如何创建更长的高速公路？
A: 增加块序列中的S数量：
```python
"config": "SSSSSSSSSS"  # 10个直线块
```

### Q: 如何调整交通密度？
A: 修改traffic_density参数：
```python
"traffic_density": 0.5  # 50%交通密度
```

### Q: 如何添加更多车道？
A: 修改lane_num参数：
```python
"lane_num": 6  # 6车道高速公路
```

### Q: 如何创建高速公路立交？
A: 使用复杂的块序列：
```python
"config": "SSrSSXSSrSS"  # 包含立交的复杂网络
```

## 示例场景

### 1. 城市高速公路
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSSXSSrSS",
        "lane_num": 4,
        "lane_width": 3.5,
    },
    "traffic_density": 0.4,
}
```

### 2. 乡村高速公路
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSSSSS",
        "lane_num": 2,
        "lane_width": 3.5,
    },
    "traffic_density": 0.1,
}
```

### 3. 高速公路立交
```python
config = {
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSSXSSrSSXSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.3,
}
```

## 调试技巧

### 1. 可视化地图
```python
config = {
    "use_render": True,
    "debug": True,
    "debug_static_world": True,
}
```

### 2. 显示坐标
```python
# 在环境中调用
env.current_map.show_coordinates()
```

### 3. 保存地图
```python
config = {
    "store_map": True,
    "save_level": 0.5,
}
```

## 参考资料

- [MetaDrive文档](https://metadrive-simulator.readthedocs.io)
- [地图配置指南](https://metadrive-simulator.readthedocs.io/en/latest/map.html)
- [交通配置指南](https://metadrive-simulator.readthedocs.io/en/latest/traffic.html)
