# MetaDrive 高速公路场景可视化演示

本指南介绍如何使用MetaDrive创建和可视化各种高速公路场景。

## 快速开始

### 运行演示
```bash
# 启动演示启动器
python examples/run_highway_demo.py

# 或者直接运行特定演示
python examples/quick_highway_demo.py
```

## 演示类型

### 1. 快速演示 (`quick_highway_demo.py`)
- **特点**: 简单快速，适合初学者
- **功能**: 基础场景展示，简单控制
- **适用**: 快速了解MetaDrive功能

```bash
python examples/quick_highway_demo.py
```

### 2. 完整演示 (`custom_highway_scenario.py`)
- **特点**: 功能完整，配置详细
- **功能**: 6种不同场景，详细配置说明
- **适用**: 深入学习场景配置

```bash
python examples/custom_highway_scenario.py
```

### 3. 可视化演示 (`visualize_highway_scenarios.py`)
- **特点**: 高级可视化功能
- **功能**: 传感器数据、鸟瞰图、截图保存
- **适用**: 研究和分析

```bash
python examples/visualize_highway_scenarios.py
```

### 4. 场景展示 (`showcase_highway_scenarios.py`)
- **特点**: 专业场景展示
- **功能**: 预定义动作序列，场景对比
- **适用**: 演示和展示

```bash
python examples/showcase_highway_scenarios.py
```

### 5. 自定义场景 (`simple_highway_builder.py`)
- **特点**: 简单易用的构建器
- **功能**: 链式API，交互式构建
- **适用**: 快速创建自定义场景

```bash
python examples/simple_highway_builder.py
```

## 场景类型

### 基础场景
1. **简单直线高速公路**
   - 3车道直线道路
   - 适合基础驾驶训练
   - 低交通密度

2. **带匝道高速公路**
   - 包含入口/出口匝道
   - 训练变道和汇入技能
   - 中等交通密度

3. **多车道高速公路**
   - 4车道高速公路
   - 高密度交通环境
   - 训练车道选择

### 高级场景
4. **复杂高速公路网络**
   - 包含匝道和交叉口
   - 复杂交通环境
   - 训练综合驾驶技能

5. **安全高速公路环境**
   - 包含安全约束
   - 成本函数监控
   - 适合安全驾驶训练

## 可视化功能

### 实时渲染
- 3D场景渲染
- 实时物理模拟
- 交互式控制

### 传感器可视化
- 激光雷达数据
- RGB相机图像
- 深度相机数据

### 鸟瞰图
- 俯视角度场景
- 全局路径显示
- 交通流可视化

### 数据记录
- 场景截图保存
- 传感器数据记录
- 性能指标监控

## 配置参数

### 地图配置
```python
"map_config": {
    "type": "block_sequence",    # 块序列类型
    "config": "SSSS",           # 块序列
    "lane_num": 3,              # 车道数
    "lane_width": 3.5,          # 车道宽度
}
```

### 交通配置
```python
"traffic_density": 0.2,         # 交通密度
"traffic_mode": "Trigger",      # 交通模式
"random_traffic": True,         # 随机交通
```

### 环境配置
```python
"horizon": 2000,                # 最大步数
"accident_prob": 0.0,           # 事故概率
"crash_vehicle_done": True,     # 碰撞车辆结束
```

### 车辆配置
```python
"vehicle_config": {
    "show_lidar": True,         # 显示激光雷达
    "show_navi_mark": True,     # 显示导航标记
    "show_line_to_navi_mark": True,  # 显示导航线
    "show_dest_mark": True,     # 显示目标标记
}
```

## 使用示例

### 创建简单场景
```python
from metadrive import MetaDriveEnv

config = {
    "use_render": True,
    "manual_control": True,
    "map_config": {
        "type": "block_sequence",
        "config": "SSSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
}

env = MetaDriveEnv(config)
```

### 创建复杂场景
```python
config = {
    "use_render": True,
    "manual_control": True,
    "map_config": {
        "type": "block_sequence",
        "config": "SSrSSXSSrSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.25,
    "horizon": 4000,
}

env = MetaDriveEnv(config)
```

### 创建安全场景
```python
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv

config = {
    "use_render": True,
    "manual_control": True,
    "map_config": {
        "type": "block_sequence",
        "config": "SSSS",
        "lane_num": 3,
        "lane_width": 3.5,
    },
    "traffic_density": 0.2,
    "accident_prob": 0.1,
    "crash_vehicle_done": True,
    "crash_object_done": True,
    "cost_to_reward": True,
}

env = SafeMetaDriveEnv(config)
```

## 控制说明

### 键盘控制
- **W**: 加速
- **S**: 减速
- **A**: 左转
- **D**: 右转
- **H**: 显示帮助
- **Q**: 退出

### 鼠标控制
- 左键: 选择目标
- 右键: 查看信息
- 滚轮: 缩放

## 性能优化

### 渲染优化
```python
config = {
    "use_render": False,        # 训练时关闭渲染
    "image_observation": False, # 关闭图像观察
    "sensors": {},             # 减少传感器
}
```

### 交通优化
```python
config = {
    "traffic_density": 0.1,    # 降低交通密度
    "static_traffic_object": True,  # 使用静态对象
    "random_traffic": False,   # 关闭随机交通
}
```

### 地图优化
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

### Q: 如何调整场景复杂度？
A: 修改块序列和交通密度：
```python
"config": "SSrSSXSSrSS",  # 复杂块序列
"traffic_density": 0.4,    # 高交通密度
```

### Q: 如何保存场景截图？
A: 使用可视化演示功能：
```bash
python examples/visualize_highway_scenarios.py
```

### Q: 如何创建自定义场景？
A: 使用场景构建器：
```bash
python examples/simple_highway_builder.py
```

### Q: 如何优化性能？
A: 关闭渲染和减少传感器：
```python
"use_render": False,
"sensors": {},
```

## 故障排除

### 渲染问题
- 确保安装了正确的图形驱动
- 检查OpenGL支持
- 尝试软件渲染模式

### 性能问题
- 降低交通密度
- 减少传感器数量
- 关闭不必要的可视化

### 内存问题
- 减少场景复杂度
- 降低渲染质量
- 使用更小的地图

## 参考资料

- [MetaDrive文档](https://metadrive-simulator.readthedocs.io)
- [场景配置指南](https://metadrive-simulator.readthedocs.io/en/latest/map.html)
- [可视化教程](https://metadrive-simulator.readthedocs.io/en/latest/visualization.html)
