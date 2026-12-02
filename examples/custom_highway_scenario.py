#!/usr/bin/env python3
"""
自定义高速公路场景创建示例

这个示例展示了如何在MetaDrive中创建各种高速公路场景，包括：
1. 简单直线高速公路
2. 带匝道的高速公路
3. 多车道高速公路
4. 复杂高速公路网络
"""

import random
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv


def create_simple_highway():
    """创建简单直线高速公路场景"""
    print("=== 简单直线高速公路 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        
        # 地图配置 - 使用直线块序列
        "map_config": {
            "type": "block_sequence",
            "config": "SSSS",  # S = Straight block (直线块)
            "lane_num": 3,      # 3车道
            "lane_width": 3.5,  # 车道宽度
        },
        
        # 交通配置
        "traffic_density": 0.2,  # 交通密度
        "horizon": 2000,         # 最大步数
        
        # 车辆配置
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
        }
    }
    
    return MetaDriveEnv(config)


def create_highway_with_ramp():
    """创建带匝道的高速公路场景"""
    print("=== 带匝道的高速公路 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        
        # 地图配置 - 包含匝道块
        "map_config": {
            "type": "block_sequence", 
            "config": "SSrSS",  # S=直线, r=匝道
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        "traffic_density": 0.15,
        "horizon": 3000,
        
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
        }
    }
    
    return MetaDriveEnv(config)


def create_multi_lane_highway():
    """创建多车道高速公路场景"""
    print("=== 多车道高速公路 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        
        # 地图配置 - 更多车道
        "map_config": {
            "type": "block_sequence",
            "config": "SSSSS",
            "lane_num": 4,      # 4车道
            "lane_width": 3.5,
        },
        
        "traffic_density": 0.3,  # 更高交通密度
        "horizon": 2500,
        
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
        }
    }
    
    return MetaDriveEnv(config)


def create_complex_highway_network():
    """创建复杂高速公路网络"""
    print("=== 复杂高速公路网络 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        
        # 地图配置 - 复杂网络
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSSrSS",  # 多个匝道
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        "traffic_density": 0.25,
        "horizon": 4000,
        
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
        }
    }
    
    return MetaDriveEnv(config)


def create_highway_with_intersections():
    """创建带交叉口的高速公路"""
    print("=== 带交叉口的高速公路 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        
        # 地图配置 - 包含交叉口
        "map_config": {
            "type": "block_sequence",
            "config": "SSXSS",  # X = 交叉口
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        "traffic_density": 0.2,
        "horizon": 3000,
        
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
        }
    }
    
    return MetaDriveEnv(config)


def create_safe_highway_env():
    """创建安全高速公路环境（包含成本函数）"""
    print("=== 安全高速公路环境 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        
        "map_config": {
            "type": "block_sequence",
            "config": "SSSS",
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        "traffic_density": 0.2,
        "horizon": 2000,
        
        # 安全环境特有配置
        "accident_prob": 0.1,  # 事故概率
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "cost_to_reward": True,  # 将成本转换为奖励
        
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
        }
    }
    
    return SafeMetaDriveEnv(config)


def run_highway_scenario(env, scenario_name, max_steps=1000):
    """运行高速公路场景"""
    print(f"\n开始运行: {scenario_name}")
    print("控制说明: W/A/S/D 控制车辆, H 查看帮助, Q 退出")
    
    try:
        obs, info = env.reset()
        print(f"观察空间形状: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        
        step_count = 0
        total_reward = 0
        
        for step in range(max_steps):
            # 随机动作或手动控制
            if env.config.get("manual_control", False):
                # 手动控制模式，等待用户输入
                action = [0, 0]  # 默认不动
            else:
                # 自动模式，随机动作
                action = env.action_space.sample()
            
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            # 显示信息
            if step % 100 == 0:
                print(f"步骤 {step}: 奖励={reward:.3f}, 总奖励={total_reward:.3f}")
                if "cost" in info:
                    print(f"  成本: {info['cost']:.3f}")
            
            # 检查是否结束
            if terminated or truncated:
                print(f"场景结束: 终止={terminated}, 截断={truncated}")
                if "arrive_dest" in info:
                    print(f"到达目的地: {info['arrive_dest']}")
                break
                
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"运行出错: {e}")
    finally:
        env.close()
        print(f"场景 '{scenario_name}' 已关闭")


def main():
    """主函数 - 演示各种高速公路场景"""
    print("MetaDrive 高速公路场景创建示例")
    print("=" * 50)
    
    scenarios = [
        ("简单直线高速公路", create_simple_highway),
        ("带匝道高速公路", create_highway_with_ramp),
        ("多车道高速公路", create_multi_lane_highway),
        ("复杂高速公路网络", create_complex_highway_network),
        ("带交叉口高速公路", create_highway_with_intersections),
        ("安全高速公路环境", create_safe_highway_env),
    ]
    
    print("\n可用的高速公路场景:")
    for i, (name, _) in enumerate(scenarios, 1):
        print(f"{i}. {name}")
    
    print("\n选择要运行的场景 (输入数字 1-6，或按 Enter 运行所有场景):")
    choice = input().strip()
    
    if choice.isdigit() and 1 <= int(choice) <= len(scenarios):
        # 运行选定的场景
        idx = int(choice) - 1
        name, create_func = scenarios[idx]
        env = create_func()
        run_highway_scenario(env, name)
    else:
        # 运行所有场景
        for name, create_func in scenarios:
            print(f"\n{'='*60}")
            env = create_func()
            run_highway_scenario(env, name, max_steps=500)  # 限制步数以便快速演示


def create_custom_highway_config():
    """创建自定义高速公路配置的示例"""
    print("\n=== 自定义高速公路配置示例 ===")
    
    # 高级配置示例
    custom_config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": 42,  # 固定种子用于可重现性
        
        # 高级地图配置
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSSrSS",  # 自定义块序列
            "lane_num": 4,         # 车道数
            "lane_width": 3.8,     # 车道宽度
            "exit_length": 100,    # 出口长度
        },
        
        # 交通配置
        "traffic_density": 0.3,
        "traffic_mode": "Trigger",  # 交通模式
        "random_traffic": True,     # 随机交通
        
        # 环境配置
        "horizon": 5000,
        "accident_prob": 0.05,
        "static_traffic_object": False,  # 动态交通对象
        
        # 车辆配置
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
            "show_dest_mark": True,
            "lidar": {
                "num_lasers": 240,
                "distance": 100,
            },
            "side_detector": {
                "num_lasers": 24,
                "distance": 50,
            }
        },
        
        # 奖励配置
        "out_of_route_done": True,
        "crash_vehicle_done": True,
        "crash_object_done": True,
    }
    
    return custom_config


if __name__ == "__main__":
    # 显示自定义配置示例
    custom_config = create_custom_highway_config()
    print("自定义配置示例:")
    for key, value in custom_config.items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*60)
    main()
