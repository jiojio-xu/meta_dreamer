#!/usr/bin/env python3
"""
快速高速公路场景演示

这个脚本提供了快速、简单的高速公路场景可视化演示。
"""

import random
import time
from metadrive import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv


def create_demo_scenarios():
    """创建演示场景配置"""
    scenarios = {
        "简单直线高速公路": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.2,
            },
            "description": "3车道直线高速公路，适合基础驾驶训练"
        },
        
        "带匝道高速公路": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.15,
            },
            "description": "包含入口匝道的高速公路，训练变道技能"
        },
        
        "多车道高速公路": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSSSS",
                    "lane_num": 4,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.3,
            },
            "description": "4车道高速公路，高密度交通环境"
        },
        
        "复杂高速公路网络": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSSXSSrSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.25,
            },
            "description": "包含匝道和交叉口的复杂高速公路网络"
        },
        
        "安全高速公路环境": {
            "config": {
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
            },
            "description": "包含安全约束的高速公路环境，适合安全驾驶训练"
        },
        
        "上匝道汇入高速公路": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",  # 主路-匝道-主路
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.25,
            },
            "description": "包含上匝道汇入的高速公路，训练汇入主路技能"
        }
    }
    
    return scenarios


def run_scenario_demo(scenario_name, scenario_data, duration=8):
    """运行场景演示"""
    config = scenario_data["config"]
    description = scenario_data["description"]
    
    print(f"\n{'='*60}")
    print(f"演示场景: {scenario_name}")
    print(f"描述: {description}")
    print(f"{'='*60}")
    
    # 创建基础配置
    base_config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        "horizon": 2000,
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
            "show_dest_mark": True,
        }
    }
    
    # 合并配置
    base_config.update(config)
    
    # 创建环境
    if "accident_prob" in config:
        env = SafeMetaDriveEnv(base_config)
    else:
        env = MetaDriveEnv(base_config)
    
    try:
        obs, info = env.reset()
        print(f"场景已创建，观察空间: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        print("控制说明: W/A/S/D 控制车辆, H 查看帮助, Q 退出")
        print("开始演示...")
        
        start_time = time.time()
        step_count = 0
        total_reward = 0
        
        while time.time() - start_time < duration:
            # 简单的演示动作序列
            if step_count < 100:
                action = [0.3, 0.0]  # 直行
            elif step_count < 200:
                action = [0.2, 0.1]  # 轻微右转
            elif step_count < 300:
                action = [0.3, 0.0]  # 直行
            elif step_count < 400:
                action = [0.2, -0.1]  # 轻微左转
            else:
                action = [0.3, 0.0]  # 直行
            
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            # 显示信息
            if step_count % 50 == 0:
                print(f"步骤 {step_count}: 奖励={reward:.3f}, 总奖励={total_reward:.3f}")
                if "cost" in info:
                    print(f"  成本: {info['cost']:.3f}")
            
            # 检查结束条件
            if terminated or truncated:
                print(f"场景结束: 终止={terminated}, 截断={truncated}")
                if "arrive_dest" in info:
                    print(f"到达目的地: {info['arrive_dest']}")
                break
                
    except KeyboardInterrupt:
        print("\n演示被用户中断")
    except Exception as e:
        print(f"演示出错: {e}")
    finally:
        env.close()
        print(f"场景 '{scenario_name}' 演示结束")


def run_all_scenarios():
    """运行所有场景演示"""
    print("MetaDrive 高速公路场景演示")
    print("=" * 60)
    
    scenarios = create_demo_scenarios()
    
    for scenario_name, scenario_data in scenarios.items():
        run_scenario_demo(scenario_name, scenario_data, duration=6)
        time.sleep(1)  # 短暂暂停
    
    print(f"\n{'='*60}")
    print("所有场景演示完成！")
    print("=" * 60)


def run_single_scenario():
    """运行单个场景演示"""
    scenarios = create_demo_scenarios()
    
    print("可用的高速公路场景:")
    for i, (name, scenario_data) in enumerate(scenarios.items(), 1):
        print(f"{i}. {name}")
        print(f"   {scenario_data.get('description', '无描述')}")
    
    choice = input("\n选择要演示的场景 (输入数字 1-5): ").strip()
    
    if choice.isdigit() and 1 <= int(choice) <= len(scenarios):
        idx = int(choice) - 1
        scenario_name = list(scenarios.keys())[idx]
        scenario_data = list(scenarios.values())[idx]
        
        duration = int(input("演示时长 (秒, 默认8): ") or "8")
        run_scenario_demo(scenario_name, scenario_data, duration)
    else:
        print("无效选择，运行所有场景演示")
        run_all_scenarios()


def run_interactive_demo():
    """运行交互式演示"""
    print("MetaDrive 高速公路场景交互式演示")
    print("=" * 60)
    
    while True:
        print("\n选择演示模式:")
        print("1. 运行所有场景")
        print("2. 选择单个场景")
        print("3. 快速演示 (每个场景3秒)")
        print("4. 退出")
        
        choice = input("请输入选择 (1-4): ").strip()
        
        if choice == "1":
            run_all_scenarios()
        elif choice == "2":
            run_single_scenario()
        elif choice == "3":
            scenarios = create_demo_scenarios()
            for scenario_name, config in scenarios.items():
                run_scenario_demo(scenario_name, config, duration=3)
        elif choice == "4":
            print("退出演示")
            break
        else:
            print("无效选择，请重新输入")


def create_scenario_info():
    """创建场景信息展示"""
    print("MetaDrive 高速公路场景信息")
    print("=" * 60)
    
    scenarios = create_demo_scenarios()
    
    for scenario_name, scenario_data in scenarios.items():
        config = scenario_data["config"]
        description = scenario_data["description"]
        
        print(f"\n场景: {scenario_name}")
        print(f"描述: {description}")
        print(f"地图配置: {config.get('map_config', {})}")
        print(f"交通密度: {config.get('traffic_density', 0.2)}")
        if 'accident_prob' in config:
            print(f"事故概率: {config.get('accident_prob', 0.0)}")
        print("-" * 40)


def main():
    """主函数"""
    print("MetaDrive 高速公路场景快速演示")
    print("=" * 60)
    
    mode = input("选择模式 (1: 所有场景, 2: 单个场景, 3: 交互式, 4: 场景信息): ").strip()
    
    if mode == "1":
        run_all_scenarios()
    elif mode == "2":
        run_single_scenario()
    elif mode == "3":
        run_interactive_demo()
    elif mode == "4":
        create_scenario_info()
    else:
        print("无效选择，运行所有场景演示")
        run_all_scenarios()


if __name__ == "__main__":
    main()
