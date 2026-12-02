#!/usr/bin/env python3
"""
上匝道汇入高速公路场景

这个脚本专门用于创建和演示上匝道汇入的高速公路场景，包括：
1. 简单上匝道汇入
2. 复杂上匝道汇入
3. 多匝道汇入
4. 高密度交通汇入
5. 安全汇入训练
"""

import random
import time
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
from metadrive.manager.traffic_manager import TrafficMode
from metadrive.utils.pg.utils import get_all_lanes


def find_ramp_lane_index(env):
    """找到匝道车道的索引"""
    try:
        # 获取地图中的所有车道
        all_lanes = get_all_lanes(env.engine.current_map.road_network)
        
        # 寻找匝道车道（通常速度限制较低）
        ramp_lanes = []
        for lane in all_lanes:
            # 检查车道速度限制，匝道通常有较低的速度限制
            if hasattr(lane, 'speed_limit') and lane.speed_limit < 20:  # 匝道速度通常低于20m/s
                # 获取车道索引
                for from_node, to_dict in env.engine.current_map.road_network.graph.items():
                    for to_node, lanes in to_dict.items():
                        for idx, l in enumerate(lanes):
                            if l == lane:
                                ramp_lanes.append((from_node, to_node, idx))
        
        if ramp_lanes:
            print(f"找到 {len(ramp_lanes)} 个匝道车道")
            return ramp_lanes[0]  # 返回第一个匝道车道
        else:
            print("未找到匝道车道，使用默认车道")
            # 如果没有找到匝道车道，返回第一个可用车道
            for from_node, to_dict in env.engine.current_map.road_network.graph.items():
                for to_node, lanes in to_dict.items():
                    if lanes:
                        return (from_node, to_node, 0)
        return None
    except Exception as e:
        print(f"查找匝道车道时出错: {e}")
        return None


def create_on_ramp_scenarios():
    """创建上匝道汇入场景配置"""
    scenarios = {
        "简单上匝道汇入": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",  # 主路-匝道-主路
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.2,
                # 指定车辆在匝道上开始
                "vehicle_config": {
                    "spawn_lane_index": None,  # 将在运行时动态设置为匝道车道
                    "spawn_longitude": 10.0,   # 在匝道上的纵向位置
                    "spawn_lateral": 0.0,      # 在匝道上的横向位置
                }
            },
            "description": "基础的上匝道汇入场景，车辆从匝道开始，适合学习汇入技能",
            "demo_actions": [
                ([0.0, 0.1], 20),   # 缓慢启动
                ([0.0, 0.2], 30),   # 匝道加速
                ([0.0, 0.3], 40),   # 匝道直行
                ([-0.1, 0.2], 20),  # 缓慢左转准备汇入
                ([-0.2, 0.2], 25),  # 左转汇入主路
                ([0.0, 0.3], 50),   # 主路直行
            ]
        },
        
        "复杂上匝道汇入": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSSrSS",  # 多个匝道
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.3,
                "vehicle_config": {
                    "spawn_lane_index": None,  # 将在运行时动态设置为匝道车道
                    "spawn_longitude": 10.0,
                    "spawn_lateral": 0.0,
                }
            },
            "description": "包含多个匝道的复杂汇入场景，车辆从匝道开始",
            "demo_actions": [
                ([0.1, 0.0], 15),   # 缓慢启动
                ([0.2, 0.0], 20),   # 匝道加速
                ([0.3, 0.0], 25),   # 匝道直行
                ([0.2, -0.1], 15),  # 缓慢左转准备汇入
                ([0.2, -0.2], 20),  # 左转汇入主路
                ([0.3, 0.0], 30),   # 主路直行
                ([0.2, 0.1], 15),   # 右转准备进入第二个匝道
                ([0.2, 0.2], 20),   # 右转进入第二个匝道
                ([0.3, 0.0], 25),   # 匝道直行
                ([0.2, -0.1], 15),  # 缓慢左转准备汇入
                ([0.2, -0.2], 20),  # 左转汇入主路
                ([0.3, 0.0], 30),   # 主路直行
            ]
        },
        
        "高密度交通汇入": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",
                    "lane_num": 4,  # 4车道
                    "lane_width": 3.5,
                },
                "traffic_density": 0.4,  # 高交通密度
                "vehicle_config": {
                    "spawn_lane_index": None,  # 将在运行时动态设置为匝道车道
                    "spawn_longitude": 10.0,
                    "spawn_lateral": 0.0,
                }
            },
            "description": "高密度交通环境下的汇入场景，车辆从匝道开始，挑战性更高",
            "demo_actions": [
                ([0.2, 0.0], 30),   # 匝道直行
                ([0.1, -0.3], 20),  # 左转汇入主路
                ([0.2, 0.0], 40),   # 主路直行
            ]
        },
        
        "安全汇入训练": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.2,
                "accident_prob": 0.05,  # 低事故概率
                "crash_vehicle_done": True,
                "crash_object_done": True,
                "cost_to_reward": True,
                "vehicle_config": {
                    "spawn_lane_index": None,  # 将在运行时动态设置为匝道车道
                    "spawn_longitude": 10.0,
                    "spawn_lateral": 0.0,
                }
            },
            "description": "安全汇入训练场景，车辆从匝道开始，包含成本函数监控",
            "demo_actions": [
                ([0.15, 0.0], 30),  # 匝道直行
                ([0.1, -0.2], 20),  # 缓慢左转汇入主路
                ([0.15, 0.0], 40),  # 主路直行
            ]
        },
        
        "多车道汇入": {
            "config": {
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",
                    "lane_num": 4,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.3,
                "vehicle_config": {
                    "spawn_lane_index": None,  # 将在运行时动态设置为匝道车道
                    "spawn_longitude": 10.0,
                    "spawn_lateral": 0.0,
                }
            },
            "description": "多车道高速公路的汇入场景，车辆从匝道开始，需要选择合适车道",
            "demo_actions": [
                ([0.3, 0.0], 25),   # 匝道直行
                ([0.2, -0.3], 15),  # 左转汇入主路
                ([0.3, 0.0], 30),   # 主路直行
            ]
        }
    }
    
    return scenarios


def run_on_ramp_demo(scenario_name, scenario_data, duration=10):
    """运行上匝道汇入演示"""
    config = scenario_data["config"]
    description = scenario_data["description"]
    demo_actions = scenario_data.get("demo_actions", [])
    
    print(f"\n{'='*70}")
    print(f"上匝道汇入场景: {scenario_name}")
    print(f"描述: {description}")
    print(f"{'='*70}")
    
    # 创建基础配置
    base_config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": random.randint(0, 1000),
        "horizon": 3000,
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
            "show_dest_mark": True,
            "show_side_detector": True,  # 显示侧面检测器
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
        
        # 如果是上匝道场景，尝试将车辆移动到匝道上
        if "上匝道" in scenario_name or "ramp" in scenario_name.lower():
            ramp_lane_index = find_ramp_lane_index(env)
            if ramp_lane_index:
                print(f"设置车辆在匝道车道: {ramp_lane_index}")
                # 重新设置车辆位置到匝道
                try:
                    agent = env.agent  # 获取单个代理车辆
                    # 更新车辆配置
                    agent.config["spawn_lane_index"] = ramp_lane_index
                    
                    # 获取匝道车道并计算新位置
                    lane = env.engine.current_map.road_network.get_lane(ramp_lane_index)
                    new_position = lane.position(agent.config["spawn_longitude"], agent.config["spawn_lateral"])
                    new_heading = lane.heading_theta_at(agent.config["spawn_longitude"])
                    
                    # 直接设置车辆位置和朝向
                    agent.set_position(new_position, height=agent.HEIGHT / 2)
                    agent.set_heading_theta(new_heading)
                    agent.spawn_place = new_position
                    
                    print("车辆已成功移动到匝道")
                except Exception as e:
                    print(f"警告: 无法移动车辆到匝道: {e}")
            else:
                print("警告: 无法找到匝道车道，车辆将在默认位置开始")
        
        print(f"场景已创建，观察空间: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        print("控制说明: W/A/S/D 控制车辆, H 查看帮助, Q 退出")
        print("汇入技巧: 观察主路车流，选择合适的汇入时机")
        print("开始演示...")
        
        start_time = time.time()
        step_count = 0
        total_reward = 0
        action_index = 0
        
        while time.time() - start_time < duration:
            # 使用预定义的动作序列或默认动作
            if action_index < len(demo_actions):
                action, steps = demo_actions[action_index]
                if step_count % steps == 0:
                    action_index = (action_index + 1) % len(demo_actions)
            else:
                action = [0.3, 0.0]  # 默认直行
            
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            # 显示汇入相关信息
            if step_count % 50 == 0:
                print(f"步骤 {step_count}: 奖励={reward:.3f}, 总奖励={total_reward:.3f}")
                if "cost" in info:
                    print(f"  成本: {info['cost']:.3f}")
                if "out_of_road" in info:
                    print(f"  偏离道路: {info['out_of_road']}")
                if "crash_vehicle" in info:
                    print(f"  车辆碰撞: {info['crash_vehicle']}")
            
            # 检查汇入状态
            if step_count % 100 == 0:
                print(f"  汇入进度: 步骤 {step_count}/{duration*10}")
            
            # 检查结束条件
            if terminated or truncated:
                print(f"场景结束: 终止={terminated}, 截断={truncated}")
                if "arrive_dest" in info:
                    print(f"到达目的地: {info['arrive_dest']}")
                if "crash_vehicle" in info and info["crash_vehicle"]:
                    print("⚠️  发生车辆碰撞，汇入失败")
                if "out_of_road" in info and info["out_of_road"]:
                    print("⚠️  偏离道路，汇入失败")
                break
                
    except KeyboardInterrupt:
        print("\n演示被用户中断")
    except Exception as e:
        print(f"演示出错: {e}")
    finally:
        env.close()
        print(f"场景 '{scenario_name}' 演示结束")


def run_all_on_ramp_scenarios():
    """运行所有上匝道汇入场景"""
    print("MetaDrive 上匝道汇入高速公路场景演示")
    print("=" * 70)
    
    scenarios = create_on_ramp_scenarios()
    
    for scenario_name, scenario_data in scenarios.items():
        run_on_ramp_demo(scenario_name, scenario_data, duration=8)
        time.sleep(1)  # 短暂暂停
    
    print(f"\n{'='*70}")
    print("所有上匝道汇入场景演示完成！")
    print("=" * 70)


def run_single_on_ramp_scenario():
    """运行单个上匝道汇入场景"""
    scenarios = create_on_ramp_scenarios()
    
    print("可用的上匝道汇入场景:")
    for i, (name, scenario_data) in enumerate(scenarios.items(), 1):
        print(f"{i}. {name}")
        print(f"   {scenario_data.get('description', '无描述')}")
    
    choice = input("\n选择要演示的场景 (输入数字 1-5): ").strip()
    
    if choice.isdigit() and 1 <= int(choice) <= len(scenarios):
        idx = int(choice) - 1
        scenario_name = list(scenarios.keys())[idx]
        scenario_data = list(scenarios.values())[idx]
        
        duration = int(input("演示时长 (秒, 默认10): ") or "10")
        run_on_ramp_demo(scenario_name, scenario_data, duration)
    else:
        print("无效选择，运行所有场景演示")
        run_all_on_ramp_scenarios()


def create_on_ramp_training_scenario():
    """创建上匝道汇入训练场景"""
    print("=== 上匝道汇入训练场景 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": 42,  # 固定种子用于可重现性
        
        # 地图配置
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSSrSS",  # 多个匝道
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        # 交通配置
        "traffic_density": 0.3,
        "traffic_mode": TrafficMode.Trigger,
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
        
        # 车辆配置
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
            "show_dest_mark": True,
            "show_side_detector": True,
            "spawn_lane_index": None,  # 将在运行时动态设置为匝道车道
            "spawn_longitude": 10.0,
            "spawn_lateral": 0.0,
            "lidar": {
                "num_lasers": 240,
                "distance": 100,
            },
            "side_detector": {
                "num_lasers": 24,
                "distance": 50,
            }
        },
    }
    
    return SafeMetaDriveEnv(config)


def run_on_ramp_training():
    """运行上匝道汇入训练"""
    print("开始上匝道汇入训练...")
    
    # 创建更简单的训练配置，减少渲染负担
    config = {
        "use_render": True,
        "manual_control": False,  # 关闭手动控制
        "start_seed": 42,
        
        # 地图配置
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSS",  # 简化为单个匝道
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        # 交通配置
        "traffic_density": 0.1,  # 降低交通密度
        "traffic_mode": TrafficMode.Trigger,
        "random_traffic": True,
        
        # 环境配置
        "horizon": 1000,  # 减少最大步数
        "accident_prob": 0.01,  # 降低事故概率
        "static_traffic_object": False,
        
        # 奖励配置
        "out_of_route_done": True,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "cost_to_reward": True,
        
        # 车辆配置
        "vehicle_config": {
            "show_lidar": False,  # 关闭一些传感器以减少负担
            "show_navi_mark": True,
            "show_line_to_navi_mark": False,
            "show_dest_mark": False,
            "show_side_detector": False,
            "spawn_lane_index": None,
            "spawn_longitude": 10.0,
            "spawn_lateral": 0.0,
        },
    }
    
    env = SafeMetaDriveEnv(config)
    
    try:
        print("正在初始化环境...")
        obs, info = env.reset()
        print("环境初始化完成")
        
        # 设置车辆在匝道上开始
        ramp_lane_index = find_ramp_lane_index(env)
        if ramp_lane_index:
            print(f"设置训练车辆在匝道车道: {ramp_lane_index}")
            try:
                agent = env.agent  # 获取单个代理车辆
                # 更新车辆配置
                agent.config["spawn_lane_index"] = ramp_lane_index
                
                # 获取匝道车道并计算新位置
                lane = env.engine.current_map.road_network.get_lane(ramp_lane_index)
                new_position = lane.position(agent.config["spawn_longitude"], agent.config["spawn_lateral"])
                new_heading = lane.heading_theta_at(agent.config["spawn_longitude"])
                
                # 直接设置车辆位置和朝向
                agent.set_position(new_position, height=agent.HEIGHT / 2)
                agent.set_heading_theta(new_heading)
                agent.spawn_place = new_position
                
                print("训练车辆已成功移动到匝道")
            except Exception as e:
                print(f"警告: 无法移动训练车辆到匝道: {e}")
        else:
            print("警告: 无法找到匝道车道，车辆将在默认位置开始")
        
        print("训练环境已创建")
        print("训练目标: 安全、流畅地完成上匝道汇入")
        print("训练将在1000步内完成...")
        
        step_count = 0
        total_reward = 0
        successful_merges = 0
        
        for step in range(1000):  # 减少最大步数
            # 简化的训练策略 - 修正动作格式
            if step < 200:
                action = [0.0, 0.2]  # 匝道直行
            elif step < 400:
                action = [-0.1, 0.2]  # 缓慢左转准备汇入
            elif step < 600:
                action = [-0.2, 0.2]  # 左转汇入主路
            else:
                action = [0.0, 0.3]  # 主路直行
            
            try:
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                step_count += 1
                
                # 显示训练信息
                if step % 100 == 0:
                    print(f"训练步骤 {step}: 奖励={reward:.3f}, 总奖励={total_reward:.3f}")
                    if "cost" in info:
                        print(f"  成本: {info['cost']:.3f}")
                
                if terminated or truncated:
                    print(f"训练结束: 终止={terminated}, 截断={truncated}")
                    if "crash_vehicle" in info and info["crash_vehicle"]:
                        print("原因: 车辆碰撞")
                    if "out_of_road" in info and info["out_of_road"]:
                        print("原因: 偏离道路")
                    if "arrive_dest" in info and info["arrive_dest"]:
                        print("原因: 到达目的地")
                    break
                    
            except Exception as e:
                print(f"步骤 {step} 出错: {e}")
                break
                
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"训练出错: {e}")
        successful_merges = 0
    finally:
        try:
            env.close()
            print(f"训练完成，成功汇入次数: {successful_merges}")
        except:
            print("训练完成")


def run_headless_training():
    """运行无头模式的上匝道汇入训练"""
    print("开始无头模式上匝道汇入训练...")
    
    # 创建无头模式配置
    config = {
        "use_render": False,  # 关闭渲染
        "manual_control": False,
        "start_seed": 42,
        
        # 地图配置
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSS",
            "lane_num": 3,
            "lane_width": 3.5,
        },
        
        # 交通配置
        "traffic_density": 0.1,
        "traffic_mode": TrafficMode.Trigger,
        "random_traffic": True,
        
        # 环境配置
        "horizon": 500,
        "accident_prob": 0.01,
        "static_traffic_object": False,
        
        # 奖励配置
        "out_of_route_done": True,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "cost_to_reward": True,
        
        # 车辆配置
        "vehicle_config": {
            "spawn_lane_index": None,
            "spawn_longitude": 10.0,
            "spawn_lateral": 0.0,
        },
    }
    
    env = SafeMetaDriveEnv(config)
    
    try:
        print("正在初始化无头环境...")
        obs, info = env.reset()
        print("无头环境初始化完成")
        
        # 设置车辆在匝道上开始
        ramp_lane_index = find_ramp_lane_index(env)
        if ramp_lane_index:
            print(f"设置训练车辆在匝道车道: {ramp_lane_index}")
            try:
                agent = env.agent
                agent.config["spawn_lane_index"] = ramp_lane_index
                
                lane = env.engine.current_map.road_network.get_lane(ramp_lane_index)
                new_position = lane.position(agent.config["spawn_longitude"], agent.config["spawn_lateral"])
                new_heading = lane.heading_theta_at(agent.config["spawn_longitude"])
                
                agent.set_position(new_position, height=agent.HEIGHT / 2)
                agent.set_heading_theta(new_heading)
                agent.spawn_place = new_position
                
                print("训练车辆已成功移动到匝道")
            except Exception as e:
                print(f"警告: 无法移动训练车辆到匝道: {e}")
        else:
            print("警告: 无法找到匝道车道，车辆将在默认位置开始")
        
        print("开始无头训练...")
        total_reward = 0
        successful_merges = 0
        
        for step in range(500):
            # 简化的训练策略 - 修正动作格式
            if step < 100:
                action = [0.0, 0.2]  # 匝道直行
            elif step < 200:
                action = [-0.1, 0.2]  # 缓慢左转准备汇入
            elif step < 300:
                action = [-0.2, 0.2]  # 左转汇入主路
            else:
                action = [0.0, 0.3]  # 主路直行
            
            try:
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                
                if step % 50 == 0:
                    print(f"步骤 {step}: 奖励={reward:.3f}, 总奖励={total_reward:.3f}")
                
                if terminated or truncated:
                    print(f"训练结束: 终止={terminated}, 截断={truncated}")
                    break
                    
            except Exception as e:
                print(f"步骤 {step} 出错: {e}")
                break
                
    except Exception as e:
        print(f"无头训练出错: {e}")
    finally:
        try:
            env.close()
            print(f"无头训练完成，总奖励: {total_reward:.3f}")
        except:
            print("无头训练完成")


def main():
    """主函数"""
    print("MetaDrive 上匝道汇入高速公路场景演示")
    print("=" * 70)
    
    print("选择演示模式:")
    print("1. 运行所有上匝道汇入场景")
    print("2. 选择单个场景")
    print("3. 上匝道汇入训练 (带渲染)")
    print("4. 无头模式训练 (无渲染)")
    print("5. 场景信息")
    print("6. 退出")
    
    choice = input("请输入选择 (1-6): ").strip()
    
    if choice == "1":
        run_all_on_ramp_scenarios()
    elif choice == "2":
        run_single_on_ramp_scenario()
    elif choice == "3":
        run_on_ramp_training()
    elif choice == "4":
        run_headless_training()
    elif choice == "5":
        scenarios = create_on_ramp_scenarios()
        print("上匝道汇入场景信息:")
        for name, data in scenarios.items():
            print(f"\n场景: {name}")
            print(f"描述: {data['description']}")
            print(f"地图配置: {data['config'].get('map_config', {})}")
            print(f"交通密度: {data['config'].get('traffic_density', 0.2)}")
            print("-" * 40)
    elif choice == "6":
        print("退出演示")
    else:
        print("无效选择，运行所有场景演示")
        run_all_on_ramp_scenarios()


if __name__ == "__main__":
    main()
