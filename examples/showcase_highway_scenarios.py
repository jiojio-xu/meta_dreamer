#!/usr/bin/env python3
"""
高速公路场景展示

这个脚本专门用于展示各种高速公路场景的效果，包括：
- 场景概览
- 实时渲染
- 场景对比
- 效果展示
"""

import random
import time
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv


class HighwayShowcase:
    """高速公路场景展示器"""
    
    def __init__(self):
        self.scenarios = self._create_showcase_scenarios()
    
    def _create_showcase_scenarios(self):
        """创建展示场景"""
        return {
            "基础直线高速公路": {
                "config": {
                    "map_config": {
                        "type": "block_sequence",
                        "config": "SSSS",
                        "lane_num": 3,
                        "lane_width": 3.5,
                    },
                    "traffic_density": 0.2,
                    "description": "标准的3车道直线高速公路，适合基础驾驶训练"
                },
                "demo_actions": [
                    ([0.3, 0.0], 50),   # 直行
                    ([0.2, 0.1], 30),   # 右转
                    ([0.3, 0.0], 50),   # 直行
                    ([0.2, -0.1], 30),  # 左转
                    ([0.3, 0.0], 40),   # 直行
                ]
            },
            
            "匝道高速公路": {
                "config": {
                    "map_config": {
                        "type": "block_sequence",
                        "config": "SSrSS",
                        "lane_num": 3,
                        "lane_width": 3.5,
                    },
                    "traffic_density": 0.15,
                    "description": "包含入口匝道的高速公路，训练变道和汇入技能"
                },
                "demo_actions": [
                    ([0.3, 0.0], 40),   # 直行
                    ([0.2, 0.2], 20),   # 右转进入匝道
                    ([0.3, 0.0], 30),   # 匝道直行
                    ([0.2, -0.2], 20),  # 左转汇入主路
                    ([0.3, 0.0], 50),   # 主路直行
                ]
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
                    "description": "4车道高速公路，高密度交通环境，训练车道选择"
                },
                "demo_actions": [
                    ([0.3, 0.0], 40),   # 直行
                    ([0.2, 0.3], 20),   # 右变道
                    ([0.3, 0.0], 30),   # 直行
                    ([0.2, -0.3], 20),  # 左变道
                    ([0.3, 0.0], 40),   # 直行
                ]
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
                    "description": "包含匝道和交叉口的复杂高速公路网络"
                },
                "demo_actions": [
                    ([0.3, 0.0], 30),   # 直行
                    ([0.2, 0.2], 20),   # 右转进入匝道
                    ([0.3, 0.0], 25),   # 匝道直行
                    ([0.2, -0.2], 20),  # 左转汇入主路
                    ([0.3, 0.0], 30),   # 主路直行
                    ([0.2, 0.1], 15),   # 轻微右转
                    ([0.3, 0.0], 30),   # 直行
                ]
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
                    "description": "包含安全约束的高速公路环境，适合安全驾驶训练"
                },
                "demo_actions": [
                    ([0.2, 0.0], 40),   # 谨慎直行
                    ([0.1, 0.1], 20),   # 轻微右转
                    ([0.2, 0.0], 30),   # 直行
                    ([0.1, -0.1], 20),  # 轻微左转
                    ([0.2, 0.0], 40),   # 直行
                ]
            }
        }
    
    def showcase_scenario(self, scenario_name, duration=10):
        """展示单个场景"""
        if scenario_name not in self.scenarios:
            print(f"场景 '{scenario_name}' 不存在")
            return
        
        scenario = self.scenarios[scenario_name]
        config = scenario["config"]
        demo_actions = scenario["demo_actions"]
        
        print(f"\n{'='*60}")
        print(f"展示场景: {scenario_name}")
        print(f"描述: {config.get('description', '无描述')}")
        print(f"{'='*60}")
        
        # 创建环境配置
        env_config = {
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
        env_config.update(config)
        
        # 创建环境
        if "accident_prob" in config:
            env = SafeMetaDriveEnv(env_config)
        else:
            env = MetaDriveEnv(env_config)
        
        try:
            obs, info = env.reset()
            print(f"场景已创建，观察空间: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
            print("开始场景展示...")
            
            start_time = time.time()
            step_count = 0
            total_reward = 0
            action_index = 0
            
            while time.time() - start_time < duration:
                # 使用预定义的动作序列
                if action_index < len(demo_actions):
                    action, steps = demo_actions[action_index]
                    if step_count % steps == 0:
                        action_index = (action_index + 1) % len(demo_actions)
                else:
                    action = [0.3, 0.0]  # 默认直行
                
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
            print("\n展示被用户中断")
        except Exception as e:
            print(f"展示出错: {e}")
        finally:
            env.close()
            print(f"场景 '{scenario_name}' 展示结束")
    
    def showcase_all_scenarios(self):
        """展示所有场景"""
        print("MetaDrive 高速公路场景展示")
        print("=" * 60)
        
        for scenario_name in self.scenarios.keys():
            self.showcase_scenario(scenario_name, duration=8)
            time.sleep(1)  # 短暂暂停
    
    def compare_scenarios(self, scenario_names):
        """对比多个场景"""
        print(f"对比场景: {', '.join(scenario_names)}")
        print("=" * 60)
        
        for scenario_name in scenario_names:
            if scenario_name in self.scenarios:
                self.showcase_scenario(scenario_name, duration=5)
            else:
                print(f"场景 '{scenario_name}' 不存在")
    
    def interactive_showcase(self):
        """交互式展示"""
        print("MetaDrive 高速公路场景交互式展示")
        print("=" * 60)
        
        while True:
            print("\n选择展示模式:")
            print("1. 展示所有场景")
            print("2. 选择单个场景")
            print("3. 对比场景")
            print("4. 场景信息")
            print("5. 退出")
            
            choice = input("请输入选择 (1-5): ").strip()
            
            if choice == "1":
                self.showcase_all_scenarios()
            elif choice == "2":
                self._select_single_scenario()
            elif choice == "3":
                self._compare_scenarios()
            elif choice == "4":
                self._show_scenario_info()
            elif choice == "5":
                print("退出展示")
                break
            else:
                print("无效选择，请重新输入")
    
    def _select_single_scenario(self):
        """选择单个场景"""
        print("可用的高速公路场景:")
        for i, scenario_name in enumerate(self.scenarios.keys(), 1):
            print(f"{i}. {scenario_name}")
        
        choice = input("选择场景 (输入数字): ").strip()
        
        if choice.isdigit() and 1 <= int(choice) <= len(self.scenarios):
            idx = int(choice) - 1
            scenario_name = list(self.scenarios.keys())[idx]
            duration = int(input("展示时长 (秒, 默认8): ") or "8")
            self.showcase_scenario(scenario_name, duration)
        else:
            print("无效选择")
    
    def _compare_scenarios(self):
        """对比场景"""
        print("可用的高速公路场景:")
        for i, scenario_name in enumerate(self.scenarios.keys(), 1):
            print(f"{i}. {scenario_name}")
        
        choices = input("选择要对比的场景 (用逗号分隔, 如 1,2,3): ").strip()
        
        try:
            indices = [int(x.strip()) - 1 for x in choices.split(',')]
            scenario_names = [list(self.scenarios.keys())[i] for i in indices]
            self.compare_scenarios(scenario_names)
        except (ValueError, IndexError):
            print("无效选择")
    
    def _show_scenario_info(self):
        """显示场景信息"""
        print("高速公路场景信息")
        print("=" * 60)
        
        for scenario_name, scenario in self.scenarios.items():
            config = scenario["config"]
            print(f"\n场景: {scenario_name}")
            print(f"描述: {config.get('description', '无描述')}")
            print(f"地图配置: {config.get('map_config', {})}")
            print(f"交通密度: {config.get('traffic_density', 0.2)}")
            if 'accident_prob' in config:
                print(f"事故概率: {config.get('accident_prob', 0.0)}")
            print("-" * 40)


def main():
    """主函数"""
    showcase = HighwayShowcase()
    
    print("MetaDrive 高速公路场景展示")
    print("=" * 60)
    
    mode = input("选择模式 (1: 所有场景, 2: 单个场景, 3: 交互式, 4: 场景信息): ").strip()
    
    if mode == "1":
        showcase.showcase_all_scenarios()
    elif mode == "2":
        showcase._select_single_scenario()
    elif mode == "3":
        showcase.interactive_showcase()
    elif mode == "4":
        showcase._show_scenario_info()
    else:
        print("无效选择，运行交互式展示")
        showcase.interactive_showcase()


if __name__ == "__main__":
    main()
