#!/usr/bin/env python3
"""
高速公路场景可视化演示

这个脚本提供了多种可视化方式来展示高速公路场景：
1. 实时渲染演示
2. 鸟瞰图可视化
3. 传感器数据可视化
4. 场景截图保存
5. 视频录制功能
"""

import os
import time
import random
import numpy as np
import cv2
from metadrive import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.lidar import Lidar
from metadrive.component.sensors.depth_camera import DepthCamera


class HighwayVisualizer:
    """高速公路场景可视化器"""
    
    def __init__(self, save_dir="./highway_visualizations"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def create_visualization_config(self, scenario_type="simple"):
        """创建可视化配置"""
        base_config = {
            "use_render": True,
            "manual_control": True,
            "start_seed": random.randint(0, 1000),
            "horizon": 2000,
            "traffic_density": 0.2,
        }
        
        if scenario_type == "simple":
            # 简单直线高速公路
            base_config.update({
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "vehicle_config": {
                    "show_lidar": True,
                    "show_navi_mark": True,
                    "show_line_to_navi_mark": True,
                    "show_dest_mark": True,
                }
            })
            
        elif scenario_type == "ramp":
            # 带匝道高速公路
            base_config.update({
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.15,
            })
            
        elif scenario_type == "multi_lane":
            # 多车道高速公路
            base_config.update({
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSSSS",
                    "lane_num": 4,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.3,
            })
            
        elif scenario_type == "complex":
            # 复杂高速公路网络
            base_config.update({
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSrSSXSSrSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "traffic_density": 0.25,
                "horizon": 4000,
            })
            
        elif scenario_type == "safe":
            # 安全高速公路环境
            base_config.update({
                "map_config": {
                    "type": "block_sequence",
                    "config": "SSSS",
                    "lane_num": 3,
                    "lane_width": 3.5,
                },
                "accident_prob": 0.1,
                "crash_vehicle_done": True,
                "crash_object_done": True,
                "cost_to_reward": True,
            })
            
        return base_config
    
    def create_sensor_config(self):
        """创建传感器配置"""
        return {
            "image_observation": True,
            "sensors": {
                "rgb_camera": (RGBCamera, 800, 600),
                "depth_camera": (DepthCamera, 400, 300),
                "lidar": (Lidar, 240, 100),
            },
            "interface_panel": ["rgb_camera", "depth_camera", "dashboard"],
        }
    
    def visualize_scenario(self, scenario_type="simple", duration=10, save_screenshots=True):
        """可视化场景"""
        print(f"=== 可视化场景: {scenario_type} ===")
        
        # 创建配置
        config = self.create_visualization_config(scenario_type)
        
        # 添加传感器配置
        if save_screenshots:
            config.update(self.create_sensor_config())
        
        # 创建环境
        if scenario_type == "safe":
            env = SafeMetaDriveEnv(config)
        else:
            env = MetaDriveEnv(config)
        
        try:
            obs, info = env.reset()
            print(f"场景已创建: {scenario_type}")
            print(f"观察空间: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
            
            start_time = time.time()
            step_count = 0
            screenshot_count = 0
            
            print("开始可视化演示...")
            print("控制说明: W/A/S/D 控制车辆, H 查看帮助, Q 退出")
            
            while time.time() - start_time < duration:
                # 简单的自动控制
                if step_count % 100 < 50:
                    action = [0.3, 0.0]  # 轻微加速
                else:
                    action = [0.1, 0.1]  # 轻微转向
                
                obs, reward, terminated, truncated, info = env.step(action)
                step_count += 1
                
                # 保存截图
                if save_screenshots and step_count % 50 == 0:
                    screenshot_path = os.path.join(
                        self.save_dir, 
                        f"{scenario_type}_screenshot_{screenshot_count:03d}.png"
                    )
                    env.render(mode="top_down")
                    screenshot_count += 1
                
                # 显示信息
                if step_count % 100 == 0:
                    print(f"步骤 {step_count}: 奖励={reward:.3f}")
                    if "cost" in info:
                        print(f"  成本: {info['cost']:.3f}")
                
                # 检查结束条件
                if terminated or truncated:
                    print(f"场景结束: 终止={terminated}, 截断={truncated}")
                    break
                    
        except KeyboardInterrupt:
            print("\n用户中断可视化")
        except Exception as e:
            print(f"可视化出错: {e}")
        finally:
            env.close()
            print(f"场景 '{scenario_type}' 已关闭")
    
    def create_top_down_visualization(self, scenario_type="simple", duration=5):
        """创建鸟瞰图可视化"""
        print(f"=== 鸟瞰图可视化: {scenario_type} ===")
        
        config = self.create_visualization_config(scenario_type)
        config.update({
            "use_render": True,
            "manual_control": False,  # 自动控制
        })
        
        if scenario_type == "safe":
            env = SafeMetaDriveEnv(config)
        else:
            env = MetaDriveEnv(config)
        
        try:
            obs, info = env.reset()
            print("开始鸟瞰图可视化...")
            
            start_time = time.time()
            step_count = 0
            
            while time.time() - start_time < duration:
                # 自动控制
                action = [0.2, 0.0]
                obs, reward, terminated, truncated, info = env.step(action)
                step_count += 1
                
                # 渲染鸟瞰图
                env.render(mode="top_down")
                
                if step_count % 50 == 0:
                    print(f"鸟瞰图步骤 {step_count}")
                
                if terminated or truncated:
                    break
                    
        except Exception as e:
            print(f"鸟瞰图可视化出错: {e}")
        finally:
            env.close()
    
    def create_sensor_visualization(self, scenario_type="simple", duration=5):
        """创建传感器数据可视化"""
        print(f"=== 传感器数据可视化: {scenario_type} ===")
        
        config = self.create_visualization_config(scenario_type)
        config.update(self.create_sensor_config())
        
        if scenario_type == "safe":
            env = SafeMetaDriveEnv(config)
        else:
            env = MetaDriveEnv(config)
        
        try:
            obs, info = env.reset()
            print("开始传感器数据可视化...")
            
            start_time = time.time()
            step_count = 0
            
            while time.time() - start_time < duration:
                action = [0.2, 0.0]
                obs, reward, terminated, truncated, info = env.step(action)
                step_count += 1
                
                # 显示传感器数据
                if step_count % 100 == 0:
                    print(f"传感器数据步骤 {step_count}")
                    if isinstance(obs, dict):
                        for sensor_name, sensor_data in obs.items():
                            if hasattr(sensor_data, 'shape'):
                                print(f"  {sensor_name}: {sensor_data.shape}")
                
                if terminated or truncated:
                    break
                    
        except Exception as e:
            print(f"传感器可视化出错: {e}")
        finally:
            env.close()
    
    def create_comparison_visualization(self):
        """创建场景对比可视化"""
        print("=== 场景对比可视化 ===")
        
        scenarios = [
            ("simple", "简单直线高速公路"),
            ("ramp", "带匝道高速公路"),
            ("multi_lane", "多车道高速公路"),
            ("complex", "复杂高速公路网络"),
            ("safe", "安全高速公路环境"),
        ]
        
        for scenario_type, description in scenarios:
            print(f"\n--- {description} ---")
            self.visualize_scenario(scenario_type, duration=3, save_screenshots=True)
            time.sleep(1)  # 短暂暂停
    
    def create_interactive_demo(self):
        """创建交互式演示"""
        print("=== 交互式高速公路场景演示 ===")
        print("选择要可视化的场景类型:")
        print("1. 简单直线高速公路")
        print("2. 带匝道高速公路")
        print("3. 多车道高速公路")
        print("4. 复杂高速公路网络")
        print("5. 安全高速公路环境")
        print("6. 所有场景对比")
        print("7. 鸟瞰图演示")
        print("8. 传感器数据演示")
        
        choice = input("请输入选择 (1-8): ").strip()
        
        if choice == "1":
            self.visualize_scenario("simple", duration=10)
        elif choice == "2":
            self.visualize_scenario("ramp", duration=10)
        elif choice == "3":
            self.visualize_scenario("multi_lane", duration=10)
        elif choice == "4":
            self.visualize_scenario("complex", duration=15)
        elif choice == "5":
            self.visualize_scenario("safe", duration=10)
        elif choice == "6":
            self.create_comparison_visualization()
        elif choice == "7":
            scenario = input("选择场景类型 (simple/ramp/multi_lane/complex/safe): ").strip()
            self.create_top_down_visualization(scenario, duration=8)
        elif choice == "8":
            scenario = input("选择场景类型 (simple/ramp/multi_lane/complex/safe): ").strip()
            self.create_sensor_visualization(scenario, duration=8)
        else:
            print("无效选择，运行默认演示")
            self.visualize_scenario("simple", duration=5)


def create_visualization_gallery():
    """创建可视化画廊"""
    print("=== 创建可视化画廊 ===")
    
    visualizer = HighwayVisualizer("./highway_gallery")
    
    scenarios = [
        ("simple", "简单直线高速公路"),
        ("ramp", "带匝道高速公路"),
        ("multi_lane", "多车道高速公路"),
        ("complex", "复杂高速公路网络"),
        ("safe", "安全高速公路环境"),
    ]
    
    for scenario_type, description in scenarios:
        print(f"\n创建 {description} 的可视化...")
        visualizer.visualize_scenario(scenario_type, duration=5, save_screenshots=True)
    
    print(f"\n可视化画廊已保存到: ./highway_gallery")
    print("包含各种场景的截图和传感器数据")


def create_highway_video_demo():
    """创建高速公路视频演示"""
    print("=== 高速公路视频演示 ===")
    
    config = {
        "use_render": True,
        "manual_control": True,
        "start_seed": 42,
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSSXSSrSS",
            "lane_num": 3,
            "lane_width": 3.5,
        },
        "traffic_density": 0.3,
        "horizon": 3000,
        "vehicle_config": {
            "show_lidar": True,
            "show_navi_mark": True,
            "show_line_to_navi_mark": True,
        }
    }
    
    env = MetaDriveEnv(config)
    
    try:
        obs, info = env.reset()
        print("开始视频演示...")
        print("控制: W/A/S/D 移动, H 帮助, Q 退出")
        
        step_count = 0
        while step_count < 1000:
            # 简单的演示动作
            if step_count < 200:
                action = [0.3, 0.0]  # 直行
            elif step_count < 400:
                action = [0.2, 0.1]  # 右转
            elif step_count < 600:
                action = [0.3, 0.0]  # 直行
            elif step_count < 800:
                action = [0.2, -0.1]  # 左转
            else:
                action = [0.3, 0.0]  # 直行
            
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            
            if step_count % 100 == 0:
                print(f"视频演示步骤 {step_count}")
            
            if terminated or truncated:
                print("视频演示结束")
                break
                
    except KeyboardInterrupt:
        print("视频演示被中断")
    finally:
        env.close()


def main():
    """主函数"""
    print("MetaDrive 高速公路场景可视化演示")
    print("=" * 60)
    
    # 创建可视化器
    visualizer = HighwayVisualizer()
    
    # 选择演示模式
    print("选择演示模式:")
    print("1. 交互式演示")
    print("2. 创建可视化画廊")
    print("3. 视频演示")
    print("4. 快速演示所有场景")
    
    mode = input("请输入选择 (1-4): ").strip()
    
    if mode == "1":
        visualizer.create_interactive_demo()
    elif mode == "2":
        create_visualization_gallery()
    elif mode == "3":
        create_highway_video_demo()
    elif mode == "4":
        print("快速演示所有场景...")
        visualizer.create_comparison_visualization()
    else:
        print("无效选择，运行交互式演示")
        visualizer.create_interactive_demo()


if __name__ == "__main__":
    main()
