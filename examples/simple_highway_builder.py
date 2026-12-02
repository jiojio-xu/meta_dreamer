#!/usr/bin/env python3
"""
简单高速公路场景构建器

这个工具提供了简单易用的接口来创建各种高速公路场景。
"""

import random
from metadrive import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv


class HighwayBuilder:
    """高速公路场景构建器"""
    
    def __init__(self):
        self.config = {
            "use_render": True,
            "manual_control": True,
            "start_seed": random.randint(0, 1000),
        }
    
    def set_basic_config(self, use_render=True, manual_control=True, seed=None):
        """设置基本配置"""
        self.config.update({
            "use_render": use_render,
            "manual_control": manual_control,
            "start_seed": seed or random.randint(0, 1000),
        })
        return self
    
    def create_straight_highway(self, length=4, lanes=3, width=3.5):
        """创建直线高速公路"""
        self.config["map_config"] = {
            "type": "block_sequence",
            "config": "S" * length,  # 重复S创建直线
            "lane_num": lanes,
            "lane_width": width,
        }
        return self
    
    def create_highway_with_ramps(self, straight_sections=2, ramps=1):
        """创建带匝道的高速公路"""
        # 创建模式: 直线段 + 匝道 + 直线段
        pattern = "S" * straight_sections + "r" * ramps + "S" * straight_sections
        self.config["map_config"] = {
            "type": "block_sequence",
            "config": pattern,
            "lane_num": 3,
            "lane_width": 3.5,
        }
        return self
    
    def create_complex_highway(self, pattern="SSrSSXSSrSS"):
        """创建复杂高速公路网络"""
        self.config["map_config"] = {
            "type": "block_sequence",
            "config": pattern,
            "lane_num": 3,
            "lane_width": 3.5,
        }
        return self
    
    def set_traffic(self, density=0.2, mode="Trigger", random_traffic=True):
        """设置交通配置"""
        self.config.update({
            "traffic_density": density,
            "traffic_mode": mode,
            "random_traffic": random_traffic,
        })
        return self
    
    def set_environment(self, horizon=2000, accident_prob=0.0):
        """设置环境配置"""
        self.config.update({
            "horizon": horizon,
            "accident_prob": accident_prob,
        })
        return self
    
    def set_vehicle_config(self, show_lidar=True, show_navi=True, lidar_distance=100):
        """设置车辆配置"""
        self.config["vehicle_config"] = {
            "show_lidar": show_lidar,
            "show_navi_mark": show_navi,
            "show_line_to_navi_mark": show_navi,
            "lidar": {
                "num_lasers": 240,
                "distance": lidar_distance,
            }
        }
        return self
    
    def make_safe_environment(self):
        """转换为安全环境（包含成本函数）"""
        self.config.update({
            "accident_prob": 0.1,
            "crash_vehicle_done": True,
            "crash_object_done": True,
            "cost_to_reward": True,
        })
        return SafeMetaDriveEnv(self.config)
    
    def build(self):
        """构建环境"""
        return MetaDriveEnv(self.config)


def create_highway_examples():
    """创建各种高速公路场景示例"""
    
    print("=== 高速公路场景构建器示例 ===\n")
    
    # 1. 简单直线高速公路
    print("1. 简单直线高速公路")
    env1 = (HighwayBuilder()
            .set_basic_config()
            .create_straight_highway(length=5, lanes=3)
            .set_traffic(density=0.2)
            .set_vehicle_config()
            .build())
    
    # 2. 带匝道高速公路
    print("2. 带匝道高速公路")
    env2 = (HighwayBuilder()
            .set_basic_config()
            .create_highway_with_ramps(straight_sections=2, ramps=1)
            .set_traffic(density=0.15)
            .set_environment(horizon=3000)
            .build())
    
    # 3. 多车道高速公路
    print("3. 多车道高速公路")
    env3 = (HighwayBuilder()
            .set_basic_config()
            .create_straight_highway(length=6, lanes=4)
            .set_traffic(density=0.3)
            .set_vehicle_config(lidar_distance=150)
            .build())
    
    # 4. 复杂高速公路网络
    print("4. 复杂高速公路网络")
    env4 = (HighwayBuilder()
            .set_basic_config()
            .create_complex_highway("SSrSSXSSrSS")
            .set_traffic(density=0.25)
            .set_environment(horizon=4000)
            .build())
    
    # 5. 安全高速公路环境
    print("5. 安全高速公路环境")
    env5 = (HighwayBuilder()
            .set_basic_config()
            .create_straight_highway(length=4, lanes=3)
            .set_traffic(density=0.2)
            .set_environment(horizon=2000)
            .make_safe_environment())
    
    return [env1, env2, env3, env4, env5]


def run_highway_demo(env, name, max_steps=500):
    """运行高速公路演示"""
    print(f"\n运行场景: {name}")
    print("控制: W/A/S/D 移动, H 帮助, Q 退出")
    
    try:
        obs, info = env.reset()
        print(f"观察空间: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        
        for step in range(max_steps):
            # 简单的前进动作
            action = [0.5, 0.0]  # 轻微加速，不转向
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            if step % 100 == 0:
                print(f"步骤 {step}: 奖励={reward:.3f}")
                if "cost" in info:
                    print(f"  成本: {info['cost']:.3f}")
            
            if terminated or truncated:
                print(f"场景结束: 终止={terminated}, 截断={truncated}")
                break
                
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"运行出错: {e}")
    finally:
        env.close()
        print(f"场景 '{name}' 已关闭")


def interactive_highway_builder():
    """交互式高速公路构建器"""
    print("=== 交互式高速公路构建器 ===")
    print("选择要创建的高速公路类型:")
    print("1. 简单直线高速公路")
    print("2. 带匝道高速公路")
    print("3. 多车道高速公路")
    print("4. 复杂高速公路网络")
    print("5. 安全高速公路环境")
    print("6. 自定义配置")
    
    choice = input("请输入选择 (1-6): ").strip()
    
    builder = HighwayBuilder().set_basic_config()
    
    if choice == "1":
        length = int(input("直线长度 (默认4): ") or "4")
        lanes = int(input("车道数 (默认3): ") or "3")
        density = float(input("交通密度 (默认0.2): ") or "0.2")
        
        env = (builder
               .create_straight_highway(length=length, lanes=lanes)
               .set_traffic(density=density)
               .set_vehicle_config()
               .build())
        
        run_highway_demo(env, "简单直线高速公路")
        
    elif choice == "2":
        straight = int(input("直线段数 (默认2): ") or "2")
        ramps = int(input("匝道数 (默认1): ") or "1")
        density = float(input("交通密度 (默认0.15): ") or "0.15")
        
        pattern = "S" * straight + "r" * ramps + "S" * straight
        env = (builder
               .create_highway_with_ramps(straight_sections=straight, ramps=ramps)
               .set_traffic(density=density)
               .set_environment(horizon=3000)
               .build())
        
        run_highway_demo(env, "带匝道高速公路")
        
    elif choice == "3":
        length = int(input("直线长度 (默认6): ") or "6")
        lanes = int(input("车道数 (默认4): ") or "4")
        density = float(input("交通密度 (默认0.3): ") or "0.3")
        
        env = (builder
               .create_straight_highway(length=length, lanes=lanes)
               .set_traffic(density=density)
               .set_vehicle_config(lidar_distance=150)
               .build())
        
        run_highway_demo(env, "多车道高速公路")
        
    elif choice == "4":
        pattern = input("块序列模式 (默认SSrSSXSSrSS): ") or "SSrSSXSSrSS"
        density = float(input("交通密度 (默认0.25): ") or "0.25")
        
        env = (builder
               .create_complex_highway(pattern)
               .set_traffic(density=density)
               .set_environment(horizon=4000)
               .build())
        
        run_highway_demo(env, "复杂高速公路网络")
        
    elif choice == "5":
        length = int(input("直线长度 (默认4): ") or "4")
        density = float(input("交通密度 (默认0.2): ") or "0.2")
        
        env = (builder
               .create_straight_highway(length=length)
               .set_traffic(density=density)
               .set_environment(horizon=2000)
               .make_safe_environment())
        
        run_highway_demo(env, "安全高速公路环境")
        
    elif choice == "6":
        print("自定义配置模式")
        pattern = input("块序列 (默认SSSS): ") or "SSSS"
        lanes = int(input("车道数 (默认3): ") or "3")
        width = float(input("车道宽度 (默认3.5): ") or "3.5")
        density = float(input("交通密度 (默认0.2): ") or "0.2")
        horizon = int(input("最大步数 (默认2000): ") or "2000")
        
        env = (builder
               .create_complex_highway(pattern)
               .set_traffic(density=density)
               .set_environment(horizon=horizon)
               .set_vehicle_config()
               .build())
        
        run_highway_demo(env, "自定义高速公路")
    
    else:
        print("无效选择")


def main():
    """主函数"""
    print("MetaDrive 高速公路场景构建器")
    print("=" * 50)
    
    mode = input("选择模式 (1: 示例演示, 2: 交互式构建): ").strip()
    
    if mode == "1":
        # 运行示例演示
        envs = create_highway_examples()
        names = [
            "简单直线高速公路",
            "带匝道高速公路", 
            "多车道高速公路",
            "复杂高速公路网络",
            "安全高速公路环境"
        ]
        
        for env, name in zip(envs, names):
            run_highway_demo(env, name, max_steps=300)
            
    elif mode == "2":
        # 交互式构建
        interactive_highway_builder()
        
    else:
        print("无效模式，运行示例演示")
        envs = create_highway_examples()
        for env, name in zip(envs, ["示例1", "示例2", "示例3", "示例4", "示例5"]):
            run_highway_demo(env, name, max_steps=200)


if __name__ == "__main__":
    main()
