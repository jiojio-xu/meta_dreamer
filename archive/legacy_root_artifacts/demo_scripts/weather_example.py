#!/usr/bin/env python
"""
MetaDrive天气配置示例
这个脚本展示了如何配置不同的天气条件
"""
import random
from metadrive import MetaDriveEnv

def run_with_weather_config():
    """运行带天气配置的MetaDrive环境"""
    
    # 基础配置
    config = dict(
        use_render=True,
        manual_control=True,
        traffic_density=0.1,
        num_scenarios=1,
        start_seed=random.randint(0, 1000),
        map=4,  # 使用4个block的地图
        window_size=(1200, 800),
        
        # 启用渲染管道以获得高级天气效果
        render_pipeline=True,
        
        # 天气和时间配置
        daytime="14:30",  # 设置时间，影响光照
        shadow_range=100,  # 阴影范围
        
        # 车辆配置
        vehicle_config=dict(
            show_lidar=True, 
            show_navi_mark=False, 
            show_line_to_navi_mark=False
        ),
    )
    
    print("启动MetaDrive环境，天气配置：")
    print(f"- 时间: {config['daytime']}")
    print(f"- 阴影范围: {config['shadow_range']}米")
    print(f"- 渲染管道: {'启用' if config['render_pipeline'] else '禁用'}")
    print("\n控制说明:")
    print("- W/A/S/D: 控制车辆")
    print("- ESC: 退出")
    print("- 天气效果通过渲染管道自动应用")
    
    env = MetaDriveEnv(config)
    
    try:
        obs, _ = env.reset()
        print(f"\n环境已启动！观察空间形状: {obs.shape}")
        
        # 运行环境
        for i in range(10000):
            # 使用随机动作或手动控制
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                print(f"Episode结束，步数: {i}")
                break
                
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        env.close()
        print("环境已关闭")

def run_different_weather_conditions():
    """展示不同天气条件的配置"""
    
    weather_configs = [
        {
            "name": "晴天",
            "config": {
                "daytime": "12:00",
                "render_pipeline": True,
                "shadow_range": 150,
            }
        },
        {
            "name": "黄昏",
            "config": {
                "daytime": "18:30", 
                "render_pipeline": True,
                "shadow_range": 80,
            }
        },
        {
            "name": "夜晚",
            "config": {
                "daytime": "22:00",
                "render_pipeline": True, 
                "shadow_range": 50,
            }
        },
        {
            "name": "雾天",
            "config": {
                "daytime": "08:00",
                "render_pipeline": True,
                "shadow_range": 30,
                # 注意：雾天效果需要额外的渲染管道配置
            }
        }
    ]
    
    print("可用的天气配置:")
    for i, weather in enumerate(weather_configs, 1):
        print(f"{i}. {weather['name']}: {weather['config']['daytime']}")
    
    choice = input("\n选择天气条件 (1-4): ")
    try:
        choice_idx = int(choice) - 1
        if 0 <= choice_idx < len(weather_configs):
            selected_weather = weather_configs[choice_idx]
            print(f"\n选择了: {selected_weather['name']}")
            
            # 基础配置
            base_config = dict(
                use_render=True,
                manual_control=True,
                traffic_density=0.1,
                num_scenarios=1,
                start_seed=random.randint(0, 1000),
                map=4,
                window_size=(1200, 800),
                vehicle_config=dict(
                    show_lidar=True,
                    show_navi_mark=False,
                    show_line_to_navi_mark=False
                ),
            )
            
            # 应用天气配置
            base_config.update(selected_weather['config'])
            
            env = MetaDriveEnv(base_config)
            try:
                obs, _ = env.reset()
                print(f"环境已启动！天气: {selected_weather['name']}")
                print("按任意键开始驾驶...")
                input()
                
                for i in range(10000):
                    action = env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                        
            finally:
                env.close()
        else:
            print("无效选择")
    except ValueError:
        print("请输入有效数字")

if __name__ == "__main__":
    print("MetaDrive天气配置示例")
    print("=" * 50)
    
    mode = input("选择模式:\n1. 默认天气配置\n2. 选择不同天气条件\n请输入 (1 或 2): ")
    
    if mode == "1":
        run_with_weather_config()
    elif mode == "2":
        run_different_weather_conditions()
    else:
        print("无效选择，使用默认配置")
        run_with_weather_config()
