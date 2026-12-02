#!/usr/bin/env python3
"""
简单的上匝道测试 - 最小化配置
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_simple_ramp():
    """最简单的上匝道测试"""
    print("开始简单上匝道测试...")
    
    try:
        from metadrive import MetaDriveEnv
        
        # 最简单的配置
        config = {
            "use_render": True,  # 关闭渲染避免卡住
            "manual_control": False,
            "start_seed": 42,
            "horizon": 200,  # 很短的测试
            "map_config": {
                "type": "block_sequence",
                "config": "SSrSS",  # 主路-匝道-主路
                "lane_num": 3,
                "lane_width": 3.5,
            },
            "traffic_density": 0.0,  # 无交通车辆
            "vehicle_config": {
                "spawn_lane_index": None,
                "spawn_longitude": 10.0,
                "spawn_lateral": 0.0,
            }
        }
        
        print("创建环境...")
        env = MetaDriveEnv(config)
        
        print("重置环境...")
        obs, info = env.reset()
        print(f"环境重置成功，观察空间: {obs.shape if hasattr(obs, 'shape') else type(obs)}")
        
        # 尝试找到匝道车道
        print("查找匝道车道...")
        try:
            from metadrive.utils.pg.utils import get_all_lanes
            all_lanes = get_all_lanes(env.engine.current_map.road_network)
            
            ramp_lanes = []
            for lane in all_lanes:
                if hasattr(lane, 'speed_limit') and lane.speed_limit < 20:
                    # 找到车道索引
                    for from_node, to_dict in env.engine.current_map.road_network.graph.items():
                        for to_node, lanes in to_dict.items():
                            for idx, l in enumerate(lanes):
                                if l == lane:
                                    ramp_lanes.append((from_node, to_node, idx))
            
            if ramp_lanes:
                print(f"找到 {len(ramp_lanes)} 个匝道车道")
                ramp_lane_index = ramp_lanes[0]
                print(f"使用匝道车道: {ramp_lane_index}")
                
                # 移动车辆到匝道
                agent = env.agent
                agent.config["spawn_lane_index"] = ramp_lane_index
                
                lane = env.engine.current_map.road_network.get_lane(ramp_lane_index)
                new_position = lane.position(agent.config["spawn_longitude"], agent.config["spawn_lateral"])
                new_heading = lane.heading_theta_at(agent.config["spawn_longitude"])
                
                agent.set_position(new_position, height=agent.HEIGHT / 2)
                agent.set_heading_theta(new_heading)
                agent.spawn_place = new_position
                
                print("车辆已移动到匝道")
            else:
                print("未找到匝道车道，使用默认位置")
                
        except Exception as e:
            print(f"设置匝道位置时出错: {e}")
        
        print("开始简单测试...")
        total_reward = 0
        
        # 检查车辆初始状态
        agent = env.agent
        print(f"初始位置: {agent.position}")
        print(f"初始速度: {agent.speed}")
        print(f"初始朝向: {agent.heading}")
        # 检查车辆属性
        print(f"车辆类型: {type(agent)}")
        print(f"车辆可用属性: {[attr for attr in dir(agent) if not attr.startswith('_')]}")
        
        # 检查车辆是否有静态相关方法
        if hasattr(agent, 'set_static'):
            agent.set_static(False)
            print("已设置车辆为非静态状态")
        else:
            print("车辆没有静态状态设置方法")
        
        # 让物理引擎有时间初始化
        import time
        time.sleep(0.1)
        print("物理引擎初始化完成")
        
        # 尝试直接设置车辆速度来测试物理引擎
        print("尝试直接设置车辆速度...")
        try:
            agent.set_velocity([1.0, 0.0, 0.0])  # 设置X方向速度
            print("已设置车辆初始速度")
        except Exception as e:
            print(f"设置速度失败: {e}")
        
        # 运行几步来让车辆开始移动
        for i in range(5):
            obs, reward, terminated, truncated, info = env.step([0.0, 0.0])
            print(f"预热步骤 {i}: 位置={agent.position}, 速度={agent.speed}")
        
        for step in range(100):  # 测试100步
            # 修正动作格式：[steering, throttle_brake]
            action = [0.0, 0.5]  # 无转向，中等油门
            
            try:
                # 显示动作
                if step % 20 == 0:
                    print(f"步骤 {step}: 动作={action}")
                
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                
                if step % 20 == 0:
                    # 获取车辆位置信息
                    agent = env.agent
                    pos = agent.position
                    speed = agent.speed
                    print(f"  奖励={reward:.3f}, 总奖励={total_reward:.3f}")
                    print(f"  位置: ({pos[0]:.1f}, {pos[1]:.1f}), 速度: {speed:.1f} m/s")
                    
                    # 检查油门和转向状态
                    if hasattr(agent, 'throttle_brake'):
                        print(f"  油门/刹车: {agent.throttle_brake}")
                    if hasattr(agent, 'steering'):
                        print(f"  转向: {agent.steering}")
                    
                    # 检查动作是否被应用
                    if hasattr(agent, 'last_current_action'):
                        print(f"  最后动作: {agent.last_current_action}")
                    
                    # 检查车辆是否在车道上
                    if hasattr(agent, 'on_lane'):
                        print(f"  在车道上: {agent.on_lane}")
                
                if terminated or truncated:
                    print(f"测试结束: 终止={terminated}, 截断={truncated}")
                    break
                    
            except Exception as e:
                print(f"步骤 {step} 出错: {e}")
                break
        
        print(f"测试完成，总奖励: {total_reward:.3f}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        try:
            env.close()
            print("环境已关闭")
        except:
            pass

if __name__ == "__main__":
    test_simple_ramp()
