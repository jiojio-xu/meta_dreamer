#!/usr/bin/env python3
"""
快速PPO训练脚本 - 上匝道汇入任务
简化版本，适合快速测试和训练
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from collections import deque
import time
import matplotlib.pyplot as plt
import json
from datetime import datetime

from metadrive.envs.metadrive_env import MetaDriveEnv


class SimplePPO(nn.Module):
    """简化的PPO网络"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(SimplePPO, self).__init__()
        
        # 共享网络
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Actor
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.ones(action_dim) * -0.5)  # 初始化较小的标准差
        
        # Critic
        self.critic = nn.Linear(hidden_dim, 1)
    
    def forward(self, state):
        features = self.shared(state)
        action_mean = self.actor_mean(features)
        action_std = torch.exp(self.actor_log_std)
        value = self.critic(features)
        return action_mean, action_std, value


def create_training_env():
    """创建上匝道汇入训练环境"""
    config = {
        "use_render": False,  # 训练时不渲染
        "manual_control": False,
        "start_seed": 42,  # 与simple_ramp_test.py相同
        "horizon": 1000,  # 适中的episode长度
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSS",  # 主路-匝道-主路，与simple_ramp_test.py相同
            "lane_num": 3,
            "lane_width": 3.5,
        },
        "traffic_density": 0.1,  # 少量交通车辆
        "vehicle_config": {
            "spawn_lane_index": None,  # 将在运行时设置为匝道
            "spawn_longitude": 10.0,
            "spawn_lateral": 0.0,
        },
        "crash_vehicle_penalty": -10.0,
        "out_of_road_penalty": -5.0,
        "success_reward": 20.0,
        "use_lateral_reward": True,  # 启用横向奖励
    }
    return MetaDriveEnv(config)


def find_ramp_lane(env):
    """找到匝道车道 - 使用与simple_ramp_test.py相同的方法"""
    try:
        from metadrive.utils.pg.utils import get_all_lanes
        all_lanes = get_all_lanes(env.engine.current_map.road_network)
        print(f"找到所有车道数量: {len(all_lanes)}")
        
        # all_lanes 是车道对象列表，不是ID列表
        # 寻找速度限制较低的车道（通常是匝道）
        for lane in all_lanes:
            try:
                if hasattr(lane, 'speed_limit') and lane.speed_limit < 25:
                    print(f"找到匝道车道: {lane}, 速度限制: {lane.speed_limit}")
                    return lane
            except:
                continue
        
        # 如果没有找到明显的匝道，返回第一个车道
        if all_lanes:
            print(f"使用默认车道: {all_lanes[0]}")
            return all_lanes[0]
    except Exception as e:
        print(f"查找匝道时出错: {e}")
    
    return None


def setup_agent_on_ramp(env, agent):
    """设置智能体到匝道 - 使用与simple_ramp_test.py相同的方法"""
    try:
        ramp_lane = find_ramp_lane(env)
        if ramp_lane:
            # 设置智能体到匝道
            agent.config["spawn_lane_index"] = ramp_lane
            
            # 直接使用车道对象设置位置
            new_position = ramp_lane.position(agent.config["spawn_longitude"], agent.config["spawn_lateral"])
            new_heading = ramp_lane.heading_theta_at(agent.config["spawn_longitude"])
            
            # 设置智能体位置和朝向
            agent.set_position(new_position, height=agent.HEIGHT / 2)
            agent.set_heading_theta(new_heading)
            agent.spawn_place = new_position
            
            print(f"智能体已设置到匝道: {ramp_lane}")
            print(f"位置: {new_position}")
            print(f"朝向: {new_heading}")
            
            return ramp_lane
    except Exception as e:
        print(f"设置智能体到匝道时出错: {e}")
    
    return None


def calculate_reward(obs, info):
    """计算奖励"""
    reward = 0.0
    
    # 速度奖励
    if 'speed' in obs:
        reward += obs['speed'] * 0.1
    
    # 车道保持奖励
    if 'on_lane' in obs and obs['on_lane']:
        reward += 1.0
    
    # 惩罚
    if info.get('crash_vehicle', False):
        reward -= 10.0
    if info.get('out_of_road', False):
        reward -= 5.0
    if info.get('arrive_dest', False):
        reward += 20.0
    
    return reward


def plot_training_curves(training_logs):
    """绘制训练曲线"""
    print("\n绘制训练曲线...")
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('PPO_ramp_training_results', fontsize=16)
    
    # 1. Episode奖励曲线
    axes[0, 0].plot(training_logs['episode_rewards'], alpha=0.7, color='blue')
    axes[0, 0].set_title('Episode_reward')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 计算移动平均
    if len(training_logs['episode_rewards']) > 10:
        window = min(50, len(training_logs['episode_rewards']) // 5)
        moving_avg = np.convolve(training_logs['episode_rewards'], np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(training_logs['episode_rewards'])), moving_avg, 
                       color='red', linewidth=2, label=f'Moving average ({window})')
        axes[0, 0].legend()
    
    # 2. Episode长度曲线
    axes[0, 1].plot(training_logs['episode_lengths'], alpha=0.7, color='green')
    axes[0, 1].set_title('Episode length')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 成功率曲线
    axes[0, 2].plot(training_logs['success_rates'], alpha=0.7, color='purple')
    axes[0, 2].set_title('Success rate')
    axes[0, 2].set_xlabel('Episode')
    axes[0, 2].set_ylabel('Success rate')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 策略损失曲线
    if training_logs['policy_losses']:
        axes[1, 0].plot(training_logs['policy_losses'], alpha=0.7, color='orange')
        axes[1, 0].set_title('Policy loss')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 价值损失曲线
    if training_logs['value_losses']:
        axes[1, 1].plot(training_logs['value_losses'], alpha=0.7, color='brown')
        axes[1, 1].set_title('Value loss')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 熵曲线
    if training_logs['entropies']:
        axes[1, 2].plot(training_logs['entropies'], alpha=0.7, color='pink')
        axes[1, 2].set_title('Policy entropy')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Entropy')
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    plot_filename = f"ppo_training_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"训练曲线保存到: {plot_filename}")
    
    # 显示图片
    plt.show()
    
    # 打印训练统计
    print(f"\n训练统计:")
    print(f"总Episodes: {len(training_logs['episode_rewards'])}")
    print(f"总步数: {training_logs['step_count']}")
    print(f"最终平均奖励: {np.mean(training_logs['episode_rewards'][-50:]):.2f}")
    print(f"最高奖励: {np.max(training_logs['episode_rewards']):.2f}")
    print(f"最终成功率: {training_logs['success_rates'][-1]:.2%}")
    print(f"平均Episode长度: {np.mean(training_logs['episode_lengths']):.1f}")


def train_ppo(num_episodes=200):
    """PPO训练"""
    print("开始快速PPO训练...")
    print("=" * 40)
    
    # 创建环境
    env = create_training_env()
    obs, info = env.reset()
    
    # 设置智能体
    agent = env.agent
    setup_agent_on_ramp(env, agent)
    
    # 创建网络
    state_dim = len(obs)
    action_dim = 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    policy = SimplePPO(state_dim, action_dim).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=3e-4)
    
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print(f"使用设备: {device}")
    
    # 训练记录
    training_logs = {
        'episode_rewards': [],
        'episode_lengths': [],
        'policy_losses': [],
        'value_losses': [],
        'entropies': [],
        'success_rates': [],
        'step_actions': [],
        'step_rewards': [],
        'step_count': 0
    }
    
    # 训练循环
    episode_rewards = deque(maxlen=50)
    success_count = 0
    
    for episode in range(num_episodes):
        # 重置环境
        obs, info = env.reset()
        agent = env.agent
        setup_agent_on_ramp(env, agent)
        
        # 存储经验
        states = []
        actions = []
        rewards = []
        values = []
        log_probs = []
        
        episode_reward = 0
        episode_length = 0
        success = False
        
        # 预热步骤 - 让车辆开始移动
        print("开始预热步骤...")
        for warmup in range(5):
            obs, reward, done, truncated, info = env.step([0.0, 0.5])  # 无转向，中等油门
            print(f"预热步骤 {warmup}: 位置={agent.position}, 速度={agent.speed}")
        
        # 运行一个episode
        for step in range(1000):
            # 处理观察值
            if isinstance(obs, dict):
                state = np.array(list(obs.values()), dtype=np.float32)
            else:
                state = np.array(obs, dtype=np.float32)
            
            # 获取动作
            action_mean, action_std, value = policy(torch.FloatTensor(state).unsqueeze(0).to(device))
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            
            action_np = action.cpu().numpy()[0]
            # 限制动作范围
            action_np[0] = np.clip(action_np[0], -1.0, 1.0)  # steering: [-1, 1]
            action_np[1] = np.clip(action_np[1], -1.0, 1.0)  # throttle_brake: [-1, 1]
            value_np = value.cpu().item()
            log_prob_np = log_prob.cpu().item()
            
            # 确保车辆不是静态的
            if hasattr(agent, 'set_static'):
                agent.set_static(False)
            
            # 如果是第一步，尝试直接设置车辆速度
            if training_logs['step_count'] == 1:
                try:
                    agent.set_velocity([1.0, 0.0, 0.0])  # 设置X方向速度
                    print("已设置车辆初始速度")
                except Exception as e:
                    print(f"设置速度失败: {e}")
            
            # 执行动作
            next_obs, reward, done, truncated, info = env.step(action_np)
            custom_reward = calculate_reward(next_obs, info)
            
            # 记录步级信息
            training_logs['step_count'] += 1
            training_logs['step_actions'].append(action_np.copy())
            training_logs['step_rewards'].append(custom_reward)
            
            # 每10步输出详细信息
            if training_logs['step_count'] % 10 == 0:
                # 安全获取观察值
                speed = 0
                on_lane = False
                if isinstance(next_obs, dict):
                    speed = next_obs.get('speed', 0)
                    on_lane = next_obs.get('on_lane', False)
                elif hasattr(next_obs, 'speed'):
                    speed = next_obs.speed
                if hasattr(next_obs, 'on_lane'):
                    on_lane = next_obs.on_lane
                
                print(f"Step {training_logs['step_count']:4d} | "
                      f"Action: [{action_np[0]:6.3f}, {action_np[1]:6.3f}] | "
                      f"Reward: {custom_reward:6.2f} | "
                      f"Speed: {speed:5.2f} | "
                      f"On Lane: {on_lane}")
            
            # 存储经验
            states.append(state)
            actions.append(action_np)
            rewards.append(custom_reward)
            values.append(value_np)
            log_probs.append(log_prob_np)
            
            episode_reward += custom_reward
            episode_length += 1
            obs = next_obs
            
            if info.get('arrive_dest', False):
                success = True
                success_count += 1
            
            if done or truncated:
                break
        
        # 更新策略
        if len(states) > 0:
            # 修复性能警告：先转换为numpy数组再转换为tensor
            states = torch.FloatTensor(np.array(states)).to(device)
            actions = torch.FloatTensor(np.array(actions)).to(device)
            old_log_probs = torch.FloatTensor(np.array(log_probs)).to(device)
            rewards = torch.FloatTensor(np.array(rewards)).to(device)
            values = torch.FloatTensor(np.array(values)).to(device)
            
            # 计算回报
            returns = []
            R = 0
            for r in reversed(rewards):
                R = r + 0.99 * R
                returns.insert(0, R)
            returns = torch.FloatTensor(returns).to(device)
            
            # 计算优势
            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            # 记录损失
            episode_policy_losses = []
            episode_value_losses = []
            episode_entropies = []
            
            # PPO更新
            for _ in range(4):  # 4次更新
                action_mean, action_std, value = policy(states)
                dist = Normal(action_mean, action_std)
                new_log_probs = dist.log_prob(actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # 计算比率
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # PPO损失
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                value_loss = nn.MSELoss()(value.squeeze(), returns)
                
                # 总损失
                total_loss = policy_loss + 0.5 * value_loss
                
                # 记录损失
                episode_policy_losses.append(policy_loss.item())
                episode_value_losses.append(value_loss.item())
                episode_entropies.append(entropy.item())
                
                # 更新
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
            
            # 记录平均损失
            training_logs['policy_losses'].append(np.mean(episode_policy_losses))
            training_logs['value_losses'].append(np.mean(episode_value_losses))
            training_logs['entropies'].append(np.mean(episode_entropies))
        
        # 记录结果
        episode_rewards.append(episode_reward)
        training_logs['episode_rewards'].append(episode_reward)
        training_logs['episode_lengths'].append(episode_length)
        training_logs['success_rates'].append(success_count / (episode + 1))
        
        # 打印进度
        if episode % 20 == 0:
            avg_reward = np.mean(episode_rewards)
            success_rate = success_count / (episode + 1)
            print(f"\nEpisode {episode:3d} | "
                  f"Avg Reward: {avg_reward:6.2f} | "
                  f"Success Rate: {success_rate:.2%} | "
                  f"Episode Reward: {episode_reward:6.2f} | "
                  f"Length: {episode_length:3d}")
        
        # 保存模型
        if episode % 50 == 0 and episode > 0:
            torch.save(policy.state_dict(), f"quick_ppo_model_episode_{episode}.pth")
            print(f"模型已保存: quick_ppo_model_episode_{episode}.pth")
    
    # 保存最终模型
    torch.save(policy.state_dict(), "quick_ppo_model_final.pth")
    print(f"\n训练完成！最终模型保存到: quick_ppo_model_final.pth")
    
    # 保存训练日志
    log_filename = f"ppo_training_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"# "ppo_training_logs_20251018_170448.json"
    with open(log_filename, 'w') as f:
        # 转换numpy数组为列表以便JSON序列化
        json_logs = {}
        for key, value in training_logs.items():
            if key in ['step_actions', 'step_rewards']:
                json_logs[key] = [arr.tolist() if isinstance(arr, np.ndarray) else arr for arr in value]
            else:
                json_logs[key] = value
        json.dump(json_logs, f, indent=2)
    print(f"训练日志保存到: {log_filename}")
    
    # 绘制训练曲线
    plot_training_curves(training_logs)
    
    env.close()
    return policy, training_logs


def test_model(model_path, num_episodes=3):
    """测试训练好的模型"""
    print(f"\n测试模型: {model_path}")
    print("=" * 30)
    
    # 创建测试环境（带渲染）
    config = {
        "use_render": True,
        "manual_control": False,
        "start_seed": 42,
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSS"
        },
        "vehicle_config": {
            "spawn_lane_index": None,
            "spawn_longitude": 10.0,
            "spawn_lateral": 0.0,
        },
        "traffic_density": 0.2,
        "horizon": 1000,
    }
    
    env = MetaDriveEnv(config)
    
    # 加载模型
    obs, info = env.reset()
    state_dim = len(obs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    policy = SimplePPO(state_dim, 2).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()
    
    for episode in range(num_episodes):
        print(f"\n测试 Episode {episode + 1}")
        obs, info = env.reset()
        agent = env.agent
        setup_agent_on_ramp(env, agent)
        
        episode_reward = 0
        step = 0
        
        while step < 1000:
            # 处理观察值
            if isinstance(obs, dict):
                state = np.array(list(obs.values()), dtype=np.float32)
            else:
                state = np.array(obs, dtype=np.float32)
            
            with torch.no_grad():
                action_mean, action_std, _ = policy(torch.FloatTensor(state).unsqueeze(0).to(device))
                action = action_mean.cpu().numpy()[0]
            
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            
            if done or truncated:
                break
        
        print(f"Episode {episode + 1} 完成: 奖励={episode_reward:.2f}, 步数={step}")
        if info.get('arrive_dest', False):
            print("✓ 成功到达目的地！")
        else:
            print("✗ 未到达目的地")
        
        time.sleep(2)  # 暂停2秒观察
    
    env.close()


if __name__ == "__main__":
    print("快速PPO上匝道汇入训练")
    print("=" * 30)
    
    # 开始训练
    # policy, training_logs = train_ppo(num_episodes=200)
    
    # 测试模型
    test_model("/Users/jiojio/metadrive/quick_ppo_model_final_sucess.pth", num_episodes=3)
