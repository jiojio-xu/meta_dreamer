#!/usr/bin/env python3
"""
PPO训练脚本 - 上匝道汇入任务
使用PPO算法训练智能小车完成高速公路汇入任务
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from collections import deque
import json
from datetime import datetime

from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv


class PPOActorCritic(nn.Module):
    """PPO Actor-Critic网络"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(PPOActorCritic, self).__init__()
        
        # 共享特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Actor网络 (策略网络)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Critic网络 (价值网络)
        self.critic = nn.Linear(hidden_dim, 1)
        
    def forward(self, state):
        features = self.feature_extractor(state)
        
        # Actor输出
        action_mean = self.actor_mean(features)
        action_std = torch.exp(self.actor_log_std)
        
        # Critic输出
        value = self.critic(features)
        
        return action_mean, action_std, value
    
    def get_action(self, state, deterministic=False):
        """获取动作"""
        action_mean, action_std, value = self.forward(state)
        
        if deterministic:
            return action_mean, value
        
        dist = Normal(action_mean, action_std)
        action = dist.sample()
        action_log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        return action, value, action_log_prob
    
    def evaluate_actions(self, state, action):
        """评估动作"""
        action_mean, action_std, value = self.forward(state)
        
        dist = Normal(action_mean, action_std)
        action_log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        
        return action_log_prob, value, entropy


class PPOTrainer:
    """PPO训练器"""
    
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, 
                 eps_clip=0.2, k_epochs=10, value_coef=0.5, entropy_coef=0.01):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        # 网络
        self.policy = PPOActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # PPO超参数
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        
        # 训练记录
        self.training_logs = {
            'episode_rewards': [],
            'episode_lengths': [],
            'policy_losses': [],
            'value_losses': [],
            'entropies': [],
            'success_rates': []
        }
        
    def compute_gae(self, rewards, values, next_value, dones):
        """计算广义优势估计 (GAE)"""
        advantages = []
        gae = 0
        
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[i]
                next_value = next_value
            else:
                next_non_terminal = 1.0 - dones[i]
                next_value = values[i + 1]
            
            delta = rewards[i] + self.gamma * next_value * next_non_terminal - values[i]
            gae = delta + self.gamma * 0.95 * next_non_terminal * gae
            advantages.insert(0, gae)
        
        return advantages
    
    def update_policy(self, states, actions, old_log_probs, rewards, values, dones):
        """更新策略网络"""
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        values = torch.FloatTensor(values).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # 计算GAE
        with torch.no_grad():
            _, _, next_value = self.policy.get_action(states[-1:])
            advantages = self.compute_gae(rewards, values, next_value[0], dones)
            advantages = torch.FloatTensor(advantages).to(self.device)
            returns = advantages + values
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO更新
        for _ in range(self.k_epochs):
            # 重新计算动作概率
            new_log_probs, new_values, entropy = self.policy.evaluate_actions(states, actions)
            
            # 计算比率
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # 计算PPO损失
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # 价值损失
            value_loss = nn.MSELoss()(new_values.squeeze(), returns)
            
            # 总损失
            total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()
            
            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        return policy_loss.item(), value_loss.item(), entropy.mean().item()
    
    def save_model(self, filepath):
        """保存模型"""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_logs': self.training_logs
        }, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_logs = checkpoint['training_logs']
        print(f"模型已从 {filepath} 加载")


def create_ramp_training_env():
    """创建上匝道汇入训练环境"""
    config = {
        "use_render": False,  # 训练时不渲染
        "manual_control": False,
        "start_seed": None,  # 随机种子
        "map_config": {
            "type": "block_sequence",
            "config": "SSrSS"  # 包含上匝道的场景
        },
        "vehicle_config": {
            "spawn_lane_index": None,  # 动态设置
            "spawn_longitude": 10.0,
            "spawn_lateral": 0.0,
        },
        "traffic_density": 0.3,  # 适中的交通密度
        "horizon": 2000,  # 较长的episode
        "crash_vehicle_penalty": -10.0,
        "out_of_road_penalty": -5.0,
        "crash_object_penalty": -10.0,
        "success_reward": 20.0,
        "use_lateral_reward": True,
        "lateral_reward_weight": 0.1,
        "speed_reward_weight": 0.1,
    }
    
    return MetaDriveEnv(config)


def find_ramp_lane_index(env):
    """找到上匝道车道索引"""
    road_network = env.engine.current_map.road_network
    lanes = road_network.graph_edges
    
    # 寻找速度限制较低的车道（通常是匝道）
    ramp_lanes = []
    for lane_id, lane in lanes.items():
        if hasattr(lane, 'speed_limit') and lane.speed_limit < 20:  # 匝道速度限制通常较低
            ramp_lanes.append(lane_id)
    
    if ramp_lanes:
        return ramp_lanes[0]  # 返回第一个找到的匝道
    else:
        # 如果没有找到明显的匝道，返回第一个车道
        return list(lanes.keys())[0]


def setup_agent_on_ramp(env, agent):
    """将智能体设置到匝道上"""
    ramp_lane_index = find_ramp_lane_index(env)
    agent.config["spawn_lane_index"] = ramp_lane_index
    
    # 获取匝道车道
    lane = env.engine.current_map.road_network.get_lane(ramp_lane_index)
    
    # 设置位置和朝向
    new_position = lane.position(agent.config["spawn_longitude"], agent.config["spawn_lateral"])
    new_heading = lane.heading_theta_at(agent.config["spawn_longitude"])
    
    agent.set_position(new_position, height=agent.HEIGHT / 2)
    agent.set_heading_theta(new_heading)
    agent.spawn_place = new_position
    
    return ramp_lane_index


def calculate_reward(obs, info, prev_obs=None):
    """计算奖励函数"""
    reward = 0.0
    
    # 基础奖励（保持移动）
    if 'speed' in obs:
        speed = obs['speed']
        reward += speed * 0.1  # 速度奖励
    
    # 车道保持奖励
    if 'on_lane' in obs and obs['on_lane']:
        reward += 1.0
    
    # 碰撞惩罚
    if info.get('crash_vehicle', False):
        reward -= 10.0
    if info.get('crash_object', False):
        reward -= 10.0
    if info.get('out_of_road', False):
        reward -= 5.0
    
    # 成功汇入奖励
    if info.get('arrive_dest', False):
        reward += 20.0
    
    # 横向偏移惩罚
    if 'lateral_dist' in obs:
        lateral_dist = abs(obs['lateral_dist'])
        reward -= lateral_dist * 0.5
    
    return reward


def train_ppo_ramp_merging(num_episodes=1000, max_steps=2000, save_interval=100):
    """PPO训练上匝道汇入任务"""
    print("开始PPO训练上匝道汇入任务...")
    print("=" * 60)
    
    # 创建环境
    env = create_ramp_training_env()
    obs, info = env.reset()
    
    # 设置智能体到匝道
    agent = env.agent
    ramp_lane_index = setup_agent_on_ramp(env, agent)
    print(f"智能体已设置到匝道车道: {ramp_lane_index}")
    
    # 获取状态和动作维度
    state_dim = len(obs)
    action_dim = 2  # [steering, throttle_brake]
    
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    
    # 创建PPO训练器
    trainer = PPOTrainer(state_dim, action_dim)
    
    # 训练循环
    episode_rewards = deque(maxlen=100)
    episode_lengths = deque(maxlen=100)
    success_count = 0
    
    for episode in range(num_episodes):
        # 重置环境
        obs, info = env.reset()
        agent = env.agent
        setup_agent_on_ramp(env, agent)
        
        # 存储经验
        states = []
        actions = []
        old_log_probs = []
        rewards = []
        values = []
        dones = []
        
        episode_reward = 0
        episode_length = 0
        success = False
        
        for step in range(max_steps):
            # 获取动作
            state = np.array(list(obs.values()), dtype=np.float32)
            action, value, action_log_prob = trainer.policy.get_action(
                torch.FloatTensor(state).unsqueeze(0).to(trainer.device)
            )
            
            action = action.cpu().numpy()[0]
            value = value.cpu().item()
            action_log_prob = action_log_prob.cpu().item()
            
            # 执行动作
            next_obs, reward, done, truncated, info = env.step(action)
            
            # 计算奖励
            custom_reward = calculate_reward(next_obs, info, obs)
            
            # 存储经验
            states.append(state)
            actions.append(action)
            old_log_probs.append(action_log_prob)
            rewards.append(custom_reward)
            values.append(value)
            dones.append(done or truncated)
            
            episode_reward += custom_reward
            episode_length += 1
            
            # 检查是否成功
            if info.get('arrive_dest', False):
                success = True
                success_count += 1
            
            obs = next_obs
            
            if done or truncated:
                break
        
        # 更新策略
        if len(states) > 0:
            policy_loss, value_loss, entropy = trainer.update_policy(
                states, actions, old_log_probs, rewards, values, dones
            )
            
            # 记录训练日志
            trainer.training_logs['policy_losses'].append(policy_loss)
            trainer.training_logs['value_losses'].append(value_loss)
            trainer.training_logs['entropies'].append(entropy)
        
        # 记录episode信息
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        trainer.training_logs['episode_rewards'].append(episode_reward)
        trainer.training_logs['episode_lengths'].append(episode_length)
        trainer.training_logs['success_rates'].append(success_count / (episode + 1))
        
        # 打印进度
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards)
            avg_length = np.mean(episode_lengths)
            success_rate = success_count / (episode + 1)
            
            print(f"Episode {episode:4d} | "
                  f"Avg Reward: {avg_reward:6.2f} | "
                  f"Avg Length: {avg_length:4.0f} | "
                  f"Success Rate: {success_rate:.2%} | "
                  f"Episode Reward: {episode_reward:6.2f}")
        
        # 保存模型
        if episode % save_interval == 0 and episode > 0:
            model_path = f"ppo_ramp_model_episode_{episode}.pth"
            trainer.save_model(model_path)
    
    # 保存最终模型
    final_model_path = "ppo_ramp_model_final.pth"
    trainer.save_model(final_model_path)
    
    # 保存训练日志
    log_path = f"ppo_training_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_path, 'w') as f:
        json.dump(trainer.training_logs, f, indent=2)
    
    print(f"\n训练完成！")
    print(f"最终模型保存到: {final_model_path}")
    print(f"训练日志保存到: {log_path}")
    
    env.close()
    return trainer


def plot_training_results(trainer):
    """绘制训练结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode奖励
    axes[0, 0].plot(trainer.training_logs['episode_rewards'])
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    
    # Episode长度
    axes[0, 1].plot(trainer.training_logs['episode_lengths'])
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    
    # 策略损失
    axes[1, 0].plot(trainer.training_logs['policy_losses'])
    axes[1, 0].set_title('Policy Loss')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Loss')
    
    # 成功率
    axes[1, 1].plot(trainer.training_logs['success_rates'])
    axes[1, 1].set_title('Success Rate')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Success Rate')
    
    plt.tight_layout()
    plt.savefig('ppo_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()


def test_trained_model(model_path, num_episodes=5):
    """测试训练好的模型"""
    print(f"测试训练好的模型: {model_path}")
    print("=" * 40)
    
    # 创建环境（带渲染）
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
        "traffic_density": 0.3,
        "horizon": 2000,
    }
    
    env = MetaDriveEnv(config)
    
    # 创建训练器并加载模型
    obs, info = env.reset()
    state_dim = len(obs)
    trainer = PPOTrainer(state_dim, 2)
    trainer.load_model(model_path)
    
    for episode in range(num_episodes):
        print(f"\n测试 Episode {episode + 1}")
        obs, info = env.reset()
        agent = env.agent
        setup_agent_on_ramp(env, agent)
        
        episode_reward = 0
        step = 0
        
        while step < 2000:
            state = np.array(list(obs.values()), dtype=np.float32)
            
            # 使用确定性策略
            action, _ = trainer.policy.get_action(
                torch.FloatTensor(state).unsqueeze(0).to(trainer.device),
                deterministic=True
            )
            action = action.cpu().numpy()[0]
            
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
    
    env.close()


if __name__ == "__main__":
    print("PPO上匝道汇入训练系统")
    print("=" * 50)
    
    # 开始训练
    trainer = train_ppo_ramp_merging(
        num_episodes=500,  # 训练500个episode
        max_steps=2000,    # 每个episode最多2000步
        save_interval=50   # 每50个episode保存一次模型
    )
    
    # 绘制训练结果
    plot_training_results(trainer)
    
    # 测试训练好的模型
    test_trained_model("ppo_ramp_model_final.pth", num_episodes=3)
