#%%
# PPO示例
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import gymnasium as gym

# 训练环境（向量化）
train_env = make_vec_env("CartPole-v1", n_envs=4)
model = PPO("MlpPolicy", train_env, verbose=1)
model.learn(total_timesteps=10000)
train_env.close()

# 测试环境（非向量化，支持渲染）
test_env = gym.make("CartPole-v1")
obs, info = test_env.reset()
for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    if terminated or truncated:
        obs, info = test_env.reset()
    test_env.render()
test_env.close()

# SAC示例
from stable_baselines3 import SAC

# 训练环境（向量化）
train_env = make_vec_env("CartPole-v1", n_envs=4)
model = SAC("MlpPolicy", train_env, verbose=1, buffer_size=10000)
model.learn(total_timesteps=10000)
train_env.close()

# 测试环境（非向量化，支持渲染）
test_env = gym.make("CartPole-v1")
obs, info = test_env.reset()
for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    if terminated or truncated:
        obs, info = test_env.reset()
    test_env.render()
test_env.close()

#%%
# Self-Attention示例
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    """简化的Self-Attention机制"""
    
    def __init__(self, embed_dim, num_heads=8):
        super(SelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"
        
        # Q, K, V投影层
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        
        # 输出投影层
        self.out = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: [batch_size, seq_len, embed_dim]
            mask: [batch_size, seq_len] (可选，True表示需要mask的位置)
        Returns:
            output: [batch_size, seq_len, embed_dim]
            attention_weights: [batch_size, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, embed_dim = x.size()
        
        # 计算Q, K, V
        Q = self.query(x)  # [batch_size, seq_len, embed_dim]
        K = self.key(x)
        V = self.value(x)
        
        # 重塑为多头形式
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # 现在形状: [batch_size, num_heads, seq_len, head_dim]
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # scores: [batch_size, num_heads, seq_len, seq_len]
        
        # 应用mask（如果有）
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, seq_len]
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        
        # 应用注意力权重到V
        context = torch.matmul(attention_weights, V)
        # context: [batch_size, num_heads, seq_len, head_dim]
        
        # 合并多头
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, embed_dim
        )
        
        # 输出投影
        output = self.out(context)
        
        return output, attention_weights

# 使用示例
if __name__ == "__main__":
    # 创建模型
    embed_dim = 128
    num_heads = 8
    self_attn = SelfAttention(embed_dim, num_heads)
    
    # 示例输入: [batch_size=2, seq_len=10, embed_dim=128]
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, embed_dim)
    
    # 前向传播
    output, attention_weights = self_attn(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"注意力权重形状: {attention_weights.shape}")
    print(f"\n注意力权重示例 (第一个样本, 第一个头):")
    print(attention_weights[0, 0, :, :].detach().numpy())
import pytorch
