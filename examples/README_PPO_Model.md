# PPO上匝道汇入模型使用说明

## 模型保存功能

训练完成后，系统会自动保存两种格式的模型文件：

### 1. 完整模型文件 (推荐)
文件名格式：`ppo_ramp_model_final_YYYYMMDD_HHMMSS.pth`

包含内容：
- `policy_state_dict`: 策略网络权重
- `optimizer_state_dict`: 优化器状态
- `training_logs`: 训练日志
- `num_episodes`: 训练episodes数
- `success_count`: 成功次数
- `success_rate`: 成功率
- `avg_reward`: 平均奖励
- `avg_episode_length`: 平均episode长度
- `model_config`: 模型配置参数

### 2. 简化模型文件
文件名格式：`ppo_ramp_model_simple_YYYYMMDD_HHMMSS.pth`

仅包含策略网络权重，文件更小，适合部署。

## 使用方法

### 训练模型
```bash
python3 -m pipenv run python examples/quick_ppo_training.py
```

### 测试已训练的模型
```bash
# 测试最新模型
python3 -m pipenv run python examples/quick_ppo_training.py test

# 测试指定模型
python3 -m pipenv run python examples/quick_ppo_training.py test ppo_ramp_model_final_20241201_143022.pth
```

### 在代码中加载模型
```python
from quick_ppo_training import load_trained_model, test_loaded_model

# 加载模型
policy, optimizer, checkpoint = load_trained_model("ppo_ramp_model_final_20241201_143022.pth")

# 测试模型
test_loaded_model("ppo_ramp_model_final_20241201_143022.pth", num_episodes=5)
```

## 模型文件说明

- **训练过程中**：每50个episode保存一次中间模型
- **训练完成后**：保存最终完整模型和简化模型
- **文件命名**：包含时间戳，避免覆盖
- **自动查找**：测试模式会自动查找最新的模型文件

## 注意事项

1. 模型文件较大，建议定期清理旧文件
2. 完整模型文件包含训练历史，可用于继续训练
3. 简化模型文件仅用于推理，文件更小
4. 测试模式会创建新的环境实例，不会影响训练
