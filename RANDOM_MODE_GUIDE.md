# Random Mode Training Guide

## 概述

已将 DQN 训练代码调整为支持 **Random Mode**（随机模式），在该模式下，每个 episode 中的起点（start）、目标点（goal）、陷阱（pit）和墙壁（walls）位置都会随机生成。

## 主要修改

### 1. `gridworld_env.py` 修改
- 添加 `mode` 参数，支持 `'static'` 和 `'random'` 两种模式
- 添加 `_randomize_positions()` 方法，在 random mode 下随机生成各要素位置
- Random mode 特性：
  - 起点、目标、陷阱从 25 个格子中随机选择（互不重叠）
  - 墙壁数量随机（2-4 堵）
  - 每个 episode 执行 `reset()` 时重新随机生成

```python
# 初始化方式
env = GridWorldEnv(mode='random', seed=42)  # Random mode
env = GridWorldEnv(mode='static', seed=42)  # Static mode（默认）
```

### 2. `dqn_lightning.py` 修改
- 添加 `env_mode` 参数到 `DQNLightning` 类
- 环境初始化时传入 mode：

```python
self.env = GridWorldEnv(mode=env_mode, seed=seed)
```

### 3. `train_dqn.py` 修改
- 添加 `--env_mode` 命令行参数（默认值：`'static'`）
- 支持选项：`'static'` 或 `'random'`

## 使用方法

### Static Mode（原有模式）
```bash
python train_dqn.py --episodes 3000 --env_mode static
```

### Random Mode（新增模式）
```bash
python train_dqn.py --episodes 3000 --env_mode random --seed 42
```

### 其他超参数
```bash
python train_dqn.py \
    --episodes 3000 \
    --env_mode random \
    --batch_size 64 \
    --gamma 0.99 \
    --lr 1e-3 \
    --seed 42 \
    --eps_decay 5000 \
    --eps_final 0.05 \
    --model_path dqn_random_mode.pth \
    --log_path training_random_mode.txt
```

## 训练结果对比

### Static Mode（静态模式）
- **总 Episodes**: 3000
- **最终平均奖励**: 0.92
- **最佳奖励**: 2.00
- **训练时间**: ~2 分钟

### Random Mode（随机模式）
- **总 Episodes**: 3000
- **最终平均奖励**: -40.76
- **最佳奖励**: ~10.00
- **训练时间**: ~4 分钟

### 评估结果（10 个新的随机环境）
- **成功率**: 20%
- **平均奖励**: -158.20
- **平均步数**: 160.4

## 原因分析

Random mode 的性能较差原因：

1. **学习难度更高**：每个 episode 的环境都不同，模型需要学习通用的导航策略
2. **样本数量**：3000 episodes 可能不足以学习足够好的通用策略
3. **超参数可能需要调整**：
   - `eps_decay` 可能需要更大（更长的探索时间）
   - `lr` 可能需要调整

## 改进建议

如果要提高 random mode 的性能，可以尝试：

1. **增加训练 episodes**：
   ```bash
   python train_dqn.py --episodes 10000 --env_mode random
   ```

2. **调整学习率**：
   ```bash
   python train_dqn.py --episodes 3000 --env_mode random --lr 5e-4
   ```

3. **延长探索时间**：
   ```bash
   python train_dqn.py --episodes 3000 --env_mode random --eps_decay 10000
   ```

4. **使用更高级的算法**（可选）：
   - Dueling DQN
   - Prioritized Experience Replay
   - Double DQN with better architecture

## 文件清单

新增/修改文件：
- `gridworld_env.py` - 支持 random mode 的环境实现
- `dqn_lightning.py` - 支持 env_mode 参数
- `train_dqn.py` - 添加 --env_mode 命令行参数
- `eval_random_mode.py` - Random mode 模型评估脚本（新增）

生成的模型文件：
- `dqn_random_mode.pth` - 200 episodes 快速测试模型
- `dqn_random_mode_final.pth` - 3000 episodes 完整训练模型

日志文件：
- `training_random_mode.txt` - 200 episodes 训练日志
- `training_random_mode_final.txt` - 3000 episodes 训练日志
