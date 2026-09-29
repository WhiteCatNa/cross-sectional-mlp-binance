"""PPO 强化学习智能体"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List
import config_rl as config


class ActorCritic(nn.Module):
    """Actor-Critic 网络"""

    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = None):
        super().__init__()
        if hidden_size is None:
            hidden_size = config.HIDDEN_SIZE

        # 共享特征提取层
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )  # 不使用 Dropout：否则采样与更新时策略不一致，PPO 的概率比失真

        # Actor 头（策略网络）
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_dim),
            nn.Tanh()  # 输出范围 [-1, 1]
        )

        # 标准差（可学习），前向时限制在 [LOG_STD_MIN, LOG_STD_MAX]
        self.actor_logstd = nn.Parameter(torch.full((action_dim,), float(config.LOG_STD_INIT)))

        # Critic 头（价值网络）
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重：隐藏层 gain=√2；策略输出层 gain=0.01（初始动作≈0，即近似空仓起步）；价值输出层 gain=1"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.actor_mean[-2].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, state: torch.Tensor) -> Tuple[torch.distributions.Normal, torch.Tensor]:
        """前向传播"""
        shared_features = self.shared(state)

        # Actor
        action_mean = self.actor_mean(shared_features)
        log_std = torch.clamp(self.actor_logstd, config.LOG_STD_MIN, config.LOG_STD_MAX)
        action_std = torch.exp(log_std.expand_as(action_mean))
        action_dist = torch.distributions.Normal(action_mean, action_std)

        # Critic
        value = self.critic(shared_features)

        return action_dist, value

    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """采样动作"""
        action_dist, value = self(state)

        if deterministic:
            action = action_dist.mean
        else:
            action = action_dist.sample()

        log_prob = action_dist.log_prob(action).sum(dim=-1)

        return action, log_prob, value

    def evaluate_actions(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """评估动作"""
        action_dist, value = self(state)
        log_prob = action_dist.log_prob(action).sum(dim=-1)
        entropy = action_dist.entropy().sum(dim=-1)

        return log_prob, value, entropy


class RolloutBuffer:
    """经验回放缓冲区"""

    def __init__(self, buffer_size: int, state_dim: int, action_dim: int):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reset()

    def reset(self):
        """重置缓冲区"""
        self.states = np.zeros((self.buffer_size, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros(self.buffer_size, dtype=np.float32)
        self.values = np.zeros(self.buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(self.buffer_size, dtype=np.float32)
        self.dones = np.zeros(self.buffer_size, dtype=np.bool_)
        self.ptr = 0
        self.size = 0

    def add(self, state: np.ndarray, action: np.ndarray, reward: float,
            value: float, log_prob: float, done: bool):
        """添加经验"""
        idx = self.ptr % self.buffer_size
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.values[idx] = value
        self.log_probs[idx] = log_prob
        self.dones[idx] = done

        self.ptr += 1
        self.size = min(self.size + 1, self.buffer_size)

    def get(self) -> dict:
        """获取所有经验"""
        return {
            'states': self.states[:self.size],
            'actions': self.actions[:self.size],
            'rewards': self.rewards[:self.size],
            'values': self.values[:self.size],
            'log_probs': self.log_probs[:self.size],
            'dones': self.dones[:self.size]
        }

    def compute_returns_and_advantages(self, gamma: float = None, gae_lambda: float = None,
                                       last_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """计算回报和优势函数（GAE）"""
        if gamma is None:
            gamma = config.GAMMA
        if gae_lambda is None:
            gae_lambda = config.GAE_LAMBDA

        rewards = self.rewards[:self.size]
        values = self.values[:self.size]
        dones = self.dones[:self.size]

        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)

        last_gae = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]

            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values[t]

        return returns, advantages


class PPOAgent:
    """PPO 智能体"""

    def __init__(self, state_dim: int, action_dim: int):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        self.actor_critic = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=config.LEARNING_RATE)

        self.buffer = RolloutBuffer(config.BUFFER_SIZE, state_dim, action_dim)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """选择动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, log_prob, value = self.actor_critic.get_action(state_tensor, deterministic)

        action = action.cpu().numpy().flatten()
        log_prob = log_prob.cpu().item()
        value = value.cpu().item()

        return action, log_prob, value

    def value(self, state: np.ndarray) -> float:
        """状态价值估计（用于截断时 bootstrap）"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, value = self.actor_critic(state_tensor)
        return value.cpu().item()

    def store_transition(self, state: np.ndarray, action: np.ndarray, reward: float,
                        value: float, log_prob: float, done: bool):
        """存储转移"""
        self.buffer.add(state, action, reward, value, log_prob, done)

    def update(self, last_value: float = 0.0) -> dict:
        """更新策略；last_value 为 rollout 被截断时最后状态的价值估计（用于 bootstrap）"""
        if self.buffer.size < config.BATCH_SIZE:
            return {}

        # 获取经验
        data = self.buffer.get()
        returns, advantages = self.buffer.compute_returns_and_advantages(last_value=last_value)

        # 标准化优势函数
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 转换为 tensor
        states = torch.FloatTensor(data['states']).to(self.device)
        actions = torch.FloatTensor(data['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(data['log_probs']).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)

        # 多轮更新
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0

        for _ in range(config.UPDATE_EPOCHS):
            # 随机打乱数据
            indices = np.random.permutation(len(states))

            for start in range(0, len(states), config.BATCH_SIZE):
                end = start + config.BATCH_SIZE
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]

                # 评估当前策略
                log_probs, values, entropy = self.actor_critic.evaluate_actions(batch_states, batch_actions)

                # 计算比率
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # PPO clip
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - config.CLIP_EPSILON, 1 + config.CLIP_EPSILON) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 价值函数损失
                value_loss = nn.MSELoss()(values.squeeze(-1), batch_returns)

                # 总损失
                loss = policy_loss + config.VALUE_LOSS_COEF * value_loss - config.ENTROPY_COEF * entropy.mean()

                # 更新网络
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), config.MAX_GRAD_NORM)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                num_updates += 1

        # 清空缓冲区
        self.buffer.reset()

        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }

    def save(self, path: str):
        """保存模型"""
        torch.save({
            'actor_critic_state_dict': self.actor_critic.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)


    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.actor_critic.load_state_dict(checkpoint['actor_critic_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"模型已加载: {path}")


if __name__ == "__main__":
    print("测试 PPO 智能体...")

    state_dim = config.STATE_DIM
    action_dim = config.ACTION_DIM

    agent = PPOAgent(state_dim, action_dim)

    # 测试动作选择
    state = np.random.randn(state_dim)
    action, log_prob, value = agent.select_action(state)

    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print(f"动作范围: [{action.min():.3f}, {action.max():.3f}]")
    print(f"Log prob: {log_prob:.3f}")
    print(f"Value: {value:.3f}")

    # 测试缓冲区
    for i in range(10):
        agent.store_transition(state, action, 0.1, value, log_prob, False)

    print(f"\n缓冲区大小: {agent.buffer.size}")
