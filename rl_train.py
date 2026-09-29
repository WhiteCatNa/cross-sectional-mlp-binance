"""强化学习训练器

流程：训练集上随机起点采样 episode → PPO 更新 → 定期在验证集上确定性评估，
按验证集夏普率保存最佳模型 → 最后只在测试集（样本外）上报告一次结果。
"""
import argparse
import numpy as np
import pandas as pd
import torch
from typing import Dict

import config_rl as config
from rl_environment import TradingEnvironment, MarketArrays, load_market, compute_metrics
from rl_agent import PPOAgent


def run_policy(env: TradingEnvironment, agent: PPOAgent) -> Dict[str, float]:
    """在整个区间上确定性地跑一遍策略"""
    state, done = env.reset(), False
    while not done:
        action, _, _ = agent.select_action(state, deterministic=True)
        state, _, done, _ = env.step(action)
    return env.get_metrics()


def run_baseline(env: TradingEnvironment, kind: str) -> Dict[str, float]:
    """基准策略：空仓 / 等权多头 / 横截面动量（多前 4 空后 4）"""
    state, done = env.reset(), False
    n = env.action_dim
    while not done:
        if kind == 'flat':
            action = np.zeros(n)
        elif kind == 'equal_long':
            action = np.ones(n)
        else:
            t = env.steps[env.current_step]
            mom = env.m.features[t, :, 2]  # momentum_24 的横截面 z-score
            order = np.argsort(mom)
            action = np.zeros(n)
            action[order[-4:]] = 1.0
            action[order[:4]] = -1.0
        state, _, done, _ = env.step(action)
    return env.get_metrics()


class RLTrainer:
    """强化学习训练器"""

    def __init__(self, market: MarketArrays, agent: PPOAgent):
        self.agent = agent
        self.train_env = TradingEnvironment(market, end=config.TRAIN_END,
                                            episode_length=config.EPISODE_LENGTH, random_start=True)
        self.val_env = TradingEnvironment(market, start=config.TRAIN_END, end=config.VAL_END)
        self.test_env = TradingEnvironment(market, start=config.VAL_END)
        self.history = []

    def train(self, num_episodes: int = None) -> Dict:
        num_episodes = num_episodes or config.NUM_EPISODES
        env = self.train_env
        print(f"训练集 {env.timestamps[0]} ~ {env.timestamps[-1]} ({len(env.decision_idx)} 步)")
        print(f"验证集 {self.val_env.timestamps[0]} ~ {self.val_env.timestamps[-1]}")
        print(f"测试集 {self.test_env.timestamps[0]} ~ {self.test_env.timestamps[-1]}")
        print("=" * 80)

        config.CHECKPOINT_DIR.mkdir(exist_ok=True)
        best_val_sharpe, best_episode = -np.inf, 0
        steps_in_buffer, update_info = 0, {}

        for episode in range(1, num_episodes + 1):
            state, done, ep_reward = env.reset(), False, 0.0
            while not done:
                action, log_prob, value = self.agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                # 截断（非真实终止）时把 γ·V(s') 并入奖励再标记 done，等价于对截断点做 bootstrap
                buffer_reward = reward
                if info['truncated']:
                    buffer_reward += config.GAMMA * self.agent.value(next_state)
                self.agent.store_transition(state, action, buffer_reward, value, log_prob, done)
                ep_reward += reward
                state = next_state
                steps_in_buffer += 1

                if steps_in_buffer >= config.ROLLOUT_STEPS:
                    last_value = 0.0 if done else self.agent.select_action(state)[2]
                    update_info = self.agent.update(last_value=last_value)
                    steps_in_buffer = 0

            m = env.get_metrics()
            row = {
                'episode': episode,
                'reward': ep_reward,
                'annual_return': m['annual_return'],
                'sharpe_ratio': m['sharpe_ratio'],
                'max_drawdown': m['max_drawdown'],
                **update_info,
            }

            if episode % config.EVAL_EVERY == 0:
                val = run_policy(self.val_env, self.agent)
                row.update({f'val_{k}': v for k, v in val.items()})
                flag = ''
                if val['sharpe_ratio'] > best_val_sharpe:
                    best_val_sharpe, best_episode = val['sharpe_ratio'], episode
                    self.agent.save(config.CHECKPOINT_DIR / "best_model.pth")
                    # 空仓夏普为 0：低于 0 的"最佳"模型不如不交易
                    flag = ' *best*' if best_val_sharpe > 0 else ' *best(仍不如空仓)*'
                print(f"Ep {episode:4d} | 训练: 年化 {m['annual_return']:>8.2%} 夏普 {m['sharpe_ratio']:>5.2f} "
                      f"回撤 {m['max_drawdown']:>7.2%} | 验证: 年化 {val['annual_return']:>8.2%} "
                      f"夏普 {val['sharpe_ratio']:>5.2f} 回撤 {val['max_drawdown']:>7.2%}{flag}", flush=True)

            self.history.append(row)
            if episode % 100 == 0:
                self.agent.save(config.CHECKPOINT_DIR / f"checkpoint_ep{episode}.pth")

        print("=" * 80)
        print(f"训练完成！最佳验证夏普: {best_val_sharpe:.3f} (Episode {best_episode})")
        if best_val_sharpe <= 0:
            print("⚠ 所有验证评估的夏普都 <= 0（空仓基线），该模型在验证集上不如不交易")
        config.RESULTS_DIR.mkdir(exist_ok=True)
        pd.DataFrame(self.history).to_csv(config.RESULTS_DIR / "training_history.csv", index=False)
        return {'best_val_sharpe': best_val_sharpe, 'best_episode': best_episode}

    def evaluate(self) -> pd.DataFrame:
        """在验证集和测试集上对比 RL 与基准（测试集只在最后看一次）"""
        rows = []
        config.RESULTS_DIR.mkdir(exist_ok=True)
        for split, env in [('val', self.val_env), ('test', self.test_env)]:
            rows.append({'split': split, 'strategy': 'RL(PPO)', **run_policy(env, self.agent)})
            # 保存 RL 在该区间的权益曲线（紧接 run_policy，env 状态仍是 RL 的这一轮）
            pd.DataFrame({'timestamp': env.equity_timestamps(), 'equity': env.equity_curve}).to_csv(
                config.RESULTS_DIR / f"equity_{split}.csv", index=False)
            rows.append({'split': split, 'strategy': '空仓', **run_baseline(env, 'flat')})
            rows.append({'split': split, 'strategy': '等权多头', **run_baseline(env, 'equal_long')})
            rows.append({'split': split, 'strategy': '横截面动量', **run_baseline(env, 'momentum')})
        return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=config.NUM_EPISODES)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 80)
    print("强化学习量化交易策略训练")
    print("=" * 80)
    market = load_market()
    print(f"币种: {len(market.symbols)} | 数据: {market.index[0]} ~ {market.index[-1]}")

    agent = PPOAgent(config.STATE_DIM, config.ACTION_DIM)
    trainer = RLTrainer(market, agent)
    assert trainer.train_env.state_dim == config.STATE_DIM, "config_rl.STATE_DIM 与环境不一致"

    trainer.train(args.episodes)

    agent.load(config.CHECKPOINT_DIR / "best_model.pth")
    report = trainer.evaluate()
    report.to_csv(config.RESULTS_DIR / "evaluation_results.csv", index=False)

    pd.set_option('display.width', 200)
    fmt = report.copy()
    for c in ['total_return', 'annual_return', 'max_drawdown', 'volatility']:
        fmt[c] = fmt[c].map('{:.2%}'.format)
    for c in ['sharpe_ratio', 'calmar', 'avg_turnover']:
        fmt[c] = fmt[c].map('{:.2f}'.format)
    print("\n" + fmt.to_string(index=False))

    test_rl = report[(report.split == 'test') & (report.strategy == 'RL(PPO)')].iloc[0]
    print("\n目标达成情况（测试集，样本外）:")
    for name, ok in [
        ('跑赢空仓（夏普 > 0）', test_rl.sharpe_ratio > 0),
        ('年化收益 >= 100%', test_rl.annual_return >= config.TARGET_ANNUAL_RETURN),
        ('夏普率 >= 3.0', test_rl.sharpe_ratio >= config.TARGET_SHARPE_RATIO),
        ('最大回撤 < 5%', abs(test_rl.max_drawdown) < config.TARGET_MAX_DRAWDOWN),
    ]:
        print(f"  {'✓' if ok else '✗'} {name}")


if __name__ == "__main__":
    main()
