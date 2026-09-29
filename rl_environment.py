"""强化学习交易环境

时间约定（无未来信息）：
- 决策点 t 用第 t 根 K 线收盘时已知的特征生成状态
- 新仓位从 close[t] 持有到 close[t + H]（H = REBALANCE_INTERVAL），收益 = close[t+H] / close[t] - 1
- 持有期内的资金费结算（K 线 t+1 .. t+H 上的真实结算点）计入成本：多头支付正费率
"""
import warnings
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import config_rl as config

FEATURE_COLS = [
    'momentum_6', 'momentum_12', 'momentum_24', 'momentum_48',
    'volatility', 'volume_ma_ratio', 'rsi', 'funding_rate_ma',
    'close_to_high', 'close_to_low', 'ma_cross',
    'momentum_6_rank', 'momentum_12_rank', 'volatility_rank', 'rsi_rank'
]
RANK_COLS = {c for c in FEATURE_COLS if c.endswith('_rank')}


class MarketArrays:
    """把 dict[symbol -> DataFrame] 预处理成 numpy 数组，供多个环境共享"""

    def __init__(self, data: Dict[str, pd.DataFrame]):
        self.symbols = list(data.keys())
        index = None
        for df in data.values():
            index = df.index if index is None else index.intersection(df.index)
        self.index = index.sort_values()

        frames = {s: data[s].loc[self.index] for s in self.symbols}
        self.close = np.stack([frames[s]['close'].values for s in self.symbols], axis=1)
        settle = [frames[s]['funding_settle'].values if 'funding_settle' in frames[s] else
                  np.zeros(len(self.index)) for s in self.symbols]
        self.funding = np.nan_to_num(np.stack(settle, axis=1))

        feats = []
        warnings.filterwarnings('ignore', category=RuntimeWarning)  # 早期全 NaN 行
        for col in FEATURE_COLS:
            m = np.stack([frames[s][col].values.astype(float) for s in self.symbols], axis=1)
            if col in RANK_COLS:
                m = m - 0.5  # 横截面分位数 [0,1] -> [-0.5,0.5]
            else:
                # 横截面 z-score：每个时间点只用当期各币种数据，无未来信息
                mu = np.nanmean(m, axis=1, keepdims=True)
                sd = np.nanstd(m, axis=1, keepdims=True) + 1e-8
                m = (m - mu) / sd
            feats.append(np.clip(np.nan_to_num(m), -5, 5))
        self.features = np.stack(feats, axis=2).astype(np.float32)  # [T, N, F]

    def index_of(self, date: Optional[str], default: int) -> int:
        if date is None:
            return default
        return int(self.index.searchsorted(pd.Timestamp(date), side='right'))


class TradingEnvironment:
    """强化学习交易环境"""

    def __init__(self, market: MarketArrays, start: Optional[str] = None, end: Optional[str] = None,
                 episode_length: Optional[int] = None, random_start: bool = False,
                 initial_capital: float = None):
        self.m = market
        self.symbols = market.symbols
        self.n = len(self.symbols)
        self.h = config.REBALANCE_INTERVAL
        self.initial_capital = initial_capital or config.INITIAL_CAPITAL
        self.episode_length = episode_length
        self.random_start = random_start

        lo = max(market.index_of(start, 0), config.LOOKBACK_BARS)
        hi = market.index_of(end, len(market.index)) - self.h  # 最后一次决策需要 H 根后的收盘价
        self.decision_idx = np.arange(lo, hi, self.h)
        if len(self.decision_idx) < 2:
            raise ValueError(f"区间 {start} ~ {end} 数据不足")

        self.state_dim = self.n * (market.features.shape[2] + 1) + config.N_GLOBAL
        self.action_dim = self.n
        self.reset()

    @property
    def timestamps(self):
        return self.m.index[self.decision_idx]

    def equity_timestamps(self):
        """与 equity_curve 一一对应的时间戳：各决策点 + 最后一步持有期结束时刻（提前终止时同样成立）"""
        taken = self.steps[:self.current_step]
        if len(taken) == 0:
            return pd.DatetimeIndex([self.m.index[self.steps[0]]])
        return self.m.index[np.append(taken, taken[-1] + self.h)]

    def reset(self) -> np.ndarray:
        """重置环境"""
        total = len(self.decision_idx)
        length = total if self.episode_length is None else min(self.episode_length, total)
        first = np.random.randint(0, total - length + 1) if self.random_start else 0
        self.steps = self.decision_idx[first:first + length]
        self.current_step = 0

        self.capital = self.initial_capital
        self.positions = np.zeros(self.n)
        self.peak_equity = self.initial_capital
        self.drawdown = 0.0
        self.equity_curve = [self.initial_capital]
        self.returns_history = []
        self.turnover_history = []
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        # 最后一步之后的状态取持有期结束时刻 steps[-1]+H 的特征（截断 bootstrap 需要真实的下一状态）
        if self.current_step < len(self.steps):
            t = self.steps[self.current_step]
        else:
            t = self.steps[-1] + self.h
        recent = self.returns_history[-20:]
        global_state = [
            self.drawdown * 10,
            (np.std(recent) * 10) if len(recent) > 1 else 0.0,
            self.positions[self.positions > 0].sum(),
            -self.positions[self.positions < 0].sum(),
        ]
        state = np.concatenate([
            self.m.features[t].ravel(),
            self.positions / config.MAX_POSITION_SIZE,
            global_state,
        ])
        return state.astype(np.float32)

    def _action_to_positions(self, action: np.ndarray) -> np.ndarray:
        target = np.clip(action, -1.0, 1.0) * config.MAX_POSITION_SIZE
        long_sum = target[target > 0].sum()
        short_sum = -target[target < 0].sum()
        if long_sum > config.MAX_TOTAL_LONG:
            target[target > 0] *= config.MAX_TOTAL_LONG / long_sum
        if short_sum > config.MAX_TOTAL_SHORT:
            target[target < 0] *= config.MAX_TOTAL_SHORT / short_sum
        gross = np.abs(target).sum()
        if gross > config.MAX_LEVERAGE:
            target *= config.MAX_LEVERAGE / gross
        # 回撤风控（可选）：回撤超过阈值时仓位减半。默认关闭——回撤只在创新高时复位，
        # 4.5% 阈值下等权多头 91~97% 的步都处于减半状态，等于恒定 0.5 倍杠杆，并使夏普依赖仓位大小
        if config.DRAWDOWN_DELEVER and self.drawdown >= config.EMERGENCY_STOP_DRAWDOWN:
            target *= 0.5
        return target

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行一步：在 close[t] 调仓，持有到 close[t+H]"""
        t = self.steps[self.current_step]
        target = self._action_to_positions(np.asarray(action, dtype=float))

        turnover = np.abs(target - self.positions).sum()
        cost = turnover * (config.TRADING_FEE + config.SLIPPAGE)

        asset_ret = self.m.close[t + self.h] / self.m.close[t] - 1
        funding = self.m.funding[t + 1:t + self.h + 1].sum(axis=0)
        gross_ret = float(np.dot(target, asset_ret))
        funding_cost = float(np.dot(target, funding))
        net_ret = gross_ret - funding_cost - cost

        # 持有期结束后仓位随价格漂移（用于下一步计算换手）
        grown = target * (1 + asset_ret)
        self.positions = grown / max(1 + net_ret, 1e-6)

        prev_dd = self.drawdown
        self.capital *= (1 + net_ret)
        self.peak_equity = max(self.peak_equity, self.capital)
        self.drawdown = (self.peak_equity - self.capital) / self.peak_equity
        self.returns_history.append(net_ret)
        self.turnover_history.append(turnover)
        self.equity_curve.append(self.capital)

        # 对数收益 = Kelly 增长率，本身已惩罚方差（≈ r - r²/2）。旧的 r - 5r² - 2Δdd 在日波动 ~2.3% 下
        # 对任何正敞口期望为负，最优策略是空仓，这是 PPO 策略坍缩到不交易的原因
        reward = config.REWARD_SCALE * (
            np.log1p(max(net_ret, -0.99))
            - config.DRAWDOWN_PENALTY * max(0.0, self.drawdown - prev_dd)
        )

        self.current_step += 1
        # terminated: 真实终止（爆仓线），后续价值为 0
        # truncated: 仅因 episode 长度/区间结束而截断，训练时应对下一状态做 bootstrap
        terminated = self.capital <= self.initial_capital * 0.5
        truncated = (not terminated) and self.current_step >= len(self.steps)
        done = terminated or truncated

        info = {
            'equity': self.capital,
            'drawdown': self.drawdown,
            'return': net_ret,
            'turnover': turnover,
            'positions': target,
            'terminated': terminated,
            'truncated': truncated,
        }
        return self._get_state(), reward, done, info

    def get_metrics(self) -> Dict[str, float]:
        """计算绩效指标（按决策周期的净收益）"""
        if len(self.returns_history) < 2:
            return {}
        return compute_metrics(np.array(self.returns_history), self.h,
                               turnover=np.array(self.turnover_history))


def compute_metrics(returns: np.ndarray, bars_per_step: int, turnover: np.ndarray = None) -> Dict[str, float]:
    periods_per_year = 365 * 6 / bars_per_step  # 4h K 线每天 6 根
    equity = np.cumprod(1 + returns)
    total_return = equity[-1] - 1
    years = len(returns) / periods_per_year
    annual_return = equity[-1] ** (1 / years) - 1 if equity[-1] > 0 else -1.0
    std = returns.std()
    sharpe = returns.mean() / std * np.sqrt(periods_per_year) if std > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))
    max_dd = ((np.concatenate([[1.0], equity]) - peak) / peak).min()
    out = {
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'volatility': std * np.sqrt(periods_per_year),
        'calmar': annual_return / abs(max_dd) if max_dd < 0 else 0.0,
    }
    if turnover is not None:
        out['avg_turnover'] = float(turnover.mean())
    return out


def load_market() -> MarketArrays:
    from data_loader import load_all_data, align_dataframes, calculate_returns
    from features import build_feature_matrix
    data = load_all_data()
    data = align_dataframes(data)
    data = calculate_returns(data)
    data = build_feature_matrix(data)
    return MarketArrays(data)


if __name__ == "__main__":
    print("加载数据...")
    market = load_market()
    env = TradingEnvironment(market, end=config.TRAIN_END)
    print(f"币种: {len(env.symbols)}, 状态维度: {env.state_dim}, 决策步数: {len(env.decision_idx)}")

    # 基准：随机策略 & 等权多头
    rng = np.random.default_rng(0)
    for name, policy in [
        ('随机', lambda s: rng.uniform(-1, 1, env.action_dim)),
        ('等权多头', lambda s: np.full(env.action_dim, 1.0)),
    ]:
        state, done = env.reset(), False
        while not done:
            state, _, done, _ = env.step(policy(state))
        m = env.get_metrics()
        print(f"{name}: 年化 {m['annual_return']:.2%}, 夏普 {m['sharpe_ratio']:.2f}, 回撤 {m['max_drawdown']:.2%}")
