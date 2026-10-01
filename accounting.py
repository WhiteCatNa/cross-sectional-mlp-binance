"""组合记账、绩效指标与资金费分桶的唯一实现

组合策略（ensemble_strategy）、强化学习环境（rl_environment）、因子策略（factor_strategy）、
差距诊断（gap_analysis）与数据加载（universe / data_loader）都调用这里，避免几份实现各自漂移。

时间约定（4h K 线）：
- 第 t 根 K 线收盘时以权重 w 建仓（权益占比，正多负空），持有到第 t+H 根收盘
- 换手 = |w - 漂移后的旧仓位|；成本 = Σ 换手_i × 成本率_i（成本率可以是标量或逐币向量）
- 净收益 = w·持有期收益 - w·持有期资金费 - 成本（多头支付正资金费）
- 持有期结束后仓位随价格漂移：pos' = w ⊙ (1 + 收益) / (1 + 净收益)
- 资金费结算按 floor(结算时间, 4h) 归入 K 线桶并求和：2h/4h 结算周期的结算点不会被丢弃；
  结算发生在 [桶开盘, 桶收盘) 之内，持有这根 K 线的仓位承担它
"""
from typing import Dict

import numpy as np
import pandas as pd

BAR = pd.Timedelta("4h")                       # K 线周期
BARS_PER_DAY = int(pd.Timedelta("1D") / BAR)   # 每天的 K 线根数（6）


def hold(w: np.ndarray, pos: np.ndarray, asset_ret: np.ndarray, funding: np.ndarray, cost_rate):
    """一个持有期的记账。返回 (净收益, 持有期末漂移后的仓位, 换手, 成本)"""
    dw = np.abs(w - pos)
    turnover = float(dw.sum())
    cost = float(dw @ cost_rate) if np.ndim(cost_rate) else turnover * float(cost_rate)
    net = float(w @ asset_ret - w @ funding - cost)
    new_pos = w * (1 + asset_ret) / max(1 + net, 1e-6)
    return net, new_pos, turnover, cost


def performance(returns, periods_per_year: float) -> Dict[str, float]:
    """按持有期净收益序列计算绩效（标准差为总体标准差 ddof=0）"""
    r = np.asarray(returns, dtype=float)
    equity = np.cumprod(1 + r)
    years = len(r) / periods_per_year
    ann = equity[-1] ** (1 / years) - 1 if equity[-1] > 0 else -1.0
    sd = r.std()
    e = np.concatenate([[1.0], equity])
    mdd = (e / np.maximum.accumulate(e) - 1).min()
    return {
        'total_return': equity[-1] - 1,
        'annual_return': ann,
        'sharpe_ratio': r.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else 0.0,
        'max_drawdown': mdd,
        'volatility': sd * np.sqrt(periods_per_year),
        'calmar': ann / abs(mdd) if mdd < 0 else 0.0,
    }


def funding_buckets(calc_time_ms, rates, how: str = "sum") -> pd.Series:
    """资金费结算归入 4h K 线桶：how='sum' 为桶内结算之和（记账用），how='last' 为桶内最后一次费率（特征用）"""
    ts = pd.to_datetime(np.asarray(calc_time_ms), unit="ms").floor("4h")
    g = pd.Series(np.asarray(rates, dtype=float)).groupby(ts)
    return g.sum() if how == "sum" else g.last()
