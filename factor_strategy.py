"""低换手只做多因子策略（规则版，替代 RL 选币）

依据（results/factor/ 下的复核结果）：
- 16 币上做空 bottom-k 在所有信号下都亏：高波动币的极端上涨是单边离群值，rank IC 看不到，但主导空头 P&L
- 日频重排 top-k 的换手 0.3~0.4/天，成本 ~12%/年，吃掉大部分信号
- 横截面上唯一稳定的信号是低波动（IC≈-0.07，排名日自相关≈0.89，慢变量）

规则：
1. 选币：按 -volatility 横截面得分选 top-K；已持有的币只要仍在前 K+BUFFER 名就保留（滞回），减少成员更替
2. 权重：成员不变时让仓位随价格漂移，不做等权再平衡
3. 敞口：目标波动率——用过去 VOL_LOOKBACK_DAYS 天日收益协方差估计组合波动，总敞口 = min(MAX_GROSS, TARGET_VOL / 估计波动)；
   目标敞口与当前敞口相差不足 GROSS_BAND 时不调

时间约定与成本口径与 rl_environment.TradingEnvironment 完全一致：close[t] 决策，持有到 close[t+H]，
成本 = 换手 ×(手续费+滑点)，持有期资金费按真实结算点计入。
"""
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

import config_rl as config
from rl_environment import FEATURE_COLS, MarketArrays, compute_metrics, load_market

OUT_DIR = config.RESULTS_DIR / "factor"


@dataclass
class FactorParams:
    top_k: int = 4
    buffer: int = 4  # 持有币的排名在 top_k+buffer 内就不换
    target_vol: Optional[float] = 0.20  # 年化目标波动率；None 表示恒定满仓（总敞口 MAX_GROSS）
    vol_lookback_days: int = 30
    max_gross: float = 1.0  # 只做多，不加杠杆（实测杠杆 >1 对多头策略无益）
    gross_band: float = 0.10  # 总敞口变化小于该值且成员不变时不交易
    signal: str = 'volatility'  # 选币因子（取负号：低者优先）
    fee: float = config.TRADING_FEE
    slippage: float = config.SLIPPAGE
    horizon: int = config.REBALANCE_INTERVAL


def decision_indices(market: MarketArrays, start: Optional[str], end: Optional[str], h: int) -> np.ndarray:
    """与 TradingEnvironment 相同的决策点：[max(start, LOOKBACK), end - h) 每 h 根一次"""
    lo = max(market.index_of(start, 0), config.LOOKBACK_BARS)
    hi = market.index_of(end, len(market.index)) - h
    return np.arange(lo, hi, h)


def portfolio_vol(market: MarketArrays, t: int, weights: np.ndarray, lookback_days: int) -> float:
    """用 t 之前（含 t）的日收益估计组合年化波动；不使用 t 之后的数据"""
    idx = t - 6 * np.arange(lookback_days + 1)[::-1]  # 4h K 线每天 6 根
    idx = idx[idx >= 0]
    px = market.close[idx]
    daily = px[1:] / px[:-1] - 1
    if len(daily) < 5:
        return np.nan
    cov = np.cov(daily, rowvar=False)
    return float(np.sqrt(max(weights @ cov @ weights, 0.0) * 365))


def select(scores: np.ndarray, held: np.ndarray, k: int, buffer: int) -> np.ndarray:
    """滞回选币：保留排名仍在前 k+buffer 的持仓，再按得分从高到低补足到 k 个"""
    order = np.argsort(-scores)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(scores))
    keep = [i for i in np.flatnonzero(held) if rank[i] < k + buffer]
    keep = sorted(keep, key=lambda i: rank[i])[:k]
    for i in order:
        if len(keep) >= k:
            break
        if i not in keep:
            keep.append(i)
    chosen = np.zeros(len(scores), dtype=bool)
    chosen[keep] = True
    return chosen


def run_backtest(market: MarketArrays, params: FactorParams, start: Optional[str] = None,
                 end: Optional[str] = None, exclude: Sequence[str] = ()) -> Dict:
    """向量化回测；返回净收益序列、毛收益/成本/资金费拆解和每步持仓"""
    h = params.horizon
    steps = decision_indices(market, start, end, h)
    n = len(market.symbols)
    allowed = np.array([s not in set(exclude) for s in market.symbols])
    sig_idx = FEATURE_COLS.index(params.signal)

    positions = np.zeros(n)
    rows = []
    for t in steps:
        scores = -market.features[t, :, sig_idx].astype(float)
        scores[~allowed] = -np.inf
        held = positions > 0
        chosen = select(scores, held, params.top_k, params.buffer)
        base = chosen / chosen.sum()

        if params.target_vol is None:
            gross = params.max_gross
        else:
            vol = portfolio_vol(market, t, base, params.vol_lookback_days)
            gross = params.max_gross if not np.isfinite(vol) or vol <= 0 else min(params.max_gross, params.target_vol / vol)

        same_members = np.array_equal(chosen, held)
        if same_members and abs(gross - positions.sum()) < params.gross_band:
            target = positions.copy()  # 不交易，仓位继续漂移
        else:
            target = base * gross

        turnover = np.abs(target - positions).sum()
        cost = turnover * (params.fee + params.slippage)
        asset_ret = market.close[t + h] / market.close[t] - 1
        funding = market.funding[t + 1:t + h + 1].sum(axis=0)
        gross_ret = float(target @ asset_ret)
        funding_cost = float(target @ funding)
        net = gross_ret - funding_cost - cost
        positions = target * (1 + asset_ret) / max(1 + net, 1e-6)
        rows.append((market.index[t], net, gross_ret, funding_cost, cost, turnover, target.sum(), target))

    df = pd.DataFrame(rows, columns=['timestamp', 'net', 'gross', 'funding', 'cost', 'turnover', 'exposure', 'weights'])
    return {'df': df, 'metrics': compute_metrics(df['net'].values, h, turnover=df['turnover'].values)}


def equal_long(market: MarketArrays, start=None, end=None, target_vol=None, **kw) -> Dict:
    """基准：16 币等权多头（可选同样的目标波动率），用同一引擎，保证可比"""
    p = FactorParams(top_k=len(market.symbols), buffer=0, target_vol=target_vol, **kw)
    return run_backtest(market, p, start, end)


SPLITS = {
    'train': (None, config.TRAIN_END),
    'val': (config.TRAIN_END, config.VAL_END),
    'test': (config.VAL_END, None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--test', action='store_true', help='同时报告测试集（参数定稿后只看一次）')
    parser.add_argument('--top-k', type=int, default=FactorParams.top_k)
    parser.add_argument('--buffer', type=int, default=FactorParams.buffer)
    parser.add_argument('--target-vol', type=float, default=FactorParams.target_vol)
    args = parser.parse_args()

    market = load_market()
    params = FactorParams(top_k=args.top_k, buffer=args.buffer, target_vol=args.target_vol)
    splits = [s for s in SPLITS if s != 'test' or args.test]

    rows = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in splits:
        start, end = SPLITS[split]
        res = run_backtest(market, params, start, end)
        res['df'].drop(columns='weights').to_csv(OUT_DIR / f"returns_{split}.csv", index=False)
        rows.append({'split': split, 'strategy': f"低波多头 top{params.top_k}+buffer{params.buffer}"
                     + (f"+VT{params.target_vol:.0%}" if params.target_vol else ''), **res['metrics']})
        rows.append({'split': split, 'strategy': '等权多头', **equal_long(market, start, end)['metrics']})
        rows.append({'split': split, 'strategy': f"等权多头+VT{params.target_vol:.0%}" if params.target_vol else '等权多头(同)',
                     **equal_long(market, start, end, target_vol=params.target_vol)['metrics']})

    report = pd.DataFrame(rows)
    report.to_csv(OUT_DIR / "summary.csv", index=False)
    pd.Series(asdict(params)).to_csv(OUT_DIR / "params.csv", header=['value'])

    fmt = report.copy()
    for c in ['total_return', 'annual_return', 'max_drawdown', 'volatility']:
        fmt[c] = fmt[c].map('{:.1%}'.format)
    for c in ['sharpe_ratio', 'calmar', 'avg_turnover']:
        fmt[c] = fmt[c].map('{:.2f}'.format)
    pd.set_option('display.width', 200)
    print(fmt.to_string(index=False))


if __name__ == "__main__":
    main()
