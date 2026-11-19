"""仓位管理与风控

约定：模型输出的是"预测收益率"（量级 ~0.1%~1%），不能直接当仓位比例用。
allocate_portfolio 先把预测做横截面标准化得到 [-1, 1] 的信号强度，再乘以最大仓位。
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import config
from accounting import BARS_PER_DAY

BARS_PER_YEAR = 365 * BARS_PER_DAY


def calculate_volatility_target_position(price_series: pd.Series, target_vol: float = None) -> float:
    """波动率目标法：仓位 = 目标年化波动 / 历史年化波动"""
    if target_vol is None:
        target_vol = config.TARGET_VOLATILITY

    returns = price_series.pct_change().dropna()
    if len(returns) < 20:
        return 0.0

    historical_vol = returns.std() * np.sqrt(BARS_PER_YEAR)
    if historical_vol <= 0:
        return 0.0

    return float(np.clip(target_vol / historical_vol, 0, config.MAX_POSITION_SIZE))


def predictions_to_signals(predictions: Dict[str, float]) -> Dict[str, float]:
    """预测收益率 -> 横截面标准化信号，取值 [-1, 1]（|z| >= 2 视为满信号）"""
    if not predictions:
        return {}
    symbols = list(predictions.keys())
    values = np.array([predictions[s] for s in symbols], dtype=float)
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return {s: 0.0 for s in symbols}
    mu = values[finite].mean()
    sd = values[finite].std()
    if sd <= 0:
        return {s: 0.0 for s in symbols}
    z = np.where(finite, (values - mu) / sd, 0.0)
    signals = np.clip(z / 2.0, -1.0, 1.0)
    return {s: float(v) for s, v in zip(symbols, signals)}


def calculate_dynamic_position(
    signal: float,
    current_drawdown: float,
    volatility: float = None,
    price_series: pd.Series = None,
) -> float:
    """动态仓位：信号强度 × 最大仓位，再受波动率目标与回撤风控约束

    signal: 横截面标准化后的信号，取值 [-1, 1]
    volatility: 该品种单根 4h K 线收益率的滚动标准差（可选）
    """
    signal = float(np.clip(signal, -1.0, 1.0))
    base_position = abs(signal) * config.MAX_POSITION_SIZE

    # 波动率目标：优先用传入的波动率，否则用价格序列估计
    vol_cap = None
    if volatility is not None and np.isfinite(volatility) and volatility > 0:
        annual_vol = volatility * np.sqrt(BARS_PER_YEAR)
        vol_cap = float(np.clip(config.TARGET_VOLATILITY / annual_vol, 0, config.MAX_POSITION_SIZE))
    elif price_series is not None and len(price_series) >= 20:
        vol_cap = calculate_volatility_target_position(price_series)
    if vol_cap is not None:
        base_position = min(base_position, vol_cap)

    # 回撤风控（可选，默认关闭）：回撤越大，仓位越小（最多减到 20%）
    if config.DRAWDOWN_DELEVER and current_drawdown >= config.POSITION_REDUCE_THRESHOLD:
        span = config.MAX_DRAWDOWN_LIMIT - config.POSITION_REDUCE_THRESHOLD
        drawdown_factor = 1 - (current_drawdown - config.POSITION_REDUCE_THRESHOLD) / span
        base_position *= float(np.clip(drawdown_factor, 0.2, 1.0))

    final_position = np.sign(signal) * base_position
    return float(np.clip(final_position, -config.MAX_POSITION_SIZE, config.MAX_POSITION_SIZE))


def allocate_portfolio(
    predictions: Dict[str, float],
    volatilities: Dict[str, float],
    current_drawdown: float,
    price_data: Dict[str, pd.Series] = None,
    top_n_long: int = None,
    top_n_short: int = None,
    current_positions: Dict[str, float] = None,
    retain_rank: int = None,
) -> Dict[str, float]:
    """组合仓位分配：横截面标准化 -> 多头前 N / 空头后 N -> 动态仓位 -> 总仓位归一化"""
    if top_n_long is None:
        top_n_long = config.TOP_N_LONG
    if top_n_short is None:
        top_n_short = config.TOP_N_SHORT

    signals = predictions_to_signals(predictions)
    ranked = sorted(signals.items(), key=lambda x: x[1], reverse=True)

    long_symbols = [s for s, sig in ranked[:top_n_long] if sig > 0]
    short_symbols = [s for s, sig in ranked[::-1][:top_n_short] if sig < 0 and s not in long_symbols]

    if retain_rank is not None:
        if retain_rank < max(top_n_long, top_n_short):
            raise ValueError('retain_rank must cover the entry ranks')
        held = current_positions or {}
        def buffered(order, entries, count, direction):
            retained = [s for s, sig in order[:retain_rank]
                        if held.get(s, 0) * direction > 0 and sig * direction > 0]
            # Retain up to the original number of positions; fill vacancies only.
            return (retained + [s for s in entries if s not in retained])[:count]
        long_symbols = buffered(ranked, long_symbols, top_n_long, 1)
        short_symbols = buffered(ranked[::-1], short_symbols, top_n_short, -1)

    positions: Dict[str, float] = {}
    for symbol in long_symbols + short_symbols:
        vol = volatilities.get(symbol) if volatilities else None
        price_series = price_data.get(symbol) if price_data else None
        pos = calculate_dynamic_position(signals[symbol], current_drawdown, vol, price_series)
        if pos != 0.0:
            positions[symbol] = pos

    # 归一化：总仓位不超过 100%
    total_abs_position = sum(abs(p) for p in positions.values())
    if total_abs_position > 1.0:
        scale_factor = 1.0 / total_abs_position
        positions = {s: p * scale_factor for s, p in positions.items()}

    return positions


def stop_loss_triggered(
    current_positions: Dict[str, float],
    entry_prices: Dict[str, float],
    current_prices: Dict[str, float],
) -> List[str]:
    """返回触发止损的品种列表（相对开仓价亏损超过 STOP_LOSS_PCT）"""
    triggered = []
    for symbol, position in current_positions.items():
        if position == 0 or symbol not in entry_prices or symbol not in current_prices:
            continue
        entry_price = entry_prices[symbol]
        current_price = current_prices[symbol]
        if entry_price <= 0:
            continue
        if position > 0:
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - current_price) / entry_price
        if pnl_pct < -config.STOP_LOSS_PCT:
            triggered.append(symbol)
    return triggered


def calculate_leverage(positions: Dict[str, float]) -> float:
    """计算当前杠杆倍数（总名义仓位 / 权益）"""
    return sum(abs(p) for p in positions.values())


def check_risk_limits(
    positions: Dict[str, float],
    current_drawdown: float,
) -> Tuple[bool, str]:
    """检查风控限制"""
    if current_drawdown >= config.MAX_DRAWDOWN_LIMIT:
        return False, f"达到最大回撤限制 {current_drawdown:.2%} >= {config.MAX_DRAWDOWN_LIMIT:.2%}"

    leverage = calculate_leverage(positions)
    if leverage > config.MAX_LEVERAGE:
        return False, f"杠杆超限 {leverage:.2f}x > {config.MAX_LEVERAGE}x"

    for symbol, pos in positions.items():
        if abs(pos) > config.MAX_POSITION_SIZE + 1e-9:
            return False, f"{symbol} 仓位超限 {abs(pos):.2%} > {config.MAX_POSITION_SIZE:.2%}"

    return True, "风控检查通过"


if __name__ == "__main__":
    # 预测值是 4h 收益率量级
    predictions = {
        'BTCUSDT': 0.005,
        'ETHUSDT': 0.003,
        'BNBUSDT': -0.002,
        'SOLUSDT': 0.001,
        'XRPUSDT': -0.004,
    }
    volatilities = {s: 0.01 for s in predictions.keys()}

    positions = allocate_portfolio(predictions, volatilities, current_drawdown=0.02)

    print("预测收益 -> 信号:")
    signals = predictions_to_signals(predictions)
    for s, p in predictions.items():
        print(f"  {s}: {p:+.2%} -> {signals[s]:+.2f}")

    print("\n分配仓位:")
    for s, pos in positions.items():
        print(f"  {s}: {pos:+.2%}")

    print(f"\n总杠杆: {calculate_leverage(positions):.2f}x")
    passed, msg = check_risk_limits(positions, 0.02)
    print(f"风控检查: {msg}")
