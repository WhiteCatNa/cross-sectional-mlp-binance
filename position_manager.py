"""仓位管理与风控"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import config


def calculate_kelly_position(expected_return: float, win_rate: float, volatility: float) -> float:
    """Kelly 公式计算最优仓位"""
    if volatility <= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0

    # Kelly fraction = (p * b - q) / b
    # p = 胜率, q = 1 - p, b = 盈亏比
    # 简化版：f = (expected_return / volatility^2) * kelly_fraction
    kelly_f = (expected_return / (volatility ** 2)) * config.KELLY_FRACTION

    return np.clip(kelly_f, -config.MAX_POSITION_SIZE, config.MAX_POSITION_SIZE)


def calculate_volatility_target_position(price_series: pd.Series, target_vol: float = None) -> float:
    """波动率目标法计算仓位"""
    if target_vol is None:
        target_vol = config.TARGET_VOLATILITY

    # 计算历史波动率（年化）
    returns = price_series.pct_change().dropna()
    if len(returns) < 20:
        return 0.0

    historical_vol = returns.std() * np.sqrt(365 * 6)  # 4h K线，一年约 365*6 根

    if historical_vol <= 0:
        return 0.0

    # 仓位 = 目标波动率 / 历史波动率
    position = target_vol / historical_vol

    return np.clip(position, 0, config.MAX_POSITION_SIZE)


def calculate_dynamic_position(
    prediction: float,
    volatility: float,
    current_drawdown: float,
    price_series: pd.Series = None
) -> float:
    """动态仓位计算（综合多种方法）"""

    # 基础仓位：基于预测强度
    base_position = np.abs(prediction) * config.MAX_POSITION_SIZE

    # 波动率调整
    if price_series is not None and len(price_series) >= 20:
        vol_position = calculate_volatility_target_position(price_series)
        base_position = min(base_position, vol_position)

    # 回撤风控：回撤越大，仓位越小
    if current_drawdown >= config.POSITION_REDUCE_THRESHOLD:
        drawdown_factor = 1 - (current_drawdown - config.POSITION_REDUCE_THRESHOLD) / (config.MAX_DRAWDOWN_LIMIT - config.POSITION_REDUCE_THRESHOLD)
        drawdown_factor = np.clip(drawdown_factor, 0.2, 1.0)  # 最多减到 20%
        base_position *= drawdown_factor

    # 保持方向
    direction = np.sign(prediction)
    final_position = direction * base_position

    return np.clip(final_position, -config.MAX_POSITION_SIZE, config.MAX_POSITION_SIZE)


def allocate_portfolio(
    predictions: Dict[str, float],
    volatilities: Dict[str, float],
    current_drawdown: float,
    price_data: Dict[str, pd.Series] = None,
    top_n_long: int = None,
    top_n_short: int = None
) -> Dict[str, float]:
    """组合仓位分配"""
    if top_n_long is None:
        top_n_long = config.TOP_N_LONG
    if top_n_short is None:
        top_n_short = config.TOP_N_SHORT

    # 排序：预测值从高到低
    sorted_symbols = sorted(predictions.items(), key=lambda x: x[1], reverse=True)

    # 选出做多和做空的币种
    long_symbols = [s for s, p in sorted_symbols[:top_n_long] if p > 0]
    short_symbols = [s for s, p in sorted_symbols[-top_n_short:] if p < 0]

    positions = {}

    # 做多仓位
    for symbol in long_symbols:
        pred = predictions[symbol]
        vol = volatilities.get(symbol, 0.01)
        price_series = price_data.get(symbol) if price_data else None

        pos = calculate_dynamic_position(pred, vol, current_drawdown, price_series)
        positions[symbol] = pos

    # 做空仓位
    for symbol in short_symbols:
        pred = predictions[symbol]
        vol = volatilities.get(symbol, 0.01)
        price_series = price_data.get(symbol) if price_data else None

        pos = calculate_dynamic_position(pred, vol, current_drawdown, price_series)
        positions[symbol] = pos

    # 归一化：确保总仓位不超过 100%
    total_abs_position = sum(abs(p) for p in positions.values())
    if total_abs_position > 1.0:
        scale_factor = 1.0 / total_abs_position
        positions = {s: p * scale_factor for s, p in positions.items()}

    return positions


def apply_stop_loss(
    current_positions: Dict[str, float],
    entry_prices: Dict[str, float],
    current_prices: Dict[str, float]
) -> Dict[str, float]:
    """应用止损规则"""
    new_positions = current_positions.copy()

    for symbol, position in current_positions.items():
        if position == 0 or symbol not in entry_prices:
            continue

        entry_price = entry_prices[symbol]
        current_price = current_prices.get(symbol, entry_price)

        # 计算持仓收益率
        if position > 0:  # 做多
            pnl_pct = (current_price - entry_price) / entry_price
        else:  # 做空
            pnl_pct = (entry_price - current_price) / entry_price

        # 触发止损
        if pnl_pct < -config.STOP_LOSS_PCT:
            new_positions[symbol] = 0.0
            print(f"[STOP LOSS] {symbol}: {pnl_pct:.2%}")

    return new_positions


def calculate_leverage(positions: Dict[str, float]) -> float:
    """计算当前杠杆倍数"""
    total_abs_position = sum(abs(p) for p in positions.values())
    return total_abs_position


def check_risk_limits(
    positions: Dict[str, float],
    current_drawdown: float
) -> Tuple[bool, str]:
    """检查风控限制"""

    # 检查最大回撤
    if current_drawdown >= config.MAX_DRAWDOWN_LIMIT:
        return False, f"达到最大回撤限制 {current_drawdown:.2%} >= {config.MAX_DRAWDOWN_LIMIT:.2%}"

    # 检查杠杆
    leverage = calculate_leverage(positions)
    if leverage > config.MAX_LEVERAGE:
        return False, f"杠杆超限 {leverage:.2f}x > {config.MAX_LEVERAGE}x"

    # 检查单品种仓位
    for symbol, pos in positions.items():
        if abs(pos) > config.MAX_POSITION_SIZE:
            return False, f"{symbol} 仓位超限 {abs(pos):.2%} > {config.MAX_POSITION_SIZE:.2%}"

    return True, "风控检查通过"


if __name__ == "__main__":
    # 测试仓位管理
    predictions = {
        'BTCUSDT': 0.05,
        'ETHUSDT': 0.03,
        'BNBUSDT': -0.02,
        'SOLUSDT': 0.01,
        'XRPUSDT': -0.04,
    }

    volatilities = {s: 0.02 for s in predictions.keys()}

    positions = allocate_portfolio(predictions, volatilities, current_drawdown=0.02)

    print("预测收益:")
    for s, p in predictions.items():
        print(f"  {s}: {p:.2%}")

    print("\n分配仓位:")
    for s, pos in positions.items():
        print(f"  {s}: {pos:.2%}")

    print(f"\n总杠杆: {calculate_leverage(positions):.2f}x")

    passed, msg = check_risk_limits(positions, 0.02)
    print(f"\n风控检查: {msg}")
