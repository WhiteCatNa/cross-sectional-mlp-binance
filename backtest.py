"""回测引擎

账务模型（永续合约、逐 K 线结算）：
- 持仓以合约数量 units 记录（正=多、负=空），每根 K 线按收盘价把盈亏结算进 capital
- 目标仓位以"权益占比"给出；下单时 units = 权重 × 权益 / 价格，交易成本按成交名义价值收取
- 权益曲线每根 K 线记录一次，与时间索引一一对应（无持仓时也记录）
- 止损每根 K 线检查；被止损的品种在当根 K 线不再重新开仓
- 权益 <= 0 时强制清算全部持仓并停止回测（bankrupt_at 记录时刻）
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
import config
from accounting import BARS_PER_DAY
from position_manager import allocate_portfolio, stop_loss_triggered


@dataclass
class BacktestResult:
    """回测结果"""
    equity_curve: pd.Series
    positions_history: pd.DataFrame
    trades: List[Dict]
    metrics: Dict[str, float]
    bankrupt_at: Optional[pd.Timestamp] = None  # 权益 <= 0 被强制清算的时刻；None 表示没有发生


class Backtester:
    """回测引擎"""

    MIN_TRADE_FRACTION = 0.001  # 忽略小于权益 0.1% 的微小调整

    def __init__(self, initial_capital: float = None, trading_fee: float = None, slippage: float = None):
        self.initial_capital = initial_capital if initial_capital is not None else config.INITIAL_CAPITAL
        self.trading_fee = trading_fee if trading_fee is not None else config.TRADING_FEE
        self.slippage = slippage if slippage is not None else config.SLIPPAGE

        self.capital = self.initial_capital
        self.units: Dict[str, float] = {}  # symbol -> 合约数量（正多负空）
        self.last_price: Dict[str, float] = {}  # symbol -> 最近一次结算价
        self.entry_prices: Dict[str, float] = {}  # symbol -> 开仓价（止损基准）
        self.trades: List[Dict] = []
        self.equity_curve: List[tuple] = []  # (timestamp, equity)
        self.positions_history: List[Dict] = []

        self.peak_equity = self.initial_capital
        self.current_drawdown = 0.0
        self.bankrupt_at: Optional[pd.Timestamp] = None  # 权益 <= 0 时强制清算并停止回测

    # ------------------------------------------------------------------ 账务
    def position_weights(self) -> Dict[str, float]:
        """当前各品种的权益占比（按最近结算价）"""
        if self.capital <= 0:
            return {}
        return {s: u * self.last_price[s] / self.capital for s, u in self.units.items() if u != 0}

    def mark_to_market(self, prices: Dict[str, float]):
        """按最新价格结算所有持仓的盈亏"""
        for symbol, units in self.units.items():
            if units == 0 or symbol not in prices:
                continue
            price = prices[symbol]
            self.capital += units * (price - self.last_price[symbol])
            self.last_price[symbol] = price
        self._update_drawdown()

    def _update_drawdown(self):
        if self.capital > self.peak_equity:
            self.peak_equity = self.capital
        self.current_drawdown = (self.peak_equity - self.capital) / self.peak_equity if self.peak_equity > 0 else 0.0

    def execute_trade(self, symbol: str, target_weight: float, price: float, timestamp: pd.Timestamp,
                      reason: str = 'rebalance'):
        """把 symbol 调整到目标权益占比 target_weight，在 price 成交

        平仓（target_weight == 0）总是全额执行：不受最小成交额限制，权益 <= 0 时也允许（爆仓清算需要）。
        开仓/加仓需要权益 > 0 才能按权益定量。
        """
        if price is None or not np.isfinite(price) or price <= 0:
            return

        is_close = target_weight == 0
        current_units = self.units.get(symbol, 0.0)
        if is_close and current_units == 0:
            return
        if not is_close and self.capital <= 0:
            return

        if current_units != 0:
            # 确保该品种已结算到成交价（正常情况下 mark_to_market 已完成，此处增量为 0）
            self.capital += current_units * (price - self.last_price[symbol])
        self.last_price[symbol] = price

        target_units = 0.0 if is_close else target_weight * self.capital / price
        delta_units = target_units - current_units
        trade_value = abs(delta_units) * price
        if not is_close and trade_value < self.MIN_TRADE_FRACTION * self.capital:
            return

        capital_before = self.capital
        cost = trade_value * (self.trading_fee + self.slippage)
        self.capital -= cost

        trade = {
            'timestamp': timestamp,
            'symbol': symbol,
            'side': 'buy' if delta_units > 0 else 'sell',
            'units_change': delta_units,
            'weight_before': current_units * price / capital_before if capital_before > 0 else np.nan,
            # 扣除本笔成本后的实际权重（按扣费前权益定量，所以会比 target_weight 略大）
            'weight_after': target_units * price / self.capital if self.capital > 0 else np.nan,
            'price': price * (1 + self.slippage * np.sign(delta_units)),
            'value': trade_value,
            'cost': cost,
            'reason': reason,
        }

        # 平仓 / 减仓 / 反手：记录已实现盈亏（相对开仓价）
        closing = current_units != 0 and (
            target_units == 0 or np.sign(target_units) != np.sign(current_units)
            or abs(target_units) < abs(current_units)
        )
        if closing:
            closed_units = current_units if (target_units == 0 or np.sign(target_units) != np.sign(current_units)) \
                else current_units - target_units
            trade['pnl'] = closed_units * (price - self.entry_prices.get(symbol, price))
        self.trades.append(trade)

        # 开仓价：新开或反手时重置；同向加仓取加权平均；同向减仓保留原开仓价
        if current_units == 0 or np.sign(target_units) != np.sign(current_units):
            self.entry_prices[symbol] = price
        elif abs(target_units) > abs(current_units):
            old_entry = self.entry_prices.get(symbol, price)
            self.entry_prices[symbol] = (current_units * old_entry + delta_units * price) / target_units
        if abs(target_units) < 1e-12:
            target_units = 0.0
            self.entry_prices.pop(symbol, None)
        self.units[symbol] = target_units

    # ------------------------------------------------------------------ 调仓
    def rebalance(
        self,
        timestamp: pd.Timestamp,
        predictions: Dict[str, float],
        volatilities: Dict[str, float],
        current_prices: Dict[str, float],
        price_data: Dict[str, pd.Series] = None,
    ):
        """按预测重新分配组合（调用前需已 mark_to_market）"""
        target_positions = allocate_portfolio(
            predictions, volatilities, self.current_drawdown, price_data
        )

        # 先平掉不在目标中的持仓，再建新仓，避免瞬时杠杆超限
        held = set(s for s, u in self.units.items() if u != 0)
        for symbol in sorted(held - set(target_positions)):
            self.execute_trade(symbol, 0.0, current_prices.get(symbol), timestamp)
        for symbol, target in target_positions.items():
            self.execute_trade(symbol, target, current_prices.get(symbol), timestamp)

    def _record(self, timestamp: pd.Timestamp):
        self.equity_curve.append((timestamp, self.capital))
        weights = self.position_weights()
        record = {
            'timestamp': timestamp,
            'equity': self.capital,
            'drawdown': self.current_drawdown,
            'leverage': sum(abs(w) for w in weights.values()),
        }
        for symbol in config.SYMBOLS:
            record[symbol] = weights.get(symbol, 0.0)
        self.positions_history.append(record)

    # ------------------------------------------------------------------ 主循环
    def run(
        self,
        data: Dict[str, pd.DataFrame],
        predictions: Dict[str, pd.Series],
        rebalance_interval: int = None,
        start: Optional[pd.Timestamp] = None,
    ) -> BacktestResult:
        """运行回测。start 给定时只从该时刻开始交易（样本外回测）"""
        if rebalance_interval is None:
            rebalance_interval = config.REBALANCE_INTERVAL

        symbols = [s for s in config.SYMBOLS if s in data and s in predictions]
        if not symbols:
            raise ValueError("没有可回测的币种（data 与 predictions 无交集）")

        common_index = None
        for s in symbols:
            idx = data[s].index
            common_index = idx if common_index is None else common_index.intersection(idx)
        common_index = common_index.sort_values()

        # 预先对齐成数组，避免逐行 .loc
        closes = np.stack([data[s]['close'].reindex(common_index).values for s in symbols], axis=1)
        vols = np.stack([data[s]['volatility'].reindex(common_index).values for s in symbols], axis=1)
        preds = np.stack([predictions[s].reindex(common_index).values for s in symbols], axis=1)

        start_i = config.LOOKBACK_BARS
        if start is not None:
            start_i = max(start_i, int(common_index.searchsorted(pd.Timestamp(start), side='left')))

        for i in range(start_i, len(common_index)):
            timestamp = common_index[i]
            row_close = closes[i]
            current_prices = {s: float(row_close[j]) for j, s in enumerate(symbols) if np.isfinite(row_close[j])}

            # 1) 逐 K 线结算盈亏
            self.mark_to_market(current_prices)

            # 权益 <= 0：按当前价（缺价时用最近结算价）强制清算全部持仓，记录后停止回测
            if self.capital <= 0:
                for symbol in [s for s, u in self.units.items() if u != 0]:
                    self.execute_trade(symbol, 0.0, current_prices.get(symbol, self.last_price[symbol]),
                                       timestamp, reason='liquidation')
                self.bankrupt_at = timestamp
                self._record(timestamp)
                print(f"[LIQUIDATION] {timestamp}: 权益 {self.capital:.2f} <= 0，已清算全部持仓并停止回测")
                break

            # 2) 每根 K 线检查止损；被止损的品种当根不再开仓
            stopped = stop_loss_triggered(self.position_weights(), self.entry_prices, current_prices)
            for symbol in stopped:
                self.execute_trade(symbol, 0.0, current_prices.get(symbol), timestamp, reason='stop_loss')

            # 3) 调仓日
            if i % rebalance_interval == 0:
                current_predictions, current_volatilities, price_series = {}, {}, {}
                for j, s in enumerate(symbols):
                    if s in stopped or s not in current_prices or not np.isfinite(preds[i, j]):
                        continue
                    current_predictions[s] = float(preds[i, j])
                    current_volatilities[s] = float(vols[i, j]) if np.isfinite(vols[i, j]) else 0.0
                    if i >= 60:
                        price_series[s] = pd.Series(closes[i - 59:i + 1, j], index=common_index[i - 59:i + 1])

                if current_predictions:
                    self.rebalance(timestamp, current_predictions, current_volatilities,
                                   current_prices, price_series)

            # 4) 记录权益（每根 K 线一次）
            self._record(timestamp)

        equity_curve = pd.Series(
            [e for _, e in self.equity_curve],
            index=pd.DatetimeIndex([t for t, _ in self.equity_curve]),
            name='equity',
        )
        metrics = self.calculate_metrics(equity_curve)

        return BacktestResult(
            equity_curve=equity_curve,
            positions_history=pd.DataFrame(self.positions_history),
            trades=self.trades,
            metrics=metrics,
            bankrupt_at=self.bankrupt_at,
        )

    # ------------------------------------------------------------------ 指标
    def calculate_metrics(self, equity: pd.Series = None) -> Dict[str, float]:
        """计算绩效指标"""
        if equity is None:
            equity = pd.Series([e for _, e in self.equity_curve])
        if len(equity) < 2:
            return {}

        returns = equity.pct_change().dropna()
        periods_per_year = 365 * BARS_PER_DAY
        total_return = equity.iloc[-1] / self.initial_capital - 1
        years = len(returns) / periods_per_year
        if years > 0 and equity.iloc[-1] > 0:
            annual_return = (equity.iloc[-1] / self.initial_capital) ** (1 / years) - 1
        else:
            annual_return = -1.0

        std = returns.std()
        volatility = std * np.sqrt(periods_per_year)
        sharpe_ratio = returns.mean() / std * np.sqrt(periods_per_year) if std > 0 else 0.0

        cummax = equity.cummax()
        max_drawdown = ((equity - cummax) / cummax).min()

        closes = [t['pnl'] for t in self.trades if 'pnl' in t]
        win_rate = sum(1 for p in closes if p > 0) / len(closes) if closes else 0.0

        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0.0

        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'calmar_ratio': calmar_ratio,
            'total_trades': len(self.trades),
            'final_equity': equity.iloc[-1],
        }


if __name__ == "__main__":
    from data_loader import load_all_data, align_dataframes, calculate_returns
    from features import build_feature_matrix

    print("加载数据...")
    data = load_all_data()
    data = align_dataframes(data)
    data = calculate_returns(data)
    data = build_feature_matrix(data)

    # 使用简单动量策略作为示例
    predictions = {symbol: df['momentum_12'].copy() for symbol, df in data.items()}

    print("\n运行回测...")
    backtester = Backtester()
    result = backtester.run(data, predictions)

    print("\n=== 回测结果 ===")
    for key, value in result.metrics.items():
        if isinstance(value, float):
            if 'return' in key or 'drawdown' in key or 'rate' in key:
                print(f"{key}: {value:.2%}")
            else:
                print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
