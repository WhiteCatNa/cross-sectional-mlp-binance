"""回测引擎

账务模型（永续合约、逐 K 线结算）：
- 持仓以合约数量 units 记录（正=多、负=空），每根 K 线按收盘价把盈亏结算进 capital
- 目标仓位以"权益占比"给出；下单时 units = 权重 × 权益 / 价格，交易成本按成交名义价值收取
- 权益曲线每根 K 线记录一次，与时间索引一一对应（无持仓时也记录）
- 收盘信号与止损在下一根 K 线开盘执行；同次止损后不重新开仓
- 精确开盘时刻的资金费先由旧仓结算，再成交；桶内资金费由新仓承担
- 资金费名义价值使用 K 线开盘价近似（本地未提供结算标记价）
- 权益 <= 0 时强制清算全部持仓并停止回测（bankrupt_at 记录时刻）
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, field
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
    funding_history: pd.DataFrame = field(default_factory=pd.DataFrame)


class Backtester:
    """回测引擎"""

    MIN_TRADE_FRACTION = 0.001  # 忽略小于权益 0.1% 的微小调整

    def __init__(self, initial_capital: float = None, trading_fee: float = None, slippage: float = None,
                 retain_rank: int = None, no_trade_band: float = 0.0, liquidate_at_end: bool = False,
                 decision_hour: int = None, enable_stop_loss: bool = True):
        self.initial_capital = initial_capital if initial_capital is not None else config.INITIAL_CAPITAL
        self.trading_fee = trading_fee if trading_fee is not None else config.TRADING_FEE
        self.slippage = slippage if slippage is not None else config.SLIPPAGE

        if not np.isfinite(no_trade_band) or no_trade_band < 0:
            raise ValueError("no_trade_band must be finite and nonnegative")
        self.retain_rank, self.no_trade_band = retain_rank, no_trade_band
        self.liquidate_at_end = liquidate_at_end
        # P2 (2026-11-15): the institutional replay has no single-coin stop loss. Screening paths that
        # claim comparability with it can disable the 3% stop explicitly; the default keeps legacy runs.
        self.enable_stop_loss = bool(enable_stop_loss)
        if decision_hour is not None and decision_hour not in range(0, 24, 4):
            raise ValueError('decision_hour must be a UTC 4h candle open hour')
        self.decision_hour = decision_hour
        self.funding_history = []
        self.price_pnl = self.trading_cost = self.funding_pnl = 0.0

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
            pnl = units * (price - self.last_price[symbol])
            self.capital += pnl
            self.price_pnl += pnl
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
        self.trading_cost += cost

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
            predictions, volatilities, self.current_drawdown, price_data,
            current_positions=self.position_weights(), retain_rank=self.retain_rank
        )

        # A band never blocks exits, flips or a reduction required by a risk cap.
        from position_manager import calculate_dynamic_position
        current = self.position_weights()
        for symbol, target in list(target_positions.items()):
            old = current.get(symbol, 0.0)
            cap = abs(calculate_dynamic_position(np.sign(target), self.current_drawdown,
                                                 volatilities.get(symbol)))
            if (old * target > 0 and abs(old - target) < self.no_trade_band
                    and abs(old) <= cap):
                target_positions[symbol] = old
        gross = sum(map(abs, target_positions.values()))
        if gross > 1.0:
            target_positions = {s: w / gross for s, w in target_positions.items()}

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
            'net_exposure': sum(weights.values()),
            'price_pnl': self.price_pnl, 'trading_cost': self.trading_cost,
            'funding_pnl': self.funding_pnl,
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

        start_i = config.LOOKBACK_BARS + 1
        if start is not None:
            # start is the first permitted SIGNAL candle; execution is later.
            start_i = max(start_i, int(common_index.searchsorted(pd.Timestamp(start), side='left')) + 1)

        if rebalance_interval < 1:
            raise ValueError("rebalance_interval must be positive")
        if not common_index.is_unique or not common_index.is_monotonic_increasing:
            raise ValueError("K-line timestamps must be sorted and unique")
        # Do not silently jump over missing candles and skip settlement events.
        live_index = common_index[max(start_i - 1, 0):]
        if (live_index.to_series().diff().dropna() != pd.Timedelta(hours=4)).any():
            raise ValueError("Evaluation window contains missing 4h candles")
        opens = np.stack([data[s]['open'].reindex(common_index).values for s in symbols], axis=1)
        if not np.isfinite(opens).all() or not np.isfinite(closes).all() or (opens <= 0).any() or (closes <= 0).any():
            raise ValueError("Prices must be positive and finite")
        boundary, inside = self._funding_arrays(data, symbols, common_index)

        for i in range(max(start_i, 1), len(common_index)):
            timestamp = common_index[i]  # actual next-bar open execution time (UTC)
            current_open = dict(zip(symbols, map(float, opens[i])))
            current_close = dict(zip(symbols, map(float, closes[i])))
            # Existing units bear the gap and exact-open funding before orders.
            self.mark_to_market(current_open)
            self._settle_funding(timestamp, symbols, boundary[i], current_open)
            if self.capital <= 0:
                self._liquidate(timestamp, current_open)
                self._record(timestamp)
                break

            # Signals, volatility and stops use the PREVIOUS completed candle only.
            previous_close = dict(zip(symbols, map(float, closes[i - 1])))
            stopped = (stop_loss_triggered(self.position_weights(), self.entry_prices, previous_close)
                       if self.enable_stop_loss else set())
            for symbol in stopped:
                self.execute_trade(symbol, 0.0, current_open[symbol], timestamp, reason='stop_loss')
            j = i - 1
            is_decision = (j % rebalance_interval == 0 if self.decision_hour is None
                           else common_index[j].hour == self.decision_hour)
            if is_decision:
                pp = {s: float(preds[j, k]) for k, s in enumerate(symbols)
                      if s not in stopped and np.isfinite(preds[j, k])}
                vv = {s: float(vols[j, k]) for k, s in enumerate(symbols)}
                if pp:
                    self.rebalance(timestamp, pp, vv, current_open)
            # Intrabar settlements apply to the units held after open execution.
            # Mark prices are unavailable locally: use this candle's OPEN as proxy.
            self._settle_funding(timestamp, symbols, inside[i], current_open)
            self.mark_to_market(current_close)
            if self.capital <= 0:
                self._liquidate(timestamp + pd.Timedelta(hours=4), current_close)
            elif self.liquidate_at_end and i == len(common_index) - 1:
                for s, units in list(self.units.items()):
                    if units:
                        self.execute_trade(s, 0.0, current_close[s], timestamp + pd.Timedelta(hours=4), reason='fold_end')
            self._record(timestamp + pd.Timedelta(hours=4))
            if self.bankrupt_at is not None:
                break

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
            funding_history=pd.DataFrame(self.funding_history),
        )

    @staticmethod
    def _funding_arrays(data, symbols, index):
        """Exact-open settles old units; later events in [open, close) settle new units.

        Bucket-only synthetic inputs are interpreted as exact-open settlements.
        Real data from data_loader preserves millisecond settlement timestamps.
        """
        boundary = np.zeros((len(index), len(symbols)))
        inside = np.zeros_like(boundary)
        ns = index.to_numpy(dtype='datetime64[ns]').astype(np.int64)
        for k, s in enumerate(symbols):
            frame = data[s]
            if frame.attrs.get('funding_missing'):
                raise ValueError(f"{s}: funding file missing")
            events = frame.attrs.get('funding_events')
            if events is None:
                if 'funding_settle' not in frame:
                    raise ValueError(f"{s}: funding settlements missing")
                values = frame['funding_settle'].reindex(index).to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"{s}: funding settlements not finite")
                boundary[:, k] = values
                continue
            if not events:
                raise ValueError(f"{s}: funding events empty")
            times = np.array([int(t) * 1_000_000 for t, _ in events], dtype=np.int64)
            rates = np.array([r for _, r in events], dtype=float)
            if not np.isfinite(rates).all() or len(np.unique(times)) != len(times):
                raise ValueError(f"{s}: invalid/duplicate funding events")
            rows = np.searchsorted(ns, times, side='right') - 1
            valid = (rows >= 0) & (times < ns[-1] + pd.Timedelta(hours=4).value)
            rows, times, rates = rows[valid], times[valid], rates[valid]
            exact = times == ns[rows]
            np.add.at(boundary[:, k], rows[exact], rates[exact])
            np.add.at(inside[:, k], rows[~exact], rates[~exact])
        return boundary, inside

    def _settle_funding(self, timestamp, symbols, rates, prices):
        for s, rate in zip(symbols, rates):
            units = self.units.get(s, 0.0)
            if units and rate:
                pnl = -units * prices[s] * float(rate)
                self.capital += pnl
                self.funding_pnl += pnl
                self.funding_history.append({'bar_open': timestamp, 'symbol': s,
                    'units': units, 'rate_sum': float(rate), 'price_proxy': prices[s], 'pnl': pnl})
        self._update_drawdown()

    def _liquidate(self, timestamp, prices):
        for s, units in list(self.units.items()):
            if units:
                self.execute_trade(s, 0.0, prices[s], timestamp, reason='liquidation')
        self.bankrupt_at = timestamp

    # ------------------------------------------------------------------ 指标
    def calculate_metrics(self, equity: pd.Series = None) -> Dict[str, float]:
        """计算绩效指标"""
        if equity is None:
            equity = pd.Series([e for _, e in self.equity_curve])
        if len(equity) < 2:
            return {}

        values = np.r_[self.initial_capital, equity.to_numpy(dtype=float)]
        returns = pd.Series(values[1:] / values[:-1] - 1)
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

        max_drawdown = float((values / np.maximum.accumulate(values) - 1).min())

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
            'price_pnl': self.price_pnl, 'trading_cost': self.trading_cost,
            'funding_pnl': self.funding_pnl,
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
