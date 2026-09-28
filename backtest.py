"""回测引擎"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
import config
from position_manager import allocate_portfolio, apply_stop_loss, calculate_leverage


@dataclass
class BacktestResult:
    """回测结果"""
    equity_curve: pd.Series
    positions_history: pd.DataFrame
    trades: List[Dict]
    metrics: Dict[str, float]


class Backtester:
    """回测引擎"""

    def __init__(self, initial_capital: float = None, trading_fee: float = None, slippage: float = None):
        self.initial_capital = initial_capital or config.INITIAL_CAPITAL
        self.trading_fee = trading_fee or config.TRADING_FEE
        self.slippage = slippage or config.SLIPPAGE

        self.capital = self.initial_capital
        self.equity_curve = []
        self.positions = {}  # symbol -> position_size (fraction of capital)
        self.entry_prices = {}  # symbol -> entry_price
        self.trades = []
        self.positions_history = []

        self.peak_equity = self.initial_capital
        self.current_drawdown = 0.0

    def execute_trade(self, symbol: str, target_position: float, current_price: float, timestamp: pd.Timestamp):
        """执行交易"""
        current_position = self.positions.get(symbol, 0.0)
        position_change = target_position - current_position

        if abs(position_change) < 0.001:  # 忽略微小调整
            return

        # 计算交易成本
        trade_value = abs(position_change) * self.capital
        cost = trade_value * (self.trading_fee + self.slippage)

        # 记录交易
        trade = {
            'timestamp': timestamp,
            'symbol': symbol,
            'side': 'buy' if position_change > 0 else 'sell',
            'position_change': position_change,
            'price': current_price * (1 + self.slippage * np.sign(position_change)),
            'value': trade_value,
            'cost': cost
        }
        self.trades.append(trade)

        # 更新仓位
        self.capital -= cost
        self.positions[symbol] = target_position

        if target_position != 0:
            self.entry_prices[symbol] = current_price
        elif symbol in self.entry_prices:
            del self.entry_prices[symbol]

    def update_equity(self, current_prices: Dict[str, float]):
        """更新权益"""
        total_position_value = 0.0

        for symbol, position in self.positions.items():
            if symbol in current_prices:
                position_value = position * self.capital * current_prices[symbol] / self.entry_prices.get(symbol, current_prices[symbol])
                total_position_value += position_value

        self.capital += total_position_value

        # 更新峰值和回撤
        if self.capital > self.peak_equity:
            self.peak_equity = self.capital
            self.current_drawdown = 0.0
        else:
            self.current_drawdown = (self.peak_equity - self.capital) / self.peak_equity

        self.equity_curve.append(self.capital)

    def rebalance(
        self,
        timestamp: pd.Timestamp,
        predictions: Dict[str, float],
        volatilities: Dict[str, float],
        current_prices: Dict[str, float],
        price_data: Dict[str, pd.Series] = None
    ):
        """调仓"""
        # 应用止损
        self.positions = apply_stop_loss(self.positions, self.entry_prices, current_prices)

        # 计算目标仓位
        target_positions = allocate_portfolio(
            predictions, volatilities, self.current_drawdown, price_data
        )

        # 执行交易
        all_symbols = set(self.positions.keys()) | set(target_positions.keys())
        for symbol in all_symbols:
            target_pos = target_positions.get(symbol, 0.0)
            current_price = current_prices.get(symbol)

            if current_price is None or current_price <= 0:
                continue

            self.execute_trade(symbol, target_pos, current_price, timestamp)

        # 更新权益
        self.update_equity(current_prices)

        # 记录仓位历史
        position_record = {
            'timestamp': timestamp,
            'equity': self.capital,
            'drawdown': self.current_drawdown,
            'leverage': calculate_leverage(self.positions)
        }
        for symbol in config.SYMBOLS:
            position_record[symbol] = self.positions.get(symbol, 0.0)

        self.positions_history.append(position_record)

    def run(
        self,
        data: Dict[str, pd.DataFrame],
        predictions: Dict[str, pd.Series],
        rebalance_interval: int = None
    ) -> BacktestResult:
        """运行回测"""
        if rebalance_interval is None:
            rebalance_interval = config.REBALANCE_INTERVAL

        # 获取共同时间索引
        common_index = None
        for df in data.values():
            if common_index is None:
                common_index = df.index
            else:
                common_index = common_index.intersection(df.index)

        common_index = sorted(common_index)

        # 逐时间点回测
        for i, timestamp in enumerate(common_index):
            # 跳过前期（用于计算特征）
            if i < config.LOOKBACK_BARS:
                continue

            # 调仓时点
            if i % rebalance_interval == 0:
                # 收集当前时点的预测、波动率和价格
                current_predictions = {}
                current_volatilities = {}
                current_prices = {}
                price_series = {}

                for symbol in config.SYMBOLS:
                    if symbol not in data or symbol not in predictions:
                        continue

                    df = data[symbol]
                    if timestamp not in df.index:
                        continue

                    pred_series = predictions[symbol]
                    if timestamp not in pred_series.index:
                        continue

                    current_predictions[symbol] = pred_series.loc[timestamp]
                    current_volatilities[symbol] = df.loc[timestamp, 'volatility']
                    current_prices[symbol] = df.loc[timestamp, 'close']

                    # 提供历史价格序列用于波动率计算
                    hist_data = df.loc[:timestamp, 'close']
                    if len(hist_data) >= 20:
                        price_series[symbol] = hist_data.iloc[-60:]  # 最近 60 根 K 线

                # 执行调仓
                if current_predictions:
                    self.rebalance(
                        timestamp, current_predictions, current_volatilities,
                        current_prices, price_series
                    )

            # 非调仓日：仅更新权益
            else:
                current_prices = {}
                for symbol in self.positions.keys():
                    if symbol in data and timestamp in data[symbol].index:
                        current_prices[symbol] = data[symbol].loc[timestamp, 'close']

                if current_prices:
                    self.update_equity(current_prices)

        # 计算指标
        metrics = self.calculate_metrics()

        # 构建结果
        result = BacktestResult(
            equity_curve=pd.Series(self.equity_curve, index=common_index[config.LOOKBACK_BARS:]),
            positions_history=pd.DataFrame(self.positions_history),
            trades=self.trades,
            metrics=metrics
        )

        return result

    def calculate_metrics(self) -> Dict[str, float]:
        """计算绩效指标"""
        if len(self.equity_curve) < 2:
            return {}

        equity = pd.Series(self.equity_curve)
        returns = equity.pct_change().dropna()

        # 基础指标
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        n_periods = len(returns)
        periods_per_year = 365 * 6  # 4h K 线
        years = n_periods / periods_per_year

        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

        # 波动率和夏普
        volatility = returns.std() * np.sqrt(periods_per_year)
        sharpe_ratio = (annual_return - 0.0) / volatility if volatility > 0 else 0

        # 最大回撤
        cummax = equity.cummax()
        drawdown = (equity - cummax) / cummax
        max_drawdown = drawdown.min()

        # 胜率
        winning_trades = sum(1 for t in self.trades if t.get('pnl', 0) > 0)
        total_trades = len(self.trades)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # Calmar 比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'calmar_ratio': calmar_ratio,
            'total_trades': total_trades,
            'final_equity': equity.iloc[-1]
        }

        return metrics


if __name__ == "__main__":
    from data_loader import load_all_data, align_dataframes, calculate_returns
    from features import build_feature_matrix

    print("加载数据...")
    data = load_all_data()
    data = align_dataframes(data)
    data = calculate_returns(data)
    data = build_feature_matrix(data)

    # 使用简单动量策略作为示例
    predictions = {}
    for symbol, df in data.items():
        # 使用 12 期动量作为预测
        predictions[symbol] = df['momentum_12'].copy()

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
