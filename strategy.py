"""完整策略：横截面 + MLP + 动态仓位"""
import pandas as pd
import numpy as np
import torch
from typing import Dict
from pathlib import Path

import config
from data_loader import load_all_data, align_dataframes, calculate_returns
from features import build_feature_matrix
from model import MLPRegressor, prepare_training_data, train_model, predict
from backtest import Backtester


class CrossSectionalMLPStrategy:
    """横截面 + MLP 策略"""

    def __init__(self):
        self.model = None
        self.feature_cols = [
            'momentum_6', 'momentum_12', 'momentum_24',
            'volatility', 'volume_ma_ratio', 'rsi',
            'funding_rate_ma', 'close_to_high', 'close_to_low',
            'ma_cross', 'volume_price_corr',
            'momentum_6_rank', 'momentum_12_rank', 'momentum_24_rank',
            'volatility_rank', 'volume_ma_ratio_rank', 'rsi_rank',
            'funding_rate_ma_rank'
        ]
        self.X_mean = None
        self.X_std = None

    def train(self, data: Dict[str, pd.DataFrame], train_end_date: str = None):
        """训练模型"""
        print("准备训练数据...")

        # 如果指定了训练截止日期，只用该日期之前的数据
        train_data = data
        if train_end_date:
            train_data = {}
            for symbol, df in data.items():
                train_data[symbol] = df.loc[:train_end_date]

        X, y, _ = prepare_training_data(train_data, self.feature_cols)

        if len(X) == 0:
            raise ValueError("没有足够的训练数据")

        print(f"训练样本数: {len(X)}, 特征数: {X.shape[1]}")

        # 保存标准化参数
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8

        # 划分训练集和验证集
        split_idx = int(len(X) * config.TRAIN_TEST_SPLIT)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")

        print("\n训练 MLP 模型...")
        self.model = train_model(X_train, y_train, X_val, y_val)

        return self

    def predict_all(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
        """对所有币种生成预测"""
        if self.model is None:
            raise ValueError("模型未训练，请先调用 train()")

        predictions = {}

        for symbol, df in data.items():
            # 提取特征
            df_clean = df[self.feature_cols].dropna()

            if len(df_clean) == 0:
                continue

            X = df_clean.values
            # 标准化
            X = (X - self.X_mean) / self.X_std

            # 预测
            preds = predict(self.model, X)

            # 转换为 Series
            pred_series = pd.Series(preds, index=df_clean.index)
            predictions[symbol] = pred_series

        return predictions

    def backtest(self, data: Dict[str, pd.DataFrame],
                 train_end_date: str = None) -> Dict:
        """回测策略"""
        # 训练模型
        self.train(data, train_end_date)

        # 生成预测
        print("\n生成预测...")
        predictions = self.predict_all(data)

        # 运行回测
        print("\n运行回测...")
        backtester = Backtester()
        result = backtester.run(data, predictions)

        return {
            'result': result,
            'data': data,
            'predictions': predictions
        }


def main():
    """主函数：完整回测流程"""
    print("=" * 60)
    print("横截面 + MLP 策略回测")
    print("=" * 60)

    # 加载数据
    print("\n[1/5] 加载数据...")
    data = load_all_data()
    print(f"  加载了 {len(data)} 个币种")

    # 对齐数据
    print("\n[2/5] 对齐数据...")
    data = align_dataframes(data)
    data = calculate_returns(data)

    # 计算特征
    print("\n[3/5] 计算特征...")
    data = build_feature_matrix(data)

    # 选择时间范围（用前 80% 训练，后 20% 测试）
    common_index = list(data.values())[0].index
    train_size = int(len(common_index) * 0.8)
    train_end_date = common_index[train_size]
    print(f"  训练截止日期: {train_end_date}")

    # 创建策略
    print("\n[4/5] 训练策略...")
    strategy = CrossSectionalMLPStrategy()

    # 回测
    print("\n[5/5] 回测...")
    backtest_result = strategy.backtest(data, train_end_date=train_end_date)

    # 结果
    result = backtest_result['result']
    metrics = result.metrics

    print("\n" + "=" * 60)
    print("回测结果")
    print("=" * 60)
    print(f"总收益率:     {metrics['total_return']:>10.2%}")
    print(f"年化收益率:   {metrics['annual_return']:>10.2%}")
    print(f"夏普比率:     {metrics['sharpe_ratio']:>10.2f}")
    print(f"最大回撤:     {metrics['max_drawdown']:>10.2%}")
    print(f"波动率:       {metrics['volatility']:>10.2%}")
    print(f"Calmar 比率:  {metrics['calmar_ratio']:>10.2f}")
    print(f"胜率:         {metrics['win_rate']:>10.2%}")
    print(f"交易次数:     {metrics['total_trades']:>10}")
    print(f"最终权益:     {metrics['final_equity']:>10.2f} USDT")
    print("=" * 60)

    # 保存结果
    config.RESULTS_DIR.mkdir(exist_ok=True)

    result.equity_curve.to_csv(config.RESULTS_DIR / "equity_curve.csv")
    result.positions_history.to_csv(config.RESULTS_DIR / "positions_history.csv", index=False)

    trades_df = pd.DataFrame(result.trades)
    if not trades_df.empty:
        trades_df.to_csv(config.RESULTS_DIR / "trades.csv", index=False)

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)

    print(f"\n结果已保存到 {config.RESULTS_DIR}")

    # 保存模型
    config.MODEL_DIR.mkdir(exist_ok=True)
    torch.save({
        'model_state': strategy.model.state_dict(),
        'X_mean': strategy.X_mean,
        'X_std': strategy.X_std,
        'feature_cols': strategy.feature_cols
    }, config.MODEL_DIR / "strategy_model.pth")

    print(f"模型已保存到 {config.MODEL_DIR}")

    return backtest_result


if __name__ == "__main__":
    main()
