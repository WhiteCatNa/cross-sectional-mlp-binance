"""完整策略：横截面 + 预测模型（MLP 或横截面注意力）+ 动态仓位

时间约定：
- 训练只用 train_end_date 之前的数据；标准化参数只在训练段上拟合
- 早停用的验证集按时间切分（训练段的最后 20%），而不是按币种堆叠顺序
- 回测只在 train_end_date 之后运行（样本外）

预测模型（--model）：
- mlp        逐币独立预测：每一行是一个币在一个时点的特征
- attention  横截面自注意力：每个时点把全部币作为一组输入，币与币互相参考后逐币预测相对横截面均值的收益
"""
import pandas as pd
import numpy as np
import torch
from typing import Dict

import config
from data_loader import load_all_data, align_dataframes, calculate_returns
from features import build_feature_matrix
from model import (prepare_training_data, train_model, predict,
                   fit_scaler, apply_scaler, time_split_mask,
                   prepare_panel, cross_sectional_target, train_attention, predict_attention)
from backtest import Backtester


class CrossSectionalMLPStrategy:
    """横截面 + MLP 策略"""

    def __init__(self, model_type: str = 'mlp', target_col: str = 'return_next', horizon: int = 1):
        """target_col / horizon: 预测目标列及其向前看的 K 线根数（默认下一根 K 线的收益）。
        训练时会去掉截止日前最后 horizon 行，因为它们的目标用到了截止日之后的价格"""
        if model_type not in ('mlp', 'attention'):
            raise ValueError("model_type 只能是 'mlp' 或 'attention'")
        self.model_type = model_type
        self.target_col, self.horizon = target_col, horizon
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

    def train(self, data: Dict[str, pd.DataFrame], train_end_date=None):
        """训练模型"""
        print("准备训练数据...")

        train_data = data
        if train_end_date is not None:
            train_data = {}
            for symbol, df in data.items():
                # 截止日前最后 horizon 行的目标用到了截止日之后的收盘价，去掉
                train_data[symbol] = df.loc[:train_end_date].iloc[:-self.horizon]

        if self.model_type == 'attention':
            return self._train_attention(train_data)

        X, y, _, timestamps = prepare_training_data(train_data, self.feature_cols, self.target_col)
        if len(X) == 0:
            raise ValueError("没有足够的训练数据")

        print(f"训练样本数: {len(X)}, 特征数: {X.shape[1]}")

        # 按时间切分训练/验证；标准化只用训练段
        train_mask = time_split_mask(timestamps, config.TRAIN_TEST_SPLIT)
        self.X_mean, self.X_std = fit_scaler(X[train_mask])
        Xs = apply_scaler(X, self.X_mean, self.X_std)

        X_train, X_val = Xs[train_mask], Xs[~train_mask]
        y_train, y_val = y[train_mask], y[~train_mask]
        print(f"训练集: {len(X_train)} (至 {timestamps[train_mask].max()}), "
              f"验证集: {len(X_val)} (至 {timestamps[~train_mask].max()})")

        print("\n训练 MLP 模型...")
        self.model = train_model(X_train, y_train, X_val, y_val)
        return self

    def _train_attention(self, train_data: Dict[str, pd.DataFrame]):
        """横截面注意力模型：样本是时点（每个时点含全部币），同样按时间切分训练/验证、只用训练段拟合标准化"""
        X, y, mask, index, _ = prepare_panel(train_data, self.feature_cols, self.target_col)
        rows = np.flatnonzero(mask.sum(axis=1) >= 2)
        if len(rows) < 200:
            raise ValueError("没有足够的训练数据")
        cut = rows[int(len(rows) * config.TRAIN_TEST_SPLIT)]
        tr, va = rows[rows < cut], rows[rows >= cut]
        self.X_mean, self.X_std = fit_scaler(X[tr][mask[tr]])
        Xs = np.where(mask[..., None], apply_scaler(X, self.X_mean, self.X_std), 0.0)
        yc = cross_sectional_target(y, mask)
        print(f"训练时点: {len(tr)} (至 {index[tr[-1]]}), 验证时点: {len(va)} (至 {index[va[-1]]}), "
              f"每个时点 {X.shape[1]} 个币 × {X.shape[2]} 个特征")
        print("\n训练横截面注意力模型...")
        self.model = train_attention(Xs[tr], yc[tr], mask[tr], Xs[va], yc[va], mask[va])
        return self

    def predict_all(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
        """对所有币种生成预测（用训练时的标准化参数）"""
        if self.model is None:
            raise ValueError("模型未训练，请先调用 train()")

        if self.model_type == 'attention':
            X, _, mask, index, symbols = prepare_panel(data, self.feature_cols, target_col=None)
            Xs = np.where(mask[..., None], apply_scaler(X, self.X_mean, self.X_std), 0.0)
            preds = predict_attention(self.model, Xs, mask)
            return {s: pd.Series(preds[:, j], index=index).dropna() for j, s in enumerate(symbols)
                    if np.isfinite(preds[:, j]).any()}

        predictions = {}
        for symbol, df in data.items():
            df_clean = df[self.feature_cols].dropna()
            if len(df_clean) == 0:
                continue

            X = apply_scaler(df_clean.values.astype(np.float64), self.X_mean, self.X_std)
            preds = predict(self.model, X)
            predictions[symbol] = pd.Series(preds, index=df_clean.index)

        return predictions

    def backtest(self, data: Dict[str, pd.DataFrame], train_end_date=None,
                 retain_rank=None, no_trade_band=0.0) -> Dict:
        """训练 + 样本外回测"""
        self.train(data, train_end_date)

        print("\n生成预测...")
        predictions = self.predict_all(data)

        print("\n运行回测（样本外）..." if train_end_date is not None else "\n运行回测...")
        backtester = Backtester(retain_rank=retain_rank, no_trade_band=no_trade_band)
        result = backtester.run(data, predictions, start=train_end_date)

        return {
            'result': result,
            'data': data,
            'predictions': predictions
        }


def main():
    """主函数：完整回测流程"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['mlp', 'attention'], default='mlp', help='预测模型（默认 mlp）')
    ap.add_argument('--retain-rank', type=int, default=None, help='已有持仓允许保留的排名（如 8）')
    ap.add_argument('--no-trade-band', type=float, default=0.0, help='不调仓区间，权益占比（如 0.005）')
    args = ap.parse_args()
    np.random.seed(42)          # 固定随机种子：模型初始化与训练批次顺序可复现
    torch.manual_seed(42)
    print("=" * 60)
    print(f"横截面 + {'注意力' if args.model == 'attention' else 'MLP'} 策略回测")
    print("=" * 60)

    print("\n[1/5] 加载数据...")
    data = load_all_data()
    print(f"  加载了 {len(data)} 个币种")

    print("\n[2/5] 对齐数据...")
    data = align_dataframes(data)
    data = calculate_returns(data)

    print("\n[3/5] 计算特征...")
    data = build_feature_matrix(data)

    # 前 80% 时间训练，后 20% 样本外回测
    common_index = list(data.values())[0].index
    train_size = int(len(common_index) * 0.8)
    train_end_date = common_index[train_size]
    print(f"  训练截止日期: {train_end_date}，样本外区间: {train_end_date} ~ {common_index[-1]}")

    print("\n[4/5] 训练策略...")
    strategy = CrossSectionalMLPStrategy(model_type=args.model)

    print("\n[5/5] 回测...")
    backtest_result = strategy.backtest(data, train_end_date=train_end_date,
                                      retain_rank=args.retain_rank, no_trade_band=args.no_trade_band)

    result = backtest_result['result']
    metrics = result.metrics

    print("\n" + "=" * 60)
    print("回测结果（样本外）")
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

    # MLP 的输出位置不变；注意力模型写到自己的子目录和模型文件，互不覆盖
    out_dir = config.RESULTS_DIR if args.model == 'mlp' else config.RESULTS_DIR / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity_curve.to_csv(out_dir / "equity_curve.csv")
    result.positions_history.to_csv(out_dir / "positions_history.csv", index=False)
    result.funding_history.to_csv(out_dir / "funding_history.csv", index=False)

    trades_df = pd.DataFrame(result.trades)
    if not trades_df.empty:
        trades_df.to_csv(out_dir / "trades.csv", index=False)

    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    print(f"\n结果已保存到 {out_dir}")

    config.MODEL_DIR.mkdir(exist_ok=True)
    model_file = "strategy_model.pth" if args.model == 'mlp' else "strategy_model_attention.pth"
    torch.save({
        'model_type': args.model,
        'model_state': strategy.model.state_dict(),
        'X_mean': strategy.X_mean,
        'X_std': strategy.X_std,
        'feature_cols': strategy.feature_cols
    }, config.MODEL_DIR / model_file)
    print(f"模型已保存到 {config.MODEL_DIR / model_file}")

    return backtest_result


if __name__ == "__main__":
    main()
