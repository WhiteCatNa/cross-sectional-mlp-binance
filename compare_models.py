"""对比两种预测模型：逐币 MLP 与横截面注意力（同样的特征、同样的训练区间）

纪律：行情在验证集末尾（config_rl.VAL_END）物理截断，测试期的数据不会被载入。
- 训练：起点 ~ TRAIN_END（其中按时间切出最后 20% 做早停）
- 评估：验证集 TRAIN_END ~ VAL_END
预测目标（--horizon）：1 = 下一根 4h K 线的收益（默认，与 strategy.py 相同）；6 = 未来一天的收益，与回测每天调仓一次的持有期一致
指标：
- rank_ic     预测与目标收益的横截面秩相关，取均值；ic_t 为其 t 值（horizon > 1 时每 horizon 根取一次，避免重叠样本）
- 回测        用同一个回测引擎（backtest.Backtester）在验证集上运行，两种模型的仓位规则完全相同
每种模型跑多个随机种子，因为训练本身有随机性。结果写入 results/attention/comparison_h{horizon}.csv
"""
import argparse
import contextlib
import io

import numpy as np
import pandas as pd
import torch

import config
import config_rl
from backtest import Backtester
from data_loader import align_dataframes, calculate_returns, load_all_data
from features import build_feature_matrix
from strategy import CrossSectionalMLPStrategy

OUT = config.RESULTS_DIR / "attention"


def load_until_val_end(horizon: int = 1):
    data = build_feature_matrix(calculate_returns(align_dataframes(load_all_data())))
    end = pd.Timestamp(config_rl.VAL_END)
    data = {s: df.loc[:end].copy() for s, df in data.items()}
    for df in data.values():
        df['target'] = df['close'].shift(-horizon) / df['close'] - 1   # 截断后计算：最后 horizon 行自然为 NaN
        df.iloc[-1, df.columns.get_loc('return_next')] = np.nan         # return_next 是截断前算的，最后一行用到了之后的价格
    return data


def rank_ic(predictions, data, start, horizon: int = 1) -> pd.Series:
    pred = pd.DataFrame(predictions)
    real = pd.DataFrame({s: data[s]['target'] for s in pred.columns})
    pred, real = pred.loc[pred.index > start], real.loc[real.index > start]
    pred = pred.iloc[::horizon]
    real = real.reindex(pred.index)
    ok = pred.notna().sum(axis=1).ge(8) & real.notna().sum(axis=1).ge(8)
    return pred[ok].rank(axis=1).corrwith(real[ok].rank(axis=1), axis=1).dropna()


def run_one(model_type: str, seed: int, data, train_end, horizon: int = 1) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    strat = CrossSectionalMLPStrategy(model_type=model_type, target_col='target', horizon=horizon)
    with contextlib.redirect_stdout(io.StringIO()):      # 训练与止损日志很长，这里不需要
        strat.train(data, train_end_date=train_end)
        preds = strat.predict_all(data)
        res = Backtester().run(data, preds, start=train_end)
    ic = rank_ic(preds, data, train_end, horizon)
    m = res.metrics
    return {'model': model_type, 'horizon': horizon, 'seed': seed, 'rank_ic': ic.mean(), 'ic_t': ic.mean() / ic.std() * np.sqrt(len(ic)),
            'ic_bars': len(ic), 'sharpe': m['sharpe_ratio'], 'annual_return': m['annual_return'],
            'max_drawdown': m['max_drawdown'], 'trades': m['total_trades']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--horizon', type=int, default=1, help='预测目标向前看的 K 线根数（1 或 6）')
    args = ap.parse_args()
    data = load_until_val_end(args.horizon)
    index = next(iter(data.values())).index
    train_end = index[index <= pd.Timestamp(config_rl.TRAIN_END)][-1]
    print(f"训练至 {train_end}；验证集评估到 {index[-1]}（测试期未载入）；{len(data)} 个币")

    rows = []
    for model_type in ('mlp', 'attention'):
        for seed in range(args.seeds):
            rows.append(run_one(model_type, seed, data, train_end, args.horizon))
            r = rows[-1]
            print(f"  {model_type:9s} seed {seed}: rank IC {r['rank_ic']:+.4f} (t={r['ic_t']:+.2f})  "
                  f"回测夏普 {r['sharpe']:+.2f}  年化 {r['annual_return']:+.1%}  回撤 {r['max_drawdown']:.1%}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"comparison_h{args.horizon}.csv", index=False)
    summary = df.groupby('model')[['rank_ic', 'ic_t', 'sharpe', 'annual_return', 'max_drawdown']].agg(['mean', 'std'])
    summary.to_csv(OUT / f"comparison_summary_h{args.horizon}.csv")
    print("\n各随机种子的均值与标准差（验证集）:")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
