"""多模型同口径对比（描述性研究，不做采用决策）

同一 60 币动态币池、同一走步区间（2022-01 ~ 2025-08，行情截断在 VAL_END，不载入测试集）、同一成本，
每个模型按其研究里的部署方式回测：xs_nn 各模型与序列模型 = rank 30%（Ensemble.xs_score），
夏普损失修正版与 MSE 对照组 = 线性部署（xs_sharpe.LinearSignalEnsemble）；规则基准直接用 Ensemble 的策略族。
目标波动 4.5%（生产）与 20%（研究口径）各评估一次：不调仓区间固定为 0.5%，换手高的模型对目标波动很敏感。

运行：先 python loss_compare.py（生成 MSE 对照组打分），再 python model_compare.py   结果在 results/model_compare/
"""
import warnings

import numpy as np
import pandas as pd

import config_rl as config
import xs_nn_study
import xs_sharpe
import xs_sharpe_study
from ensemble_strategy import Ensemble, metrics, RESEARCH_TARGET_VOL
from xs_features import build_panel
from xs_nn_study import PERIODS, to_signal

OUT = config.RESULTS_DIR / "model_compare"
RES = config.RESULTS_DIR
LIN, RANK = xs_sharpe.LinearSignalEnsemble, Ensemble
TARGET_VOLS = (0.045, RESEARCH_TARGET_VOL)
# (key, 名称, 类别, 打分文件或规则族, 部署类)
MODELS = [
    ('round5', '生产组合 round5', '规则基准', None, None),
    ('xsmom', '横截面动量（规则）', '规则基准', {'xsmom': 1}, None),
    ('ridge_h1', '岭回归 · 1 天标签', '线性', RES / "xs_nn" / "scores_ridge_h1.csv.gz", RANK),
    ('ridge_h7', '岭回归 · 7 天标签', '线性', RES / "xs_nn" / "scores_ridge_h7.csv.gz", RANK),
    ('nn3_h1', 'NN3 · 1 天标签', 'MLP（MSE）', RES / "xs_nn" / "scores_nn3_h1.csv.gz", RANK),
    ('nn3_h7', 'NN3 · 7 天标签', 'MLP（MSE）', RES / "xs_nn" / "scores_nn3_h7.csv.gz", RANK),
    ('mse_twin', 'MSE 对照组 · 1 天标签', 'MLP（MSE）', RES / "loss_compare" / "scores_mse_G0.csv.gz", LIN),
    ('listnet_h1', 'ListNet · 1 天标签', '排序学习', RES / "xs_nn" / "scores_listnet_h1.csv.gz", RANK),
    ('listnet_h7', 'ListNet · 7 天标签', '排序学习', RES / "xs_nn" / "scores_listnet_h7.csv.gz", RANK),
    ('attn_h1', '注意力+ListNet · 1 天', '排序学习', RES / "xs_nn" / "scores_attn_listnet_h1.csv.gz", RANK),
    ('attn_h7', '注意力+ListNet · 7 天', '排序学习', RES / "xs_nn" / "scores_attn_listnet_h7.csv.gz", RANK),
    ('sharpe_orig', '夏普损失 · 原版', '夏普损失', RES / "xs_nn" / "scores_sharpe_net_h1.csv.gz", RANK),
    ('sharpe_fix', '夏普损失 · 修正版', '夏普损失', RES / "xs_sharpe" / "scores_sharpe_lin_vs.csv.gz", LIN),
    ('lstm', 'LSTM seq2seq', '序列模型（MSE）', RES / "xs_seq2seq" / "scores_lstm_s2s.csv.gz", RANK),
    ('tft', 'TFT', '序列模型（MSE）', RES / "xs_seq2seq" / "scores_tft.csv.gz", RANK),
    ('stec', 'STEC+TFT', '序列模型（MSE）', RES / "xs_seq2seq" / "scores_stec_tft.csv.gz", RANK),
]


def load_scores(path, p) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在" + ("：先运行 python loss_compare.py" if 'loss_compare' in str(path) else ""))
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.reindex(index=p.timestamps, columns=p.symbols).values.astype(float)


def evaluate(m, tv, cls=None, signal=None, budget=None):
    per, nets = {}, []
    for period, span in PERIODS.items():
        kw = dict(target_vol=tv)
        if signal is not None:
            kw.update(budget={'xs': 1}, signals={'xs': signal})
        elif budget is not None:
            kw.update(budget=budget)
        df = (cls or Ensemble)(m, **kw).run(span)
        x = metrics(df)
        per[period] = {'annual_return': x['annual_return'], 'sharpe_ratio': x['sharpe_ratio'],
                       'max_drawdown': x['max_drawdown'], 'avg_turnover': x['avg_turnover'],
                       'cost_per_year': x['cost_per_year']}
        nets.append(df[['timestamp', 'net']])
    return per, pd.concat(nets, ignore_index=True)


def main():
    m = xs_sharpe_study.load_market()                                 # 行情截断在 VAL_END
    p = build_panel(m)
    rows, curves = [], {}
    for key, name, fam, src, cls in MODELS:
        score = load_scores(src, p) if hasattr(src, 'exists') else None
        if score is not None:
            cover = p.timestamps[np.isfinite(score).any(axis=1)]
            assert cover[0] <= pd.Timestamp('2022-01-03') and cover[-1] >= pd.Timestamp('2025-08-30'), (key, cover[0], cover[-1])
        signal = None if score is None else to_signal(m, p, score)
        budget = src if isinstance(src, dict) else None
        deploy = '线性' if cls is LIN else ('rank 30%' if cls is RANK else '规则')
        diag = {}
        if score is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                diag = {r['period']: r for r in xs_nn_study.diagnostics(p, key, score)}
        for tv in TARGET_VOLS:
            per, net = evaluate(m, tv, cls, signal, budget)
            for period, x in per.items():
                rows.append({'key': key, 'model': name, 'family': fam, 'deploy': deploy, 'target_vol': tv,
                             'period': period, **x, 'ic_1d': diag.get(period, {}).get('ic_1d', np.nan)})
            if tv == TARGET_VOLS[0]:
                curves[key] = net.set_index('timestamp')['net']
        r = {(x['target_vol'], x['period']): x['sharpe_ratio'] for x in rows if x['key'] == key}
        print(f"{name:24s} 4.5%: {r[(0.045, 'train_oos')]:5.2f} / {r[(0.045, 'val')]:5.2f}   "
              f"20%: {r[(RESEARCH_TARGET_VOL, 'train_oos')]:5.2f} / {r[(RESEARCH_TARGET_VOL, 'val')]:5.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    idx = curves['round5'].index
    eq = pd.DataFrame({k: np.cumprod(1 + v.reindex(idx).fillna(0.0).values) - 1 for k, v in curves.items()}, index=idx)
    eq.index.name = 'timestamp'
    eq.to_csv(OUT / "curves_tv0.045.csv")
    print(f"\n结果在 {OUT}（summary.csv：每个模型 × 目标波动 × 时期；curves_tv0.045.csv：累计净收益）")


if __name__ == "__main__":
    main()
