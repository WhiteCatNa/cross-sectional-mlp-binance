"""横截面神经网络候选的前向跟踪（计划见 results/xs_nn/PREREGISTRATION.md 的"前向检验计划"）

    python update_data.py --no-tradfi    # 先刷新 data_live/（含溢价指数与持仓量）
    python xs_nn_forward.py

每次运行都用前向起点之前已知的标签重新训练（种子固定，结果确定），只预测前向区间；前向数据不参与任何训练或选择。
前向满 180 天之前只记录数字，不做决定。输出 results/xs_nn/forward/。
"""
import numpy as np
import pandas as pd

import config_rl as config
from accounting import BAR
from download import SYMBOLS
from ensemble_strategy import RESEARCH_TARGET_VOL, ROUND5, Ensemble, metrics
from forward_test import FORWARD_START, LIVE
from universe import DynamicMarket
from xs_features import build_panel
import xs_models
import xs_nn_study

CANDIDATES = ('sharpe_net_h1', 'ridge_h7')
DECIDE_AFTER_DAYS = 180
OUT = config.RESULTS_DIR / "xs_nn" / "forward"


def train_and_score(p, variant: str, cutoff: pd.Timestamp) -> np.ndarray:
    """用标签在 cutoff 之前已知的数据训练（与研究阶段相同的切分、超参数与种子），对 cutoff 之后的决策日打分"""
    kind, h = variant.rsplit('_h', 1)
    h = int(h)
    tr, va = xs_nn_study.split_rows(p, cutoff, h)
    rows = np.flatnonzero(p.timestamps >= cutoff)
    preds = []
    for seed in range(1 if kind == 'ridge' else xs_nn_study.SEEDS):
        fit = xs_models.FIT[kind](xs_nn_study.block(p, tr, h), xs_nn_study.block(p, va, h), seed=seed)
        preds.append(fit(p.X[rows], p.mask[rows]))
    scores = np.full(p.mask.shape, np.nan)
    scores[rows] = xs_models.ensemble_scores(preds)
    return scores


def main():
    m = DynamicMarket(SYMBOLS, data_dir=LIVE, extras=True)
    p = build_panel(m)
    cutoff = pd.Timestamp(FORWARD_START) + BAR          # 研究数据最后一根 K 线的收盘时刻
    span = (FORWARD_START, None)
    tv = RESEARCH_TARGET_VOL      # 前向计划写定时的组合机制（目标波动 20%）；夏普的比较与目标波动基本无关
    base = Ensemble(m, target_vol=tv).run(span)
    if base.empty:
        print("前向区间还没有完整的持有期")
        return
    days = len(base)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, daily = [], {'timestamp': base['timestamp'], 'round5': base['net']}
    for v in CANDIDATES:
        signal = xs_nn_study.to_signal(m, p, train_and_score(p, v, cutoff))
        for usage, budget in (('单独', {'xs': 1}), ('round5+该族', {**ROUND5, 'xs': 1})):
            df = Ensemble(m, target_vol=tv, budget=budget, signals={'xs': signal}).run(span)
            daily[f'{v}|{usage}'] = df['net'].values
            mt = metrics(df)
            rows.append({'candidate': v, 'usage': usage, 'cum_return': (1 + df['net']).prod() - 1,
                         'max_drawdown': mt['max_drawdown'], 'avg_turnover': mt['avg_turnover'],
                         'sharpe_ratio': mt['sharpe_ratio']})
        last = pd.Series(signal[p.bars[-1]], index=m.symbols).dropna().sort_values()
        last.rename('score').to_csv(OUT / f"latest_scores_{v}.csv")
    mb = metrics(base)
    rows.append({'candidate': 'round5', 'usage': '对照', 'cum_return': (1 + base['net']).prod() - 1,
                 'max_drawdown': mb['max_drawdown'], 'avg_turnover': mb['avg_turnover'],
                 'sharpe_ratio': mb['sharpe_ratio']})
    report = pd.DataFrame(rows)
    report.insert(0, 'days', days)
    report.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "daily_returns.csv", index=False)

    end = base['timestamp'].iloc[-1] + pd.Timedelta('1D')
    print(f"前向区间 {base['timestamp'].iloc[0]:%Y-%m-%d} ~ {end:%Y-%m-%d}（{days} 天）")
    fmt = report.copy()
    for c in ('cum_return', 'max_drawdown'):
        fmt[c] = fmt[c].map('{:+.2%}'.format)
    fmt['avg_turnover'] = fmt['avg_turnover'].map('{:.2f}'.format)
    fmt['sharpe_ratio'] = fmt['sharpe_ratio'].map('{:.2f}'.format)
    print(fmt.to_string(index=False))
    if days < DECIDE_AFTER_DAYS:
        print(f"\n只记录、不做决定：前向满 {DECIDE_AFTER_DAYS} 天才按预注册规则判断（还差 {DECIDE_AFTER_DAYS - days} 天）。"
              f"{days} 天样本的夏普标准误约 ±{np.sqrt(365 / days):.1f}")


if __name__ == "__main__":
    main()
