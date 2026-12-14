"""单因子筛选：38 个横截面特征各作为一个策略族，按预注册规则（results/factors/PREREGISTRATION.md）筛选

    python factor_screen.py

行情截断在验证集末尾，测试集不载入。输出 results/factors/：screen.csv（全部结果）、decision.md（结论）。
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
from ensemble_strategy import ROUND5, Ensemble, metrics
from universe import DynamicMarket
from xs_features import FEATURES, build_panel
from xs_nn_study import expected_max_sharpe

OUT = config.RESULTS_DIR / "factors"
SPLITS = ('train', 'val')
DIRECTIONS_PER_FEATURE = 2  # 每个特征同时测试 +1 / -1 两个方向并按训练集选优（Issue #21）
_M = _P = None


def screening_sharpe_bar(n_features: int, years: float) -> float:
    """单因子双向筛选（2 * n_features 次检验）的零能力期望最大夏普门槛。"""
    return expected_max_sharpe(DIRECTIONS_PER_FEATURE * n_features, years)


def _init():
    global _M, _P
    from download import SYMBOLS
    _M = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    _P = build_panel(_M)


def signal(feature: str, sign: int) -> np.ndarray:
    arr = np.full((_M.T, _M.N), np.nan)
    arr[_P.bars] = np.where(_P.mask, sign * _P.feature(feature), np.nan)
    return arr


def stats(df: pd.DataFrame) -> dict:
    mt = metrics(df)
    return {'sharpe': mt['sharpe_ratio'], 'annual': mt['annual_return'], 'mdd': mt['max_drawdown'],
            'vol': mt['volatility'], 'turnover': mt['avg_turnover']}


def solo_job(args):
    feature, sign = args
    e = Ensemble(_M, budget={'xs': 1}, signals={'xs': signal(feature, sign)})
    out = {'feature': feature, 'sign': sign}
    for s in SPLITS:
        df = e.run(s)
        out.update({f'{s}_{k}': v for k, v in stats(df).items()})
        out[f'{s}_returns'] = df['net'].values
    return out


def combo_job(args):
    feature, sign = args
    e = Ensemble(_M, budget={**ROUND5, 'xs': 1}, signals={'xs': signal(feature, sign)})
    return {'feature': feature, **{f'combo_{s}_{k}': v for s in SPLITS for k, v in stats(e.run(s)).items()}}


def main():
    t0 = time.time()
    _init()
    workers = max(1, (os.cpu_count() or 2) - 1)
    base = {s: Ensemble(_M).run(s) for s in SPLITS}
    base_stats = {s: stats(base[s]) for s in SPLITS}
    trend = {s: Ensemble(_M, budget={'trend': 1, 'xsmom': 1}).run(s)['net'].values for s in SPLITS}

    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        solo = list(ex.map(solo_job, [(f, s) for f in FEATURES for s in (1, -1)]))
    df = pd.DataFrame(solo)
    # 方向只按训练集选
    best = df.loc[df.groupby('feature')['train_sharpe'].idxmax()].copy()
    for s in SPLITS:
        best[f'{s}_corr_momentum'] = [np.corrcoef(r, trend[s])[0, 1] if np.std(r) > 0 else np.nan
                                      for r in best[f'{s}_returns']]
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        combo = pd.DataFrame(list(ex.map(combo_job, list(zip(best['feature'], best['sign'])))))
    best = best.drop(columns=[f'{s}_returns' for s in SPLITS]).merge(combo, on='feature')

    years = len(base['train']) / 365
    n_trials = DIRECTIONS_PER_FEATURE * len(FEATURES)
    bar = screening_sharpe_bar(len(FEATURES), years)
    b_dd_vol = -base_stats['train']['mdd'] / base_stats['train']['vol']
    best['c1_train_sharpe_vs_bar'] = best['train_sharpe'] > bar
    best['c2_val_positive'] = best['val_sharpe'] > 0
    best['c3_combo_improves'] = (best['combo_train_sharpe'] > base_stats['train']['sharpe']) & \
                                (best['combo_val_sharpe'] > base_stats['val']['sharpe'])
    best['c4_dd_per_vol'] = (-best['combo_train_mdd'] / best['combo_train_vol']) <= b_dd_vol
    best['passed'] = best[['c1_train_sharpe_vs_bar', 'c2_val_positive', 'c3_combo_improves', 'c4_dd_per_vol']].all(axis=1)
    best = best.sort_values('train_sharpe', ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    best.to_csv(OUT / "screen.csv", index=False)

    pd.set_option('display.width', 250)
    cols = ['feature', 'sign', 'train_sharpe', 'val_sharpe', 'train_mdd', 'train_turnover', 'train_corr_momentum',
            'combo_train_sharpe', 'combo_val_sharpe', 'combo_train_mdd', 'passed']
    print(f"round5（生产配置）：训练夏普 {base_stats['train']['sharpe']:.2f} 回撤 {base_stats['train']['mdd']:.1%}，"
          f"验证夏普 {base_stats['val']['sharpe']:.2f} 回撤 {base_stats['val']['mdd']:.1%}；"
          f"训练回撤/波动 {b_dd_vol:.2f}；零能力期望最大夏普 {bar:.2f}")
    print(best[cols].round(3).to_string(index=False))
    passed = best[best.passed]
    lines = ["# 单因子筛选结论", "",
             f"round5：训练夏普 {base_stats['train']['sharpe']:.2f}、验证夏普 {base_stats['val']['sharpe']:.2f}；"
             f"条件 1 的门槛（{n_trials} 个零能力策略的期望最大夏普，{len(FEATURES)} 个因子 × 正反两方向）{bar:.2f}。", ""]
    if passed.empty:
        lines.append("**没有因子通过全部四个条件。**")
    else:
        lines.append("通过的因子（写入前向跟踪，满 180 天再判断）：")
        lines += [f"- {r.feature}（方向 {r.sign:+d}）：训练 {r.train_sharpe:.2f} / 验证 {r.val_sharpe:.2f}；"
                  f"加入组合 训练 {r.combo_train_sharpe:.2f} / 验证 {r.combo_val_sharpe:.2f}" for r in passed.itertuples()]
    lines += ["", "各条件通过的因子数：" + "，".join(
        f"{c} {int(best[c].sum())}" for c in ('c1_train_sharpe_vs_bar', 'c2_val_positive', 'c3_combo_improves', 'c4_dd_per_vol'))]
    (OUT / "decision.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\n用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
