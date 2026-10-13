"""xs_moo 搜索结果：Pareto 前沿、按预注册规则选点、验证期确认

预注册的选点规则（写于看到任何搜索结果之前，2026-10-13）：
1. 只看满足约束的试验（训练期回撤 ≤ 8%、至少 3 个半年区间夏普 > 0），取四目标的 Pareto 前沿。
2. 入围：前沿上 5 个半年区间至少 4 个为正的点，按半年区间夏普的中位数排序，取前 FINALISTS 个。
   （用中位数而不是全期夏普排序，压低"靠一个好区间撑起来"的点；全期夏普对种子很敏感）
3. 种子复核（另行补训种子 5~9 后，xs_moo_seeds.py）：入围点在 10 种子打分下重算，排序用 10 种子的半年中位夏普。
4. 验证期（2024-07 ~ 2025-08）只做确认：推荐 = 按第 2/3 步排序第一个同时满足
   验证期夏普 > 0、验证期最大回撤 ≤ 10% 的点。所有入围点的验证期数字都列出来，不只列推荐点。
测试期（2025-09 起）不在这里载入。
"""
import json

import numpy as np
import pandas as pd

from xs_moo import (FOLDS, NN, OUT, TRAIN, VAL, cached_book, feasible_trials, make_study, pareto, run_params, stats)

FINALISTS = 10


def describe(params, pool):
    w = {s: params.get(f'w_{s}', 0.0) for s in pool if params.get(f'w_{s}', 0.0)}
    return w, {k: params[k] for k in ('frac', 'tv', 'smooth', 'band', 'max_net', 'rebal')}


def table(book, trials, pool):
    rows = []
    for t in trials:
        tr = stats(run_params(book, t.params, pool, TRAIN), FOLDS)
        va = stats(run_params(book, t.params, pool, VAL))
        folds = [tr[f'f{k}'] for k in range(len(FOLDS))]
        w, knobs = describe(t.params, pool)
        rows.append({'trial': t.number, 'weights': json.dumps(w), **knobs,
                     'tr_sharpe': tr['sharpe'], 'tr_annual': tr['annual'], 'tr_mdd': tr['mdd'], 'tr_turnover': tr['turnover'],
                     'tr_fold_median': float(np.median(folds)), 'tr_pos_folds': int(sum(f > 0 for f in folds)),
                     **{f'tr_f{k}': f for k, f in enumerate(folds)},
                     'va_sharpe': va['sharpe'], 'va_annual': va['annual'], 'va_mdd': va['mdd'], 'va_turnover': va['turnover']})
    return pd.DataFrame(rows)


PROD = dict(frac=0.3, tv=0.045, smooth=0.5, band=0.005, max_net=0.5, rebal=1)     # 生产组合机制的旋钮


def baselines(book, pool, rec_params=None):
    """不经搜索的对照：生产旋钮下的单信号与等权组合；推荐点在不同目标波动下的表现"""
    nn = [s for s in pool if s in NN]
    cases = {'等权：候选池全部': {s: 1.0 for s in pool}, '等权：候选池里的神经网络': {s: 1.0 for s in nn},
             'stec_tft 独立': {'stec_tft': 1.0}, 'tft 独立': {'tft': 1.0}, '横截面动量族 独立': {'xsmom': 1.0}}
    rows = []
    for name, w in cases.items():
        rows.append(row(book, name, {**{f'w_{s}': v for s, v in w.items()}, **PROD}, list(w)))
    if rec_params is not None:
        for tv in (0.025, 0.045, 0.06, 0.08):
            rows.append(row(book, f'推荐点 目标波动 {tv:.1%}', {**rec_params, 'tv': tv}, pool))
    return pd.DataFrame(rows)


def row(book, name, params, pool):
    tr = stats(run_params(book, params, pool, TRAIN), FOLDS)
    va = stats(run_params(book, params, pool, VAL))
    return {'case': name, 'tr_sharpe': tr['sharpe'], 'tr_annual': tr['annual'], 'tr_mdd': tr['mdd'],
            'tr_turnover': tr['turnover'], 'tr_pos_folds': sum(tr[f'f{k}'] > 0 for k in range(len(FOLDS))),
            'va_sharpe': va['sharpe'], 'va_annual': va['annual'], 'va_mdd': va['mdd'], 'va_turnover': va['turnover']}


def main():
    pool = json.loads((OUT / "pool.json").read_text())
    study = make_study(pool)
    book = cached_book()
    feas = feasible_trials(study)
    front = pareto(feas)
    print(f"{len(study.trials)} 次试验，{len(feas)} 次满足约束，Pareto 前沿 {len(front)} 个点")
    df = table(book, front, pool).sort_values('tr_fold_median', ascending=False)
    df = df.drop_duplicates(subset=['weights', 'frac', 'tv', 'smooth', 'band', 'max_net', 'rebal'])
    df.to_csv(OUT / "pareto.csv", index=False)
    fin = df[df.tr_pos_folds >= 4].head(FINALISTS).copy()
    fin['val_ok'] = (fin.va_sharpe > 0) & (fin.va_mdd >= -0.10)
    fin.to_csv(OUT / "finalists.csv", index=False)
    rec = fin[fin.val_ok].head(1)
    # 训练期与验证期夏普的秩相关：衡量前沿在验证期还剩多少排序信息（过拟合程度）
    rho = df[['tr_sharpe', 'va_sharpe']].rank().corr().iloc[0, 1]
    print(f"前沿上 训练期夏普 vs 验证期夏普 的秩相关：{rho:.2f}")
    pd.set_option('display.width', 250)
    cols = ['trial', 'weights', 'tv', 'smooth', 'band', 'max_net', 'rebal', 'frac', 'tr_sharpe', 'tr_annual', 'tr_mdd',
            'tr_turnover', 'tr_fold_median', 'tr_pos_folds', 'va_sharpe', 'va_annual', 'va_mdd', 'va_turnover']
    print(fin[cols].round(3).to_string(index=False))
    print("\n推荐：", rec[cols].round(3).to_dict('records'))
    rp = None
    if len(rec):
        r = rec.iloc[0]
        rp = {**{f'w_{s}': v for s, v in json.loads(r['weights']).items()},
              **{k: r[k] for k in ('frac', 'tv', 'smooth', 'band', 'max_net')}, 'rebal': int(r['rebal'])}
    base = baselines(book, pool, rp)
    base.to_csv(OUT / "baselines.csv", index=False)
    print("\n对照（生产旋钮，不经搜索）：")
    print(base.round(3).to_string(index=False))
    (OUT / "summary.json").write_text(json.dumps({
        'n_trials': len(study.trials), 'n_feasible': len(feas), 'n_front': len(front), 'rank_corr_train_val': rho,
        'recommended': rec.to_dict('records')}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
