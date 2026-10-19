"""第二轮多目标组合搜索：对种子稳健（种子 0~4 与 5~9 两批打分各算一次，取较差的一批），搜索空间收窄

    python xs_moo2.py search --trials 4000
    python xs_moo2.py report

第一轮（xs_moo.py）的推荐点换一批种子就变差：它拟合了种子 0~4 的噪声；前沿上每 5 天调仓的点在验证期全部失效。
这一轮的改动（写于看到本轮任何结果之前，2026-10-13）：
- 每个试验在两批种子的打分上各回测一次，四个目标都取较差的一批（夏普、年化取小，回撤取深，换手取大）。
- 搜索空间收窄、向等权收缩：5 个神经网络权重 ∈ {0.5, 1, 1.5}（不允许去掉），3 个横截面因子 ∈ {0, 0.5}；
  多空分位 {0.2, 0.3, 0.4}、平滑 {0.3, 0.5, 0.7}、不调仓区间 {0.25%, 0.5%}、目标波动 3%~10%；
  净敞口上限固定 50%、每天调仓（不搜调仓间隔）。
- 约束：两批种子的训练期回撤都 ≤ 8%，两批都至少 3 个半年区间夏普 > 0。

预注册的选点规则：
1. 取满足约束的试验的四目标 Pareto 前沿，只留两批种子都至少 4 个半年区间为正的点。
2. 按"较差一批的训练期夏普"排序取第一（配置质量），再把它的目标波动调到两批种子训练期回撤都 ≤ 8% 的最高档（0.5% 步长）。
   对照组（5 个神经网络等权、生产旋钮）用同样的规则定目标波动（得到 7%）。
3. 用 10 种子集成在训练期、验证期报告；推荐点要在验证期夏普 > 0、回撤 ≤ 10% 才成立。测试期不载入。
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

import xs_moo as x

NN5 = ['stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1']
FAC = ['mom56', 'baz', 'lowvol']
POOL = NN5 + FAC
OUT = x.OUT / "round2"
FIXED = dict(max_net=0.5, rebal=1)
BASE = dict(frac=0.3, smooth=0.5, band=0.005, **FIXED)          # 生产旋钮
_B = {}


def books():
    if not _B:
        for s in ('0-4', '5-9', '10'):
            x._BOOK.clear()
            _B[s] = x.get_book(seeds=s)
    return _B


def suggest(trial):
    p = {f'w_{s}': trial.suggest_categorical(f'w_{s}', [0.5, 1.0, 1.5]) for s in NN5}
    p.update({f'w_{s}': trial.suggest_categorical(f'w_{s}', [0.0, 0.5]) for s in FAC})
    p['frac'] = trial.suggest_categorical('frac', [0.2, 0.3, 0.4])
    p['smooth'] = trial.suggest_categorical('smooth', [0.3, 0.5, 0.7])
    p['band'] = trial.suggest_categorical('band', [0.0025, 0.005])
    p['tv'] = trial.suggest_float('tv', 0.03, 0.10, step=0.005)
    return {**p, **FIXED}


def both(p, span=x.TRAIN):
    """两批种子各回测一次"""
    B = books()
    return [x.stats(x.run_params(B[s], p, POOL, span), x.FOLDS) for s in ('0-4', '5-9')]


def worst(sts):
    pos = [sum(st[f'f{k}'] > 0 for k in range(5)) for st in sts]
    return {'sharpe': min(s['sharpe'] for s in sts), 'annual': min(s['annual'] for s in sts),
            'mdd': min(s['mdd'] for s in sts), 'turnover': max(s['turnover'] for s in sts), 'pos': min(pos)}


def objective(trial):
    w = worst(both(suggest(trial)))
    for k, v in w.items():
        trial.set_user_attr(k, float(v))
    trial.set_user_attr('constraint', [float(abs(w['mdd']) - 0.08), float(3 - w['pos'])])
    return w['sharpe'], w['annual'], w['mdd'], w['turnover']


def make_study(seed=0):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    warnings.filterwarnings('ignore', category=FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    sampler = optuna.samplers.NSGAIISampler(population_size=60, seed=seed,
                                            constraints_func=lambda t: t.user_attrs.get('constraint', [1.0, 1.0]))
    return optuna.create_study(study_name='xs_moo2', storage=JournalStorage(JournalFileBackend(str(OUT / "study.log"))),
                               sampler=sampler, load_if_exists=True,
                               directions=['maximize', 'maximize', 'maximize', 'minimize'])


def _worker(args):
    n, seed = args
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    make_study(seed).optimize(objective, n_trials=n)


def max_tv(p, limit=0.08):
    """两批种子训练期回撤都 ≤ limit 的最高目标波动（0.5% 步长）"""
    best = None
    for tv in np.round(np.arange(0.02, 0.2001, 0.005), 3):
        if worst(both({**p, 'tv': tv}))['mdd'] >= -limit:
            best = tv
        else:
            break
    return best


def report_row(name, p):
    B = books()
    out = {'case': name, 'tv': p['tv']}
    for s in ('0-4', '5-9', '10'):
        tr = x.stats(x.run_params(B[s], p, POOL, x.TRAIN), x.FOLDS)
        va = x.stats(x.run_params(B[s], p, POOL, x.VAL))
        out.update({f'{s}_tr_{k}': tr[k] for k in ('annual', 'mdd', 'sharpe', 'turnover')})
        out[f'{s}_tr_pos'] = sum(tr[f'f{k}'] > 0 for k in range(5))
        out.update({f'{s}_va_{k}': va[k] for k in ('annual', 'mdd', 'sharpe', 'turnover')})
    return out


def cmd_report():
    study = make_study()
    feas = [t for t in x.feasible_trials(study)]
    front = x.pareto(feas)
    rows = []
    for t in front:
        p = {**t.params, **FIXED}
        rows.append({'trial': t.number, 'params': json.dumps({k: v for k, v in t.params.items()}),
                     **{f'w_{k}': t.user_attrs[k] for k in ('sharpe', 'annual', 'mdd', 'turnover', 'pos')}})
    df = pd.DataFrame(rows).drop_duplicates('params')
    df = df[df.w_pos >= 4].sort_values('w_sharpe', ascending=False)
    # 前沿上每个点在 10 种子集成下的训练期/验证期（看本轮的排序在验证期还剩多少）
    B = books()
    va, tr10 = [], []
    for _, r in df.iterrows():
        p = {**json.loads(r['params']), **FIXED}
        tr10.append(x.stats(x.run_params(B['10'], p, POOL, x.TRAIN))['sharpe'])
        va.append(x.stats(x.run_params(B['10'], p, POOL, x.VAL))['sharpe'])
    df['tr10_sharpe'], df['va10_sharpe'] = tr10, va
    df.to_csv(OUT / "pareto.csv", index=False)
    rho = df[['w_sharpe', 'va10_sharpe']].rank().corr().iloc[0, 1]
    print(f"{len(study.trials)} 次试验，{len(feas)} 次满足约束，前沿 {len(front)} 个，其中 4 个以上区间为正 {len(df)} 个；"
          f"前沿上 较差批训练夏普 vs 10 种子验证夏普 秩相关 {rho:.2f}；验证夏普中位数 {np.median(va):.2f}")
    top = {**json.loads(df.iloc[0]['params']), **FIXED}
    rec = {**top, 'tv': max_tv(top)}
    ew = {**{f'w_{s}': 1.0 for s in NN5}, **{f'w_{s}': 0.0 for s in FAC}, **BASE}
    ew = {**ew, 'tv': max_tv({**ew, 'tv': 0.045})}
    res = pd.DataFrame([report_row('推荐点（第二轮）', rec), report_row('推荐点 @4.5%', {**rec, 'tv': 0.045}),
                        report_row('神经网络等权', ew), report_row('神经网络等权 @4.5%', {**ew, 'tv': 0.045})])
    res.to_csv(OUT / "result.csv", index=False)
    (OUT / "recommended.json").write_text(json.dumps(rec, indent=1))
    pd.set_option('display.width', 250)
    print("推荐配置：", rec)
    print(res.T.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['search', 'report'])
    ap.add_argument('--trials', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    if a.cmd == 'search':
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(_worker, [(a.trials // a.workers, 2000 + i) for i in range(a.workers)]))
    else:
        cmd_report()


if __name__ == "__main__":
    main()
