"""默认组合的脆弱性评估（参数只在训练/验证集上扰动；行情物理截断在验证集末尾）

输出 results/robustness/：
- grid.csv          逐项扰动（平滑、流动性门槛、不调仓区间、净敞口、目标波动、各族回看窗口、去掉/只留某族、
                    成本放大、随机剔除 20% 币种、每日决策时刻）的训练/验证夏普与回撤
- bootstrap.json    训练、验证以及全样本（训练+验证+已公布的测试集收益）的年化夏普自助法 90% 区间
- yearly.csv / quarterly.csv  训练+验证连续运行的分年度、分季度夏普
全样本只读取默认配置已公布的测试集收益文件（results/ensemble/<默认目录>/returns_test.csv），不重新运行测试集。
"""
import json
import multiprocessing as mp

import numpy as np
import pandas as pd

import config_rl as config
from accounting import BARS_PER_DAY
from download import SYMBOLS
from ensemble_strategy import RESEARCH_TARGET_VOL, Ensemble, H, result_dir
from universe import DynamicMarket

OUT = config.RESULTS_DIR / "robustness"
PPY = 365 * BARS_PER_DAY / H
SPL = {'train': (None, config.TRAIN_END), 'val': (config.TRAIN_END, config.VAL_END)}
M = None


def stats(r):
    eq = np.concatenate([[1.0], np.cumprod(1 + r)])
    return {'sharpe': float(r.mean() / r.std() * np.sqrt(PPY)), 'ann': float(eq[-1] ** (PPY / len(r)) - 1),
            'mdd': float((eq / np.maximum.accumulate(eq) - 1).min())}


class CostMult(Ensemble):
    def __init__(self, market, mult=1.0, **kw):
        super().__init__(market, **kw)
        self.mult = mult

    def cost_rate(self, t):
        return super().cost_rate(t) * self.mult


class DropCoins(Ensemble):
    """从可交易集合中剔除指定币种"""

    def __init__(self, market, dropped, **kw):
        super().__init__(market, **kw)
        self.dropped = dropped

    def context(self, t):
        c = super().context(t)
        keep = ~self.dropped[c['idx']]
        E = c['E'].copy()
        E[c['idx'][~keep]] = False
        return {'E': E, 'idx': c['idx'][keep], 'd60': c['d60'][:, keep], 'vol30': c['vol30'][keep],
                'cov': c['cov'][np.ix_(keep, keep)]}


def make(spec):
    kw = {'target_vol': RESEARCH_TARGET_VOL, **spec.get('kw', {})}   # 结果记录在 README，固定研究阶段的目标波动
    kind = spec.get('kind')
    if kind == 'cost':
        e = CostMult(M, **kw)
    elif kind == 'drop':
        rng = np.random.default_rng(kw.pop('seed'))
        dropped = np.zeros(M.N, dtype=bool)
        dropped[rng.choice(M.N, size=int(0.2 * M.N), replace=False)] = True
        e = DropCoins(M, dropped, **kw)
    else:
        e = Ensemble(M, **kw)
    fam = spec.get('families', {})
    if 'trend' in fam:
        e.families['trend'] = [e.tsmom(L) for L in fam['trend']] + \
            [e.ma_cross(f, s) for f, s in ((10, 50), (20, 100), (30, 150))]
    if 'xsmom' in fam:
        e.families['xsmom'] = [e.xs_momentum(L) for L in fam['xsmom']]
    if 'carry' in fam:
        d1, d2, d3 = fam['carry']
        e.families['carry'] = [e.carry(d, f) for d, f in ((d1, 5 / 16), (d2, 5 / 16), (d3, 5 / 16), (d2, 3 / 16))]
    return e


def job(spec):
    e = make(spec)
    out = {'group': spec['group'], 'name': spec['name']}
    for s, rng in spec.get('splits', SPL).items():
        df = e.run(rng)
        out.update({f'{s}_{k}': v for k, v in stats(df['net'].values).items()})
        out[f'{s}_cost_yr'] = float(df['cost'].sum() / (len(df) / PPY))
        if spec.get('keep_returns'):
            out[f'{s}_returns'] = df[['timestamp', 'net']].to_dict('list')
    return out


def specs():
    S = [{'group': 'base', 'name': '默认配置', 'keep_returns': True}]
    S += [{'group': 'smooth', 'name': f'平滑系数 {v}', 'kw': {'smooth': v}} for v in (0.3, 0.7, 1.0)]
    S += [{'group': 'min_dqv', 'name': f'流动性门槛 {v / 1e6:g}M', 'kw': {'min_dqv': v}} for v in (30e6, 80e6)]
    S += [{'group': 'band', 'name': f'不调仓区间 {v}', 'kw': {'band': v}} for v in (0.0, 0.01)]
    S += [{'group': 'max_net', 'name': f'净敞口上限 {v}', 'kw': {'max_net': v}} for v in (0.3, None)]
    S += [{'group': 'target_vol', 'name': f'目标波动 {v}', 'kw': {'target_vol': v}} for v in (0.15, 0.30)]
    S += [{'group': 'lookback', 'name': f'趋势回看 {L}', 'families': {'trend': L}} for L in ((20, 40, 60, 90), (60, 90, 120, 180))]
    S += [{'group': 'lookback', 'name': f'动量回看 {L}', 'families': {'xsmom': L}} for L in ((20, 40, 60), (60, 90, 120))]
    S += [{'group': 'lookback', 'name': f'套利回看 {d}', 'families': {'carry': d}} for d in ((1, 3, 7), (7, 14, 30))]
    for name, b in (('去掉趋势', {'xsmom': 1, 'carry': 1}), ('去掉横截面动量', {'trend': 1, 'carry': 1}),
                    ('去掉资金费套利', {'trend': 1, 'xsmom': 1}), ('只留趋势', {'trend': 1}),
                    ('只留横截面动量', {'xsmom': 1}), ('只留资金费套利', {'carry': 1})):
        S.append({'group': 'families', 'name': name, 'kw': {'budget': b}})
    S += [{'group': 'cost', 'name': f'成本 ×{m}', 'kind': 'cost', 'kw': {'mult': m}} for m in (1.5, 2.0)]
    S += [{'group': 'drop20', 'name': f'随机剔除 20% 币种 seed{i}', 'kind': 'drop', 'kw': {'seed': i}} for i in range(10)]
    S += [{'group': 'phase', 'name': f'决策时刻 {h:02d}:00', 'kw': {'decision_hour': h}} for h in (0, 4, 8, 12, 16, 20)]
    S.append({'group': 'continuous', 'name': '训练+验证连续运行', 'keep_returns': True,
              'splits': {'all': (None, config.VAL_END)}})
    return S


def stationary_bootstrap(r, mean_block=20, n=2000, seed=0):
    """Politis-Romano 平稳自助法：区块长度服从均值为 mean_block 的几何分布，首尾循环"""
    rng = np.random.default_rng(seed)
    T, ar, out = len(r), np.arange(len(r)), np.empty(n)
    for b in range(n):
        new = rng.random(T) < 1.0 / mean_block
        new[0] = True
        starts = np.flatnonzero(new)
        bid = np.cumsum(new) - 1
        x = r[(rng.integers(T, size=len(starts))[bid] + ar - starts[bid]) % T]
        out[b] = x.mean() / x.std() * np.sqrt(PPY)
    return out


def main():
    global M
    M = DynamicMarket(SYMBOLS, end=config.VAL_END)
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context('fork').Pool(9) as pool:
        res = pool.map(job, specs())
    grid = pd.DataFrame([{k: v for k, v in r.items() if not k.endswith('_returns')} for r in res
                         if r['group'] != 'continuous'])
    grid['robust'] = grid[['train_sharpe', 'val_sharpe']].min(axis=1)
    grid.to_csv(OUT / 'grid.csv', index=False)
    pd.set_option('display.width', 220)
    print(grid[['group', 'name', 'train_sharpe', 'val_sharpe', 'train_mdd', 'val_mdd', 'val_cost_yr']].round(3)
          .to_string(index=False))

    base = next(r for r in res if r['group'] == 'base')
    parts = {s: np.array(base[f'{s}_returns']['net']) for s in ('train', 'val')}
    test_file = result_dir(target_vol=RESEARCH_TARGET_VOL) / 'returns_test.csv'
    if test_file.exists():
        parts['test'] = pd.read_csv(test_file)['net'].values
        parts['full'] = np.concatenate([parts['train'], parts['val'], parts['test']])
    boot = {}
    print("\n自助法 90% 区间（年化夏普，平均区块 20 天，2000 次）:")
    for s, r in parts.items():
        bs = stationary_bootstrap(r)
        st = stats(r)
        boot[s] = {**st, 'years': len(r) / PPY, 'p05': float(np.percentile(bs, 5)), 'p95': float(np.percentile(bs, 95)),
                   'share_le_0': float((bs <= 0).mean())}
        print(f"  {s:5s}: {boot[s]['years']:.2f} 年  夏普 {st['sharpe']:.2f} [{boot[s]['p05']:.2f}, {boot[s]['p95']:.2f}]  "
              f"年化 {st['ann']:.1%}  最大回撤 {st['mdd']:.1%}")
    json.dump(boot, open(OUT / 'bootstrap.json', 'w'), indent=1)

    cont = next(r for r in res if r['group'] == 'continuous')
    c = pd.DataFrame(cont['all_returns'])
    c['timestamp'] = pd.to_datetime(c['timestamp'])
    sharpe = lambda x: x.mean() / x.std() * np.sqrt(PPY)
    yearly = c.groupby(c.timestamp.dt.year)['net'].apply(sharpe)
    quarterly = c.groupby(c.timestamp.dt.to_period('Q'))['net'].apply(sharpe)
    yearly.rename('sharpe').to_csv(OUT / 'yearly.csv')
    quarterly.rename('sharpe').to_csv(OUT / 'quarterly.csv')
    print("\n训练+验证连续运行的分年度夏普: " + "  ".join(f"{k}: {v:.2f}" for k, v in yearly.items()))
    print(f"分季度：{len(quarterly)} 个季度中 {int((quarterly < 0).sum())} 个为负，中位数 {quarterly.median():.2f}")


if __name__ == '__main__':
    main()
