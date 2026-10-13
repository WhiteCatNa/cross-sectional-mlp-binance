"""组合层多目标搜索（Optuna NSGA-II）：策略族的选择与风险预算、模型打分的选择、目标波动、平滑、调仓间隔等

    python portfolio_opt.py search --models ref3,v_xattn,... --trials 4000
    python portfolio_opt.py check  ...                      # 见 main()

做法：每个决策日的可交易币池、协方差、各策略族（已各自缩放到单位波动）的仓位只算一次并缓存，
之后每组组合参数只需重放记账（约 0.1 秒），所以可以搜几千组。重放与 ensemble_strategy.Ensemble 逐步一致
（rebalance_every=1 时数值相同，见 verify()）。
- 区间：训练期样本外 2022-01 ~ 2024-06（与 stec_opt 相同，行情截断在 TRAIN_END），5 个半年区间
- 四个目标：稳健夏普（5 个半年区间夏普的均值 − 0.5 × 标准差）↑、年化净收益 ↑、最大回撤 ↓、日均换手 ↓
- 约束：训练期最大回撤 <= 8%（给样本外 10% 的上限留 2 个百分点余量，与生产目标波动的选取规则相同）
- rebalance_every = k：每 k 天才按新目标调仓，其余日子不交易、持仓随价格漂移（不可交易的币照常清仓）
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

import config_rl as config
from accounting import hold, performance
from ensemble_strategy import Ensemble, ROUND5
from universe import DynamicMarket
import stec_opt

OUT = stec_opt.OUT / "portfolio"
FAMS = ('trend', 'xsmom', 'carry', 'funding_surprise')
FRACS = (0.2, 0.3, 0.4)


def load_market(end=config.TRAIN_END, data='data_fixed'):
    from pathlib import Path
    from download import SYMBOLS
    return DynamicMarket(SYMBOLS, data_dir=Path(__file__).parent / data, end=end, extras=True)


def model_signal(m, run: str, seed=None) -> np.ndarray:
    """results/stec_opt/<run>/scores.csv.gz（日打分）铺到 4h K 线网格上；seed 给定时用单种子打分"""
    d = stec_opt.OUT / run
    sc = pd.read_csv(d / "scores.csv.gz", index_col=0, parse_dates=True)
    if seed is not None:
        sc = pd.DataFrame(np.load(d / "seed_scores.npy")[seed], index=sc.index, columns=sc.columns)
    arr = np.full((m.T, m.N), np.nan)
    sc = sc.reindex(columns=list(m.symbols))
    pos = m.index.get_indexer(sc.index)
    ok = pos >= 0
    arr[pos[ok]] = sc.values[ok]
    return arr


class Cache:
    """span 内每个决策点：可交易掩码、子集下标、协方差、成本率、持有期收益与资金费，以及各策略族的单位波动仓位"""

    def __init__(self, m, span, signals: dict):
        ens = Ensemble(m, budget={'trend': 1}, signals=None)
        self.ens, self.m = ens, m
        members = {k: ens.families[k] for k in FAMS}
        for name, sig in signals.items():
            for f in FRACS:
                members[f'{name}@{f}'] = [ens.xs_score(sig, frac=f)]
        self.names = list(members)
        H = config.REBALANCE_INTERVAL
        self.steps = []
        t0 = time.time()
        for t in ens.decision_bars(*span):
            c = ens.context(t)
            st = {'t': t, 'ts': ens.index[t], 'E': c['E'], 'idx': c['idx'], 'cov': c['cov'],
                  'ar': np.nan_to_num(ens.settle[t + H] / ens.close[t] - 1),
                  'fund': np.nansum(ens.funding[t + 1:t + H + 1], axis=0), 'cost': ens.cost_rate(t), 'fam': {}}
            if len(c['idx']) >= 2:
                unit = lambda x: ens.scale(x, c['cov'], ens.unit_vol, max_gross=10.0)
                for k, mem in members.items():
                    st['fam'][k] = unit(sum(unit(fn(t, c)) for fn in mem) / len(mem))
            self.steps.append(st)
        self.ts = pd.DatetimeIndex([s['ts'] for s in self.steps])
        print(f"缓存 {len(self.steps)} 个决策点、{len(self.names)} 个策略族：{time.time() - t0:.0f} 秒", flush=True)

    def replay(self, budget: dict, target_vol=0.045, smooth=0.5, band=0.005, max_net=0.5, rebalance_every=1,
               max_gross=None) -> pd.DataFrame:
        ens, N = self.ens, self.m.N
        max_gross = config.MAX_LEVERAGE if max_gross is None else max_gross
        pos, prev_w, rows = np.zeros(N), None, []
        budget = {k: v for k, v in budget.items() if v}
        for i, st in enumerate(self.steps):
            E = st['E']
            if prev_w is None or i % rebalance_every == 0:
                target = np.zeros(N)
                if st['fam']:
                    total = sum(b * st['fam'][k] for k, b in budget.items()) if budget else 0.0
                    if np.any(total):
                        target[st['idx']] = ens.scale(total, st['cov'], target_vol, max_gross=max_gross)
                    ens.max_net = max_net
                    target = ens.cap_net(target)
                w = target if prev_w is None else smooth * target + (1 - smooth) * prev_w
                if band > 0:
                    w = np.where(np.abs(w - pos) < band, pos, w)
            else:
                w = pos.copy()                                   # 非调仓日：不交易
            w = np.nan_to_num(w)
            w[~E] = 0.0
            prev_w = w
            net, pos, turnover, cost = hold(w, pos, st['ar'], st['fund'], st['cost'])
            rows.append((net, turnover, cost, float(np.abs(w).sum())))
        return pd.DataFrame(rows, columns=['net', 'turnover', 'cost', 'gross'], index=self.ts)


FOLD_EDGES = [pd.Timestamp(a) for a, _ in stec_opt.FOLDS] + [pd.Timestamp(stec_opt.FOLDS[-1][1])]


def score(df: pd.DataFrame, folds=True) -> dict:
    perf = performance(df['net'].values, 365)
    out = {'sharpe': perf['sharpe_ratio'], 'annual': perf['annual_return'], 'mdd': perf['max_drawdown'],
           'vol': perf['volatility'], 'turnover': float(df['turnover'].mean()), 'gross': float(df['gross'].mean())}
    if folds:
        fs = []
        for a, b in zip(FOLD_EDGES, FOLD_EDGES[1:]):
            r = df['net'].values[(df.index >= a) & (df.index < b)]
            fs.append(r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.0)
        out['folds'] = [float(x) for x in fs]
        out['robust'] = float(np.mean(fs) - 0.5 * np.std(fs))
    return out


def params_to_kwargs(p: dict):
    budget = {k: p[f'w_{k}'] for k in FAMS}
    if p['model'] != 'none':
        budget[f"{p['model']}@{p['frac']}"] = p['w_model']
    kw = dict(target_vol=p['target_vol'], smooth=p['smooth'], band=p['band'], max_net=p['max_net'],
              rebalance_every=p['rebalance_every'])
    return budget, kw


def search(cache: Cache, models: list, trials: int, seed=0, study_name='portfolio'):
    OUT.mkdir(parents=True, exist_ok=True)
    W = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]

    def objective(trial):
        p = {f'w_{k}': trial.suggest_categorical(f'w_{k}', W) for k in FAMS}
        p['model'] = trial.suggest_categorical('model', ['none'] + models)
        p['w_model'] = trial.suggest_categorical('w_model', W[1:])
        p['frac'] = trial.suggest_categorical('frac', list(FRACS))
        p['target_vol'] = trial.suggest_float('target_vol', 0.03, 0.08, step=0.005)
        p['smooth'] = trial.suggest_float('smooth', 0.2, 1.0, step=0.1)
        p['band'] = trial.suggest_categorical('band', [0.0, 0.0025, 0.005, 0.01])
        p['max_net'] = trial.suggest_categorical('max_net', [0.25, 0.5, 1.0])
        p['rebalance_every'] = trial.suggest_categorical('rebalance_every', [1, 2, 3, 5])
        budget, kw = params_to_kwargs(p)
        if not any(budget.values()):
            raise optuna.TrialPruned()
        s = score(cache.replay(budget, **kw))
        for k in ('sharpe', 'annual', 'mdd', 'vol', 'gross'):
            trial.set_user_attr(k, s[k])
        trial.set_user_attr('folds', s['folds'])
        trial.set_user_attr('constraint', [-s['mdd'] - 0.08])
        return s['robust'], s['annual'], -s['mdd'], s['turnover']

    sampler = optuna.samplers.NSGAIISampler(population_size=100, seed=seed,
                                            constraints_func=lambda t: t.user_attrs['constraint'])
    study = optuna.create_study(study_name=study_name, storage=f"sqlite:///{OUT / 'portfolio.db'}", load_if_exists=True,
                                sampler=sampler, directions=['maximize', 'maximize', 'minimize', 'minimize'])
    # 先放入几个人工方案作为起点：第五轮、第六轮、生产组合（模型替换横截面动量）
    seeds_ = [dict(w_trend=1.0, w_xsmom=1.0, w_carry=1.0, w_funding_surprise=0.0, model='none'),
              dict(w_trend=1.0, w_xsmom=0.0, w_carry=2.0, w_funding_surprise=1.0, model='none')]
    seeds_ += [dict(w_trend=1.0, w_xsmom=0.0, w_carry=1.0, w_funding_surprise=0.0, model=mm) for mm in models]
    if not study.trials:
        for s in seeds_:
            study.enqueue_trial({**s, 'w_model': 1.0, 'frac': 0.3, 'target_vol': 0.045, 'smooth': 0.5, 'band': 0.005,
                                 'max_net': 0.5, 'rebalance_every': 1})
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study


def front(study) -> pd.DataFrame:
    rows = []
    for t in study.best_trials:
        if t.user_attrs['constraint'][0] > 0:
            continue
        rows.append({'trial': t.number, 'robust': t.values[0], 'sharpe': t.user_attrs['sharpe'], 'annual': t.values[1],
                     'mdd': -t.values[2], 'turnover': t.values[3], 'vol': t.user_attrs['vol'],
                     'folds': ' / '.join(f'{x:.2f}' for x in t.user_attrs['folds']), **t.params})
    return pd.DataFrame(rows).sort_values('robust', ascending=False)


def verify(m, cache: Cache, model: str):
    """rebalance_every=1 时重放必须与 Ensemble.run 一致"""
    sig = model_signal(m, model)
    span = (stec_opt.SEL_SPAN[0], stec_opt.SEL_SPAN[1])
    ref = Ensemble(m, target_vol=0.045, budget={'trend': 1, 'carry': 1, 'xs': 1}, signals={'xs': sig}).run(span)
    got = cache.replay({'trend': 1, 'carry': 1, f'{model}@0.3': 1})
    diff = np.abs(ref['net'].values - got['net'].values).max()
    print(f"校验 {model}: Ensemble 夏普 {score(ref.set_index('timestamp'), False)['sharpe']:.4f}，重放 "
          f"{score(got, False)['sharpe']:.4f}，逐日最大差 {diff:.2e}")
    assert diff < 1e-10


def row_params(r) -> dict:
    p = {k: r[k] for k in ['w_' + f for f in FAMS] + ['model', 'w_model', 'frac', 'target_vol', 'smooth', 'band',
                                                         'max_net', 'rebalance_every']}
    p['rebalance_every'], p['frac'] = int(p['rebalance_every']), float(p['frac'])
    return p


def seedcheck(points: pd.DataFrame, suffix='_s10'):
    """训练期样本外：每个候选的模型换成 10 种子重跑的打分（<模型>_s10），分别用 10 种子集成和每个单种子打分重放"""
    m = load_market()
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for _, r in points.iterrows():
            p = row_params(r)
            run = p['model'] + suffix if p['model'] != 'none' else None
            sigs = {}
            if run:
                n = np.load(stec_opt.OUT / run / "seed_scores.npy", mmap_mode='r').shape[0]
                sigs = {'ens': model_signal(m, run), **{f's{k}': model_signal(m, run, k) for k in range(n)}}
            cache = Cache(m, stec_opt.SEL_SPAN, sigs)
            res = {}
            for key in (list(sigs) or ['ens']):
                q = {**p, 'model': key if run else 'none'}
                budget, kw = params_to_kwargs(q)
                res[key] = score(cache.replay(budget, **kw))
            single = [v for k, v in res.items() if k != 'ens']
            e = res['ens']
            rows.append({'trial': r['trial'], 'model': p['model'], 'sharpe_ens': e['sharpe'], 'robust_ens': e['robust'],
                         'annual_ens': e['annual'], 'mdd_ens': e['mdd'], 'turnover_ens': e['turnover'],
                         'folds_ens': ' / '.join(f'{x:.2f}' for x in e['folds']),
                         'sharpe_seed_mean': np.mean([x['sharpe'] for x in single]) if single else np.nan,
                         'sharpe_seed_min': np.min([x['sharpe'] for x in single]) if single else np.nan,
                         'mdd_seed_worst': np.min([x['mdd'] for x in single]) if single else np.nan})
    return pd.DataFrame(rows)


def holdout(points: pd.DataFrame, split: str, evaluate_test=False):
    """冻结的候选在验证期（2024-07 ~ 2025-08）或留出集（2025-09 起，须 evaluate_test）上的表现。
    模型打分取 results/stec_opt/full/<模型>_s10（全区间走步，每 6 个月重训，10 个种子）"""
    if split == 'test' and not evaluate_test:
        raise SystemExit("留出集只在显式 --evaluate-test 时计算")
    span = {'val': (config.TRAIN_END, config.VAL_END), 'test': (config.VAL_END, None)}[split]
    m = load_market(end=None)
    models = sorted({r['model'] for _, r in points.iterrows() if r['model'] != 'none'})
    sigs = {}
    for mm in models:
        sc = pd.read_csv(stec_opt.OUT / 'full' / f'{mm}_s10' / "scores.csv.gz", index_col=0, parse_dates=True)
        arr = np.full((m.T, m.N), np.nan)
        sc = sc.reindex(columns=list(m.symbols))
        pos = m.index.get_indexer(sc.index)
        arr[pos[pos >= 0]] = sc.values[pos >= 0]
        sigs[mm] = arr
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        cache = Cache(m, span, sigs)
        rows = []
        for _, r in points.iterrows():
            budget, kw = params_to_kwargs(row_params(r))
            s = score(cache.replay(budget, **kw), folds=False)
            rows.append({'trial': r['trial'], 'split': split, **{k: s[k] for k in ('sharpe', 'annual', 'mdd', 'vol', 'turnover')}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'search', 'seedcheck', 'holdout'])
    ap.add_argument('--points', help='候选点 CSV（front 的若干行）')
    ap.add_argument('--split', default='val')
    ap.add_argument('--evaluate-test', action='store_true')
    ap.add_argument('--models', default='ref3,v_xattn,v_corrgraph')
    ap.add_argument('--trials', type=int, default=3000)
    ap.add_argument('--study', default='portfolio')
    args = ap.parse_args()
    models = args.models.split(',')
    if args.cmd in ('seedcheck', 'holdout'):
        pts = pd.read_csv(args.points)
        out = seedcheck(pts) if args.cmd == 'seedcheck' else holdout(pts, args.split, args.evaluate_test)
        name = Path(args.points).stem + ('_seeds' if args.cmd == 'seedcheck' else f'_{args.split}')
        out.to_csv(OUT / f'{name}.csv', index=False)
        with pd.option_context('display.width', 250, 'display.max_columns', 30):
            print(out.to_string(index=False))
        return
    m = load_market()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        cache = Cache(m, stec_opt.SEL_SPAN, {mm: model_signal(m, mm) for mm in models})
        if args.cmd == 'verify':
            verify(m, cache, models[0])
            return
        t0 = time.time()
        study = search(cache, models, args.trials, study_name=args.study)
    f = front(study)
    f.to_csv(OUT / f'{args.study}_front.csv', index=False)
    print(f"{len(study.trials)} 个试验，{(time.time() - t0) / 60:.1f} 分钟；满足回撤约束的 Pareto 点 {len(f)} 个")
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(f.head(40).to_string(index=False))


if __name__ == "__main__":
    main()
