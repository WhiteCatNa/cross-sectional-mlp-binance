"""横截面 + 神经网络信号的多目标组合搜索（Optuna NSGA-II），只用横截面信号，不含趋势、资金费套利、资金费意外

    python xs_moo.py screen                      # 每个信号单独运行的训练期样本外表现（决定候选池，只看训练期）
    python xs_moo.py search --trials 4000        # NSGA-II 搜索，研究存盘在 results/xs_moo/study.log，可断点续跑
    python xs_moo.py report                      # Pareto 前沿 + 按预注册规则选点 + 验证期确认
    python xs_moo.py verify                      # 快速评估器与 Ensemble.run 逐期对账

信号池（打分 [决策日 × 币]，走步样本外，行情截断在 VAL_END，测试集不载入）：
- 神经网络：results/xs_seq2seq（stec_tft / tft / lstm_s2s）与 results/xs_nn（nn3 / listnet / attn_listnet / sharpe_net）
  的已存走步打分（2022-01 起每 6 个月重训，5 个种子集成）
- 横截面规则因子：横截面动量族（ensemble_strategy 内置 30/60/90 天）与 xs_features 里的单因子（方向按文献事先定死）
组合机制与生产一致（ensemble_strategy.Ensemble：族内等权、族风险预算、目标波动、平滑、不调仓区间、净敞口上限、分档成本、资金费）。
为了让一次评估只需几十毫秒，每个决策点的可交易子集、协方差、各族单位波动权重预先算好一次（FastBook），
试验只做"加权 → 缩放到目标波动 → 净敞口 → 平滑/不调仓/隔 k 天调仓 → 记账"。verify 子命令保证它与 Ensemble.run 一致。

目标（训练期样本外 2022-01 ~ 2024-06，净值含成本与资金费）：最大化夏普、最大化年化、最小化最大回撤、最小化日均换手；
约束：训练期最大回撤 ≤ 8%（给样本外留 2 个百分点到用户的 10% 上限），5 个半年区间至少 3 个夏普 > 0。
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config_rl as config
from accounting import BARS_PER_DAY as D, hold, performance
from ensemble_strategy import Ensemble, H
from universe import DynamicMarket

OUT = config.RESULTS_DIR / "xs_moo"
TRAIN = ("2022-01-01", config.TRAIN_END)
VAL = (config.TRAIN_END, config.VAL_END)
FOLDS = [("2022-01-01", "2022-07-01"), ("2022-07-01", "2023-01-01"), ("2023-01-01", "2023-07-01"),
         ("2023-07-01", "2024-01-01"), ("2024-01-01", config.TRAIN_END)]
NN = {'stec_tft': 'xs_seq2seq', 'tft': 'xs_seq2seq', 'lstm_s2s': 'xs_seq2seq',
      'nn3_h1': 'xs_nn', 'nn3_h7': 'xs_nn', 'listnet_h1': 'xs_nn', 'listnet_h7': 'xs_nn',
      'attn_listnet_h1': 'xs_nn', 'attn_listnet_h7': 'xs_nn', 'sharpe_net_h1': 'xs_nn'}
# 规则因子：(特征, 方向)，方向按文献事先定死（动量 +、短期反转 −、低波动 +、彩票效应 −、非流动性 +）
FACTORS = {'mom7': ('r_7d', 1), 'mom28': ('r_28d', 1), 'mom56': ('r_56d', 1), 'rev1': ('r_1d', -1),
           'baz': ('baz', 1), 'lowvol': ('vol_28', -1), 'lowmax': ('max_28', -1), 'illiq': ('amihud_28', 1)}
FRACS = (0.2, 0.3, 0.4)
PPY = 365 * D / H


def nn_scores(name, p, seeds='0-4') -> np.ndarray:
    """seeds: '0-4' 已存打分；'5-9' xs_moo_seeds.py 补训的；'10' 两者平均（= 10 个种子 z 分数的均值）"""
    read = lambda f: pd.read_csv(f, index_col=0, parse_dates=True).reindex(index=p.timestamps, columns=p.symbols).values
    a = read(config.RESULTS_DIR / NN[name] / f"scores_{name}.csv.gz") if seeds in ('0-4', '10') else None
    b = read(OUT / "seeds" / f"scores_{name}_s5-9.csv.gz") if seeds in ('5-9', '10') else None
    return a if b is None else b if a is None else (a + b) / 2


def load_signals(m, p, names=None, seeds='0-4') -> dict:
    """{名字: [T, N] 打分（市场 K 线网格，非决策 K 线为 NaN）}"""
    out = {}
    pos = m.index.get_indexer(p.timestamps)
    for name in NN:
        if names is not None and name not in names:
            continue
        if seeds != '0-4' and not (OUT / "seeds" / f"scores_{name}_s5-9.csv.gz").exists():
            continue                                       # 没有补训种子的信号不进这本账
        arr = np.full((m.T, m.N), np.nan)
        arr[pos] = nn_scores(name, p, seeds)
        out[name] = arr
    for name, (feat, sign) in FACTORS.items():
        if names is not None and name not in names:
            continue
        arr = np.full((m.T, m.N), np.nan)
        arr[pos] = np.where(p.mask, sign * p.feature(feat), np.nan)
        out[name] = arr
    return out


class FastBook:
    """预先算好每个决策点的可交易子集、协方差、成本、持有期收益与各族的单位波动权重"""

    def __init__(self, m, signals: dict, span=(TRAIN[0], VAL[1]), fracs=FRACS):
        self.m = m
        sig = {f"{k}@{f}": v for k, v in signals.items() for f in fracs}
        ens = Ensemble(m, signals=sig, budget={})
        for k, v in signals.items():                       # 不同分组比例
            for f in fracs:
                ens.families[f"{k}@{f}"] = [ens.xs_score(v, frac=f)]
        self.ens = ens
        self.families = ['xsmom'] + list(sig)
        self.bars = np.array(ens.decision_bars(*span))
        self.ts = m.index[self.bars]
        self.ctx, self.U = [], {f: [] for f in self.families}
        self.ar, self.fund, self.cost = [], [], []
        for t in self.bars:
            c = ens.context(t)
            self.ctx.append((c['E'], c['idx'], c['cov']))
            unit = lambda x: ens.scale(x, c['cov'], ens.unit_vol, max_gross=10.0)
            for f in self.families:
                mem = ens.families[f]
                self.U[f].append(unit(sum(unit(fn(t, c)) for fn in mem) / len(mem)) if len(c['idx']) >= 2
                                 else np.zeros(len(c['idx'])))
            self.ar.append(np.nan_to_num(ens.settle[t + H] / ens.close[t] - 1))
            self.fund.append(np.nansum(ens.funding[t + 1:t + H + 1], axis=0))
            self.cost.append(ens.cost_rate(t))
        self.index, self.N = m.index, m.N

    def run(self, budget: dict, span, target_vol=0.045, smooth=0.5, band=0.005, max_net=0.5, max_gross=None,
            rebal_every=1) -> pd.DataFrame:
        """与 Ensemble.run(span) 相同的口径（区间起点空仓）；rebal_every=k 时每 k 个决策点才调仓一次（其余保持漂移仓位，
        不可交易的币仍然清仓）"""
        max_gross = config.MAX_LEVERAGE if max_gross is None else max_gross
        # Ensemble.decision_bars：起点 searchsorted(start, 'right')，终点只含持有期在 end 之前结束的决策
        lo = int(self.index.searchsorted(pd.Timestamp(span[0]), side='right'))
        hi = int(self.index.searchsorted(pd.Timestamp(span[1]), side='right')) - H
        sel = np.flatnonzero((self.bars >= lo) & (self.bars < hi))
        N = self.N
        pos, prev_w = np.zeros(N), None
        nets, turns = np.empty(len(sel)), np.empty(len(sel))
        items = [(f, b) for f, b in budget.items() if b]
        for j, k in enumerate(sel):
            E, idx, cov = self.ctx[k]
            w = np.zeros(N)
            if len(idx) >= 2 and items:
                total = sum(b * self.U[f][k] for f, b in items)
                w[idx] = Ensemble.scale(total, cov, target_vol, max_gross=max_gross)
                w = cap_net(w, max_net)
            w = np.nan_to_num(w)
            if j % rebal_every:                              # 非调仓日：保持漂移后的仓位
                w = pos.copy()
            else:
                w = w if prev_w is None else smooth * w + (1 - smooth) * prev_w
                if band > 0:
                    w = np.where(np.abs(w - pos) < band, pos, w)
            w[~E] = 0.0
            prev_w = w
            nets[j], pos, turns[j], _ = hold(w, pos, self.ar[k], self.fund[k], self.cost[k])
        return pd.DataFrame({'timestamp': self.ts[sel], 'net': nets, 'turnover': turns})



def cap_net(w, max_net):
    if max_net is None:
        return w
    net = w.sum()
    if net > max_net:
        longs = w > 0
        w[longs] *= max(w[longs].sum() - (net - max_net), 0.0) / w[longs].sum()
    elif net < -max_net:
        shorts = w < 0
        w[shorts] *= max(-w[shorts].sum() - (-net - max_net), 0.0) / -w[shorts].sum()
    return w


def stats(df: pd.DataFrame, folds=None) -> dict:
    r = df['net'].values
    if len(r) == 0:
        return {}
    pf = performance(r, PPY)
    out = {'sharpe': pf['sharpe_ratio'], 'annual': pf['annual_return'], 'mdd': pf['max_drawdown'],
           'vol': pf['volatility'], 'turnover': float(df['turnover'].mean())}
    for k, (lo, hi) in enumerate(folds or []):
        x = r[(df['timestamp'] >= lo).values & (df['timestamp'] < hi).values]
        out[f'f{k}'] = x.mean() / x.std() * np.sqrt(PPY) if len(x) and x.std() > 0 else 0.0
    return out


# ------------------------------------------------------------------ 搜索空间
def budget_of(params: dict, pool: list) -> dict:
    frac = params.get('frac', 0.3)
    b = {}
    for s in pool:
        w = params.get(f'w_{s}', 0.0)
        if w:
            b[s if s == 'xsmom' else f"{s}@{frac}"] = w
    return b


def run_params(book, params, pool, span):
    return book.run(budget_of(params, pool), span, target_vol=params['tv'], smooth=params['smooth'],
                    band=params['band'], max_net=params['max_net'], rebal_every=params['rebal'])


def suggest(trial, pool):
    p = {f'w_{s}': trial.suggest_categorical(f'w_{s}', [0.0, 0.5, 1.0]) for s in pool}
    p['frac'] = trial.suggest_categorical('frac', list(FRACS))
    p['tv'] = trial.suggest_float('tv', 0.02, 0.12, step=0.005)
    p['smooth'] = trial.suggest_float('smooth', 0.2, 1.0, step=0.1)
    p['band'] = trial.suggest_categorical('band', [0.0, 0.0025, 0.005, 0.01])
    p['max_net'] = trial.suggest_categorical('max_net', [0.25, 0.5, 1.0])
    p['rebal'] = trial.suggest_categorical('rebal', [1, 2, 3, 5])
    return p


_BOOK = {}


def get_book(pool=None, seeds='0-4'):
    if _BOOK.get('seeds') != seeds:
        _BOOK.clear()
        _BOOK['seeds'] = seeds
    if 'book' not in _BOOK:
        from download import SYMBOLS
        from xs_features import build_panel
        t0 = time.time()
        m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
        p = build_panel(m)
        signals = load_signals(m, p, names=None if pool is None else set(pool), seeds=seeds)
        _BOOK.update(book=FastBook(m, signals), m=m, p=p, signals=signals)
        print(f"FastBook 就绪：{len(_BOOK['book'].families)} 个族 × {len(_BOOK['book'].bars)} 个决策点，"
              f"用时 {time.time() - t0:.0f}s", flush=True)
    return _BOOK['book']


def cached_book(pool=None, seeds='0-4'):
    """FastBook 只需约 10 秒，每个进程各建一份（Ensemble 里有闭包，不便序列化）"""
    return get_book(pool, seeds)


# ------------------------------------------------------------------ 子命令
def cmd_screen(args):
    book = cached_book()
    rows = []
    for s in ['xsmom'] + list(NN) + list(FACTORS):
        fam = s if s == 'xsmom' else f"{s}@0.3"
        df = book.run({fam: 1}, TRAIN)
        rows.append({'signal': s, 'kind': 'nn' if s in NN else 'factor', **stats(df, FOLDS)})
    t = pd.DataFrame(rows)
    t['pos_folds'] = (t[[f'f{k}' for k in range(5)]] > 0).sum(axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "screen_train.csv", index=False)
    pd.set_option('display.width', 220)
    print(t.round(3).to_string(index=False))


def pool_from_screen():
    """预注册的候选池规则：训练期样本外独立净夏普 > 0 且至少 3 个半年区间为正"""
    t = pd.read_csv(OUT / "screen_train.csv")
    return t[(t.sharpe > 0) & (t.pos_folds >= 3)]['signal'].tolist()


def objective_factory(book, pool):
    def objective(trial):
        p = suggest(trial, pool)
        if not budget_of(p, pool):
            trial.set_user_attr('constraint', [1.0, 1.0])
            return 0.0, 0.0, -1.0, 0.0
        st = stats(run_params(book, p, pool, TRAIN), FOLDS)
        pos = sum(st[f'f{k}'] > 0 for k in range(5))
        for k, v in st.items():
            trial.set_user_attr(k, float(v))
        # 约束 <= 0 为满足：回撤不超过 8%，至少 3 个半年区间为正
        trial.set_user_attr('constraint', [float(abs(st['mdd']) - 0.08), float(3 - pos)])
        return st['sharpe'], st['annual'], st['mdd'], st['turnover']
    return objective


def make_study(pool, seed=0):
    warnings.filterwarnings('ignore', category=FutureWarning)
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    OUT.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(OUT / "study.log")))
    sampler = optuna.samplers.NSGAIISampler(population_size=80, seed=seed,
                                            constraints_func=lambda t: t.user_attrs.get('constraint', [1.0, 1.0]))
    return optuna.create_study(study_name='xs_moo', storage=storage, sampler=sampler, load_if_exists=True,
                               directions=['maximize', 'maximize', 'maximize', 'minimize'])


def _worker(args):
    pool, n, seed = args
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    book = cached_book(pool)
    study = make_study(pool, seed)
    study.optimize(objective_factory(book, pool), n_trials=n)
    return n


def cmd_search(args):
    from concurrent.futures import ProcessPoolExecutor
    pool = pool_from_screen()
    (OUT / "pool.json").write_text(json.dumps(pool))
    print("候选池：", pool, flush=True)
    cached_book(pool)
    per = args.trials // args.workers
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(_worker, [(pool, per, 1000 + i) for i in range(args.workers)]))
    print("完成", len(make_study(pool).trials), "次试验")


def feasible_trials(study):
    import optuna
    out = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        if all(c <= 0 for c in t.user_attrs.get('constraint', [1, 1])):
            out.append(t)
    return out


def pareto(trials):
    V = np.array([[t.values[0], t.values[1], t.values[2], -t.values[3]] for t in trials])   # 全部越大越好
    keep = []
    for i in range(len(V)):
        dom = np.all(V >= V[i], axis=1) & np.any(V > V[i], axis=1)
        if not dom.any():
            keep.append(i)
    return [trials[i] for i in keep]


def cmd_verify(args):
    """FastBook 与 Ensemble.run 对账：同一预算、同一参数，逐期净收益应一致"""
    book = cached_book()
    from download import SYMBOLS
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    budget = {'xsmom': 1, 'stec_tft@0.3': 1, 'mom28@0.2': 0.5}
    sig = load_signals(m, get_p(m), names={'stec_tft', 'mom28'})
    ref = Ensemble(m, budget=budget, signals={f"{k}@{f}": v for k, v in sig.items() for f in FRACS})
    for k, v in sig.items():
        for f in FRACS:
            ref.families[f"{k}@{f}"] = [ref.xs_score(v, frac=f)]
    for span in (TRAIN, VAL):
        a = ref.run(span)
        b = book.run(budget, span)
        assert len(a) == len(b) and (pd.to_datetime(a.timestamp).values == b.timestamp.values).all(), (len(a), len(b))
        print(span, "最大逐期差异", float(np.abs(a.net.values - b.net.values).max()))


def get_p(m):
    from xs_features import build_panel
    return build_panel(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['screen', 'search', 'report', 'verify'])
    ap.add_argument('--trials', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    {'screen': cmd_screen, 'search': cmd_search, 'verify': cmd_verify,
     'report': lambda a: __import__('xs_moo_report').main()}[args.cmd](args)


if __name__ == "__main__":
    main()
