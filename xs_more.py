"""在 PR #30 推荐方案（最终配置 + 资金费两因子 @10.5%）上继续找提升

    python xs_more.py ic                      # 各特征训练期 / 验证期 RankIC（只用训练期定方向），写 feature_ic.csv
    python xs_more.py screen --workers 2      # 预注册筛选：逐个加规则因子、贝塔中性构造，写 screen.csv
    python xs_more.py report --batches 0-4,5-9,10-14 --full 0-14 --cands ...

预注册（2026-10-15，看筛选结果之前）：
- 基准 B = 最终配置 + xs_carry 0.5 + xs_fsurp 0.5，其余旋钮同 xs_max.KNOBS，目标波动先统一 7% 比配置质量。
- 候选规则因子：训练期 1 天 RankIC 的 |t| ≥ 3（或文献上常见的规模 / 非流动性）的特征，方向 = 训练期 IC 的符号
  （验证期不参与定方向）。每个以权重 0.5 加到 B 上。
- 构造：组合权重对 [贝塔] 或 [1, 贝塔] 做横截面投影去掉暴露（贝塔 = 对等权市场的 28 天贝塔）。
- 判据：两批种子（0~4、5~9）训练期、验证期的夏普都比 B 高才算"通过"；通过的再贪心合并，最后在种子 10~14、
  15~19（选点没用到）上复核，并按 xs_max 的回撤规则（每批训练、验证回撤都 ≤ 9%）定杠杆。

结果（第一轮）：通过的是贝塔中性、f_prem（溢价指数低的做多）、f_idio；种子 10~14 上只有贝塔中性两期夏普都更高，
但它和 f_prem 在训练期的回撤（2023-11 山寨币上涨那段）都变深。

最终复核（2026-10-15，在种子 15~19 训练完、看结果之前定）：
- 在种子 15~19 上比较 B、B 贝塔中性、B + 溢价、B + 溢价 贝塔中性：目标波动 7% 下训练期、验证期夏普都高于 B，
  并且在选点批次定的杠杆（report_sel.csv）下两期回撤都 ≤ 9%，才算赢。
- 种子数：B 在目标波动 7% 下，5 / 10 / 15 / 20 个种子的所有批次组合取平均，看夏普是否继续随种子数上升。

最终结果（PROGRESS.md "继续找提升"一节）：溢价因子、贝塔中性在种子 15~19 上没通过（按选点杠杆训练期回撤 -11.7% / -11.8%）。
种子 15~19 是一批"差种子"：PR #30 方案在 10 种子组合 10~19 上 @10.5% 训练期回撤 -10.8%，破 10% 红线。
20 种子集成按 6 种 10 种子组合定杠杆为 9%（python xs_more.py seeds / lever20）。
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import xs_max as xm
import xs_moo as x
from xs_max import NN5, FAC, FUND, REC, KNOBS, OUT, unit

BASE = {**REC, 'xs_carry': 0.5, 'xs_fsurp': 0.5}
# 训练期 1 天 RankIC（feature_ic.csv）定的方向
RULES = {'f_vol28': ('vol_28', -1), 'f_idio': ('idio_28', -1), 'f_beta': ('beta_28', -1), 'f_max': ('max_28', -1),
         'f_min': ('min_28', 1), 'f_lo28': ('lo_28', -1), 'f_size': ('dvol_30', 1), 'f_amihud': ('amihud_28', -1),
         'f_rev3': ('r_3d', -1), 'f_rev7': ('r_7d', -1), 'f_nrev7': ('nr_7d', -1), 'f_oi7': ('oi_chg_7d', -1),
         'f_oi1': ('oi_chg_1d', -1), 'f_oivol': ('oi_to_vol', 1), 'f_taker': ('taker_ratio', 1),
         'f_prem': ('premium_1d', -1), 'f_fund1': ('fund_1d', -1)}


_nn_batch = xm.nn_batch


def nn_batch(name, p, seeds):
    """在 xs_max.nn_batch 上加任意批次组合，如 '5-9+10-14'（各批 5 个种子，等权平均）"""
    if '+' not in seeds:
        if seeds in ('0-4', '5-9', '10-14', '0-9', '0-14') or name not in NN5:
            return _nn_batch(name, p, seeds)
        f = xm.SEEDS_DIR / f"scores_{name}_s{seeds}.csv.gz"             # 新补训的批次，如 15-19
        return pd.read_csv(f, index_col=0, parse_dates=True).reindex(index=p.timestamps, columns=p.symbols).values
    bs = seeds.split('+')
    return sum(nn_batch(name, p, b) for b in bs) / len(bs)


xm.nn_batch = nn_batch


def load_more(batches):
    """xs_max.load + 规则因子 + 贝塔"""
    S = xm.setup(NN5 + FAC + FUND, batches)
    if 'beta' not in S:
        m, p = S['m'], S['p']
        for b in batches:
            for n, (feat, sign) in RULES.items():
                S['sig'][b][n] = xm._grid(m, p, np.where(p.mask, sign * p.feature(feat), np.nan))
        S['beta'] = xm._grid(m, p, p.feature('beta_28'))
    return S


def neutral_targets(book, U, beta, mode):
    if not mode:
        return U
    out = []
    for k, t in enumerate(book.bars):
        E, idx, cov, vol = book.ctx[k]
        u = U[k]
        if len(idx) < 3 or not np.any(u):
            out.append(u)
            continue
        b = np.nan_to_num(beta[t, idx], nan=1.0)
        X = b[:, None] if mode == 'beta' else np.column_stack([np.ones(len(idx)), b])
        w = u - X @ np.linalg.lstsq(X, u, rcond=None)[0]
        out.append(unit(w, cov) if np.any(w) else w)
    return out


def evaluate(cfg, batch):
    S = xm._S
    names = [n for n, w in cfg['weights'].items() if w]
    U = xm.targets(S['book'], xm.scored(batch, names, cfg['hl']), cfg['weights'], cfg['construct'], cfg['frac'])
    U = neutral_targets(S['book'], U, S['beta'], cfg.get('neutral'))
    out = {}
    for pname, span in (('tr', x.TRAIN), ('va', x.VAL)):
        st = x.stats(xm.run(S['book'], U, span, cfg['tv'], cfg['smooth'], cfg['band'], cfg['max_net'], cfg['vt']),
                     x.FOLDS if pname == 'tr' else None)
        out.update({f'{pname}_{k}': st[k] for k in ('annual', 'sharpe', 'mdd', 'turnover', 'vol')})
    return out


def screen_cfgs():
    cfgs = [('B', BASE, None), ('B 资金费各 1.0', {**BASE, 'xs_carry': 1.0, 'xs_fsurp': 1.0}, None),
            ('B 贝塔中性', BASE, 'beta'), ('B 美元+贝塔中性', BASE, 'dollar_beta')]
    cfgs += [(f'B + {n}', {**BASE, n: 0.5}, None) for n in RULES]
    return [dict(name=n, weights=w, neutral=nt, tv=0.07, **KNOBS) for n, w, nt in cfgs]


BATCHES = ['0-4', '5-9']


def _job(cfg):
    load_more(BATCHES)
    res = {'name': cfg['name']}
    for b in BATCHES:
        res.update({f'{b}_{k}': v for k, v in evaluate(cfg, b).items()})
    return res


def cmd_screen(a):
    global BATCHES
    BATCHES = a.batches.split(',')
    cfgs = screen_cfgs()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, cfgs))
    print(f"{len(cfgs)} 个配置 {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows)
    base = df.iloc[0]
    sh = [f'{b}_{p}_sharpe' for b in BATCHES for p in ('tr', 'va')]
    df['pass'] = (df[sh] > base[sh].values).all(axis=1)
    df['d_min_sharpe'] = (df[sh] - base[sh].values).min(axis=1)
    df.to_csv(OUT / f"{a.out}.csv", index=False)
    pd.set_option('display.width', 250)
    cols = ['name'] + sh + [f'{b}_{p}_annual' for b in BATCHES for p in ('tr', 'va')] + ['pass', 'd_min_sharpe']
    print(df[cols].round(3).to_string(index=False))


CANDS = {    # 第一轮筛选通过的三项（贝塔中性、f_prem、f_idio）及其贪心合并；(权重, 中性化)
    'B（PR #30 推荐）': (BASE, None),
    'B 贝塔中性': (BASE, 'beta'),
    'B + 溢价': ({**BASE, 'f_prem': 0.5}, None),
    'B + 特质波动': ({**BASE, 'f_idio': 0.5}, None),
    'B + 溢价 贝塔中性': ({**BASE, 'f_prem': 0.5}, 'beta'),
    'B + 溢价 + 特质波动': ({**BASE, 'f_prem': 0.5, 'f_idio': 0.5}, None),
    'B + 溢价 + 特质波动 贝塔中性': ({**BASE, 'f_prem': 0.5, 'f_idio': 0.5}, 'beta'),
}


def _lever_job(args):
    name, batches = args
    load_more(batches)
    w, nt = CANDS[name]
    best = None
    for tv in np.round(np.arange(0.05, 0.2001, 0.005), 3):
        cfg = dict(weights=w, neutral=nt, tv=tv, **KNOBS)
        worst = min(min(r['tr_mdd'], r['va_mdd']) for r in (evaluate(cfg, b) for b in batches))
        if worst < -xm.MDD_CAP:
            break
        best = tv
    return name, best


def cmd_report(a):
    batches = a.batches.split(',')
    with ProcessPoolExecutor(a.workers) as ex:
        lev = list(ex.map(_lever_job, [(n, batches) for n in CANDS]))
    load_more(batches + [a.full])
    out = []
    for name, tv in lev:
        w, nt = CANDS[name]
        for b in batches + [a.full]:
            out.append({'case': name, 'tv': tv, 'seeds': b, **evaluate(dict(weights=w, neutral=nt, tv=tv, **KNOBS), b)})
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"{a.out}.csv", index=False)
    pd.set_option('display.width', 250)
    cols = ['case', 'tv', 'seeds', 'tr_annual', 'tr_sharpe', 'tr_mdd', 'tr_turnover', 'va_annual', 'va_sharpe',
            'va_mdd', 'va_turnover']
    print(df[cols].round(3).to_string(index=False))


def cmd_ic(a):
    """各特征对未来 1 / 7 天收益的横截面秩相关（训练期、验证期分开）；规则因子的方向只看训练期 1 天"""
    from xs_features import FEATURES
    S = xm.setup(NN5 + FAC + FUND, ['0-4'])
    p = S['p']
    sel = {k: (p.timestamps >= pd.Timestamp(lo)) & (p.timestamps < pd.Timestamp(hi))
           for k, (lo, hi) in (('tr', x.TRAIN), ('va', x.VAL))}

    def ric(f, y, s):
        r = []
        for b in np.flatnonzero(s):
            ok = p.mask[b] & np.isfinite(f[b]) & np.isfinite(y[b])
            if ok.sum() >= 10:
                r.append(pd.Series(f[b][ok]).rank().corr(pd.Series(y[b][ok]).rank()))
        r = np.array(r)
        return r.mean(), r.mean() / r.std() * np.sqrt(len(r))
    rows = []
    for fn in FEATURES:
        for h in (1, 7):
            (a, ta), (b, tb) = ric(p.feature(fn), p.fwd[h], sel['tr']), ric(p.feature(fn), p.fwd[h], sel['va'])
            rows.append(dict(feat=fn, h=h, ic_tr=a, t_tr=ta, ic_va=b, t_va=tb))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "feature_ic.csv", index=False)
    print(df.round(3).to_string(index=False))


def cmd_check(a):
    """用 --lev 文件（选点批次上定的杠杆）在别的种子批上复核，不重新定杠杆"""
    batches = a.batches.split(',')
    lev = pd.read_csv(OUT / f"{a.lev}.csv").groupby('case')['tv'].first()
    load_more(batches)
    out = []
    for name, (w, nt) in CANDS.items():
        for b in batches:
            out.append({'case': name, 'tv': lev[name], 'seeds': b,
                        **evaluate(dict(weights=w, neutral=nt, tv=lev[name], **KNOBS), b)})
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"{a.out}.csv", index=False)
    pd.set_option('display.width', 250)
    cols = ['case', 'tv', 'seeds', 'tr_annual', 'tr_sharpe', 'tr_mdd', 'tr_turnover', 'va_annual', 'va_sharpe',
            'va_mdd', 'va_turnover']
    print(df[cols].round(3).to_string(index=False))


B4 = ['0-4', '5-9', '10-14', '15-19']
ALL20 = '+'.join(B4)


def _ev(tv, b, w=BASE, nt=None):
    return evaluate(dict(weights=w, neutral=nt, tv=tv, **KNOBS), b)


def cmd_seeds(a):
    """B 在目标波动 7% 下，5 / 10 / 15 / 20 个种子的所有批次组合（写 nseeds.csv）"""
    from itertools import combinations
    combos = ['+'.join(c) for n in (1, 2, 3, 4) for c in combinations(B4, n)]
    load_more(combos)
    d = pd.DataFrame([{'seeds': b, 'n': 5 * len(b.split('+')), **_ev(0.07, b)} for b in combos])
    d.to_csv(OUT / "nseeds.csv", index=False)
    print(d.groupby('n')[['tr_sharpe', 'va_sharpe', 'tr_annual', 'va_annual', 'tr_mdd', 'va_mdd']].agg(['mean', 'min'])
          .round(3).to_string())


def cmd_lever20(a):
    """20 种子集成的杠杆：用 6 种 10 种子组合（或 4 批 5 种子）跑回撤规则，再报 20 种子与 PR #30 @10.5% 的成绩（lever_20.csv）"""
    from itertools import combinations
    b10 = ['+'.join(c) for c in combinations(B4, 2)]
    load_more(B4 + b10 + [ALL20])

    def lever(bs):
        best = None
        for tv in np.round(np.arange(0.05, 0.2001, 0.005), 3):
            if min(min(r['tr_mdd'], r['va_mdd']) for r in (_ev(tv, b) for b in bs)) < -xm.MDD_CAP:
                break
            best = tv
        return best
    rows = []
    for rule, bs in (('4 批 5 种子', B4), ('6 种 10 种子组合', b10)):
        tv = lever(bs)
        rows += [{'rule': rule, 'tv': tv, 'seeds': b, **_ev(tv, b)} for b in bs + [ALL20]]
    rows += [{'rule': 'PR #30 @10.5%', 'tv': 0.105, 'seeds': b, **_ev(0.105, b)} for b in b10 + [ALL20]]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "lever_20.csv", index=False)
    pd.set_option('display.width', 250)
    cols = ['rule', 'tv', 'seeds', 'tr_annual', 'tr_sharpe', 'tr_mdd', 'tr_turnover', 'va_annual', 'va_sharpe',
            'va_mdd', 'va_turnover']
    print(d[cols].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['ic', 'screen', 'report', 'check', 'seeds', 'lever20'])
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--batches', default='0-4,5-9')
    ap.add_argument('--full', default='0-9')
    ap.add_argument('--out', default=None)
    ap.add_argument('--lev', default='report_sel')
    a = ap.parse_args()
    a.out = a.out or a.cmd
    {'ic': cmd_ic, 'screen': cmd_screen, 'report': cmd_report, 'check': cmd_check, 'seeds': cmd_seeds, 'lever20': cmd_lever20}[a.cmd](a)


if __name__ == "__main__":
    main()
