"""横截面 + 神经网络：找更好的组合方法，把扣成本后的年化收益做到最大（回撤约束下）

    python xs_max.py verify          # 与 xs_moo.FastBook 对账（'sum' 组合、不平滑分数时逐期一致）
    python xs_max.py grid            # 预注册的组合方法网格（两批种子取较差），写 results/xs_max/grid.csv
    python xs_max.py report          # 选点 + 定杠杆 + 10/20 种子报告

现有最终配置（PR #29）的组合方式是"每个信号各自做一个 30/40/30 多空组合，缩放到单位波动后按权重相加"（下称 sum）。
这里比较几种别的做法（全部在写结果之前定死）：
- 打分平滑（ema）：每个信号的横截面 z 分数先按币做指数平滑（半衰期 hl 天）再排序。调仓随打分慢慢变，换手下降，
  而打分本身的信息衰减比"仓位平滑"慢（仓位平滑会把已经失效的旧仓位也拖着）。
- 合成打分（composite）：各信号先做横截面秩归一化到 [-1, 1]，按权重平均成一个打分，再做一个多空组合（1/波动加权）。
- 秩线性权重（linear）：合成打分的秩直接当权重（中心化后除以波动），没有 30% 分位的硬切，边界上的币不再来回进出。
- 已实现波动叠加（vt）：按过去 60 天组合实际净收益的波动把仓位整体缩放到目标波动（缩放倍数夹在 0.5~1.5），
  事前协方差在加密市场上偏低估，叠加让实际波动更贴近目标，回撤约束下可以多用一点杠杆。

口径与 xs_moo 相同：训练期 2022-01 ~ 2024-06、验证期 2024-07 ~ 2025-08 走步样本外，净值扣分档成本与资金费；
测试期（2025-09 起）已在 2026-10-13 用掉，这里不载入（行情截断在 VAL_END）。
稳健性：每个配置在两批种子（0~4 与 5~9；种子 10~14 补训完后再加第三批）上各算一次，取较差的一批。
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

import config_rl as config
import xs_moo as x
from accounting import hold
from ensemble_strategy import Ensemble, H

OUT = config.RESULTS_DIR / "xs_max"
NN5 = ['stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1']
FAC = ['mom56', 'baz', 'lowvol']
FUND = ['xs_carry', 'xs_fsurp']                                          # 横截面资金费因子（Ensemble 的 carry / funding_surprise 的打分版）
NEW7 = ['cae', 'itrans', 'lgbm_rank', 'master', 'tft_ic', 'tft_listnet', 'tft_sharpe']
SEEDS_DIR = x.OUT / "seeds"
NEW_CK = config.RESULTS_DIR / "xs_new" / "ckpt"
REC = {'stec_tft': 0.5, 'tft': 0.5, 'listnet_h7': 1.0, 'attn_listnet_h1': 0.5, 'sharpe_net_h1': 1.5,
       'mom56': 0.5, 'baz': 0.5}                                   # 现有最终配置（第二轮推荐点）的权重
REC_KNOBS = dict(frac=0.2, smooth=0.3, band=0.005, max_net=0.5)
MDD_CAP = 0.09                                                     # 定杠杆：两批种子训练期、验证期回撤都 ≤ 9%（给 10% 底线留 1 个点）


# ------------------------------------------------------------------ 数据
def _grid(m, p, arr):
    out = np.full((m.T, m.N), np.nan)
    out[m.index.get_indexer(p.timestamps)] = arr
    return out


def nn_batch(name, p, seeds):
    """seeds: '0-4' / '5-9' / '10-14' / '0-9' / '0-14'；多批 = 各批 z 分数均值按种子数加权平均"""
    read = lambda f: pd.read_csv(f, index_col=0, parse_dates=True).reindex(index=p.timestamps, columns=p.symbols).values
    if name == 'rff':
        if seeds in ('0-9', '0-14'):
            bs = [('0-4', 5), ('5-9', 5)] + ([('10-14', 5)] if seeds == '0-14' else [])
            return sum(n * read(OUT / f"scores_rff_s{b}.csv.gz") for b, n in bs) / sum(n for _, n in bs)
        return read(OUT / f"scores_rff_s{seeds}.csv.gz")
    if name in NEW7:
        from xs_new_study import REFITS
        lo, hi = map(int, seeds.split('-'))
        ss = range(lo, hi + 1)
        out = []
        for s in ss:
            a = np.full(p.mask.shape, np.nan)
            for i in range(len(REFITS)):
                c = np.load(NEW_CK / f"{name}_{i}_{s}.npy")
                a[c[:, 0].astype(int)] = c[:, 1:]
            out.append(a)
        import xs_models
        return xs_models.ensemble_scores(out)
    parts = {'0-4': [(5, lambda: read(config.RESULTS_DIR / x.NN[name] / f"scores_{name}.csv.gz"))],
             '5-9': [(5, lambda: read(SEEDS_DIR / f"scores_{name}_s5-9.csv.gz"))],
             '10-14': [(5, lambda: read(SEEDS_DIR / f"scores_{name}_s10-14.csv.gz"))]}
    parts['0-9'] = parts['0-4'] + parts['5-9']
    parts['0-14'] = parts['0-9'] + parts['10-14']
    tot = sum(n for n, _ in parts[seeds])
    return sum(n * f() for n, f in parts[seeds]) / tot


def funding_scores(m, name):
    """xs_carry：过去 3/7/14 天累计资金费的横截面秩均值取负（资金费高的做空）；
    xs_fsurp：同 Ensemble.funding_surprise 的打分 = −(近 1 天平均溢价指数 − 过去 7 天资金费的 4h 桶均值)"""
    from accounting import BARS_PER_DAY as D
    out = np.full((m.T, m.N), np.nan)
    cf = np.vstack([np.zeros((1, m.N)), np.nancumsum(m.funding, axis=0)])
    for t in np.flatnonzero(np.asarray(m.index.hour) == 0):
        if t < 14 * D:
            continue
        if name == 'xs_carry':
            R = [rank_pm1(-(cf[t + 1] - cf[t + 1 - d * D])) for d in (3, 7, 14)]
            out[t] = np.mean(R, axis=0)
        else:
            with np.errstate(all='ignore'):
                pred = np.nanmean(m.premium[t - D + 1:t + 1], axis=0)
            out[t] = -(pred - (cf[t + 1] - cf[t + 1 - 7 * D]) / (7 * D))
        out[t, ~np.isfinite(m.close[t])] = np.nan
    return out


def load(names, batches):
    """{批次: {信号: [T, N]}}，市场 K 线网格"""
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    sig = {}
    for b in batches:
        sig[b] = {}
        for n in names:
            if n in FUND:
                sig[b][n] = funding_scores(m, n)
            elif n in x.FACTORS:
                feat, sign = x.FACTORS[n]
                sig[b][n] = _grid(m, p, np.where(p.mask, sign * p.feature(feat), np.nan))
            else:
                sig[b][n] = _grid(m, p, nn_batch(n, p, b))
    return m, p, sig


# ------------------------------------------------------------------ 打分变换
def xs_z(a):
    """逐行横截面 z 分数（NaN 保持）"""
    mu = np.nanmean(a, axis=1, keepdims=True)
    sd = np.nanstd(a, axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (a - mu) / np.where(sd > 0, sd, np.nan)


def ema(a, rows, hl):
    """只在决策行 rows 上沿时间做指数平滑；某币打分缺失时下次从当期值重新开始"""
    if not hl:
        return a
    lam = 0.5 ** (1 / hl)
    out = np.full_like(a, np.nan)
    prev = np.full(a.shape[1], np.nan)
    for t in rows:
        cur = a[t]
        nxt = np.where(np.isfinite(prev), lam * prev + (1 - lam) * cur, cur)
        nxt = np.where(np.isfinite(cur), nxt, np.nan)
        out[t] = nxt
        prev = nxt
    return out


class Book:
    """每个决策点的可交易子集、协方差、1/波动、持有期收益、资金费、成本（与 FastBook 同口径），打分另给"""

    def __init__(self, m, span=(x.TRAIN[0], x.VAL[1])):
        ens = Ensemble(m, budget={})
        self.ens, self.index, self.N = ens, m.index, m.N
        self.bars = np.array(ens.decision_bars(*span))
        self.ts = m.index[self.bars]
        self.ctx, self.ar, self.fund, self.cost = [], [], [], []
        for t in self.bars:
            c = ens.context(t)
            self.ctx.append((c['E'], c['idx'], c['cov'], c['vol30']))
            self.ar.append(np.nan_to_num(ens.settle[t + H] / ens.close[t] - 1))
            self.fund.append(np.nansum(ens.funding[t + 1:t + H + 1], axis=0))
            self.cost.append(ens.cost_rate(t))
        # 决策行的历史行（含训练期之前），给打分平滑预热用
        self.all_rows = np.array(ens.decision_bars(None, x.VAL[1]))

    def sel(self, span):
        lo = int(self.index.searchsorted(pd.Timestamp(span[0]), side='right'))
        hi = int(self.index.searchsorted(pd.Timestamp(span[1]), side='right')) - H
        return np.flatnonzero((self.bars >= lo) & (self.bars < hi))


def unit(w, cov):
    return Ensemble.scale(w, cov, 0.1, max_gross=10.0)


def quantile_w(s, vol, frac):
    """与 Ensemble.xs_score 相同：前 frac 做多、后 frac 做空、1/波动"""
    ok = np.flatnonzero(np.isfinite(s))
    w = np.zeros(len(s))
    k = max(1, int(round(frac * len(ok))))
    if len(ok) < 2 * k:
        return w
    order = ok[np.argsort(s[ok], kind='stable')]
    w[order[:k]], w[order[-k:]] = -1.0, 1.0
    return w / vol


def rank_pm1(s):
    """有效值的横截面秩映射到 [-1, 1]，NaN 保持"""
    ok = np.isfinite(s)
    out = np.full(len(s), np.nan)
    n = ok.sum()
    if n >= 2:
        r = np.argsort(np.argsort(s[ok], kind='stable'), kind='stable')
        out[ok] = 2 * r / (n - 1) - 1
    return out


def targets(book, scores, weights, construct, frac):
    """每个决策点的单位波动目标权重（只在可交易子集 idx 上）"""
    out = []
    names = [n for n, w in weights.items() if w]
    for k, t in enumerate(book.bars):
        E, idx, cov, vol = book.ctx[k]
        if len(idx) < 2:
            out.append(np.zeros(len(idx)))
            continue
        if construct == 'sum':
            tot = sum(weights[n] * unit(unit(quantile_w(scores[n][t, idx], vol, frac), cov), cov) for n in names)
        else:
            R = np.array([rank_pm1(scores[n][t, idx]) for n in names])
            wv = np.array([weights[n] for n in names])[:, None]
            okn = np.isfinite(R)
            with np.errstate(invalid='ignore'):
                comp = np.where(okn.any(0), (np.nan_to_num(R) * wv).sum(0) / (okn * wv).sum(0), np.nan)
            if construct == 'composite':
                tot = quantile_w(comp, vol, frac)
            else:                                                   # linear
                c = rank_pm1(comp)
                tot = np.where(np.isfinite(c), c, 0.0) / vol
        out.append(unit(tot, cov) if np.any(tot) else tot)
    return out


def run(book, U, span, tv, smooth, band, max_net, vt=False, vt_lb=60, vt_clip=(0.5, 1.5)):
    sel = book.sel(span)
    N = book.N
    pos, prev_w = np.zeros(N), None
    nets, turns = np.empty(len(sel)), np.empty(len(sel))
    hist = []                                               # 单位杠杆下的毛收益（叠加用；只用已实现的）
    for j, k in enumerate(sel):
        E, idx, cov, _ = book.ctx[k]
        w = np.zeros(N)
        if len(idx) >= 2 and np.any(U[k]):
            w[idx] = Ensemble.scale(U[k], cov, tv, max_gross=config.MAX_LEVERAGE)
            if vt and len(hist) >= 20:
                rv = np.std(hist[-vt_lb:]) * np.sqrt(x.PPY)
                w *= np.clip(tv / max(rv, 1e-6), *vt_clip)
            w = x.cap_net(w, max_net)
        w = np.nan_to_num(w)
        w = w if prev_w is None else smooth * w + (1 - smooth) * prev_w
        if band > 0:
            w = np.where(np.abs(w - pos) < band, pos, w)
        w[~E] = 0.0
        prev_w = w
        # 叠加用的"未叠加、未平滑"组合在本期的收益（事前权重 × 实现收益），只在持有期结束后进入 hist
        if vt:
            raw = np.zeros(N)
            if len(idx) >= 2 and np.any(U[k]):
                raw[idx] = Ensemble.scale(U[k], cov, tv, max_gross=config.MAX_LEVERAGE)
            hist.append(float(raw @ book.ar[k]))
        nets[j], pos, turns[j], _ = hold(w, pos, book.ar[k], book.fund[k], book.cost[k])
    return pd.DataFrame({'timestamp': book.ts[sel], 'net': nets, 'turnover': turns})


# ------------------------------------------------------------------ 子命令
_S = {}


def setup(names, batches):
    if not _S:
        t0 = time.time()
        m, p, sig = load(names, batches)
        book = Book(m)
        _S.update(m=m, p=p, sig=sig, book=book)
        print(f"数据就绪 {time.time() - t0:.0f}s", flush=True)
    return _S


def scored(batch, names, hl):
    key = ('ema', batch, hl, tuple(names))
    if key not in _S:
        S = _S
        # 不平滑时直接用原始打分（与 Ensemble.xs_score 逐位一致；z 分数的舍入会改变并列打分的先后）
        _S[key] = {n: ema(xs_z(S['sig'][batch][n]), S['book'].all_rows, hl) if hl else S['sig'][batch][n]
                   for n in names}
    return _S[key]


def evaluate(cfg, batch):
    S = _S
    names = [n for n, w in cfg['weights'].items() if w]
    U = targets(S['book'], scored(batch, names, cfg['hl']), cfg['weights'], cfg['construct'], cfg['frac'])
    out = {}
    for pname, span in (('tr', x.TRAIN), ('va', x.VAL)):
        st = x.stats(run(S['book'], U, span, cfg['tv'], cfg['smooth'], cfg['band'], cfg['max_net'], cfg['vt']),
                     x.FOLDS if pname == 'tr' else None)
        out.update({f'{pname}_{k}': st[k] for k in ('annual', 'sharpe', 'mdd', 'turnover', 'vol')})
        if pname == 'tr':
            out['tr_pos'] = sum(st[f'f{i}'] > 0 for i in range(5))
    return out


def cmd_verify(a):
    S = setup(NN5 + FAC, ['0-4'])
    rec = {**{f'w_{k}': v for k, v in REC.items()}, 'w_lowvol': 0.0, **REC_KNOBS, 'tv': 0.11, 'rebal': 1}
    fb = x.get_book(seeds='0-4')
    cfg = dict(weights=REC, construct='sum', hl=0, frac=0.2, tv=0.11, vt=False, **{k: REC_KNOBS[k] for k in
                                                                                    ('smooth', 'band', 'max_net')})
    U = targets(S['book'], scored('0-4', list(REC), 0), REC, 'sum', 0.2)
    for span in (x.TRAIN, x.VAL):
        A = x.run_params(fb, rec, NN5 + FAC, span)
        B = run(S['book'], U, span, 0.11, 0.3, 0.005, 0.5)
        print(span, len(A), len(B), "最大逐期差异", float(np.abs(A.net.values - B.net.values).max()))
    print(evaluate(cfg, '0-4'))


def grid_cfgs():
    """预注册网格（2026-10-14，看结果之前）：权重两套 × 组合方式 3 × 打分平滑 4 × 仓位平滑 2 × 分位 2 × 叠加 2；
    目标波动先统一 7%（只比较配置质量，最后再定杠杆）"""
    W = {'rec': REC, 'nn5_ew': {n: 1.0 for n in NN5}, 'nn5+new7': {**{n: 1.0 for n in NN5}, **{n: 0.5 for n in NEW7}}}
    cfgs = []
    for (wn, w), con, hl, sm, fr, vt in product(W.items(), ('sum', 'composite', 'linear'), (0, 2, 4, 8), (0.3, 1.0),
                                                (0.2, 0.3), (False, True)):
        if con == 'linear' and fr != 0.2:
            continue                                                 # linear 不用分位
        cfgs.append(dict(wname=wn, weights=w, construct=con, hl=hl, smooth=sm, frac=fr, vt=vt, tv=0.07,
                         band=0.005, max_net=0.5))
    return cfgs


def _grid_job(cfg):
    setup(NN5 + FAC + NEW7 + (['rff'] + FUND if GRID == 'grid2' else []), ['0-4', '5-9'])
    res = {k: v for k, v in cfg.items() if k != 'weights'}
    for b in ('0-4', '5-9'):
        res.update({f'{b}_{k}': v for k, v in evaluate(cfg, b).items()})
    return res


GRID = 'grid'


def cmd_grid(a):
    global GRID
    GRID = a.cmd
    cfgs = grid_cfgs() if a.cmd == 'grid' else grid2_cfgs()
    print(len(cfgs), "个配置", flush=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(_grid_job, cfgs, chunksize=4), 1):
            rows.append(r)
            if k % 20 == 0:
                print(f"  {k}/{len(cfgs)}（{time.time() - t0:.0f}s）", flush=True)
                pd.DataFrame(rows).to_csv(OUT / f"{a.cmd}.csv", index=False)
    df = pd.DataFrame(rows)
    for m in ('annual', 'sharpe'):
        for pn in ('tr', 'va'):
            df[f'w_{pn}_{m}'] = df[[f'0-4_{pn}_{m}', f'5-9_{pn}_{m}']].min(axis=1)
    for pn in ('tr', 'va'):
        df[f'w_{pn}_mdd'] = df[[f'0-4_{pn}_mdd', f'5-9_{pn}_mdd']].min(axis=1)
        df[f'w_{pn}_turnover'] = df[[f'0-4_{pn}_turnover', f'5-9_{pn}_turnover']].max(axis=1)
    df.to_csv(OUT / f"{a.cmd}.csv", index=False)
    pd.set_option('display.width', 250)
    cols = ['wname', 'construct', 'hl', 'smooth', 'frac', 'vt', 'w_tr_sharpe', 'w_va_sharpe', 'w_tr_annual', 'w_va_annual',
            'w_tr_mdd', 'w_va_mdd', 'w_tr_turnover']
    print(df.sort_values('w_tr_sharpe', ascending=False)[cols].head(40).round(3).to_string(index=False))


def grid2_cfgs():
    """第二轮（2026-10-14，看完第一轮、在看本轮结果之前定）：组合方式只留 sum（composite 两批种子都不稳），不用叠加；
    打分平滑 {0, 4, 8} × 仓位平滑 {0.3, 1.0} × 分位 {0.2, 0.3}；
    信号集合 = 三套基础权重 × {不加, +随机特征岭回归, +资金费两因子, 两者都加}（新加的每个权重 0.5）"""
    base = {'rec': REC, 'nn5_ew': {n: 1.0 for n in NN5}, 'nn5+new7': {**{n: 1.0 for n in NN5}, **{n: 0.5 for n in NEW7}}}
    add = {'': {}, '+rff': {'rff': 0.5}, '+fund': {'xs_carry': 0.5, 'xs_fsurp': 0.5},
           '+rff+fund': {'rff': 0.5, 'xs_carry': 0.5, 'xs_fsurp': 0.5}}
    cfgs = []
    for (bn, bw), (an, aw), hl, sm, fr in product(base.items(), add.items(), (0, 4, 8), (0.3, 1.0), (0.2, 0.3)):
        cfgs.append(dict(wname=bn + an, weights={**bw, **aw}, construct='sum', hl=hl, smooth=sm, frac=fr, vt=False,
                         tv=0.07, band=0.005, max_net=0.5))
    return cfgs


CANDS = {
    '现有最终配置（PR #29）': REC,
    '最终配置 + 资金费两因子': {**REC, 'xs_carry': 0.5, 'xs_fsurp': 0.5},
    '最终配置 + 资金费两因子 + 随机特征岭回归': {**REC, 'rff': 0.5, 'xs_carry': 0.5, 'xs_fsurp': 0.5},
    '5 个神经网络等权 + 资金费两因子': {**{n: 1.0 for n in NN5}, 'xs_carry': 0.5, 'xs_fsurp': 0.5},
}
KNOBS = dict(construct='sum', hl=0, smooth=0.3, frac=0.2, vt=False, band=0.005, max_net=0.5)


def _lever_job(args):
    name, batches = args
    setup(NN5 + FAC + FUND + ['rff'], batches)
    w = CANDS[name]
    best, rows = None, []
    for tv in np.round(np.arange(0.05, 0.2001, 0.005), 3):
        cfg = dict(weights=w, tv=tv, **KNOBS)
        res = {b: evaluate(cfg, b) for b in batches}
        worst = min(min(r['tr_mdd'], r['va_mdd']) for r in res.values())
        rows.append((tv, worst))
        if worst >= -MDD_CAP:
            best = tv
        else:
            break
    return name, best, rows


def cmd_report(a):
    """定杠杆：各批种子训练期、验证期回撤都 ≤ MDD_CAP 的最高目标波动；然后报告各批与合并种子的成绩"""
    batches = a.batches.split(',')
    full = a.full
    with ProcessPoolExecutor(a.workers) as ex:
        lev = list(ex.map(_lever_job, [(n, batches) for n in CANDS]))
    setup(NN5 + FAC + FUND + ['rff'], batches + [full])
    out = []
    for name, tv, _ in lev:
        for tvv, tag in ((tv, '定杠杆'), (0.11, '@11%')):
            cfg = dict(weights=CANDS[name], tv=tvv, **KNOBS)
            for b in batches + [full]:
                r = evaluate(cfg, b)
                out.append({'case': name, 'lever': tag, 'tv': tvv, 'seeds': b, **r})
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"report_{full}.csv", index=False)
    pd.set_option('display.width', 250)
    cols = ['case', 'lever', 'tv', 'seeds', 'tr_annual', 'tr_sharpe', 'tr_mdd', 'tr_turnover', 'va_annual', 'va_sharpe',
            'va_mdd', 'va_turnover']
    print(df[cols].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'grid', 'grid2', 'report'])
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--batches', default='0-4,5-9')
    ap.add_argument('--full', default='0-9')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'verify': cmd_verify, 'grid': cmd_grid, 'grid2': cmd_grid, 'report': cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
