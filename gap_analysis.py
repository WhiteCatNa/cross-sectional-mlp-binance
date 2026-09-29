"""差距诊断：离"年化 >= 100%、夏普 >= 3、最大回撤 < 5%"还差在哪里

只用训练/验证集做分解（测试集只读取已公布配置的收益序列，不做任何选择）：
1. 目标可行性：三项目标同时成立需要的真实夏普（蒙特卡洛），以及当前收益序列按杠杆缩放后的收益/回撤边界
2. 信号强度：组合权重与下一持有期收益的横截面相关（IC）、IC 信息比，按主动管理基本定律 IR ≈ IC·√(宽度) 推算上限
3. 成本：扣成本前后夏普
4. 子策略：三个策略族单独运行的夏普与相关性
5. PnL 来源：净敞口 × 市场收益（方向性）vs 横截面（相对强弱）
结果写入 results/gap/。
"""
import multiprocessing as mp

import numpy as np
import pandas as pd

import config_rl as config
from download import SYMBOLS
from ensemble_strategy import Ensemble, metrics, H, SPLITS
from universe import DynamicMarket

OUT = config.RESULTS_DIR / "gap"
DEFAULT = dict(target_vol=0.20, smooth=0.5, cost='tiered', min_dqv=50e6, band=0.005, max_gross=None, max_net=0.5)
PPY = 365 * 6 / H
MARKET = None


class Recorder(Ensemble):
    """在回测中额外记录每个决策点的权重与持有期收益"""

    def __init__(self, *a, zero_cost=False, only=None, **kw):
        super().__init__(*a, **kw)
        self.zero_cost = zero_cost
        if only is not None:
            self.families = {only: self.families[only]}

    def cost_rate(self, t):
        return np.zeros(self.N) if self.zero_cost else super().cost_rate(t)


def decompose(ens: Recorder, split: str) -> dict:
    """重放一遍得到执行后的权重 w_t，再计算 IC 与方向/横截面 PnL 分解"""
    df = ens.run(split)
    start, end = SPLITS[split]
    lo = max(0 if start is None else int(ens.index.searchsorted(pd.Timestamp(start), side='right')), config.LOOKBACK_BARS)
    hi = (ens.T if end is None else int(ens.index.searchsorted(pd.Timestamp(end), side='right'))) - H
    pos, prev_w, ics, dir_pnl, xs_pnl, breadth, nets = np.zeros(ens.N), None, [], [], [], [], []
    for t in range(lo, hi, H):
        target, E = ens.target_weights(t)
        target = np.nan_to_num(target)
        w = target if prev_w is None else ens.smooth * target + (1 - ens.smooth) * prev_w
        if ens.band > 0:
            w = np.where(np.abs(w - pos) < ens.band, pos, w)
        w[~E] = 0.0
        prev_w = w
        ar = np.nan_to_num(ens.settle[t + H] / ens.close[t] - 1)
        sel = E & (np.abs(w) > 1e-6)
        if sel.sum() >= 5:
            ics.append(np.corrcoef(w[sel], ar[sel])[0, 1])
            breadth.append(sel.sum())
            mkt = ar[sel].mean()
            dir_pnl.append(w[sel].sum() * mkt)                     # 净敞口 × 市场（持仓币等权）收益
            xs_pnl.append(w[sel] @ (ar[sel] - mkt))                # 相对强弱部分
        fund = ens.funding[t + 1:t + H + 1].sum(axis=0)
        net = float(w @ ar - w @ fund - np.abs(w - pos) @ ens.cost_rate(t))
        nets.append(net)
        pos = w * (1 + ar) / max(1 + net, 1e-6)
    ics = np.array(ics)
    return {
        'df': df, 'replay_err': float(np.max(np.abs(np.array(nets) - df['net'].values))),
        'ic_mean': np.nanmean(ics), 'ic_std': np.nanstd(ics),
        'ic_ir_ann': np.nanmean(ics) / np.nanstd(ics) * np.sqrt(PPY), 'breadth': float(np.mean(breadth)),
        'dir_share': np.sum(dir_pnl) / (np.sum(dir_pnl) + np.sum(xs_pnl)),
        'dir_sharpe': np.mean(dir_pnl) / np.std(dir_pnl) * np.sqrt(PPY),
        'xs_sharpe': np.mean(xs_pnl) / np.std(xs_pnl) * np.sqrt(PPY),
    }


def job(spec):
    name, kw = spec
    ens = Recorder(MARKET, **DEFAULT, **kw)
    out = {'name': name}
    for split in ('train', 'val'):
        if name == 'default':
            d = decompose(ens, split)
            df = d.pop('df')
            out.update({f'{split}_{k}': v for k, v in d.items()})
        else:
            df = ens.run(split)
        m = metrics(df)
        out.update({f'{split}_sharpe': m['sharpe_ratio'], f'{split}_ann': m['annual_return'],
                    f'{split}_mdd': m['max_drawdown'], f'{split}_cost': m['cost_per_year'],
                    f'{split}_returns': df['net'].values})
    return out


def leverage_frontier(r: np.ndarray, ks=(0.25, 0.5, 1, 1.5, 2, 3, 4, 5)) -> pd.DataFrame:
    rows = []
    for k in ks:
        x = k * r
        eq = np.cumprod(1 + x)
        e = np.concatenate([[1.0], eq])
        ann = eq[-1] ** (PPY / len(x)) - 1 if eq[-1] > 0 else -1.0
        rows.append({'leverage_x': k, 'ann': ann, 'mdd': (e / np.maximum.accumulate(e) - 1).min(),
                     'meets_both': ann >= 1.0 and (e / np.maximum.accumulate(e) - 1).min() > -0.05})
    return pd.DataFrame(rows)


def required_sharpe(n=20000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for S in (2, 3, 4, 5, 6, 8):
        g = np.log(2.0)
        sig = S - np.sqrt(S ** 2 - 2 * g)
        r = rng.normal(S * sig / 365, sig / np.sqrt(365), size=(n, 365))
        e = np.concatenate([np.ones((n, 1)), np.cumprod(1 + r, axis=1)], axis=1)
        mdd = (e / np.maximum.accumulate(e, axis=1) - 1).min(axis=1)
        hit = (e[:, -1] >= 2) & (r.mean(1) / r.std(1) * np.sqrt(365) >= 3) & (mdd > -0.05)
        rows.append({'true_sharpe': S, 'vol_needed': sig, 'median_mdd': np.median(mdd), 'p_all_three': hit.mean()})
    return pd.DataFrame(rows)


def main():
    global MARKET
    MARKET = DynamicMarket(SYMBOLS)
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [('default', {}), ('zero_cost', {'zero_cost': True}),
             ('only_trend', {'only': 'trend'}), ('only_xsmom', {'only': 'xsmom'}), ('only_carry', {'only': 'carry'})]
    with mp.get_context('fork').Pool(len(specs)) as pool:
        res = {r['name']: r for r in pool.map(job, specs)}

    d, z = res['default'], res['zero_cost']
    print("=== 1. 目标可行性 ===")
    req = required_sharpe(); req.to_csv(OUT / 'required_sharpe.csv', index=False)
    print(req.round(3).to_string(index=False))
    test = pd.read_csv(config.RESULTS_DIR / 'ensemble' /
                       'dyn60_tiered_liq50m_band0.005_g3_n0.5' / 'returns_test.csv')['net'].values
    for split, r in (('val', d['val_returns']), ('test', test)):
        fr = leverage_frontier(r); fr.to_csv(OUT / f'leverage_frontier_{split}.csv', index=False)
        print(f"\n当前组合按杠杆缩放（{split}）:"); print(fr.round(3).to_string(index=False))

    print(f"\n回放自检：回放净收益与回测最大偏差 train {d['train_replay_err']:.2e}  val {d['val_replay_err']:.2e}")
    print("\n=== 2. 信号强度（默认组合）===")
    for s in ('train', 'val'):
        ic, br = d[f'{s}_ic_mean'], d[f'{s}_breadth']
        print(f"  {s}: IC 均值 {ic:.4f}  IC 标准差 {d[f'{s}_ic_std']:.3f}  年化 IC 信息比 {d[f'{s}_ic_ir_ann']:.2f}  "
              f"平均持仓币数 {br:.1f}  实际夏普 {d[f'{s}_sharpe']:.2f}")
    br = np.mean([d['train_breadth'], d['val_breadth']])
    for target in (3, 5):
        print(f"  基本定律：宽度 {br:.0f} 币 × 每年 {PPY:.0f} 期，要达到 IR {target} 需要 IC ≈ {target / np.sqrt(br * PPY):.4f}")

    print("\n=== 3. 成本 ===")
    for s in ('train', 'val'):
        print(f"  {s}: 扣成本前夏普 {z[f'{s}_sharpe']:.2f} -> 扣成本后 {d[f'{s}_sharpe']:.2f}（年成本 {d[f'{s}_cost']:.1%}）")

    print("\n=== 4. 子策略 ===")
    for name in ('only_trend', 'only_xsmom', 'only_carry'):
        r_ = res[name]
        print(f"  {name:11s}: train 夏普 {r_['train_sharpe']:5.2f}  val 夏普 {r_['val_sharpe']:5.2f}")
    for s in ('train', 'val'):
        c = pd.DataFrame({n: res[n][f'{s}_returns'] for n in ('only_trend', 'only_xsmom', 'only_carry')}).corr()
        print(f"  {s} 子策略相关系数:\n" + c.round(2).to_string())

    print("\n=== 5. PnL 来源（默认组合）===")
    for s in ('train', 'val'):
        print(f"  {s}: 方向性占比 {d[f'{s}_dir_share']:.0%}  方向性夏普 {d[f'{s}_dir_sharpe']:.2f}  横截面夏普 {d[f'{s}_xs_sharpe']:.2f}")

    summary = {k: v for k, v in {**{f'default_{k}': v for k, v in d.items()},
                                  **{f'zero_cost_{k}': v for k, v in z.items()}}.items() if np.isscalar(v)}
    pd.Series(summary).to_csv(OUT / 'summary.csv')


if __name__ == "__main__":
    main()
