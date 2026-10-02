"""STEC+TFT 按打分选前 k 个币：收益、回撤、夏普随 k 的变化（描述性研究，不做采用决策）

打分来自 results/xs_seq2seq/scores_stec_tft.csv.gz（预注册走步研究的样本外打分，2022-01 ~ 2025-08）。
行情截断在 VAL_END，不载入测试集，只评估训练期样本外与验证期。权重沿用部署口径 1/vol30，其余为 Ensemble 的生产默认。
五种方案：
- ls45     多空：前 k 多 / 后 k 空，目标波动 4.5%，含 0.5% 不调仓区间（生产配置；k = 前 30% 时与现行部署逐位相同）
- ls45nb   同上但关闭不调仓区间：只看信号本身，不含"少交易省成本"的效果
- lo45     只做多前 k，目标波动 4.5%，含不调仓区间。注意：总仓位只有约 0.05~0.1 倍，单币权重常低于 0.5% 的区间，
           从空仓起步时建仓被区间挡住（"全部"一档前 70 周几乎空仓），数字主要反映区间的副作用，不作结论依据
- lo45nb   只做多前 k，目标波动 4.5%，关闭不调仓区间（与"全部可交易币"比较时用这一档）
- lofull   只做多前 k，满仓 1 倍、不做波动缩放（"直接买前几名"的真实收益与回撤）
另外按打分每天把币分成 5 组，统计各组次日横截面超额收益（年化、组内等权、未扣成本），检验打分是否单调。

运行：python stec_topk.py   结果在 results/stec_topk/
"""
import warnings

import numpy as np
import pandas as pd

import config_rl as config
import xs_sharpe_study
from ensemble_strategy import Ensemble, metrics
from xs_features import build_panel
from xs_nn_study import PERIODS, to_signal

OUT = config.RESULTS_DIR / "stec_topk"
SCORES = config.RESULTS_DIR / "xs_seq2seq" / "scores_stec_tft.csv.gz"
KS = [1, 2, 3, 5, 8, 10, 'p30']
REGIMES = {
    'ls45': dict(mode='ls', kw=dict(target_vol=0.045)),
    'ls45nb': dict(mode='ls', kw=dict(target_vol=0.045, band=0.0)),
    'lo45': dict(mode='long', kw=dict(target_vol=0.045, max_net=None)),
    'lo45nb': dict(mode='long', kw=dict(target_vol=0.045, max_net=None, band=0.0)),
    'lofull': dict(mode='long', kw=dict(target_vol=10.0, max_gross=1.0, max_net=None)),
}


class TopK(Ensemble):
    """只覆写外部打分的建仓规则：前 k（或前 30%、或全部）做多，多空时后 k 做空；1/vol30 加权。
    k='p30' 且 mode='ls' 时与 Ensemble.xs_score（现行部署）完全相同"""

    def __init__(self, market, k, mode, **kw):
        if mode not in ('ls', 'long'):
            raise ValueError(f"mode 只能是 'ls' 或 'long'，收到 {mode!r}")
        self.k, self.mode = k, mode
        super().__init__(market, **kw)

    def xs_score(self, scores, frac=0.3):
        def fn(t, c):
            s = scores[t, c['idx']]
            ok = np.flatnonzero(np.isfinite(s))
            w = np.zeros(len(c['idx']))
            n = len(ok)
            k = max(1, int(round(frac * n))) if self.k == 'p30' else (n if self.k == 'all' else int(self.k))
            k = min(k, n // 2) if self.mode == 'ls' else min(k, n)
            if k < 1 or (self.mode == 'ls' and n < 2 * k):
                return w
            order = ok[np.argsort(s[ok], kind='stable')]
            w[order[-k:]] = 1.0
            if self.mode == 'ls':
                w[order[:k]] = -1.0
            return w / c['vol30']
        return fn


def evaluate(m, signal, k, regime):
    r = REGIMES[regime]
    per, nets = {}, []
    for period, span in PERIODS.items():
        df = TopK(m, k, r['mode'], budget={'xs': 1}, signals={'xs': signal}, **r['kw']).run(span)
        x = metrics(df)
        per[period] = {'annual_return': x['annual_return'], 'sharpe_ratio': x['sharpe_ratio'],
                       'max_drawdown': x['max_drawdown'], 'avg_turnover': x['avg_turnover'],
                       'cost_per_year': x['cost_per_year'], 'avg_gross': x['avg_gross']}
        nets.append(df[['timestamp', 'net']])
    return per, pd.concat(nets, ignore_index=True)


def buckets(p, score, n_b=5) -> pd.DataFrame:
    """每天把（面板 mask 内、打分与次日收益有限的）币按打分从低到高分 n_b 组，统计各组次日横截面超额收益"""
    rows = []
    for period, (lo, hi) in PERIODS.items():
        sel = np.flatnonzero((p.timestamps >= pd.Timestamp(lo)) & (p.timestamps < pd.Timestamp(hi)))
        daily = []
        for b in sel:
            ok = np.flatnonzero(p.mask[b] & np.isfinite(score[b]) & np.isfinite(p.fwd[1][b]))
            if len(ok) < 2 * n_b:
                continue
            r = p.fwd[1][b, ok] - p.fwd[1][b, ok].mean()
            order = np.argsort(score[b, ok], kind='stable')
            daily.append([r[g].mean() for g in np.array_split(order, n_b)])
        a = np.array(daily)
        for g in range(n_b):
            rows.append({'period': period, 'group': g + 1, 'annual_excess': a[:, g].mean() * 365,
                         'median_daily': float(np.median(a[:, g])), 'days': len(a)})
    return pd.DataFrame(rows)


def main():
    m = xs_sharpe_study.load_market()                                 # 行情截断在 VAL_END
    p = build_panel(m)
    stec = pd.read_csv(SCORES, index_col=0, parse_dates=True).reindex(index=p.timestamps, columns=p.symbols).values.astype(float)
    signal = to_signal(m, p, stec)

    ref = Ensemble(m, target_vol=0.045, budget={'xs': 1}, signals={'xs': signal}).run('val')['net'].values
    mine = TopK(m, 'p30', 'ls', target_vol=0.045, budget={'xs': 1}, signals={'xs': signal}).run('val')['net'].values
    diff = float(np.max(np.abs(ref - mine)))
    print(f"复现检查（前 30% 多空 vs 现行部署）：最大逐日差 {diff:.2e}")
    assert diff == 0.0, "TopK('p30', 'ls') 与 Ensemble.xs_score 不一致"

    rows, curves = [], {}
    for regime, r in REGIMES.items():
        for k in KS + (['all'] if r['mode'] == 'long' else []):
            per, net = evaluate(m, signal, k, regime)
            rows += [{'regime': regime, 'k': str(k), 'period': period, **x} for period, x in per.items()]
            curves[f"{regime}_{k}"] = net.set_index('timestamp')['net']
            print(f"{regime:7s} k={str(k):4s} | 训练期样本外 年化 {per['train_oos']['annual_return']:7.1%} "
                  f"夏普 {per['train_oos']['sharpe_ratio']:5.2f} 回撤 {per['train_oos']['max_drawdown']:7.1%} | "
                  f"验证期 年化 {per['val']['annual_return']:7.1%} 夏普 {per['val']['sharpe_ratio']:5.2f} "
                  f"回撤 {per['val']['max_drawdown']:7.1%}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        bk = buckets(p, stec)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    bk.to_csv(OUT / "buckets.csv", index=False)
    idx = curves['ls45_p30'].index
    eq = pd.DataFrame({k: np.cumprod(1 + v.reindex(idx).fillna(0.0).values) - 1 for k, v in curves.items()}, index=idx)
    eq.index.name = 'timestamp'
    eq.round(6).to_csv(OUT / "curves.csv")
    print("\n按打分分 5 组（从低到高）的年化横截面超额收益：")
    for period, g in bk.groupby('period', sort=False):
        print(f"  {period}: " + "  ".join(f"{x:+.1%}" for x in g['annual_excess']) + f"（{g['days'].iloc[0]} 天）")
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
