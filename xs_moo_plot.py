"""最终配置（第二轮推荐点 @11%）与对照（神经网络等权 @7%）的净值与回撤图：训练期、验证期、测试期，10 种子，含成本与资金费

    python xs_moo_plot.py [输出路径]
训练期、验证期用 xs_moo2 的 10 种子打分回测；测试期取 xs_moo_holdout 的一次性评估结果（不重跑）。三段各自空仓起步，净值首尾相接。
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import xs_moo as x
import xs_moo2 as m2
from accounting import performance

plt.rcParams['font.family'] = ['WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
COL = {'final': '#2a78d6', 'ew': '#eb6834'}


def series():
    rec = json.loads((x.OUT / "round2" / "recommended.json").read_text())
    ew = {**{f'w_{s}': 1.0 for s in m2.NN5}, **m2.BASE, 'tv': 0.07}
    book = m2.books()['10']
    out = {}
    for key, p, f in (('final', rec, 'round2'), ('ew', ew, 'default')):
        segs = [x.run_params(book, p, m2.POOL, x.TRAIN), x.run_params(book, p, m2.POOL, x.VAL),
                pd.read_csv(x.OUT / "holdout" / f"returns_{f}.csv", parse_dates=['timestamp'])]
        out[key] = segs
    return out


def main(path):
    S = series()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]},
                                 facecolor=SURF)
    names = {'final': '最终配置：第二轮推荐点 @11%', 'ew': '对照：神经网络等权 @7%'}
    for key in ('ew', 'final'):
        ts = pd.concat([pd.Series(pd.to_datetime(d['timestamp']).values) for d in S[key]], ignore_index=True)
        r = np.concatenate([d['net'].values for d in S[key]])
        eq = np.cumprod(1 + r)
        dd = eq / np.maximum.accumulate(eq) - 1
        lw = 2 if key == 'final' else 1.5
        a1.plot(ts, eq, color=COL[key], lw=lw, label=names[key])
        a2.plot(ts, dd * 100, color=COL[key], lw=lw)
        a1.annotate(f"{eq[-1]:.2f}", (ts.iloc[-1], eq[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=10)
    bounds = [S['final'][k]['timestamp'].iloc[0] for k in range(3)] + [S['final'][2]['timestamp'].iloc[-1]]
    labels = ['训练期', '验证期', '测试期（只跑一次）']
    for k in range(3):
        st = performance(S['final'][k]['net'].values, 365)
        to = S['final'][k]['turnover'].mean()
        for ax in (a1, a2):
            if k:
                ax.axvline(pd.Timestamp(bounds[k]), color=INK2, lw=0.8, ls='--')
            if k == 2:
                ax.axvspan(pd.Timestamp(bounds[2]), pd.Timestamp(bounds[3]), color='#2a78d6', alpha=0.06, lw=0)
        mid = pd.Timestamp(bounds[k]) + (pd.Timestamp(bounds[k + 1]) - pd.Timestamp(bounds[k])) / 2
        a1.text(mid, 0.98, f"{labels[k]}\n年化 {st['annual_return']:.1%}  夏普 {st['sharpe_ratio']:.2f}\n"
                f"最大回撤 {st['max_drawdown']:.1%}  日均换手 {to:.1%}",
                transform=a1.get_xaxis_transform(), ha='center', va='top', fontsize=10, color=INK,
                bbox=dict(boxstyle='round,pad=0.4', fc=SURF, ec=GRID))
    for ax in (a1, a2):
        ax.set_facecolor(SURF)
        ax.grid(axis='y', color=GRID, lw=0.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2)
    a1.set_ylabel('净值（起点 1）', color=INK2)
    a2.set_ylabel('回撤 %', color=INK2)
    a2.axhline(-10, color='#e34948', lw=1, ls=':')
    a2.text(a2.get_xlim()[0], -10, ' 回撤上限 -10%', va='bottom', fontsize=9, color=INK2)
    a1.set_ylim(top=a1.get_ylim()[1] * 1.12)
    a1.legend(loc='upper left', bbox_to_anchor=(0, 0.80), frameon=False, labelcolor=INK)
    a1.set_title('横截面 + 神经网络组合：净值与回撤（10 种子，含手续费、滑点与资金费；框内为最终配置的分段数字）',
                 color=INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(x.OUT / "equity_final.png"))
