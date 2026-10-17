"""5 个神经网络等权组合的回测（成品 nn_ew_live.py 上线前的最后核对）

    python nn_ew_backtest.py            # 写 results/nn_ew/backtest.csv、returns_*.csv
    python nn_ew_backtest.py plot       # 成品配置的净值回撤图 results/nn_ew/equity.png
    python nn_ew_backtest.py tft        # TFT 权重 1 / 1.5 / 2 / 3 倍、目标波动 5%，写 results/nn_ew/tft_sweep.csv

5 个神经网络 = xs_moo_holdout.MODELS：STEC-TFT、TFT、ListNet(h7)、注意力 ListNet(h1)、净夏普网络(h1)。
组合方式与 Ensemble 生产回测完全相同（每个模型各做一个多空组合、缩放到单位波动后按权重相加，再缩放到目标波动），
净值扣分档成本与资金费。三段：训练期 2022-01~2024-06、验证期 2024-07~2025-08、测试期 2025-09~数据末尾
（测试期已在 2026-10-13 用过一次，这里只作参考，不再据此选配置）。

两种数据口径：
- 当天口径：研究时的打分（溢价指数、持仓量等每日文件数据当天可得），训练/验证期 10 个种子，测试期 10 个种子；
- 实盘口径：这些数据滞后 2 天再训练（实盘真能拿到的），训练/验证期种子 0~4（项目审查时训练的），
  测试期 10 个种子（nn_ew_holdout_lag.py 训练；没训完时跳过测试期）。和它对比的是同样种子 0~4 的当天口径。
"""
import sys

import numpy as np
import pandas as pd

import config_rl as config
import xs_max as xm
import xs_moo_holdout as H
from ensemble_strategy import Ensemble, metrics

OUT = config.RESULTS_DIR / "nn_ew"
MODELS = H.MODELS
PERIODS = {'train': ("2022-01-01", config.TRAIN_END), 'val': (config.TRAIN_END, config.VAL_END),
           'test': (config.VAL_END, None)}
KNOBS = {'默认旋钮': dict(frac=0.3, smooth=0.5, band=0.005, max_net=0.5),          # 预承诺的"神经网络等权"（xs_moo_holdout）
         'xs_max 旋钮': dict(frac=0.2, smooth=0.3, band=0.005, max_net=0.5)}       # xs_max 训练期网格选出的
WEIGHTS = {'等权': {n: 1.0 for n in MODELS}, 'TFT 双倍': {**{n: 1.0 for n in MODELS}, 'tft': 2.0}}


def read_scores(path, p):
    return pd.read_csv(path, index_col=0, parse_dates=True).reindex(index=p.timestamps, columns=p.symbols).values


def score_sets(m, p):
    """{口径: {模型: [T, N]}}：VAL_END 之前用研究打分，之后用测试期打分"""
    after = np.asarray(p.timestamps > pd.Timestamp(config.VAL_END))
    hold = config.RESULTS_DIR / "xs_moo" / "holdout"
    hold_lag = config.RESULTS_DIR / "xs_moo" / "holdout_lag2"
    out = {}
    for tag, research, test_dir in (
            ('当天口径 10 种子', lambda n: xm.nn_batch(n, p, '0-9'), hold),
            ('当天口径 种子 0~4', lambda n: xm.nn_batch(n, p, '0-4'), None),
            ('实盘口径 种子 0~4', lambda n: read_scores(xm.SEEDS_DIR / f"scores_{n}_s0-4_lag2.csv.gz", p),
             hold_lag if all((hold_lag / f"scores_{n}.csv.gz").exists() for n in MODELS) else None)):
        sig = {}
        for n in MODELS:
            a = research(n)
            a[after] = read_scores(test_dir / f"scores_{n}.csv.gz", p)[after] if test_dir else np.nan
            sig[n] = xm._grid(m, p, a)
        out[tag] = (sig, test_dir is not None)
    return out


def backtest(m, sig, weights, knobs, tv, span):
    ens = Ensemble(m, target_vol=tv, smooth=knobs['smooth'], band=knobs['band'], max_net=knobs['max_net'],
                   budget=weights, signals={n: sig[n] for n in weights})
    for n in weights:
        ens.families[n] = [ens.xs_score(sig[n], frac=knobs['frac'])]
    return ens.run(span)


def main():
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    OUT.mkdir(parents=True, exist_ok=True)
    m = DynamicMarket(SYMBOLS, extras=True)
    p = build_panel(m)
    rows = []
    for data, (sig, has_test) in score_sets(m, p).items():
        for wname, w in WEIGHTS.items():
            for kname, k in KNOBS.items():
                for tv in (0.05, 0.07):
                    for per, span in PERIODS.items():
                        if per == 'test' and not has_test:
                            continue
                        df = backtest(m, sig, w, k, tv, span)
                        tag = f"{data}_{wname}_{kname}_tv{tv:g}_{per}".replace(' ', '')
                        df.to_csv(OUT / f"returns_{tag}.csv", index=False)
                        mt = metrics(df)
                        rows.append({'data': data, 'weights': wname, 'knobs': kname, 'tv': tv, 'period': per,
                                     'start': str(df.timestamp.iloc[0])[:10], 'end': str(df.timestamp.iloc[-1])[:10],
                                     'annual': mt['annual_return'], 'sharpe': mt['sharpe_ratio'],
                                     'mdd': mt['max_drawdown'], 'turnover': mt['avg_turnover'],
                                     'vol': mt['volatility'], 'gross': mt['avg_gross']})
                        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "backtest.csv", index=False)
    pd.set_option('display.width', 250)
    print(res.round(3).to_string(index=False))


def tft_sweep():
    """用户要求 TFT 加重（2026-10-17）：其余 4 个模型权重 1，TFT 1 / 1.5 / 2 / 3，目标波动 5%"""
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, extras=True)
    p = build_panel(m)
    rows = []
    for data, (sig, has_test) in score_sets(m, p).items():
        if data == '当天口径 种子 0~4':
            continue
        for wt in (1, 1.5, 2, 3):
            w = {**{n: 1.0 for n in MODELS}, 'tft': wt}
            for kname, k in KNOBS.items():
                for per, span in PERIODS.items():
                    if per == 'test' and not has_test:
                        continue
                    df = backtest(m, sig, w, k, 0.05, span)
                    if kname == 'xs_max 旋钮':
                        df.to_csv(OUT / f"returns_{data}_TFT{wt:g}倍_{kname}_tv0.05_{per}.csv".replace(' ', ''),
                                  index=False)
                    mt = metrics(df)
                    rows.append({'data': data, 'tft': wt, 'knobs': kname, 'period': per,
                                 'annual': mt['annual_return'], 'sharpe': mt['sharpe_ratio'],
                                 'mdd': mt['max_drawdown'], 'turnover': mt['avg_turnover']})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tft_sweep.csv", index=False)
    print(res.round(3).to_string(index=False))


def _stitched(wtag):
    """实盘口径（训练/验证期种子 0~4、测试期 10 种子）拼三段；测试期实盘口径没训完时用当天口径 10 种子代替"""
    parts, test_src = [], None
    for per in PERIODS:
        f = OUT / f"returns_实盘口径种子0~4_{wtag}_xs_max旋钮_tv0.05_{per}.csv"
        if not f.exists() and per == 'test':
            f, test_src = OUT / f"returns_当天口径10种子_{wtag}_xs_max旋钮_tv0.05_{per}.csv", '当天口径'
        parts.append(pd.read_csv(f, parse_dates=['timestamp']))
    return pd.concat(parts, ignore_index=True), test_src


def plot(out=None):
    """成品配置（TFT 2 倍）与纯等权，xs_max 旋钮、目标波动 5%，三段拼接的净值与回撤"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]})
    note = None
    for wtag, lab, color in (('TFT2倍', 'TFT 2 倍（成品默认）', '#2a78d6'), ('等权', '纯等权', '#eb6834')):
        df, src = _stitched(wtag)
        note = note or src
        eq = np.cumprod(1 + df['net'].values)
        dd = eq / np.maximum.accumulate(eq) - 1
        ax[0].plot(df['timestamp'], eq, color=color, lw=2, label=lab)
        ax[1].plot(df['timestamp'], dd * 100, color=color, lw=1.5)
        ax[0].annotate(f"{eq[-1]:.2f}", (df['timestamp'].iloc[-1], eq[-1]), xytext=(4, 0),
                       textcoords='offset points', color='#52514e', fontsize=9, va='center')
    for a in ax:
        a.axvspan(pd.Timestamp(config.TRAIN_END), pd.Timestamp(config.VAL_END), color='#f0efec', zorder=0)
        a.axvline(pd.Timestamp(config.VAL_END), color='#9a9993', lw=0.8, ls=':')
        a.grid(axis='y', color='#e6e5e0', lw=0.6)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    ax[1].axhline(-8, color='#d03b3b', lw=0.8, ls='--')
    ax[1].text(ax[1].get_xlim()[0], -8, ' 熔断线 -8%', color='#52514e', fontsize=8, va='bottom')
    top = ax[0].get_ylim()[1]
    test_lab = '测试期' + ('（当天口径）' if note else '')
    for x, t in ((pd.Timestamp('2022-01-01'), '训练期'), (pd.Timestamp(config.TRAIN_END), '验证期'),
                 (pd.Timestamp(config.VAL_END), test_lab)):
        ax[0].text(x, top, ' ' + t, color='#52514e', fontsize=9, va='top')
    ax[0].set_ylabel('净值（扣成本和资金费）')
    ax[1].set_ylabel('回撤 %')
    ax[0].set_title('5 个神经网络，目标波动 5%，实盘口径（溢价、持仓量数据滞后 2 天）')
    ax[0].legend(frameon=False, loc='upper left', bbox_to_anchor=(0, 0.93))
    fig.tight_layout()
    out = out or OUT / "equity.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    {'plot': plot, 'tft': tft_sweep}.get(sys.argv[1] if len(sys.argv) > 1 else '', main)()
