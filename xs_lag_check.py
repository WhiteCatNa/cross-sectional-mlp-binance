"""每日文件类特征滞后 2 天（实盘口径）重训的 5 个神经网络（种子 0~4）与原口径对比，PR #31 的信号组合

    python xs_moo_seeds.py stec_tft tft listnet_h7 attn_listnet_h1 sharpe_net_h1 --seeds 0-4 --lag 2
    python xs_lag_check.py
"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import xs_more as xr, xs_max as xm, xs_moo as x
from universe import DynamicMarket
from download import SYMBOLS
import config_rl as config
S = xr.load_more(['0-4'])
m, p = S['m'], S['p']
lag = dict(S['sig']['0-4'])
for n in xm.NN5:
    a = pd.read_csv(xm.SEEDS_DIR / f"scores_{n}_s0-4_lag2.csv.gz", index_col=0, parse_dates=True) \
        .reindex(index=p.timestamps, columns=p.symbols).values
    lag[n] = xm._grid(m, p, a)
m2 = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True, extras_lag_days=2)
assert list(m2.symbols) == list(m.symbols) and len(m2.index) == len(m.index)
lag['xs_fsurp'] = xm.funding_scores(m2, 'xs_fsurp')
S['sig']['0-4L'] = lag
rows = []
cases = [('PR #31 信号', xr.BASE), ('只用 5 个神经网络', {n: 1.0 for n in xm.NN5})] + [(f'单独 {n}', {n: 1.0}) for n in xm.NN5]
for name, w in cases:
    for tv in (0.07, 0.05):
        if tv == 0.05 and not name.startswith('PR'):
            continue
        cfg = dict(weights=w, neutral=None, tv=tv, **xm.KNOBS)
        for b, lab in (('0-4', '原口径'), ('0-4L', '滞后 2 天')):
            r = xr.evaluate(cfg, b)
            rows.append({'case': name, 'tv': tv, 'data': lab, **{k: r[k] for k in
                         ('tr_annual', 'tr_sharpe', 'tr_mdd', 'va_annual', 'va_sharpe', 'va_mdd')}})
df = pd.DataFrame(rows)
df.to_csv('results/xs_max/lag2_check.csv', index=False)
pd.set_option('display.width', 200)
print(df.round(3).to_string(index=False))
