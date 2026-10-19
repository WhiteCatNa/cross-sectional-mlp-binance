"""12 个信号等权（5 个现有神经网络 + 7 个新模型）的分种子复核：种子 0~4、5~9、10 种子集成各跑一遍

    python xs_new_check.py      # 输出 results/xs_new/check.csv
"""
import numpy as np
import pandas as pd

import config_rl as config
import xs_models
import xs_moo
from xs_moo import FOLDS, TRAIN, VAL, FastBook, stats
from xs_new_study import BASE_NN, OUT, seed_score
from xs_dyn import NEW

PROD = dict(smooth=0.5, band=0.005, max_net=0.5)


def main():
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    pos = m.index.get_indexer(p.timestamps)
    rows = []
    for seeds, rng in (('0-4', range(5)), ('5-9', range(5, 10)), ('10', range(10))):
        sig = xs_moo.load_signals(m, p, names=set(BASE_NN), seeds=seeds)
        for n in NEW:
            a = np.full((m.T, m.N), np.nan)
            a[pos] = xs_models.ensemble_scores([seed_score(n, s, p) for s in rng])
            sig[n] = a
        book = FastBook(m, sig, fracs=(0.3,))
        cases = {'等权 5 网络（对照）': BASE_NN, '等权 12 信号': BASE_NN + NEW, '等权 7 个新模型': NEW,
                 'tft 独立': ['tft'], **{f'{n} 独立': [n] for n in NEW}}
        for name, names in cases.items():
            for tv in (0.045, 0.07):
                b = {f'{n}@0.3': 1.0 for n in names}
                tr = stats(book.run(b, TRAIN, target_vol=tv, **PROD), FOLDS)
                va = stats(book.run(b, VAL, target_vol=tv, **PROD))
                rows.append({'case': name, 'seeds': seeds, 'tv': tv,
                             'tr_pos_folds': sum(tr[f'f{k}'] > 0 for k in range(len(FOLDS))),
                             **{f'tr_{k}': tr[k] for k in ('sharpe', 'annual', 'mdd', 'turnover')},
                             **{f'va_{k}': va[k] for k in ('sharpe', 'annual', 'mdd', 'turnover')}})
        print(seeds, '完成', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "check.csv", index=False)
    pd.set_option('display.width', 250)
    print(d.sort_values(['case', 'tv', 'seeds']).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
