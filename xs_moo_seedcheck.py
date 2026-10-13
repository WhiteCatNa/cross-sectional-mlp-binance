"""xs_moo 10 种子复核：同一组合在种子 0~4（搜索时用的）、种子 5~9（新补训，搜索没见过）、10 种子集成下的表现

    python xs_moo_seedcheck.py      # 输出 results/xs_moo/seed_check.csv
种子 5~9 一栏等于一次"换一批种子"的独立复核：搜索如果拟合了种子 0~4 的噪声，这里会掉下来。
"""
import json

import pandas as pd

import xs_moo as x

PROD = dict(frac=0.3, smooth=0.5, band=0.005, max_net=0.5, rebal=1)
REC = dict(frac=0.2, smooth=0.2, band=0.0025, max_net=0.25, rebal=1)
NN5 = ['stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1']
CASES = [('搜索推荐点', {'stec_tft': 1, 'attn_listnet_h1': .5, 'sharpe_net_h1': .5, 'mom56': 1}, REC, (0.045, 0.08, 0.12)),
         ('神经网络等权', {s: 1 for s in NN5}, PROD, (0.045, 0.08, 0.105)),
         ('TFT 独立', {'tft': 1}, PROD, (0.045, 0.095)),
         ('STEC-TFT 独立', {'stec_tft': 1}, PROD, (0.045, 0.09))]


def main():
    rows = []
    for seeds in ('0-4', '5-9', '10'):
        book = x.cached_book(seeds=seeds)
        for name, w, knobs, tvs in CASES:
            for tv in tvs:
                p = {**{f'w_{s}': v for s, v in w.items()}, **knobs, 'tv': tv}
                tr = x.stats(x.run_params(book, p, list(w), x.TRAIN), x.FOLDS)
                va = x.stats(x.run_params(book, p, list(w), x.VAL))
                rows.append({'case': name, 'tv': tv, 'seeds': seeds,
                             'tr_pos_folds': sum(tr[f'f{k}'] > 0 for k in range(5)),
                             **{f'tr_{k}': tr[k] for k in ('annual', 'mdd', 'sharpe', 'turnover')},
                             **{f'va_{k}': va[k] for k in ('annual', 'mdd', 'sharpe', 'turnover')}})
        # Pareto 前沿全部点在这批种子下的训练期夏普：看搜索排序在新种子上还剩多少
        if seeds == '5-9':
            pool = json.loads((x.OUT / "pool.json").read_text())
            front = pd.read_csv(x.OUT / "pareto.csv")
            s59 = []
            for _, r in front.iterrows():
                p = {**{f'w_{s}': v for s, v in json.loads(r['weights']).items()},
                     **{k: r[k] for k in ('frac', 'tv', 'smooth', 'band', 'max_net')}, 'rebal': int(r['rebal'])}
                s59.append(x.stats(x.run_params(book, p, pool, x.TRAIN))['sharpe'])
            front['tr_sharpe_s5_9'] = s59
            front.to_csv(x.OUT / "pareto.csv", index=False)
            print("前沿：种子 0~4 与 5~9 训练期夏普的秩相关",
                  round(front[['tr_sharpe', 'tr_sharpe_s5_9']].rank().corr().iloc[0, 1], 2),
                  "；中位数", round(front.tr_sharpe.median(), 2), "->", round(front.tr_sharpe_s5_9.median(), 2))
    d = pd.DataFrame(rows)
    d.to_csv(x.OUT / "seed_check.csv", index=False)
    pd.set_option('display.width', 250)
    print(d.sort_values(['case', 'tv', 'seeds']).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
