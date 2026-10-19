"""第二批横截面模型（xs_new_models）的走步训练与评估，评估口径与 xs_moo 相同（FastBook、生产旋钮、目标波动 4.5%）

    python xs_new_study.py train master itrans lgbm_rank cae [--workers 4] [--seeds 0-4]
    python xs_new_study.py timing master                       # 最后一个重训时点、1 个种子的用时
    python xs_new_study.py eval                                # 独立表现、逐种子表现、与现有 5 个神经网络的组合

走步设计与 xs_nn_study / xs_seq_study 完全相同（2022-01 起每 6 个月重训、内部 20% 早停、标签清除重叠），行情截断在 VAL_END。
每个 (模型, 重训时点, 种子) 完成就写检查点 results/xs_new/ckpt/，中断后重跑会跳过已完成的。
输出 results/xs_new/：scores_<模型>.csv.gz（5 种子 z 分数均值）、eval.csv、seeds.csv
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
import xs_models
import xs_new_models
import xs_seq_study
from xs_nn_study import REFITS, block, predict_rows, split_rows

OUT = config.RESULTS_DIR / "xs_new"
CK = OUT / "ckpt"
H_PANEL = 7
_G: dict = {}


def _init(data, panel):
    global _G
    _G = {'data': data, 'p': panel}
    import torch
    torch.set_num_threads(1)


def _job(job):
    name, i, seed = job
    t0 = time.time()
    p, data = _G['p'], _G['data']
    rows = predict_rows(p, i)
    if name in xs_new_models.TFT_OBJ:
        tr, va = data['splits'][i]
        pred = xs_new_models.fit_tft_obj(name, data['F'], data['mask'], data['Yz'], data['Y1'], p.cost, tr, va,
                                         seed=seed)
        sc = pred(rows)
    elif name in xs_new_models.SEQ_KINDS:
        tr, va = data['splits'][i]
        pred = xs_new_models.fit_seq(name, data['F'], data['mask'], data['Yz'], tr, va, seed=seed)
        sc = pred(rows)
    else:
        tr, va = split_rows(p, REFITS[i], H_PANEL)
        fit = xs_new_models.PANEL_FIT[name](block(p, tr, H_PANEL), block(p, va, H_PANEL), seed=seed)
        sc = fit(p.X[rows], p.mask[rows])
    np.save(CK / f"{name}_{i}_{seed}.npy", np.hstack([rows[:, None].astype(float), sc]))
    return name, i, seed, time.time() - t0


def seeds_of(s):
    a, b = s.split('-')
    return range(int(a), int(b) + 1)


def cmd_train(args):
    CK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, p, Y, data = xs_seq_study.prepare()
    data['Y1'] = Y[:, :, 0]
    print(f"数据就绪 {time.time() - t0:.0f}s", flush=True)
    jobs = [(n, i, s) for n in args.names for i in range(len(REFITS)) for s in seeds_of(args.seeds)
            if not (CK / f"{n}_{i}_{s}.npy").exists()]
    if args.timing:
        jobs = [(args.names[0], len(REFITS) - 1, 0)]
        _init(data, p)
        print(_job(jobs[0]))
        return
    jobs.sort(key=lambda j: (j[0] not in xs_new_models.SEQ_KINDS + xs_new_models.TFT_OBJ, -j[1]))
    print(f"{len(jobs)} 次训练，{args.workers} 个进程", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(data, p)) as ex:
        for k, (n, i, s, sec) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            print(f"  {k}/{len(jobs)} {n} 重训 {i} 种子 {s}：{sec:.0f}s（已用 {time.time() - t0:.0f}s）", flush=True)
    for n in args.names:
        assemble(n, p, seeds_of(args.seeds))


def seed_score(name, s, p):
    out = np.full(p.mask.shape, np.nan)
    for i in range(len(REFITS)):
        a = np.load(CK / f"{name}_{i}_{s}.npy")
        out[a[:, 0].astype(int)] = a[:, 1:]
    return out


def assemble(name, p, seeds):
    if not all((CK / f"{name}_{i}_{s}.npy").exists() for i in range(len(REFITS)) for s in seeds):
        print(f"{name} 未完成，跳过汇总")
        return
    sc = xs_models.ensemble_scores([seed_score(name, s, p) for s in seeds])
    pd.DataFrame(sc, index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_{name}.csv.gz")
    print(f"{name} 汇总完成", flush=True)


# ------------------------------------------------------------------ 评估
BASE_NN = ['stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1']     # xs_moo 候选池里的 5 个神经网络


def cmd_eval(args):
    import xs_moo
    from xs_moo import FastBook, FOLDS, TRAIN, VAL, stats
    from xs_moo_report import PROD
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    pos = m.index.get_indexer(p.timestamps)
    sig = xs_moo.load_signals(m, p, names=set(BASE_NN), seeds='10' if args.seeds == '0-9' else '0-4')
    new = args.names or [f.name[len('scores_'):-len('.csv.gz')] for f in sorted(OUT.glob("scores_*.csv.gz"))]
    seed_sigs = {}
    for n in new:
        a = np.full((m.T, m.N), np.nan)
        a[pos] = pd.read_csv(OUT / f"scores_{n}.csv.gz", index_col=0, parse_dates=True).reindex(
            index=p.timestamps, columns=p.symbols).values
        sig[n] = a
        for s in seeds_of(args.seeds):
            if all((CK / f"{n}_{i}_{s}.npy").exists() for i in range(len(REFITS))):
                b = np.full((m.T, m.N), np.nan)
                b[pos] = seed_score(n, s, p)
                seed_sigs[f"{n}#s{s}"] = b
    book = FastBook(m, {**sig, **seed_sigs}, fracs=(0.3,))

    def row(name, w, tv=0.045):
        b = {k: v for k, v in w.items()}
        kw = dict(target_vol=tv, smooth=PROD['smooth'], band=PROD['band'], max_net=PROD['max_net'])
        tr, va = stats(book.run(b, TRAIN, **kw), FOLDS), stats(book.run(b, VAL, **kw))
        return {'case': name, 'tr_sharpe': tr['sharpe'], 'tr_annual': tr['annual'], 'tr_mdd': tr['mdd'],
                'tr_turnover': tr['turnover'], 'tr_pos_folds': sum(tr[f'f{k}'] > 0 for k in range(len(FOLDS))),
                'va_sharpe': va['sharpe'], 'va_annual': va['annual'], 'va_mdd': va['mdd'],
                'va_turnover': va['turnover']}

    ew = {f"{s}@0.3": 1.0 for s in BASE_NN}
    if args.tv:
        tv = args.tv
        rows = [row(f'{k} @{tv:.1%}', w, tv) for k, w in
                [('等权 5 个神经网络（对照）', ew), ('tft 独立（对照）', {'tft@0.3': 1.0})] +
                [(f'{n} 独立', {f'{n}@0.3': 1.0}) for n in new] +
                [(f'等权 5 个神经网络 + {n}', {**ew, f'{n}@0.3': 1.0}) for n in new] +
                [(f'{n} 替换 tft', {**{k: v for k, v in ew.items() if k != 'tft@0.3'}, f'{n}@0.3': 1.0}) for n in new]]
        pd.set_option('display.width', 250)
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        return
    rows = [row('等权 5 个神经网络（对照）', ew), row('tft 独立（对照）', {'tft@0.3': 1.0})]
    for n in new:
        rows.append(row(f'{n} 独立', {f'{n}@0.3': 1.0}))
    for n in new:
        rows.append(row(f'等权 5 个神经网络 + {n}', {**ew, f'{n}@0.3': 1.0}))
    if len(new) > 1:
        rows.append(row('等权 5 个神经网络 + 全部新模型', {**ew, **{f'{n}@0.3': 1.0 for n in new}}))
        rows.append(row('等权 全部新模型', {f'{n}@0.3': 1.0 for n in new}))
    t = pd.DataFrame(rows)
    seeds = pd.DataFrame([row(k, {f'{k}@0.3': 1.0}) for k in seed_sigs])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "eval.csv", index=False)
    seeds.to_csv(OUT / "seeds.csv", index=False)
    diag = pd.DataFrame([r for n in new for r in __import__('xs_nn_study').diagnostics(p, n, sig[n][pos])])
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    pd.set_option('display.width', 250)
    print(t.round(3).to_string(index=False))
    print(seeds.round(3).to_string(index=False))
    print(diag.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'timing', 'eval'])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--tv', type=float, default=None, help='eval：只在这个目标波动下比较（不写文件）')
    args = ap.parse_args()
    args.timing = args.cmd == 'timing'
    cmd_eval(args) if args.cmd == 'eval' else cmd_train(args)


if __name__ == "__main__":
    main()
