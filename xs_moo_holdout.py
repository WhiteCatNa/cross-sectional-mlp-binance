"""测试期（VAL_END 之后到数据末尾）的一次性评估：冻结的 5 个神经网络 × 10 种子走步打分 + 两个预承诺的组合

    python xs_moo_holdout.py train [--workers 4]   # 重训时点 2025-07-01、2026-01-01、2026-07-01，每个 10 个种子
    python xs_moo_holdout.py evaluate              # 只运行一次：默认（神经网络等权 @7%）与对照（第二轮推荐点 @11%）

走步设计与已存打分相同（xs_nn_study.split_rows：标签在重训时点前完全可知，最后 20% 做早停），只是行情不截断。
每个 (模型, 重训时点) 的 10 种子集成写检查点 results/xs_moo/holdout/ckpt_<模型>_<i>.npy，中断后重跑会跳过。
预承诺见 PROGRESS.md"测试期预承诺"。evaluate 写 results/xs_moo/holdout/result.csv，已存在时拒绝再跑。
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
import xs_models
import xs_seq
import xs_seq_models
from xs_nn_study import block, split_rows
from xs_seq_study import zscore_paths

OUT = config.RESULTS_DIR / "xs_moo" / "holdout"
REFITS = pd.to_datetime(["2025-07-01", "2026-01-01", "2026-07-01"])
MODELS = ['stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1']
SEQ = {'stec_tft', 'tft'}
SEEDS = range(10)
_G = {}


def prepare():
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, extras=True)                     # 不截断：到数据末尾
    p = build_panel(m)
    Y, _ = xs_seq.path_returns(m, p.bars)
    rows = []
    for i, r in enumerate(REFITS):
        hi = REFITS[i + 1] if i + 1 < len(REFITS) else p.timestamps[-1] + pd.Timedelta('1D')
        rows.append(np.flatnonzero((p.timestamps >= r) & (p.timestamps < hi)))
    return m, p, {'F': xs_seq.step_features(p), 'Yz': zscore_paths(Y, p.mask), 'rows': rows}


def _init(p, data):
    import torch
    torch.set_num_threads(1)
    _G.update(p=p, **data)


def _job(job):
    name, i, seed = job
    p, t0 = _G['p'], time.time()
    if name in SEQ:
        tr, va = split_rows(p, REFITS[i], xs_seq.HORIZON)
        predict = xs_seq_models.fit(name, _G['F'], p.mask, _G['Yz'], tr, va, seed=seed)
        sc, _ = predict(_G['rows'][i], return_path=True)
    else:
        kind, h = name.rsplit('_h', 1)
        h = int(h)
        tr, va = split_rows(p, REFITS[i], h)
        fit = xs_models.FIT[kind](block(p, tr, h), block(p, va, h), seed=seed)
        sc = fit(p.X[_G['rows'][i]], p.mask[_G['rows'][i]])
    return name, i, seed, sc, time.time() - t0


def cmd_train(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, p, data = prepare()
    print(f"数据到 {p.timestamps[-1]:%Y-%m-%d}，准备用时 {time.time() - t0:.0f}s", flush=True)
    done = lambda n, i: (OUT / f"ckpt_{n}_{i}.npy").exists()
    jobs = [(n, i, s) for n in MODELS for i in range(len(REFITS)) if not done(n, i) for s in SEEDS]
    jobs.sort(key=lambda j: (j[0] not in SEQ, -j[1]))
    print(f"{len(jobs)} 次训练，{workers} 个进程", flush=True)
    part = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(p, data)) as ex:
        for k, (n, i, s, sc, sec) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            part.setdefault((n, i), []).append(sc)
            if len(part[(n, i)]) == len(SEEDS):
                np.save(OUT / f"ckpt_{n}_{i}.npy", xs_models.ensemble_scores(part[(n, i)]))
            print(f"  {k}/{len(jobs)} {n} 重训 {i} 种子 {s}：{sec:.0f}s（已用 {time.time() - t0:.0f}s）", flush=True)
    for n in MODELS:
        if all(done(n, i) for i in range(len(REFITS))):
            score = np.full(p.mask.shape, np.nan)
            for i in range(len(REFITS)):
                score[data['rows'][i]] = np.load(OUT / f"ckpt_{n}_{i}.npy")
            pd.DataFrame(score, index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_{n}.csv.gz")


CONFIGS = {
    '默认：神经网络等权 @7%': ({s: 1.0 for s in MODELS}, dict(frac=0.3, smooth=0.5, band=0.005, max_net=0.5, tv=0.07)),
}


def cmd_evaluate():
    from ensemble_strategy import Ensemble, metrics
    if (OUT / "result.csv").exists():
        raise SystemExit("测试期已经评估过一次（result.csv 存在），按预承诺不再重跑")
    rec = json.loads((config.RESULTS_DIR / "xs_moo" / "round2" / "recommended.json").read_text())
    configs = dict(CONFIGS)
    configs['对照：第二轮推荐点 @11%'] = ({k[2:]: v for k, v in rec.items() if k.startswith('w_') and v},
                                     {k: rec[k] for k in ('frac', 'smooth', 'band', 'max_net', 'tv')})
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    m = DynamicMarket(SYMBOLS, extras=True)
    p = build_panel(m)
    pos = m.index.get_indexer(p.timestamps)
    factors = {'mom56': ('r_56d', 1), 'baz': ('baz', 1), 'lowvol': ('vol_28', -1)}
    rows = []
    for name, (w, k) in configs.items():
        sig = {}
        for s in w:
            arr = np.full((m.T, m.N), np.nan)
            if s in MODELS:
                arr[pos] = pd.read_csv(OUT / f"scores_{s}.csv.gz", index_col=0, parse_dates=True) \
                    .reindex(index=p.timestamps, columns=p.symbols).values
            else:
                feat, sign = factors[s]
                arr[pos] = np.where(p.mask, sign * p.feature(feat), np.nan)
            sig[s] = arr
        ens = Ensemble(m, target_vol=k['tv'], smooth=k['smooth'], band=k['band'], max_net=k['max_net'],
                       budget=w, signals=sig)
        for s in w:
            ens.families[s] = [ens.xs_score(sig[s], frac=k['frac'])]
        df = ens.run((config.VAL_END, None))
        df.to_csv(OUT / f"returns_{'default' if name.startswith('默认') else 'round2'}.csv", index=False)
        mt = metrics(df)
        rows.append({'config': name, 'start': str(df.timestamp.iloc[0]), 'end': str(df.timestamp.iloc[-1]),
                     'days': len(df), 'annual': mt['annual_return'], 'sharpe': mt['sharpe_ratio'],
                     'mdd': mt['max_drawdown'], 'turnover': mt['avg_turnover'], 'total': mt['total_return'],
                     'vol': mt['volatility']})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "result.csv", index=False)
    pd.set_option('display.width', 200)
    print(res.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'evaluate'])
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    cmd_train(a.workers) if a.cmd == 'train' else cmd_evaluate()


if __name__ == "__main__":
    main()
