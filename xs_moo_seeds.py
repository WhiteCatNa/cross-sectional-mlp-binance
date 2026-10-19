"""给 xs_moo 用到的神经网络信号补训种子 5~9（与已存的种子 0~4 走步设计完全相同），用于 10 种子复核

    python xs_moo_seeds.py stec_tft tft listnet_h7 attn_listnet_h1 sharpe_net_h1 [--workers 4]
    python xs_moo_seeds.py ... --seeds 10-14      # 再补一批种子（xs_max 的 15 种子集成与第三批复核）
    python xs_moo_seeds.py ... --seeds 0-4 --lag 2   # 每日文件类特征滞后 2 天（实盘口径），文件名带 _lag2

输出 results/xs_moo/seeds/scores_<信号>_s5-9.csv.gz（5 个种子逐日 z 分数的均值，同 xs_models.ensemble_scores）。
已存的 5 种子打分也是 5 个 z 分数的均值，所以 10 种子集成 = 两者的平均（xs_moo.load_signals(seeds='10')）。
每个 (信号, 重训时点) 完成就写一次检查点（seeds/ckpt_<信号>_<i>.npy），中断后重跑会跳过已完成的。
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
import xs_models
import xs_nn_study
import xs_seq_study
from xs_nn_study import REFITS

OUT = config.RESULTS_DIR / "xs_moo" / "seeds"
SEEDS = range(5, 10)


def tag(seeds) -> str:
    """种子 5~9 沿用原来的文件名（无后缀），其他批次加 _s<a>-<b> 后缀"""
    return '' if seeds == SEEDS else f"_s{seeds.start}-{seeds.stop - 1}"
SEQ = {'stec_tft', 'tft', 'lstm_s2s'}


def _init(seq_data, panel):
    xs_seq_study._init(seq_data)
    xs_nn_study._init(panel)


def _job(job):
    name, i, seed = job
    if name in SEQ:
        _, i, seed, rows, scores, _, _, sec = xs_seq_study._job((name, i, seed))
    else:
        _, i, seed, rows, scores, sec = xs_nn_study._job((name, i, seed))
    return name, i, seed, rows, scores, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--seeds', default='5-9')
    ap.add_argument('--lag', type=int, default=0, help='溢价、持仓量等每日文件类特征的发布滞后（天）')
    args = ap.parse_args()
    if args.lag:
        import universe
        universe.EXTRAS_LAG_DAYS = args.lag
    lo, hi = map(int, args.seeds.split('-'))
    seeds = range(lo, hi + 1)
    sfx = tag(seeds) + (f"_lag{args.lag}" if args.lag else '')
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, p, _, data = xs_seq_study.prepare()                 # 行情截断在 VAL_END，与已存打分相同
    print(f"数据就绪 {time.time() - t0:.0f}s", flush=True)
    done = lambda n, i: (OUT / f"ckpt_{n}_{i}{sfx}.npy").exists()
    jobs = [(n, i, s) for n in args.names for i in range(len(REFITS)) if not done(n, i) for s in seeds]
    # 慢的先派：序列模型、靠后的重训时点
    jobs.sort(key=lambda j: (j[0] not in SEQ, -j[1]))
    print(f"{len(jobs)} 次训练，{args.workers} 个进程", flush=True)
    part = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(data, p)) as ex:
        for k, (n, i, s, rows, sc, sec) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            part.setdefault((n, i), (rows, []))[1].append(sc)
            if len(part[(n, i)][1]) == len(seeds):
                np.save(OUT / f"ckpt_{n}_{i}{sfx}.npy", np.vstack([part[(n, i)][0][None].astype(float),
                                                               xs_models.ensemble_scores(part[(n, i)][1]).T]).T)
            print(f"  {k}/{len(jobs)} {n} 重训 {i} 种子 {s}：{sec:.0f}s（已用 {time.time() - t0:.0f}s）", flush=True)
    for n in args.names:
        if not all(done(n, i) for i in range(len(REFITS))):
            continue
        score = np.full(p.mask.shape, np.nan)
        for i in range(len(REFITS)):
            a = np.load(OUT / f"ckpt_{n}_{i}{sfx}.npy")
            score[a[:, 0].astype(int)] = a[:, 1:]
        pd.DataFrame(score, index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_{n}_s{lo}-{hi}{'_lag%d' % args.lag if args.lag else ''}.csv.gz")
        print(f"{n} 完成", flush=True)


if __name__ == "__main__":
    main()
