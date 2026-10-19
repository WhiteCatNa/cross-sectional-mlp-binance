"""随机傅里叶特征岭回归（Kelly-Malamud-Zhou 2024 "The Virtue of Complexity in Return Prediction"）用于横截面打分

    python xs_rff.py                 # 10 个种子 × 8 个重训时点走步，写 results/xs_max/scores_rff_s0-4.csv.gz、_s5-9.csv.gz
    python xs_rff.py --seeds 10-14   # 第三批种子（写 scores_rff_s10-14.csv.gz）

超参数事先固定（2026-10-14，看结果之前）：38 个横截面排名特征 → P=4096 个随机特征 [sin(γ·ωx), cos(γ·ωx)]，
ω ~ N(0, 1/(F·Var[x]))（使 ωx 约为标准正态），γ=1；标签 = 未来 7 天收益的横截面 z 分数；
岭参数从固定网格里按内部验证段（最后 20% 日期）的平均秩相关选，同 xs_models.fit_ridge。
种子 = 随机特征的抽样；走步、清除重叠标签、重训时点与 xs_nn_study 完全相同，行情截断在 VAL_END。
"""
import time

import numpy as np
import pandas as pd

import config_rl as config
import xs_models
from xs_nn_study import REFITS, block, predict_rows, split_rows

OUT = config.RESULTS_DIR / "xs_max"
P_FEAT, GAMMA, H = 4096, 1.0, 7
LAMBDAS = (1e-1, 1.0, 10.0, 100.0, 1000.0)          # 相对 Z'Z/n（随机特征的方差约 1/2）


def features(X, W):
    a = GAMMA * (X @ W)
    return np.hstack([np.sin(a), np.cos(a)]) / np.sqrt(W.shape[1])


def fit_rff(tr, va, seed=0):
    rng = np.random.default_rng(seed)
    F = tr['X'].shape[-1]
    W = rng.normal(0, 1 / np.sqrt(F / 3), size=(F, P_FEAT // 2))
    v_tr, v_va = xs_models._valid(tr), xs_models._valid(va)
    Z = features(tr['X'][v_tr], W)
    y = xs_models.xs_zscore(tr['y'], v_tr)[v_tr]
    n = len(y)
    G, b = Z.T @ Z / n, Z.T @ y / n
    scale = np.trace(G) / G.shape[0]
    Zva = features(va['X'].reshape(-1, F), W)
    best, best_ic = None, -np.inf
    for lam in LAMBDAS:
        beta = np.linalg.solve(G + lam * scale * np.eye(len(G)), b)
        s = (Zva @ beta).reshape(va['X'].shape[:2])
        ic = np.nanmean(xs_models.daily_rank_ic(s, va['y'], v_va))
        if ic > best_ic:
            best, best_ic = (beta, lam), ic

    def predict(X, mask):
        s = (features(X.reshape(-1, F), W) @ best[0]).reshape(X.shape[:2])
        return np.where(mask, s, np.nan)
    predict.lam = best[1]
    return predict


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-9')
    lo, hi = map(int, ap.parse_args().seeds.split('-'))
    seeds = range(lo, hi + 1)
    from download import SYMBOLS
    from universe import DynamicMarket
    from xs_features import build_panel
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    per_seed = {s: np.full(p.mask.shape, np.nan) for s in seeds}
    for i in range(len(REFITS)):
        tr, va = split_rows(p, REFITS[i], H)
        rows = predict_rows(p, i)
        for s in seeds:
            f = fit_rff(block(p, tr, H), block(p, va, H), seed=s)
            per_seed[s][rows] = f(p.X[rows], p.mask[rows])
        print(f"重训 {i}（{REFITS[i]:%Y-%m}）岭参数 {f.lam}，已用 {time.time() - t0:.0f}s", flush=True)
    for lo, hi in ((0, 4), (5, 9)) if lo == 0 else ((lo, hi),):
        sc = xs_models.ensemble_scores([per_seed[s] for s in range(lo, hi + 1)])
        pd.DataFrame(sc, index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_rff_s{lo}-{hi}.csv.gz")
    print("完成", flush=True)


if __name__ == "__main__":
    main()
