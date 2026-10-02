"""损失函数对比：MSE vs 部署一致的夏普损失（描述性研究，不做采用决策）

同一网络、同一数据、同一走步切分，只换损失：
- 夏普损失：xs_sharpe.fit_variant('sharpe_lin_vs')（线性部署 + 损失内模拟平滑、波动缩放与成本）
- MSE：同一 PerCoin MLP 38→32→16→1、无 dropout、Adam lr 1e-3 / wd 1e-4、≤500 步全批、按内部验证段 MSE 早停（patience 50）；
       标签 = 当日可交易币上 1 天收益（含资金费）的横截面 z 分数（截断 ±3）
两者都用 LinearSignalEnsemble 线性部署；3 组种子（0~4、5~9、10~14），每组 5 个种子集成。
行情截断在 VAL_END（不载入测试集），只评估训练期样本外与验证期，目标波动 4.5%（生产）与 20%（研究口径）各一次。

运行：python loss_compare.py   结果在 results/loss_compare/（model_compare.py 会读取其中的 MSE 打分）
"""
import argparse
import copy
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

import config_rl as config
import xs_models
import xs_nn_study
import xs_sharpe
import xs_sharpe_study
from ensemble_strategy import metrics, RESEARCH_TARGET_VOL
from xs_features import build_panel
from xs_nn_study import REFITS, PERIODS, predict_rows, to_signal

OUT = config.RESULTS_DIR / "loss_compare"
GROUPS = {'G0': range(0, 5), 'G1': range(5, 10), 'G2': range(10, 15)}
LOSSES = ('mse', 'sharpe')
TARGET_VOLS = (0.045, RESEARCH_TARGET_VOL)
_S = {}


def fit_mse(tr, va, seed=0, lr=1e-3, weight_decay=1e-4, steps=500, patience=50):
    """与 xs_sharpe.fit_deploy_sharpe 相同的网络与训练流程，只把损失换成 MSE（标签为横截面 z 分数）"""
    torch.manual_seed(seed)
    model = xs_models.PerCoin(xs_models._mlp([tr['X'].shape[2], 32, 16], dropout=0.0))

    def prep(blk):
        valid = blk['trade'] & np.isfinite(blk['r1'])
        y = xs_models.xs_zscore(blk['r1'], valid)
        ok = valid & np.isfinite(y)
        return xs_models._t(blk['X']), xs_models._t(ok, torch.bool), xs_models._t(np.where(ok, y, 0.0))

    (Xt, Mt, Yt), (Xv, Mv, Yv) = prep(tr), prep(va)

    def loss(X, M, Y):
        return ((model(X) - Y)[M] ** 2).mean()

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_loss, best_step, bad, step = copy.deepcopy(model.state_dict()), np.inf, 0, 0, 0
    for step in range(1, steps + 1):
        model.train()
        l = loss(Xt, Mt, Yt)
        opt.zero_grad()
        l.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss(Xv, Mv, Yv))
        if vl < best_loss - 1e-6:
            best, best_loss, best_step, bad = copy.deepcopy(model.state_dict()), vl, step, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)

    def predict(X, mask):
        return xs_models._predict_list(model, X, mask)
    predict.info = {'best_step': best_step, 'steps': step}
    return predict


def _init(state):
    _S.update(state)
    torch.set_num_threads(1)


def _job(args):
    loss, i, seed = args
    p, trade, cov = _S['p'], _S['trade'], _S['cov']
    tr, va = xs_sharpe.split_rows_min(p, REFITS[i], 1)
    assert (p.label_end[1][np.r_[tr, va]] <= REFITS[i]).all()        # 只用标签在重训时点之前完全可知的日期
    btr, bva = xs_sharpe.block(p, trade, cov, tr), xs_sharpe.block(p, trade, cov, va)
    fit = fit_mse(btr, bva, seed=seed) if loss == 'mse' else xs_sharpe.fit_variant('sharpe_lin_vs', btr, bva, seed=seed)
    rows = predict_rows(p, i)
    return loss, i, seed, rows, fit(p.X[rows], p.mask[rows]), fit.info['best_step']


def walk_forward(state, workers: int):
    from concurrent.futures import ProcessPoolExecutor
    p = state['p']
    jobs = [(l, i, s) for l in LOSSES for i in range(len(REFITS)) for g in GROUPS.values() for s in g]
    jobs.sort(key=lambda j: -j[1])                                   # 训练集大的重训时点先派
    preds, steps = {}, []
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(state,)) as ex:
        for k, (l, i, s, rows, pred, bs) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            g = next(name for name, r in GROUPS.items() if s in r)
            preds.setdefault((l, g, i), (rows, []))[1].append(pred)
            steps.append({'loss': l, 'group': g, 'refit': f"{REFITS[i]:%Y-%m-%d}", 'seed': s, 'best_step': bs})
            if k % 40 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} 个训练完成（{time.time() - t0:.0f}s）", flush=True)
    scores = {}
    for (l, g, i), (rows, ps) in preds.items():
        scores.setdefault((l, g), np.full(p.mask.shape, np.nan))[rows] = xs_models.ensemble_scores(ps)
    return scores, pd.DataFrame(steps)


def evaluate(m, signal, tv):
    """训练期样本外、验证期各跑一次（与研究口径一致）；返回每段指标与拼接的逐日净收益"""
    per, nets = {}, []
    for period, span in PERIODS.items():
        df = xs_sharpe.LinearSignalEnsemble(m, target_vol=tv, budget={'xs': 1}, signals={'xs': signal}).run(span)
        x = metrics(df)
        per[period] = {'annual_return': x['annual_return'], 'sharpe_ratio': x['sharpe_ratio'],
                       'max_drawdown': x['max_drawdown'], 'avg_turnover': x['avg_turnover'],
                       'cost_per_year': x['cost_per_year']}
        nets.append(df[['timestamp', 'net']])
    return per, pd.concat(nets, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t0 = time.time()
    m = xs_sharpe_study.load_market()                                 # 行情截断在 VAL_END
    p = build_panel(m)
    trade, cov = xs_sharpe.deploy_context(m, p)
    print(f"面板 {p.X.shape}；走步：{len(LOSSES)} 种损失 × {len(REFITS)} 个重训时点 × {sum(len(g) for g in GROUPS.values())} 个种子")
    scores, steps = walk_forward({'p': p, 'trade': trade, 'cov': cov}, args.workers)

    committed = pd.read_csv(config.RESULTS_DIR / "xs_sharpe" / "scores_sharpe_lin_vs.csv.gz", index_col=0, parse_dates=True) \
        .reindex(index=p.timestamps, columns=p.symbols).values.astype(float)
    a = scores[('sharpe', 'G0')]
    both = np.isfinite(a) & np.isfinite(committed)
    diff = float(np.max(np.abs(a[both] - committed[both])))
    print(f"复现检查：夏普损失 G0 vs results/xs_sharpe 的打分，最大差 {diff:.2e}")
    assert diff < 1e-9 and np.array_equal(np.isfinite(a), np.isfinite(committed)), "夏普损失 G0 未能复现 xs_sharpe 的走步打分"

    rows, curves = [], {}
    for (loss, g), s in sorted(scores.items()):
        for tv in TARGET_VOLS:
            per, net = evaluate(m, to_signal(m, p, s), tv)
            rows += [{'loss': loss, 'group': g, 'target_vol': tv, 'period': k, **v} for k, v in per.items()]
            if g == 'G0' and tv == TARGET_VOLS[0]:
                curves[loss] = net.set_index('timestamp')['net']
    summary = pd.DataFrame(rows)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        diag = pd.DataFrame([{'loss': loss, **r} for loss in LOSSES
                             for r in xs_nn_study.diagnostics(p, loss, scores[(loss, 'G0')])])

    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    steps.to_csv(OUT / "training.csv", index=False)
    pd.DataFrame(scores[('mse', 'G0')], index=p.timestamps, columns=p.symbols).to_csv(OUT / "scores_mse_G0.csv.gz")
    eq = pd.DataFrame({k: np.cumprod(1 + v.values) - 1 for k, v in curves.items()}, index=curves['mse'].index)
    eq.index.name = 'timestamp'
    eq.to_csv(OUT / "curves_tv0.045.csv")

    pd.set_option('display.width', 220)
    piv = summary.pivot_table(index=['loss', 'group'], columns=['target_vol', 'period'], values='sharpe_ratio')
    print("\n独立净夏普（行：损失 × 种子组；列：目标波动 × 时期）:")
    print(piv.round(2).to_string())
    print("\n诊断（G0；1 天秩 IC、无成本毛多空夏普）:")
    print(diag[['loss', 'period', 'ic_1d', 't_ic_1d', 'gross_ls_sharpe']].round(3).to_string(index=False))
    st = steps.groupby('loss')['best_step']
    print("\n早停步数中位数：" + "，".join(f"{k} {v:.0f}" for k, v in st.median().items()) +
          "；≤20 步的比例：" + "，".join(f"{k} {v:.0%}" for k, v in st.apply(lambda s: (s <= 20).mean()).items()))
    print(f"\n总用时 {time.time() - t0:.0f}s，结果在 {OUT}")


if __name__ == "__main__":
    main()
