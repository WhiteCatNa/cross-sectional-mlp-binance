"""横截面神经网络研究：按预注册设计（results/xs_nn/PREREGISTRATION.md）走步训练、评估，并按事先定死的规则决定是否采用

    python xs_nn_study.py            # 全部 9 个变体 × 8 个重训时点 × 5 个种子（多进程）
    python xs_nn_study.py --quick    # 冒烟：只训练第一个重训时点、1 个种子，不写结果

行情截断在 VAL_END，测试集数据不载入。输出 results/xs_nn/：
    scores_<变体>.csv.gz   走步样本外打分（行 = 决策日，列 = 币）
    diagnostics.csv        秩相关、前后 30% 多空毛收益（论文口径，无成本）
    ensemble.csv           接入默认组合机制后的净收益：独立、round5 + 该族、round5 本身
    decision.md            按预注册规则的选择与采用结论
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

import config_rl as config
from ensemble_strategy import RESEARCH_TARGET_VOL, ROUND5, Ensemble, metrics
from universe import DynamicMarket
from xs_features import HORIZONS, build_panel
import xs_models

OUT = config.RESULTS_DIR / "xs_nn"
REFITS = pd.date_range("2022-01-01", config.VAL_END, freq="6MS")        # 2022-01-01 起每 6 个月重训一次
PERIODS = {'train_oos': ("2022-01-01", config.TRAIN_END),             # 选模型
           'val': (config.TRAIN_END, config.VAL_END)}                  # 只确认
VARIANTS = [f"{m}_h{h}" for m in ('ridge', 'nn3', 'listnet', 'attn_listnet') for h in HORIZONS] + ['sharpe_net_h1']
HEURISTICS = {'mom28': ('r_28d', 1), 'rev1': ('r_1d', -1), 'baz': ('baz', 1)}   # 不训练的对照：(特征, 方向)
SEEDS = 5
INNER_VAL = 0.2
TOP = 0.3

_P = None


def _init(panel):
    global _P
    _P = panel
    import torch
    torch.set_num_threads(1)


def split_rows(p, refit: pd.Timestamp, h: int, inner: float = INNER_VAL):
    """重训时点 refit 的训练日期：标签在 refit 之前完全可知、当期至少 MIN_LIST 个有效币。
    最后 inner 比例的日期做早停用的内部验证；训练段只保留标签在内部验证段开始前已知的日期（清除重叠标签）"""
    known = np.asarray(p.label_end[h] <= refit)
    n_valid = (p.mask & np.isfinite(p.fwd[h])).sum(axis=1)
    rows = np.flatnonzero(known & (n_valid >= xs_models.MIN_LIST))
    if len(rows) < 20:
        raise ValueError(f"{refit:%Y-%m-%d} 之前可用的训练日期只有 {len(rows)} 个")
    cut = rows[int(len(rows) * (1 - inner))]
    va = rows[rows >= cut]
    tr = rows[(rows < cut) & np.asarray(p.label_end[h][rows] <= p.timestamps[cut])]
    return tr, va


def predict_rows(p, i: int) -> np.ndarray:
    """第 i 个重训时点的模型负责的决策日：[REFITS[i], REFITS[i+1])"""
    hi = REFITS[i + 1] if i + 1 < len(REFITS) else p.timestamps[-1] + pd.Timedelta('1D')
    return np.flatnonzero((p.timestamps >= REFITS[i]) & (p.timestamps < hi))


def block(p, rows, h):
    return {'X': p.X[rows], 'mask': p.mask[rows], 'y': p.fwd[h][rows], 'r1': p.fwd[1][rows], 'cost': p.cost[rows]}


def _job(args):
    variant, i, seed = args
    kind, h = variant.rsplit('_h', 1)
    h = int(h)
    tr, va = split_rows(_P, REFITS[i], h)
    t0 = time.time()
    fit = xs_models.FIT[kind](block(_P, tr, h), block(_P, va, h), seed=seed)
    rows = predict_rows(_P, i)
    return variant, i, seed, rows, fit(_P.X[rows], _P.mask[rows]), time.time() - t0


def walk_forward(p, n_refits: int, seeds: int, workers: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(v, i, s) for v in VARIANTS for i in range(n_refits) for s in range(1 if v.startswith('ridge') else seeds)]
    # 慢的（注意力）先派，尾部等待更短
    jobs.sort(key=lambda j: (not j[0].startswith('attn'), not j[0].startswith('sharpe')))
    preds = {}
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(p,)) as ex:
        for k, (v, i, s, rows, pred, sec) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            preds.setdefault((v, i), (rows, []))[1].append(pred)
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} 个训练完成（已用 {time.time() - t0:.0f}s）", flush=True)
    scores = {v: np.full(p.mask.shape, np.nan) for v in VARIANTS}
    for (v, i), (rows, ps) in preds.items():
        scores[v][rows] = xs_models.ensemble_scores(ps)
    return scores


def heuristic_scores(p) -> dict:
    return {name: np.where(p.mask, sign * p.feature(feat), np.nan) for name, (feat, sign) in HEURISTICS.items()}


def diagnostics(p, name, score) -> list:
    with warnings.catch_warnings():                 # 冒烟模式下验证期没有打分，均值为空
        warnings.simplefilter('ignore', RuntimeWarning)
        return _diagnostics(p, name, score)


def _diagnostics(p, name, score) -> list:
    rows = []
    for period, (lo, hi) in PERIODS.items():
        sel = np.asarray((p.timestamps >= pd.Timestamp(lo)) & (p.timestamps < pd.Timestamp(hi)))
        s, m = score[sel], p.mask[sel]
        ic1 = xs_models.daily_rank_ic(s, p.fwd[1][sel], m)
        ic7 = xs_models.daily_rank_ic(s, p.fwd[7][sel], m)
        spread = []
        for b in range(len(s)):
            ok = np.flatnonzero(m[b] & np.isfinite(s[b]) & np.isfinite(p.fwd[1][sel][b]))
            k = int(round(TOP * len(ok)))
            if k < 1 or len(ok) < 2 * k:
                continue
            order = ok[np.argsort(s[b, ok], kind='stable')]
            r = p.fwd[1][sel][b]
            spread.append(r[order[-k:]].mean() - r[order[:k]].mean())
        spread = np.array(spread)
        ic1f, ic7f = ic1[np.isfinite(ic1)], ic7[np.isfinite(ic7)][::7]      # 7 天标签重叠：每 7 天取一个做 t 值
        rows.append({'variant': name, 'period': period, 'days': int(np.isfinite(ic1).sum()),
                     'ic_1d': ic1f.mean(), 't_ic_1d': ic1f.mean() / ic1f.std() * np.sqrt(len(ic1f)),
                     'ic_7d': np.nanmean(ic7), 't_ic_7d': ic7f.mean() / ic7f.std() * np.sqrt(len(ic7f)),
                     'gross_ls_annual': spread.mean() * 365,
                     'gross_ls_sharpe': spread.mean() / spread.std() * np.sqrt(365)})
    return rows


def to_signal(m, p, score) -> np.ndarray:
    arr = np.full((m.T, m.N), np.nan)
    arr[p.bars] = score
    return arr


def ensemble_eval(m, name, signal) -> list:
    rows = []
    for period, span in PERIODS.items():
        tv = RESEARCH_TARGET_VOL                           # 结果记录在 README，固定研究阶段的目标波动
        solo = Ensemble(m, target_vol=tv, budget={'xs': 1}, signals={'xs': signal}).run(span)
        combo = Ensemble(m, target_vol=tv, budget={**ROUND5, 'xs': 1}, signals={'xs': signal}).run(span)
        base = Ensemble(m, target_vol=tv).run(span)
        rs, rb = solo['net'].values, base['net'].values
        row = {'variant': name, 'period': period}
        row.update({f'solo_{k}': v for k, v in metrics(solo).items()
                    if k in ('sharpe_ratio', 'annual_return', 'max_drawdown', 'avg_turnover', 'cost_per_year')})
        row.update({f'combo_{k}': v for k, v in metrics(combo).items()
                    if k in ('sharpe_ratio', 'annual_return', 'max_drawdown')})
        row.update({f'round5_{k}': v for k, v in metrics(base).items()
                    if k in ('sharpe_ratio', 'annual_return', 'max_drawdown')})
        row['corr_with_round5'] = float(np.corrcoef(rs, rb)[0, 1]) if rs.std() > 0 else np.nan
        row['years'] = len(rs) / 365
        rows.append(row)
    return rows


def expected_max_sharpe(n: int, years: float) -> float:
    """n 个零能力策略里最好的一个的期望年化夏普（独立、夏普估计误差 ≈ 1/√年数）"""
    z = np.random.default_rng(0).standard_normal((200_000, n)).max(axis=1).mean()
    return float(z / np.sqrt(years))


def decide(ens: pd.DataFrame) -> str:
    learned = ens[ens.variant.isin(VARIANTS)]
    tr = learned[learned.period == 'train_oos'].set_index('variant')
    va = learned[learned.period == 'val'].set_index('variant')
    best = tr['solo_sharpe_ratio'].idxmax()
    bar = expected_max_sharpe(len(VARIANTS), tr.loc[best, 'years'])
    checks = [
        ('a. 验证期独立净夏普 > 0', va.loc[best, 'solo_sharpe_ratio'] > 0,
         f"{va.loc[best, 'solo_sharpe_ratio']:.2f}"),
        ('b1. 训练期样本外：round5 + 该族 > round5', tr.loc[best, 'combo_sharpe_ratio'] > tr.loc[best, 'round5_sharpe_ratio'],
         f"{tr.loc[best, 'combo_sharpe_ratio']:.2f} vs {tr.loc[best, 'round5_sharpe_ratio']:.2f}"),
        ('b2. 验证期：round5 + 该族 > round5', va.loc[best, 'combo_sharpe_ratio'] > va.loc[best, 'round5_sharpe_ratio'],
         f"{va.loc[best, 'combo_sharpe_ratio']:.2f} vs {va.loc[best, 'round5_sharpe_ratio']:.2f}"),
        (f'c. 训练期样本外独立净夏普 > {len(VARIANTS)} 个零能力策略的期望最大夏普', tr.loc[best, 'solo_sharpe_ratio'] > bar,
         f"{tr.loc[best, 'solo_sharpe_ratio']:.2f} vs {bar:.2f}"),
    ]
    adopt = all(ok for _, ok, _ in checks)
    lines = ["# 预注册规则下的结论", "",
             f"按训练期样本外独立净夏普选出：**{best}**（{tr.loc[best, 'solo_sharpe_ratio']:.2f}）", "",
             "| 条件 | 结果 | 数值 |", "|---|---|---|"]
    lines += [f"| {name} | {'✓' if ok else '✗'} | {val} |" for name, ok, val in checks]
    lines += ["", f"结论：**{'采用' if adopt else '不采用'}**" +
              ("（作为第四个策略族加入 round5，下一步看前向数据）" if adopt else "（至少一条不满足）")]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='冒烟：第一个重训时点、1 个种子，不写结果')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    from download import SYMBOLS
    t0 = time.time()
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    print(f"面板 {p.X.shape}（决策日 × 币 × 特征），{p.timestamps[0]:%Y-%m-%d} ~ {p.timestamps[-1]:%Y-%m-%d}，"
          f"用时 {time.time() - t0:.1f}s")
    n_refits = 1 if args.quick else len(REFITS)
    seeds = 1 if args.quick else SEEDS
    print(f"走步训练：{len(VARIANTS)} 个变体 × {n_refits} 个重训时点 × {seeds} 个种子，{args.workers} 个进程")
    scores = walk_forward(p, n_refits, seeds, args.workers)
    scores.update(heuristic_scores(p))

    diag = pd.DataFrame([r for name, s in scores.items() for r in diagnostics(p, name, s)])
    pd.set_option('display.width', 220)
    print("\n诊断（论文口径，无成本）:")
    print(diag.round(3).to_string(index=False))
    if args.quick:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    for name, s in scores.items():
        pd.DataFrame(s, index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_{name}.csv.gz")
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    ens = pd.DataFrame([r for name, s in scores.items() for r in ensemble_eval(m, name, to_signal(m, p, s))])
    ens.to_csv(OUT / "ensemble.csv", index=False)
    cols = ['variant', 'period', 'solo_sharpe_ratio', 'solo_annual_return', 'solo_max_drawdown', 'solo_avg_turnover',
            'combo_sharpe_ratio', 'round5_sharpe_ratio', 'corr_with_round5']
    print("\n接入默认组合机制（含成本、资金费、平滑）:")
    print(ens[cols].round(3).to_string(index=False))
    decision = decide(ens)
    (OUT / "decision.md").write_text(decision + "\n")
    print("\n" + decision)
    print(f"\n总用时 {time.time() - t0:.0f}s，结果在 {OUT}")


if __name__ == "__main__":
    main()
