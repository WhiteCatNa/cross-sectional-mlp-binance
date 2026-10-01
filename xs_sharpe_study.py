"""部署一致的夏普损失研究：按预注册设计（results/xs_sharpe/PREREGISTRATION.md）走步训练、评估，并按事先定死的规则决定

    python xs_sharpe_study.py                      # 4 个变体 × 8 个重训时点 × 5 个种子（多进程），写结果
    python xs_sharpe_study.py --quick              # 冒烟：第一个重训时点、1 个种子，不写结果
    python xs_sharpe_study.py --check-consistency  # 固定打分：损失里模拟的逐日净收益 vs LinearSignalEnsemble 部署回测
                                                   # （单族独立与 round5 + 该族两种），不写结果

行情截断在 VAL_END，测试集数据不载入。完整运行输出 results/xs_sharpe/：
    scores_<变体>.csv.gz   走步样本外打分（行 = 决策日，列 = 币）
    diagnostics.csv        秩相关、前后 30% 多空毛收益（xs_nn_study.diagnostics 口径，无成本）
    ensemble.csv           接入组合机制后的净收益：独立、round5 + 该族、round5 本身；deploy 列为 linear / rank
    training.csv           每次训练的样本数、早停步数与内部验证损失
    decision.md            按预注册规则的选择与采用结论，附早停步数分布与解读注意事项
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

import config_rl as config
from ensemble_strategy import DEFAULT_CONFIG, RESEARCH_TARGET_VOL, ROUND5, Ensemble, metrics
from universe import DynamicMarket
from xs_features import build_panel
import xs_models
import xs_nn_study
from xs_nn_study import PERIODS, REFITS, expected_max_sharpe, predict_rows, to_signal
import xs_sharpe
from xs_sharpe import VARIANTS, LinearSignalEnsemble

OUT = config.RESULTS_DIR / "xs_sharpe"
ORIG = config.RESULTS_DIR / "xs_nn" / "scores_sharpe_net_h1.csv.gz"     # 上次的 sharpe_net_h1 走步打分（诊断用）
SEEDS = 5
N_TESTS = 13          # 累计多重检验：上次 xs_nn 的 9 个学习变体 + 本次 4 个

_S = {}


def _init(state):
    _S.update(state)
    torch.set_num_threads(1)


def _job(args):
    variant, i, seed = args
    p, trade, cov, r5 = _S['p'], _S['trade'], _S['cov'], _S['r5']
    refit = REFITS[i]
    tr, va = xs_sharpe.split_rows_min(p, refit, 1)
    assert (p.label_end[1][np.r_[tr, va]] <= refit).all()       # 只用标签在重训时点之前完全可知的日期
    t0 = time.time()
    fit = xs_sharpe.fit_variant(variant, xs_sharpe.block(p, trade, cov, tr, r5),
                                xs_sharpe.block(p, trade, cov, va, r5), seed=seed)
    rows = predict_rows(p, i)
    return variant, i, seed, rows, fit(p.X[rows], p.mask[rows]), dict(fit.info, n_tr=len(tr), n_va=len(va),
                                                                       sec=time.time() - t0)


def walk_forward(state, variants, n_refits: int, seeds: int, workers: int):
    from concurrent.futures import ProcessPoolExecutor
    p = state['p']
    jobs = [(v, i, s) for v in variants for i in range(n_refits) for s in range(seeds)]
    jobs.sort(key=lambda j: -j[1])                       # 训练集大的（后面的重训时点）先派，尾部等待更短
    preds, info = {}, []
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(state,)) as ex:
        for k, (v, i, s, rows, pred, inf) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            preds.setdefault((v, i), (rows, []))[1].append(pred)
            info.append({'variant': v, 'refit': f"{REFITS[i]:%Y-%m-%d}", 'seed': s, **inf})
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} 个训练完成（已用 {time.time() - t0:.0f}s）", flush=True)
    scores = {v: np.full(p.mask.shape, np.nan) for v in variants}
    for (v, i), (rows, ps) in preds.items():
        scores[v][rows] = xs_models.ensemble_scores(ps)
    return scores, pd.DataFrame(info).sort_values(['variant', 'refit', 'seed'])


def load_orig(p) -> np.ndarray:
    """上次 sharpe_net_h1 的走步打分，对齐到当前面板（日期 × 币）"""
    df = pd.read_csv(ORIG, index_col=0, parse_dates=True)
    return df.reindex(index=p.timestamps, columns=p.symbols).values.astype(float)


# ---------------------------------------------------------------- 组合评估
def ensemble_eval(m, name, signal, cls, deploy: str, base_runs: dict) -> list:
    """与 xs_nn_study.ensemble_eval 相同的指标与口径，部署类可选（Ensemble = rank 30%，LinearSignalEnsemble = 线性）"""
    rows = []
    for period, span in PERIODS.items():
        tv = RESEARCH_TARGET_VOL
        solo = cls(m, target_vol=tv, budget={'xs': 1}, signals={'xs': signal}).run(span)
        combo = cls(m, target_vol=tv, budget={**ROUND5, 'xs': 1}, signals={'xs': signal}).run(span)
        if period not in base_runs:
            base_runs[period] = Ensemble(m, target_vol=tv).run(span)
        base = base_runs[period]
        rs, rb = solo['net'].values, base['net'].values
        row = {'variant': name, 'deploy': deploy, 'period': period}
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


def decide(ens: pd.DataFrame, n_tests: int = N_TESTS) -> str:
    """xs_nn_study.decide 的结构，候选为本次的 4 个变体，多重检验门槛按累计 n_tests 个变体"""
    learned = ens[ens.variant.isin(list(VARIANTS))]
    tr = learned[learned.period == 'train_oos'].set_index('variant')
    va = learned[learned.period == 'val'].set_index('variant')
    best = tr['solo_sharpe_ratio'].idxmax()
    bar = expected_max_sharpe(n_tests, tr.loc[best, 'years'])
    checks = [
        ('a. 验证期独立净夏普 > 0', va.loc[best, 'solo_sharpe_ratio'] > 0,
         f"{va.loc[best, 'solo_sharpe_ratio']:.2f}"),
        ('b1. 训练期样本外：round5 + 该族 > round5', tr.loc[best, 'combo_sharpe_ratio'] > tr.loc[best, 'round5_sharpe_ratio'],
         f"{tr.loc[best, 'combo_sharpe_ratio']:.2f} vs {tr.loc[best, 'round5_sharpe_ratio']:.2f}"),
        ('b2. 验证期：round5 + 该族 > round5', va.loc[best, 'combo_sharpe_ratio'] > va.loc[best, 'round5_sharpe_ratio'],
         f"{va.loc[best, 'combo_sharpe_ratio']:.2f} vs {va.loc[best, 'round5_sharpe_ratio']:.2f}"),
        (f'c. 训练期样本外独立净夏普 > {n_tests} 个零能力策略的期望最大夏普', tr.loc[best, 'solo_sharpe_ratio'] > bar,
         f"{tr.loc[best, 'solo_sharpe_ratio']:.2f} vs {bar:.2f}"),
    ]
    adopt = all(ok for _, ok, _ in checks)
    lines = ["# 预注册规则下的结论", "",
             f"按训练期样本外独立净夏普选出：**{best}**（{tr.loc[best, 'solo_sharpe_ratio']:.2f}，线性部署）", "",
             "| 条件 | 结果 | 数值 |", "|---|---|---|"]
    lines += [f"| {name} | {'✓' if ok else '✗'} | {val} |" for name, ok, val in checks]
    lines += ["", f"结论：**{'采用' if adopt else '不采用'}**" +
              ("（只成为前向跟踪候选，不改生产配置）" if adopt else "（至少一条不满足）")]
    return "\n".join(lines)


def interpretation_notes(info: pd.DataFrame) -> str:
    """decision.md 的附注（预注册变更记录 1）：早停步数分布与解读结论时的局限，不影响上面的判定"""
    q = info.groupby('variant')['best_step'].describe(percentiles=[0.1, 0.5, 0.9])
    q['≤20 步的比例'] = info.groupby('variant')['best_step'].apply(lambda x: (x <= 20).mean())
    lines = ["", "## 解读注意（不影响判定）", "",
             "早停步数（每个变体 × 重训时点 × 种子一次训练；内部验证段 90 天的年化夏普标准误约 2.0，"
             "早停很早的种子接近初始化网络）：", "",
             "| 变体 | 次数 | 均值 | p10 | 中位数 | p90 | ≤20 步的比例 |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {v} | {r['count']:.0f} | {r['mean']:.0f} | {r['10%']:.0f} | {r['50%']:.0f} | {r['90%']:.0f} | "
              f"{r['≤20 步的比例']:.0%} |" for v, r in q.iterrows()]
    lines += ["",
              "- sharpe_lin 不做 vol-scaling，是\"不模拟部署缩放\"的消融对照：它的训练目标与部署净收益的逐日相关约 0.93~0.97"
              "（其余变体约 0.999），它的胜负不能归因到\"部署一致\"。",
              "- 若结论是不采用，分不清是部署口径的问题还是早停噪声（见上表）造成的。",
              "- 验证期不是干净的留出集：研究动机来自上次在验证期的失败，运行前也已看到一致性检查与冒烟诊断的数字"
              "（见预注册变更记录 1）。"]
    return "\n".join(lines)


# ---------------------------------------------------------------- 损失模拟 vs 部署回测
def _sharpe(x) -> float:
    return float(x.mean() / x.std() * np.sqrt(365))


def consistency(m, p, trade, cov, score: np.ndarray, name: str, band: float = None) -> list:
    """固定打分 score [B, N]：每个评估区间上，LinearSignalEnsemble(budget={'xs': 1}) 部署回测的逐日净收益
    vs 损失里模拟的逐日净收益（同一批决策日、同一起点 exec_0 = w_0）。
    模拟两种：vs = 按当期协方差缩放到 RESEARCH_TARGET_VOL（与部署的单族独立运行同尺度），lin = 不缩放（只看相关）"""
    kw = {} if band is None else {'band': band}
    rows = []
    for period, span in PERIODS.items():
        dep = LinearSignalEnsemble(m, target_vol=RESEARCH_TARGET_VOL, budget={'xs': 1},
                                   signals={'xs': to_signal(m, p, score)}, **kw).run(span)
        pos = _rows(p, dep)
        args = _sim_args(p, trade, cov, score, pos)
        d_net = dep['net'].values
        d_gross = d_net + dep['cost'].values
        row = {'scores': name, 'period': period, 'band': DEFAULT_CONFIG['band'] if band is None else band,
               'days': len(pos),
               'deploy_sharpe': _sharpe(d_net),
               'deploy_turnover': dep['turnover'].mean(), 'deploy_cost_yr': dep['cost'].mean() * 365}
        with torch.no_grad():
            for tag, vt in (('vs', RESEARCH_TARGET_VOL), ('lin', None)):
                net, gross, c, to = (x.double().numpy() for x in xs_sharpe.simulate_net(*args, vol_target=vt,
                                                                                         parts=True))
                row[f'{tag}_corr'] = float(np.corrcoef(net, d_net)[0, 1])
                row[f'{tag}_sim_sharpe'] = _sharpe(net)
                if tag == 'vs':
                    row.update({'vs_gross_corr': float(np.corrcoef(gross, d_gross)[0, 1]),
                                'vs_mean_abs_diff': float(np.abs(net - d_net).mean()),
                                'vs_mean_diff_yr': float((net - d_net).mean() * 365),
                                'vs_sim_turnover': to.mean(), 'vs_sim_cost_yr': c.mean() * 365,
                                'deploy_mean_abs_ret': float(np.abs(d_net).mean())})
        rows.append(row)
    return rows


def consistency_combo(m, p, trade, cov, r5, base, score: np.ndarray, name: str) -> list:
    """sharpe_combo 的目标 vs 部署的 round5 + 该族（LinearSignalEnsemble(budget={**ROUND5, 'xs': 1})，生产不调仓区间）：
    sim = 现在的损失（损失里模拟四族组合）；eqrisk = 变更前的等风险目标 net/std(net) + base/std(base)（只作对照）"""
    rows = []
    for period, span in PERIODS.items():
        dep = LinearSignalEnsemble(m, target_vol=RESEARCH_TARGET_VOL, budget={**ROUND5, 'xs': 1},
                                   signals={'xs': to_signal(m, p, score)}).run(span)
        pos = _rows(p, dep)
        args = _sim_args(p, trade, cov, score, pos)
        d_net = dep['net'].values
        with torch.no_grad():
            net, gross, c, to = (x.double().numpy() for x in xs_sharpe.simulate_net(
                *args, vol_target=xs_sharpe.UNIT_VOL, r5=torch.as_tensor(r5[pos]), parts=True))
            solo = xs_sharpe.simulate_net(*args, vol_target=xs_sharpe.UNIT_VOL).double().numpy()
        b = base[pos]
        eq = solo / solo.std() + b / b.std()
        rows.append({'scores': name, 'period': period, 'days': len(pos), 'deploy_sharpe': _sharpe(d_net),
                     'sim_corr': float(np.corrcoef(net, d_net)[0, 1]), 'sim_sharpe': _sharpe(net),
                     'sim_mean_abs_diff': float(np.abs(net - d_net).mean()),
                     'deploy_turnover': dep['turnover'].mean(), 'sim_turnover': to.mean(),
                     'deploy_cost_yr': dep['cost'].mean() * 365, 'sim_cost_yr': c.mean() * 365,
                     'eqrisk_corr': float(np.corrcoef(eq, d_net)[0, 1]), 'eqrisk_sharpe': _sharpe(eq)})
    return rows


def _rows(p, dep) -> np.ndarray:
    pos = pd.Index(p.timestamps).get_indexer(pd.DatetimeIndex(dep['timestamp']))
    assert (pos >= 0).all() and (np.diff(pos) == 1).all(), "部署决策日应是连续的面板行"
    return pos


def _sim_args(p, trade, cov, score, pos):
    t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
    return t(score[pos]), t(trade[pos], torch.bool), t(p.fwd[1][pos]), t(p.cost[pos]), t(cov[pos])


def check_consistency(m, p, trade, cov, r5, base):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sets = {'orig_sharpe_net_h1': load_orig(p),
                'mom28': np.where(p.mask, p.feature('r_28d'), np.nan)}
    rows, combo = [], []
    for name, s in sets.items():
        for band in (None, 0.0):
            rows += consistency(m, p, trade, cov, s, name, band)
        combo += consistency_combo(m, p, trade, cov, r5, base, s, name)
    return pd.DataFrame(rows), pd.DataFrame(combo)


# ---------------------------------------------------------------- 主流程
def load_market():
    from download import SYMBOLS
    return DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)          # 测试集数据不载入


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='冒烟：第一个重训时点、1 个种子，不写结果')
    ap.add_argument('--check-consistency', action='store_true',
                    help='固定打分：损失模拟的逐日净收益 vs LinearSignalEnsemble 部署回测，不写结果')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    t0 = time.time()
    m = load_market()
    p = build_panel(m)
    trade, cov = xs_sharpe.deploy_context(m, p)
    r5 = xs_sharpe.round5_unit_weights(m, p, trade)
    print(f"面板 {p.X.shape}（决策日 × 币 × 特征），{p.timestamps[0]:%Y-%m-%d} ~ {p.timestamps[-1]:%Y-%m-%d}；"
          f"可交易（mask ∩ E）{trade.sum()} / mask {p.mask.sum()}，用时 {time.time() - t0:.1f}s")
    pd.set_option('display.width', 240)

    if args.check_consistency:
        res, combo = check_consistency(m, p, trade, cov, r5, xs_sharpe.round5_returns(m, p, config.VAL_END))
        print("\n损失模拟 vs LinearSignalEnsemble(budget={'xs': 1}) 部署回测（逐日净收益）:")
        print(res.round(4).to_string(index=False))
        print("\ncombo 损失模拟 vs LinearSignalEnsemble(budget={**ROUND5, 'xs': 1}) 部署回测（逐日净收益，生产不调仓区间）:")
        print(combo.round(4).to_string(index=False))
        return

    state = {'p': p, 'trade': trade, 'cov': cov, 'r5': r5}
    n_refits = 1 if args.quick else len(REFITS)
    seeds = 1 if args.quick else SEEDS
    print(f"走步训练：{len(VARIANTS)} 个变体 × {n_refits} 个重训时点 × {seeds} 个种子，{args.workers} 个进程")
    scores, info = walk_forward(state, list(VARIANTS), n_refits, seeds, args.workers)
    print("\n训练记录（早停的步数与内部验证损失）:")
    print(info.round(3).to_string(index=False) if args.quick else
          info.groupby(['variant', 'refit'])[['n_tr', 'n_va', 'best_step', 'best_val', 'sec']].mean().round(2).to_string())

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        orig = load_orig(p)
    diag_scores = {**scores, 'orig_sharpe_net_h1': orig}
    diag = pd.DataFrame([r for name, s in diag_scores.items() for r in xs_nn_study.diagnostics(p, name, s)])
    print("\n诊断（xs_nn_study.diagnostics 口径，无成本）:")
    print(diag.round(3).to_string(index=False))
    if args.quick:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    for name, s in scores.items():
        pd.DataFrame(s, index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_{name}.csv.gz")
    info.to_csv(OUT / "training.csv", index=False)
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    base_runs = {}
    ens_rows = [r for name, s in scores.items()
                for r in ensemble_eval(m, name, to_signal(m, p, s), LinearSignalEnsemble, 'linear', base_runs)]
    ens_rows += ensemble_eval(m, 'orig_rank', to_signal(m, p, orig), Ensemble, 'rank', base_runs)
    ens_rows += ensemble_eval(m, 'orig_linear', to_signal(m, p, orig), LinearSignalEnsemble, 'linear', base_runs)
    ens = pd.DataFrame(ens_rows)
    ens.to_csv(OUT / "ensemble.csv", index=False)
    cols = ['variant', 'deploy', 'period', 'solo_sharpe_ratio', 'solo_annual_return', 'solo_max_drawdown',
            'solo_avg_turnover', 'solo_cost_per_year', 'combo_sharpe_ratio', 'round5_sharpe_ratio', 'corr_with_round5']
    print("\n接入组合机制（含成本、资金费、平滑、不调仓区间）:")
    print(ens[cols].round(3).to_string(index=False))
    decision = decide(ens) + "\n" + interpretation_notes(info)
    (OUT / "decision.md").write_text(decision + "\n")
    print("\n" + decision)
    print(f"\n总用时 {time.time() - t0:.0f}s，结果在 {OUT}")


if __name__ == "__main__":
    main()
