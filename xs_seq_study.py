"""STEC + TFT 横截面研究：按预注册设计（results/xs_seq2seq/PREREGISTRATION.md）走步训练、评估并按事先定死的规则判断

    python xs_seq_study.py            # 3 个变体 × 8 个重训时点 × 5 个种子（多进程）
    python xs_seq_study.py --timing   # 只训练 stec_tft 在最后一个重训时点的 1 个种子，报告用时，不做任何评估

行情截断在 VAL_END，测试集数据不载入。用模型打分取代 round5 里的横截面动量族（趋势 1 + 套利 1 + 模型 1），
组合机制为生产配置（目标波动在本研究中固定为 4.5%）。输出 results/xs_seq2seq/：
    scores_<变体>.csv.gz   走步样本外打分（行 = 决策日，列 = 币）
    diagnostics.csv        秩相关、前后 30% 多空毛收益（无成本）
    horizon_ic.csv         7 个预测期各自的秩相关
    portfolio.csv          独立运行、替换横截面动量族后的组合，以及 round5 和横截面动量族独立运行
    decision.md            按预注册规则的结论
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config_rl as config
from ensemble_strategy import Ensemble, metrics
from universe import DynamicMarket
from xs_features import build_panel
import xs_models
import xs_nn_study
from xs_nn_study import PERIODS, REFITS, predict_rows, split_rows, to_signal
from xs_seq import HORIZON, SEQ_LEN, path_returns, step_features
import xs_seq_models

OUT = config.RESULTS_DIR / "xs_seq2seq"
STUDY_TV = 0.045                      # 生产配置的目标波动，显式固定，以后改默认值不影响这里记录的结果
VARIANTS = ('lstm_s2s', 'tft', 'stec_tft')   # 第一轮预注册的三个变体（stecformer 见 xs_seq_combo.py）
PRIMARY = 'stec_tft'                  # 唯一参与采用判断的变体；其余是消融对照
SEEDS = 5
REPLACE = {'trend': 1, 'carry': 1, 'xs': 1}
_G: dict = {}


def zscore_paths(Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """每个预测期在当天可交易且标签有效的币上做横截面 z 分数（截断 ±3），无效处为 NaN"""
    return np.stack([xs_models.xs_zscore(Y[:, :, h], mask & np.isfinite(Y[:, :, h])) for h in range(Y.shape[2])],
                    axis=2)


def _init(data):
    global _G
    _G = data
    import torch
    torch.set_num_threads(1)


def _job(args):
    kind, i, seed = args
    tr, va = _G['splits'][i]
    t0 = time.time()
    predict = xs_seq_models.fit(kind, _G['F'], _G['mask'], _G['Yz'], tr, va, seed=seed)
    rows = _G['pred_rows'][i]
    scores, path = predict(rows, return_path=True)
    return kind, i, seed, rows, scores, path, predict.epochs, time.time() - t0


def walk_forward(data: dict, jobs: list, workers: int):
    B, N = data['mask'].shape
    variants = list(dict.fromkeys(j[0] for j in jobs))
    preds = {}
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data,)) as ex:
        for k, (kind, i, seed, rows, scores, path, epochs, sec) in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            preds.setdefault((kind, i), (rows, [], [], []))
            preds[(kind, i)][1].append(scores)
            preds[(kind, i)][2].append(path)
            preds[(kind, i)][3].append(epochs)
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} 个训练完成（已用 {time.time() - t0:.0f}s）", flush=True)
    scores = {v: np.full((B, N), np.nan) for v in variants}
    paths = {v: np.full((B, N, HORIZON), np.nan) for v in variants}
    epochs = []
    for (kind, i), (rows, sc, pa, ep) in preds.items():
        scores[kind][rows] = xs_models.ensemble_scores(sc)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            paths[kind][rows] = np.nanmean(np.stack(pa), axis=0)
        epochs += [{'variant': kind, 'refit': str(REFITS[i].date()), 'epochs': e} for e in ep]
    return scores, paths, pd.DataFrame(epochs)


def horizon_ic(p, Y, name, path) -> list:
    rows = []
    for period, (lo, hi) in PERIODS.items():
        sel = np.asarray((p.timestamps >= pd.Timestamp(lo)) & (p.timestamps < pd.Timestamp(hi)))
        row = {'variant': name, 'period': period}
        for h in range(HORIZON):
            ic = xs_models.daily_rank_ic(path[sel, :, h], Y[sel, :, h], p.mask[sel])
            row[f'ic_h{h + 1}'] = np.nanmean(ic)
        rows.append(row)
    return rows


def stats(df: pd.DataFrame) -> dict:
    mt = metrics(df)
    return {'sharpe': mt['sharpe_ratio'], 'annual': mt['annual_return'], 'mdd': mt['max_drawdown'],
            'vol': mt['volatility'], 'turnover': mt['avg_turnover'], 'dd_per_vol': -mt['max_drawdown'] / mt['volatility']}


def portfolio(m, p, scores: dict) -> pd.DataFrame:
    rows = []
    for period, span in PERIODS.items():
        base = {'round5': Ensemble(m, target_vol=STUDY_TV).run(span),
                'xsmom 独立': Ensemble(m, target_vol=STUDY_TV, budget={'xsmom': 1}).run(span)}
        for name, df in base.items():
            rows.append({'variant': name, 'usage': '对照', 'period': period, **stats(df)})
        for v, s in scores.items():
            sig = to_signal(m, p, s)
            for usage, budget in (('独立', {'xs': 1}), ('替换 xsmom', REPLACE)):
                df = Ensemble(m, target_vol=STUDY_TV, budget=budget, signals={'xs': sig}).run(span)
                rows.append({'variant': v, 'usage': usage, 'period': period, **stats(df)})
    return pd.DataFrame(rows)


def decide(port: pd.DataFrame, primary: str = PRIMARY) -> str:
    """预注册的七条判定（只对 primary 一个信号）"""
    get = lambda v, u, per, k: float(port[(port.variant == v) & (port.usage == u) & (port.period == per)][k].iloc[0])
    checks = []
    for per, label in (('train_oos', '训练期样本外'), ('val', '验证期')):
        solo, xm = get(primary, '独立', per, 'sharpe'), get('xsmom 独立', '对照', per, 'sharpe')
        checks.append((f'{label}独立净夏普 > max(横截面动量族, 0)', solo > max(xm, 0.0), f'{solo:.2f} vs {xm:.2f}'))
    for per, label in (('train_oos', '训练期样本外'), ('val', '验证期')):
        r, b = get(primary, '替换 xsmom', per, 'sharpe'), get('round5', '对照', per, 'sharpe')
        checks.append((f'{label}：替换后组合夏普 > round5', r > b, f'{r:.2f} vs {b:.2f}'))
    for per, label in (('train_oos', '训练期样本外'), ('val', '验证期')):
        dd = get(primary, '替换 xsmom', per, 'mdd')
        checks.append((f'{label}：替换后最大回撤 ≤ 8%', abs(dd) <= 0.08, f'{dd:.1%}'))
    r, b = get(primary, '替换 xsmom', 'train_oos', 'dd_per_vol'), get('round5', '对照', 'train_oos', 'dd_per_vol')
    checks.append(('训练期样本外：替换后 回撤/波动 ≤ round5', r <= b, f'{r:.2f} vs {b:.2f}'))
    adopt = all(ok for _, ok, _ in checks)
    lines = [f"# 预注册规则下的结论（只判断 {primary}）", "", "| 条件 | 结果 | 数值 |", "|---|---|---|"]
    lines += [f"| {n} | {'✓' if ok else '✗'} | {v} |" for n, ok, v in checks]
    lines += ["", f"结论：**{'采用为前向跟踪候选' if adopt else '不采用'}**" +
              ("（满 180 天再判断，之前不改生产配置）" if adopt else "（至少一条不满足）")]
    return "\n".join(lines)


def prepare():
    """载入行情（截断在 VAL_END）并准备走步所需的全部数组"""
    from download import SYMBOLS
    m = DynamicMarket(SYMBOLS, end=config.VAL_END, extras=True)
    p = build_panel(m)
    F = step_features(p)
    Y, known = path_returns(m, p.bars)
    assert (known.isna() == p.label_end[7].isna()).all() and (known.dropna() == p.label_end[7].dropna()).all()
    Yz = zscore_paths(Y, p.mask)
    splits = [split_rows(p, r, HORIZON) for r in REFITS]
    pred_rows = [predict_rows(p, i) for i in range(len(REFITS))]
    data = {'F': F, 'mask': p.mask, 'Yz': Yz, 'splits': splits, 'pred_rows': pred_rows}
    return m, p, Y, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--timing', action='store_true', help='只训练 stec_tft 最后一个重训时点的 1 个种子并报告用时')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    t0 = time.time()
    m, p, Y, data = prepare()
    F, Yz, splits = data['F'], data['Yz'], data['splits']
    print(f"序列输入 {F.shape}（决策日 × 币 × 通道），每条序列 {SEQ_LEN} 步，预测未来 {HORIZON} 天；用时 {time.time() - t0:.1f}s")

    if args.timing:
        _init(data)
        i = len(REFITS) - 1
        t1 = time.time()
        predict = xs_seq_models.fit(PRIMARY, F, p.mask, Yz, *splits[i], seed=0)
        print(f"stec_tft 最后一个重训时点（训练 {len(splits[i][0])} 天、内部验证 {len(splits[i][1])} 天）："
              f"{predict.epochs} 轮，用时 {time.time() - t1:.0f}s，参数 {xs_seq_models.n_params(predict.model)}")
        return

    jobs = [(v, i, s) for v in VARIANTS for i in range(len(REFITS)) for s in range(SEEDS)]
    jobs.sort(key=lambda j: (-VARIANTS.index(j[0]), -j[1]))               # 慢的（stec_tft、靠后的重训时点）先派
    print(f"走步训练：{len(VARIANTS)} 个变体 × {len(REFITS)} 个重训时点 × {SEEDS} 个种子 = {len(jobs)} 次，{args.workers} 个进程")
    scores, paths, epochs = walk_forward(data, jobs, args.workers)

    diag = pd.DataFrame([r for v in VARIANTS for r in xs_nn_study.diagnostics(p, v, scores[v])])
    hic = pd.DataFrame([r for v in VARIANTS for r in horizon_ic(p, Y, v, paths[v])])
    port = portfolio(m, p, scores)
    OUT.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        pd.DataFrame(scores[v], index=p.timestamps, columns=p.symbols).to_csv(OUT / f"scores_{v}.csv.gz")
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    hic.to_csv(OUT / "horizon_ic.csv", index=False)
    port.to_csv(OUT / "portfolio.csv", index=False)
    epochs.to_csv(OUT / "epochs.csv", index=False)
    decision = decide(port)
    (OUT / "decision.md").write_text(decision + "\n")

    pd.set_option('display.width', 220)
    print("\n诊断（无成本）:")
    print(diag.round(3).to_string(index=False))
    print("\n各预测期的秩相关:")
    print(hic.round(3).to_string(index=False))
    print(f"\n组合（生产配置，目标波动 {STUDY_TV:.1%}，含成本与资金费）:")
    print(port.round(3).to_string(index=False))
    print("\n训练轮数（早停）:", epochs.groupby('variant')['epochs'].describe()[['mean', 'min', 'max']].round(1).to_dict('index'))
    print("\n" + decision)
    print(f"\n总用时 {time.time() - t0:.0f}s，结果在 {OUT}")


if __name__ == "__main__":
    main()
