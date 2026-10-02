"""纯 Stecformer + seq2seq + TFT 合成（设计与判定见 results/xs_seq2seq/PREREGISTRATION_combo.md）

    python xs_seq_combo.py            # 走步训练 stecformer（8 个重训时点 × 5 个种子），再与已有的 lstm_s2s、tft 打分合成并评估
    python xs_seq_combo.py --timing   # 只训练 stecformer 最后一个重训时点的 1 个种子，报告用时，不做任何评估

lstm_s2s、tft、stec_tft 的打分读自 xs_seq_study.py 写下的 results/xs_seq2seq/scores_*.csv.gz（不重训）。
行情截断在 VAL_END，测试集不载入。输出 results/xs_seq2seq/combo/。
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from ensemble_strategy import Ensemble
import xs_models
import xs_nn_study
from xs_nn_study import PERIODS, REFITS, to_signal
from xs_seq_study import OUT as SEQ_OUT, SEEDS, STUDY_TV, decide, horizon_ic, portfolio, prepare, stats, walk_forward
import xs_seq_models

OUT = SEQ_OUT / "combo"
NEW = 'stecformer'
COMBO3 = ('stecformer', 'lstm_s2s', 'tft')            # 预注册的合成（判定只针对它）
COMBO4 = COMBO3 + ('stec_tft',)                        # 只作参考


def load_scores(p, names) -> dict:
    out = {}
    for v in names:
        df = pd.read_csv(SEQ_OUT / f"scores_{v}.csv.gz", index_col=0, parse_dates=True)
        assert (df.index == p.timestamps).all() and list(df.columns) == p.symbols, v
        out[v] = df.values
    return out


def references(m, p) -> pd.DataFrame:
    """不参与判定的参考：只留趋势 + 套利；用简单低波动因子替换横截面动量"""
    lowvol = to_signal(m, p, np.where(p.mask, -p.feature('vol_28'), np.nan))
    rows = []
    for period, span in PERIODS.items():
        rows.append({'variant': '趋势+套利', 'usage': '参考', 'period': period,
                     **stats(Ensemble(m, target_vol=STUDY_TV, budget={'trend': 1, 'carry': 1}).run(span))})
        rows.append({'variant': '低波动因子', 'usage': '替换 xsmom', 'period': period,
                     **stats(Ensemble(m, target_vol=STUDY_TV, budget={'trend': 1, 'carry': 1, 'xs': 1},
                                      signals={'xs': lowvol}).run(span))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--timing', action='store_true', help='只训练 stecformer 最后一个重训时点的 1 个种子并报告用时')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t0 = time.time()
    m, p, Y, data = prepare()
    if args.timing:
        i = len(REFITS) - 1
        t1 = time.time()
        import torch
        torch.set_num_threads(1)
        predict = xs_seq_models.fit(NEW, data['F'], data['mask'], data['Yz'], *data['splits'][i], seed=0)
        print(f"stecformer 最后一个重训时点（训练 {len(data['splits'][i][0])} 天）：{predict.epochs} 轮，"
              f"用时 {time.time() - t1:.0f}s，参数 {xs_seq_models.n_params(predict.model)}")
        return

    jobs = sorted([(NEW, i, s) for i in range(len(REFITS)) for s in range(SEEDS)], key=lambda j: -j[1])
    print(f"走步训练 stecformer：{len(REFITS)} 个重训时点 × {SEEDS} 个种子 = {len(jobs)} 次，{args.workers} 个进程")
    scores, paths, epochs = walk_forward(data, jobs, args.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores[NEW], index=p.timestamps, columns=p.symbols).to_csv(SEQ_OUT / f"scores_{NEW}.csv.gz")
    epochs.to_csv(OUT / "epochs_stecformer.csv", index=False)

    scores.update(load_scores(p, ('lstm_s2s', 'tft', 'stec_tft')))
    scores['combo3'] = xs_models.ensemble_scores([scores[v] for v in COMBO3])
    scores['combo4'] = xs_models.ensemble_scores([scores[v] for v in COMBO4])
    show = (NEW, 'combo3', 'combo4')
    diag = pd.DataFrame([r for v in show for r in xs_nn_study.diagnostics(p, v, scores[v])])
    hic = pd.DataFrame(horizon_ic(p, Y, NEW, paths[NEW]))
    port = pd.concat([portfolio(m, p, {v: scores[v] for v in show}), references(m, p)], ignore_index=True)
    corr = pd.DataFrame({v: [np.nanmean(xs_models.daily_rank_ic(scores[v], scores[w], p.mask)) for w in COMBO4]
                         for v in COMBO4}, index=COMBO4)
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    hic.to_csv(OUT / "horizon_ic_stecformer.csv", index=False)
    port.to_csv(OUT / "portfolio.csv", index=False)
    corr.to_csv(OUT / "score_rank_corr.csv")
    decision = decide(port, 'combo3')
    (OUT / "decision.md").write_text(decision + "\n")

    pd.set_option('display.width', 220)
    print("\n诊断（无成本）:")
    print(diag.round(3).to_string(index=False))
    print("\nstecformer 各预测期的秩相关:")
    print(hic.round(3).to_string(index=False))
    print("\n四个模型打分之间的逐日秩相关（均值）:")
    print(corr.round(2).to_string())
    print(f"\n组合（生产配置，目标波动 {STUDY_TV:.1%}，含成本与资金费）:")
    print(port.round(3).to_string(index=False))
    print("\n训练轮数（早停）:", epochs['epochs'].describe()[['mean', 'min', 'max']].round(1).to_dict())
    print("\n" + decision)
    print(f"\n总用时 {time.time() - t0:.0f}s，结果在 {OUT}")


if __name__ == "__main__":
    main()
