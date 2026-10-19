"""STEC + TFT（以及通过补充规则的 combo3）的前向跟踪（计划见 results/xs_seq2seq/PREREGISTRATION.md 的"前向检验计划"）

    python update_data.py --no-tradfi     # 先刷新 data_live/（含溢价指数与持仓量）
    python xs_seq_forward.py              # 首次运行会训练并存盘模型（stec_tft 5 个种子，约 10~20 分钟），之后直接读取

模型只用前向起点之前已知的标签训练一次，存到 models/xs_seq_forward/，前向期间冻结不重训。
满 180 天之前只记录、不做决定。输出 results/xs_seq2seq/forward/。
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from accounting import BAR
from download import SYMBOLS
from ensemble_strategy import Ensemble, metrics
from forward_test import FORWARD_START, LIVE
from universe import DynamicMarket
from xs_features import build_panel
import xs_models
from xs_nn_study import split_rows, to_signal
from xs_seq import HORIZON, path_returns, step_features
import xs_seq_models
from xs_seq_study import OUT as SEQ_OUT, SEEDS, STUDY_TV, zscore_paths

OUT = SEQ_OUT / "forward"
MODEL_DIR = Path(__file__).parent / "models" / "xs_seq_forward"
DECIDE_AFTER_DAYS = 180
REPLACE = {'trend': 1, 'carry': 1, 'xs': 1}
COMBO3 = ('stecformer', 'lstm_s2s', 'tft')
_G: dict = {}


def candidates() -> dict:
    """候选 -> 成员模型。stec_tft 已通过预注册规则；combo3 只有在 xs_seq_combo.py 的结论为通过时才加入"""
    out = {'stec_tft': ('stec_tft',)}
    d = SEQ_OUT / "combo" / "decision.md"
    if d.exists() and '采用为前向跟踪候选' in d.read_text():
        out['combo3'] = COMBO3
    return out


def _init(data):
    global _G
    _G = data
    torch.set_num_threads(1)


def _train(args):
    kind, seed, path = args
    predict = xs_seq_models.fit(kind, _G['F'], _G['mask'], _G['Yz'], *_G['split'], seed=seed)
    torch.save(predict.model.state_dict(), path)
    return kind, seed, predict.epochs


def load_predictor(kind, seed, F, mask):
    """读存盘的模型：max_epochs=0 的 fit 只建模型与预测函数，再载入参数（预测函数引用的就是这个模型对象）"""
    predict = xs_seq_models.fit(kind, F, mask, None, np.array([], dtype=int), np.array([], dtype=int),
                                seed=seed, max_epochs=0)
    predict.model.load_state_dict(torch.load(MODEL_DIR / f"{kind}_seed{seed}.pt"))
    predict.model.eval()
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t0 = time.time()
    m = DynamicMarket(SYMBOLS, data_dir=LIVE, extras=True)
    p = build_panel(m)
    F = step_features(p)
    Y, _ = path_returns(m, p.bars)
    Yz = zscore_paths(Y, p.mask)
    cutoff = pd.Timestamp(FORWARD_START) + BAR                          # 研究数据最后一根 K 线的收盘时刻
    cands = candidates()
    kinds = sorted({k for members in cands.values() for k in members})

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(k, s, MODEL_DIR / f"{k}_seed{s}.pt") for k in kinds for s in range(SEEDS)
            if not (MODEL_DIR / f"{k}_seed{s}.pt").exists()]
    if todo:
        split = split_rows(p, cutoff, HORIZON)
        print(f"训练并存盘 {len(todo)} 个模型（训练 {len(split[0])} 天，标签都在 {cutoff} 之前已知）...", flush=True)
        with ProcessPoolExecutor(min(args.workers, len(todo)), initializer=_init,
                                 initargs=({'F': F, 'mask': p.mask, 'Yz': Yz, 'split': split},)) as ex:
            for kind, seed, ep in ex.map(_train, todo):
                print(f"  {kind} 种子 {seed}：{ep} 轮", flush=True)

    rows = np.flatnonzero(p.timestamps >= cutoff)
    scores = {}
    for k in kinds:
        preds = [load_predictor(k, s, F, p.mask)(rows) for s in range(SEEDS)]
        sc = np.full(p.mask.shape, np.nan)
        sc[rows] = xs_models.ensemble_scores(preds)
        scores[k] = sc

    span = (FORWARD_START, None)
    base = Ensemble(m, target_vol=STUDY_TV).run(span)
    if base.empty:
        print("前向区间还没有完整的持有期")
        return
    daily, report = {'timestamp': base['timestamp'], 'round5': base['net'].values}, []
    mb = metrics(base)
    report.append({'candidate': 'round5', 'usage': '对照', 'cum_return': (1 + base['net']).prod() - 1,
                   'max_drawdown': mb['max_drawdown'], 'sharpe_ratio': mb['sharpe_ratio'], 'avg_turnover': mb['avg_turnover']})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, members in cands.items():
        sc = scores[members[0]] if len(members) == 1 else xs_models.ensemble_scores([scores[k] for k in members])
        sig = to_signal(m, p, sc)
        pd.Series(sc[rows[-1]], index=m.symbols).dropna().sort_values().rename('score').to_csv(
            OUT / f"latest_scores_{name}.csv")
        for usage, budget in (('单独', {'xs': 1}), ('替换 xsmom', REPLACE)):
            df = Ensemble(m, target_vol=STUDY_TV, budget=budget, signals={'xs': sig}).run(span)
            daily[f'{name}|{usage}'] = df['net'].values
            mt = metrics(df)
            report.append({'candidate': name, 'usage': usage, 'cum_return': (1 + df['net']).prod() - 1,
                           'max_drawdown': mt['max_drawdown'], 'sharpe_ratio': mt['sharpe_ratio'],
                           'avg_turnover': mt['avg_turnover']})
    days = len(base)
    rep = pd.DataFrame(report)
    rep.insert(0, 'days', days)
    rep.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "daily_returns.csv", index=False)

    end = base['timestamp'].iloc[-1] + pd.Timedelta('1D')
    print(f"前向区间 {base['timestamp'].iloc[0]:%Y-%m-%d} ~ {end:%Y-%m-%d}（{days} 天），目标波动 {STUDY_TV:.1%}")
    fmt = rep.copy()
    for c in ('cum_return', 'max_drawdown'):
        fmt[c] = fmt[c].map('{:+.2%}'.format)
    for c in ('sharpe_ratio', 'avg_turnover'):
        fmt[c] = fmt[c].map('{:.2f}'.format)
    print(fmt.to_string(index=False))
    if days < DECIDE_AFTER_DAYS:
        print(f"\n只记录、不做决定：满 {DECIDE_AFTER_DAYS} 天才按预注册规则判断（还差 {DECIDE_AFTER_DAYS - days} 天）。"
              f"{days} 天样本的夏普标准误约 ±{np.sqrt(365 / days):.1f}")
    else:
        for name in cands:
            r = rep[(rep.candidate == name) & (rep.usage == '替换 xsmom')].iloc[0]
            b = rep[rep.candidate == 'round5'].iloc[0]
            ok = (r.sharpe_ratio > b.sharpe_ratio, abs(r.max_drawdown) <= abs(b.max_drawdown), r.cum_return > 0)
            print(f"{name}：夏普 {'✓' if ok[0] else '✗'}  回撤 {'✓' if ok[1] else '✗'}  累计收益 {'✓' if ok[2] else '✗'} -> "
                  f"{'作为生产配置的正式候选（写采用说明后再改）' if all(ok) else '保持 round5'}")
    print(f"\n用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
