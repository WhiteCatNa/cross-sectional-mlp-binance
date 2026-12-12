"""币池 A/B：原来固定的 60 个币 vs 按时点的动态前 60（universe_rule.py），同 5 个神经网络、同种子、同数据

    python ab_universe.py train --data data_universe --seeds 5     # 走步重训（可断点续跑，模型存 results/universe/ab/）
    python ab_universe.py report --data data_universe --seeds 5    # 回测并写 results/universe/ab/ab.csv

两个币池用同一份数据目录（data_universe，全币种归档）、同样的实盘口径（每日文件数据滞后 2 天）、
同样的重训时点（2022-01 起每 6 个月）、同样的种子和成品组合方式（nn_ew_live.CONFIG：TFT 2 倍、目标波动 5%）。
唯一的区别：A 只在 download.SYMBOLS 的 60 个币里选，B 每月按 universe_rule 的名单选。
行情截断在 VAL_END，测试集不载入（测试集已在 2026-10-13 用过）。
采用标准（事先定好，见 /mnt/project-files/数据补齐/币池方案.md）：B 的训练期和验证期夏普都不比 A 低 0.2 以上，且可交易币明显更多。
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config_rl as config
import nn_ew_live as live
import universe
from nn_ew_backtest import backtest
from ensemble_strategy import metrics
from universe import DynamicMarket
from universe_rule import load_members, monthly_members, daily_quote_volume

OUT = config.RESULTS_DIR / "universe" / "ab"
REFITS = pd.date_range("2022-01-01", config.VAL_END, freq="6MS")
PERIODS = {'train': ("2022-01-01", config.TRAIN_END), 'val': (config.TRAIN_END, config.VAL_END)}
LAG = live.CONFIG['extras_lag_days']


def members_for(data: Path) -> pd.DataFrame:
    f = config.RESULTS_DIR / "universe" / "members.csv"
    if f.exists():
        return load_members(f)
    mem = monthly_members(daily_quote_volume(data))
    f.parent.mkdir(parents=True, exist_ok=True)
    mem.to_csv(f, index=False)
    return mem


def market(arm: str, data: Path):
    universe.EXTRAS_LAG_DAYS = LAG
    if arm == 'A':
        from download import SYMBOLS
        return DynamicMarket(SYMBOLS, data_dir=data, end=config.VAL_END, extras=True, extras_lag_days=LAG)
    mem = members_for(data)
    return DynamicMarket(sorted(mem.symbol.unique()), data_dir=data, end=config.VAL_END, extras=True,
                         extras_lag_days=LAG, members=mem)


def setup(arm: str, data: Path):
    from xs_features import build_panel
    t0 = time.time()
    m = market(arm, data)
    p = build_panel(m)
    F, Yz = live.seq_inputs(m, p)
    print(f"{arm}：{m.N} 个币，{len(p.timestamps)} 个决策日，每日可交易 {p.mask.sum(1)[p.mask.sum(1) > 0].mean():.1f} 个"
          f"（{time.time() - t0:.0f}s）", flush=True)
    return m, p, F, Yz


def cmd_train(a):
    for arm in a.arms:
        m, p, F, Yz = setup(arm, Path(a.data))
        paths = live.Paths(OUT / arm)
        for refit in REFITS:
            live.ensure_models(m, p, refit, paths, a.workers, F, Yz, seeds=range(a.seeds))


def scores(m, p, F, arm, seeds) -> dict:
    """走步样本外打分 {模型: [T, N]}：每个重训时点的模型只给 [该时点, 下个时点) 的决策日打分"""
    import torch
    import xs_models
    import xs_seq_models
    paths = live.Paths(OUT / arm)
    out = {n: np.full((len(p.timestamps), m.N), np.nan) for n in live.MODELS}
    ts = pd.DatetimeIndex(p.timestamps)
    for i, refit in enumerate(REFITS):
        hi = REFITS[i + 1] if i + 1 < len(REFITS) else pd.Timestamp.max
        rows = np.flatnonzero((ts >= refit) & (ts < hi))
        if not len(rows):
            continue
        for n in live.MODELS:
            preds = []
            for s in seeds:
                model = torch.load(live.model_path(paths, refit, n, s), weights_only=False)
                if n in live.SEQ:
                    preds.append(xs_seq_models.predict_with(model, F, p.mask, rows))
                else:
                    preds.append(xs_models._predict_list(model, p.X[rows], p.mask[rows]))
            out[n][rows] = xs_models.ensemble_scores(preds)
    grid = lambda arr: _grid(m, p, arr)
    return {n: grid(v) for n, v in out.items()}


def _grid(m, p, arr):
    g = np.full((m.T, m.N), np.nan)
    g[m.index.get_indexer(p.timestamps)] = arr
    return g


def cmd_report(a):
    cfg = live.CONFIG
    knobs = {k: cfg[k] for k in ('frac', 'smooth', 'band', 'max_net')}
    rows = []
    for arm in a.arms:
        m, p, F, _ = setup(arm, Path(a.data))
        sig = scores(m, p, F, arm, range(a.seeds))
        for per, span in PERIODS.items():
            df = backtest(m, sig, cfg['weights'], knobs, cfg['target_vol'], span)
            df.to_csv(OUT / f"returns_{arm}_{per}.csv", index=False)
            mt = metrics(df)
            ts = pd.DatetimeIndex(p.timestamps)
            sel = (ts >= span[0]) & (ts < span[1])
            rows.append({'arm': arm, 'period': per, 'annual': mt['annual_return'], 'sharpe': mt['sharpe_ratio'],
                         'mdd': mt['max_drawdown'], 'turnover': mt['avg_turnover'], 'gross': mt['avg_gross'],
                         'tradable': p.mask[sel].sum(1).mean()})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ab.csv", index=False)
    print(res.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'report'])
    ap.add_argument('--data', default='data_universe')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--arms', nargs='+', default=['A', 'B'])
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'train': cmd_train, 'report': cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
