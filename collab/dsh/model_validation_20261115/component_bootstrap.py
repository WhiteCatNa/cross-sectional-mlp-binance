"""Robustness of the forward component IC: median, drop-best, paired block bootstrap."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'roles/forward_oos_20261114'))
import pipeline as P
import institutional_execution as ie
import xs_features as xsf
from universe import DynamicMarket
from xs_models import ensemble_scores
from institutional_signals import structured_carry_momentum_scores

OUT = Path(__file__).resolve().parent / 'component_bootstrap.json'


def rank(a):
    return pd.Series(a).rank().to_numpy()


def block_boot(x, block=10, n=5000, seed=20261115):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    nb = int(np.ceil(len(x) / block))
    means = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, len(x), nb)
        idx = np.concatenate([(s + np.arange(block)) % len(x) for s in starts])[: len(x)]
        means[i] = x[idx].mean()
    return np.quantile(means, [0.025, 0.975]), float((means <= 0).mean())


def main():
    abl = P.ablation_protocol()
    market = DynamicMarket(list(abl['trading_symbols']), data_dir=P.DATA_LIVE, extras=True,
                           extras_lag_days=2, end=P.MARKET_END)
    feat = np.load(P.ART / 'extended_features.npz', allow_pickle=True)
    ts = pd.DatetimeIndex(pd.to_datetime(feat['timestamps_ns']))
    paths = np.load(P.ART / 'forward_paths.npy', allow_pickle=False)
    fwd_rows = np.flatnonzero((ts >= pd.Timestamp(P.START)) & (ts < pd.Timestamp(P.FWD_LAST_ROW)))
    bars = np.flatnonzero(np.asarray(market.index.hour) == 0); bars = bars[bars >= 6]; bars = bars[fwd_rows]
    labels, _ = xsf.forward_returns(market, bars, 7); ok = np.isfinite(labels)
    grid = np.full((len(ts), 60), np.nan)
    for i, row in enumerate(fwd_rows):
        grid[row] = ensemble_scores([ie.horizon_weighted_scores(paths[s][i], gamma=0.80)[None, :]
                                     for s in range(3)])[0]
    tft = P.map_panel_to_exec(ts, abl['training_symbols'], market, grid)
    struct = structured_carry_momentum_scores(market)
    ic, spread = [], []
    for i, b in enumerate(bars):
        m = ok[i] & np.isfinite(tft[b]) & np.isfinite(struct[b])
        if m.sum() < 8:
            continue
        s = 0.6 * rank(tft[b][m]) + 0.4 * rank(struct[b][m])
        y = labels[i][m]
        ic.append(float(np.corrcoef(rank(s), rank(y))[0, 1]))
        k = max(1, int(round(0.2 * len(y))))
        order = np.argsort(s); ys = y[order]
        spread.append(float(ys[-k:].mean() - ys[:k].mean()))
    ic, spread = np.asarray(ic), np.asarray(spread)
    def summarize(x):
        ci, p = block_boot(x)
        drop5 = np.sort(np.abs(x))[-5:]
        return {'days': int(len(x)), 'mean': float(x.mean()), 'median': float(np.median(x)),
                'std': float(x.std(ddof=1)), 'share_positive': float((x > 0).mean()),
                'block_bootstrap_95ci': [float(ci[0]), float(ci[1])], 'p_le_0': p,
                'drop_worst_5_mean': float(np.delete(x, np.argsort(np.abs(x))[-5:]).mean())}
    out = {'window': [P.START, P.FWD_LAST_ROW], 'combined_60_40': {'ic': summarize(ic), 'spread_7d': summarize(spread)}}
    print(json.dumps(out, indent=1))
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
