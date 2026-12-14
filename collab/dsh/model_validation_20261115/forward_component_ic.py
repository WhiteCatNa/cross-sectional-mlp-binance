"""Diagnostic: which component lost its edge in the forward window — rules sleeve or TFT?

Descriptive only; no decisions, no tuning. Uses the frozen forward paths and the unchanged sleeve.
"""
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
from institutional_signals import structured_carry_momentum_scores
from universe import DynamicMarket
from xs_models import ensemble_scores

OUT = Path(__file__).resolve().parent / 'forward_component_ic.json'


def rank(a):
    return pd.Series(a).rank().to_numpy()


def ic_series(scores, labels, bars, mask_ok):
    vals = []
    for i, b in enumerate(bars):
        ok = mask_ok[i] & np.isfinite(scores[b]) & np.isfinite(labels[i])
        if ok.sum() < 6:
            continue
        vals.append(float(np.corrcoef(rank(scores[b][ok]), rank(labels[i][ok]))[0, 1]))
    return np.asarray(vals)


def main():
    abl = P.ablation_protocol()
    market = DynamicMarket(list(abl['trading_symbols']), data_dir=P.DATA_LIVE, extras=True,
                           extras_lag_days=2, end=P.MARKET_END)
    feat = np.load(P.ART / 'extended_features.npz', allow_pickle=True)
    ts = pd.DatetimeIndex(pd.to_datetime(feat['timestamps_ns']))
    paths = np.load(P.ART / 'forward_paths.npy', allow_pickle=False)
    fwd_rows = np.flatnonzero((ts >= pd.Timestamp(P.START)) & (ts < pd.Timestamp(P.FWD_LAST_ROW)))
    bars = np.flatnonzero(np.asarray(market.index.hour) == 0)
    bars = bars[bars >= 6]
    if len(bars) != len(ts):
        raise ValueError('bar grid mismatch')
    bars = bars[fwd_rows]
    labels, _ = xsf.forward_returns(market, bars, 7)
    ok = np.isfinite(labels)
    grid = np.full((len(ts), 60), np.nan)
    for i, row in enumerate(fwd_rows):
        grid[row] = ensemble_scores([ie.horizon_weighted_scores(paths[s][i], gamma=0.80)[None, :]
                                     for s in range(3)])[0]
    tft = P.map_panel_to_exec(ts, abl['training_symbols'], market, grid)
    struct = structured_carry_momentum_scores(market)
    # iter7-style 60/40 blend on the traded universe (descriptive, same weights as the frozen config)
    combined = np.full_like(tft, np.nan)
    for b in bars:
        m = np.isfinite(tft[b]) & np.isfinite(struct[b])
        if m.sum() >= 6:
            zt = rank(tft[b][m]); zs_ = rank(struct[b][m])
            combined[b][m] = 0.6 * zt + 0.4 * zs_
    out = {}
    for name, sc in (('tft', tft), ('struct', struct), ('combined_60_40', combined)):
        ic = ic_series(sc, labels, bars, ok)
        out[name] = {'days': int(len(ic)), 'mean_ic': float(ic.mean()),
                     't_stat': float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))),
                     'share_positive': float((ic > 0).mean())}
    # correlation between the two score sets where both exist
    pairs = []
    for i, b in enumerate(bars):
        m = np.isfinite(tft[b]) & np.isfinite(struct[b])
        if m.sum() >= 6:
            pairs.append(float(np.corrcoef(rank(tft[b][m]), rank(struct[b][m]))[0, 1]))
    out['score_correlation'] = float(np.mean(pairs)) if pairs else None
    out['window'] = [P.START, P.FWD_LAST_ROW]
    out['note'] = 'descriptive; scores are frozen, labels used only for diagnosis'
    print(json.dumps(out, indent=1))
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
