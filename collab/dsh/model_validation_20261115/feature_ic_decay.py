"""Per-feature rank-IC: 2024-01..2026-09 vs the forward window (same 16-coin traded universe).

Descriptive only. Uses the unchanged xs_features definitions; no model, no tuning.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import xs_features as xsf
from universe import DynamicMarket

OUT = Path(__file__).resolve().parent / 'feature_ic_decay.json'
SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'DOGEUSDT', 'ADAUSDT', 'AVAXUSDT',
           'LINKUSDT', 'DOTUSDT', 'LTCUSDT', 'BCHUSDT', 'TRXUSDT', 'ETCUSDT', 'FILUSDT', 'ATOMUSDT']


def rank(a):
    return pd.Series(a).rank().to_numpy()


def ic_by_feature(panel, rows):
    out = {}
    names = xsf.FEATURES
    for f, name in enumerate(names):
        vals = []
        for i in rows:
            ok = panel.mask[i] & np.isfinite(panel.fwd[7][i]) & np.isfinite(panel.X[i, :, f])
            if ok.sum() < 6:
                continue
            vals.append(float(np.corrcoef(rank(panel.X[i, :, f][ok]), rank(panel.fwd[7][i][ok]))[0, 1]))
        out[name] = float(np.mean(vals)) if vals else None
    return out


def main():
    market = DynamicMarket(SYMBOLS, data_dir=ROOT / 'data_live', extras=True, extras_lag_days=2)
    panel = xsf.build_panel(market)
    ts = pd.DatetimeIndex(panel.timestamps)
    hist = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    fwd = np.flatnonzero((ts >= pd.Timestamp('2026-09-01')) & (ts < pd.Timestamp('2026-11-14')))
    h = ic_by_feature(panel, hist)
    f = ic_by_feature(panel, fwd)
    rows = []
    for name in xsf.FEATURES:
        if h[name] is None or f[name] is None:
            continue
        rows.append({'feature': name, 'hist_ic': h[name], 'fwd_ic': f[name],
                     'delta': f[name] - h[name]})
    rows.sort(key=lambda r: -abs(r['hist_ic']))
    out = {'window_hist': [str(ts[hist[0]]), str(ts[hist[-1]])], 'window_fwd': [str(ts[fwd[0]]), str(ts[fwd[-1]])],
           'days_hist': int(len(hist)), 'days_fwd': int(len(fwd)), 'features': rows}
    print(json.dumps(rows, indent=1))
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
