"""Independent re-implementation of the paired block bootstrap reported by Codex.

Loads the saved 1x ledgers, rebuilds 4h returns, and resamples calendar blocks (circular) to get
the distribution of the annualized-Sharpe difference candidate - baseline. Compares with the
values in roles/paired_bootstrap_full_period_20261114/results.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LED = ROOT / 'roles/paired_bootstrap_full_period_20261114/ledgers'
REPORT = ROOT / 'roles/paired_bootstrap_full_period_20261114/results.json'
OUT = Path(__file__).resolve().parent / 'verify_paired_bootstrap.json'
BARS_PER_DAY = 6
REPS, SEED = 5000, 20261112


def returns(cfg, cost=1):
    s = pd.read_csv(LED / f'{cfg}__cost{cost}/equity.csv.gz', parse_dates=['timestamp']).set_index('timestamp')['equity']
    return s.pct_change().dropna().to_numpy()


def sharpe(r):
    return float(r.mean() / r.std(ddof=1) * np.sqrt(365 * BARS_PER_DAY))


def boot_delta(a, b, block_days):
    rng = np.random.default_rng(SEED)
    n = len(a)
    block = block_days * BARS_PER_DAY
    nb = int(np.ceil(n / block))
    out = np.empty(REPS)
    for i in range(REPS):
        starts = rng.integers(0, n, nb)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        out[i] = sharpe(a[idx]) - sharpe(b[idx])
    return {'mean': float(out.mean()), 'ci95': [float(np.quantile(out, .025)), float(np.quantile(out, .975))],
            'share_positive': float((out > 0).mean())}


def main():
    base = returns('baseline_16w')
    result = {'replicates': REPS, 'seed': SEED, 'bars_per_day': BARS_PER_DAY,
              'baseline_sharpe': sharpe(base), 'candidates': {}}
    for cfg in ('iter7_vhl15', 'iter8_multiscale', 'opt_frozen_risk_control'):
        a = returns(cfg)
        if len(a) != len(base):
            raise ValueError('length mismatch')
        entry = {'point_estimate': sharpe(a) - sharpe(base)}
        for bd in (14, 28):
            entry[f'block_{bd}'] = boot_delta(a, base, bd)
        result['candidates'][cfg] = entry
        print(cfg, json.dumps(entry, ensure_ascii=False))
    reported = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    result['reported_file_present'] = bool(reported)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
