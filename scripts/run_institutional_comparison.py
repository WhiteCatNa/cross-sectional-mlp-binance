"""Frozen 11 x 3 x 2 local replay. Never overwrites an existing run directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

# Enforce process-wide limits before importing numerical libraries.
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '2'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

PROTOCOL = ROOT / 'docs/institutional_20261108/protocol.json'
OUTPUT = ROOT / 'local_runs/institutional_20261108_01'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sources_and_inputs(protocol):
    files = sorted(ROOT.glob('*.py')) + [Path(__file__), PROTOCOL, PROTOCOL.with_name('CONTRACT.md'), PROTOCOL.with_name('funding_coverage.json'), ROOT / 'roles/institutional_20261108/research/review.json', ROOT / 'roles/institutional_20261108/signals/README.md']
    for s in protocol['symbols']:
        # Extras are hashed even if absent, as absent optional files influence loading.
        files += [ROOT / 'data' / f'{s}_{kind}.csv.gz' for kind in ('klines', 'funding', 'premium', 'metrics4h')]
    for model in protocol['models']:
        files += [ROOT / 'results/xs_moo/seeds' / f'scores_{model}_s0-4_lag2.csv.gz',
                  ROOT / 'results/xs_moo/holdout_lag2' / f'scores_{model}.csv.gz']
    return sorted(set(files))


def freeze(protocol):
    paths = sources_and_inputs(protocol)
    manifest = {str(p.relative_to(ROOT)): {'sha256': digest(p), 'size_bytes': p.stat().st_size}
                if p.is_file() else {'missing': True} for p in paths}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    src = OUTPUT / 'frozen_source'
    for p in paths:
        if p.is_file() and (p.suffix == '.py' or p in (PROTOCOL, PROTOCOL.with_name('CONTRACT.md'))):
            dest = src / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            if digest(dest) != manifest[str(p.relative_to(ROOT))]['sha256']:
                raise RuntimeError(f'source changed while freezing: {p}')
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def verify_frozen(manifest):
    for name, entry in manifest.items():
        p = ROOT / name
        if entry.get('missing'):
            if p.exists():
                raise RuntimeError(f'input appeared after freeze: {name}')
        elif not p.is_file() or digest(p) != entry['sha256']:
            raise RuntimeError(f'input changed after freeze: {name}')


def main():
    protocol = json.loads(PROTOCOL.read_text())
    if protocol.get('status') != 'final_pre_result_protocol':
        raise ValueError('protocol is not finally frozen')
    expected = {'target_vol': .05, 'unit_vol': .1, 'frac': .2, 'smooth': .3, 'band': .005,
                'max_gross': 3., 'max_net': .5, 'max_coin': .2, 'min_dqv': 50e6, 'initial_capital': 10000}
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError('protocol parameters differ from execution implementation')
    if protocol['costs']['fee'] != .0004 or protocol['costs']['slippage'] != .0005:
        raise ValueError('protocol transaction costs differ from execution implementation')
    manifest = freeze(protocol)  # before loading scores, computing results or selecting an arm
    rows = []
    specs = {}
    active = None
    try:
        verify_frozen(manifest)
        from data_loader import load_klines, load_funding_rate
        from institutional_cache import audit_cache, load_cached_scores
        from institutional_execution import replay
        from institutional_signals import factor_scores, variant_specs
        from universe import DynamicMarket, align_funding
        from accounting import funding_buckets
        verify_frozen(manifest)
        specs = variant_specs()
        if len(specs) != 11 or len(protocol['windows']) != 3 or protocol['costs']['multipliers'] != [1, 2]:
            raise ValueError('protocol must specify exactly 66 runs')
        market = DynamicMarket(protocol['symbols'], data_dir=ROOT / 'data', extras=True, extras_lag_days=2)
        if market.symbols != protocol['symbols']:
            raise ValueError('market symbol order or coverage differs from protocol')
        audit = audit_cache(ROOT, protocol['symbols'])
        (OUTPUT / 'cache_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
        if not audit['ok']:
            raise ValueError('cache audit failed')
        lookback = (market.index >= pd.Timestamp('2023-10-01')) & (market.index < pd.Timestamp('2026-09-01'))
        if not np.isfinite(market.funding[lookback]).all():
            raise ValueError('lookback or evaluation funding grid contains missing observations')
        scores = load_cached_scores(ROOT, protocol['symbols'], market.index)
        scores.update(factor_scores(market))
        data = {}
        for s in protocol['symbols']:
            data[s] = load_klines(s, ROOT / 'data')
            funding = load_funding_rate(s, ROOT / 'data')
            if funding.empty:
                raise ValueError(f'{s}: funding file missing or empty')
            data[s].attrs['funding_events'] = funding.attrs['funding_events']
            events = data[s].attrs['funding_events']
            times = np.array([t for t, _ in events], dtype=np.int64)
            rates = np.array([v for _, v in events], dtype=float)
            if len(np.unique(times)) != len(times) or not np.isfinite(rates).all():
                raise ValueError(f'{s}: duplicate or invalid funding events')
            if not np.isfinite(align_funding(funding_buckets(times, rates), market.index[lookback])).all():
                raise ValueError(f'{s}: raw funding coverage missing in lookback or evaluation')
            if not data[s].index.is_unique or not data[s].index.is_monotonic_increasing:
                raise ValueError(f'{s}: kline index duplicate or unordered')
        verify_frozen(manifest)
        masks = {}
        for label, start, end in protocol['windows']:
            for cost in protocol['costs']['multipliers']:
                for name, spec in specs.items():
                    active = (label, start, end, cost, name)
                    tag = f'{label}__cost{cost}__{name}'
                    dest = OUTPUT / 'runs' / tag
                    dest.mkdir(parents=True)
                    out = replay(market, data, scores, spec, start, end, cost)
                    res = out.result
                    pd.DataFrame(res.positions_history).to_csv(dest / 'positions.csv', index=False)
                    res.equity_curve.rename_axis('timestamp').reset_index().to_csv(dest / 'equity.csv', index=False)
                    trades = pd.DataFrame(res.trades)
                    if trades.empty:
                        trades = pd.DataFrame(columns=['timestamp', 'symbol', 'side', 'units_change', 'weight_before', 'weight_after', 'price', 'value', 'cost', 'reason'])
                    trades.to_csv(dest / 'trades.csv', index=False)
                    funding_history = res.funding_history
                    if funding_history.empty:
                        funding_history = pd.DataFrame(columns=['bar_open', 'symbol', 'units', 'rate_sum', 'price_proxy', 'pnl'])
                    funding_history.to_csv(dest / 'funding.csv', index=False)
                    out.decisions.to_csv(dest / 'decisions.csv', index=False)
                    d = out.decisions
                    if len(d) == 0:
                        raise ValueError(f'{tag}: no decisions')
                    mask = d[['signal_time'] + [f'E_{s}' for s in protocol['symbols']]].reset_index(drop=True)
                    if label in masks and not mask.equals(masks[label]):
                        raise AssertionError(f'{tag}: common eligibility mask differs')
                    masks[label] = mask
                    pos = res.positions_history
                    pos_weights = pos[protocol['symbols']].to_numpy(float)
                    row = {'window': label, 'start': start, 'end': end, 'cost_multiplier': cost,
                           'variant': name, 'status': 'ok', 'bankrupt_at': str(res.bankrupt_at) if res.bankrupt_at is not None else None,
                           'decision_count': len(d), 'first_signal': str(d.signal_time.iloc[0]),
                           'last_signal': str(d.signal_time.iloc[-1]), 'first_execution': str(d.execution_time.iloc[0]),
                           'last_execution': str(d.execution_time.iloc[-1]), 'last_valuation': str(pos.timestamp.iloc[-1]),
                           'traded_notional': sum(t['value'] for t in res.trades),
                           'turnover': sum(t['value'] for t in res.trades) / 10000.,
                           'mean_gross': float(pos.leverage.mean()), 'max_gross': float(pos.leverage.max()),
                           'mean_abs_net': float(pos.net_exposure.abs().mean()), 'max_abs_net': float(pos.net_exposure.abs().max()),
                           'mean_net': float(pos.net_exposure.mean()), 'max_abs_coin': float(np.abs(pos_weights).max()),
                           'max_ex_ante_vol': float(d.ex_ante_vol.max()),
                           'max_execution_gross': float(d.gross.max()), 'max_execution_abs_net': float(d.net.abs().max()),
                           'max_execution_abs_coin': float(np.abs(d[[f'w_{s}' for s in protocol['symbols']]].to_numpy()).max()),
                           **res.metrics}
                    if (row['max_execution_gross'] > 3 + 1e-9 or row['max_execution_abs_net'] > .5 + 1e-9
                            or row['max_execution_abs_coin'] > .2 + 1e-9 or row['max_ex_ante_vol'] > .05 + 1e-9):
                        raise AssertionError(f'{tag}: post-cost execution constraints violated')
                    rows.append(row)
                    (dest / 'metrics.json').write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n')
                    print(f'completed {len(rows)}/66: {tag}', flush=True)
        if len(rows) != 66:
            raise AssertionError('run matrix incomplete')
        verify_frozen(manifest)
        frame = pd.DataFrame(rows)
        tmp = OUTPUT / 'comparison.csv.tmp'
        frame.to_csv(tmp, index=False)
        tmp.replace(OUTPUT / 'comparison.csv')
        summary_tmp = OUTPUT / 'summary.csv.tmp'
        frame.to_csv(summary_tmp, index=False)
        summary_tmp.replace(OUTPUT / 'summary.csv')
        (OUTPUT / 'summary.json').write_text(json.dumps({'count': len(rows), 'status': 'complete',
            'exposure_measurement': 'actual weights sampled at each 4h bar close after funding and mark-to-market; final sample is after terminal liquidation',
            'execution_measurement': 'post-cost actual weights at 04:00 next-open immediately after rebalance',
            'ex_ante_vol': 'annualized covariance estimate at completed source candle, measured on post-cost executed weights',
            'traded_notional': 'sum of absolute fill notional in USDT, includes terminal liquidation',
            'turnover': 'cumulative absolute fill notional / initial capital, not annualized',
            'window': 'independently initialized [start,end); first source candle at or after start; final close liquidated at end',
            'funding': 'actual millisecond events; execution-bar open-price proxy; unscaled at doubled transaction cost'}, ensure_ascii=False, indent=2) + '\n')
        (OUTPUT / 'COMPLETE').write_text('66 runs completed; input hashes verified after run\n')
    except BaseException:
        error = traceback.format_exc()
        (OUTPUT / 'FAILED.txt').write_text(error)
        # Preserve all completed results, the failing case and every unrun case.
        done = {(r['window'], r['cost_multiplier'], r['variant']) for r in rows}
        if specs:
            for label, start, end in protocol['windows']:
                for cost in protocol['costs']['multipliers']:
                    for name in specs:
                        key = (label, cost, name)
                        if key not in done:
                            failed = active == (label, start, end, cost, name)
                            rows.append({'window': label, 'start': start, 'end': end,
                                         'cost_multiplier': cost, 'variant': name,
                                         'status': 'failed' if failed else 'not_run',
                                         'error': error.splitlines()[-1] if failed else 'aborted after failure; see FAILED.txt'})
            tmp = OUTPUT / 'comparison.csv.tmp'
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(OUTPUT / 'comparison.csv')
        raise


if __name__ == '__main__':
    main()
