#!/usr/bin/env python3
"""Frozen TFT ablation: separate smoke, single-worker training, and replay.

Formal training is started by the coordinating chat. No order/live code is used.
"""
import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

PROTOCOL = ROOT / 'docs/tft_ablation_20261108/protocol.json'
FORMAL = ROOT / 'local_runs/tft_ablation_20261108_02'
SMOKE = ROOT / 'local_runs/tft_ablation_20261108_smoke_02'


def validate_devices(protocol, require_training):
    """Enforce the frozen device policy without silently falling back to CPU."""
    if protocol.get('training_device') != 'mps' or protocol.get('prediction_device') != 'cpu':
        raise ValueError('protocol requires MPS training and CPU prediction')
    if require_training:
        import torch
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') not in ('', '0'):
            raise RuntimeError('PYTORCH_ENABLE_MPS_FALLBACK must be disabled')
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS is unavailable; training cannot fall back to CPU')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    if tmp.exists():
        raise FileExistsError(tmp)
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=json_default)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (pd.Timestamp, Path)):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f'not JSON serializable: {type(x)}')


def input_paths(p):
    files = set(ROOT.glob('*.py')) | {Path(__file__).resolve(), PROTOCOL}
    files |= {ROOT / 'tft_ablation_data.py', ROOT / 'tft_ablation_models.py', ROOT / 'institutional_execution.py'}
    for symbol in p['training_symbols']:
        for kind in ('klines', 'funding', 'premium', 'metrics4h'):
            files.add(ROOT / 'data' / f'{symbol}_{kind}.csv.gz')
    return sorted(files)


def input_manifest(p):
    entries = {}
    for path in input_paths(p):
        name = str(path.relative_to(ROOT))
        entries[name] = {'sha256': sha(path), 'size': path.stat().st_size} if path.is_file() else {'missing': True}
    for name in ('tft_ablation_data.py', 'tft_ablation_models.py', 'institutional_execution.py'):
        if entries[name].get('missing'):
            raise FileNotFoundError(f'required source missing: {name}')
    return entries


def verify_manifest(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    core = {k: manifest[k] for k in ('experiment', 'mode', 'inputs')}
    if stable_hash(core) != manifest.get('identity'):
        raise ValueError('manifest identity mismatch')
    for name, value in manifest['inputs'].items():
        path = ROOT / name
        if value.get('missing'):
            if path.exists():
                raise RuntimeError(f'previously missing input appeared: {name}')
        elif not path.is_file() or sha(path) != value['sha256']:
            raise RuntimeError(f'frozen input changed: {name}')
        frozen = out / 'frozen_source' / name
        if name.endswith('.py') or name == str(PROTOCOL.relative_to(ROOT)):
            if not value.get('missing') and (not frozen.is_file() or sha(frozen) != value['sha256']):
                raise RuntimeError(f'frozen source mismatch: {name}')
    return manifest


def freeze(out, p, mode):
    inputs = input_manifest(p)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'experiment': p['experiment'], 'mode': mode, 'inputs': inputs}
    manifest['identity'] = stable_hash(manifest)
    for name, value in inputs.items():
        if not value.get('missing') and (name.endswith('.py') or name == str(PROTOCOL.relative_to(ROOT))):
            dest = out / 'frozen_source' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
            if sha(dest) != value['sha256']:
                raise RuntimeError(f'input changed while freezing: {name}')
    atomic_json(out / 'manifest.json', manifest)
    verify_manifest(out)
    return manifest


@contextlib.contextmanager
def exclusive():
    lock = ROOT / 'local_runs/.tft_ablation_20261108.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('another TFT ablation process holds the lock') from e
        yield
        fcntl.flock(f, fcntl.LOCK_UN)




def check_disk(path, required=300 * 1024**2):
    free = shutil.disk_usage(path).free
    if free < required:
        raise OSError(f'insufficient disk space: {free} bytes free, need at least {required}')
    return free

def save_array(path, arr):
    with path.open('wb') as f:
        np.save(f, np.asarray(arr), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())


def cache_features(out, p, manifest):
    dest = out / 'features'
    if dest.exists():
        return read_cache(out, manifest)
    staging = Path(tempfile.mkdtemp(prefix='.features-', dir=out))
    try:
        from tft_ablation_data import prepare
        bundle = prepare(ROOT)
        panel = bundle['panel']
        market60 = bundle['market']
        if market60 is None or list(panel.symbols) != p['training_symbols'] or list(market60.symbols) != p['training_symbols']:
            raise ValueError('training universe/order mismatch')
        timestamps = pd.DatetimeIndex(panel.timestamps)
        if timestamps.tz is not None or not timestamps.is_unique or not timestamps.is_monotonic_increasing or np.any(timestamps.hour != 0):
            raise ValueError('panel timestamps must be ordered unique UTC-naive 00:00')
        mask = np.asarray(panel.mask, dtype=bool)
        arrays = {'base': bundle['features']['base'], 'enhanced': bundle['features']['enhanced'],
                  'Yz': bundle['Yz'], 'mask': mask, 'fwd7': panel.fwd[7],
                  'timestamps_ns': timestamps.asi8, 'label_end_ns': pd.DatetimeIndex(panel.label_end[7]).asi8}
        if mask.shape != (len(timestamps), len(p['training_symbols'])):
            raise ValueError('panel mask shape mismatch')
        if np.shape(arrays['Yz']) != (*mask.shape, 7) or np.shape(arrays['fwd7']) != mask.shape:
            raise ValueError('label shape mismatch')
        for name in ('base', 'enhanced'):
            if np.shape(arrays[name])[:2] != mask.shape or np.ndim(arrays[name]) != 3:
                raise ValueError(f'{name} feature shape mismatch')
        required = 320 * 1024**2 + sum(np.asarray(x).nbytes for x in arrays.values())
        check_disk(out, required)
        for name, arr in arrays.items():
            save_array(staging / f'{name}.npy', arr)
        atomic_json(staging / 'data_audit.json', bundle['data_audit'])
        atomic_json(staging / 'channels.json', bundle['channels'])
        files = {f.name: sha(f) for f in staging.iterdir() if f.is_file()}
        atomic_json(staging / 'cache.json', {'manifest_identity': manifest['identity'], 'files': files,
                                             'symbols': list(panel.symbols)})
        verify_manifest(out)
        os.rename(staging, dest)
        del bundle, panel, arrays
        gc.collect()
    except BaseException:
        (staging / 'FAILED.txt').write_text(traceback.format_exc())
        raise
    return read_cache(out, manifest)


def read_cache(out, manifest):
    dest = out / 'features'
    meta = json.loads((dest / 'cache.json').read_text())
    if meta['manifest_identity'] != manifest['identity']:
        raise ValueError('feature cache belongs to another manifest')
    for name, digest in meta['files'].items():
        if sha(dest / name) != digest:
            raise ValueError(f'feature cache hash mismatch: {name}')
    a = {name: np.load(dest / f'{name}.npy', mmap_mode='r', allow_pickle=False)
         for name in ('base', 'enhanced', 'Yz', 'mask', 'fwd7', 'timestamps_ns', 'label_end_ns')}
    a['cache_identity'] = sha(dest / 'cache.json')
    a['panel'] = SimpleNamespace(timestamps=pd.DatetimeIndex(pd.to_datetime(a['timestamps_ns'])),
                                symbols=meta['symbols'], mask=a['mask'], fwd={7: a['fwd7']},
                                label_end={7: pd.DatetimeIndex(pd.to_datetime(a['label_end_ns']))})
    return a


def split_and_prediction(panel, p, refit, smoke=False):
    from nn_core import split_rows
    ts = pd.DatetimeIndex(panel.timestamps)
    refit = pd.Timestamp(refit)
    tr, va = split_rows(panel, refit, 7)
    # label_end denotes the time the terminal candle has closed, not its open.
    # The predeclared check is strict: every used label is known before refit.
    end = pd.DatetimeIndex(panel.label_end[7])
    tr, va = np.asarray(tr)[end[tr] < refit], np.asarray(va)[end[va] < refit]
    if smoke:
        tr, va = tr[-p['smoke']['train_days']:], va[-p['smoke']['val_days']:]
        stop = refit + pd.Timedelta(days=p['smoke']['prediction_days'])
        if len(tr) != p['smoke']['train_days'] or len(va) != p['smoke']['val_days']:
            raise ValueError('insufficient smoke split rows')
    else:
        refits = list(map(pd.Timestamp, p['refits']))
        j = refits.index(refit)
        stop = refits[j + 1] if j + 1 < len(refits) else pd.Timestamp(p['windows'][-1][2])
    pred = np.flatnonzero((ts >= refit) & (ts < stop))
    if not len(tr) or not len(va) or not len(pred):
        raise ValueError('empty train, validation, or prediction split')
    if np.any(end[np.r_[tr, va]] >= refit) or np.any(end[tr] > ts[va[0]]):
        raise ValueError('labels not known by refit or inner split is not purged')
    expected = pd.date_range(refit, stop, freq='D', inclusive='left')
    if not ts[pred].equals(expected):
        raise ValueError('prediction rows do not fully cover their assigned refit interval')
    return tr.astype(int), va.astype(int), pred.astype(int), stop


def job_expected(p, panel, manifest, variant, refit, seed, smoke, cache_identity=None):
    tr, va, pred, stop = split_and_prediction(panel, p, refit, smoke)
    epochs = p['smoke']['max_epochs'] if smoke else p['training']['max_epochs']
    plan = {'manifest_identity': manifest['identity'], 'cache_identity': cache_identity, 'variant': variant, 'refit': refit,
            'training_device': p['training_device'], 'prediction_device': p['prediction_device'],
            'prediction_end_exclusive': str(stop.date()), 'seed': int(seed), 'max_epochs': epochs,
            'train_rows': tr.tolist(), 'validation_rows': va.tolist(), 'prediction_rows': pred.tolist(),
            'last_train_label_end': str(pd.DatetimeIndex(panel.label_end[7])[tr].max()),
            'last_validation_label_end': str(pd.DatetimeIndex(panel.label_end[7])[va].max())}
    return plan, tr, va, pred


def validate_job(path, plan, n_symbols):
    meta = json.loads((path / 'job.json').read_text())
    if meta['plan'] != plan:
        raise ValueError(f'job split/seed/manifest mismatch: {path}')
    for name in ('scores.npy', 'state_dict.pt'):
        if sha(path / name) != meta['files'][name]:
            raise ValueError(f'job artifact hash mismatch: {path/name}')
    scores = np.load(path / 'scores.npy', allow_pickle=False)
    if scores.shape != (len(plan['prediction_rows']), n_symbols) or np.isinf(scores).any():
        raise ValueError(f'invalid prediction array: {path}')
    if not np.isfinite(scores).any() or not 1 <= meta['epochs'] <= plan['max_epochs']:
        raise ValueError(f'invalid job output: {path}')
    return scores


def execute_job(out, p, manifest, cache, variant, refit, seed, smoke):
    import torch
    from tft_ablation_models import fit
    panel = cache['panel']
    plan, tr, va, pred = job_expected(p, panel, manifest, variant, refit, seed, smoke, cache['cache_identity'])
    dest = out / 'jobs' / variant / refit / f'seed_{seed}'
    if dest.exists():
        validate_job(dest, plan, len(panel.symbols))
        print(f'resumed {variant} {refit} seed={seed}', flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.seed_{seed}-', dir=dest.parent))
    try:
        torch.set_num_threads(2)
        feature = cache['enhanced'] if variant == 'tft_rank_cost_state' else cache['base']
        before = time.monotonic()
        predict = fit(variant, feature, cache['mask'], cache['Yz'], tr, va, seed=seed,
                      max_epochs=plan['max_epochs'], timestamps=panel.timestamps,
                      device=p['training_device'])
        reported_training_device = getattr(predict, 'training_device', None)
        if reported_training_device is not None and str(reported_training_device) != p['training_device']:
            raise RuntimeError('model-reported training device differs from protocol')
        model_tensors = list(predict.model.parameters()) + list(predict.model.buffers())
        if not model_tensors or any(t.device.type != 'cpu' for t in model_tensors):
            raise RuntimeError('model must be moved to CPU before prediction and saving')
        scores = np.asarray(predict(pred), dtype=float)
        if scores.shape != (len(pred), len(panel.symbols)) or np.isinf(scores).any():
            raise ValueError('predict returned invalid shape or infinite values')
        if not np.array_equal(np.isfinite(scores), cache['mask'][pred]):
            raise ValueError('prediction finite mask differs from inference mask')
        save_array(staging / 'scores.npy', scores)
        torch.save(predict.model.state_dict(), staging / 'state_dict.pt')
        meta = {'plan': plan, 'epochs': int(predict.epochs), 'seconds': time.monotonic() - before,
                'best_epoch': int(predict.best_epoch) if hasattr(predict, 'best_epoch') else None,
                'device_evidence': {'requested_training_device': p['training_device'],
                                    'reported_training_device': str(reported_training_device) if reported_training_device is not None else None,
                                    'observed_prediction_model_device': 'cpu'},
                'history': predict.history, 'files': {n: sha(staging / n) for n in ('scores.npy', 'state_dict.pt')}}
        atomic_json(staging / 'job.json', meta)
        validate_job(staging, plan, len(panel.symbols))
        verify_manifest(out)
        if sha(out / 'features/cache.json') != cache['cache_identity']:
            raise ValueError('feature cache metadata changed during training')
        read_cache(out, manifest)
        os.rename(staging, dest)
        print(f'completed {variant} {refit} seed={seed}: epochs={meta["epochs"]}', flush=True)
    except BaseException:
        (staging / 'FAILED.txt').write_text(traceback.format_exc())
        raise


def jobs(p, smoke):
    refs = [p['smoke']['refit']] if smoke else p['refits']
    seeds = [p['smoke']['seed']] if smoke else p['seeds']
    return [(v, r, s) for r in refs for v in p['arms'] for s in seeds]


def aggregate(out, p, manifest, cache, smoke):
    from xs_models import ensemble_scores
    panel = cache['panel']
    result = {v: np.full(cache['mask'].shape, np.nan) for v in p['arms']}
    refs = [p['smoke']['refit']] if smoke else p['refits']
    seeds = [p['smoke']['seed']] if smoke else p['seeds']
    for refit in refs:
        for variant in p['arms']:
            group = []
            for seed in seeds:
                plan, _, _, pred = job_expected(p, panel, manifest, variant, refit, seed, smoke, cache['cache_identity'])
                path = out / 'jobs' / variant / refit / f'seed_{seed}'
                if not path.is_dir():
                    raise ValueError(f'missing completed job: {path}')
                scores = validate_job(path, plan, len(panel.symbols))
                # Identical finite inference masks are needed for fair aggregation.
                if group and not np.array_equal(np.isfinite(scores), np.isfinite(group[0])):
                    raise ValueError(f'seed score masks differ: {variant} {refit}')
                group.append(scores)
            result[variant][pred] = ensemble_scores(group)
    return result


def load_execution_market(p):
    from universe import DynamicMarket
    from data_loader import load_klines, load_funding_rate
    market = DynamicMarket(p['trading_symbols'], data_dir=ROOT / 'data', extras=False)
    if market.symbols != p['trading_symbols']:
        raise ValueError('trading symbol order differs from protocol')
    data = {}
    for s in market.symbols:
        k = load_klines(s, ROOT / 'data')
        funding = load_funding_rate(s, ROOT / 'data')
        if k.empty or funding.empty or not k.index.is_unique or not k.index.is_monotonic_increasing:
            raise ValueError(f'invalid execution inputs for {s}')
        k.attrs['funding_events'] = funding.attrs['funding_events']
        data[s] = k
    return market, data


def execution_scores(panel, market, p, seed_ensembles):
    if list(panel.symbols) != p['training_symbols'] or market.symbols != p['trading_symbols']:
        raise ValueError('symbol order mismatch')
    cols = [panel.symbols.index(s) for s in market.symbols]
    offsets = market.index.get_indexer(panel.timestamps)
    if np.any(offsets < 0) or len(set(offsets)) != len(offsets):
        raise ValueError('panel timestamps do not map uniquely to market index')
    result = {}
    for arm in p['arms']:
        src = seed_ensembles[arm]
        if src.shape != (len(panel.timestamps), len(panel.symbols)):
            raise ValueError('ensemble shape mismatch')
        x = np.full((len(market.index), len(cols)), np.nan)
        x[offsets] = src[:, cols]
        result[arm] = x
    # Every arm uses exactly the same information availability, not labels.
    first = np.isfinite(result[p['arms'][0]])
    for arm in p['arms'][1:]:
        if not np.array_equal(np.isfinite(result[arm]), first):
            raise ValueError('arm prediction masks differ')
    return result


def write_replay(path, replay, symbols):
    r, d = replay.result, replay.decisions
    if d.empty:
        raise ValueError('no decisions in replay')
    pd.DataFrame(r.positions_history).to_csv(path / 'positions.csv.gz', index=False, compression='gzip')
    r.equity_curve.rename_axis('timestamp').reset_index().to_csv(path / 'equity.csv.gz', index=False, compression='gzip')
    trades = pd.DataFrame(r.trades)
    if trades.empty:
        trades = pd.DataFrame(columns=['timestamp','symbol','side','units_change','weight_before','weight_after','price','value','cost','reason'])
    trades.to_csv(path / 'trades.csv.gz', index=False, compression='gzip')
    funding = r.funding_history
    if funding.empty:
        funding = pd.DataFrame(columns=['bar_open','symbol','units','rate_sum','price_proxy','pnl'])
    funding.to_csv(path / 'funding.csv.gz', index=False, compression='gzip')
    d.to_csv(path / 'decisions.csv.gz', index=False, compression='gzip')
    pos = r.positions_history
    w = d[[f'w_{s}' for s in symbols]].to_numpy()
    out = {'status': 'ok', **r.metrics, 'bankrupt_at': str(r.bankrupt_at) if r.bankrupt_at is not None else None,
           'decision_count': len(d), 'first_signal': str(d.signal_time.iloc[0]), 'last_signal': str(d.signal_time.iloc[-1]),
           'traded_notional': sum(t['value'] for t in r.trades), 'mean_gross': float(pos.leverage.mean()),
           'mean_abs_net': float(pos.net_exposure.abs().mean()), 'max_gross': float(pos.leverage.max()),
           'max_abs_net': float(pos.net_exposure.abs().max()), 'volatility': r.metrics['volatility'],
           'max_execution_gross': float(d.gross.max()), 'max_execution_abs_net': float(d.net.abs().max()),
           'max_execution_abs_coin': float(np.abs(w).max()), 'max_ex_ante_vol': float(d.ex_ante_vol.max())}
    if (out['max_execution_gross'] > 3 + 1e-9 or out['max_execution_abs_net'] > .5 + 1e-9 or
            out['max_execution_abs_coin'] > .2 + 1e-9 or out['max_ex_ante_vol'] > .05 + 1e-9):
        raise ValueError('execution cap violation')
    if not np.isclose(out['final_equity'], 10000 + out['price_pnl'] + out['funding_pnl'] - out['trading_cost'], rtol=0, atol=1e-6):
        raise ValueError('ledger identity violation')
    return out


def evaluate(out, p, manifest, cache, smoke):
    from institutional_execution import replay
    if (out / 'evaluation').exists():
        raise FileExistsError('evaluation already exists; never overwrite')
    verify_manifest(out)
    expected_jobs = jobs(p, smoke)
    expected_count = 3 if smoke else p['formal_training_jobs']
    if len(expected_jobs) != expected_count:
        raise ValueError('incorrect job count in protocol')
    # aggregate validates all jobs, split/seed/manifest identities and hashes.
    ensemble = aggregate(out, p, manifest, cache, smoke)
    market, data = load_execution_market(p)
    scores = execution_scores(cache['panel'], market, p, ensemble)
    spans = [('smoke', p['smoke']['replay_start'], p['smoke']['replay_end'])] if smoke else p['windows']
    tmp = Path(tempfile.mkdtemp(prefix='.evaluation-', dir=out))
    rows, masks = [], {}
    try:
        (tmp / 'runs').mkdir()
        for label, start, end in spans:
            for cost in p['execution']['cost_multipliers']:
                for arm in p['arms']:
                    check_disk(out)
                    dest = tmp / 'runs' / f'{label}__cost{cost}__{arm}'
                    dest.mkdir()
                    try:
                        spec = {'neural_weights': {arm: 1.}, 'factor_key': None, 'neural_fraction': 1.}
                        result = replay(market, data, scores, spec, start, end, cost_multiplier=cost)
                        record = {'window': label, 'start': start, 'end': end, 'variant': arm, 'cost_multiplier': cost,
                                  **write_replay(dest, result, market.symbols)}
                        mask = result.decisions[['signal_time'] + [f'E_{s}' for s in market.symbols]].reset_index(drop=True)
                        if label in masks and not mask.equals(masks[label]):
                            raise ValueError(f'common E differs for {label}/{arm}/{cost}')
                        masks[label] = mask
                        atomic_json(dest / 'metrics.json', record)
                    except Exception as exc:
                        (dest / 'FAILED.txt').write_text(traceback.format_exc())
                        record = {'window': label, 'start': start, 'end': end, 'variant': arm, 'cost_multiplier': cost,
                                  'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
                    rows.append(record)
                    print(f'replay {len(rows)}: {label} cost={cost} {arm} {record["status"]}', flush=True)
        if len(rows) != (6 if smoke else p['formal_replays']):
            raise ValueError('replay matrix incomplete')
        verify_manifest(out)
        pd.DataFrame(rows).to_csv(tmp / 'comparison.csv', index=False)
        failures = sum(row['status'] != 'ok' for row in rows)
        atomic_json(tmp / 'summary.json', {'manifest_identity': manifest['identity'], 'status': 'incomplete' if failures else 'complete',
                    'replays': len(rows), 'seed_aggregation': 'xs_models.ensemble_scores across matched seeds',
                    'sleeve': 'one model score; common E uses only three new model scores',
                    'risk_sampling': 'execution caps after costs at rebalance; actual positions sampled each bar close',
                    'funding': 'raw milliseconds; open-price proxy; unchanged by cost multiplier',
                    'smoke_only': smoke})
        atomic_json(tmp / 'artifacts.json', {str(f.relative_to(tmp)): sha(f) for f in tmp.rglob('*') if f.is_file()})
        os.rename(tmp, out / 'evaluation')
        for name in ('comparison.csv', 'summary.json'):
            target = out / name
            if target.exists():
                raise FileExistsError(target)
            os.link(out / 'evaluation' / name, target)
        if failures:
            raise ValueError(f'{failures} replay(s) failed; details retained under evaluation/runs')
        atomic_json(out / 'COMPLETE.json', {'manifest_identity': manifest['identity'], 'mode': 'smoke' if smoke else 'formal',
                                            'jobs': len(expected_jobs), 'replays': len(rows),
                                            'evaluation_artifacts_sha256': sha(out / 'evaluation/artifacts.json')})
    except BaseException:
        failure_dir = tmp if tmp.exists() else out / 'evaluation'
        (failure_dir / 'FAILED.txt').write_text(traceback.format_exc())
        raise


def smoke_gate(p):
    if not (SMOKE / 'COMPLETE.json').is_file():
        raise ValueError('successful matching smoke is required before formal training')
    old = verify_manifest(SMOKE)
    complete = json.loads((SMOKE / 'COMPLETE.json').read_text())
    if complete.get('mode') != 'smoke' or complete.get('jobs') != 3 or complete.get('replays') != 6:
        raise ValueError('smoke completion does not satisfy fixed design')
    if old['inputs'] != input_manifest(p) or complete['manifest_identity'] != old['identity']:
        raise ValueError('smoke inputs differ from current sources/protocol/data')
    aggregate(SMOKE, p, old, read_cache(SMOKE, old), True)
    if sha(SMOKE / 'evaluation/artifacts.json') != complete['evaluation_artifacts_sha256']:
        raise ValueError('smoke evaluation artifact manifest changed')
    for name, digest in json.loads((SMOKE / 'evaluation/artifacts.json').read_text()).items():
        if sha(SMOKE / 'evaluation' / name) != digest:
            raise ValueError(f'smoke artifact changed: {name}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['smoke', 'train', 'evaluate'])
    args = ap.parse_args(argv)
    p = json.loads(PROTOCOL.read_text())
    validate_devices(p, require_training=args.command in ('smoke', 'train'))
    if p.get('status') != 'final_pre_smoke_protocol':
        raise ValueError('protocol has not reached final pre-smoke status')
    if (len(p['training_symbols']) != 60 or len(p['trading_symbols']) != 16 or
            len(p['arms']) != 3 or len(p['refits']) != 6 or p['seeds'] != [0, 1, 2] or
            p['formal_training_jobs'] != 54 or p['formal_replays'] != 18):
        raise ValueError('unexpected protocol matrix')
    is_smoke = args.command == 'smoke'
    out = SMOKE if is_smoke else FORMAL
    with exclusive():
        check_disk(ROOT / 'local_runs', 320 * 1024**2)
        if args.command == 'train':
            smoke_gate(p)
        if not out.exists():
            if args.command == 'evaluate':
                raise FileNotFoundError('formal run not initialized')
            manifest = freeze(out, p, 'smoke' if is_smoke else 'formal')
        else:
            manifest = verify_manifest(out)
            if manifest['mode'] != ('smoke' if is_smoke else 'formal'):
                raise ValueError('run mode mismatch')
        try:
            cache = cache_features(out, p, manifest)
            if args.command != 'evaluate':
                for variant, refit, seed in jobs(p, is_smoke):
                    check_disk(out)
                    execute_job(out, p, manifest, cache, variant, refit, seed, is_smoke)
                verify_manifest(out)
                if args.command == 'train':
                    atomic_json(out / 'TRAINING_COMPLETE.json', {'manifest_identity': manifest['identity'], 'jobs': 54})
            if args.command in ('smoke', 'evaluate'):
                evaluate(out, p, manifest, cache, is_smoke)
        except BaseException:
            stamp = time.strftime('%Y%m%dT%H%M%S') + f'-{time.time_ns() % 1000000000:09d}'
            (out / f'FAILED-{stamp}.txt').write_text(traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
