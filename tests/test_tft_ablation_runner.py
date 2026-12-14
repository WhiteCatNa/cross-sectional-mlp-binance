"""Fast synthetic runner tests; no model fitting or historical backtest."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER_SCRIPT = ROOT / 'scripts/run_tft_ablation.py'
if not RUNNER_SCRIPT.is_file():
    pytest.skip('scripts/run_tft_ablation.py is not present in checkout', allow_module_level=True)
spec = importlib.util.spec_from_file_location('tft_runner_test', RUNNER_SCRIPT)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def synthetic_panel():
    ts = pd.date_range('2023-01-01', '2024-07-02', freq='D')
    mask = np.ones((len(ts), 12), dtype=bool)
    return SimpleNamespace(timestamps=ts, symbols=[str(i) for i in range(12)], mask=mask,
                           fwd={7: np.ones(mask.shape)}, label_end={7: ts + pd.Timedelta(days=7)})


def proto():
    return {'training_device': 'mps', 'prediction_device': 'cpu',
            'refits': ['2024-01-01', '2024-07-01'], 'windows': [['x','2024-01-01','2024-07-02']],
            'smoke': {'refit': '2024-01-01', 'seed': 0, 'train_days': 32, 'val_days': 16, 'prediction_days': 7, 'max_epochs': 2},
            'training': {'max_epochs': 40}}


def test_split_uses_fully_known_labels_and_purges_validation():
    panel = synthetic_panel()
    tr, va, pred, end = r.split_and_prediction(panel, proto(), '2024-01-01', True)
    assert len(tr) == 32 and len(va) == 16 and len(pred) == 7
    assert end == pd.Timestamp('2024-01-08')
    assert (panel.label_end[7][np.r_[tr, va]] < pd.Timestamp('2024-01-01')).all()
    assert (panel.label_end[7][tr] <= panel.timestamps[va[0]]).all()
    assert panel.timestamps[pred[0]] == pd.Timestamp('2024-01-01')


def test_missing_prediction_day_fails_closed():
    panel = synthetic_panel()
    panel.timestamps = panel.timestamps.delete(panel.timestamps.get_loc(pd.Timestamp('2024-01-03')))
    panel.mask = np.delete(panel.mask, 367, axis=0)
    panel.fwd[7] = np.delete(panel.fwd[7], 367, axis=0)
    panel.label_end[7] = panel.timestamps + pd.Timedelta(days=7)
    with pytest.raises(ValueError, match='fully cover'):
        r.split_and_prediction(panel, proto(), '2024-01-01', True)


def test_manifest_change_and_missing_optional_input_are_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'ROOT', tmp_path)
    monkeypatch.setattr(r, 'PROTOCOL', tmp_path / 'docs/tft_ablation_20261108/protocol.json')
    src = tmp_path/'frozen_source'; src.mkdir()
    (tmp_path/'input.csv').write_text('a')
    manifest = {'experiment':'x','mode':'formal','inputs': {'input.csv': {'sha256': r.sha(tmp_path/'input.csv'), 'size':1},
                                                               'optional.csv': {'missing': True}}}
    manifest['identity'] = r.stable_hash(manifest)
    r.atomic_json(tmp_path/'manifest.json', manifest)
    assert r.verify_manifest(tmp_path)['identity'] == manifest['identity']
    (tmp_path/'optional.csv').write_text('unexpected')
    with pytest.raises(RuntimeError, match='appeared'):
        r.verify_manifest(tmp_path)
    (tmp_path/'optional.csv').unlink()
    (tmp_path/'input.csv').write_text('b')
    with pytest.raises(RuntimeError, match='changed'):
        r.verify_manifest(tmp_path)


def test_job_reuse_requires_exact_plan_and_both_artifacts(tmp_path):
    plan = {'prediction_rows': [1, 2], 'max_epochs': 2, 'seed': 0, 'manifest_identity': 'correct'}
    r.save_array(tmp_path/'scores.npy', np.array([[1., np.nan], [2., 3.]]))
    (tmp_path/'state_dict.pt').write_bytes(b'weights')
    m = {'plan': plan, 'epochs':1, 'files': {n:r.sha(tmp_path/n) for n in ('scores.npy','state_dict.pt')}}
    r.atomic_json(tmp_path/'job.json', m)
    assert r.validate_job(tmp_path, plan, 2).shape == (2, 2)
    with pytest.raises(ValueError, match='plan|split'):
        r.validate_job(tmp_path, {**plan, 'seed':1}, 2)
    (tmp_path/'state_dict.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash'):
        r.validate_job(tmp_path, plan, 2)


def test_execution_mapping_uses_only_three_new_scores_and_common_mask():
    ts = pd.date_range('2024-01-01', periods=2, freq='D')
    panel = SimpleNamespace(symbols=['C', 'A', 'B'], timestamps=ts)
    market = SimpleNamespace(symbols=['A','C'], index=pd.date_range(ts[0], ts[-1], freq='4h'))
    p = {'training_symbols':['C','A','B'], 'trading_symbols':['A','C'], 'arms':['x','y','z']}
    a = np.array([[1.,2.,3.], [4.,5.,6.]])
    got = r.execution_scores(panel, market, p, {k: a for k in p['arms']})
    assert list(got) == p['arms']
    np.testing.assert_array_equal(got['x'][0], [2,1])
    np.testing.assert_array_equal(got['x'][6], [5,4])
    assert np.isnan(got['x'][1:6]).all()
    b = a.copy(); b[0,0] = np.nan
    with pytest.raises(ValueError, match='masks differ'):
        r.execution_scores(panel, market, p, {'x':a,'y':b,'z':a})


def test_ensemble_missing_job_refuses_evaluation(tmp_path):
    panel = synthetic_panel()
    p = {**proto(), 'arms':['a','b','c'], 'seeds':[0,1,2]}
    cache = {'panel': panel, 'mask':panel.mask, 'cache_identity': 'cacheid'}
    with pytest.raises(ValueError, match='missing completed job'):
        r.aggregate(tmp_path, p, {'identity':'id'}, cache, True)


def test_job_atomic_persistence_and_resume_without_retraining(tmp_path, monkeypatch):
    import torch
    import tft_ablation_models
    panel = synthetic_panel()
    feat = np.zeros((*panel.mask.shape, 14), dtype=np.float32)
    features_dir = tmp_path / 'features'
    features_dir.mkdir()
    (features_dir / 'cache.json').write_text('{}')
    cache = {'panel': panel, 'mask':panel.mask, 'base':feat, 'enhanced':feat,
             'Yz':np.ones((*panel.mask.shape,7)), 'cache_identity':r.sha(features_dir/'cache.json')}
    calls = []
    def fit(variant, F, mask, Yz, tr_rows, va_rows, seed, max_epochs, timestamps, device):
        calls.append((variant, seed, max_epochs, device))
        def predict(rows):
            return np.ones((len(rows), mask.shape[1]))
        predict.model = torch.nn.Linear(1, 1)
        predict.epochs = 1
        predict.best_epoch = 1
        predict.history = [{'loss': 1.}]
        predict.training_device = device
        return predict
    monkeypatch.setattr(tft_ablation_models, 'fit', fit)
    monkeypatch.setattr(r, 'verify_manifest', lambda out: None)
    monkeypatch.setattr(r, 'read_cache', lambda out, manifest: cache)
    manifest = {'identity':'manifest'}
    r.execute_job(tmp_path, proto(), manifest, cache, 'tft_original', '2024-01-01', 0, True)
    r.execute_job(tmp_path, proto(), manifest, cache, 'tft_original', '2024-01-01', 0, True)
    assert calls == [('tft_original', 0, 2, 'mps')]
    path = tmp_path/'jobs/tft_original/2024-01-01/seed_0'
    meta = json.loads((path/'job.json').read_text())
    assert meta['plan']['cache_identity'] == cache['cache_identity']
    assert meta['plan']['training_device'] == 'mps' and meta['plan']['prediction_device'] == 'cpu'
    assert meta['device_evidence'] == {'requested_training_device': 'mps',
                                        'reported_training_device': 'mps',
                                        'observed_prediction_model_device': 'cpu'}
    with pytest.raises(ValueError, match='plan|split'):
        r.validate_job(path, {**meta['plan'], 'training_device': 'cpu'}, len(panel.symbols))
    (path/'scores.npy').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='hash'):
        r.execute_job(tmp_path, proto(), manifest, cache, 'tft_original', '2024-01-01', 0, True)


def test_device_policy_requires_mps_and_disallows_fallback(monkeypatch):
    import torch
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='MPS is unavailable'):
        r.validate_devices(proto(), require_training=True)
    # Read-only evaluation requires the fixed policy but does not need a GPU.
    r.validate_devices(proto(), require_training=False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(RuntimeError, match='FALLBACK'):
        r.validate_devices(proto(), require_training=True)
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', 'true')
    with pytest.raises(RuntimeError, match='FALLBACK'):
        r.validate_devices(proto(), require_training=True)
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK')
    r.validate_devices(proto(), require_training=True)
    with pytest.raises(ValueError, match='MPS training'):
        r.validate_devices({**proto(), 'training_device': 'cpu'}, require_training=True)


def test_mps_runs_use_new_independent_directories():
    assert r.FORMAL.name == 'tft_ablation_20261108_02'
    assert r.SMOKE.name == 'tft_ablation_20261108_smoke_02'


def test_smoke_evaluation_writes_six_compressed_ledgers_and_common_e(tmp_path, monkeypatch):
    import institutional_execution
    symbols = ['A', 'B']
    dates = pd.date_range('2024-01-01', periods=2, freq='D')
    panel = SimpleNamespace(symbols=symbols, timestamps=dates)
    market = SimpleNamespace(symbols=symbols)
    p = {'arms':['a','b','c'], 'smoke': {'refit':'2024-01-01', 'seed':0, 'replay_start':'2024-01-01', 'replay_end':'2024-01-08'},
         'execution': {'cost_multipliers':[1,2]}, 'formal_training_jobs':54, 'formal_replays':18}
    decision = pd.DataFrame({'signal_time':[dates[0]], 'gross':[.1], 'net':[0.], 'ex_ante_vol':[.01],
                             'w_A':[.05], 'w_B':[-.05], 'E_A':[True], 'E_B':[True]})
    positions = pd.DataFrame({'timestamp':[dates[0]], 'leverage':[0.], 'net_exposure':[0.], 'A':[0.], 'B':[0.]})
    metrics = {'final_equity':10000.,'price_pnl':0.,'funding_pnl':0.,'trading_cost':0.,'volatility':0.}
    ledger = SimpleNamespace(metrics=metrics, bankrupt_at=None, positions_history=positions,
                             equity_curve=pd.Series([10000.],index=[dates[0]],name='equity'), trades=[], funding_history=pd.DataFrame())
    monkeypatch.setattr(institutional_execution,'replay', lambda *a, **k: SimpleNamespace(result=ledger, decisions=decision))
    monkeypatch.setattr(r,'aggregate',lambda *a: {})
    monkeypatch.setattr(r,'load_execution_market',lambda *a: (market, {}))
    monkeypatch.setattr(r,'execution_scores',lambda *a: {})
    monkeypatch.setattr(r,'verify_manifest',lambda *a: None)
    r.evaluate(tmp_path,p,{'identity':'id'},{'panel':panel},True)
    rows = pd.read_csv(tmp_path/'comparison.csv')
    assert len(rows) == 6 and set(rows.status) == {'ok'}
    assert len(list((tmp_path/'evaluation/runs').glob('*/decisions.csv.gz'))) == 6
    assert json.loads((tmp_path/'COMPLETE.json').read_text())['replays'] == 6
