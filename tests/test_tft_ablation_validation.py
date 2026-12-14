"""Independent synthetic checks for the fixed TFT ablation; no training jobs."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/tft_ablation_20261108/protocol.json'


def test_fixed_ablation_matrix_and_contract():
    p = json.loads(PROTOCOL.read_text())
    assert p['status'] == 'final_pre_smoke_protocol'
    assert 'pre_result_data_clarification' in p
    assert p['arms'] == ['tft_original', 'tft_rank_cost', 'tft_rank_cost_state']
    assert len(p['training_symbols']) == len(set(p['training_symbols'])) == 60
    assert len(p['trading_symbols']) == len(set(p['trading_symbols'])) == 16
    assert set(p['trading_symbols']) <= set(p['training_symbols'])
    assert len(p['refits']) == 6 and p['seeds'] == [0, 1, 2]
    assert p['formal_training_jobs'] == 3*6*3 == 54
    assert p['formal_replays'] == 3*3*2 == 18
    assert p['architecture']['sequence_days'] == 63 and p['architecture']['horizon_days'] == 7
    assert len(p['features']['enhanced_additions']) == 10
    assert p['execution']['cost_multipliers'] == [1, 2]
    assert (p['execution']['fee'], p['execution']['slippage'], p['execution']['target_vol']) == (.0004, .0005, .05)


def test_existing_split_purges_inner_label_overlap_and_refit():
    from nn_core import split_rows
    ts = pd.date_range('2023-01-01', periods=90, freq='D')
    p = SimpleNamespace(timestamps=ts, label_end={7: ts + pd.Timedelta(days=7, hours=4)},
                        mask=np.ones((90, 8), dtype=bool), fwd={7: np.ones((90, 8))})
    refit = pd.Timestamp('2023-03-25')
    tr, va = split_rows(p, refit, 7)
    assert len(tr) and len(va)
    assert p.label_end[7][np.r_[tr, va]].max() <= refit
    assert p.label_end[7][tr].max() <= ts[va[0]]
    # The calendar row immediately before validation still has an overlapping label.
    assert tr[-1] < va[0] - 1
    assert p.label_end[7][va[0]-1] > ts[va[0]]


def test_legacy_path_returns_demonstrates_funding_nan_hazard():
    from xs_seq import path_returns
    class Market:
        N, T = 1, 55
        index = pd.date_range('2024-01-01', periods=T, freq='4h')
        close = np.full((T, 1), 100.)
        settle_close = close.copy()
        funding = np.zeros((T, 1))
    m = Market()
    baseline, _ = path_returns(m, np.array([0]))
    m.funding[2, 0] = np.nan
    missing, _ = path_returns(m, np.array([0]))
    # The legacy routine itself cannot identify the missing bucket: wrappers must.
    assert np.isfinite(missing[0, 0, 0])
    assert missing[0, 0, 0] == baseline[0, 0, 0]


def test_seed_aggregation_is_per_seed_zscore_and_first_seed_mask():
    from xs_models import ensemble_scores
    a = np.array([[0., 1., 3., np.nan]])
    b = np.array([[8., 2., 2., 4.]])
    out = ensemble_scores([a, b])
    def z(v):
        return (v-v.mean())/v.std()
    expected = (z(a[0, :3]) + z(b[0])[:3]) / 2
    np.testing.assert_allclose(out[0, :3], expected)
    assert np.isnan(out[0, 3])


def test_legacy_training_batch_filters_future_label_but_inference_does_not():
    from xs_seq_models import make_batch
    F = np.zeros((3, 2, 14), dtype=np.float32)
    mask = np.ones((3, 2), dtype=bool)
    labels = np.ones((3, 2, 7), dtype=np.float32)
    labels[1, 1] = np.nan
    training = make_batch(F, mask, np.array([1]), labels)
    inference = make_batch(F, mask, np.array([1]))
    assert training['coin'].tolist() == [0]
    assert inference['coin'].tolist() == [0, 1]


def test_strict_label_invalidates_exact_missing_horizon_not_other_horizons():
    from tft_ablation_data import strict_path_targets
    class Market:
        N, T = 6, 55
        index = pd.date_range('2024-01-01', periods=T, freq='4h')
        close = np.full((T, N), 100.)
        settle_close = close.copy()
        funding = np.zeros((T, N))
    m = Market()
    m.funding[2, 0] = np.nan
    panel = SimpleNamespace(bars=np.array([0]), mask=np.ones((1, 6), bool),
                            fwd={1: np.ones((1, 6)), 7: np.ones((1, 6))})
    yz, stats = strict_path_targets(m, panel)
    assert np.isnan(yz[0, 0, 0])
    assert np.isfinite(yz[0, 0, 1:]).all()
    assert np.isfinite(yz[0, 1:, :]).all()
    assert np.isnan(panel.fwd[1][0, 0]) and np.isnan(panel.fwd[7][0, 0])
    assert panel.mask.all()
    assert stats['finite_price_minus_funding_labels_invalidated_by_missing_coverage'] == 1


def test_state_features_causal_finite_and_eligible_only():
    from tft_ablation_data import enhanced_features
    values = {
        'fund_28d': np.array([[.01, .02, np.nan, 100.], [.02, .04, .06, .08]]),
        'fund_7d': np.array([[.007, .014, .02, 70.], [.02, .04, .06, .08]]),
        'nr_28d': np.array([[-1., 1., 2., 1000.], [1., 2., 3., 4.]]),
        'nr_1d': np.array([[-1., 1., np.nan, 1000.], [1., 2., 3., 4.]]),
        'vol_28': np.array([[.01, .03, np.nan, 100.], [.01, .02, .03, .04]]),
    }
    class Panel:
        mask = np.array([[True, True, True, False], [True, True, True, True]])
        def feature(self, name): return values[name]
    base = np.zeros((2, 4, 14), dtype=np.float32)
    first = enhanced_features(Panel(), base)
    assert first.shape == (2, 4, 24) and np.isfinite(first).all()
    # Mean of eligible finite nr28 is 2/3; breadth is 2*(2/3)-1.
    np.testing.assert_allclose(first[0, :, 18], 2/3, rtol=1e-6)
    np.testing.assert_allclose(first[0, :, 21], 1/3, rtol=1e-6)
    assert first[0, 2, 22] == 1 and first[0, 2, 14] == 0
    for a in values.values():
        a[1] *= 1e4
    second = enhanced_features(Panel(), base)
    np.testing.assert_array_equal(first[0], second[0])


def test_contiguous_blocks_context_and_actual_calendar_gaps():
    from tft_ablation_models import _blocks, _daily_adjacency
    dates = pd.DatetimeIndex(['2024-01-01', '2024-01-02', '2024-01-04', '2024-01-05',
                              '2024-01-06', '2024-01-07', '2024-01-08'])
    adjacent = _daily_adjacency(len(dates), dates)
    blocks = _blocks(np.array([0, 1, 2, 4, 6]), adjacent, batch_days=16)
    assert [(a.tolist(), b) for a, b in blocks] == [([0, 1], None), ([2], None), ([4], 3), ([6], 5)]
    with pytest.raises(ValueError):
        _daily_adjacency(len(dates), dates[::-1])


def test_turnover_uses_context_features_and_inference_not_label_mask():
    import torch
    from tft_ablation_models import _batch_loss
    class Direct(torch.nn.Module):
        def forward(self, x, day, coin, n_days):
            return {'pred': x[:, -1, 0, None].repeat(1, 7) / 7}
    F = np.zeros((3, 6, 14), dtype=np.float32)
    F[:, :, 0] = [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [1, 4, 2, 5, 0, 3]]
    mask = np.ones((3, 6), bool)
    Y = np.ones((3, 6, 7), dtype=np.float32)
    Y[1, 0, :] = np.nan  # still eligible for portfolio turnover
    target = np.array([1, 2])
    loss = _batch_loss(Direct(), F, mask, Y, target, 0, True)
    def weights(x):
        y = x-x.mean()
        return y/np.abs(y).sum()
    w = np.stack([weights(F[i, :, 0]) for i in range(3)])
    expected = .0009 * np.abs(np.diff(w, axis=0)).sum(axis=1).mean()
    assert float(loss[3]) == pytest.approx(float(expected), rel=1e-6)
    altered = Y.copy()
    altered[0] = np.nan  # previous feature context may not consume labels
    altered_loss = _batch_loss(Direct(), F, mask, altered, target, 0, True)
    np.testing.assert_allclose([float(x) for x in loss], [float(x) for x in altered_loss])
    zero_book = _batch_loss(Direct(), F, mask, Y, np.array([1]), None, True)
    assert float(zero_book[3]) == pytest.approx(.0009, rel=1e-6)


def test_runner_accepts_data_prepare_market_interface(tmp_path, monkeypatch):
    import importlib.util
    import tft_ablation_data
    runner_path = ROOT / 'scripts/run_tft_ablation.py'
    if not runner_path.is_file():
        pytest.skip('scripts/run_tft_ablation.py is not present in checkout')
    spec = importlib.util.spec_from_file_location('ablation_runner_validation', runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    dates = pd.date_range('2024-01-01', periods=2, freq='D')
    symbols = ['A', 'B']
    panel = SimpleNamespace(symbols=symbols, timestamps=dates, mask=np.ones((2, 2), bool),
                            fwd={7: np.ones((2, 2))}, label_end={7: dates + pd.Timedelta(days=7, hours=4)})
    bundle = {'market': SimpleNamespace(symbols=symbols), 'panel': panel,
              'features': {'base': np.zeros((2, 2, 14)), 'enhanced': np.zeros((2, 2, 24))},
              'Yz': np.ones((2, 2, 7)), 'data_audit': {}, 'channels': {}}
    monkeypatch.setattr(tft_ablation_data, 'prepare', lambda root: bundle)
    monkeypatch.setattr(runner, 'verify_manifest', lambda out: None)
    # Synthetic fixture checks the interface; real disk capacity is audited separately.
    monkeypatch.setattr(runner, 'check_disk', lambda *args, **kwargs: None)
    # Contract is the actual data module's returned key, 'market'.
    result = runner.cache_features(tmp_path, {'training_symbols': symbols}, {'identity': 'synthetic'})
    assert result['mask'].shape == (2, 2)


def test_rank_requires_all_seven_and_objective_uses_fixed_coefficients():
    import torch
    from tft_ablation_models import _batch_loss
    class Direct(torch.nn.Module):
        def forward(self, x, day, coin, n_days):
            return {'pred': x[:, -1, 0, None].repeat(1, 7) / 7}
    F = np.zeros((2, 6, 14), dtype=np.float32)
    F[0, :, 0] = np.arange(6)
    F[1, :, 0] = np.arange(6)[::-1]
    mask = np.ones((2, 6), dtype=bool)
    y = np.tile(np.arange(6, dtype=np.float32)[None, :, None], (2, 1, 7))
    y[1, 0, 0] = np.nan
    out = _batch_loss(Direct(), F, mask, y, np.array([1]), 0, True)
    altered = y.copy()
    altered[1, 0, 1:] = 1e5  # incomplete seven-step target is absent from rank loss
    out2 = _batch_loss(Direct(), F, mask, altered, np.array([1]), 0, True)
    assert float(out[2]) == pytest.approx(float(out2[2]))
    assert float(out[3]) == pytest.approx(float(out2[3]))
    assert float(out[0]) == pytest.approx(float(out[1] + .2 * out[2] + 100 * out[3]), rel=1e-6)


def test_legacy_funding_alignment_demonstrates_future_event_dependence():
    from accounting import funding_buckets
    from universe import align_funding
    idx = pd.date_range('2024-01-01', periods=4, freq='4h')
    millis = (idx.as_unit('ns').asi8 // 10**6).astype('int64')
    prefix = align_funding(funding_buckets(millis[[0]], np.array([.01])), idx)
    with_future = align_funding(funding_buckets(millis[[0, 3]], np.array([.01, .02])), idx)
    assert prefix[1] == 0.
    assert np.isnan(with_future[1])  # event at 12:00 changes the already closed 04:00 bucket


def test_causal_grid_is_prefix_invariant_at_each_candle_close():
    from accounting import funding_buckets
    from tft_ablation_data import causal_funding_grid
    idx = pd.date_range('2024-01-01', periods=8, freq='4h')
    event_times = [idx[1] + pd.Timedelta(milliseconds=1), idx[4],
                   idx[5] + pd.Timedelta(hours=3, minutes=59, seconds=59)]
    rates = np.array([.01, -.02, .03])
    times_ms = np.array([int(t.value//10**6) for t in event_times])
    full = causal_funding_grid(idx, funding_buckets(times_ms, rates))
    np.testing.assert_allclose(full, [np.nan, .01, 0., np.nan, -.02, .03, 0., np.nan], equal_nan=True)
    for i, bar in enumerate(idx):
        keep = np.array(event_times) < bar + pd.Timedelta(hours=4)
        available = funding_buckets(times_ms[keep], rates[keep]) if keep.any() else None
        prefix = causal_funding_grid(idx, available)
        np.testing.assert_allclose(prefix[:i+1], full[:i+1], equal_nan=True)


def test_causal_funding_features_unchanged_by_future_event_truncation():
    from accounting import funding_buckets
    from tft_ablation_data import causal_funding_grid, enhanced_features
    from xs_features import raw_features
    idx = pd.date_range('2024-01-01', periods=6*32, freq='4h')
    dates = pd.date_range('2024-01-01 04:00', periods=96, freq='8h')
    cutoff_bar = idx[6*29]  # 00:00 candle closes at 04:00
    dates = dates[dates != cutoff_bar + pd.Timedelta(hours=4)]
    ms = dates.as_unit('ns').asi8 // 10**6
    keep = dates < cutoff_bar + pd.Timedelta(hours=4)
    symbols = [f'S{i}' for i in range(6)]
    def features(selected):
        cols = []
        for k in range(6):
            rate = np.full(len(ms), .0001*(k+1))
            cols.append(causal_funding_grid(idx, funding_buckets(ms[selected], rate[selected])))
        market = SimpleNamespace(index=idx, N=6, symbols=symbols, close=np.full((len(idx),6),100.),
            funding=np.column_stack(cols), quote_vol=np.full((len(idx),6),1e7), first_idx=np.zeros(6))
        bars = np.arange(0,len(idx),6)
        raw = raw_features(market,bars)
        class Panel:
            mask = np.ones((len(bars),6),bool)
            def feature(self,name): return raw[name].to_numpy()
        return raw, enhanced_features(Panel(), np.zeros((len(bars),6,14),np.float32))
    full_raw, full = features(np.ones(len(ms),bool))
    truncated_raw, truncated = features(keep)
    for name in ('fund_1d','fund_7d','fund_28d'):
        np.testing.assert_allclose(full_raw[name].to_numpy()[:30],truncated_raw[name].to_numpy()[:30],equal_nan=True)
    np.testing.assert_array_equal(full[:30],truncated[:30])


def test_prepare_uses_causal_grid_before_features_and_targets(tmp_path, monkeypatch):
    import tft_ablation_data as mod
    import universe
    symbols = [f'S{i}' for i in range(60)]
    protocol = tmp_path/'docs/tft_ablation_20261108/protocol.json'
    protocol.parent.mkdir(parents=True)
    protocol.write_text(json.dumps({'training_symbols': symbols}))
    idx = pd.date_range('2024-01-01',periods=2,freq='4h')
    class Market:
        def __init__(self, names, **kwargs):
            self.symbols, self.index, self.N, self.T = names, idx, 60, 2
            self.extras_lag_days = kwargs['extras_lag_days']
            self.funding = np.ones((2,60))
    class Panel:
        def __init__(self, market):
            self.symbols = market.symbols
            self.timestamps = market.index
            self.mask = np.ones((2,60),bool)
            self.marker = market.funding.copy()
    def base(panel):
        return np.repeat(panel.marker[:,:,None],14,axis=2).astype('float32')
    monkeypatch.setattr(universe,'DynamicMarket',Market)
    monkeypatch.setattr(mod,'_load_causal_funding',lambda m, d: np.zeros((2,60)))
    monkeypatch.setattr(mod,'build_panel',Panel)
    monkeypatch.setattr(mod,'step_features',base)
    monkeypatch.setattr(mod,'enhanced_features',lambda panel, b: np.concatenate([b,np.repeat(panel.marker[:,:,None],10,axis=2)],axis=2))
    def strict(m, panel):
        assert not m.funding.any() and not panel.marker.any()
        return np.zeros((2,60,7)), {}
    monkeypatch.setattr(mod,'strict_path_targets',strict)
    bundle = mod.prepare(tmp_path)
    assert not bundle['market'].funding.any()
    assert not bundle['features']['base'].any()
    assert not bundle['features']['enhanced'].any()
    assert bundle['data_audit']['funding_grid_comparison_to_original']['changed_cells'] == 120


def _formal_audit_module():
    import importlib.util
    path = ROOT / 'roles/tft_ablation_20261108/validation/audit_formal.py'
    if not path.is_file():
        pytest.skip('roles/tft_ablation_20261108/validation/audit_formal.py is not present in checkout')
    spec = importlib.util.spec_from_file_location('tft_formal_validation_audit', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_formal_audit_reconstructs_three_seed_standardization():
    audit = _formal_audit_module()
    seeds = [np.array([[1., 2., 4.], [2., 2., np.nan]]),
             np.array([[4., 2., 1.], [5., 5., np.nan]]),
             np.array([[3., 7., 6.], [1., 1., np.nan]])]
    out = audit.aggregate_seeds(seeds)
    expected = np.mean([(x[0]-x[0].mean()) / x[0].std() for x in seeds], axis=0)
    np.testing.assert_allclose(out[0], expected)
    np.testing.assert_array_equal(out[1,:2], [0., 0.])
    assert np.isnan(out[1,2])
    invalid = [x.copy() for x in seeds]
    invalid[1][0,0] = np.nan
    with pytest.raises(AssertionError,match='mask'):
        audit.aggregate_seeds(invalid)


def test_formal_audit_requires_real_early_stop_and_exact_objective():
    audit = _formal_audit_module()
    def rec(i, score):
        metrics = {'mse':score,'listnet':0.,'turnover_cost':0.,'loss':score}
        return {'epoch':i,'train':dict(metrics),'validation':dict(metrics)}
    valid = {'epochs':6,'best_epoch':1,'history':[rec(i,1. if i==1 else 1.1) for i in range(1,7)]}
    assert audit.verify_history(valid,'tft_original') == (1,6)
    wrong = {**valid,'best_epoch':2}
    with pytest.raises(AssertionError,match='best epoch'):
        audit.verify_history(wrong,'tft_original')
    stopped = {'epochs':5,'best_epoch':1,'history':valid['history'][:5]}
    with pytest.raises(AssertionError,match='patience'):
        audit.verify_history(stopped,'tft_original')
    bad = {'epochs':6,'best_epoch':1,'history':[rec(i,1. if i==1 else 1.1) for i in range(1,7)]}
    bad['history'][0]['train']['loss'] = 2.
    with pytest.raises(AssertionError,match='objective'):
        audit.verify_history(bad,'tft_original')


def test_formal_audit_split_enforces_label_close_and_inner_purge():
    audit = _formal_audit_module()
    ts = pd.date_range('2023-01-01', periods=100, freq='D')
    ends = ts + pd.Timedelta(days=7,hours=4)
    mask=np.ones((100,6),bool)
    refit=pd.Timestamp('2023-03-20'); stop=pd.Timestamp('2023-03-25')
    tr,va,pred=audit.expected_split(ts,ends,mask,np.ones((100,6)),refit,stop)
    assert ends[tr].max() <= ts[va[0]] and ends[va].max() < refit
    assert len(pred)==5
    with pytest.raises(AssertionError,match='label ending'):
        audit.expected_split(ts,ends-pd.Timedelta(hours=4),mask,np.ones((100,6)),refit,stop)


def test_formal_audit_verifies_next_open_terminal_close_and_price_pnl():
    audit = _formal_audit_module()
    ts = pd.to_datetime(['2024-01-01 04:00','2024-01-01 08:00'])
    trades = pd.DataFrame({'timestamp':ts, 'symbol':['A','A'], 'reason':['rebalance','fold_end'],
                           'units_change':[2.,-2.], 'price':[100.05,109.945]})
    opens = {'A':pd.Series([100.],index=pd.DatetimeIndex([ts[0]]))}
    closes = {'A':pd.Series([110.],index=pd.DatetimeIndex([ts[0]]))}
    assert audit.verify_trade_prices_and_price_pnl(trades,opens,closes,1,.0005) == pytest.approx(20.)
    wrong = trades.copy(); wrong.loc[0,'price'] = 99.
    with pytest.raises(AssertionError,match='fill price'):
        audit.verify_trade_prices_and_price_pnl(wrong,opens,closes,1,.0005)


def _formal_audit_02_module():
    import importlib.util
    path = ROOT / 'roles/tft_ablation_20261108/validation/audit_formal_02.py'
    if not path.is_file():
        pytest.skip('roles/tft_ablation_20261108/validation/audit_formal_02.py is not present in checkout')
    spec = importlib.util.spec_from_file_location('tft_formal_02_validation', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_02_audit_requires_mps_job_evidence_and_matching_seed():
    audit = _formal_audit_02_module()
    job={'plan':{'seed':2,'training_device':'mps','prediction_device':'cpu'},
         'device_evidence':{'requested_training_device':'mps','reported_training_device':'mps',
                            'observed_prediction_model_device':'cpu'}}
    audit.verify_device_evidence(job,2)
    with pytest.raises(AssertionError,match='device or seed'):
        audit.verify_device_evidence(job,1)
    broken = {**job,'device_evidence':{**job['device_evidence'],'reported_training_device':None}}
    with pytest.raises(AssertionError,match='device or seed'):
        audit.verify_device_evidence(broken,2)


def test_02_audit_validates_checkpoint_serialized_on_cpu(tmp_path):
    import torch
    audit = _formal_audit_02_module()
    path = tmp_path/'state.pt'
    torch.save({'w':torch.tensor([1.,2.])},path)
    loaded = audit.load_cpu_checkpoint(path)
    assert loaded['w'].device.type == 'cpu'
    np.testing.assert_array_equal(loaded['w'].numpy(),[1.,2.])


FROZEN_MODELS = Path('/Users/jiangzhiwei/Projects/cross-sectional-mlp-binance/tft_ablation_models.py')


@pytest.mark.skipif(not FROZEN_MODELS.is_file(), reason='frozen reference tree not present')
def test_02_audit_inspects_frozen_seed_and_device_code(tmp_path):
    """Audit the FROZEN trainer, which is what audit_formal_02 is for.

    The worktree copy was refactored on 2026-11-14 (candidate_models / width32 uses the frozen
    trainer instead), so auditing the worktree source against the frozen AST structure is a
    category error; see collab/audit/P2_TRIAGE.md #17.
    """
    audit = _formal_audit_02_module()
    source = FROZEN_MODELS.read_text()
    path = tmp_path/'model.py'
    path.write_text(source)
    audit.verify_frozen_device_code(path)
    path.write_text(source.replace('torch.mps.manual_seed(seed)', 'pass'))
    with pytest.raises(AssertionError,match='seed'):
        audit.verify_frozen_device_code(path)
