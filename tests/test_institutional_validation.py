"""Independent contract tests; synthetic inputs only, no training or backtest run."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'docs/institutional_20261108/protocol.json'
MODELS = ('stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1')


def test_frozen_design_matrix_and_budget():
    p = json.loads(PROTOCOL.read_text())
    assert p['status'] == 'final_pre_result_protocol'
    assert p['models'] == list(MODELS)
    assert len(p['symbols']) == len(set(p['symbols'])) == 16
    assert p['five_weights'] == dict(zip(MODELS, (1., 2., 1., 1., 1.)))
    assert p['windows'] == [['2024', '2024-01-01', '2025-01-01'],
                            ['2025_JanAug', '2025-01-01', '2025-09-01'],
                            ['2025Sep_2026Aug', '2025-09-01', '2026-09-01']]
    assert (p['target_vol'], p['unit_vol'], p['max_gross'], p['max_net'], p['max_coin']) == (.05, .1, 3., .5, .2)
    assert p['costs']['multipliers'] == [1, 2]
    assert p['costs']['fee'] == .0004 and p['costs']['slippage'] == .0005
    assert 11 * len(p['windows']) * len(p['costs']['multipliers']) == 66


def _write_cache(root, duplicate=False):
    dates = pd.to_datetime(['2025-08-31', '2025-09-01'])
    for offset, model in enumerate(MODELS):
        for folder, filename, values in (
            ('seeds', f'scores_{model}_s0-4_lag2.csv.gz', [[10+offset, 20+offset], [900, 901]]),
            ('holdout_lag2', f'scores_{model}.csv.gz', [[800, 801], [30+offset, 40+offset]]),
        ):
            path = root / 'results/xs_moo' / folder / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(values, index=dates, columns=['AAA', 'BBB'])
            if duplicate:
                df = pd.concat([df, df.iloc[[0]]])
            df.to_csv(path, compression='gzip')


def test_cache_boundary_symbol_order_and_no_filling(tmp_path):
    from institutional_cache import load_cached_scores
    _write_cache(tmp_path)
    index = pd.date_range('2025-08-31', '2025-09-01 04:00', freq='4h')
    got = load_cached_scores(tmp_path, ['BBB', 'AAA'], index)
    assert set(got) == set(MODELS)
    for n, model in enumerate(MODELS):
        a = got[model]
        assert a.shape == (len(index), 2)
        np.testing.assert_array_equal(a[0], [20+n, 10+n])
        np.testing.assert_array_equal(a[6], [40+n, 30+n])
        assert np.isnan(a[[1, 2, 3, 4, 5, 7]]).all()


def test_cache_duplicate_dates_and_unsorted_grid_fail_closed(tmp_path):
    from institutional_cache import load_cached_scores
    _write_cache(tmp_path, duplicate=True)
    with pytest.raises(ValueError):
        load_cached_scores(tmp_path, ['AAA', 'BBB'], pd.date_range('2025-08-31', periods=7, freq='4h'))
    _write_cache(tmp_path)
    idx = pd.date_range('2025-08-31', periods=7, freq='4h')
    with pytest.raises(ValueError):
        load_cached_scores(tmp_path, ['AAA', 'BBB'], idx[::-1])
    with pytest.raises(ValueError):
        load_cached_scores(tmp_path, ['AAA', 'BBB'], idx.insert(1, idx[0]))


def test_variant_specs_are_exact_fixed_design():
    from institutional_signals import variant_specs
    specs = variant_specs()
    assert len(specs) == 11
    signatures = []
    for spec in specs.values():
        neural = spec['neural_weights']
        frac = spec['neural_fraction']
        factor = spec['factor_key']
        assert frac in (0., .5, 1.)
        if neural:
            assert neural in ({'tft': 1.}, {'stec_tft': 1.},
                              {'stec_tft': 1., 'tft': 2., 'listnet_h7': 1.,
                               'attn_listnet_h1': 1., 'sharpe_net_h1': 1.})
            assert (factor is None and frac == 1.) or (factor in ('low_funding', 'funding_momentum') and frac == .5)
        else:
            assert frac == 0. and factor in ('low_funding', 'funding_momentum')
        signatures.append((tuple(sorted(neural.items())), factor, frac))
    expected = set()
    for weights in ({'tft': 1.}, {'stec_tft': 1.},
                    {'stec_tft': 1., 'tft': 2., 'listnet_h7': 1., 'attn_listnet_h1': 1., 'sharpe_net_h1': 1.}):
        expected.add((tuple(sorted(weights.items())), None, 1.))
        for factor in ('low_funding', 'funding_momentum'):
            expected.add((tuple(sorted(weights.items())), factor, .5))
    expected |= {((), factor, 0.) for factor in ('low_funding', 'funding_momentum')}
    assert set(signatures) == expected


def test_common_universe_requires_all_scores_and_past_only():
    from institutional_execution import context
    class Market:
        index = pd.date_range('2024-01-01', periods=400, freq='4h')
        symbols = ['A', 'B', 'C', 'D']
        close = np.exp(np.outer(np.arange(400), [.001, .002, .003, .004]) +
                       np.outer(np.sin(np.arange(400)/7), [.01, .02, .015, .03]))
        def eligible(self, t): return np.array([True, True, True, False])
        def daily_quote_volume(self, t): return np.array([60e6, 60e6, 49e6, 60e6])
    m = Market()
    scores = {k: np.ones((400, 4)) for k in (*MODELS, 'low_funding', 'funding_momentum')}
    t = 366
    scores['sharpe_net_h1'][t, 1] = np.nan
    c = context(m, scores, t)
    np.testing.assert_array_equal(c['E'], [True, False, False, False])
    before = context(m, scores, t-1)
    m.close[t+1:] *= 1e6
    after = context(m, scores, t-1)
    np.testing.assert_array_equal(before['E'], after['E'])
    np.testing.assert_allclose(before['cov'], after['cov'])
    np.testing.assert_allclose(before['vol30'], after['vol30'])
    m.close[t-6, 0] = np.nan
    assert not context(m, scores, t)['E'][0]


def test_neural_2_to_1_then_independent_half_factor_sleeve():
    from institutional_execution import target_weights
    n = 6
    c = {'idx': np.arange(n), 'E': np.ones(n, dtype=bool),
         'vol30': np.ones(n), 'cov': np.eye(n)}
    # Deliberately disjoint rankings make the 2:1 influence identifiable.
    seqs = [[0, 1, 2, 3, 4, 5], [5, 1, 2, 3, 4, 0],
            [1, 0, 2, 3, 5, 4], [1, 2, 0, 5, 3, 4],
            [1, 2, 3, 0, 5, 4], [0, 5, 1, 2, 3, 4]]
    names = [*MODELS, 'low_funding']
    scores = {name: np.array([seq], dtype=float) for name, seq in zip(names, seqs)}
    spec = {'neural_weights': dict(zip(MODELS, [1., 2., 1., 1., 1.])),
            'factor_key': 'low_funding', 'neural_fraction': .5}
    def unit(seq):
        v = np.zeros(n)
        v[np.argmin(seq)] = -1
        v[np.argmax(seq)] = 1
        return .1 * v / np.linalg.norm(v)
    neural_raw = sum(weight * unit(scores[name][0]) for name, weight in spec['neural_weights'].items()) / 6
    neural = .1 * neural_raw / np.linalg.norm(neural_raw)
    factor = unit(scores['low_funding'][0])
    mixed = (neural + factor) * .5
    expected = .05 * mixed / np.linalg.norm(mixed)
    actual = target_weights(0, c, scores, spec, n)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert np.linalg.norm(actual) == pytest.approx(.05)


def test_exit_overrides_band_and_caps_only_reduce():
    from institutional_execution import decide
    c = {'E': np.array([True, False, True]), 'idx': np.array([0, 2]), 'cov': np.eye(2)}
    target = np.array([.2, 0., -.2])
    old = np.array([.199, .002, -.199])
    actual = decide(target, old, old, c)
    assert actual[1] == 0
    assert np.max(np.abs(actual)) <= .2 + 1e-12
    assert np.abs(actual).sum() <= 3 + 1e-12
    assert abs(actual.sum()) <= .5 + 1e-12
    assert np.linalg.norm(actual[c['idx']]) <= .05 + 1e-12


def test_replay_next_open_exit_funding_costs_and_accounting(monkeypatch):
    import institutional_execution as execution
    from unittest.mock import patch
    import config
    idx = pd.date_range('2024-01-01', periods=6*65+19, freq='4h')
    symbols = ['AAA', 'BBB']
    start = idx[6*64]
    end = start + pd.Timedelta(days=3)
    class Market:
        index = idx
        close = np.full((len(idx), 2), 100.)
        funding = np.zeros((len(idx), 2))
        def eligible(self, t): return np.ones(2, dtype=bool)
        def daily_quote_volume(self, t): return np.full(2, 1e8)
    m = Market()
    m.symbols = symbols
    data = {}
    for s in symbols:
        f = pd.DataFrame({'open': 100., 'close': 100.}, index=idx)
        # Exact entry open sees old zero position, +1ms sees new; exact exit sees old.
        events = [(start + pd.Timedelta(hours=4), .7),
                  (start + pd.Timedelta(hours=4, milliseconds=1), .01),
                  (start + pd.Timedelta(days=1, hours=4), .02),
                  (start + pd.Timedelta(days=1, hours=4, milliseconds=1), .5)]
        events += [(t, 0.) for t in pd.date_range(start - pd.Timedelta(days=60), end, freq='8h', inclusive='left')]
        events.sort()
        f.attrs['funding_events'] = tuple((int(t.value//10**6), v) for t, v in events)
        data[s] = f
    scores = {k: np.ones((len(idx), 2)) for k in (*MODELS, 'low_funding', 'funding_momentum')}
    scores['tft'][6*65:, 0] = np.nan  # first symbol leaves common E at second signal
    # Known portfolio decouples ledger test from rank and covariance calculation.
    monkeypatch.setattr(execution, 'target_weights', lambda t, c, scores, spec, n: np.array([.1, 0.]))
    with patch.object(config, 'SYMBOLS', symbols):
        runs = [execution.replay(m, data, scores, {}, start, end, cost_multiplier=k).result for k in (1, 2)]
        again = execution.replay(m, data, scores, {}, start, end, cost_multiplier=1).result
    for run, multiplier in zip(runs, (1, 2)):
        trades = run.trades
        assert len(trades) == 2
        assert trades[0]['timestamp'] == start + pd.Timedelta(hours=4)
        assert trades[1]['timestamp'] == start + pd.Timedelta(days=1, hours=4)
        assert trades[1]['weight_after'] == 0
        assert run.metrics['funding_pnl'] == pytest.approx(-trades[0]['value'] * .03)
        assert run.metrics['trading_cost'] == pytest.approx(sum(t['value'] for t in trades) * .0009 * multiplier)
        assert run.metrics['final_equity'] == pytest.approx(10000 + run.metrics['price_pnl'] + run.metrics['funding_pnl'] - run.metrics['trading_cost'])
        assert run.positions_history.iloc[-1]['leverage'] == 0
    pd.testing.assert_series_equal(runs[0].equity_curve, again.equity_curve)
    assert runs[0].trades == again.trades


def test_funding_and_candle_missing_fail_closed():
    from backtest import Backtester
    idx = pd.date_range('2025-01-01', periods=3, freq='4h')
    data = {'A': pd.DataFrame({'open': 100., 'close': 100.}, index=idx)}
    with pytest.raises(ValueError):
        Backtester._funding_arrays(data, ['A'], idx)
    data['A'].attrs['funding_missing'] = True
    with pytest.raises(ValueError):
        Backtester._funding_arrays(data, ['A'], idx)
    data['A'].attrs.clear()
    data['A']['funding_settle'] = [0., np.nan, 0.]
    with pytest.raises(ValueError):
        Backtester._funding_arrays(data, ['A'], idx)


def test_replay_rejects_funding_events_entirely_outside_evaluation():
    from institutional_execution import replay
    idx = pd.date_range('2024-01-01', periods=6*63+7, freq='4h')
    start, end = idx[6*61], idx[6*62]
    class Market:
        index = idx
        symbols = ['A', 'B']
        close = np.full((len(idx), 2), 100.)
        funding = np.zeros((len(idx), 2))
        def eligible(self, t): return np.ones(2, dtype=bool)
        def daily_quote_volume(self, t): return np.full(2, 1e8)
    data = {}
    for s in Market.symbols:
        frame = pd.DataFrame({'open': 100., 'close': 100.}, index=idx)
        frame.attrs['funding_events'] = tuple((int(t.value // 10**6), .01) for t in pd.date_range(start - pd.Timedelta(days=60), start - pd.Timedelta(hours=8), freq='8h'))
        data[s] = frame
    scores = {name: np.ones((len(idx), 2)) for name in (*MODELS, 'low_funding', 'funding_momentum')}
    spec = {'neural_weights': {'tft': 1.}, 'factor_key': None, 'neural_fraction': 1.}
    with pytest.raises(ValueError, match='(?i)funding'):
        replay(Market(), data, scores, spec, start, end)


def test_band_does_not_block_target_reversal_during_smoothing():
    from institutional_execution import decide
    c = {'E': np.array([True]), 'idx': np.array([0]), 'cov': np.array([[.01]])}
    previous = np.array([.004])
    current = np.array([.004])
    target = np.array([-.001])
    actual = decide(target, previous, current, c)
    # Smooth but do not restore the old position merely because the difference is small.
    np.testing.assert_allclose(actual, .3 * target + .7 * previous, atol=1e-15)


def test_replay_rejects_missing_funding_in_required_factor_lookback():
    from institutional_execution import replay
    idx = pd.date_range('2024-01-01', periods=6*63+7, freq='4h')
    start, end = idx[6*61], idx[6*62]
    class Market:
        index = idx
        symbols = ['A', 'B']
        close = np.full((len(idx), 2), 100.)
        funding = np.zeros((len(idx), 2))
        def eligible(self, t): return np.ones(2, dtype=bool)
        def daily_quote_volume(self, t): return np.full(2, 1e8)
    m = Market()
    m.funding[:6*61] = np.nan
    data = {}
    for s in m.symbols:
        frame = pd.DataFrame({'open': 100., 'close': 100.}, index=idx)
        frame.attrs['funding_events'] = tuple((int(t.value // 10**6), 0.) for t in pd.date_range(start, end, freq='8h'))
        data[s] = frame
    scores = {name: np.ones((len(idx), 2)) for name in (*MODELS, 'low_funding', 'funding_momentum')}
    spec = {'neural_weights': {'tft': 1.}, 'factor_key': None, 'neural_fraction': 1.}
    with pytest.raises(ValueError, match='(?i)funding'):
        replay(m, data, scores, spec, start, end)


def test_constant_score_inherits_stable_order_tie_break():
    from institutional_execution import rank_portfolio
    c = {'idx': np.arange(6), 'vol30': np.ones(6)}
    actual = rank_portfolio(np.ones(6), c)
    # Matches Ensemble.xs_score stable sorting: first short, last long.
    # These positions are an order-dependent tie convention, not predictive information.
    np.testing.assert_array_equal(actual, [-1., 0., 0., 0., 0., 1.])
