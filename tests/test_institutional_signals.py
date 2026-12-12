"""Frozen signal definitions, missingness and point-in-time behavior."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import institutional_signals as signals


def test_fixed_variant_matrix_and_neural_sleeve_weights():
    specs = signals.variant_specs()
    five = {'stec_tft': 1., 'tft': 2., 'listnet_h7': 1.,
            'attn_listnet_h1': 1., 'sharpe_net_h1': 1.}
    bases = {'tft': {'tft': 1.}, 'stec_tft': {'stec_tft': 1.}, 'five_tft2': five}
    expected = set(bases) | {'low_funding', 'funding_momentum'}
    for base, weights in bases.items():
        assert specs[base] == dict(neural_weights=weights, factor_key=None, neural_fraction=1.)
        for factor in ('low_funding', 'funding_momentum'):
            name = f'{base}_plus_{factor}'
            expected.add(name)
            assert specs[name] == dict(neural_weights=weights, factor_key=factor, neural_fraction=.5)
    for factor in ('low_funding', 'funding_momentum'):
        assert specs[factor] == dict(neural_weights={}, factor_key=factor, neural_fraction=0.)
    assert set(specs) == expected and len(specs) == 11
    # A 50% neural sleeve gives TFT 1/6 of the total, not 2/7.
    assert .5 * five['tft'] / sum(five.values()) == pytest.approx(1 / 6)
    specs['five_tft2']['neural_weights']['tft'] = 999
    assert signals.variant_specs()['five_tft2']['neural_weights']['tft'] == 2.
    assert specs['five_tft2_plus_low_funding']['neural_weights']['tft'] == 2.


def test_rank_formula_ties_missing_and_grid(monkeypatch):
    index = pd.date_range('2024-01-01', periods=18, freq='4h')
    m = SimpleNamespace(index=index, symbols=list('abcd'), extras_lag_days=2)
    fund = np.array([[1., 2., 2., np.nan], [np.nan, np.nan, 7., np.nan],
                     [4., 3., 2., 1.]])
    nr = np.array([[4., 1., np.nan, 2.], [1., 2., 3., 4.],
                   [1., 2., 3., 4.]])
    def raw(market, bars):
        assert market is m
        np.testing.assert_array_equal(bars, [0, 6, 12])
        return {'fund_28d': pd.DataFrame(fund), 'nr_28d': pd.DataFrame(nr)}
    monkeypatch.setattr(signals, 'raw_features', raw)
    scores = signals.factor_scores(m)
    np.testing.assert_allclose(scores['low_funding'][0], [1, -.5, -.5, np.nan], equal_nan=True)
    np.testing.assert_allclose(scores['funding_momentum'][0], [1, -.75, np.nan, np.nan], equal_nan=True)
    assert np.isnan(scores['low_funding'][6]).all()  # one finite rank is undefined
    assert np.isnan(scores['funding_momentum'][6]).all()
    assert np.isnan(scores['low_funding'][np.arange(18) % 6 != 0]).all()
    assert np.isnan(scores['funding_momentum'][np.arange(18) % 6 != 0]).all()
    np.testing.assert_allclose(scores['funding_momentum'][12], [-1, -1/3, 1/3, 1])


def test_market_must_have_two_day_extras_lag():
    for lag in (None, 0, 1, 3):
        with pytest.raises(ValueError, match='extras_lag_days=2'):
            signals.factor_scores(SimpleNamespace(extras_lag_days=lag))


@pytest.mark.parametrize('cov_scale', [1., 1e-6], ids=['target-vol', 'gross-capped'])
def test_execution_uses_fixed_half_sleeves_and_normalizes_five_models(cov_scale):
    from institutional_execution import rank_portfolio, target_weights

    n = 6
    c = {'idx': np.arange(n), 'cov': np.diag(np.linspace(.02, .07, n)) * cov_scale,
         'vol30': np.linspace(.2, .4, n)}
    scores = {
        'stec_tft': np.array([[0, 1, 2, 3, 4, 5.]]),
        'tft': np.array([[5, 2, 1, 0, 3, 4.]]),
        'listnet_h7': np.array([[1, 2, 3, 4, 5, 0.]]),
        'attn_listnet_h1': np.array([[2, 3, 5, 1, 0, 4.]]),
        'sharpe_net_h1': np.array([[3, 0, 1, 5, 4, 2.]]),
        'low_funding': np.array([[0, 4, 5, 3, 2, 1.]]),
    }
    specs = signals.variant_specs()
    five = specs['five_tft2']['neural_weights']
    def expected_scale(w, target, gross_limit):
        volatility = np.sqrt(max(float(w @ c['cov'] @ w), 1e-12))
        scaled = w * target / volatility
        return scaled * min(1., gross_limit / np.abs(scaled).sum())

    components = sum(weight * expected_scale(rank_portfolio(scores[name][0], c), .1, 10.)
                     for name, weight in five.items()) / sum(five.values())
    neural_sleeve = expected_scale(components, .1, 10.)
    factor_sleeve = expected_scale(rank_portfolio(scores['low_funding'][0], c), .1, 10.)
    expected_neural = expected_scale(neural_sleeve, .05, 3.)
    expected_factor = expected_scale(factor_sleeve, .05, 3.)
    expected_blend = expected_scale(.5 * neural_sleeve + .5 * factor_sleeve, .05, 3.)
    neural = target_weights(0, c, scores, specs['five_tft2'], n)
    factor = target_weights(0, c, scores, specs['low_funding'], n)
    blended = target_weights(0, c, scores, specs['five_tft2_plus_low_funding'], n)
    np.testing.assert_allclose(neural, expected_neural)
    np.testing.assert_allclose(factor, expected_factor)
    np.testing.assert_allclose(blended, expected_blend)
    assert not np.allclose(blended, .5 * neural + .5 * factor)
    volatility = np.sqrt(blended @ c['cov'] @ blended)
    if cov_scale == 1.:
        assert volatility == pytest.approx(.05)
        assert np.abs(blended).sum() < 3.
    else:
        assert np.abs(blended).sum() == pytest.approx(3.)
        assert volatility < .05


def test_missing_component_uses_common_mask_for_every_variant():
    from institutional_execution import context, target_weights

    n, t = 6, 360
    m = SimpleNamespace(symbols=list('abcdef'), index=pd.date_range('2023-01-01', periods=t+1, freq='4h'),
        close=np.full((t+1, n), 100.), eligible=lambda _: np.ones(n, dtype=bool),
        daily_quote_volume=lambda _: np.full(n, 1e8))
    names = ('stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1',
             'low_funding', 'funding_momentum')
    scores = {name: np.tile(np.arange(n, dtype=float), (t+1, 1)) for name in names}
    scores['listnet_h7'][t, 2] = np.nan
    c = context(m, scores, t)
    np.testing.assert_array_equal(c['E'], [True, True, False, True, True, True])
    for spec in signals.variant_specs().values():
        assert target_weights(t, c, scores, spec, n)[2] == 0.


def test_actual_raw_features_cannot_use_future_observations():
    rng = np.random.default_rng(521)
    n, k = 100 * 6, 6
    m = SimpleNamespace(index=pd.date_range('2023-01-01', periods=n, freq='4h'),
        close=100 * np.exp(np.cumsum(rng.normal(0, .01, (n, k)), axis=0)),
        funding=rng.normal(.00001, .00003, (n, k)), quote_vol=np.full((n, k), 1e8),
        first_idx=np.zeros(k), symbols=[str(i) for i in range(k)], N=k, extras_lag_days=2)
    before = signals.factor_scores(m)
    cut = 80 * 6
    assert np.isfinite(before['funding_momentum'][cut-6]).all()
    m.close[cut:] *= 2
    m.funding[cut:] = .5
    m.quote_vol[cut:] *= 10
    after = signals.factor_scores(m)
    for key in before:
        np.testing.assert_allclose(before[key][:cut], after[key][:cut], rtol=0, atol=0, equal_nan=True)
