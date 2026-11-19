from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from xs_features import FEATURES, Panel, build_panel
from xs_seq import CHANNELS, step_features
from tft_ablation_data import ADDED_CHANNELS, enhanced_features, strict_path_targets


def feature_panel():
    raw = np.full((1, 4, len(FEATURES)), np.nan)
    for name, values in {
        'fund_28d': [-.02, .01, .04, 9.],
        'fund_7d': [-.007, .007, .035, 5.],
        'nr_28d': [1., -1., 3., -50.],
        'nr_1d': [-1., 1., 3., -100.],
        'vol_28': [.1, .2, .3, 99.],
    }.items():
        raw[0, :, FEATURES.index(name)] = values
    return Panel(bars=np.array([0]), timestamps=pd.DatetimeIndex(['2025-01-01']),
                 symbols=list('ABCD'), X=np.zeros_like(raw), raw=raw,
                 mask=np.array([[True, True, True, False]]), cost=np.zeros((1, 4)))


def test_enhanced_values_mask_clips_and_base():
    p = feature_panel()
    base = np.arange(56, dtype=np.float32).reshape(1, 4, 14)
    result = enhanced_features(p, base)
    assert result.shape == (1, 4, 24) and len(CHANNELS) == 14 and len(ADDED_CHANNELS) == 10
    np.testing.assert_array_equal(result[:, :, :14], base)
    x = result[0, :, 14:]
    np.testing.assert_allclose(x[:, 0], [-1, 0, 1, 0])
    np.testing.assert_allclose(x[:, 1], [-2, 1, 4, 5])
    np.testing.assert_allclose(x[:, 3], [0, 0, -1, 0])
    np.testing.assert_allclose(x[:, 4], 1, atol=1e-6)
    np.testing.assert_allclose(x[:, 5], .2*np.sqrt(365), rtol=1e-6)
    np.testing.assert_allclose(x[:, 6], np.sqrt(8/3), rtol=1e-6)
    np.testing.assert_allclose(x[:, 7], 1/3, rtol=1e-6)
    # Ineligible outlier does not enter rank or market statistics.
    assert x[3, 0] == 0 and x[3, 4] == pytest.approx(1)


def test_nonfinite_features_indicators_and_ties():
    p = feature_panel()
    p.raw[0, 0, FEATURES.index('fund_28d')] = np.inf
    p.raw[0, 1, FEATURES.index('nr_28d')] = np.nan
    p.raw[0, 0, FEATURES.index('nr_28d')] = 3
    p.raw[0, 2, FEATURES.index('nr_28d')] = 3
    result = enhanced_features(p, np.zeros((1, 4, 14), dtype=np.float32))[0, :, 14:]
    assert np.isfinite(result).all()
    assert result[0, 0] == 0 and result[0, 1] == 0 and result[0, 2] == 0
    assert result[0, 8] == 1 and result[1, 9] == 1
    assert result[0, 3] == 0 and result[2, 3] == 0  # tied momentum ranks are zero
    assert result[0, 7] == pytest.approx(1.0)


def test_strict_funding_windows_and_mask_independence():
    n, T = 3, 50
    close = np.full((T, n), 100.)
    settle = np.column_stack([100 + np.arange(T)*x for x in (.1, .2, .3)])
    funding = np.zeros((T, n))
    funding[0, 1] = np.nan  # excluded start boundary
    funding[3, 0] = np.nan  # first interval only
    funding[12, 1] = np.nan  # included end of second interval
    m = SimpleNamespace(T=T, N=n, close=close, settle_close=settle, funding=funding,
                        index=pd.date_range('2024-01-01', periods=T, freq='4h'))
    p = SimpleNamespace(bars=np.array([0]), mask=np.ones((1, n), dtype=bool),
                        fwd={1: np.ones((1, n)), 7: np.ones((1, n))})
    before = p.mask.copy()
    yz, audit = strict_path_targets(m, p)
    assert yz.shape == (1, 3, 7)
    assert np.isnan(yz[0, 0, 0]) and np.isfinite(yz[0, 1:, 0]).all()
    assert np.isfinite(yz[0, [0, 2], 1]).all() and np.isnan(yz[0, 1, 1])
    assert np.isfinite(p.fwd[1][0, 1]) and np.isnan(p.fwd[1][0, 0])
    assert np.isnan(p.fwd[7][0, :2]).all() and np.isfinite(p.fwd[7][0, 2])
    np.testing.assert_array_equal(p.mask, before)
    assert audit['finite_price_minus_funding_labels_invalidated_by_missing_coverage'] == 2


def test_feature_pipeline_does_not_consume_future_values():
    T, n = 6*230, 5
    index = pd.date_range('2023-01-01', periods=T, freq='4h')
    t = np.arange(T)[:, None]
    close = 100 + t * np.arange(1, n+1)[None, :] / 500 + np.sin(t / 11 + np.arange(n))
    def market(close, funding):
        m = SimpleNamespace(index=index, symbols=[str(i) for i in range(n)], N=n, T=T,
                            close=close, settle_close=close.copy(), funding=funding,
                            quote_vol=np.full((T, n), 1e8), first_idx=np.zeros(n, dtype=int))
        m.eligible = lambda t: np.ones(n, dtype=bool)
        m.daily_quote_volume = lambda t: np.full(n, 1e9)
        m.slippage = lambda t: np.full(n, .0005)
        return m
    funding = np.full((T, n), .0001)
    first = build_panel(market(close.copy(), funding.copy()))
    future = 6*200
    changed_close, changed_funding = close.copy(), funding.copy()
    changed_close[future:] *= 4
    changed_funding[future:] = .5
    second = build_panel(market(changed_close, changed_funding))
    before = first.bars < future
    np.testing.assert_array_equal(first.mask[before], second.mask[before])
    np.testing.assert_allclose(step_features(first)[before], step_features(second)[before], equal_nan=True)
    np.testing.assert_allclose(enhanced_features(first)[before], enhanced_features(second)[before], equal_nan=True)


def test_inherited_funding_alignment_has_future_dependency():
    from universe import align_funding
    index = pd.date_range('2024-01-01', periods=4, freq='4h')
    early = pd.Series([.001, .002], index=index[[0, 2]])
    late = pd.Series([.001, .002], index=index[[0, 3]])
    assert align_funding(early, index)[1] == 0
    assert np.isnan(align_funding(late, index)[1])


def test_causal_funding_prefix_invariance_and_boundaries():
    from tft_ablation_data import causal_funding_grid
    idx = pd.date_range('2024-01-01', periods=8, freq='4h')
    # The later settlement can no longer alter the previously closed 04:00 bucket.
    early = pd.Series([.001, .002], index=idx[[1, 3]])
    late = pd.Series([.001, .002], index=idx[[1, 6]])
    a = causal_funding_grid(idx, early)
    b = causal_funding_grid(idx, late)
    np.testing.assert_allclose(a[:3], b[:3], equal_nan=True)
    np.testing.assert_allclose(b[:7], [np.nan, .001, 0, np.nan, np.nan, np.nan, .002], equal_nan=True)
    # Full history and a data prefix produce identical values in the prefix.
    cutoff = idx[5]
    prefix = early.loc[early.index < cutoff]
    np.testing.assert_allclose(causal_funding_grid(idx[:5], prefix), a[:5], equal_nan=True)
    assert np.isnan(causal_funding_grid(idx, None)).all()


def test_causal_funding_rejects_unusable_events():
    from tft_ablation_data import causal_funding_grid
    idx = pd.date_range('2024-01-01', periods=3, freq='4h')
    with pytest.raises(ValueError, match='finite'):
        causal_funding_grid(idx, pd.Series([np.nan], index=idx[:1]))
    with pytest.raises(ValueError, match='unique'):
        causal_funding_grid(idx, pd.Series([.01, .02], index=idx[[0, 0]]))
