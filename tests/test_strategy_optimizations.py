"""Unit and contract tests for the cross-sectional TFT & execution optimizations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import institutional_execution as ie
import institutional_signals as isig
import tft_ablation_data as tdata
import tft_ablation_models as tmodels
import xs_features as xsf
import xs_seq_models as seq_models


def _reference_xs_rank(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Original per-day DataFrame rank implementation for parity verification."""
    T, N, K = raw.shape
    out = np.zeros((T, N, K), dtype=float)
    for t in range(T):
        m = mask[t]
        if m.sum() < 2:
            continue
        sub = raw[t, m]
        df = pd.DataFrame(sub)
        r = df.rank(axis=0, method='average', na_option='keep').to_numpy()
        n = df.notna().sum(axis=0).to_numpy()
        with np.errstate(invalid='ignore', divide='ignore'):
            z = np.where(n >= 2, (r - 1.0) / np.maximum(n - 1.0, 1.0) * 2.0 - 1.0, 0.0)
        z = np.where(np.isfinite(z), z, 0.0)
        out[t, m] = z
    return out


def test_vectorized_xs_rank_exact_parity_with_reference():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(45, 20, 8)).astype(np.float64)
    # Inject ties, NaNs, +inf, -inf, and sparse mask rows
    raw[0, :6, 0] = 3.14159
    raw[1, 2:10, 1] = -2.0
    raw[rng.random(raw.shape) < 0.15] = np.nan
    raw[2, 3, 2] = np.inf
    raw[2, 4, 2] = -np.inf
    mask = rng.random((45, 20)) > 0.25
    mask[5] = False
    mask[6, :] = False
    mask[6, 3] = True  # only 1 valid coin (< 2)

    expected = _reference_xs_rank(raw, mask)
    actual = xsf.xs_rank(raw, mask)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)


def test_const_corr_shrink_properties():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 0.02, size=(60, 12)) + rng.normal(0.0, 0.015, size=(60, 1))
    cov = np.cov(r, rowvar=False)
    # Identity when shrink=0 and diag_shrink=0
    np.testing.assert_allclose(ie.const_corr_shrink(cov, 0.0, 0.0), cov, rtol=1e-12, atol=1e-12)

    shrunk = ie.const_corr_shrink(cov, shrink=0.3, diag_shrink=0.0)
    # Diagonal variances are preserved exactly when diag_shrink=0
    np.testing.assert_allclose(np.diag(shrunk), np.diag(cov), rtol=1e-12, atol=1e-12)
    # Positive semi-definite
    eigvals = np.linalg.eigvalsh(shrunk)
    assert (eigvals >= -1e-12).all()
    # Dispersion of off-diagonal correlations is strictly reduced
    std = np.sqrt(np.diag(cov))
    corr_orig = cov / np.outer(std, std)
    corr_shrunk = shrunk / np.outer(std, std)
    off = ~np.eye(12, dtype=bool)
    assert np.std(corr_shrunk[off]) < np.std(corr_orig[off])


def test_horizon_weighted_scores_scale_and_nan_propagation():
    rng = np.random.default_rng(11)
    path = rng.normal(size=(10, 6, 7)).astype(np.float64)
    path[2, 1, 4] = np.nan
    s_equal = ie.horizon_weighted_scores(path, gamma=1.0)
    np.testing.assert_allclose(s_equal, path.sum(axis=2), rtol=1e-12, atol=1e-12)
    assert np.isnan(s_equal[2, 1])

    # A unit impulse at horizon 0 vs horizon 6 under gamma=0.80
    impulse = np.zeros((2, 1, 7), dtype=np.float64)
    impulse[0, 0, 0] = 1.0
    impulse[1, 0, 6] = 1.0
    s_decay = ie.horizon_weighted_scores(impulse, gamma=0.80)
    assert s_decay[0, 0] > s_decay[1, 0]
    # Uniform 1.0 across all 7 horizons sums to sum(0.80**h for h in range(7))
    ones = np.ones((1, 1, 7), dtype=np.float64)
    expected_sum = sum(0.80 ** h for h in range(7))
    np.testing.assert_allclose(ie.horizon_weighted_scores(ones, gamma=0.80), [[expected_sum]], rtol=1e-12)


def test_context_conditioned_tft_bottleneck_param_compression_and_forward():
    tft_16 = seq_models.build('tft', 24, 60, d=16)
    tft_32 = seq_models.build('tft', 24, 60, d=32)
    ctx_16 = seq_models.build('tft_ctx_bn', 24, 60, d=16, d_var=8)
    ctx_32 = seq_models.build('tft_ctx_bn', 24, 60, d=32, d_var=8)

    assert seq_models.n_params(tft_16) == 52781
    assert seq_models.n_params(tft_32) == 183009
    assert seq_models.n_params(ctx_16) == 30025  # 43.1% smaller than standard d=16 TFT
    assert seq_models.n_params(ctx_32) == 73629  # 59.8% smaller than standard d=32 TFT

    x = torch.randn(10, 28, 24)
    out = ctx_32(x)
    assert out['pred'].shape == (10, 7)
    assert out['vsn_weights'].shape == (10, 28, 20)
    torch.testing.assert_close(
        out['vsn_weights'].sum(dim=-1),
        torch.ones(10, 28),
        rtol=1e-5,
        atol=1e-5,
    )
    loss = out['pred'].pow(2).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ctx_32.parameters())


def test_enhanced_features_v2_shape_and_causality():
    rng = np.random.default_rng(19)
    T, N = 20, 8
    names = list(xsf.FEATURES)
    raw = rng.normal(size=(T, N, len(names))).astype(np.float32)
    mask = np.ones((T, N), dtype=bool)
    mask[:, -1] = False
    panel = xsf.Panel(
        bars=np.arange(T) * 6,
        timestamps=pd.date_range('2024-01-01', periods=T, freq='D'),
        symbols=[f'COIN{i}' for i in range(N)],
        X=np.zeros_like(raw),
        raw=raw,
        mask=mask,
        cost=np.zeros((T, N), dtype=np.float32),
        fwd={},
        label_end={},
    )
    base = rng.normal(size=(T, N, 14)).astype(np.float32)
    f_v1 = tdata.enhanced_features(panel, base)
    f_v2 = tdata.enhanced_features_v2(panel, base)
    assert f_v2.shape == (T, N, 24)
    assert np.isfinite(f_v2).all()
    # Market-state channels at indices 18..21 are identical between v1 and v2
    np.testing.assert_allclose(f_v1[:, :, 18:22], f_v2[:, :, 18:22], rtol=1e-6, atol=1e-6)

    # Check causality: perturbing row t >= 12 must not affect rows < 12
    raw_perturbed = raw.copy()
    raw_perturbed[12:] = rng.normal(size=raw_perturbed[12:].shape).astype(np.float32) * 10.0
    panel_perturbed = xsf.Panel(
        bars=panel.bars,
        timestamps=panel.timestamps,
        symbols=panel.symbols,
        X=panel.X,
        raw=raw_perturbed,
        mask=panel.mask,
        cost=panel.cost,
        fwd={},
        label_end={},
    )
    f_v2_pert = tdata.enhanced_features_v2(panel_perturbed, base)
    np.testing.assert_array_equal(f_v2[:12], f_v2_pert[:12])


def test_prestaged_batch_loss_matches_batch_loss_and_fit_options():
    rng = np.random.default_rng(31)
    F = rng.normal(size=(12, 6, 24)).astype(np.float32)
    mask = np.ones((12, 6), dtype=bool)
    exec_mask = np.ones((12, 6), dtype=bool)
    exec_mask[:, 4:] = False
    Yz = rng.normal(size=(12, 6, 7)).astype(np.float32)
    Yz[2, 0, 3] = np.nan

    torch.manual_seed(5)
    model = seq_models.build('tft_ctx_bn', 24, 6, d=24, d_var=8).eval()
    targets = np.array([2, 3, 4])
    block = tmodels._prepare_block(
        F, mask, Yz, targets, 1, True, exec_mask=exec_mask, horizon_gamma=0.80
    )
    l1 = tmodels._prestaged_batch_loss(model, block, True, exec_loss_weight=0.5)
    l2 = tmodels._batch_loss(
        model, F, mask, Yz, targets, 1, True,
        exec_mask=exec_mask, exec_loss_weight=0.5, horizon_gamma=0.80
    )
    for a, b in zip(l1, l2):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)

    timestamps = pd.date_range('2024-01-01', periods=12, freq='D')
    pred_fn = tmodels.fit(
        'tft_rank_cost_state', F, mask, Yz,
        np.arange(7), np.arange(7, 10),
        seed=3, max_epochs=2, timestamps=timestamps,
        model_kind='tft_ctx_bn', d_model=24, d_var=8,
        weight_decay=1e-4, exec_mask=exec_mask, exec_loss_weight=0.5,
        early_stop_metric='rank_cost', horizon_gamma=0.80,
    )
    scores, path = pred_fn(np.array([10, 11]), return_path=True)
    w = np.power(0.80, np.arange(7, dtype=np.float64))
    w = w * (7.0 / w.sum())
    expected_scores = ie.horizon_weighted_scores(path, weights=w)
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-6, atol=1e-6)


class _DummySignalMarket:
    def __init__(self, n_days=40, n_coins=5, seed=13):
        rng = np.random.default_rng(seed)
        self.index = pd.date_range('2023-10-01', periods=n_days * 6, freq='4h')
        self.symbols = [f'C{i}' for i in range(n_coins)]
        self.N = n_coins
        self.extras_lag_days = 2
        rets = rng.normal(0.0002, 0.01, size=(len(self.index), n_coins))
        self.close = 100.0 * np.exp(np.cumsum(rets, axis=0))
        self.quote_vol = rng.uniform(5e7, 2e8, size=(len(self.index), n_coins))
        self.funding = rng.normal(0.0001, 0.0003, size=(len(self.index), n_coins))
        self.first_idx = np.zeros(n_coins, dtype=int)

    def eligible(self, t):
        return np.ones(self.N, dtype=bool)


def test_structured_carry_momentum_scores_causality_and_contracts():
    m = _DummySignalMarket()
    # Default factor_scores and variant_specs preserve exact legacy keys
    base_factors = isig.factor_scores(m)
    assert set(base_factors.keys()) == {'low_funding', 'funding_momentum'}
    base_specs = isig.variant_specs()
    assert len(base_specs) == 11

    ext_factors = isig.factor_scores(m, include_extended=True)
    assert 'structured_carry_momentum' in ext_factors
    ext_specs = isig.variant_specs(include_extended=True)
    assert 'tft_plus_structured_carry_momentum' in ext_specs

    s1 = isig.structured_carry_momentum_scores(m)
    assert s1.shape == (len(m.index), m.N)
    # Non-00:00 UTC bars must be NaN
    non_midnight = np.asarray(m.index.hour) != 0
    assert np.isnan(s1[non_midnight]).all()
    # Causality check: mutating future prices/funding after bar 180 cannot alter scores <= 180
    m2 = _DummySignalMarket()
    m2.close[181:] *= 5.0
    m2.funding[181:] += 0.05
    s2 = isig.structured_carry_momentum_scores(m2)
    np.testing.assert_allclose(s1[:181], s2[:181], rtol=0.0, atol=1e-15, equal_nan=True)


def test_causal_score_ema_causality_nan_mask_and_window_reset():
    idx = pd.date_range('2024-01-01', periods=10 * 6, freq='4h')
    rng = np.random.default_rng(99)
    raw = np.full((len(idx), 4), np.nan, dtype=float)
    bars = np.flatnonzero(np.asarray(idx.hour) == 0)
    raw[bars] = rng.normal(0.0, 1.0, size=(len(bars), 4))
    raw[bars[3], 1] = np.nan  # missing coin on day 3

    ema1 = ie.causal_score_ema(raw, alpha=0.42, index=idx, start='2024-01-01')
    # Exact NaN mask preservation on decision bars
    assert np.array_equal(np.isfinite(ema1[bars]), np.isfinite(raw[bars]))
    # First decision bar equals raw score
    np.testing.assert_allclose(ema1[bars[0]], raw[bars[0]], rtol=0.0, atol=1e-15)
    # Second decision bar equals 0.42 * raw[1] + 0.58 * raw[0]
    np.testing.assert_allclose(
        ema1[bars[1]], 0.42 * raw[bars[1]] + 0.58 * raw[bars[0]], rtol=0.0, atol=1e-15
    )

    # Strict causality: mutating future bars after bars[5] cannot change ema <= bars[5]
    raw_mut = raw.copy()
    raw_mut[bars[6]:] += 100.0
    ema2 = ie.causal_score_ema(raw_mut, alpha=0.42, index=idx, start='2024-01-01')
    np.testing.assert_allclose(ema1[:bars[5] + 1], ema2[:bars[5] + 1], rtol=0.0, atol=1e-15, equal_nan=True)

    # Independent window start reset: mutating bars before start cannot affect >= start
    raw_pre = raw.copy()
    raw_pre[:bars[4]] -= 50.0
    ema_reset_a = ie.causal_score_ema(raw, alpha=0.42, index=idx, start=idx[bars[4]])
    ema_reset_b = ie.causal_score_ema(raw_pre, alpha=0.42, index=idx, start=idx[bars[4]])
    np.testing.assert_allclose(ema_reset_a[bars[4]:], ema_reset_b[bars[4]:], rtol=0.0, atol=1e-15, equal_nan=True)


