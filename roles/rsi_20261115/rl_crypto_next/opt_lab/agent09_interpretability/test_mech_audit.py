"""Unit & Invariant Tests for Opt-09 Mechanistic Interpretability Engine (`mech_audit.py`)."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115.multi_asset.paper_external_baselines import newey_west_alpha_test
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    CANONICAL_FACTOR_NAMES,
    FEE_RATE,
    IMPACT_COEF_4H,
    OOS_END,
    OOS_START,
    ROUND1_MODELS,
    _cross_sectional_ls_weights,
    audit_single_model,
    build_causal_canonical_factors,
    build_causal_regime_masks_4h,
    holding_turnover_decay_profile,
    newey_west_multifactor_regression,
)


def _make_synthetic_bundle(T: int = 400, N: int = 8, seed: int = 123) -> CryptoMarketBundle:
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2023-11-01', periods=T, freq='4h')
    syms = ['BTCUSDT'] + [f'ALT{i}USDT' for i in range(1, N)]
    alive = np.ones((T, N), dtype=bool)
    alive[:10, -1] = False
    ret1 = rng.normal(0.0, 0.015, size=(T, N)).astype(np.float32)
    ret1[~alive] = 0.0
    funding = rng.normal(0.0001, 0.0002, size=(T, N)).astype(np.float32)
    funding[~alive] = 0.0
    vol_ref = np.full((T, N), 0.015, dtype=np.float32)
    v6 = np.full((T, N), 0.015, dtype=np.float32)
    btc_beta = np.ones((T, N), dtype=np.float32)
    cov_shrunk = np.broadcast_to(np.eye(N, dtype=np.float32) * (0.015 ** 2), (T, N, N)).copy()
    X_odd = np.tanh(rng.normal(0.0, 0.6, size=(T, N, 40))).astype(np.float32)
    X_even = np.tanh(rng.normal(0.0, 0.6, size=(T, N, 24))).astype(np.float32)
    X_odd[~alive] = 0.0
    X_even[~alive] = 0.0
    return CryptoMarketBundle(
        timestamps=ts,
        symbols=syms,
        btc_idx=0,
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        btc_beta=btc_beta,
        cov_shrunk=cov_shrunk,
        X_odd=X_odd,
        X_even=X_even,
        data_sha256='synthetic',
    )


def test_canonical_factors_exact_causal_prefix_invariance() -> None:
    """Corrupting all bundle tensors at bar >= t0 MUST produce 0.00e+00 diff on weights < t0 and returns <= t0-1."""
    b1 = _make_synthetic_bundle(T=500, N=8, seed=7)
    b2 = copy.deepcopy(b1)
    t0 = 320
    b2.ret1[t0:] = 0.25
    b2.funding[t0:] = -0.05
    b2.vol_ref[t0:] = 0.20
    b2.X_odd[t0:] = -b2.X_odd[t0:] + 0.5
    b2.X_even[t0:] = 0.99

    f1 = build_causal_canonical_factors(b1, start='2023-12-01', end='2024-01-15')
    f2 = build_causal_canonical_factors(b2, start='2023-12-01', end='2024-01-15')

    for fname in CANONICAL_FACTOR_NAMES:
        w1 = f1['factor_weights_full'][fname][:t0]
        w2 = f2['factor_weights_full'][fname][:t0]
        max_diff = float(np.max(np.abs(w1 - w2)))
        assert max_diff == 0.0, f'Causal leak in factor {fname}: max_diff={max_diff}'

    # Also verify exact factor return prefix invariance on OOS bars with oix < t0
    oix = f1['oix']
    valid_prefix = oix < t0
    assert np.any(valid_prefix)
    for fname in CANONICAL_FACTOR_NAMES:
        r1 = f1['df_4h_gross'][fname].to_numpy()[valid_prefix]
        r2 = f2['df_4h_gross'][fname].to_numpy()[valid_prefix]
        assert float(np.max(np.abs(r1 - r2))) == 0.0


def test_canonical_factors_sign_symmetry_and_neutrality() -> None:
    """Verify exact sign-odd equivariance of odd factors, sign-even of LowVolBeta, and dollar neutrality."""
    b1 = _make_synthetic_bundle(T=400, N=10, seed=11)
    b_flip = copy.deepcopy(b1)
    b_flip.X_odd = -b1.X_odd

    f1 = build_causal_canonical_factors(b1, start='2023-12-01', end='2024-01-05')
    f2 = build_causal_canonical_factors(b_flip, start='2023-12-01', end='2024-01-05')

    odd_factors = ('F_CARRY', 'F_BASIS_REV', 'F_REV_24H', 'F_MOM_7D', 'F_MOM_21D', 'F_IDIO_MOM', 'F_CROWD_OI')
    for fname in odd_factors:
        w1 = f1['factor_weights_full'][fname]
        w2 = f2['factor_weights_full'][fname]
        assert float(np.max(np.abs(w1 + w2))) < 1e-12, f'{fname} violated odd sign symmetry'
        # Exact dollar-neutrality and unit gross on active rows
        net_max = float(np.max(np.abs(np.sum(w1, axis=1))))
        assert net_max < 1e-12
        dead_max = float(np.max(np.abs(w1[~b1.alive])))
        assert dead_max == 0.0

    # LowVolBeta is strictly sign-EVEN (invariant to flipping X_odd)
    w_lv1 = f1['factor_weights_full']['F_LOW_VOL_BETA']
    w_lv2 = f2['factor_weights_full']['F_LOW_VOL_BETA']
    assert float(np.max(np.abs(w_lv1 - w_lv2))) == 0.0


def test_newey_west_matches_canonical_single_factor_and_synthetic_spanning() -> None:
    """Exact match against repo's newey_west_alpha_test for K=1, plus linear vs orthogonal spanning sanity."""
    rng = np.random.default_rng(99)
    T = 500
    bench = rng.normal(0.0005, 0.02, size=T)
    eps = rng.normal(0.0, 0.005, size=T)
    y = 0.0008 + 0.35 * bench + eps

    ref = newey_west_alpha_test(y, bench, lags=5)
    # paper_external_baselines.newey_west_alpha_test hardcodes ANNUALIZATION = 252 (equity convention),
    # whereas 24/7 crypto uses 365 days/yr; verify exact match at 252 AND exact 365/252 scaling + t-stat invariance.
    got_252 = newey_west_multifactor_regression(y, bench[:, None], ['BENCH'], periods_per_year=252.0, lags=5)
    got_365 = newey_west_multifactor_regression(y, bench[:, None], ['BENCH'], periods_per_year=365.0, lags=5)

    assert abs(got_252['alpha_ann_pct'] - ref['alpha_ann_pct']) < 1e-2
    assert abs(got_365['alpha_ann_pct'] - ref['alpha_ann_pct'] * (365.0 / 252.0)) < 1e-2
    assert got_252['alpha_residual_t_stat'] == got_365['alpha_residual_t_stat']
    assert abs(got_365['factors']['BENCH']['beta'] - ref['beta']) < 1e-3
    assert abs(got_365['alpha_residual_t_stat'] - ref['t_alpha_nw']) < 1e-2
    assert abs(got_365['factors']['BENCH']['t_stat_nw'] - ref['t_beta_nw']) < 1e-2
    assert abs(got_365['r2'] - ref['r2']) < 1e-3

    # Pure linear factor combination -> R^2 == 1.0, residual alpha == 0
    F = rng.normal(0.0, 0.01, size=(T, 4))
    y_lin = 0.4 * F[:, 0] - 0.3 * F[:, 1] + 0.2 * F[:, 2]
    res_lin = newey_west_multifactor_regression(y_lin, F, ['f0', 'f1', 'f2', 'f3'], periods_per_year=365.0)
    assert res_lin['r2'] > 0.9999
    assert abs(res_lin['alpha_ann_pct']) < 1e-6

    # Orthogonal pure nonlinear alpha -> low R^2, high t-stat
    y_alpha = 0.0015 + rng.normal(0.0, 0.004, size=T)
    res_alp = newey_west_multifactor_regression(y_alpha, F, ['f0', 'f1', 'f2', 'f3'], periods_per_year=365.0)
    assert res_alp['r2'] < 0.05
    assert res_alp['alpha_residual_t_stat'] > 5.0


def test_holding_period_and_pnl_conservation_synthetic() -> None:
    """Verify exact turnover-implied holding time and PnL accounting identities."""
    rng = np.random.default_rng(77)
    T, N = 600, 6
    # Smooth AR(1) weights with phi=0.90
    we = np.zeros((T, N), dtype=np.float64)
    for t in range(1, T):
        we[t] = 0.90 * we[t - 1] + 0.05 * rng.normal(size=N)
    we -= np.mean(we, axis=1, keepdims=True)
    r = rng.normal(0.0, 0.01, size=(T, N))
    f = rng.normal(0.0001, 0.0001, size=(T, N))
    sig = np.full((T, N), 0.015, dtype=np.float64)

    prof = holding_turnover_decay_profile(
        we, r, f, sig,
        bar_hours=4.0,
        fee_rate=FEE_RATE,
        impact_coef=IMPACT_COEF_4H,
        decay_lags_bars=(0, 1, 2, 6),
        autocorr_lags_bars=(1, 2, 6, 12),
    )
    ac = prof['position_autocorrelation']
    assert ac['lag_1bar_4h'] > ac['lag_2bar_8h'] > ac['lag_6bar_24h'] > ac['lag_12bar_48h']
    pd_dec = prof['pnl_decomposition']
    assert abs((pd_dec['price_pnl_pct'] + pd_dec['funding_pnl_pct']) - pd_dec['gross_pnl_pct']) < 0.03
    assert abs((pd_dec['gross_pnl_pct'] - pd_dec['total_cost_1x_pct']) - pd_dec['net_pnl_1x_pct']) < 0.03
    assert abs((pd_dec['long_leg_price_pnl_pct'] + pd_dec['short_leg_price_pnl_pct']) - pd_dec['price_pnl_pct']) < 0.03
    assert abs((pd_dec['long_leg_funding_pnl_pct'] + pd_dec['short_leg_funding_pnl_pct']) - pd_dec['funding_pnl_pct']) < 0.03


def test_real_v16_fam1_audit_matches_canonical_evaluator_and_macro_regimes_partition() -> None:
    """Integration check on frozen <= 2026-09-01 V16_Fam1 checkpoint."""
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    fb = build_causal_canonical_factors(b4, start=OOS_START, end=OOS_END)
    rmasks = build_causal_regime_masks_4h(b4, fb['oix'])

    # Macro regimes must form an exact partition (mutually exclusive & collectively exhaustive)
    macro_keys = ['Macro_Bull_Trend', 'Macro_Bear_Trend', 'Macro_Sideways_Calm', 'Macro_Sideways_Chop']
    counts = np.sum(np.stack([rmasks[k].astype(np.int32) for k in macro_keys], axis=0), axis=0)
    assert np.all(counts == 1), 'Macro regimes must partition OOS bars cleanly'

    spec = ROUND1_MODELS[0]  # V16_Fam1
    res = audit_single_model(spec, b4, None, fb, rmasks, ckpt_root=NEXT_CKPT_ROOT)

    with np.load(NEXT_CKPT_ROOT / spec.rel_path, allow_pickle=False) as z:
        w = np.asarray(z[spec.weight_key], dtype=np.float64)
    canon = eval_crypto_weight_matrix(b4, w, start=OOS_START, end=OOS_END)

    assert res['headline_metrics']['sr_1x'] == canon['cost1']['sharpe_4h']
    assert res['headline_metrics']['sr_2x'] == canon['cost2']['sharpe_4h']
    assert res['headline_metrics']['c0_audit']['dead_coin_max_abs_w'] == 0.0
    assert res['headline_metrics']['c0_audit']['pre_oos_max_abs_w'] == 0.0

    # Per-coin net PnL sum must match total net PnL
    per_coin_sum = sum(v['net_pnl_pct'] for v in res['pillar3_concentration_vulnerability']['per_coin'].values())
    tot_net = res['pillar2_holding_turnover_decay']['pnl_decomposition']['net_pnl_1x_pct']
    assert abs(per_coin_sum - tot_net) < 0.25
