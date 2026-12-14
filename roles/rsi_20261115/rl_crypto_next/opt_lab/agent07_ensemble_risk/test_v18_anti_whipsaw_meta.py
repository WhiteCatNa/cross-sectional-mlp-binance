"""Lightweight synthetic unit tests for Opt-07 V18 Anti-Whipsaw Scale-Down-Only Meta-Allocation.

CLOUD RULE V4 STRICTLY ENFORCED:
  - Uses ONLY tiny synthetic tensors (`T <= 96, N <= 8`, runs in `< 2s` on Mac).
  - ZERO loading of `u16`/`u44`/`u60` bundles or checkpoints locally.

Verifies:
  1. Exact `0.00e+00` causal prefix invariance (`< t0`) & strict `< t - 1` / `< t - 2` meta-return lag.
  2. Exact `0.00e+00` FP32 sign-odd equivariance (`w(-X) == -w(X)`), `< 1e-5` coin-permutation
     equivariance, exact `0.00e+00` family-key-order invariance, and Hard C0 (`MaxNet <= 0.05` / `0.0000`).
  3. Strictly scale-down-only (`max_mult <= 1.0` / `<= 1.15`) guardrail & enforcement.
  4. Anti-Whipsaw Drawdown Shield behavior on a synthetic choppy-bear dead-cat-bounce regime
     (blocks scale-up during dead-cat bounce, zero cash-lock ratchet on recovery).
  5. Zero Static-Drift Amplification audit on homoskedastic & stochastic-vol constant-drift portfolios.
  6. Universe-size portability (`N=4` vs `N=8`) & `colab_bench_spec.json` schema integrity.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    _compute_family_net_returns,
    apply_causal_auto_brake_selector,
    apply_causal_garch_dvol_tailcap_overlay,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.v18_anti_whipsaw_meta import (
    apply_smooth_soft_rp_pre_deadband,
    apply_v18_scale_down_anti_whipsaw_shield,
    build_v18_prereg_strongdd_softrp_meta,
    run_colab_v18_benchmark,
    run_synthetic_monte_carlo_drift_audit,
    verify_zero_static_drift_amplification,
)


def _make_tiny_bundle(T: int = 96, N: int = 8, M: int = 6, pre_oos: int = 12, seed: int = 17):
    assert T <= 96 and N <= 8, 'Cloud Rule V4: synthetic tests strictly bounded to T<=96, N<=8'
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2024-01-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    alive[:6, -1] = False
    alive[48:52, 2] = False

    ret1 = (rng.normal(0.0, 0.016, size=(T, N)) * alive).astype(np.float32)
    ret1[60] = np.where(alive[60], rng.normal(0.0, 0.085, size=N), 0.0).astype(np.float32)
    funding = (rng.normal(0.0, 0.0002, size=(T, N)) * alive).astype(np.float32)
    # Cross-sectional vol dispersion across coins so Soft-RP actively exercises
    base_coin_v = np.linspace(0.012, 0.032, N)
    vol_ref = np.clip(base_coin_v[None, :] * rng.uniform(0.85, 1.15, size=(T, N)), 0.006, 0.10).astype(np.float32)
    v6 = np.clip(vol_ref * rng.uniform(0.75, 2.0, size=(T, N)), 0.005, 0.25).astype(np.float32)
    v6[60:63] = np.clip(vol_ref[60:63] * 2.6, 0.01, 0.25).astype(np.float32)
    btc_beta = np.ones((T, N), dtype=np.float32)

    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        v = vol_ref[t].astype(np.float64)
        cov[t] = (0.25 * np.outer(v, v) + 0.75 * np.diag(v * v)).astype(np.float32)

    X_odd = (rng.normal(0.0, 0.5, size=(T, N, 40)) * alive[:, :, None]).astype(np.float32)
    X_even = (np.abs(rng.normal(0.0, 0.5, size=(T, N, 24))) * alive[:, :, None]).astype(np.float32)

    bundle = CryptoMarketBundle(
        timestamps=ts,
        symbols=[f'C{i}USDT' for i in range(N)],
        btc_idx=0,
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        btc_beta=btc_beta,
        cov_shrunk=cov,
        X_odd=X_odd,
        X_even=X_even,
        data_sha256='tiny_synthetic_v18',
    )

    fams: dict[str, np.ndarray] = {}
    for m_i in range(M):
        w = np.zeros((T, N), dtype=np.float32)
        raw = rng.normal(0.0, 0.05, size=(T - pre_oos, N))
        if m_i < M // 2:
            raw = 0.6 * rng.normal(0.0, 0.05, size=(T - pre_oos, 1)) + 0.4 * raw
        w[pre_oos:] = (np.clip(raw, -0.14, 0.14) * alive[pre_oos:]).astype(np.float32)
        fams[f'Fam_{m_i:02d}'] = w
    return bundle, fams


def _flip_bundle(bundle: CryptoMarketBundle) -> CryptoMarketBundle:
    b2 = copy.deepcopy(bundle)
    b2.ret1 = (-bundle.ret1).astype(np.float32)
    b2.funding = (-bundle.funding).astype(np.float32)
    b2.X_odd = (-bundle.X_odd).astype(np.float32)
    return b2


def _permute_bundle(bundle: CryptoMarketBundle, perm: np.ndarray) -> CryptoMarketBundle:
    b2 = copy.deepcopy(bundle)
    b2.symbols = [bundle.symbols[i] for i in perm]
    b2.alive = bundle.alive[:, perm].copy()
    b2.ret1 = bundle.ret1[:, perm].copy()
    b2.funding = bundle.funding[:, perm].copy()
    b2.vol_ref = bundle.vol_ref[:, perm].copy()
    b2.v6 = bundle.v6[:, perm].copy()
    b2.btc_beta = bundle.btc_beta[:, perm].copy()
    b2.cov_shrunk = bundle.cov_shrunk[:, perm, :][:, :, perm].copy()
    b2.X_odd = bundle.X_odd[:, perm, :].copy()
    b2.X_even = bundle.X_even[:, perm, :].copy()
    return b2


def test_v18_causal_prefix_and_strict_lag_invariance():
    bundle, fams = _make_tiny_bundle(T=96, N=8, M=6, pre_oos=12, seed=101)
    t0 = 64

    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.45
    b_corr.funding[t0:] = -0.02
    b_corr.vol_ref[t0:] = 0.28
    b_corr.v6[t0:] = 0.40
    b_corr.X_odd[t0:] = -5.0
    b_corr.X_even[t0:] = 8.0
    b_corr.cov_shrunk[t0:] *= 12.0
    fams_corr = {k: v.copy() for k, v in fams.items()}
    for k in fams_corr:
        fams_corr[k][t0:] = -0.14

    for max_m, ezc in [(1.00, False), (1.15, False), (1.00, True)]:
        w_m1, _ = build_v18_prereg_strongdd_softrp_meta(
            bundle, fams, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4, exact_zero_center=ezc
        )
        w_m2, _ = build_v18_prereg_strongdd_softrp_meta(
            b_corr, fams_corr, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1[:t0] - w_m2[:t0]))) == 0.0

        w_s1 = apply_v18_scale_down_anti_whipsaw_shield(bundle, w_m1, max_mult=max_m, exact_zero_center=ezc)
        w_s2 = apply_v18_scale_down_anti_whipsaw_shield(b_corr, w_m2, max_mult=max_m, exact_zero_center=ezc)
        assert float(np.max(np.abs(w_s1[:t0] - w_s2[:t0]))) == 0.0

    # Strict < t - 1 (lag=2) and < t - 2 (lag=3) meta-allocation return lag invariance
    for lag_val in (2, 3):
        b_lag = copy.deepcopy(bundle)
        b_lag.ret1[t0 - (lag_val - 1):] = -0.35
        b_lag.funding[t0 - (lag_val - 1):] = 0.025
        _, d_ref = build_v18_prereg_strongdd_softrp_meta(
            bundle, fams, n_clusters=2, lag=lag_val, cov_window=48, vol_window=24, update_every=4, use_auto_brake=False
        )
        _, d_lag = build_v18_prereg_strongdd_softrp_meta(
            b_lag, fams, n_clusters=2, lag=lag_val, cov_window=48, vol_window=24, update_every=4, use_auto_brake=False
        )
        assert float(np.max(np.abs(d_ref['alloc'][:, :t0] - d_lag['alloc'][:, :t0]))) == 0.0


def test_v18_exact_sign_odd_coin_perm_and_family_order():
    bundle, fams = _make_tiny_bundle(T=96, N=8, M=6, pre_oos=12, seed=202)
    b_flip = _flip_bundle(bundle)
    fams_flip = {k: (-v).astype(np.float32) for k, v in fams.items()}

    for max_m, ezc in [(1.00, False), (1.15, False), (1.00, True)]:
        w_m1, _ = build_v18_prereg_strongdd_softrp_meta(
            bundle, fams, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4, exact_zero_center=ezc
        )
        w_m2, _ = build_v18_prereg_strongdd_softrp_meta(
            b_flip, fams_flip, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1 + w_m2))) == 0.0

        w_s1 = apply_v18_scale_down_anti_whipsaw_shield(bundle, w_m1, max_mult=max_m, exact_zero_center=ezc)
        w_s2 = apply_v18_scale_down_anti_whipsaw_shield(b_flip, w_m2, max_mult=max_m, exact_zero_center=ezc)
        assert float(np.max(np.abs(w_s1 + w_s2))) == 0.0

        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        for mat in (w_m1, w_s1):
            assert float(np.max(np.abs(mat))) <= 0.18 + 1e-6
            assert float(np.max(np.sum(np.abs(mat), axis=1))) <= 2.0 + 1e-6
            assert float(np.max(np.abs(np.sum(mat, axis=1)))) <= net_cap
            assert float(np.max(np.abs(mat[~bundle.alive]))) == 0.0
            assert float(np.max(np.abs(mat[:12]))) == 0.0

    # Coin-permutation equivariance (< 1e-5) & family-order invariance (0.00e+00)
    perm = np.array([5, 1, 7, 0, 3, 6, 2, 4], dtype=int)
    b_perm = _permute_bundle(bundle, perm)
    fams_perm = {k: v[:, perm].copy() for k, v in fams.items()}
    w_m_orig, _ = build_v18_prereg_strongdd_softrp_meta(bundle, fams, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4)
    w_m_perm, _ = build_v18_prereg_strongdd_softrp_meta(b_perm, fams_perm, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4)
    assert float(np.max(np.abs(w_m_perm - w_m_orig[:, perm]))) < 1e-5

    w_s_orig = apply_v18_scale_down_anti_whipsaw_shield(bundle, w_m_orig, max_mult=1.00)
    w_s_perm = apply_v18_scale_down_anti_whipsaw_shield(b_perm, w_m_perm, max_mult=1.00)
    assert float(np.max(np.abs(w_s_perm - w_s_orig[:, perm]))) < 1e-5

    fams_rev = {k: fams[k] for k in reversed(list(fams.keys()))}
    w_m_rev, _ = build_v18_prereg_strongdd_softrp_meta(bundle, fams_rev, n_clusters=2, lag=2, cov_window=48, vol_window=24, update_every=4)
    assert float(np.max(np.abs(w_m_rev - w_m_orig))) == 0.0


def test_v18_scale_down_only_guardrail_and_max_mult_cap():
    bundle, fams = _make_tiny_bundle(T=80, N=8, M=4, pre_oos=10, seed=303)
    w_m, _ = build_v18_prereg_strongdd_softrp_meta(bundle, fams, n_clusters=2, lag=2, cov_window=40, vol_window=20, update_every=4)

    with pytest.raises(ValueError, match='max_mult <= 1.15'):
        apply_v18_scale_down_anti_whipsaw_shield(bundle, w_m, max_mult=2.0)

    _, d100 = apply_v18_scale_down_anti_whipsaw_shield(bundle, w_m, max_mult=1.00, return_diagnostics=True)
    assert d100['max_realized_mult'] <= 1.00 + 1e-9

    _, d115 = apply_v18_scale_down_anti_whipsaw_shield(bundle, w_m, max_mult=1.15, return_diagnostics=True)
    assert d115['max_realized_mult'] <= 1.15 + 1e-9


def test_v18_anti_whipsaw_dead_cat_bounce_choppy_bear():
    """Verify V18 Anti-Whipsaw Shield blocks scaling UP during a temporary low-vol dead-cat bounce
    in a choppy bear drawdown, avoids cash-lock on true recovery, and beats naive 2.5x vol-chasing on MDD."""
    T, N = 96, 8
    ts = pd.date_range('2024-01-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)

    # Constant market-neutral alpha signal starting at bar 6
    w_sig = np.zeros((T, N), dtype=np.float32)
    w_sig[6:] = (signs * 0.05).astype(np.float32)  # gross = 0.40, exact zero net

    # Construct 5-phase choppy bear + dead-cat bounce return path aligned with signs:
    #   Phase 1 (0..29): calm steady gain (+0.004/bar)
    #   Phase 2 (30..41): violent drawdown + high vol (-0.016/bar, v6 spike)
    #   Phase 3 (42..55): temporary LOW-VOL dead-cat bounce (+0.0005/bar, quiet vol!) -> naive overlay ramps UP!
    #   Phase 4 (56..67): second crash leg (-0.015/bar)
    #   Phase 5 (68..95): genuine sustained recovery (+0.012/bar)
    rng = np.random.default_rng(404)
    ret1 = np.zeros((T, N), dtype=np.float64)
    vol_ref = np.full((T, N), 0.018, dtype=np.float64)
    v6 = np.full((T, N), 0.018, dtype=np.float64)
    for t in range(T):
        if t < 30:
            edge, v = 0.005, 0.016
        elif t < 42:
            edge, v = -0.022, 0.042
        elif t < 56:
            edge, v = -0.001, 0.010  # Low-vol dead-cat lull while still deeply underwater!
        elif t < 68:
            edge, v = -0.020, 0.036
        else:
            edge, v = 0.022, 0.016   # True recovery!
        ret1[t] = signs * edge + rng.normal(0.0, v * 0.25, size=N)
        vol_ref[t] = 0.018 if t < 30 or t >= 42 else 0.026
        v6[t] = v

    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        vv = vol_ref[t]
        cov[t] = (0.20 * np.outer(vv, vv) + 0.80 * np.diag(vv * vv)).astype(np.float32)

    bundle = CryptoMarketBundle(
        timestamps=ts,
        symbols=[f'C{i}USDT' for i in range(N)],
        btc_idx=0,
        alive=alive,
        ret1=ret1.astype(np.float32),
        funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref.astype(np.float32),
        v6=v6.astype(np.float32),
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=cov,
        X_odd=np.zeros((T, N, 40), dtype=np.float32),
        X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='choppy_bear_dead_cat',
    )

    w_v18, d_v18 = apply_v18_scale_down_anti_whipsaw_shield(
        bundle, w_sig, stagger_bars=1, max_mult=1.00, min_mult=0.35, scale_reb=3,
        dd_norm_th=0.12, dd_eq_ema_hl=10.0, dd_recovery_floor=0.65, dd_soft_damp_k=0.50,
        return_diagnostics=True,
    )
    # Naive pro-cyclical vol-targeting overlay (max_mult=2.5)
    w_naive = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_sig, stagger_bars=1, target_vol_ann=0.22, max_mult=2.5,
        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_k=0.0, use_corr24=False,
        scale_reb=3, post_heavy_side=True,
    )

    # 1. During dead-cat bounce (bars 44..55), choppy-bear freeze MUST activate and block scaling up to 1.0!
    assert np.any(d_v18['chop_freeze_series'][44:56]), 'Expected chop_freeze to activate during dead-cat bounce'
    assert float(np.max(d_v18['m_series'][44:56])) <= 0.72, f"Scaled up during dead-cat bounce: {d_v18['m_series'][44:56]}"

    # 2. On true recovery (Phase 5, bars 78..95), shield MUST unlock cleanly (no cash-lock ratchet!)
    assert float(d_v18['m_series'][-1]) > float(np.min(d_v18['m_series'][42:68])) + 0.15

    # 3. MDD & second-crash loss MUST be strictly smaller than BOTH raw unshielded and naive 2.5x vol-chasing
    def _mdd(wm):
        we = wm[6:-1].astype(np.float64)
        nr = np.sum(we * ret1[7:], axis=1)
        eq = np.cumprod(1.0 + nr)
        return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))

    mdd_raw = _mdd(w_sig)
    mdd_v18 = _mdd(w_v18)
    mdd_naive = _mdd(w_naive)
    assert mdd_v18 > mdd_raw, f'Expected V18 shield to reduce MDD vs raw: {mdd_v18:.4f} vs {mdd_raw:.4f}'
    assert mdd_v18 > mdd_naive, f'Expected V18 shield to beat naive 2.5x vol-chaser on MDD: {mdd_v18:.4f} vs {mdd_naive:.4f}'


def test_v18_zero_static_drift_amplification():
    """Verify V18 Scale-Down-Only shield cuts MDD/kurtosis WITHOUT inflating static coin-drift Sharpe."""
    T, N = 96, 8
    ts = pd.date_range('2024-01-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N)], dtype=np.float64)

    # Case 1: Realistic homoskedastic constant-drift portfolio (SR ~ +2..+4) -> ZERO drift Sharpe inflation
    rng = np.random.default_rng(505)
    ret_h = (signs[None, :] * 0.00035 + rng.normal(0.0, 0.012, size=(T, N))).astype(np.float32)
    v_h = np.full((T, N), 0.012, dtype=np.float32)
    cov_h = np.broadcast_to((0.012 ** 2) * np.eye(N), (T, N, N)).astype(np.float32).copy()
    b_homo = CryptoMarketBundle(
        timestamps=ts, symbols=[f'C{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret_h, funding=np.zeros((T, N), dtype=np.float32), vol_ref=v_h, v6=v_h.copy(),
        btc_beta=np.ones((T, N), dtype=np.float32), cov_shrunk=cov_h,
        X_odd=np.zeros((T, N, 40), dtype=np.float32), X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='homo_drift',
    )
    res_h = verify_zero_static_drift_amplification(b_homo, shield_kwargs={'max_mult': 1.00})
    assert res_h['max_realized_mult'] <= 1.00 + 1e-9
    assert res_h['mean_mult'] >= 0.85, f'Unexpected over-damping on calm homoskedastic market: {res_h}'
    assert res_h['sr_amplification_delta'] <= 0.10, f'Unexpected homoskedastic drift inflation: {res_h}'
    assert abs(res_h['sr_amplification_delta']) < 0.25, f'Unexpected homoskedastic drift distortion: {res_h}'

    # Case 2: Stochastic-vol + tail-jump constant-drift portfolio -> cuts MDD & kurtosis with bounded SR delta
    rng2 = np.random.default_rng(606)
    regime_v = np.where((np.arange(T) >= 35) & (np.arange(T) < 55), 0.036, 0.012)
    ret_sv = (signs[None, :] * 0.0004 + rng2.normal(0.0, 1.0, size=(T, N)) * regime_v[:, None]).astype(np.float32)
    ret_sv[45] = (-signs * 0.09).astype(np.float32)  # Acute negative tail shock inside high-vol regime
    vref_sv = np.broadcast_to(np.maximum(regime_v[:, None] * 0.8, 0.012), (T, N)).astype(np.float32).copy()
    v6_sv = np.broadcast_to(regime_v[:, None], (T, N)).astype(np.float32).copy()
    cov_sv = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        vv = vref_sv[t].astype(np.float64)
        cov_sv[t] = (0.25 * np.outer(vv, vv) + 0.75 * np.diag(vv * vv)).astype(np.float32)
    b_sv = CryptoMarketBundle(
        timestamps=ts, symbols=[f'C{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret_sv, funding=np.zeros((T, N), dtype=np.float32), vol_ref=vref_sv, v6=v6_sv,
        btc_beta=np.ones((T, N), dtype=np.float32), cov_shrunk=cov_sv,
        X_odd=np.zeros((T, N, 40), dtype=np.float32), X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='sv_jump_drift',
    )
    res_sv = verify_zero_static_drift_amplification(b_sv, shield_kwargs={'max_mult': 1.00})
    assert res_sv['max_realized_mult'] <= 1.00 + 1e-9
    assert res_sv['shield_mdd_pct'] > res_sv['raw_mdd_pct'], f'Shield failed to cut MDD on jump crash: {res_sv}'
    assert res_sv['shield_exk4h'] < res_sv['raw_exk4h'], f'Shield failed to cut kurtosis on jump crash: {res_sv}'

    # Compare against pro-cyclical 2.5x vol-chasing on pure 2-regime stochastic-vol constant drift (no crash jump):
    # Scale-down-only (max_mult=1.00) must exhibit strictly smaller static-drift Sharpe inflation than 2.5x chasing!
    rng3 = np.random.default_rng(707)
    reg_v3 = np.where((np.arange(T) >= 24) & (np.arange(T) < 56), 0.030, 0.008)
    ret_sv3 = (signs[None, :] * 0.0010 + rng3.normal(0.0, 1.0, size=(T, N)) * reg_v3[:, None]).astype(np.float32)
    vref_sv3 = np.broadcast_to(reg_v3[:, None], (T, N)).astype(np.float32).copy()
    cov_sv3 = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        vv = vref_sv3[t].astype(np.float64)
        cov_sv3[t] = np.diag(vv * vv).astype(np.float32)
    b_sv3 = CryptoMarketBundle(
        timestamps=ts, symbols=[f'C{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret_sv3, funding=np.zeros((T, N), dtype=np.float32), vol_ref=vref_sv3, v6=vref_sv3.copy(),
        btc_beta=np.ones((T, N), dtype=np.float32), cov_shrunk=cov_sv3,
        X_odd=np.zeros((T, N, 40), dtype=np.float32), X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='sv_pure_drift',
    )
    res_v18_3 = verify_zero_static_drift_amplification(b_sv3, shield_kwargs={'max_mult': 1.00})
    # Compute 2.5x vol-chaser Sharpe on exact same constant-weight stream
    w_c3 = np.zeros((T, N), dtype=np.float32)
    w_c3[12:] = (signs * 0.05).astype(np.float32)
    w_chase = apply_causal_garch_dvol_tailcap_overlay(
        b_sv3, w_c3, stagger_bars=1, target_vol_ann=0.22, max_mult=2.5,
        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_k=0.0, use_corr24=False,
        scale_reb=3, post_heavy_side=True,
    )
    we_c = w_chase[12:-1].astype(np.float64)
    nr_c = np.sum(we_c * ret_sv3[13:].astype(np.float64), axis=1)
    sr_chase = float(np.mean(nr_c) / max(float(np.std(nr_c, ddof=1)), 1e-12) * np.sqrt(2190.0))
    chase_delta = sr_chase - res_v18_3['raw_sr']
    assert res_v18_3['sr_amplification_delta'] <= chase_delta + 0.05, (
        f'Expected V18 scale-down-only drift delta ({res_v18_3["sr_amplification_delta"]}) <= 2.5x chaser ({chase_delta:.3f})'
    )


def test_v18_universe_size_portability_and_colab_spec():
    # Portability check across N=4 and N=8 (verifies gross/n_alive-relative deadband & share cap)
    for n_coins in (4, 8):
        b, fams = _make_tiny_bundle(T=64, N=n_coins, M=4, pre_oos=8, seed=700 + n_coins)
        w_m, _ = build_v18_prereg_strongdd_softrp_meta(b, fams, n_clusters=2, lag=2, cov_window=32, vol_window=16, update_every=4)
        w_s, d_s = apply_v18_scale_down_anti_whipsaw_shield(b, w_m, max_mult=1.00, return_diagnostics=True)
        assert np.all(np.isfinite(w_s))
        assert float(np.max(np.abs(np.sum(w_s, axis=1)))) <= 0.05 + 1e-5
        assert float(np.mean(np.sum(np.abs(w_s[12:]), axis=1))) > 0.01  # Not over-deadbanded!
        assert d_s['max_realized_mult'] <= 1.00 + 1e-9

    # Validate colab_bench_spec.json schema & anti-overfit guardrails (V18 Round 2)
    spec_path = Path(__file__).resolve().parent / 'colab_bench_spec.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    assert spec['execution_target'] == 'colab_cpu_only'
    uni_names = {u['name'] for u in spec['universes']}
    assert {'u16', 'u44'}.issubset(uni_names)
    assert len(spec['candidates']) >= 10
    cand_names = {c['name'] for c in spec['candidates']}
    assert set(spec.get('stress_audit_candidates', [])).issubset(cand_names)
    assert len(spec.get('plateau_sensitivity', [])) >= 8
    for c in list(spec['candidates']) + list(spec.get('plateau_sensitivity', [])):
        assert int(c['meta_kwargs'].get('lag', 2)) >= 2
        sh = c.get('shield_kwargs')
        if sh is not None:
            assert float(sh['max_mult']) <= 1.15
            assert float(sh['max_net']) <= 0.05


def test_v18_r2_multi_horizon_and_l1_inertia_invariants():
    """Verify V18 R2 multi-horizon clustering (`cov_windows`), L1 meta-weight inertia (`alloc_l1_db`),
    and exact bit-parity between standalone and cached `_precomputed_eff` (incl. ExactZC=0.0000)."""
    bundle, fams = _make_tiny_bundle(T=96, N=8, M=6, pre_oos=12, seed=808)
    t0 = 64
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.35
    b_corr.vol_ref[t0:] = 0.22
    fams_corr = {k: v.copy() for k, v in fams.items()}
    for k in fams_corr:
        fams_corr[k][t0:] = 0.12

    for ezc in (False, True):
        kw = dict(
            n_clusters=2,
            lag=2,
            cov_windows=(24, 36, 48),
            vol_window=20,
            update_every=3,
            alloc_l1_db=0.06,
            exact_zero_center=ezc,
        )
        w1, d1 = build_v18_prereg_strongdd_softrp_meta(bundle, fams, **kw)
        w2, _ = build_v18_prereg_strongdd_softrp_meta(b_corr, fams_corr, **kw)
        assert float(np.max(np.abs(w1[:t0] - w2[:t0]))) == 0.0

        # Exact FP32 sign-odd
        b_fl = _flip_bundle(bundle)
        fams_fl = {k: (-v).astype(np.float32) for k, v in fams.items()}
        wf, _ = build_v18_prereg_strongdd_softrp_meta(b_fl, fams_fl, **kw)
        assert float(np.max(np.abs(w1 + wf))) == 0.0

        # Exact family-order invariance
        fams_rev = {k: fams[k] for k in reversed(list(fams.keys()))}
        wr, _ = build_v18_prereg_strongdd_softrp_meta(bundle, fams_rev, **kw)
        assert float(np.max(np.abs(w1 - wr))) == 0.0

        # Hard C0 check
        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        assert float(np.max(np.abs(np.sum(w1, axis=1)))) <= net_cap

        # Standalone vs cached `_precomputed_eff` bit-exact parity!
        lim_b = 0.0 if ezc else 0.05
        names = sorted(fams.keys())
        W_raw = np.stack([np.asarray(fams[k], dtype=np.float64) for k in names], axis=0)
        We, pb = apply_causal_auto_brake_selector(bundle, W_raw, lag=2, max_net=lim_b)
        re = _compute_family_net_returns(bundle, We)
        wc, _ = build_v18_prereg_strongdd_softrp_meta(bundle, fams, _precomputed_eff=(We, pb, re), **kw)
        assert float(np.max(np.abs(w1 - wc))) == 0.0

    # Verify L1 inertia deadband reduces meta-allocation turnover vs alloc_l1_db=0.0
    _, d_no_db = build_v18_prereg_strongdd_softrp_meta(
        bundle, fams, n_clusters=2, lag=2, cov_windows=(24, 36, 48), vol_window=20, update_every=3, alloc_l1_db=0.0
    )
    _, d_with_db = build_v18_prereg_strongdd_softrp_meta(
        bundle, fams, n_clusters=2, lag=2, cov_windows=(24, 36, 48), vol_window=20, update_every=3, alloc_l1_db=0.12
    )
    assert d_with_db['mean_bar_meta_l1_to'] <= d_no_db['mean_bar_meta_l1_to'] + 1e-9
    assert d_with_db['n_alloc_held_db'] > 0


def test_v18_r2_double_fakeout_dead_cat_bounce_rejection():
    """Verify V18 R2 3-State Dual-EMA + 3-Bar Confirmation Shield defeats a sharp 2-bar
    dead-cat fakeout spike inside a choppy bear market, avoids whipsaw into crash leg 2,
    and still unlocks cleanly on sustained recovery (zero cash-lock)."""
    T, N = 96, 8
    ts = pd.date_range('2024-01-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    w_sig = np.zeros((T, N), dtype=np.float32)
    w_sig[6:] = (signs * 0.05).astype(np.float32)

    rng = np.random.default_rng(909)
    ret1 = np.zeros((T, N), dtype=np.float64)
    vol_ref = np.full((T, N), 0.016, dtype=np.float64)
    v6 = np.full((T, N), 0.016, dtype=np.float64)
    for t in range(T):
        if t < 24:
            edge, v = 0.005, 0.015
        elif t < 34:
            edge, v = -0.020, 0.040   # Crash leg 1
        elif t in (41, 42):
            edge, v = 0.030, 0.014    # Sharp 2-bar violent dead-cat fakeout!
        elif t < 50:
            edge, v = -0.001, 0.010   # Quiet bear lull (low vol!)
        elif t < 60:
            edge, v = -0.022, 0.038   # Crash leg 2!
        else:
            edge, v = 0.020, 0.015    # Genuine sustained recovery!
        ret1[t] = signs * edge + rng.normal(0.0, v * 0.20, size=N)
        vol_ref[t] = 0.024 if (24 <= t < 34 or 50 <= t < 60) else 0.016
        v6[t] = v

    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        vv = vol_ref[t]
        cov[t] = (0.20 * np.outer(vv, vv) + 0.80 * np.diag(vv * vv)).astype(np.float32)

    bundle = CryptoMarketBundle(
        timestamps=ts, symbols=[f'C{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref.astype(np.float32), v6=v6.astype(np.float32),
        btc_beta=np.ones((T, N), dtype=np.float32), cov_shrunk=cov,
        X_odd=np.zeros((T, N, 40), dtype=np.float32), X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='double_fakeout_choppy_bear',
    )

    # V18 R2: 3-State Dual-EMA + 3-bar confirmation + strict State-2 bear freeze
    w_r2, d_r2 = apply_v18_scale_down_anti_whipsaw_shield(
        bundle, w_sig, stagger_bars=1, max_mult=1.00, min_mult=0.35, scale_reb=2,
        dd_norm_th=0.12, dd_eq_fast_hl=4.0, dd_eq_ema_hl=12.0, dd_confirm_bars=3,
        dd_strict_bear_freeze=True, dd_recovery_floor=0.65, dd_soft_damp_k=0.30,
        return_diagnostics=True,
    )
    # V18 R1 compat: single-EMA 1-bar gate without strict State-2 freeze
    w_r1, d_r1 = apply_v18_scale_down_anti_whipsaw_shield(
        bundle, w_sig, stagger_bars=1, max_mult=1.00, min_mult=0.35, scale_reb=2,
        dd_norm_th=0.12, dd_eq_fast_hl=0.0, dd_eq_ema_hl=12.0, dd_confirm_bars=1,
        dd_strict_bear_freeze=False, dd_recovery_floor=0.65, dd_soft_damp_k=0.30,
        return_diagnostics=True,
    )
    # Naive 2.5x vol-chaser
    w_naive = apply_causal_garch_dvol_tailcap_overlay(
        bundle, w_sig, stagger_bars=1, target_vol_ann=0.22, max_mult=2.5,
        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_k=0.0, use_corr24=False,
        scale_reb=2, post_heavy_side=True,
    )

    # R2 MUST stay frozen through the 2-bar fakeout & lull (bars 36..50) and <= R1 peak mult!
    assert float(np.max(d_r2['m_series'][36:50])) <= float(np.max(d_r1['m_series'][36:50])) + 1e-9
    assert float(np.max(d_r2['m_series'][36:50])) <= 0.60, f"R2 scaled up on 2-bar fakeout: {d_r2['m_series'][36:50]}"
    assert np.any(d_r2['chop_state_series'][36:50] == 2)

    # R2 MUST still unlock cleanly to State 0 on true sustained recovery (bars 72..95)!
    assert d_r2['chop_state_series'][-1] == 0
    assert float(d_r2['m_series'][-1]) > 0.65

    def _mdd(wm):
        we = wm[6:-1].astype(np.float64)
        eq = np.cumprod(1.0 + np.sum(we * ret1[7:], axis=1))
        return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))

    assert _mdd(w_r2) > _mdd(w_sig)
    assert _mdd(w_r2) > _mdd(w_naive)
    assert _mdd(w_r2) >= _mdd(w_r1) - 1e-4


def test_v18_r2_20seed_monte_carlo_zero_static_drift_amplification():
    """20-seed synthetic Monte Carlo verification (T=84, N=6, <1s on Mac):
    proves:
      1. ZERO systematic static-drift Sharpe amplification on homoskedastic constant-drift,
      2. Flat allowance band on mild +-25% calm vol jitter (near-zero SR distortion),
      3. ZERO calm-to-surprise-gap crash magnification (unlike naive 2.5x vol-chasing!),
      4. Consistent MDD & kurtosis cuts across 20 seeds on 3x crisis vol + tail-jump crashes."""
    mc = run_synthetic_monte_carlo_drift_audit(n_seeds=20, T=84, N=6, shield_kwargs={'max_mult': 1.00})
    homo = mc['homoskedastic']
    jit = mc['mild_vol_drift_jitter']
    gap = mc['calm_to_surprise_gap_crash']
    jump = mc['crisis_vol_jump_crash']

    # 1. Homoskedastic constant-drift: flat exposure, near-zero SR delta
    assert homo['max_realized_mult'] <= 1.00 + 1e-9
    assert homo['mean_mult'] >= 0.85, f'Over-damping on 20-seed homoskedastic MC: {homo}'
    assert abs(homo['mean_sr_delta']) <= 0.08, f'Systematic homoskedastic drift distortion: {homo}'

    # 2. Mild +-25% vol jitter (no crisis): stays inside flat allowance band
    assert jit['mean_v18_mult'] >= 0.82, f'Over-damping on mild vol jitter: {jit}'
    assert abs(jit['mean_v18_sr_delta']) <= 0.25, f'Excessive drift distortion on mild jitter: {jit}'

    # 3. Calm-to-surprise-gap crash: NEVER magnifies gap loss (beats naive 2.5x decisively!)
    assert gap['mean_v18_mdd_pct'] >= gap['mean_raw_mdd_pct'] - 0.05, f'Gap loss magnified vs raw: {gap}'
    assert gap['mean_v18_mdd_pct'] > gap['mean_naive_2p5x_mdd_pct'] + 1.5, f'Failed to beat 2.5x on surprise gap: {gap}'

    # 4. 3x Crisis vol + tail jump: cuts mean MDD & excess kurtosis cleanly across 20 seeds
    assert jump['mean_shield_mdd_pct'] > jump['mean_raw_mdd_pct'], f'Failed to cut mean MDD across 20 seeds: {jump}'
    assert jump['mean_shield_exk4h'] < jump['mean_raw_exk4h'], f'Failed to cut mean kurtosis across 20 seeds: {jump}'


def test_v18_r3_effective_n_diversification_floor_exact_bound():
    """Verify closed-form orthogonal Effective-N Family Diversification Floor prevents
    single-family concentration collapse while preserving 0.00e+00 causality, sign-odd & order invariance."""
    bundle, fams = _make_tiny_bundle(T=88, N=8, M=6, pre_oos=8, seed=1101)
    # Make Fam_00 have huge positive returns and Fam_01..05 have losses so unconstrained meta concentrates heavily!
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    bundle.ret1[8:] = (signs[None, :] * 0.015).astype(np.float32)
    fams['Fam_00'][8:] = (signs[None, :] * 0.06).astype(np.float32)
    for m_i in range(1, 6):
        fams[f'Fam_{m_i:02d}'][8:] = (-signs[None, :] * 0.06).astype(np.float32)

    kw_base = dict(
        n_clusters=2, lag=2, cov_windows=(24, 36), vol_window=16, update_every=3,
        sr_betas=(1.5,), dd_k_raw=80.0, dd_k_out_raw=60.0, alloc_ema=1.0, use_auto_brake=False,
    )
    _, d_uncon = build_v18_prereg_strongdd_softrp_meta(bundle, fams, min_eff_fam_ratio=0.0, **kw_base)
    w_div, d_div = build_v18_prereg_strongdd_softrp_meta(bundle, fams, min_eff_fam_ratio=0.50, **kw_base)

    # Check N_eff strictly >= 0.50 * 6 = 3.0 on every active bar!
    alloc = d_div['alloc']
    act_cols = np.sum(alloc, axis=0) > 0.5
    neff_per_bar = 1.0 / np.sum(alloc[:, act_cols] ** 2, axis=0)
    assert float(np.min(neff_per_bar)) >= 3.0 - 1e-4, f'N_eff floor violated: min={np.min(neff_per_bar):.4f}'
    assert d_div['mean_effective_families'] > d_uncon['mean_effective_families'] + 0.5

    # Exact 0.00e+00 prefix causality, FP32 sign-odd, and family-order invariance
    t0 = 56
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = -0.25
    w_div2, _ = build_v18_prereg_strongdd_softrp_meta(b_corr, fams, min_eff_fam_ratio=0.50, **kw_base)
    assert float(np.max(np.abs(w_div[:t0] - w_div2[:t0]))) == 0.0

    b_fl = _flip_bundle(bundle)
    fams_fl = {k: (-v).astype(np.float32) for k, v in fams.items()}
    w_fl, _ = build_v18_prereg_strongdd_softrp_meta(b_fl, fams_fl, min_eff_fam_ratio=0.50, **kw_base)
    assert float(np.max(np.abs(w_div + w_fl))) == 0.0

    fams_rev = {k: fams[k] for k in reversed(list(fams.keys()))}
    w_rev, _ = build_v18_prereg_strongdd_softrp_meta(bundle, fams_rev, min_eff_fam_ratio=0.50, **kw_base)
    assert float(np.max(np.abs(w_div - w_rev))) == 0.0


def test_v18_r3_crowding_squeeze_dampener_invariants_and_stress():
    """Verify Causal Crowding / Squeeze-Divergence Dampener (`crowd_th=1.35, crowd_slope=0.45`):
      - Exact 0.00e+00 causal prefix, exact 0.00e+00 FP32 sign-odd, <1e-5 coin-perm equivariance.
      - Fires cleanly on anti-hedged long-short squeeze events (realized portfolio vol >> diagonal vol),
        cutting squeeze MDD vs crowd_slope=0.0 while staying inactive on calm independent noise."""
    b_inv, fams_inv = _make_tiny_bundle(T=80, N=8, M=4, pre_oos=10, seed=1202)
    w_m, _ = build_v18_prereg_strongdd_softrp_meta(b_inv, fams_inv, n_clusters=2, lag=2, cov_window=36, vol_window=18, update_every=4)
    w_c1 = apply_v18_scale_down_anti_whipsaw_shield(b_inv, w_m, max_mult=1.00, crowd_th=1.35, crowd_slope=0.45)

    # Exact prefix causality
    t0 = 52
    b_corr = copy.deepcopy(b_inv)
    b_corr.ret1[t0:] = 0.30
    b_corr.v6[t0:] = 0.25
    w_m2, _ = build_v18_prereg_strongdd_softrp_meta(b_corr, fams_inv, n_clusters=2, lag=2, cov_window=36, vol_window=18, update_every=4)
    w_c2 = apply_v18_scale_down_anti_whipsaw_shield(b_corr, w_m2, max_mult=1.00, crowd_th=1.35, crowd_slope=0.45)
    assert float(np.max(np.abs(w_c1[:t0] - w_c2[:t0]))) == 0.0

    # Exact FP32 sign-odd & coin-perm equivariance
    b_fl = _flip_bundle(b_inv)
    w_mf, _ = build_v18_prereg_strongdd_softrp_meta(b_fl, {k: (-v).astype(np.float32) for k, v in fams_inv.items()}, n_clusters=2, lag=2, cov_window=36, vol_window=18, update_every=4)
    w_cf = apply_v18_scale_down_anti_whipsaw_shield(b_fl, w_mf, max_mult=1.00, crowd_th=1.35, crowd_slope=0.45)
    assert float(np.max(np.abs(w_c1 + w_cf))) == 0.0

    perm = np.array([3, 7, 1, 5, 0, 6, 2, 4], dtype=int)
    b_p = _permute_bundle(b_inv, perm)
    w_mp, _ = build_v18_prereg_strongdd_softrp_meta(b_p, {k: v[:, perm].copy() for k, v in fams_inv.items()}, n_clusters=2, lag=2, cov_window=36, vol_window=18, update_every=4)
    w_cp = apply_v18_scale_down_anti_whipsaw_shield(b_p, w_mp, max_mult=1.00, crowd_th=1.35, crowd_slope=0.45)
    assert float(np.max(np.abs(w_cp - w_c1[:, perm]))) < 1e-5

    # Synthetic anti-hedged short-squeeze stress: longs dump while shorts rip synchronously!
    T, N = 80, 8
    ts = pd.date_range('2024-01-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    w_sig = np.zeros((T, N), dtype=np.float32)
    w_sig[6:] = (signs * 0.05).astype(np.float32)

    rng = np.random.default_rng(1303)
    ret1 = rng.normal(0.0, 0.015, size=(T, N))
    # Bars 34..48: synchronous anti-hedged squeeze oscillating wildly along `signs` while coin v6 stays modest!
    for t in range(34, 48):
        flip_s = -1.0 if (t % 2 == 0) else 0.35
        ret1[t] = signs * (flip_s * 0.032) + rng.normal(0.0, 0.004, size=N)
    vol_ref = np.full((T, N), 0.016, dtype=np.float32)
    v6 = np.full((T, N), 0.016, dtype=np.float32)
    cov = np.broadcast_to((0.016 ** 2) * np.eye(N), (T, N, N)).astype(np.float32).copy()
    b_sqz = CryptoMarketBundle(
        timestamps=ts, symbols=[f'C{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref, v6=v6, btc_beta=np.ones((T, N), dtype=np.float32), cov_shrunk=cov,
        X_odd=np.zeros((T, N, 40), dtype=np.float32), X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='anti_hedged_squeeze',
    )
    w_off, d_off = apply_v18_scale_down_anti_whipsaw_shield(
        b_sqz, w_sig, stagger_bars=1, max_mult=1.00, scale_reb=2, crowd_slope=0.0, return_diagnostics=True
    )
    w_on, d_on = apply_v18_scale_down_anti_whipsaw_shield(
        b_sqz, w_sig, stagger_bars=1, max_mult=1.00, scale_reb=2, crowd_th=1.35, crowd_slope=0.65, return_diagnostics=True
    )
    assert float(np.min(d_on['crowd_series'][36:48])) < 0.85, f'Expected crowding brake to activate: {d_on["crowd_series"][36:48]}'
    assert float(np.mean(d_on['crowd_series'][12:30])) > 0.98, 'Expected crowding brake inactive on calm independent bars'
    assert float(np.mean(d_on['m_series'][38:48])) < float(np.mean(d_off['m_series'][38:48]))


def test_v18_r3_colab_runner_end_to_end_tiny_smoke(tmp_path: Path):
    """End-to-end dry-run smoke verification of `run_colab_v18_benchmark` on a tiny synthetic
    bundle (`T=64, N=8`, `<1s`, Cloud Rule V4 compliant) proving zero schema/key/crash bugs
    before Opt-16 launches on Colab CPU."""
    b, fams = _make_tiny_bundle(T=64, N=8, M=4, pre_oos=8, seed=1404)
    b_path = tmp_path / 'tiny_u8_bundle.npz'
    np.savez_compressed(
        b_path,
        timestamps_ns=b.timestamps.as_unit('ns').asi8,
        symbols=np.array(b.symbols),
        btc_idx=np.array([b.btc_idx], dtype=np.int64),
        alive=b.alive,
        ret1=b.ret1,
        funding=b.funding,
        vol_ref=b.vol_ref,
        v6=b.v6,
        btc_beta=b.btc_beta,
        cov_shrunk=b.cov_shrunk,
        X_odd=b.X_odd,
        X_even=b.X_even,
        data_sha256=np.array(b.data_sha256),
    )
    ckpt_dir = tmp_path / 'ckpts'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for idx, (k, w_arr) in enumerate(fams.items()):
        gen = f'V{13 + idx}'
        np.savez_compressed(ckpt_dir / f'{gen}_{k}_oos.npz', weights_4h=w_arr.astype(np.float32))

    smoke_spec = {
        'agent': 'Opt-07',
        'spec_version': 'tiny_smoke',
        'execution_target': 'colab_cpu_only',
        'universes': [{
            'name': 'tiny_u8',
            'bundle_path': str(b_path),
            'loader': 'glob_npz',
            'ckpt_root': str(ckpt_dir),
            'family_npz_glob': '*_oos.npz',
            'oos_start': '2024-01-02',
            'oos_end': '2024-02-01',
        }],
        'stress_audit_candidates': ['Smoke_Flagship'],
        'candidates': [
            {
                'name': 'Smoke_Unscaled',
                'meta_kwargs': {'n_clusters': 2, 'lag': 2, 'cov_windows': [24, 32], 'vol_window': 16, 'update_every': 4, 'min_eff_fam_ratio': 0.25, 'max_net': 0.05},
                'shield_kwargs': None,
            },
            {
                'name': 'Smoke_Flagship',
                'meta_kwargs': {'n_clusters': 2, 'lag': 2, 'cov_windows': [24, 32], 'vol_window': 16, 'update_every': 4, 'min_eff_fam_ratio': 0.25, 'max_net': 0.05},
                'shield_kwargs': {'max_mult': 1.00, 'crowd_th': 1.35, 'crowd_slope': 0.45, 'max_net': 0.05},
            },
        ],
        'plateau_sensitivity': [
            {
                'name': 'Smoke_P1',
                'meta_kwargs': {'n_clusters': 2, 'lag': 2, 'cov_windows': [24, 32], 'vol_window': 16, 'update_every': 4, 'max_net': 0.05},
                'shield_kwargs': {'max_mult': 1.00, 'vol_allowance': 1.25, 'max_net': 0.05},
            },
        ],
    }
    spec_p = tmp_path / 'smoke_spec.json'
    spec_p.write_text(json.dumps(smoke_spec), encoding='utf-8')

    rep = run_colab_v18_benchmark(spec_path=spec_p, out_dir=tmp_path, universe_filter='tiny_u8')
    u_res = rep['universes']['tiny_u8']
    assert u_res['status'] == 'OK'
    assert u_res['n_coins'] == 8 and u_res['n_families'] == 4
    assert (tmp_path / 'V18_COLAB_REPORT_tiny_u8.json').is_file()
    assert (tmp_path / 'V18_COLAB_REPORT_tiny_u8.json.sha256').is_file()

    fl = u_res['candidates']['Smoke_Flagship_tiny_u8']
    assert Path(fl['npz_path']).is_file()
    assert fl['kpis']['sr_1x'] is not None
    assert fl['kpis']['mdd_pct'] is not None
    assert fl['kpis']['calmar'] is not None
    assert 'institutional_stress' in fl
    st = fl['institutional_stress']
    assert '24H1' in st['subperiods']
    assert 'lag_plus_4h' in st['latency'] and st['latency']['lag_plus_4h']['sr_1x'] is not None
    assert st['loco']['worst_coin'] in b.symbols
    assert len(st['logo']['by_gen']) == 4
    assert u_res['plateau_sensitivity']['n_grid_points'] == 1
    assert u_res['plateau_sensitivity']['rows'][0]['sr_1x'] is not None
    assert 'pbo' in u_res['cscv_pbo_252_splits_all_models']
