"""Strict invariant & regression unit tests for Opt-07 PreReg-40F Meta-Ensemble & Low-Kurtosis Risk-Overlay.

Verifies:
  1. Exact 0.00e+00 causal prefix invariance (`< t0` unchanged when corrupting `>= t0`).
  2. Strict `< t - 1` meta-allocation return lag (`alloc[:, :t0]` unchanged when corrupting `ret1/funding >= t0 - 1`).
  3. Exact 0.00e+00 FP32 sign-odd equivariance (`w(-X) == -w(X)`).
  4. Coin-permutation equivariance (`< 1e-5`) and exact `0.00e+00` family-key-order invariance.
  5. Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`,
     exact `<= 1e-5` for `exact_zero_center=True`, `dead_coin == 0.0`, `pre_oos == 0.0`).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    apply_causal_garch_dvol_tailcap_overlay,
    apply_coin_risk_parity_pre_deadband,
    apply_homothetic_convex_garch_overlay,
    build_prereg_40f_auto_hier_meta,
    build_prereg_40f_strongdd_autohier,
    compute_cscv_pbo,
    project_c0_heavy_side_np,
    run_latency_and_cost_stress_audit,
    run_leave_one_coin_out_audit,
)


def _make_synthetic_bundle_and_families(T: int = 320, N: int = 8, M: int = 6, pre_oos: int = 40, seed: int = 7):
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2023-12-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    alive[:, -1] = np.arange(T) >= 20  # 1 coin starts dead for first 20 bars
    alive[150:160, 2] = False          # temporary dead-coin window

    ret1 = (rng.normal(0.0, 0.018, size=(T, N)) * alive).astype(np.float32)
    # Inject a realistic shock bar to exercise GARCH & tail-shock branches
    ret1[200, :] = np.where(alive[200], rng.normal(0.0, 0.09, size=N), 0.0).astype(np.float32)
    funding = (rng.normal(0.0, 0.0002, size=(T, N)) * alive).astype(np.float32)
    vol_ref = np.clip(np.abs(rng.normal(0.02, 0.005, size=(T, N))), 0.006, 0.10).astype(np.float32)
    v6 = np.clip(vol_ref * rng.uniform(0.7, 2.2, size=(T, N)), 0.005, 0.25).astype(np.float32)
    btc_beta = np.ones((T, N), dtype=np.float32)

    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        v = vol_ref[t].astype(np.float64)
        base = 0.25 * np.outer(v, v) + 0.75 * np.diag(v * v)
        cov[t] = base.astype(np.float32)

    X_odd = (rng.normal(0.0, 0.5, size=(T, N, 40)) * alive[:, :, None]).astype(np.float32)
    X_even = (np.abs(rng.normal(0.0, 0.5, size=(T, N, 24))) * alive[:, :, None]).astype(np.float32)

    bundle = CryptoMarketBundle(
        timestamps=ts,
        symbols=[f'COIN{i}USDT' for i in range(N)],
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
        data_sha256='synthetic_test_sha',
    )

    fams: dict[str, np.ndarray] = {}
    for m_i in range(M):
        w = np.zeros((T, N), dtype=np.float32)
        raw = rng.normal(0.0, 0.04, size=(T - pre_oos, N))
        # Give realistic correlation structure (2 clusters)
        if m_i < M // 2:
            raw = 0.7 * rng.normal(0.0, 0.04, size=(T - pre_oos, 1)) + 0.3 * raw
        raw = np.clip(raw, -0.14, 0.14)
        w[pre_oos:] = (raw * alive[pre_oos:]).astype(np.float32)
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


def test_heavy_side_c0_projection_invariants():
    rng = np.random.default_rng(123)
    for exact_zero in (False, True):
        lim = 0.0 if exact_zero else 0.05
        for _ in range(50):
            al = rng.uniform(size=16) > 0.15
            if np.sum(al) < 3:
                al[:4] = True
            w = rng.normal(0.06, 0.12, size=16)
            p1 = project_c0_heavy_side_np(w, al, max_coin=0.18, max_net=lim, max_gross=2.0, rel_share_cap=0.125)
            p2 = project_c0_heavy_side_np(-w, al, max_coin=0.18, max_net=lim, max_gross=2.0, rel_share_cap=0.125)
            # Exact FP32 sign-oddness
            assert float(np.max(np.abs(p1.astype(np.float32) + p2.astype(np.float32)))) == 0.0
            # Hard C0 constraints
            assert float(np.max(np.abs(p1))) <= 0.18 + 1e-12
            assert float(np.sum(np.abs(p1))) <= 2.0 + 1e-12
            assert abs(float(np.sum(p1))) <= lim + 1e-9
            if np.any(~al):
                assert float(np.max(np.abs(p1[~al]))) == 0.0
            # Permutation equivariance
            perm = rng.permutation(16)
            pp = project_c0_heavy_side_np(w[perm], al[perm], max_coin=0.18, max_net=lim, max_gross=2.0, rel_share_cap=0.125)
            assert float(np.max(np.abs(pp - p1[perm]))) < 1e-12


def test_causal_prefix_and_strict_lag2_invariance():
    bundle, fams = _make_synthetic_bundle_and_families(T=300, N=8, M=6, pre_oos=30, seed=11)
    t0 = 180

    # Corrupt ALL inputs at >= t0
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.45
    b_corr.funding[t0:] = -0.02
    b_corr.vol_ref[t0:] = 0.25
    b_corr.v6[t0:] = 0.35
    b_corr.X_odd[t0:] = 5.0
    b_corr.X_even[t0:] = 9.0
    b_corr.cov_shrunk[t0:] *= 10.0
    fams_corr = {k: v.copy() for k, v in fams.items()}
    for k in fams_corr:
        fams_corr[k][t0:] = -0.15

    for ezc in (False, True):
        w_m1, d1 = build_prereg_40f_auto_hier_meta(
            bundle, fams, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc
        )
        w_m2, _ = build_prereg_40f_auto_hier_meta(
            b_corr, fams_corr, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1[:t0] - w_m2[:t0]))) == 0.0

        w_o1 = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m1, exact_zero_center=ezc)
        w_o2 = apply_causal_garch_dvol_tailcap_overlay(b_corr, w_m2, exact_zero_center=ezc)
        assert float(np.max(np.abs(w_o1[:t0] - w_o2[:t0]))) == 0.0

    # Strict < t - 1 lag check on meta-allocations: corrupt ret1/funding starting at t0 - 1!
    b_lag = copy.deepcopy(bundle)
    b_lag.ret1[t0 - 1:] = -0.35
    b_lag.funding[t0 - 1:] = 0.03
    _, d_ref = build_prereg_40f_auto_hier_meta(bundle, fams, n_clusters=2, lag=2, update_every=6, use_auto_brake=False)
    _, d_lag = build_prereg_40f_auto_hier_meta(b_lag, fams, n_clusters=2, lag=2, update_every=6, use_auto_brake=False)
    assert float(np.max(np.abs(d_ref['alloc'][:, :t0] - d_lag['alloc'][:, :t0]))) == 0.0


def test_exact_sign_odd_coin_perm_and_family_order_equivariance():
    bundle, fams = _make_synthetic_bundle_and_families(T=260, N=8, M=6, pre_oos=30, seed=19)
    b_flip = _flip_bundle(bundle)
    fams_flip = {k: (-v).astype(np.float32) for k, v in fams.items()}

    for ezc in (False, True):
        w_m1, _ = build_prereg_40f_auto_hier_meta(bundle, fams, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc)
        w_m2, _ = build_prereg_40f_auto_hier_meta(b_flip, fams_flip, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc)
        assert float(np.max(np.abs(w_m1 + w_m2))) == 0.0, f'Meta odd_err != 0 (ezc={ezc})'

        w_o1 = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m1, exact_zero_center=ezc)
        w_o2 = apply_causal_garch_dvol_tailcap_overlay(b_flip, w_m2, exact_zero_center=ezc)
        assert float(np.max(np.abs(w_o1 + w_o2))) == 0.0, f'Overlay odd_err != 0 (ezc={ezc})'

        # Hard C0 check on outputs
        assert float(np.max(np.abs(w_o1))) <= 0.18 + 1e-6
        assert float(np.max(np.sum(np.abs(w_o1), axis=1))) <= 2.0 + 1e-6
        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        assert float(np.max(np.abs(np.sum(w_o1, axis=1)))) <= net_cap
        assert float(np.max(np.abs(w_o1[~bundle.alive]))) == 0.0
        assert float(np.max(np.abs(w_o1[:30]))) == 0.0

    # Coin-permutation equivariance
    perm = np.array([5, 2, 7, 0, 4, 1, 6, 3], dtype=int)
    b_perm = _permute_bundle(bundle, perm)
    fams_perm = {k: v[:, perm].copy() for k, v in fams.items()}
    w_m_orig, _ = build_prereg_40f_auto_hier_meta(bundle, fams, n_clusters=2, lag=2, update_every=12)
    w_m_perm, _ = build_prereg_40f_auto_hier_meta(b_perm, fams_perm, n_clusters=2, lag=2, update_every=12)
    assert float(np.max(np.abs(w_m_perm - w_m_orig[:, perm]))) < 1e-5

    w_o_orig = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m_orig)
    w_o_perm = apply_causal_garch_dvol_tailcap_overlay(b_perm, w_m_perm)
    assert float(np.max(np.abs(w_o_perm - w_o_orig[:, perm]))) < 1e-5

    # Family key-order invariance (0.00e+00 exact!)
    fams_rev = {k: fams[k] for k in reversed(list(fams.keys()))}
    w_m_rev, _ = build_prereg_40f_auto_hier_meta(bundle, fams_rev, n_clusters=2, lag=2, update_every=12)
    assert float(np.max(np.abs(w_m_rev - w_m_orig))) == 0.0


def test_round2_strongdd_autohier_and_posths_overlay_invariants():
    """Verify Round 2 Strong-DD AutoHier + Post-Deadband Heavy-Side Overlay meet all 0.00e+00 invariants."""
    bundle, fams = _make_synthetic_bundle_and_families(T=320, N=8, M=6, pre_oos=30, seed=31)
    t0 = 190

    # 1. Exact 0.00e+00 causal prefix invariance (< t0 unchanged when corrupting >= t0)
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.42
    b_corr.funding[t0:] = -0.025
    b_corr.vol_ref[t0:] = 0.28
    b_corr.v6[t0:] = 0.40
    b_corr.X_odd[t0:] = -6.0
    b_corr.X_even[t0:] = 11.0
    b_corr.cov_shrunk[t0:] *= 12.0
    fams_corr = {k: v.copy() for k, v in fams.items()}
    for k in fams_corr:
        fams_corr[k][t0:] = 0.14

    for ezc in (False, True):
        w_m1, _ = build_prereg_40f_strongdd_autohier(
            bundle, fams, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc
        )
        w_m2, _ = build_prereg_40f_strongdd_autohier(
            b_corr, fams_corr, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1[:t0] - w_m2[:t0]))) == 0.0

        w_o1 = apply_causal_garch_dvol_tailcap_overlay(
            bundle, w_m1, exact_zero_center=ezc, post_heavy_side=True, hwm_w=90
        )
        w_o2 = apply_causal_garch_dvol_tailcap_overlay(
            b_corr, w_m2, exact_zero_center=ezc, post_heavy_side=True, hwm_w=90
        )
        assert float(np.max(np.abs(w_o1[:t0] - w_o2[:t0]))) == 0.0

    # 2. Strict < t - 1 (lag=2) and < t - 2 (lag=3) meta-allocation return lag invariance
    for lag_val in (2, 3):
        b_lag = copy.deepcopy(bundle)
        corrupt_from = t0 - (lag_val - 1)
        b_lag.ret1[corrupt_from:] = -0.38
        b_lag.funding[corrupt_from:] = 0.025
        _, d_ref = build_prereg_40f_strongdd_autohier(
            bundle, fams, n_clusters=2, lag=lag_val, update_every=6, use_auto_brake=False
        )
        _, d_lag = build_prereg_40f_strongdd_autohier(
            b_lag, fams, n_clusters=2, lag=lag_val, update_every=6, use_auto_brake=False
        )
        assert float(np.max(np.abs(d_ref['alloc'][:, :t0] - d_lag['alloc'][:, :t0]))) == 0.0

    # 3. Exact 0.00e+00 FP32 sign-odd equivariance + Hard C0 constraints
    b_flip = _flip_bundle(bundle)
    fams_flip = {k: (-v).astype(np.float32) for k, v in fams.items()}
    for ezc in (False, True):
        w_m1, _ = build_prereg_40f_strongdd_autohier(
            bundle, fams, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc
        )
        w_m2, _ = build_prereg_40f_strongdd_autohier(
            b_flip, fams_flip, n_clusters=2, lag=2, update_every=12, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1 + w_m2))) == 0.0

        w_o1 = apply_causal_garch_dvol_tailcap_overlay(
            bundle, w_m1, exact_zero_center=ezc, post_heavy_side=True, hwm_w=90
        )
        w_o2 = apply_causal_garch_dvol_tailcap_overlay(
            b_flip, w_m2, exact_zero_center=ezc, post_heavy_side=True, hwm_w=90
        )
        assert float(np.max(np.abs(w_o1 + w_o2))) == 0.0

        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        for mat in (w_m1, w_o1):
            assert float(np.max(np.abs(mat))) <= 0.18 + 1e-6
            assert float(np.max(np.sum(np.abs(mat), axis=1))) <= 2.0 + 1e-6
            assert float(np.max(np.abs(np.sum(mat, axis=1)))) <= net_cap
            assert float(np.max(np.abs(mat[~bundle.alive]))) == 0.0
            assert float(np.max(np.abs(mat[:30]))) == 0.0

    # 4. Coin-permutation equivariance (< 1e-5) and exact 0.00e+00 family-key-order invariance
    perm = np.array([3, 7, 1, 5, 0, 6, 2, 4], dtype=int)
    b_perm = _permute_bundle(bundle, perm)
    fams_perm = {k: v[:, perm].copy() for k, v in fams.items()}
    w_m_orig, _ = build_prereg_40f_strongdd_autohier(bundle, fams, n_clusters=2, lag=2, update_every=12)
    w_m_perm, _ = build_prereg_40f_strongdd_autohier(b_perm, fams_perm, n_clusters=2, lag=2, update_every=12)
    assert float(np.max(np.abs(w_m_perm - w_m_orig[:, perm]))) < 1e-5

    w_o_orig = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m_orig, post_heavy_side=True)
    w_o_perm = apply_causal_garch_dvol_tailcap_overlay(b_perm, w_m_perm, post_heavy_side=True)
    assert float(np.max(np.abs(w_o_perm - w_o_orig[:, perm]))) < 1e-5

    fams_rev = {k: fams[k] for k in reversed(list(fams.keys()))}
    w_m_rev, _ = build_prereg_40f_strongdd_autohier(bundle, fams_rev, n_clusters=2, lag=2, update_every=12)
    assert float(np.max(np.abs(w_m_rev - w_m_orig))) == 0.0


def test_round3_coin_risk_parity_dd_freeze_and_cscv_invariants():
    """Verify Round 3 Pre-Deadband Coin Risk-Parity, Non-Ratcheting DD-Freeze, and CSCV/PBO invariants."""
    bundle, fams = _make_synthetic_bundle_and_families(T=320, N=8, M=6, pre_oos=30, seed=43)
    t0 = 190

    # 1. Exact 0.00e+00 causal prefix invariance (< t0 unchanged when corrupting >= t0)
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = -0.35
    b_corr.funding[t0:] = 0.02
    b_corr.vol_ref[t0:] = 0.30
    b_corr.v6[t0:] = 0.45
    b_corr.X_odd[t0:] = 7.0
    b_corr.X_even[t0:] = 10.0
    b_corr.cov_shrunk[t0:] *= 9.0
    fams_corr = {k: v.copy() for k, v in fams.items()}
    for k in fams_corr:
        fams_corr[k][t0:] = -0.14

    for ezc in (False, True):
        w_m1, _ = build_prereg_40f_strongdd_autohier(
            bundle, fams, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.55, exact_zero_center=ezc
        )
        w_m2, _ = build_prereg_40f_strongdd_autohier(
            b_corr, fams_corr, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.55, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1[:t0] - w_m2[:t0]))) == 0.0

        w_o1 = apply_causal_garch_dvol_tailcap_overlay(
            bundle, w_m1, exact_zero_center=ezc, post_heavy_side=True, dd_freeze_thresh=0.010
        )
        w_o2 = apply_causal_garch_dvol_tailcap_overlay(
            b_corr, w_m2, exact_zero_center=ezc, post_heavy_side=True, dd_freeze_thresh=0.010
        )
        assert float(np.max(np.abs(w_o1[:t0] - w_o2[:t0]))) == 0.0

    # 2. Exact 0.00e+00 FP32 sign-odd equivariance + Hard C0
    b_flip = _flip_bundle(bundle)
    fams_flip = {k: (-v).astype(np.float32) for k, v in fams.items()}
    for ezc in (False, True):
        w_m1, _ = build_prereg_40f_strongdd_autohier(
            bundle, fams, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.60, exact_zero_center=ezc
        )
        w_m2, _ = build_prereg_40f_strongdd_autohier(
            b_flip, fams_flip, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.60, exact_zero_center=ezc
        )
        assert float(np.max(np.abs(w_m1 + w_m2))) == 0.0

        w_o1 = apply_causal_garch_dvol_tailcap_overlay(
            bundle, w_m1, exact_zero_center=ezc, post_heavy_side=True, dd_freeze_thresh=0.010
        )
        w_o2 = apply_causal_garch_dvol_tailcap_overlay(
            b_flip, w_m2, exact_zero_center=ezc, post_heavy_side=True, dd_freeze_thresh=0.010
        )
        assert float(np.max(np.abs(w_o1 + w_o2))) == 0.0

        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        for mat in (w_m1, w_o1):
            assert float(np.max(np.abs(mat))) <= 0.18 + 1e-6
            assert float(np.max(np.sum(np.abs(mat), axis=1))) <= 2.0 + 1e-6
            assert float(np.max(np.abs(np.sum(mat, axis=1)))) <= net_cap
            assert float(np.max(np.abs(mat[~bundle.alive]))) == 0.0
            assert float(np.max(np.abs(mat[:30]))) == 0.0

    # 3. Coin-permutation equivariance (< 1e-5) & family-order invariance (0.00e+00)
    perm = np.array([6, 1, 4, 7, 0, 3, 5, 2], dtype=int)
    b_perm = _permute_bundle(bundle, perm)
    fams_perm = {k: v[:, perm].copy() for k, v in fams.items()}
    w_m_orig, _ = build_prereg_40f_strongdd_autohier(bundle, fams, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.55)
    w_m_perm, _ = build_prereg_40f_strongdd_autohier(b_perm, fams_perm, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.55)
    assert float(np.max(np.abs(w_m_perm - w_m_orig[:, perm]))) < 1e-5

    w_rp_a = apply_coin_risk_parity_pre_deadband(bundle, w_m_orig, vol_gamma=0.75, deadband=0.004)
    w_rp_b = apply_coin_risk_parity_pre_deadband(b_perm, w_m_perm, vol_gamma=0.75, deadband=0.004)
    assert float(np.max(np.abs(w_rp_b - w_rp_a[:, perm]))) < 1e-5

    fams_rev = {k: fams[k] for k in reversed(list(fams.keys()))}
    w_m_rev, _ = build_prereg_40f_strongdd_autohier(bundle, fams_rev, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.55)
    assert float(np.max(np.abs(w_m_rev - w_m_orig))) == 0.0

    # 4. CSCV/PBO sanity check: clear planted true-skill config -> PBO == 0.0
    rng = np.random.default_rng(77)
    R_sig = rng.normal(0.0, 0.01, size=(500, 6))
    R_sig[:, 0] += 0.006  # Strong true edge
    cscv = compute_cscv_pbo(R_sig, n_blocks=10)
    assert cscv['n_splits'] == 252
    assert cscv['pbo'] < 0.05


def test_round4_convex_garch_tail_ceiling_invariants():
    """Verify Round 4 Convex GARCH Tail-Ceiling meets 0.00e+00 causality, 0.00e+00 sign-oddness,
    coin-permutation equivariance, hard C0, and actively damps acute shock bars."""
    bundle, fams = _make_synthetic_bundle_and_families(T=320, N=8, M=6, pre_oos=30, seed=53)
    # Inject a strong 3-bar volatility cluster aligned with realistic market shocks so gr > garch_ratio_th fires!
    rng_s = np.random.default_rng(99)
    for tb in (185, 186, 200, 201):
        bundle.ret1[tb] = np.where(bundle.alive[tb], rng_s.normal(0.0, 0.16, size=8), 0.0).astype(np.float32)
    t0 = 195
    w_m, _ = build_prereg_40f_strongdd_autohier(
        bundle, fams, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.50
    )

    # 1. Exact 0.00e+00 causal prefix invariance (< t0 unchanged when corrupting >= t0)
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.45
    b_corr.funding[t0:] = -0.02
    b_corr.vol_ref[t0:] = 0.30
    b_corr.v6[t0:] = 0.45
    b_corr.cov_shrunk[t0:] *= 10.0
    w_m_corr = w_m.copy()
    w_m_corr[t0:] = -0.10

    ov_kw = dict(
        target_vol_ann=0.055, garch_mult=1.25, garch_convex_k=1.8, garch_ratio_th=1.15,
        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, max_mult=2.5, post_heavy_side=True,
    )
    for ezc in (False, True):
        o1 = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m, exact_zero_center=ezc, **ov_kw)
        o2 = apply_causal_garch_dvol_tailcap_overlay(b_corr, w_m_corr, exact_zero_center=ezc, **ov_kw)
        assert float(np.max(np.abs(o1[:t0] - o2[:t0]))) == 0.0

    # 2. Exact 0.00e+00 FP32 sign-odd equivariance + Hard C0
    b_flip = _flip_bundle(bundle)
    for ezc in (False, True):
        o1 = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m, exact_zero_center=ezc, **ov_kw)
        o2 = apply_causal_garch_dvol_tailcap_overlay(b_flip, (-w_m).astype(np.float32), exact_zero_center=ezc, **ov_kw)
        assert float(np.max(np.abs(o1 + o2))) == 0.0
        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        assert float(np.max(np.abs(o1))) <= 0.18 + 1e-6
        assert float(np.max(np.sum(np.abs(o1), axis=1))) <= 2.0 + 1e-6
        assert float(np.max(np.abs(np.sum(o1, axis=1)))) <= net_cap
        assert float(np.max(np.abs(o1[~bundle.alive]))) == 0.0
        assert float(np.max(np.abs(o1[:30]))) == 0.0

    # 3. Coin-permutation equivariance (< 1e-5)
    perm = np.array([2, 6, 0, 5, 7, 1, 4, 3], dtype=int)
    b_perm = _permute_bundle(bundle, perm)
    o_orig = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m, **ov_kw)
    o_perm = apply_causal_garch_dvol_tailcap_overlay(b_perm, w_m[:, perm], **ov_kw)
    assert float(np.max(np.abs(o_perm - o_orig[:, perm]))) < 1e-5

    # 4. Behavioral check: convex ceiling strictly reduces gross right at injected shock bars
    o_lin = apply_causal_garch_dvol_tailcap_overlay(bundle, w_m, **{**ov_kw, 'garch_convex_k': 0.0})
    assert float(np.sum(np.abs(o_orig[201]))) <= float(np.sum(np.abs(o_lin[201]))) + 1e-6
    assert float(np.max(np.abs(o_orig - o_lin))) > 1e-4


def test_round5_homothetic_scaling_and_stress_audits():
    """Verify Round 5 homothetic Balanced/Growth scaling meets 0.00e+00 causality, 0.00e+00 sign-oddness,
    coin-permutation equivariance, hard C0 at S=1.65 & S=2.30, and stress audit helpers run cleanly."""
    bundle, fams = _make_synthetic_bundle_and_families(T=320, N=8, M=6, pre_oos=30, seed=67)
    t0 = 195
    w_m, _ = build_prereg_40f_strongdd_autohier(
        bundle, fams, n_clusters=2, lag=2, update_every=12, coin_rp_gamma=0.50
    )

    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = -0.40
    b_corr.funding[t0:] = 0.02
    b_corr.vol_ref[t0:] = 0.30
    b_corr.v6[t0:] = 0.45
    b_corr.cov_shrunk[t0:] *= 9.0
    w_m_corr = w_m.copy()
    w_m_corr[t0:] = 0.12

    b_flip = _flip_bundle(bundle)
    perm = np.array([7, 3, 5, 0, 4, 1, 6, 2], dtype=int)
    b_perm = _permute_bundle(bundle, perm)

    base_kw = dict(
        stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
        garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
        use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0, w_db=0.007, post_heavy_side=True,
    )
    for scale, ezc in [(1.65, False), (2.30, False), (1.65, True)]:
        lim = 0.0 if ezc else 0.05
        o1 = apply_homothetic_convex_garch_overlay(
            bundle, w_m, risk_budget_scale=scale, max_net=lim, exact_zero_center=ezc, **base_kw
        )
        o2 = apply_homothetic_convex_garch_overlay(
            b_corr, w_m_corr, risk_budget_scale=scale, max_net=lim, exact_zero_center=ezc, **base_kw
        )
        assert float(np.max(np.abs(o1[:t0] - o2[:t0]))) == 0.0

        o_flip = apply_homothetic_convex_garch_overlay(
            b_flip, (-w_m).astype(np.float32), risk_budget_scale=scale, max_net=lim, exact_zero_center=ezc, **base_kw
        )
        assert float(np.max(np.abs(o1 + o_flip))) == 0.0

        o_perm = apply_homothetic_convex_garch_overlay(
            b_perm, w_m[:, perm], risk_budget_scale=scale, max_net=lim, exact_zero_center=ezc, **base_kw
        )
        assert float(np.max(np.abs(o_perm - o1[:, perm]))) < 1e-5

        net_cap = 1e-5 if ezc else 0.05 + 1e-5
        assert float(np.max(np.abs(o1))) <= 0.18 + 1e-6
        assert float(np.max(np.sum(np.abs(o1), axis=1))) <= 2.0 + 1e-6
        assert float(np.max(np.abs(np.sum(o1, axis=1)))) <= net_cap
        assert float(np.max(np.abs(o1[~bundle.alive]))) == 0.0
        assert float(np.max(np.abs(o1[:30]))) == 0.0

    # Stress audit helper sanity check on synthetic OOS window
    o_syn = apply_homothetic_convex_garch_overlay(
        bundle, w_m, risk_budget_scale=1.65, max_net=0.05, **base_kw
    )
    lat = run_latency_and_cost_stress_audit(bundle, o_syn, start='2023-12-10', end='2024-01-20')
    assert 'sr_0x' in lat['cost_stress_0x_to_5x'] and 'sr_5x' in lat['cost_stress_0x_to_5x']
    assert 'lag_4h_1x_sr' in lat['execution_latency_stress']
    loco = run_leave_one_coin_out_audit(bundle, o_syn, start='2023-12-10', end='2024-01-20')
    assert loco['n_coins'] == 8 and len(loco['per_coin']) == 8


def test_exported_candidates_hard_c0_and_metadata():
    cand_dir = Path(__file__).resolve().parent / 'candidates'
    npz_files = sorted(cand_dir.glob('*.npz'))
    if not npz_files:
        return  # Populated when prereg_meta_opt.py benchmark has run
    for p in npz_files:
        with np.load(p, allow_pickle=False) as z:
            assert 'weights_4h' in z and 'data_sha256' in z and 'meta' in z, p.name
            w = np.asarray(z['weights_4h'], dtype=np.float64)
        assert np.all(np.isfinite(w)), p.name
        assert float(np.max(np.abs(w))) <= 0.18 + 1e-5, p.name
        assert float(np.max(np.sum(np.abs(w), axis=1))) <= 2.0 + 1e-5, p.name
        net_lim = 1e-4 if 'ExactZC' in p.name else 0.05 + 1e-5
        assert float(np.max(np.abs(np.sum(w, axis=1)))) <= net_lim, f'{p.name} max_abs_net={np.max(np.abs(np.sum(w, axis=1)))}'
