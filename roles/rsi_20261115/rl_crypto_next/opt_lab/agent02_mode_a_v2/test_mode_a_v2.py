"""Strict Unit, Invariant & Kurtosis-Regression Test Suite for Mode A v2.2 (Agent 02).

Verifies:
1. 0.00e+00 prefix causality across all overlays (v2.2 default, v2.2 zero-constant causal rolling q,
   v2.2 low-TO, v2.1 legacy, Squeeze-Adaptive Firm-NTB, hard NTB).
2. 0.00e+00 FP32 sign-flip equivariance (`||w(-X, -w) + w(X, w)||_inf == 0.0`).
3. 0.00e+00 coin-permutation equivariance (`||w(perm) - w[:, perm]||_inf == 0.0`).
4. Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`,
   `dead_coin == 0.0`, `pre_oos == 0.0`) on real OOS + 10x extreme random + one-sided stress weights.
5. Exact scale invariance below C0 caps across all 3 pillars (zero double-scaling guarantee).
6. Liveness / zero-stuck-multiplier guarantee (`m_cur` cleanly returns to `1.0` after crash).
7. Exported candidate `.npz` artifact verification: SHA-256 integrity, Hard C0 on all 49,656 bars
   for all 3 exported weight variants (`weights_1h`, `weights_1h_causal_q99`, `weights_1h_low_to`),
   AND explicit 4h-resampled Pearson kurtosis regression guard (`pK4h <= raw` on 6/6 AND
   `pK4h <= 35.0` on `Hier2L_Bal_8p5` & `Hier2L_Grow_12p0`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import HourlyMarketBundle, load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    ModeAV2Config,
    apply_1h_firm_ntb_filter,
    apply_1h_flash_crash_brake,
    apply_1h_mode_a_v2,
    apply_1h_ntb_execution_filter,
    compound_1h_to_utc_4h,
    make_v21_legacy_config,
    make_v22_legacy_config,
    make_v23_low_to_config,
    make_v24_hr6_fixed_config,
    make_v25_sparse_causal_q_config,
    make_v25_sparse_continuous_p95_config,
    make_v25_sparse_hr6_fund_config,
    make_v25_sparse_pre2024_config,
    project_c0_heavy_side_np,
    project_c0_hybrid_np,
)

AGENT_DIR = Path(__file__).resolve().parent


@pytest.fixture(scope='module')
def bundle_1h() -> HourlyMarketBundle:
    assert DEFAULT_1H_BUNDLE_PATH.is_file()
    return load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH, rebuild=False)


@pytest.fixture(scope='module')
def bundle_4h():
    return load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')


@pytest.fixture(scope='module')
def sample_w1_hier(bundle_4h, bundle_1h: HourlyMarketBundle) -> np.ndarray:
    p = NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz'
    assert p.is_file()
    w4 = load_weights_4h_from_npz(p)
    return upsample_4h_weights_causal(w4, bundle_4h.timestamps, bundle_1h.timestamps)


def _slice_bundle(b: HourlyMarketBundle, start: int, end: int) -> HourlyMarketBundle:
    return HourlyMarketBundle(
        timestamps=b.timestamps[start:end],
        symbols=list(b.symbols),
        X_odd=b.X_odd[start:end].copy(),
        X_even=b.X_even[start:end].copy(),
        odd_names=list(b.odd_names),
        even_names=list(b.even_names),
        ret1=b.ret1[start:end].copy(),
        funding=b.funding[start:end].copy(),
        v6=b.v6[start:end].copy(),
        vol_ref=b.vol_ref[start:end].copy(),
        cov_shrunk=b.cov_shrunk[start:end].copy(),
        alive=b.alive[start:end].copy(),
        btc_idx=b.btc_idx,
        data_sha256=b.data_sha256,
    )


def _flip_bundle(b: HourlyMarketBundle) -> HourlyMarketBundle:
    return dataclasses.replace(
        b,
        X_odd=(-b.X_odd).astype(np.float32),
        ret1=(-b.ret1).astype(np.float32),
        funding=(-b.funding).astype(np.float32),
    )


def _permute_bundle(b: HourlyMarketBundle, perm: np.ndarray) -> HourlyMarketBundle:
    p = np.asarray(perm, dtype=np.int64)
    new_btc = int(np.flatnonzero(p == b.btc_idx)[0])
    return HourlyMarketBundle(
        timestamps=b.timestamps,
        symbols=[b.symbols[i] for i in p],
        X_odd=b.X_odd[:, p, :].copy(),
        X_even=b.X_even[:, p, :].copy(),
        odd_names=list(b.odd_names),
        even_names=list(b.even_names),
        ret1=b.ret1[:, p].copy(),
        funding=b.funding[:, p].copy(),
        v6=b.v6[:, p].copy(),
        vol_ref=b.vol_ref[:, p].copy(),
        cov_shrunk=b.cov_shrunk[:, p, :][:, :, p].copy(),
        alive=b.alive[:, p].copy(),
        btc_idx=new_btc,
        data_sha256=b.data_sha256,
    )


def _compute_pk4h_1x(bundle_1h: HourlyMarketBundle, w_1h: np.ndarray) -> float:
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev = oix - 1
    we = np.asarray(w_1h[prev], dtype=np.float64)
    r = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig = np.asarray(bundle_1h.vol_ref[prev], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    net_1h = np.sum(we * r - we * f, axis=1) - (0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(sig * (dw ** 1.5), axis=1))
    r4, _ = compound_1h_to_utc_4h(net_1h, ts[oix])
    return float(kurtosis(r4, fisher=False))


def test_mode_a_v2_strict_prefix_causality(bundle_1h: HourlyMarketBundle, sample_w1_hier: np.ndarray) -> None:
    """Poisoning all future bars t > T_cut MUST yield exact 0.00e+00 change for t <= T_cut."""
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2025-09-20 00:00:00')))
    s1 = s0 + 1200
    T_cut = 700
    b_sub = _slice_bundle(bundle_1h, s0, s1)
    w_sub = sample_w1_hier[s0:s1].copy()

    b_poi = _slice_bundle(bundle_1h, s0, s1)
    b_poi.X_odd[T_cut + 1:] = -4.1
    b_poi.X_even[T_cut + 1:] = 3.9
    b_poi.ret1[T_cut + 1:] = -0.24
    b_poi.funding[T_cut + 1:] = 0.02
    b_poi.v6[T_cut + 1:] = 0.49
    b_poi.vol_ref[T_cut + 1:] = 0.002
    b_poi.cov_shrunk[T_cut + 1:] *= 30.0
    w_poi = w_sub.copy()
    w_poi[T_cut + 1:] = -0.17

    overlays = [
        ('firm_vol_sq_dust_c0', lambda b, w: apply_1h_firm_ntb_filter(b, w, firm_rho=0.26, firm_dust_alpha=1.20, firm_vol_pow=0.60, vol_adaptive=True, squeeze_adaptive=True, max_net=0.05)),
        ('firm_vol_adapt_c0', lambda b, w: apply_1h_firm_ntb_filter(b, w, firm_rho=0.20, vol_adaptive=True, max_net=0.05)),
        ('legacy_ntb_c0', lambda b, w: apply_1h_ntb_execution_filter(b, w, tau_ntb=0.005, max_net=0.05)),
        ('flash_brake_v23', lambda b, w: apply_1h_flash_crash_brake(b, w, z1_strength=0.40, sq_strength=0.50, id168_strength=0.35, id168_schmitt_margin=0.08, max_net=0.05)),
        ('mode_a_v23_strict_c0', lambda b, w: apply_1h_mode_a_v2(b, w, ModeAV2Config(max_net=0.05))),
        ('mode_a_v23_causal_q', lambda b, w: apply_1h_mode_a_v2(b, w, ModeAV2Config(use_causal_rolling_quantile=True, z1_strength=0.46, id168_strength=0.38, max_net=0.05))),
        ('mode_a_v23_low_to', lambda b, w: apply_1h_mode_a_v2(b, w, make_v23_low_to_config())),
        ('mode_a_v24_hr6_locked', lambda b, w: apply_1h_mode_a_v2(b, w, make_v24_hr6_fixed_config(lock_hr7=True))),
        ('mode_a_v25_sparse_p95', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_continuous_p95_config())),
        ('mode_a_v25_sparse_pre2024', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_pre2024_config())),
        ('mode_a_v25_sparse_causal_q', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_causal_q_config())),
        ('mode_a_v25_sparse_hr6_fund', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_hr6_fund_config(lock_hr7=True))),
        ('mode_a_v22_legacy', lambda b, w: apply_1h_mode_a_v2(b, w, make_v22_legacy_config())),
        ('mode_a_v21_legacy', lambda b, w: apply_1h_mode_a_v2(b, w, make_v21_legacy_config())),
    ]
    for name, fn in overlays:
        out_clean = fn(b_sub, w_sub)
        out_poi = fn(b_poi, w_poi)
        diff = float(np.max(np.abs(out_clean[:T_cut + 1] - out_poi[:T_cut + 1])))
        assert diff == 0.0, f'{name} violated 0.00e+00 prefix causality: max_diff={diff}'


def test_mode_a_v2_exact_sign_odd_perm_equivariance_and_hard_c0(
    bundle_1h: HourlyMarketBundle,
    sample_w1_hier: np.ndarray,
) -> None:
    """Verify exact 0.00e+00 FP32 sign-odd, 0.00e+00 coin-permutation equivariance, and Hard C0."""
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2025-09-25 00:00:00')))
    s1 = s0 + 1000
    b_pos = _slice_bundle(bundle_1h, s0, s1)
    b_pos.alive[200:260, 5] = False
    b_neg = _flip_bundle(b_pos)

    rng = np.random.default_rng(20261213)
    perm = rng.permutation(len(b_pos.symbols))
    b_perm = _permute_bundle(b_pos, perm)

    w_pos = sample_w1_hier[s0:s1].copy()
    w_neg = (-w_pos).astype(np.float32)
    w_perm = w_pos[:, perm].copy()

    overlays = [
        ('firm_vol_sq_dust_c0', lambda b, w: apply_1h_firm_ntb_filter(b, w, firm_rho=0.26, firm_dust_alpha=1.20, firm_vol_pow=0.60, vol_adaptive=True, squeeze_adaptive=True, max_net=0.05)),
        ('firm_static_c0', lambda b, w: apply_1h_firm_ntb_filter(b, w, firm_rho=0.20, vol_adaptive=False, max_net=0.05)),
        ('mode_a_v23_strict_c0', lambda b, w: apply_1h_mode_a_v2(b, w, ModeAV2Config(max_net=0.05))),
        ('mode_a_v23_causal_q', lambda b, w: apply_1h_mode_a_v2(b, w, ModeAV2Config(use_causal_rolling_quantile=True, z1_strength=0.46, id168_strength=0.38, max_net=0.05))),
        ('mode_a_v23_low_to', lambda b, w: apply_1h_mode_a_v2(b, w, make_v23_low_to_config())),
        ('mode_a_v24_hr6_locked', lambda b, w: apply_1h_mode_a_v2(b, w, make_v24_hr6_fixed_config(lock_hr7=True))),
        ('mode_a_v25_sparse_p95', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_continuous_p95_config())),
        ('mode_a_v25_sparse_pre2024', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_pre2024_config())),
        ('mode_a_v25_sparse_causal_q', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_causal_q_config())),
        ('mode_a_v25_sparse_hr6_fund', lambda b, w: apply_1h_mode_a_v2(b, w, make_v25_sparse_hr6_fund_config(lock_hr7=True))),
        ('mode_a_v22_legacy', lambda b, w: apply_1h_mode_a_v2(b, w, make_v22_legacy_config())),
        ('mode_a_v21_legacy', lambda b, w: apply_1h_mode_a_v2(b, w, make_v21_legacy_config())),
    ]
    for name, fn in overlays:
        out_pos = fn(b_pos, w_pos)
        out_neg = fn(b_neg, w_neg)
        out_perm = fn(b_perm, w_perm)

        assert np.isfinite(out_pos).all()
        odd_err = float(np.max(np.abs(out_pos + out_neg)))
        perm_err = float(np.max(np.abs(out_perm - out_pos[:, perm])))
        assert odd_err == 0.0, f'{name} sign-odd error {odd_err}'
        assert perm_err == 0.0, f'{name} perm-equivariance error {perm_err}'

        assert float(np.max(np.abs(out_pos))) <= 0.18 + 1e-6, f'{name} breached max_coin'
        assert float(np.max(np.sum(np.abs(out_pos), axis=1))) <= 2.0 + 1e-5, f'{name} breached max_gross'
        assert float(np.max(np.abs(np.sum(out_pos, axis=1)))) <= 0.05 + 1e-5, f'{name} breached max_net<=0.05'
        assert float(np.max(np.abs(out_pos[~b_pos.alive]))) == 0.0, f'{name} non-zero dead coin weight'

    # 10x extreme random + one-sided stress tests for Hybrid C0 & Heavy-Side C0
    w_ext = rng.normal(0.5, 2.0, size=w_pos.shape).astype(np.float32)
    out_ext = apply_1h_mode_a_v2(b_pos, w_ext, ModeAV2Config(max_net=0.05))
    assert float(np.max(np.abs(out_ext))) <= 0.18 + 1e-6
    assert float(np.max(np.sum(np.abs(out_ext), axis=1))) <= 2.0 + 1e-5
    assert float(np.max(np.abs(np.sum(out_ext, axis=1)))) <= 0.05 + 1e-5
    assert float(np.max(np.abs(out_ext[~b_pos.alive]))) == 0.0

    # Pathological all-long vector (S == 0) must still clamp cleanly to net == 0.05
    al_all = np.ones(16, dtype=bool)
    w_all_long = np.array([0.15, 0.15, 0.15, 0.15] + [0.0] * 12, dtype=np.float64)
    for gp in (0.0, 0.5, 1.0):
        wp = project_c0_hybrid_np(w_all_long, al_all, max_coin=0.18, max_net=0.05, max_gross=2.0, gross_preserve=gp)
        wn = project_c0_hybrid_np(-w_all_long, al_all, max_coin=0.18, max_net=0.05, max_gross=2.0, gross_preserve=gp)
        assert abs(float(np.sum(wp)) - 0.05) < 1e-12
        assert float(np.max(np.abs(wp + wn))) == 0.0

    w_asym = np.array([0.12, 0.12, 0.12, 0.12, -0.05, -0.05] + [0.0] * 10, dtype=np.float64)
    wh = project_c0_heavy_side_np(w_asym, al_all, max_coin=0.18, max_net=0.05, max_gross=2.0)
    w5 = project_c0_hybrid_np(w_asym, al_all, max_coin=0.18, max_net=0.05, max_gross=2.0, gross_preserve=0.5)
    assert abs(float(np.sum(wh)) - 0.05) < 1e-12
    assert abs(float(np.sum(w5)) - 0.05) < 1e-12
    assert float(np.sum(np.abs(w5))) > float(np.sum(np.abs(wh)))
    assert np.all(w5[6:] == 0.0)


def test_mode_a_v2_scale_invariance_and_recovery_liveness(bundle_1h: HourlyMarketBundle) -> None:
    """Verify exact scale invariance below C0 caps across all 3 pillars and guaranteed m_cur -> 1.0."""
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2025-10-08 00:00:00')))
    s1 = s0 + 240
    b_sub = _slice_bundle(bundle_1h, s0, s1)
    b_sub.alive[:] = True

    w_base = np.zeros((240, 16), dtype=np.float32)
    w_base[:, :8] = 0.04
    w_base[:, 8:] = -0.04

    cfg = ModeAV2Config(max_net=0.05)
    out_1x, diag_1x = apply_1h_mode_a_v2(b_sub, w_base, cfg, return_diagnostics=True)
    out_2x, _ = apply_1h_mode_a_v2(b_sub, (2.0 * w_base).astype(np.float32), cfg, return_diagnostics=True)

    assert float(np.max(np.abs(out_2x - 2.0 * out_1x))) < 1e-6
    assert diag_1x['min_multiplier'] < 0.60
    assert float(diag_1x['m_hist'][-1]) == 1.0
    assert float(np.mean(diag_1x['m_hist'][-48:] == 1.0)) == 1.0


def test_mode_a_v2_zero_pre_oos_leakage(bundle_1h: HourlyMarketBundle, sample_w1_hier: np.ndarray) -> None:
    """When input weights are 0.0 pre-OOS (< 2024-01-01), output MUST be exact 0.0 pre-OOS."""
    out = apply_1h_mode_a_v2(bundle_1h, sample_w1_hier, ModeAV2Config(max_net=0.05))
    pre_mask = bundle_1h.timestamps < pd.Timestamp('2024-01-01')
    assert float(np.max(np.abs(out[pre_mask]))) == 0.0


def test_exported_strict_c0_candidate_npzs_and_kurtosis_guard(bundle_1h: HourlyMarketBundle) -> None:
    """Verify SHA-256, Hard C0, AND strict 4h kurtosis regression guard on all 6 exported NPZs."""
    manifest_path = AGENT_DIR / 'candidates' / 'MANIFEST.json'
    if not manifest_path.is_file():
        pytest.skip('Candidate NPZ manifest not yet generated')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert len(manifest['candidates']) == 6
    pre_mask = bundle_1h.timestamps < pd.Timestamp('2024-01-01')

    for entry in manifest['candidates']:
        fname = entry.get('filename') or entry['file']
        p = AGENT_DIR / 'candidates' / fname
        assert p.is_file(), f'Missing candidate file: {p}'
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_sha == entry['sha256'], f'SHA mismatch on {p.name}'
        with np.load(p, allow_pickle=False) as z:
            assert str(z['data_sha256_1h']) == bundle_1h.data_sha256
            w_raw = np.asarray(z['w_step_1h'], dtype=np.float32)
            pk4h_raw = _compute_pk4h_1x(bundle_1h, w_raw)

            for key in ('weights_1h', 'weights_1h_causal_q99', 'weights_1h_low_to'):
                w = np.asarray(z[key], dtype=np.float32)
                assert w.shape == bundle_1h.ret1.shape
                assert np.isfinite(w).all()
                assert float(np.max(np.abs(w[pre_mask]))) == 0.0
                assert float(np.max(np.abs(w[~bundle_1h.alive]))) == 0.0
                assert float(np.max(np.abs(w))) <= 0.18 + 1e-6
                assert float(np.max(np.sum(np.abs(w), axis=1))) <= 2.0 + 1e-5
                assert float(np.max(np.abs(np.sum(w, axis=1)))) <= 0.05 + 1e-5

                # Kurtosis regression guard (Supervisor 1 Round 18 requirement)
                pk4h = _compute_pk4h_1x(bundle_1h, w)
                assert pk4h <= pk4h_raw + 0.05, (
                    f'{entry["champion"]} [{key}] breached kurtosis guard: pK4h={pk4h:.2f} > raw={pk4h_raw:.2f}'
                )
                if 'Hier2L_PreStagV6' in entry['champion']:
                    assert pk4h <= 35.0, (
                        f'{entry["champion"]} [{key}] breached Hier2L pK4h <= 35 cap: pK4h={pk4h:.2f}'
                    )
