"""Lightweight synthetic tensor unit tests for Opt-17 Causal MTF Orthogonal Fusion (Round 2).

Strictly obeys CLOUD RULE V4:
  - ZERO historical bundle loading, ZERO heavy compute on Mac!
  - All tests use tiny synthetic tensors (T <= 96, N <= 8) and finish in < 2s.
  - Verifies EVERY hard mathematical invariant & 6 synthetic stress regimes:
    1. Strict +3h causal alignment & 0.00e+00 zero-lookahead proof
    2. 0.00e+00 prefix causality across all 5 ortho modes, High-Pass Filter, James-Stein IR & multi-family
    3. 0.00e+00 FP32 sign-odd equivariance (single-sleeve, HP+JSIR & multi-family)
    4. 0.00e+00 coin-permutation equivariance & multi-family key-order invariance
    5. Exact risk-metric Gram-Schmidt orthogonality (< 1e-12, incl. post-HP re-ortho), collinear-clone
       immunity (0.00e+00 anchor shrinkage), and one-sided cone counter-hedge preservation
    6. Round 2 High-Pass Innovation Filter cures frozen slow-carry drift traps
    7. Round 2 4h-Compounded James-Stein IR Allocator scales down on stronger 4h anchors & cuts negative-IR sleeves
    8. Multi-Family Regime Test: silences trapped Fam2 squeeze while keeping agile Fam4 PurePrice open
    9. Hard C0 compliance + extreme edge-case fuzzing (all-dead bar, single alive coin, NaN/Inf)
   10. UTC 4h-compounded Sharpe parity (< 1e-14), Newey-West HAC 4h SR & explicit 1h VR inflation audit
   11. Colab benchmark spec integrity, Opt-16 firewall self-audit & frozen-scope allowlist
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent17_multi_timeframe_fusion.mtf_orthogonal_fusion import (
    ALLOWED_FROZEN_BUNDLE_NAMES,
    BARS_PER_YEAR_4H,
    MAX_ALLOWED_EVAL_DATE,
    MTFOrthogonalFusionConfig,
    align_4h_to_1h_strict_plus3h,
    apply_causal_highpass_innovation_filter,
    compound_1h_to_utc4h,
    compute_cscv_pbo_4h,
    compute_symmetric_family_decorr_weights,
    eval_mtf_utc4h_compounded,
    fuse_mtf_multi_family_orthogonal,
    fuse_mtf_orthogonal,
    get_named_fusion_presets,
    orthogonalize_1h_against_4h,
    paired_block_bootstrap_4h_delta_sr,
    project_c0_strict_np,
    run_colab_benchmark_spec,
    verify_plus3h_alignment_zero_lookahead,
)

OPT17_DIR = Path(__file__).resolve().parent


@dataclass
class _SyntheticBundle1H:
    timestamps: pd.DatetimeIndex
    symbols: list[str]
    X_odd: np.ndarray
    X_even: np.ndarray
    odd_names: list[str]
    even_names: list[str]
    ret1: np.ndarray
    funding: np.ndarray
    v6: np.ndarray
    vol_ref: np.ndarray
    cov_shrunk: np.ndarray
    alive: np.ndarray
    btc_idx: int = 0
    data_sha256: str = 'synthetic_unit_test'


def _make_synthetic_bundle(
    T: int = 96,
    N: int = 8,
    seed: int = 1701,
    start: str = '2024-01-01 00:00:00',
) -> _SyntheticBundle1H:
    assert T <= 96 and N <= 8, 'CLOUD RULE V4: keep synthetic tests tiny (T <= 96, N <= 8)!'
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=T, freq='1h')
    symbols = [f'COIN{i}USDT' for i in range(N)]
    if N >= 1:
        symbols[0] = 'BTCUSDT'
    if N >= 2:
        symbols[1] = 'TRXUSDT'
    if N >= 3:
        symbols[2] = 'XRPUSDT'

    odd_names = ['p_mom6h', 'p_mom24h', 'p_rk_id168h', 'c_basis_z168h']
    even_names = ['e_vol6h', 'e_vol168h']
    X_odd = np.tanh(rng.normal(0.0, 0.7, size=(T, N, len(odd_names)))).astype(np.float32)
    X_even = np.tanh(rng.normal(0.0, 0.5, size=(T, N, len(even_names)))).astype(np.float32)
    ret1 = rng.normal(0.0, 0.008, size=(T, N)).astype(np.float32)
    funding = np.where((ts.hour.to_numpy() % 8 == 0)[:, None], rng.normal(0.0, 0.0003, size=(T, N)), 0.0).astype(np.float32)
    vol_ref = rng.uniform(0.004, 0.015, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.7, 1.5, size=(T, N))).astype(np.float32)

    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        A = rng.normal(0.0, 0.4, size=(N, N))
        C = A @ A.T / float(N)
        d = np.sqrt(np.maximum(np.diag(C), 1e-6))
        corr = C / (d[:, None] * d[None, :])
        corr = 0.65 * corr + 0.35 * np.eye(N)
        cov[t] = (corr * vol_ref[t, :, None] * vol_ref[t, None, :]).astype(np.float32)

    alive = np.ones((T, N), dtype=bool)
    return _SyntheticBundle1H(
        timestamps=ts,
        symbols=symbols,
        X_odd=X_odd,
        X_even=X_even,
        odd_names=odd_names,
        even_names=even_names,
        ret1=ret1,
        funding=funding,
        v6=v6,
        vol_ref=vol_ref,
        cov_shrunk=cov,
        alive=alive,
    )


def _flip_bundle(b: _SyntheticBundle1H) -> _SyntheticBundle1H:
    return _SyntheticBundle1H(
        timestamps=b.timestamps,
        symbols=list(b.symbols),
        X_odd=(-b.X_odd).astype(np.float32),
        X_even=b.X_even.copy(),
        odd_names=list(b.odd_names),
        even_names=list(b.even_names),
        ret1=(-b.ret1).astype(np.float32),
        funding=(-b.funding).astype(np.float32),
        v6=b.v6.copy(),
        vol_ref=b.vol_ref.copy(),
        cov_shrunk=b.cov_shrunk.copy(),
        alive=b.alive.copy(),
        btc_idx=b.btc_idx,
        data_sha256=b.data_sha256,
    )


def _permute_bundle(b: _SyntheticBundle1H, perm: np.ndarray) -> _SyntheticBundle1H:
    return _SyntheticBundle1H(
        timestamps=b.timestamps,
        symbols=[b.symbols[i] for i in perm],
        X_odd=b.X_odd[:, perm, :].copy(),
        X_even=b.X_even[:, perm, :].copy(),
        odd_names=list(b.odd_names),
        even_names=list(b.even_names),
        ret1=b.ret1[:, perm].copy(),
        funding=b.funding[:, perm].copy(),
        v6=b.v6[:, perm].copy(),
        vol_ref=b.vol_ref[:, perm].copy(),
        cov_shrunk=b.cov_shrunk[:, perm, :][:, :, perm].copy(),
        alive=b.alive[:, perm].copy(),
        btc_idx=int(np.where(perm == b.btc_idx)[0][0]),
        data_sha256=b.data_sha256,
    )


def _make_synthetic_weights(T: int, N: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w4 = rng.normal(0.0, 0.08, size=(T, N))
    w4 = w4 - np.mean(w4, axis=1, keepdims=True)
    w_ortho = rng.normal(0.0, 0.06, size=(T, N))
    w_ortho = w_ortho - np.mean(w_ortho, axis=1, keepdims=True)
    w1 = 0.74 * w4 + 0.67 * w_ortho
    return w4.astype(np.float32), w1.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Strict +3h Alignment & Zero-Lookahead Proof
# ---------------------------------------------------------------------------

def test_strict_plus3h_alignment_and_zero_lookahead() -> None:
    T4, N = 24, 6
    ts_4h = pd.date_range('2024-01-01 00:00:00', periods=T4, freq='4h')
    ts_1h = pd.date_range('2024-01-01 00:00:00', periods=4 * T4, freq='1h')
    w_4h = (np.arange(1, T4 + 1, dtype=np.float32)[:, None] * 0.01) * np.ones((1, N), dtype=np.float32)

    w_1h = align_4h_to_1h_strict_plus3h(w_4h, ts_4h, ts_1h)
    assert float(np.max(np.abs(w_1h[:3]))) == 0.0
    assert np.allclose(w_1h[3:7], 0.01, atol=0.0)
    assert np.allclose(w_1h[7:11], 0.02, atol=0.0)

    chk = verify_plus3h_alignment_zero_lookahead(w_4h, ts_4h, ts_1h, cut_4h_idx=10)
    assert chk['zero_lookahead_pass'] is True
    assert chk['pre_cut_max_abs_diff'] == 0.0
    assert chk['first_changed_1h_ts'] == chk['first_allowed_1h_ts']

    ts_4h_gap = ts_4h.delete([5, 6])
    w_4h_gap = np.delete(w_4h, [5, 6], axis=0)
    w_1h_gap = align_4h_to_1h_strict_plus3h(w_4h_gap, ts_4h_gap, ts_1h, max_age_hours=4)
    assert float(np.max(np.abs(w_1h_gap[23:31]))) == 0.0


# ---------------------------------------------------------------------------
# 2. Exact 0.00e+00 Prefix Causality Across All Modes, HP, JS-IR & Multi-Family
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('ortho_mode', ['cov_inst', 'cov_ewma', 'cov_hybrid', 'ret_ewma', 'dual_cov_ret'])
@pytest.mark.parametrize('alpha_mode', ['fixed_gated', 'james_stein_ir'])
def test_exact_zero_prefix_causality_all_modes(ortho_mode: str, alpha_mode: str) -> None:
    T, N = 96, 8
    T_cut = 52
    b_clean = _make_synthetic_bundle(T=T, N=N, seed=1702)
    w4_clean, w1_clean = _make_synthetic_weights(T, N, seed=1703)

    b_poison = _SyntheticBundle1H(
        timestamps=b_clean.timestamps,
        symbols=list(b_clean.symbols),
        X_odd=b_clean.X_odd.copy(),
        X_even=b_clean.X_even.copy(),
        odd_names=list(b_clean.odd_names),
        even_names=list(b_clean.even_names),
        ret1=b_clean.ret1.copy(),
        funding=b_clean.funding.copy(),
        v6=b_clean.v6.copy(),
        vol_ref=b_clean.vol_ref.copy(),
        cov_shrunk=b_clean.cov_shrunk.copy(),
        alive=b_clean.alive.copy(),
    )
    b_poison.X_odd[T_cut + 1 :] = -0.99
    b_poison.ret1[T_cut + 1 :] = 0.22
    b_poison.funding[T_cut + 1 :] = -0.01
    b_poison.v6[T_cut + 1 :] *= 8.0
    b_poison.vol_ref[T_cut + 1 :] *= 0.25
    b_poison.cov_shrunk[T_cut + 1 :] *= 15.0
    b_poison.alive[T_cut + 1 :, 0] = False

    w4_poison = w4_clean.copy()
    w1_poison = w1_clean.copy()
    w4_poison[T_cut + 1 :] = 0.17
    w1_poison[T_cut + 1 :] = -0.17

    cfg = MTFOrthogonalFusionConfig(
        ortho_mode=ortho_mode,
        alpha_mode=alpha_mode,
        hp_strength=0.55,
        hp_halflife_bars=24.0,
        ir_min_active_bars=12,
        resid_ntb_rho=0.15,
    )
    r_clean = fuse_mtf_orthogonal(b_clean, w4_clean, w1_clean, cfg=cfg)
    r_poison = fuse_mtf_orthogonal(b_poison, w4_poison, w1_poison, cfg=cfg)

    diff = float(np.max(np.abs(r_clean.weights_1h[: T_cut + 1] - r_poison.weights_1h[: T_cut + 1])))
    assert diff == 0.0, f'Causality leak in ({ortho_mode}, {alpha_mode}): max_abs_diff={diff}'


def test_exact_zero_prefix_causality_multi_family_hp_jsir() -> None:
    T, N, T_cut = 84, 6, 44
    b_clean = _make_synthetic_bundle(T=T, N=N, seed=1704)
    w4, w1a = _make_synthetic_weights(T, N, seed=1705)
    _, w1b = _make_synthetic_weights(T, N, seed=1706)

    b_poison = _make_synthetic_bundle(T=T, N=N, seed=1704)
    b_poison.ret1[T_cut + 1 :] = -0.20
    b_poison.X_odd[T_cut + 1 :] = 0.99
    w1a_p, w1b_p = w1a.copy(), w1b.copy()
    w1a_p[T_cut + 1 :] = 0.15
    w1b_p[T_cut + 1 :] = -0.15

    cfg = MTFOrthogonalFusionConfig(
        ortho_mode='cov_hybrid', alpha_mode='james_stein_ir', hp_strength=0.55, hp_halflife_bars=24.0, ir_min_active_bars=10
    )
    rc = fuse_mtf_multi_family_orthogonal(b_clean, w4, {'fam_a': w1a, 'fam_b': w1b}, cfg=cfg)
    rp = fuse_mtf_multi_family_orthogonal(b_poison, w4, {'fam_a': w1a_p, 'fam_b': w1b_p}, cfg=cfg)
    assert float(np.max(np.abs(rc.weights_1h[: T_cut + 1] - rp.weights_1h[: T_cut + 1]))) == 0.0


# ---------------------------------------------------------------------------
# 3. Exact 0.00e+00 FP32 Sign-Odd & Coin-Permutation Equivariance (Incl. HP + JS-IR)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('ortho_mode', ['cov_inst', 'cov_hybrid', 'dual_cov_ret'])
@pytest.mark.parametrize('alpha_mode', ['fixed_gated', 'james_stein_ir'])
@pytest.mark.parametrize('exact_zero_net', [False, True])
def test_exact_sign_odd_and_coin_permutation_equivariance(
    ortho_mode: str, alpha_mode: str, exact_zero_net: bool
) -> None:
    T, N = 80, 8
    b = _make_synthetic_bundle(T=T, N=N, seed=1707)
    b.alive[10:20, 3] = False
    w4, w1 = _make_synthetic_weights(T, N, seed=1708)

    cfg = MTFOrthogonalFusionConfig(
        ortho_mode=ortho_mode,
        alpha_mode=alpha_mode,
        hp_strength=0.55,
        hp_halflife_bars=24.0,
        ir_min_active_bars=12,
        resid_ntb_rho=0.16,
        zero_center_resid=True,
        exact_zero_net=exact_zero_net,
    )
    r_base = fuse_mtf_orthogonal(b, w4, w1, cfg=cfg)

    b_flip = _flip_bundle(b)
    r_flip = fuse_mtf_orthogonal(b_flip, -w4, -w1, cfg=cfg)
    sign_err = float(np.max(np.abs(r_base.weights_1h + r_flip.weights_1h)))
    assert sign_err == 0.0, f'Sign-odd violation ({ortho_mode}, {alpha_mode}, zc={exact_zero_net}): {sign_err}'
    assert float(np.max(np.abs(r_base.beta_t - r_flip.beta_t))) == 0.0
    assert float(np.max(np.abs(r_base.alpha_t - r_flip.alpha_t))) == 0.0

    perm = np.array([5, 2, 7, 0, 4, 1, 6, 3], dtype=np.int64)
    b_perm = _permute_bundle(b, perm)
    r_perm = fuse_mtf_orthogonal(b_perm, w4[:, perm], w1[:, perm], cfg=cfg)
    perm_err = float(np.max(np.abs(r_base.weights_1h[:, perm] - r_perm.weights_1h)))
    assert perm_err == 0.0, f'Coin-permutation violation ({ortho_mode}, {alpha_mode}): {perm_err}'


def test_multi_family_sign_perm_and_key_order_exact_invariance() -> None:
    T, N = 72, 6
    b = _make_synthetic_bundle(T=T, N=N, seed=1709)
    w4, w1a = _make_synthetic_weights(T, N, seed=1710)
    _, w1b = _make_synthetic_weights(T, N, seed=1711)
    _, w1c = _make_synthetic_weights(T, N, seed=1712)
    cfg = MTFOrthogonalFusionConfig(
        ortho_mode='cov_hybrid', alpha_mode='james_stein_ir', hp_strength=0.55, hp_halflife_bars=24.0, ir_min_active_bars=10
    )

    r1 = fuse_mtf_multi_family_orthogonal(b, w4, {'z_fam': w1a, 'a_fam': w1b, 'm_fam': w1c}, cfg=cfg)
    r2 = fuse_mtf_multi_family_orthogonal(b, w4, {'a_fam': w1b, 'm_fam': w1c, 'z_fam': w1a}, cfg=cfg)
    assert float(np.max(np.abs(r1.weights_1h - r2.weights_1h))) == 0.0

    r_flip = fuse_mtf_multi_family_orthogonal(
        _flip_bundle(b), -w4, {'z_fam': -w1a, 'a_fam': -w1b, 'm_fam': -w1c}, cfg=cfg
    )
    assert float(np.max(np.abs(r1.weights_1h + r_flip.weights_1h))) == 0.0

    perm = np.array([4, 1, 5, 0, 3, 2], dtype=np.int64)
    r_perm = fuse_mtf_multi_family_orthogonal(
        _permute_bundle(b, perm),
        w4[:, perm],
        {'z_fam': w1a[:, perm], 'a_fam': w1b[:, perm], 'm_fam': w1c[:, perm]},
        cfg=cfg,
    )
    assert float(np.max(np.abs(r1.weights_1h[:, perm] - r_perm.weights_1h))) == 0.0


# ---------------------------------------------------------------------------
# 4. Exact Gram-Schmidt Orthogonality (Incl. Post-HP), Clone Immunity & Cone Hedge
# ---------------------------------------------------------------------------

def test_exact_gram_schmidt_orthogonality_clone_immunity_and_cone_hedge() -> None:
    T, N = 64, 6
    b = _make_synthetic_bundle(T=T, N=N, seed=1713)
    w4, w1 = _make_synthetic_weights(T, N, seed=1714)

    # A. Exact instantaneous risk-metric orthogonality BEFORE & AFTER High-Pass Filter (< 1e-12)!
    M = 0.5 * (b.cov_shrunk.astype(np.float64) + np.swapaxes(b.cov_shrunk.astype(np.float64), 1, 2))
    M += np.eye(N)[None, :, :] * 1e-10
    for hp_s in (0.0, 0.60):
        cfg_exact = MTFOrthogonalFusionConfig(
            ortho_mode='cov_inst', metric_mode='cov', nonneg_beta=False,
            beta_ridge=0.0, beta_max=10.0, hp_strength=hp_s, hp_halflife_bars=16.0, hp_reorthogonalize=True,
        )
        ortho = orthogonalize_1h_against_4h(b, w4, w1, cfg=cfg_exact)
        inner = np.einsum('ti,tij,tj->t', w4.astype(np.float64), M, ortho['w_resid_raw'])
        assert float(np.max(np.abs(inner))) < 1e-12, f'GS orthogonality violated (hp={hp_s}): {np.max(np.abs(inner))}'

    # B. Exact collinear clone immunity: w1 = 1.35 * w4 => fused == C0(w4) with ZERO anchor shrinkage!
    w1_clone = (1.35 * w4).astype(np.float32)
    cfg_cone = MTFOrthogonalFusionConfig(ortho_mode='cov_hybrid', nonneg_beta=True, beta_ridge=0.0, hp_strength=0.55)
    r_clone = fuse_mtf_orthogonal(b, w4, w1_clone, cfg=cfg_cone)
    assert float(np.max(np.abs(r_clone.w_resid_scaled))) < 1e-6
    w4_c0 = np.stack([project_c0_strict_np(w4[t], b.alive[t]) for t in range(T)], axis=0).astype(np.float32)
    assert float(np.max(np.abs(r_clone.weights_1h - w4_c0))) < 1e-6

    # C. Anti-correlated counter-hedge preservation: w1 = -0.5 * w4
    w1_hedge = (-0.5 * w4).astype(np.float32)
    ortho_cone = orthogonalize_1h_against_4h(
        b, w4, w1_hedge, cfg=MTFOrthogonalFusionConfig(ortho_mode='cov_inst', nonneg_beta=True, beta_ridge=0.0)
    )
    ortho_lin = orthogonalize_1h_against_4h(
        b, w4, w1_hedge, cfg=MTFOrthogonalFusionConfig(ortho_mode='cov_inst', nonneg_beta=False, beta_ridge=0.0)
    )
    assert float(np.max(np.abs(ortho_lin['w_resid_raw']))) < 1e-12
    assert float(np.max(np.abs(ortho_cone['w_resid_raw'] - w1_hedge))) < 1e-6


# ---------------------------------------------------------------------------
# 5. Round 2 Breakthrough Stress Regimes (HP Drift Cure, JS-IR, Multi-Family, 26JulAug)
# ---------------------------------------------------------------------------

def test_round2_highpass_innovation_cures_frozen_drift_trap() -> None:
    T, N = 96, 8
    b = _make_synthetic_bundle(T=T, N=N, seed=1730)
    b.cov_shrunk[:] = np.eye(N, dtype=np.float32)[None, :, :] * (0.008 ** 2)
    b.vol_ref[:] = 0.008
    b.v6[:] = 0.008
    b.funding[:] = 0.0
    b.X_odd[:] = 0.0

    # Three mutually orthogonal basis vectors on N=8: u4 (anchor), u_drift (frozen losing bias), u_fast (agile alpha)
    u4 = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64) * 0.05
    u_drift = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64) * 0.05
    u_fast = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64) * 0.05
    assert abs(np.dot(u4, u_drift)) < 1e-12 and abs(np.dot(u4, u_fast)) < 1e-12 and abs(np.dot(u_drift, u_fast)) < 1e-12

    # Fast oscillating orthogonal alpha (+1/-1 every 4h) + static losing frozen drift!
    phase = np.where((np.arange(T) // 4) % 2 == 0, 1.0, -1.0)
    w4 = np.tile(u4, (T, 1)).astype(np.float32)
    w1 = (0.74 * w4 + np.tile(u_drift, (T, 1)) + 0.55 * phase[:, None] * u_fast[None, :]).astype(np.float32)

    rng = np.random.default_rng(1731)
    r_4 = rng.normal(0.0020, 0.004, size=(T, 1))
    r_drift = rng.normal(-0.0035, 0.004, size=(T, 1))  # Frozen slow-carry direction bleeds!
    r_fast = rng.normal(0.0040, 0.004, size=(T, 1)) * phase[:, None]  # Agile 1h innovation earns strong alpha!
    # Shift by 1 bar so w[t-1] earns ret1[t]
    ret = np.zeros((T, N), dtype=np.float64)
    ret[1:] = (
        r_4[:-1] * (u4[None, :] / np.linalg.norm(u4))
        + r_drift[:-1] * (u_drift[None, :] / np.linalg.norm(u_drift))
        + r_fast[:-1] * (u_fast[None, :] / np.linalg.norm(u_fast))
    )
    b.ret1[:] = ret.astype(np.float32)

    # Verify raw high-pass strips static u_drift while preserving fast oscillating u_fast
    w_hp = apply_causal_highpass_innovation_filter(w1 - 0.74 * w4, b.alive, hp_strength=0.90, hp_halflife_bars=8.0)
    drift_energy_raw = float(np.mean((np.dot(w1 - 0.74 * w4, u_drift) / np.dot(u_drift, u_drift)) ** 2))
    drift_energy_hp = float(np.mean((np.dot(w_hp, u_drift) / np.dot(u_drift, u_drift)) ** 2))
    assert drift_energy_hp < 0.15 * drift_energy_raw

    cfg_no_hp = MTFOrthogonalFusionConfig(ortho_mode='cov_inst', hp_strength=0.0, alpha_base=0.35, use_perf_gate=False)
    cfg_hp = MTFOrthogonalFusionConfig(
        ortho_mode='cov_inst', hp_strength=0.90, hp_halflife_bars=8.0, alpha_base=0.35, use_perf_gate=False
    )
    ev_no_hp = eval_mtf_utc4h_compounded(b, fuse_mtf_orthogonal(b, w4, w1, cfg=cfg_no_hp).weights_1h, start=None, end=None)
    ev_hp = eval_mtf_utc4h_compounded(b, fuse_mtf_orthogonal(b, w4, w1, cfg=cfg_hp).weights_1h, start=None, end=None)
    assert ev_hp['sr_4h_1x'] > ev_no_hp['sr_4h_1x'] + 1.0, (
        f'High-pass innovation filter should cure static drift bleed: hp={ev_hp["sr_4h_1x"]} vs no_hp={ev_no_hp["sr_4h_1x"]}'
    )


def test_round2_james_stein_ir_allocator_and_multifamily_squeeze_routing() -> None:
    T, N = 96, 8
    b = _make_synthetic_bundle(T=T, N=N, seed=1732)
    b.cov_shrunk[:] = np.eye(N, dtype=np.float32)[None, :, :] * (0.008 ** 2)
    b.vol_ref[:] = 0.008
    b.v6[:] = 0.012
    b.funding[:] = 0.0

    u4 = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64) * 0.05
    u_bad = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64) * 0.05  # Fam2 trapped squeeze
    u_good = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64) * 0.05  # Fam4 agile alpha

    w4 = np.tile(u4, (T, 1)).astype(np.float32)
    w_fam2 = (0.70 * w4 + np.tile(u_bad, (T, 1))).astype(np.float32)
    w_fam4 = (0.37 * w4 + np.tile(u_good, (T, 1))).astype(np.float32)

    rng = np.random.default_rng(1733)
    ret = np.zeros((T, N), dtype=np.float64)
    ret[1:] = (
        rng.normal(0.0022, 0.005, size=(T - 1, 1)) * (u4[None, :] / np.linalg.norm(u4))
        + rng.normal(-0.0065, 0.005, size=(T - 1, 1)) * (u_bad[None, :] / np.linalg.norm(u_bad))
        + rng.normal(0.0045, 0.005, size=(T - 1, 1)) * (u_good[None, :] / np.linalg.norm(u_good))
    )
    b.ret1[:] = ret.astype(np.float32)

    # Adverse 168h idio-momentum opposes Fam2 (+u_bad) while aligning with Fam4 (+u_good)
    rk_idx = b.odd_names.index('p_rk_id168h')
    b.X_odd[:, :, rk_idx] = np.tile((-0.75 * np.sign(u_bad) + 0.25 * np.sign(u_good)).astype(np.float32), (T, 1))

    # A. James-Stein IR allocator should give higher alpha to Fam4 (positive IR) than Fam2 (negative IR)
    cfg_js = MTFOrthogonalFusionConfig(
        ortho_mode='cov_inst', alpha_mode='james_stein_ir', js_prior_bars_4h=8.0, js_halflife_bars_4h=6.0,
        id168_strength=0.0, sq_strength=0.0, vol_strength=0.0, z1_strength=0.0,  # Isolate pure JS-IR response!
    )
    r_js_bad = fuse_mtf_orthogonal(b, w4, w_fam2, cfg=cfg_js)
    r_js_good = fuse_mtf_orthogonal(b, w4, w_fam4, cfg=cfg_js)
    assert float(np.mean(r_js_good.alpha_t[48:])) > float(np.mean(r_js_bad.alpha_t[48:])) + 0.15

    # B. Multi-Family Orthogonal Fusion silences trapped Fam2 while keeping Fam4 open -> beats Naive 50/50 & 4h-only!
    cfg_mf = MTFOrthogonalFusionConfig(
        ortho_mode='cov_hybrid', alpha_mode='james_stein_ir', js_prior_bars_4h=10.0,
        id168_strength=0.90, ir_min_active_bars=12, alpha_max=0.45,
    )
    res_mf = fuse_mtf_multi_family_orthogonal(b, w4, {'Fam2_SlowTrap': w_fam2, 'Fam4_PurePrice': w_fam4}, cfg=cfg_mf)
    g_fam2 = res_mf.diagnostics['families']['Fam2_SlowTrap']['gate_mean']
    g_fam4 = res_mf.diagnostics['families']['Fam4_PurePrice']['gate_mean']
    assert g_fam4 > g_fam2 + 0.45, f'Multi-family gate failed to separate Fam4 ({g_fam4}) vs Fam2 ({g_fam2})'

    w_naive50 = (0.5 * w4 + 0.25 * w_fam2 + 0.25 * w_fam4).astype(np.float32)
    ev_4h = eval_mtf_utc4h_compounded(b, w4, start=None, end=None)
    ev_naive = eval_mtf_utc4h_compounded(b, w_naive50, start=None, end=None)
    ev_mf = eval_mtf_utc4h_compounded(b, res_mf.weights_1h, start=None, end=None)
    assert ev_mf['sr_4h_1x'] > ev_naive['sr_4h_1x'] + 2.0
    assert ev_mf['sr_4h_1x'] > ev_4h['sr_4h_1x']


def test_round3_symmetric_family_decorrelation_clone_immunity_and_off4h_ntb() -> None:
    T, N = 72, 8
    b = _make_synthetic_bundle(T=T, N=N, seed=1740)
    b.cov_shrunk[:] = np.eye(N, dtype=np.float32)[None, :, :] * (0.008 ** 2)
    b.X_odd[:] = 0.0

    u4 = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64) * 0.05
    u_twin = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64) * 0.05
    u_uniq = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64) * 0.05
    w4 = np.tile(u4, (T, 1)).astype(np.float32)
    w_twin = (0.4 * w4 + np.tile(u_twin, (T, 1))).astype(np.float32)
    w_uniq = (0.2 * w4 + np.tile(u_uniq, (T, 1))).astype(np.float32)

    # A. Symmetric inverse-overlap decorrelation splits redundant clones (2 clones => 0.50 each, unique => 1.00!)
    M = np.broadcast_to(np.eye(N, dtype=np.float64), (T, N, N)).copy()
    gates = [np.ones(T, dtype=np.float64)] * 3
    resids = [np.tile(u_twin, (T, 1)), np.tile(u_twin, (T, 1)), np.tile(u_uniq, (T, 1))]
    d_w, _ = compute_symmetric_family_decorr_weights(resids, gates, M, halflife_bars=12.0)
    assert abs(float(d_w[0, -1]) - 0.5) < 1e-6
    assert abs(float(d_w[1, -1]) - 0.5) < 1e-6
    assert abs(float(d_w[2, -1]) - 1.0) < 1e-6

    # Key-order invariance with decorrelation ON
    cfg_dec = MTFOrthogonalFusionConfig(
        ortho_mode='cov_inst', multi_family_decorrelate=True, use_perf_gate=False, resid_ntb_rho=0.18
    )
    r_abc = fuse_mtf_multi_family_orthogonal(b, w4, {'c_uniq': w_uniq, 'a_t1': w_twin, 'b_t2': w_twin}, cfg=cfg_dec)
    r_cba = fuse_mtf_multi_family_orthogonal(b, w4, {'b_t2': w_twin, 'c_uniq': w_uniq, 'a_t1': w_twin}, cfg=cfg_dec)
    assert float(np.max(np.abs(r_abc.weights_1h - r_cba.weights_1h))) == 0.0
    assert r_abc.diagnostics['families']['c_uniq']['decorr_weight_mean'] > (
        r_abc.diagnostics['families']['a_t1']['decorr_weight_mean'] + 0.35
    )

    # B. Vol-weighted off-4h piggyback SCAD NTB cuts hourly residual churn vs NTB=0
    rng = np.random.default_rng(1741)
    jitter = rng.normal(0.0, 0.012, size=(T, N))
    w1_noisy = (0.5 * w4 + np.tile(u_uniq, (T, 1)) + jitter).astype(np.float32)
    r_no_ntb = fuse_mtf_orthogonal(
        b, w4, w1_noisy, cfg=MTFOrthogonalFusionConfig(ortho_mode='cov_inst', resid_ntb_rho=0.0, use_perf_gate=False)
    )
    r_ntb = fuse_mtf_orthogonal(
        b, w4, w1_noisy,
        cfg=MTFOrthogonalFusionConfig(
            ortho_mode='cov_inst', resid_ntb_rho=0.22, resid_ntb_vol_pow=0.60, resid_ntb_off4h_mult=1.50, use_perf_gate=False
        ),
    )
    to_no_ntb = float(np.sum(np.abs(np.diff(r_no_ntb.weights_1h, axis=0))))
    to_ntb = float(np.sum(np.abs(np.diff(r_ntb.weights_1h, axis=0))))
    assert to_ntb < 0.70 * to_no_ntb, f'Expected vol-weighted off-4h NTB to cut churn: {to_ntb:.4f} vs {to_no_ntb:.4f}'


# ---------------------------------------------------------------------------
# 6. Hard C0 Compliance, Pre-OOS Zero Guard & Extreme Edge-Case Fuzzing
# ---------------------------------------------------------------------------

def test_hard_c0_compliance_pre_oos_zero_and_extreme_edge_cases() -> None:
    T, N = 96, 8
    b = _make_synthetic_bundle(T=T, N=N, seed=1719, start='2023-12-30 00:00:00')
    b.alive[:, 7] = False        # Permanently dead coin
    b.alive[52, :] = False       # Entire bar dead (exchange outage!)
    b.alive[55, 1:] = False      # Single alive coin bar!

    rng = np.random.default_rng(1720)
    w4 = rng.uniform(0.05, 0.45, size=(T, N)).astype(np.float32)
    w1 = rng.uniform(-0.35, 0.50, size=(T, N)).astype(np.float32)
    w4[:48] = 0.0                # Pre-OOS flat anchor while w1 has non-zero warmup weights
    w1[60, 0] = np.nan           # Adversarial NaN/Inf injection
    w4[61, 1] = np.inf

    for exact_zc, max_net in [(False, 0.05), (True, 0.0)]:
        cfg = MTFOrthogonalFusionConfig(
            exact_zero_net=exact_zc, max_net=0.05, require_anchor_active=True,
            hp_strength=0.55, alpha_mode='james_stein_ir',
        )
        res = fuse_mtf_orthogonal(b, w4, w1, cfg=cfg)
        assert np.isfinite(res.weights_1h).all()
        assert float(np.max(np.abs(res.weights_1h[52]))) == 0.0  # All-dead bar strictly 0
        ev = eval_mtf_utc4h_compounded(
            b, res.weights_1h, start='2024-01-01', end='2024-01-03', max_net=max_net
        )
        aud = ev['hard_c0_audit']
        assert aud['c0_pass'] is True, f'C0 failed (exact_zc={exact_zc}): {aud}'
        assert aud['max_coin_abs'] <= 0.18 + 1e-6
        assert aud['max_gross'] <= 2.0 + 1e-6
        assert aud['max_abs_net'] <= (1e-5 if exact_zc else 0.05 + 1e-6)
        assert aud['dead_coin_max_abs_w'] == 0.0
        assert aud['pre_oos_max_abs_w'] == 0.0


# ---------------------------------------------------------------------------
# 7. UTC 4h-Compounded Sharpe Parity, Newey-West HAC & 1h VR Inflation Detection
# ---------------------------------------------------------------------------

def test_utc4h_compounding_parity_nw_hac_and_vr_inflation() -> None:
    T = 96
    ts = pd.date_range('2024-01-01 00:00:00', periods=T, freq='1h')
    rng = np.random.default_rng(1721)
    r1 = rng.normal(0.0005, 0.005, size=T)

    r4_fast, ts4_fast = compound_1h_to_utc4h(r1, ts)
    r4_pd = pd.Series(r1, index=ts).resample('4h').apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    assert np.max(np.abs(r4_fast - r4_pd.to_numpy(np.float64))) < 1e-14
    assert list(ts4_fast) == list(r4_pd.index)

    r4_sub, _ = compound_1h_to_utc4h(r1[2:-1], ts[2:-1])
    r4_sub_pd = pd.Series(r1[2:-1], index=ts[2:-1]).resample('4h').apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    assert np.max(np.abs(r4_sub - r4_sub_pd.to_numpy(np.float64))) < 1e-14

    b = _make_synthetic_bundle(T=T, N=4, seed=1722)
    b.funding[:] = 0.0
    block_r = rng.normal(0.001, 0.004, size=(T // 4,))
    b.ret1[:] = 0.0
    b.ret1[:, 0] = np.repeat(block_r, 4).astype(np.float32)
    w_long0 = np.zeros((T, 4), dtype=np.float32)
    w_long0[:, 0] = 0.15
    w_long0[:, 1] = -0.15

    ev = eval_mtf_utc4h_compounded(b, w_long0, start=None, end=None, fee_rate=0.0, impact_coef_1h=0.0)
    assert ev['vr_4h'] > 2.5
    assert ev['sr_1h_1x_diag'] > ev['sr_4h_1x'] * 1.5
    assert 'nw_sharpe_4h' in ev and 'nw_tstat_4h' in ev and 'nw_lrv_ratio_4h' in ev

    r4_a = rng.normal(0.001, 0.01, size=48)
    r4_b = r4_a + rng.normal(0.002, 0.003, size=48)
    boot = paired_block_bootstrap_4h_delta_sr(r4_a, r4_b, block_bars_4h=6, n_boot=200)
    assert boot['delta_sr_mean'] > 0.0
    cscv = compute_cscv_pbo_4h(np.stack([r4_a, r4_b, 0.5 * (r4_a + r4_b)], axis=0), n_slices=6)
    assert cscv['n_splits'] == 20


# ---------------------------------------------------------------------------
# 8. Colab Spec Schema, Presets & Opt-16 Firewall Self-Audit
# ---------------------------------------------------------------------------

def test_colab_bench_spec_schema_presets_and_opt16_firewall() -> None:
    spec_path = OPT17_DIR / 'colab_bench_spec.json'
    assert spec_path.is_file(), f'Missing {spec_path}'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))

    assert spec['cloud_rule_v4_compliant'] is True
    assert spec['compute_tier'] == 'colab_cpu'
    assert spec['data_scope_strict']['max_date_inclusive'] == MAX_ALLOWED_EVAL_DATE
    assert pd.Timestamp(spec['data_scope_strict']['eval_end']) <= pd.Timestamp(MAX_ALLOWED_EVAL_DATE)
    assert Path(spec['data_scope_strict']['bundle_1h']).name in ALLOWED_FROZEN_BUNDLE_NAMES
    assert Path(spec['data_scope_strict']['bundle_4h']).name in ALLOWED_FROZEN_BUNDLE_NAMES

    presets = get_named_fusion_presets()
    assert len(spec['benchmarks']) >= 5
    for suite in spec['benchmarks']:
        assert 'id' in suite and 'anchor_4h_npz' in suite and 'variants' in suite
        assert ('sleeve_1h_npz' in suite) ^ ('families_1h_npz' in suite)
        for var in suite['variants']:
            p_name = var['preset']
            assert p_name in presets, f'Unknown preset {p_name!r} in suite {suite["id"]}'
            base_d = presets[p_name].__dict__.copy()
            base_d.update(var.get('overrides', {}))
            cfg = MTFOrthogonalFusionConfig(**base_d)
            assert cfg.max_net <= 0.05
            assert cfg.max_coin <= 0.18
            assert cfg.max_gross <= 2.0

    # Verify compatibility directly against Opt-16's firewall & CLI extractor if present
    opt16_mod_path = OPT17_DIR.parent / 'agent16_colab_cpu_bench_runner' / 'remote_optlab_suite.py'
    if opt16_mod_path.is_file():
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
            _extract_cpu_cli_commands,
            _extract_spec_symbol_refs,
            _resolve_dotted_ref,
            audit_spec_data_firewall,
        )
        fw = audit_spec_data_firewall(spec, 'agent17_multi_timeframe_fusion/colab_bench_spec.json')
        assert fw['ok'] is True, f'Opt-16 firewall failed: {fw["issues"]}'
        cmds = _extract_cpu_cli_commands(spec, cuda_available=False)
        assert len(cmds) == 1 and cmds[0][0] == 'cli_entrypoint'
        refs = _extract_spec_symbol_refs(spec)
        assert len(refs) >= 1
        for ref in refs:
            ok, detail = _resolve_dotted_ref('agent17_multi_timeframe_fusion', ref)
            assert ok is True, f'Opt-16 symbol check failed for {ref}: {detail}'


def test_run_colab_benchmark_spec_end_to_end_synthetic_dryrun(tmp_path: Path) -> None:
    """End-to-end verification of `run_colab_benchmark_spec` + atomic JSON/.sha256 on tiny synthetic tensors."""
    import hashlib

    T1, T4, N = 64, 16, 6
    b1 = _make_synthetic_bundle(T=T1, N=N, seed=1750, start='2024-01-01 00:00:00')
    ts4 = pd.date_range('2024-01-01 00:00:00', periods=T4, freq='4h')

    @dataclass
    class _Fake4H:
        timestamps: pd.DatetimeIndex
        data_sha256: str = 'synthetic_4h_sha'

    # Stage tiny synthetic weights under allowlisted paths inside tmp_path
    h1_dir = tmp_path / 'checkpoints' / 'rl_crypto_next' / 'hourly_1h_v2'
    v16_dir = tmp_path / 'checkpoints' / 'rl_crypto_next' / 'v16'
    h1_dir.mkdir(parents=True, exist_ok=True)
    v16_dir.mkdir(parents=True, exist_ok=True)

    w4_1h, w1_a = _make_synthetic_weights(T1, N, seed=1751)
    _, w1_b = _make_synthetic_weights(T1, N, seed=1752)
    w4_native = w4_1h[:T4].copy()

    np.savez(h1_dir / 'anchor_1h.npz', weights_1h=w4_1h)
    np.savez(h1_dir / 'sleeve_1h.npz', weights_1h=w1_a)
    np.savez(h1_dir / 'fam1.npz', val_gated_weights=w1_a)
    np.savez(h1_dir / 'fam2.npz', val_gated_weights=w1_b)
    np.savez(v16_dir / 'native_4h.npz', weights_4h=w4_native)

    spec_obj = {
        'spec_version': 'synthetic_e2e_test',
        'owner': 'Opt-17',
        'data_scope_strict': {
            'eval_start': '2024-01-01',
            'eval_end': '2024-01-04',
            'bundle_1h': 'checkpoints/rl_crypto_next/hourly_1h/u16_binance_1h_bundle.npz',
            'bundle_4h': 'checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz',
        },
        'benchmarks': [
            {
                'id': 'S1_2Sleeve',
                'description': 'Synthetic 2-sleeve test',
                'anchor_4h_npz': 'checkpoints/rl_crypto_next/hourly_1h_v2/anchor_1h.npz',
                'sleeve_1h_npz': 'checkpoints/rl_crypto_next/hourly_1h_v2/sleeve_1h.npz',
                'variants': [
                    {'name': 'V_CovHybrid', 'preset': 'OrthoGS_CovHybrid_Cone_SqGate_A030'},
                    {'name': 'V_HP_JSIR', 'preset': 'OrthoGS_HP240_JamesSteinIR_Cone_SqGate'},
                ],
            },
            {
                'id': 'S2_MultiFam_Native4h',
                'description': 'Synthetic native-4h +3h multi-family test',
                'anchor_4h_npz': 'checkpoints/rl_crypto_next/v16/native_4h.npz',
                'families_1h_npz': {
                    'Fam1': 'checkpoints/rl_crypto_next/hourly_1h_v2/fam1.npz',
                    'Fam2': 'checkpoints/rl_crypto_next/hourly_1h_v2/fam2.npz',
                },
                'family_key': 'val_gated_weights',
                'variants': [
                    {'name': 'MF_Decorr', 'preset': 'OrthoGS_CovHybrid_Cone_SqGate_A030'},
                    {'name': 'MF_NoDecorr', 'preset': 'OrthoGS_CovHybrid_Cone_SqGate_A030', 'overrides': {'multi_family_decorrelate': False}},
                ],
            },
            {
                'id': 'S3_Optional_Missing',
                'optional': True,
                'description': 'Graceful skip test',
                'anchor_4h_npz': 'checkpoints/rl_crypto_next/v16/does_not_exist.npz',
                'sleeve_1h_npz': 'checkpoints/rl_crypto_next/hourly_1h_v2/sleeve_1h.npz',
                'variants': [{'name': 'Skip', 'preset': 'OrthoGS_CovHybrid_Cone_SqGate_A030'}],
            },
        ],
    }
    spec_file = tmp_path / 'spec.json'
    out_file = tmp_path / 'colab_bench_results.json'
    spec_file.write_text(json.dumps(spec_obj), encoding='utf-8')

    rep = run_colab_benchmark_spec(
        spec_file,
        repo_root=tmp_path,
        output_path=out_file,
        _load_1h_fn=lambda _p: b1,
        _load_4h_fn=lambda _p: _Fake4H(timestamps=ts4),
    )
    assert out_file.is_file()
    sha_file = Path(str(out_file) + '.sha256')
    assert sha_file.is_file()
    expected_sha = sha_file.read_text(encoding='utf-8').strip().split()[0]
    assert hashlib.sha256(out_file.read_bytes()).hexdigest() == expected_sha

    assert rep['suites']['S1_2Sleeve']['status'] == 'completed'
    assert rep['suites']['S2_MultiFam_Native4h']['status'] == 'completed'
    assert rep['suites']['S2_MultiFam_Native4h']['alignment_audit']['zero_lookahead_pass'] is True
    assert rep['suites']['S3_Optional_Missing']['status'] == 'skipped_missing_artifact'

    for sid in ('S1_2Sleeve', 'S2_MultiFam_Native4h'):
        for vrec in rep['suites'][sid]['variants'].values():
            m = vrec['metrics']
            assert m['hard_c0_audit']['c0_pass'] is True
            assert 'sr_4h_1x' in m and 'nw_sharpe_4h' in m and 'vr_4h' in m
            assert 'boot_vs_anchor_4h_1x' in vrec and 'latency_stress' in vrec
