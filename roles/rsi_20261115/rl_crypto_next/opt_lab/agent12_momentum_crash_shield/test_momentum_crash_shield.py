"""Fast synthetic unit & invariant tests for Opt-12 Momentum-Crash & Factor-Rotation Shield (Round 2).

CLOUD RULE V4 STRICT COMPLIANCE:
  - Uses ONLY tiny synthetic tensors (`T <= 64, N <= 8`, actual compute < 1s on Mac).
  - ZERO historical bundle loading, ZERO heavy backtests, ZERO blind-data references.

Verifies:
  1. Exact `0.00e+00` FP32 sign-odd equivariance (`W(-X) + W(X) == 0.0`) & `0.00e+00` sign-even hazard.
  2. Exact `0.00e+00` prefix causality (`< t0` unchanged when corrupting `>= t0`) + extra lag check.
  3. Coin-permutation equivariance (`< 1e-6`) & exact `0.00e+00` pillar-key-order invariance.
  4. Strict scale-down-only bounds (`<= 1.0`, ZERO pro-cyclical leverage; L1 & L2 non-expansion).
  5. Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`, `dead == 0`, `pre_oos == 0`).
  6. Synthetic Momentum-Crash & Crowding-Unwind regime rotation & drawdown protection.
  7. Edge cases (`btc_idx=-1`, `N=4`, all-dead bar, NaN/Inf) & NumPy-vs-PyTorch 2D Gram-Schmidt parity.
  8. Chunked exact joint-alive Comomentum invariance across chunk boundaries & asynchronous listings.
  9. 2D Gram-Schmidt selective shielding (Momentum crash protects Carry; Squeeze shields Carry too).
 10. Opt-11 V18 auto-discovery hook (`apply_momentum_crash_shield_causal`) & attribution summary.
 11. Differentiable PyTorch backward-pass exact `0.00e+00` FP32 gradient sign symmetry.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent12_momentum_crash_shield.momentum_crash_shield import (
    CH_EVEN_DISP_F42,
    CH_EVEN_DISP_M42,
    CH_EVEN_MKT_TURB,
    CH_EVEN_OI_D42,
    CH_ODD_F42,
    CH_ODD_IDIO42,
    CH_ODD_LS_TOP,
    CH_ODD_MOM6,
    CH_ODD_MOM18,
    CH_ODD_MOM42,
    CH_ODD_MOM126,
    CH_ODD_PREM_E42,
    DEFAULT_BENCH_PRESETS,
    MomentumCrashShieldConfig,
    MomentumCrashShieldTorch,
    apply_crash_shield,
    apply_momentum_crash_pillar_rotation,
    apply_momentum_crash_shield_causal,
    apply_momentum_crash_shield_single,
    compute_momentum_crash_hazard_panel,
    project_c0_heavy_side_shield_np,
    summarize_shield_attribution,
)


def _make_synthetic_bundle_and_pillars(
    T: int = 64,
    N: int = 8,
    pre_oos: int = 10,
    seed: int = 1201,
    btc_idx: int = 0,
) -> tuple[CryptoMarketBundle, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2025-01-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    if N >= 4 and T >= 24:
        alive[:6, -1] = False
        alive[26:30, 1] = False

    ret1 = (rng.normal(0.0, 0.02, size=(T, N)) * alive).astype(np.float32)
    if T > 46:
        ret1[40:46] = np.where(alive[40:46], rng.normal(0.0, 0.06, size=(6, N)), 0.0).astype(np.float32)

    funding = (rng.normal(0.0, 0.0003, size=(T, N)) * alive).astype(np.float32)
    vol_ref = np.clip(np.abs(rng.normal(0.02, 0.005, size=(T, N))), 0.006, 0.12).astype(np.float32)
    v6 = np.clip(vol_ref * rng.uniform(0.75, 2.2, size=(T, N)), 0.005, 0.25).astype(np.float32)
    btc_beta = np.ones((T, N), dtype=np.float32)
    cov = np.zeros((T, N, N), dtype=np.float32)
    for t in range(T):
        v = vol_ref[t].astype(np.float64)
        cov[t] = (0.25 * np.outer(v, v) + 0.75 * np.diag(v * v)).astype(np.float32)

    X_odd = (rng.normal(0.0, 0.55, size=(T, N, 40)) * alive[:, :, None]).astype(np.float32)
    X_even = (rng.uniform(0.0, 0.9, size=(T, N, 24)) * alive[:, :, None]).astype(np.float32)

    bundle = CryptoMarketBundle(
        timestamps=ts,
        symbols=[f'SYN{i}USDT' for i in range(N)],
        btc_idx=btc_idx,
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        btc_beta=btc_beta,
        cov_shrunk=cov,
        X_odd=X_odd,
        X_even=X_even,
        data_sha256='synthetic_opt12_sha',
    )

    def _build_w(sig: np.ndarray, scale: float) -> np.ndarray:
        w = np.zeros((T, N), dtype=np.float32)
        for t in range(pre_oos, T):
            al = alive[t]
            if np.sum(al) < 2:
                continue
            s = np.where(al, sig[t], 0.0)
            s = s - np.sum(s) / max(float(np.sum(al)), 1.0)
            s = np.where(al, s, 0.0)
            g = float(np.sum(np.abs(s)))
            if g > 1e-12:
                w[t] = (s / g * scale).astype(np.float32)
        return w

    mom_sig = 0.5 * X_odd[:, :, CH_ODD_MOM42] + 0.5 * X_odd[:, :, CH_ODD_MOM126]
    carry_sig = -X_odd[:, :, CH_ODD_F42]
    basis_sig = -X_odd[:, :, CH_ODD_PREM_E42] + 0.25 * rng.normal(0.0, 0.2, size=(T, N))
    nonbasis_sig = rng.normal(0.0, 0.4, size=(T, N))

    pillars = {
        'momentum': _build_w(mom_sig, 1.10),
        'carry': _build_w(carry_sig, 1.05),
        'basis': _build_w(basis_sig, 1.00),
        'nonbasis': _build_w(nonbasis_sig, 0.95),
    }
    return bundle, pillars


def _flip_bundle(bundle: CryptoMarketBundle) -> CryptoMarketBundle:
    b2 = copy.deepcopy(bundle)
    b2.ret1 = (-bundle.ret1).astype(np.float32)
    b2.funding = (-bundle.funding).astype(np.float32)
    b2.X_odd = (-bundle.X_odd).astype(np.float32)
    return b2


def _permute_bundle(bundle: CryptoMarketBundle, perm: np.ndarray) -> CryptoMarketBundle:
    b2 = copy.deepcopy(bundle)
    b2.symbols = [bundle.symbols[int(i)] for i in perm]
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


def test_config_enforces_strict_scale_down_and_c0_bounds():
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(scale_floor=1.25)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(scale_floor=0.0)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(mom_subspace_floor=1.10)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(carry_subspace_floor=1.10)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(max_net=0.08)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(max_coin=0.25)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(max_gross=2.5)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(extra_signal_lag=-1)
    with pytest.raises(ValueError):
        MomentumCrashShieldConfig(comom_chunk_size=2)

    for name, cfg in DEFAULT_BENCH_PRESETS.items():
        assert 0.0 < cfg.scale_floor <= 1.0, name
        assert 0.0 <= cfg.mom_subspace_floor <= 1.0, name
        assert 0.0 <= cfg.carry_subspace_floor <= 1.0, name
        assert 0.0 <= cfg.max_net <= 0.05 + 1e-12, name
        assert 0.0 < cfg.max_coin <= 0.18 + 1e-12, name
        assert 0.0 < cfg.max_gross <= 2.0 + 1e-12, name


def test_exact_sign_odd_and_sign_even_invariants_zero_fp32():
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=64, N=8, pre_oos=10, seed=1202)
    b_flip = _flip_bundle(bundle)
    p_flip = {k: (-v).astype(np.float32) for k, v in pillars.items()}
    roles = {'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'}

    for ezc in (False, True):
        cfg = MomentumCrashShieldConfig(
            hazard_knee=0.10,
            squeeze_knee=0.08,
            deadband=0.004,
            ema_alpha=0.75,
            exact_zero_center=ezc,
            max_net=0.0 if ezc else 0.05,
        )
        hp1 = compute_momentum_crash_hazard_panel(bundle, cfg)
        hp2 = compute_momentum_crash_hazard_panel(b_flip, cfg)

        for fld in (
            'h_wl_rev', 'h_rebound_asym', 'h_crowding', 'h_squeeze_joint',
            'hazard_raw', 'hazard_env', 'squeeze_env', 'ramp', 'squeeze_ramp',
            'scale_mult', 'mom_subspace_mult', 'carry_subspace_mult',
            'comomentum', 'realized_mom_ic', 'mom_factor_ret',
            'oi_availability', 'lsr_availability',
        ):
            err = float(np.max(np.abs(getattr(hp1, fld) - getattr(hp2, fld))))
            assert err == 0.0, f'Sign-even error on {fld}: {err}'

        assert float(np.max(np.abs(hp1.slow_mom_signal + hp2.slow_mom_signal))) == 0.0
        assert float(np.max(np.abs(hp1.funding_signal + hp2.funding_signal))) == 0.0

        for r_arg in (roles, None):
            w1, d1 = apply_momentum_crash_pillar_rotation(bundle, pillars, pillar_roles=r_arg, cfg=cfg)
            w2, d2 = apply_momentum_crash_pillar_rotation(b_flip, p_flip, pillar_roles=r_arg, cfg=cfg)
            assert float(np.max(np.abs(w1 + w2))) == 0.0
            assert float(np.max(np.abs(d1['alloc_final'] - d2['alloc_final']))) == 0.0

        for bk1, bk2 in ((None, None), (pillars['basis'], p_flip['basis'])):
            s1, sd1 = apply_momentum_crash_shield_single(bundle, pillars['momentum'], ortho_backup_weights=bk1, cfg=cfg)
            s2, sd2 = apply_momentum_crash_shield_single(b_flip, p_flip['momentum'], ortho_backup_weights=bk2, cfg=cfg)
            assert float(np.max(np.abs(s1 + s2))) == 0.0
            assert float(np.max(np.abs(sd1['beta_mom'] - sd2['beta_mom']))) == 0.0
            assert float(np.max(np.abs(sd1['beta_carry_perp'] - sd2['beta_carry_perp']))) == 0.0

        mod = MomentumCrashShieldTorch(cfg)
        al_t = torch.from_numpy(bundle.alive)
        ts1 = mod.forward_single(
            torch.from_numpy(pillars['momentum']),
            torch.from_numpy(hp1.slow_mom_signal),
            al_t,
            torch.from_numpy(hp1.ramp),
            torch.from_numpy(hp1.scale_mult),
            torch.from_numpy(hp1.mom_subspace_mult),
            ortho_backup=torch.from_numpy(pillars['basis']),
            funding_signal=torch.from_numpy(hp1.funding_signal),
            squeeze_ramp=torch.from_numpy(hp1.squeeze_ramp),
            carry_subspace_mult=torch.from_numpy(hp1.carry_subspace_mult),
        )
        ts2 = mod.forward_single(
            torch.from_numpy(p_flip['momentum']),
            torch.from_numpy(hp2.slow_mom_signal),
            al_t,
            torch.from_numpy(hp2.ramp),
            torch.from_numpy(hp2.scale_mult),
            torch.from_numpy(hp2.mom_subspace_mult),
            ortho_backup=torch.from_numpy(p_flip['basis']),
            funding_signal=torch.from_numpy(hp2.funding_signal),
            squeeze_ramp=torch.from_numpy(hp2.squeeze_ramp),
            carry_subspace_mult=torch.from_numpy(hp2.carry_subspace_mult),
        )
        assert float(torch.max(torch.abs(ts1 + ts2)).item()) == 0.0


def test_exact_prefix_causality_zero():
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=64, N=8, pre_oos=8, seed=1203)
    t0 = 36

    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.42
    b_corr.funding[t0:] = -0.025
    b_corr.vol_ref[t0:] = 0.22
    b_corr.v6[t0:] = 0.35
    b_corr.X_odd[t0:] = 4.5
    b_corr.X_even[t0:] = 7.5
    b_corr.cov_shrunk[t0:] *= 8.0
    b_corr.alive[t0:, 0] = False

    p_corr = {k: v.copy() for k, v in pillars.items()}
    for k in p_corr:
        p_corr[k][t0:] = -0.15

    # Small chunk_size=16 intentionally puts chunk boundaries inside [0..64] to stress chunked causality!
    cfg = MomentumCrashShieldConfig(hazard_knee=0.10, rebalance_bars=2, ema_alpha=0.70, deadband=0.003, comom_chunk_size=16)
    hp1 = compute_momentum_crash_hazard_panel(bundle, cfg)
    hp2 = compute_momentum_crash_hazard_panel(b_corr, cfg)
    for fld in ('h_wl_rev', 'h_rebound_asym', 'h_crowding', 'h_squeeze_joint', 'hazard_env', 'squeeze_env', 'scale_mult', 'comomentum'):
        assert float(np.max(np.abs(getattr(hp1, fld)[:t0] - getattr(hp2, fld)[:t0]))) == 0.0

    w1, d1 = apply_momentum_crash_pillar_rotation(bundle, pillars, cfg=cfg)
    w2, d2 = apply_momentum_crash_pillar_rotation(b_corr, p_corr, cfg=cfg)
    assert float(np.max(np.abs(w1[:t0] - w2[:t0]))) == 0.0
    assert float(np.max(np.abs(d1['alloc_final'][:, :t0] - d2['alloc_final'][:, :t0]))) == 0.0

    s1, _ = apply_momentum_crash_shield_single(bundle, pillars['momentum'], ortho_backup_weights=pillars['basis'], cfg=cfg)
    s2, _ = apply_momentum_crash_shield_single(b_corr, p_corr['momentum'], ortho_backup_weights=p_corr['basis'], cfg=cfg)
    assert float(np.max(np.abs(s1[:t0] - s2[:t0]))) == 0.0

    b_lag = copy.deepcopy(bundle)
    b_lag.ret1[t0 - 1:] = -0.35
    b_lag.X_odd[t0 - 1:] = -3.0
    cfg_lag = MomentumCrashShieldConfig(extra_signal_lag=1)
    hpl1 = compute_momentum_crash_hazard_panel(bundle, cfg_lag)
    hpl2 = compute_momentum_crash_hazard_panel(b_lag, cfg_lag)
    assert float(np.max(np.abs(hpl1.hazard_raw[:t0] - hpl2.hazard_raw[:t0]))) == 0.0
    assert float(np.max(np.abs(hpl1.scale_mult[:t0] - hpl2.scale_mult[:t0]))) == 0.0


def test_coin_permutation_and_pillar_order_equivariance():
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=64, N=8, pre_oos=8, seed=1204)
    perm = np.random.default_rng(77).permutation(8)
    b_perm = _permute_bundle(bundle, perm)
    p_perm = {k: v[:, perm].copy() for k, v in pillars.items()}

    cfg = MomentumCrashShieldConfig(hazard_knee=0.12, squeeze_knee=0.10, rel_share_cap=0.15)
    hp1 = compute_momentum_crash_hazard_panel(bundle, cfg)
    hp2 = compute_momentum_crash_hazard_panel(b_perm, cfg)
    for fld in ('h_wl_rev', 'h_rebound_asym', 'h_crowding', 'h_squeeze_joint', 'hazard_env', 'squeeze_env', 'scale_mult', 'comomentum'):
        assert float(np.max(np.abs(getattr(hp1, fld) - getattr(hp2, fld)))) < 1e-6

    w1, d1 = apply_momentum_crash_pillar_rotation(bundle, pillars, cfg=cfg)
    w2, d2 = apply_momentum_crash_pillar_rotation(b_perm, p_perm, cfg=cfg)
    assert float(np.max(np.abs(w1[:, perm] - w2))) < 1e-6
    assert float(np.max(np.abs(d1['alloc_final'] - d2['alloc_final']))) < 1e-6

    s1, _ = apply_momentum_crash_shield_single(bundle, pillars['momentum'], ortho_backup_weights=pillars['basis'], cfg=cfg)
    s2, _ = apply_momentum_crash_shield_single(b_perm, p_perm['momentum'], ortho_backup_weights=p_perm['basis'], cfg=cfg)
    assert float(np.max(np.abs(s1[:, perm] - s2))) < 1e-6

    rev_pillars = {k: pillars[k] for k in reversed(list(pillars.keys()))}
    w_rev, d_rev = apply_momentum_crash_pillar_rotation(bundle, rev_pillars, cfg=cfg)
    assert float(np.max(np.abs(w1 - w_rev))) == 0.0
    assert float(np.max(np.abs(d1['alloc_final'] - d_rev['alloc_final']))) == 0.0


def test_strict_scale_down_only_and_hard_c0_compliance():
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=64, N=8, pre_oos=10, seed=1205)
    pillars_stress = {k: v.copy() for k, v in pillars.items()}
    pillars_stress['momentum'][10:] = np.where(bundle.alive[10:], pillars_stress['momentum'][10:] + 0.09, 0.0).astype(np.float32)

    roles = {'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'}
    for name, cfg in DEFAULT_BENCH_PRESETS.items():
        hp = compute_momentum_crash_hazard_panel(bundle, cfg)
        assert float(np.max(hp.scale_mult)) <= 1.0 + 1e-7, name
        assert float(np.min(hp.scale_mult)) >= cfg.scale_floor - 1e-6, name
        assert float(np.max(hp.mom_subspace_mult)) <= 1.0 + 1e-7, name
        assert float(np.max(hp.carry_subspace_mult)) <= 1.0 + 1e-7, name

        w_rot, d_rot = apply_momentum_crash_pillar_rotation(bundle, pillars_stress, pillar_roles=roles, cfg=cfg)
        assert float(np.max(d_rot['total_alloc'])) <= 1.0 + 1e-6, name
        assert float(np.min(d_rot['alloc_final'])) >= -1e-7, name

        assert float(np.max(np.abs(w_rot))) <= 0.18 + 1e-6, name
        assert float(np.max(np.sum(np.abs(w_rot), axis=1))) <= 2.0 + 1e-6, name
        lim_net = 1e-5 if cfg.exact_zero_center else 0.05 + 1e-6
        assert float(np.max(np.abs(np.sum(w_rot, axis=1)))) <= lim_net, name
        assert float(np.max(np.abs(w_rot[~bundle.alive]))) == 0.0, name
        assert float(np.max(np.abs(w_rot[:10]))) == 0.0, name

        w_in = np.stack([
            project_c0_heavy_side_shield_np(pillars['momentum'][t], bundle.alive[t], exact_zero_center=cfg.exact_zero_center)
            for t in range(64)
        ], axis=0).astype(np.float32)
        w_s, d_s = apply_momentum_crash_shield_single(bundle, w_in, cfg=cfg)
        assert float(np.max(d_s['eff_gross_mult'])) <= 1.0 + 1e-5, name
        l1_in = np.sum(np.abs(w_in), axis=1)
        l1_out = np.sum(np.abs(w_s), axis=1)
        l2_in = np.sqrt(np.sum(w_in * w_in, axis=1))
        l2_out = np.sqrt(np.sum(w_s * w_s, axis=1))
        assert np.all(l1_out <= l1_in + 1e-5), name
        assert np.all(l2_out <= l2_in + 1e-5), name
        assert float(np.max(np.abs(w_s))) <= 0.18 + 1e-6, name
        assert float(np.max(np.abs(np.sum(w_s, axis=1)))) <= lim_net, name
        assert float(np.max(np.abs(w_s[~bundle.alive]))) == 0.0, name
        assert float(np.max(np.abs(w_s[:10]))) == 0.0, name


def test_synthetic_momentum_crash_rotation_and_drawdown_protection():
    """Physics stress test (T=64, N=8): trend -> violent loser short-squeeze crash -> recovery."""
    T, N = 64, 8
    rng = np.random.default_rng(2026)
    ts = pd.date_range('2025-06-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)

    sign_leg = np.array([+1.0, +1.0, +1.0, +1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    ortho_leg = np.array([+1.0, -1.0, +1.0, -1.0, +1.0, -1.0, +1.0, -1.0], dtype=np.float64)

    ret1 = np.zeros((T, N), dtype=np.float64)
    v6 = np.full((T, N), 0.015, dtype=np.float64)
    vol_ref = np.full((T, N), 0.015, dtype=np.float64)
    X_odd = np.zeros((T, N, 40), dtype=np.float64)
    X_even = np.zeros((T, N, 24), dtype=np.float64)

    for t in range(38):
        f_leg = 0.008 + rng.normal(0.0, 0.002)
        f_orth = 0.002 + rng.normal(0.0, 0.002)
        ret1[t] = -0.006 + f_leg * sign_leg + f_orth * ortho_leg + rng.normal(0.0, 0.003, size=N)
        X_odd[t, :, CH_ODD_MOM42] = 0.65 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.70 * sign_leg
        X_odd[t, :, CH_ODD_IDIO42] = 0.55 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = 0.50 * sign_leg
        X_odd[t, :, CH_ODD_MOM18] = 0.55 * sign_leg
        X_odd[t, :, CH_ODD_F42] = 0.30 * sign_leg
        X_odd[t, :, CH_ODD_PREM_E42] = 0.25 * sign_leg
        X_odd[t, :, CH_ODD_LS_TOP] = 0.20 * sign_leg
        X_even[t, :, CH_EVEN_OI_D42] = 0.15

    for t in range(38, 54):
        crash_amp = -0.045 * (1.0 + 0.15 * rng.normal())
        ret1[t] = +0.035 + crash_amp * sign_leg + 0.006 * ortho_leg + rng.normal(0.0, 0.004, size=N)
        v6[t] = 0.042
        X_odd[t, :, CH_ODD_MOM42] = 0.75 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.80 * sign_leg
        X_odd[t, :, CH_ODD_IDIO42] = 0.65 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = -0.75 * sign_leg
        X_odd[t, :, CH_ODD_MOM18] = -0.50 * sign_leg
        X_odd[t, :, CH_ODD_F42] = 0.85 * sign_leg
        X_odd[t, :, CH_ODD_PREM_E42] = 0.70 * sign_leg
        X_odd[t, :, CH_ODD_LS_TOP] = 0.75 * sign_leg
        X_even[t, :, CH_EVEN_OI_D42] = 0.85
        X_even[t, :, CH_EVEN_DISP_M42] = 0.75
        X_even[t, :, CH_EVEN_DISP_F42] = 0.80
        X_even[t, :, CH_EVEN_MKT_TURB] = 0.85

    for t in range(54, T):
        ret1[t] = 0.004 * sign_leg + 0.004 * ortho_leg + rng.normal(0.0, 0.003, size=N)
        v6[t] = 0.015
        X_odd[t, :, CH_ODD_MOM42] = 0.35 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.35 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = 0.30 * sign_leg
        X_odd[t, :, CH_ODD_MOM18] = 0.30 * sign_leg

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
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.015 ** 2), (T, N, N)).copy(),
        X_odd=X_odd.astype(np.float32),
        X_even=X_even.astype(np.float32),
        data_sha256='synthetic_crash_physics',
    )

    w_mom = np.broadcast_to((sign_leg / N).astype(np.float32), (T, N)).copy()
    w_basis = np.broadcast_to((ortho_leg / N).astype(np.float32), (T, N)).copy()
    w_nonbasis = np.broadcast_to((ortho_leg / N).astype(np.float32), (T, N)).copy()
    w_carry = np.broadcast_to((-0.4 * sign_leg / N + 0.6 * ortho_leg / N).astype(np.float32), (T, N)).copy()

    pillars = {'momentum': w_mom, 'carry': w_carry, 'basis': w_basis, 'nonbasis': w_nonbasis}
    roles = {'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'}
    base_w = {'momentum': 0.50, 'carry': 0.20, 'basis': 0.15, 'nonbasis': 0.15}

    cfg = DEFAULT_BENCH_PRESETS['MCS_Balanced_C0']
    w_rot, diag = apply_momentum_crash_pillar_rotation(
        bundle, pillars, base_pillar_weights=base_w, pillar_roles=roles, cfg=cfg
    )
    hp = diag['hazard_panel']

    assert float(np.mean(hp.ramp[10:37])) < 0.20
    assert float(np.max(hp.ramp[40:54])) > 0.60
    assert float(np.mean(hp.hazard_env[40:54])) > float(np.mean(hp.hazard_env[10:37])) + 0.25

    names = diag['pillar_names']
    i_mom, i_bas, i_nb = names.index('momentum'), names.index('basis'), names.index('nonbasis')
    alloc = diag['alloc_final']
    tot = np.maximum(diag['total_alloc'], 1e-8)

    mom_share_calm = float(np.mean(alloc[i_mom, 10:37] / tot[10:37]))
    mom_share_crash = float(np.mean(alloc[i_mom, 41:54] / tot[41:54]))
    def_share_calm = float(np.mean((alloc[i_bas, 10:37] + alloc[i_nb, 10:37]) / tot[10:37]))
    def_share_crash = float(np.mean((alloc[i_bas, 41:54] + alloc[i_nb, 41:54]) / tot[41:54]))
    assert mom_share_crash < mom_share_calm - 0.15
    assert def_share_crash > def_share_calm + 0.15

    w_static = sum(base_w[k] * pillars[k] for k in pillars)
    r_static = np.sum(w_static[:-1] * ret1[1:], axis=1)
    r_rot = np.sum(w_rot[:-1] * ret1[1:], axis=1)
    assert float(np.sum(r_rot[39:54])) > float(np.sum(r_static[39:54])) + 0.05

    w_single, _ = apply_momentum_crash_shield_single(bundle, w_mom, cfg=cfg)
    r_mom_raw = np.sum(w_mom[:-1] * ret1[1:], axis=1)
    r_mom_sh = np.sum(w_single[:-1] * ret1[1:], axis=1)
    assert float(np.sum(r_mom_sh[39:54])) > float(np.sum(r_mom_raw[39:54])) + 0.10


def test_dual_gram_schmidt_selective_shielding_mom_vs_squeeze():
    """Verify Mode B 2D Gram-Schmidt protects orthogonal Carry during pure momentum crash, and shields Carry during squeeze."""
    T, N = 48, 8
    ts = pd.date_range('2025-02-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    # Three mutually orthogonal Walsh-Hadamard factor vectors in R^8!
    e_mom = np.array([+1, +1, +1, +1, -1, -1, -1, -1], dtype=np.float64) / np.sqrt(8.0)
    e_car = np.array([+1, +1, -1, -1, +1, +1, -1, -1], dtype=np.float64) / np.sqrt(8.0)
    e_bas = np.array([+1, -1, +1, -1, +1, -1, +1, -1], dtype=np.float64) / np.sqrt(8.0)

    def _run_scenario(squeeze_carry: bool) -> tuple[float, float, float]:
        ret1 = np.zeros((T, N), dtype=np.float64)
        X_odd = np.zeros((T, N, 40), dtype=np.float64)
        X_even = np.zeros((T, N, 24), dtype=np.float64)
        v6 = np.full((T, N), 0.015, dtype=np.float64)
        vol_ref = np.full((T, N), 0.015, dtype=np.float64)
        for t in range(T):
            X_odd[t, :, CH_ODD_MOM42] = 0.8 * e_mom
            X_odd[t, :, CH_ODD_MOM126] = 0.8 * e_mom
            X_odd[t, :, CH_ODD_F42] = -0.8 * e_car  # so short-funding carry direction (-f42) == +e_car
            if t >= 24:
                X_odd[t, :, CH_ODD_MOM6] = -0.8 * e_mom
                v6[t] = 0.045
                X_even[t, :, CH_EVEN_OI_D42] = 0.85
                X_even[t, :, CH_EVEN_MKT_TURB] = 0.85
                # Pure momentum crash reverses e_mom; squeeze ALSO rallies high-funding (-e_car)!
                ret1[t] = -0.05 * e_mom + (-0.06 * e_car if squeeze_carry else +0.02 * e_car)
            else:
                X_odd[t, :, CH_ODD_MOM6] = 0.6 * e_mom
                ret1[t] = 0.01 * e_mom

        b = CryptoMarketBundle(
            timestamps=ts, symbols=[f'W{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
            ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
            vol_ref=vol_ref.astype(np.float32), v6=v6.astype(np.float32),
            btc_beta=np.ones((T, N), dtype=np.float32),
            cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.015 ** 2), (T, N, N)).copy(),
            X_odd=X_odd.astype(np.float32), X_even=X_even.astype(np.float32), data_sha256='walsh_2d_test',
        )
        # Equal energy in e_mom, e_car, e_bas (small enough to stay well inside max_coin=0.18!)
        w_in = np.broadcast_to((0.12 * e_mom + 0.12 * e_car + 0.12 * e_bas).astype(np.float32), (T, N)).copy()
        cfg = MomentumCrashShieldConfig(
            hazard_knee=0.10, squeeze_knee=0.10, scale_floor=1.0,  # isolate subspace damping cleanly!
            mom_subspace_floor=0.25, carry_subspace_floor=0.35, enable_dual_subspace=True,
        )
        w_out, _ = apply_momentum_crash_shield_single(b, w_in, cfg=cfg)
        w_t = w_out[40].astype(np.float64)
        return float(w_t @ e_mom), float(w_t @ e_car), float(w_t @ e_bas)

    # Pure momentum crash: Momentum damped sharply (< 0.06), Carry & Basis preserved (~0.12)!
    m_pure, c_pure, b_pure = _run_scenario(squeeze_carry=False)
    assert m_pure < 0.065
    assert c_pure > 0.115
    assert b_pure > 0.115

    # Joint funding squeeze: BOTH Momentum AND Carry damped, Basis still preserved (~0.12)!
    m_sq, c_sq, b_sq = _run_scenario(squeeze_carry=True)
    assert m_sq < 0.065
    assert c_sq < 0.075
    assert c_sq < c_pure - 0.04
    assert b_sq > 0.115


def test_chunked_exact_joint_alive_comomentum_asynchronous_listings():
    """Verify chunk_size independence & exact joint-alive Comomentum under asynchronous coin listings."""
    bundle, _ = _make_synthetic_bundle_and_pillars(T=64, N=8, pre_oos=8, seed=1208)
    # Coin 6 starts dead until bar 28; Coin 7 has huge drift before bar 28 to stress joint-alive mean!
    bundle.alive[:28, 6] = False
    bundle.ret1[:28, 7] = 0.08
    bundle.ret1[28:, 6] = bundle.ret1[28:, 7] * 0.9

    hp_small = compute_momentum_crash_hazard_panel(bundle, MomentumCrashShieldConfig(comom_chunk_size=12))
    hp_large = compute_momentum_crash_hazard_panel(bundle, MomentumCrashShieldConfig(comom_chunk_size=512))
    assert float(np.max(np.abs(hp_small.comomentum - hp_large.comomentum))) < 1e-6
    assert float(np.max(np.abs(hp_small.comomentum))) <= 1.0 + 1e-6

    b_flip = _flip_bundle(bundle)
    hp_flip = compute_momentum_crash_hazard_panel(b_flip, MomentumCrashShieldConfig(comom_chunk_size=12))
    assert float(np.max(np.abs(hp_small.comomentum - hp_flip.comomentum))) == 0.0


def test_v18_opt11_auto_discovery_and_direct_hook():
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=48, N=6, pre_oos=6, seed=1209)
    b_flip = _flip_bundle(bundle)

    w1 = apply_momentum_crash_shield_causal(bundle, pillars['momentum'])
    w2 = apply_crash_shield(b_flip, (-pillars['momentum']).astype(np.float32))
    assert isinstance(w1, np.ndarray) and w1.dtype == np.float32 and w1.shape == (48, 6)
    assert float(np.max(np.abs(w1 + w2))) == 0.0
    assert float(np.max(np.abs(np.sum(w1, axis=1)))) <= 0.05 + 1e-6

    # Verify attribution helper works cleanly on Mode A diagnostics
    w_rot, diag = apply_momentum_crash_pillar_rotation(bundle, pillars)
    attr = summarize_shield_attribution(diag, oos_start_idx=6, w_base=pillars['momentum'], w_shield=w_rot)
    assert 0.0 <= attr['calm_bar_frac'] <= 1.0
    assert attr['max_scale_mult'] <= 1.0 + 1e-6
    assert 'pillar_mean_alloc' in attr

    # Verify Opt-11 V18 sibling discovery resolves agent12 cleanly whenever Opt-11 is importable
    try:
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.models_v18_gpu import (
            discover_v18_sibling_modules,
        )
    except Exception:
        return
    reg = discover_v18_sibling_modules()
    assert reg['opt12_momentum_crash_shield']['available'] is True
    assert callable(getattr(reg['opt12_momentum_crash_shield']['module'], 'apply_momentum_crash_shield_causal'))


def test_torch_backward_gradient_exact_sign_symmetry():
    """Verify MomentumCrashShieldTorch exact 0.00e+00 FP32 gradient odd/even symmetry (allow_tf32=False)."""
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=32, N=6, pre_oos=4, seed=1210)
    cfg = MomentumCrashShieldConfig(hazard_knee=0.05, squeeze_knee=0.05)
    hp = compute_momentum_crash_hazard_panel(bundle, cfg)
    mod = MomentumCrashShieldTorch(cfg)

    al_t = torch.from_numpy(bundle.alive)
    ramp_t = torch.from_numpy(hp.ramp)
    sq_t = torch.from_numpy(hp.squeeze_ramp)
    sm_t = torch.from_numpy(hp.scale_mult)
    dm_t = torch.from_numpy(hp.mom_subspace_mult)
    dc_t = torch.from_numpy(hp.carry_subspace_mult)

    # Positive trajectory
    w_pos = torch.from_numpy(pillars['momentum']).clone().detach().requires_grad_(True)
    r_pos = torch.from_numpy(bundle.ret1)
    out_pos = mod.forward_single(
        w_pos, torch.from_numpy(hp.slow_mom_signal), al_t, ramp_t, sm_t, dm_t,
        ortho_backup=torch.from_numpy(pillars['basis']),
        funding_signal=torch.from_numpy(hp.funding_signal),
        squeeze_ramp=sq_t, carry_subspace_mult=dc_t,
    )
    # Sign-even PnL loss: (-w)*(-r) == w*r => gradient dL/dw MUST be strictly sign-odd: grad(-X) == -grad(X)!
    loss_pos = (out_pos * r_pos).sum()
    loss_pos.backward()

    # Sign-flipped trajectory
    w_neg = (-torch.from_numpy(pillars['momentum'])).clone().detach().requires_grad_(True)
    r_neg = -r_pos
    out_neg = mod.forward_single(
        w_neg, -torch.from_numpy(hp.slow_mom_signal), al_t, ramp_t, sm_t, dm_t,
        ortho_backup=-torch.from_numpy(pillars['basis']),
        funding_signal=-torch.from_numpy(hp.funding_signal),
        squeeze_ramp=sq_t, carry_subspace_mult=dc_t,
    )
    loss_neg = (out_neg * r_neg).sum()
    loss_neg.backward()

    assert float(torch.max(torch.abs(out_pos + out_neg)).item()) == 0.0
    assert float(torch.max(torch.abs(w_pos.grad + w_neg.grad)).item()) == 0.0
    assert torch.all(torch.isfinite(w_pos.grad))


def test_btc_absent_edge_cases_and_torch_parity():
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=32, N=4, pre_oos=4, seed=1206, btc_idx=-1)
    bundle.alive[15, :] = False
    bundle.alive[16, 1:] = False
    bundle.ret1[18, 0] = np.nan
    bundle.X_odd[19, 1, CH_ODD_MOM42] = np.inf

    cfg = MomentumCrashShieldConfig(hazard_knee=0.10)
    w_rot, _ = apply_momentum_crash_pillar_rotation(bundle, pillars, cfg=cfg)
    assert np.all(np.isfinite(w_rot))
    assert float(np.max(np.abs(w_rot[15]))) == 0.0
    assert float(np.max(np.abs(w_rot[~bundle.alive]))) == 0.0
    assert float(np.max(np.abs(np.sum(w_rot, axis=1)))) <= 0.05 + 1e-6

    b2, p2 = _make_synthetic_bundle_and_pillars(T=48, N=6, pre_oos=6, seed=1207, btc_idx=-1)
    cfg2 = MomentumCrashShieldConfig(hazard_knee=0.10, squeeze_knee=0.08, exact_zero_center=False)
    hp = compute_momentum_crash_hazard_panel(b2, cfg2)
    w_np_s, _ = apply_momentum_crash_shield_single(b2, p2['momentum'], ortho_backup_weights=p2['basis'], cfg=cfg2, hazard_panel=hp)

    mod = MomentumCrashShieldTorch(cfg2)
    w_th_s = mod.forward_single(
        torch.from_numpy(p2['momentum']),
        torch.from_numpy(hp.slow_mom_signal),
        torch.from_numpy(b2.alive),
        torch.from_numpy(hp.ramp),
        torch.from_numpy(hp.scale_mult),
        torch.from_numpy(hp.mom_subspace_mult),
        ortho_backup=torch.from_numpy(p2['basis']),
        funding_signal=torch.from_numpy(hp.funding_signal),
        squeeze_ramp=torch.from_numpy(hp.squeeze_ramp),
        carry_subspace_mult=torch.from_numpy(hp.carry_subspace_mult),
    ).numpy()
    assert float(np.max(np.abs(w_np_s - w_th_s))) < 1e-5

    w_np_p, d_np_p = apply_momentum_crash_pillar_rotation(b2, p2, cfg=cfg2, hazard_panel=hp)
    names = d_np_p['pillar_names']
    mats_t = torch.from_numpy(np.stack([p2[k] for k in names], axis=0))
    w_th_p, alloc_th_p = mod.forward_pillars(
        mats_t,
        torch.from_numpy(d_np_p['base_pillar_weights']),
        torch.from_numpy(d_np_p['vuln']),
        torch.from_numpy(d_np_p['safe']),
        torch.from_numpy(b2.alive),
        torch.from_numpy(hp.ramp),
        torch.from_numpy(hp.scale_mult),
    )
    assert float(np.max(np.abs(w_np_p - w_th_p.numpy()))) < 1e-5
    assert float(np.max(np.abs(d_np_p['alloc_final'] - alloc_th_p.numpy()))) < 1e-5


def test_calm_persistent_trend_zero_drag_transparency():
    """Regime 1 (T=64, N=8): Healthy calm trend must have near-zero drag & >= 90% transparent bars."""
    T, N = 64, 8
    rng = np.random.default_rng(3001)
    ts = pd.date_range('2025-03-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    sign_leg = np.array([+1, +1, +1, +1, -1, -1, -1, -1], dtype=np.float64)
    ortho_leg = np.array([+1, -1, +1, -1, +1, -1, +1, -1], dtype=np.float64)

    ret1 = np.zeros((T, N), dtype=np.float64)
    X_odd = np.zeros((T, N, 40), dtype=np.float64)
    X_even = np.zeros((T, N, 24), dtype=np.float64)
    vol_ref = np.full((T, N), 0.015, dtype=np.float64)
    v6 = np.full((T, N), 0.014, dtype=np.float64)

    for t in range(T):
        # Independent idiosyncratic noise keeps Comomentum low while momentum IC is steadily positive
        ret1[t] = 0.002 + 0.005 * sign_leg + rng.normal(0.0, 0.009, size=N)
        X_odd[t, :, CH_ODD_MOM42] = 0.45 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.45 * sign_leg
        X_odd[t, :, CH_ODD_IDIO42] = 0.40 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = 0.40 * sign_leg
        X_odd[t, :, CH_ODD_MOM18] = 0.42 * sign_leg
        X_odd[t, :, CH_ODD_F42] = 0.15 * ortho_leg  # uncrowded orthogonal funding
        X_odd[t, :, CH_ODD_PREM_E42] = 0.15 * ortho_leg
        X_even[t, :, CH_EVEN_OI_D42] = 0.05

    bundle = CryptoMarketBundle(
        timestamps=ts, symbols=[f'T{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref.astype(np.float32), v6=v6.astype(np.float32),
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.015 ** 2), (T, N, N)).copy(),
        X_odd=X_odd.astype(np.float32), X_even=X_even.astype(np.float32), data_sha256='calm_trend',
    )
    w_mom = np.broadcast_to((sign_leg / N).astype(np.float32), (T, N)).copy()
    w_bas = np.broadcast_to((ortho_leg / N).astype(np.float32), (T, N)).copy()
    pillars = {'momentum': w_mom, 'basis': w_bas}
    cfg = DEFAULT_BENCH_PRESETS['MCS_Balanced_C0']
    w_rot, diag = apply_momentum_crash_pillar_rotation(
        bundle, pillars, base_pillar_weights={'momentum': 0.5, 'basis': 0.5},
        pillar_roles={'momentum': 'momentum', 'basis': 'basis'}, cfg=cfg,
    )
    attr = summarize_shield_attribution(diag, oos_start_idx=10)
    assert attr['calm_bar_frac'] >= 0.90, attr
    assert attr['mean_scale_mult'] >= 0.99, attr
    assert float(np.max(np.abs(w_rot[10:] - (0.5 * w_mom[10:] + 0.5 * w_bas[10:])))) < 0.02


def test_flash_one_bar_shock_gap_instant_trigger():
    """Regime 2 (T=48, N=8): Single -4.5 sigma flash momentum-crash bar fires immediate bar-1 guard."""
    T, N = 48, 8
    rng = np.random.default_rng(3002)
    ts = pd.date_range('2025-04-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    sign_leg = np.array([+1, +1, +1, +1, -1, -1, -1, -1], dtype=np.float64)

    ret1 = np.zeros((T, N), dtype=np.float64)
    X_odd = np.zeros((T, N, 40), dtype=np.float64)
    X_even = np.zeros((T, N, 24), dtype=np.float64)
    vol_ref = np.full((T, N), 0.015, dtype=np.float64)
    v6 = np.full((T, N), 0.015, dtype=np.float64)

    for t in range(T):
        ret1[t] = 0.004 * sign_leg + rng.normal(0.0, 0.004, size=N)
        X_odd[t, :, CH_ODD_MOM42] = 0.60 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.60 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = 0.50 * sign_leg
        X_odd[t, :, CH_ODD_MOM18] = 0.50 * sign_leg

    # Inject a SINGLE flash reversal bar at t = 35!
    t_shock = 35
    ret1[t_shock] = -0.055 * sign_leg
    X_odd[t_shock, :, CH_ODD_MOM6] = -0.70 * sign_leg
    v6[t_shock] = 0.050

    bundle = CryptoMarketBundle(
        timestamps=ts, symbols=[f'F{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref.astype(np.float32), v6=v6.astype(np.float32),
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.015 ** 2), (T, N, N)).copy(),
        X_odd=X_odd.astype(np.float32), X_even=X_even.astype(np.float32), data_sha256='flash_shock',
    )
    hp = compute_momentum_crash_hazard_panel(bundle, DEFAULT_BENCH_PRESETS['MCS_Balanced_C0'])
    assert float(hp.h_wl_rev[t_shock - 1]) < 0.15
    assert float(hp.h_wl_rev[t_shock]) > 0.75
    assert float(hp.hazard_env[t_shock]) > float(hp.hazard_env[t_shock - 1]) + 0.15


def test_missing_oi_and_lsr_resilience_preserves_protection_and_sign_odd():
    """Regime 3 (T=64, N=8): Zeroing ALL OI & LSR feeds preserves crash rotation & 0.00e+00 sign-odd."""
    T, N = 64, 8
    rng = np.random.default_rng(3003)
    ts = pd.date_range('2025-05-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    sign_leg = np.array([+1, +1, +1, +1, -1, -1, -1, -1], dtype=np.float64)
    ortho_leg = np.array([+1, -1, +1, -1, +1, -1, +1, -1], dtype=np.float64)

    ret1 = np.zeros((T, N), dtype=np.float64)
    X_odd = np.zeros((T, N, 40), dtype=np.float64)
    X_even = np.zeros((T, N, 24), dtype=np.float64)
    vol_ref = np.full((T, N), 0.015, dtype=np.float64)
    v6 = np.full((T, N), 0.015, dtype=np.float64)

    for t in range(36):
        ret1[t] = -0.005 + 0.008 * sign_leg + rng.normal(0.0, 0.003, size=N)
        X_odd[t, :, CH_ODD_MOM42] = 0.65 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.70 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = 0.55 * sign_leg
        X_odd[t, :, CH_ODD_F42] = 0.35 * sign_leg
        X_odd[t, :, CH_ODD_PREM_E42] = 0.30 * sign_leg
        # ALL OI (X_even[:, :, 7:10]) and ALL LSR (X_odd[:, :, 30:35], X_even[:, :, 13]) stay strictly 0.0!

    for t in range(36, 54):
        ret1[t] = +0.032 - 0.045 * sign_leg + 0.005 * ortho_leg + rng.normal(0.0, 0.004, size=N)
        v6[t] = 0.045
        X_odd[t, :, CH_ODD_MOM42] = 0.75 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.80 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = -0.75 * sign_leg
        X_odd[t, :, CH_ODD_F42] = 0.85 * sign_leg
        X_odd[t, :, CH_ODD_PREM_E42] = 0.75 * sign_leg
        X_even[t, :, 11] = 0.80   # prem_abs (still available when OI is missing!)
        X_even[t, :, CH_EVEN_DISP_M42] = 0.75
        X_even[t, :, CH_EVEN_MKT_TURB] = 0.85

    for t in range(54, T):
        ret1[t] = 0.003 * sign_leg + rng.normal(0.0, 0.003, size=N)

    bundle = CryptoMarketBundle(
        timestamps=ts, symbols=[f'M{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref.astype(np.float32), v6=v6.astype(np.float32),
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.015 ** 2), (T, N, N)).copy(),
        X_odd=X_odd.astype(np.float32), X_even=X_even.astype(np.float32), data_sha256='missing_oi_crash',
    )
    w_mom = np.broadcast_to((sign_leg / N).astype(np.float32), (T, N)).copy()
    w_bas = np.broadcast_to((ortho_leg / N).astype(np.float32), (T, N)).copy()
    pillars = {'momentum': w_mom, 'basis': w_bas}
    roles = {'momentum': 'momentum', 'basis': 'basis'}
    cfg = DEFAULT_BENCH_PRESETS['MCS_Balanced_C0']

    w_rot, diag = apply_momentum_crash_pillar_rotation(bundle, pillars, pillar_roles=roles, cfg=cfg)
    hp = diag['hazard_panel']
    assert float(np.max(hp.oi_availability)) == 0.0
    assert float(np.max(hp.lsr_availability)) == 0.0
    assert float(np.max(hp.ramp[38:54])) > 0.55

    # Exact 0.00e+00 sign-oddness preserved under missing OI/LSR!
    b_flip = _flip_bundle(bundle)
    p_flip = {k: (-v).astype(np.float32) for k, v in pillars.items()}
    w_rot_flip, _ = apply_momentum_crash_pillar_rotation(b_flip, p_flip, pillar_roles=roles, cfg=cfg)
    assert float(np.max(np.abs(w_rot + w_rot_flip))) == 0.0

    # Crash PnL strictly beats static 50/50 even with ZERO OI/LSR feeds
    w_static = 0.5 * w_mom + 0.5 * w_bas
    assert float(np.sum(np.sum(w_rot[37:53] * ret1[38:54], axis=1))) > float(np.sum(np.sum(w_static[37:53] * ret1[38:54], axis=1))) + 0.05


def test_high_vol_whipsaw_chop_turnover_and_scale_down_discipline():
    """Regime 4 (T=64, N=8): Rapid alternating chop stays scale-down-only, Hard-C0, and bounded TO."""
    T, N = 64, 8
    rng = np.random.default_rng(3004)
    ts = pd.date_range('2025-07-01', periods=T, freq='4h')
    alive = np.ones((T, N), dtype=bool)
    sign_leg = np.array([+1, +1, +1, +1, -1, -1, -1, -1], dtype=np.float64)
    ortho_leg = np.array([+1, -1, +1, -1, +1, -1, +1, -1], dtype=np.float64)

    ret1 = np.zeros((T, N), dtype=np.float64)
    X_odd = np.zeros((T, N, 40), dtype=np.float64)
    X_even = np.zeros((T, N, 24), dtype=np.float64)
    vol_ref = np.full((T, N), 0.025, dtype=np.float64)
    v6 = np.full((T, N), 0.055, dtype=np.float64)

    for t in range(T):
        alt = 1.0 if (t % 2 == 0) else -1.0
        ret1[t] = 0.04 * alt * sign_leg + rng.normal(0.0, 0.015, size=N)
        X_odd[t, :, CH_ODD_MOM42] = 0.55 * sign_leg
        X_odd[t, :, CH_ODD_MOM126] = 0.55 * sign_leg
        X_odd[t, :, CH_ODD_MOM6] = 0.65 * alt * sign_leg
        X_even[t, :, CH_EVEN_OI_D42] = 0.50
        X_even[t, :, CH_EVEN_MKT_TURB] = 0.80

    bundle = CryptoMarketBundle(
        timestamps=ts, symbols=[f'C{i}USDT' for i in range(N)], btc_idx=0, alive=alive,
        ret1=ret1.astype(np.float32), funding=np.zeros((T, N), dtype=np.float32),
        vol_ref=vol_ref.astype(np.float32), v6=v6.astype(np.float32),
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.025 ** 2), (T, N, N)).copy(),
        X_odd=X_odd.astype(np.float32), X_even=X_even.astype(np.float32), data_sha256='whipsaw_chop',
    )
    w_mom = np.broadcast_to((sign_leg / N).astype(np.float32), (T, N)).copy()
    w_bas = np.broadcast_to((ortho_leg / N).astype(np.float32), (T, N)).copy()
    cfg = DEFAULT_BENCH_PRESETS['MCS_Conservative_LowTO_C0']
    w_rot, diag = apply_momentum_crash_pillar_rotation(
        bundle, {'momentum': w_mom, 'basis': w_bas},
        pillar_roles={'momentum': 'momentum', 'basis': 'basis'}, cfg=cfg,
    )
    assert float(np.max(diag['total_alloc'])) <= 1.0 + 1e-6
    assert float(np.max(diag['hazard_panel'].scale_mult)) <= 1.0 + 1e-6
    assert float(np.max(np.abs(np.sum(w_rot, axis=1)))) <= 0.05 + 1e-6
    # Asymmetric envelope + deadband keep bar-to-bar allocation churn smooth (< 0.08 mean bar step)
    mean_alloc_step = float(np.mean(np.abs(np.diff(diag['alloc_final'], axis=1))))
    assert mean_alloc_step < 0.08, mean_alloc_step


def test_gpu_native_torch_end_to_end_invariants_and_grad():
    """Verify GPU-native pure-PyTorch `forward_end_to_end_single` (batched B=2, T=40, N=6):
    exact 0.00e+00 FP32 sign-odd forward & backward grad, 0.00e+00 prefix causality, <1e-6 perm, <=1.0, C0."""
    b1, p1 = _make_synthetic_bundle_and_pillars(T=40, N=6, pre_oos=6, seed=4001)
    b2, p2 = _make_synthetic_bundle_and_pillars(T=40, N=6, pre_oos=6, seed=4002)

    cfg = MomentumCrashShieldConfig(hazard_knee=0.05, squeeze_knee=0.05)
    mod = MomentumCrashShieldTorch(cfg)

    def _pack(bundles, weights_list):
        return (
            torch.from_numpy(np.stack(weights_list, axis=0)),
            torch.from_numpy(np.stack([b.ret1 for b in bundles], axis=0)),
            torch.from_numpy(np.stack([b.vol_ref for b in bundles], axis=0)),
            torch.from_numpy(np.stack([b.v6 for b in bundles], axis=0)),
            torch.from_numpy(np.stack([b.X_odd for b in bundles], axis=0)),
            torch.from_numpy(np.stack([b.X_even for b in bundles], axis=0)),
            torch.from_numpy(np.stack([b.alive for b in bundles], axis=0)),
        )

    w_t, r_t, vr_t, v6_t, xo_t, xe_t, al_t = _pack([b1, b2], [p1['momentum'], p2['momentum']])
    w_pos = w_t.clone().detach().requires_grad_(True)
    out_pos, g_pos = mod.forward_end_to_end_single(w_pos, r_t, vr_t, v6_t, xo_t, xe_t, al_t)
    ((out_pos * r_t).sum()).backward()

    w_neg = (-w_t).clone().detach().requires_grad_(True)
    out_neg, g_neg = mod.forward_end_to_end_single(w_neg, -r_t, vr_t, v6_t, -xo_t, xe_t, al_t)
    ((out_neg * (-r_t)).sum()).backward()

    # Exact 0.00e+00 FP32 sign-odd forward + backward + sign-even gates!
    assert float(torch.max(torch.abs(out_pos + out_neg)).item()) == 0.0
    assert float(torch.max(torch.abs(w_pos.grad + w_neg.grad)).item()) == 0.0
    for gk in ('hazard_env', 'squeeze_env', 'ramp', 'squeeze_ramp', 'scale_mult', 'mom_subspace_mult', 'carry_subspace_mult'):
        assert float(torch.max(torch.abs(g_pos[gk] - g_neg[gk])).item()) == 0.0
    assert float(torch.max(g_pos['scale_mult']).item()) <= 1.0 + 1e-7

    # Exact 0.00e+00 prefix causality on pure-PyTorch end-to-end forward
    t0 = 24
    r_c, vr_c, v6_c, xo_c, xe_c, al_c = r_t.clone(), vr_t.clone(), v6_t.clone(), xo_t.clone(), xe_t.clone(), al_t.clone()
    w_c = w_t.clone()
    r_c[:, t0:] = 0.35
    xo_c[:, t0:] = 3.0
    xe_c[:, t0:] = 5.0
    w_c[:, t0:] = -0.10
    out_c, _ = mod.forward_end_to_end_single(w_c, r_c, vr_c, v6_c, xo_c, xe_c, al_c)
    assert float(torch.max(torch.abs(out_pos[:, :t0] - out_c[:, :t0])).item()) == 0.0

    # Coin-permutation equivariance (< 1e-6) & Hard C0
    perm = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long)
    out_p, _ = mod.forward_end_to_end_single(
        w_t[:, :, perm], r_t[:, :, perm], vr_t[:, :, perm], v6_t[:, :, perm],
        xo_t[:, :, perm, :], xe_t[:, :, perm, :], al_t[:, :, perm],
    )
    assert float(torch.max(torch.abs(out_pos[:, :, perm] - out_p)).item()) < 1e-6
    assert float(torch.max(torch.abs(out_pos)).item()) <= 0.18 + 1e-6
    assert float(torch.max(torch.abs(out_pos.sum(dim=-1))).item()) <= 0.05 + 1e-6
    assert float(torch.max(torch.abs(out_pos[~al_t])).item()) == 0.0


def test_cross_agent_composition_opt12_then_opt18():
    """Verify chaining Opt-12 Momentum-Crash Shield -> Opt-18 Scale-Down Tail Shield preserves exact invariants."""
    try:
        import importlib
        opt18 = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield'
        )
    except Exception:
        pytest.skip('Opt-18 sibling module unavailable or mid-edit')
    bundle, pillars = _make_synthetic_bundle_and_pillars(T=48, N=6, pre_oos=6, seed=4003)
    b_flip = _flip_bundle(bundle)
    p_flip = {k: (-v).astype(np.float32) for k, v in pillars.items()}
    roles = {'momentum': 'momentum', 'carry': 'carry', 'basis': 'basis', 'nonbasis': 'nonbasis'}

    w12, _ = apply_momentum_crash_pillar_rotation(bundle, pillars, pillar_roles=roles)
    w12_18 = opt18.apply_scale_down_tail_shield_bundle(bundle, w12)

    w12_f, _ = apply_momentum_crash_pillar_rotation(b_flip, p_flip, pillar_roles=roles)
    w12_18_f = opt18.apply_scale_down_tail_shield_bundle(b_flip, w12_f)

    # Exact 0.00e+00 FP32 sign-oddness across composed chain!
    assert float(np.max(np.abs(w12_18 + w12_18_f))) == 0.0
    # Strict Hard C0 + non-expansion relative to Opt-12 output
    assert float(np.max(np.abs(w12_18))) <= 0.18 + 1e-6
    assert float(np.max(np.sum(np.abs(w12_18), axis=1))) <= 2.0 + 1e-6
    assert float(np.max(np.abs(np.sum(w12_18, axis=1)))) <= 0.05 + 1e-6
    assert float(np.max(np.abs(w12_18[~bundle.alive]))) == 0.0
    assert float(np.max(np.abs(w12_18[:6]))) == 0.0
    assert np.all(np.sum(np.abs(w12_18), axis=1) <= np.sum(np.abs(w12), axis=1) + 1e-5)

    # Exact 0.00e+00 prefix causality across composed chain!
    t0 = 28
    b_corr = copy.deepcopy(bundle)
    b_corr.ret1[t0:] = 0.30
    b_corr.X_odd[t0:] = 3.5
    p_corr = {k: v.copy() for k, v in pillars.items()}
    for k in p_corr:
        p_corr[k][t0:] = -0.10
    w12_c, _ = apply_momentum_crash_pillar_rotation(b_corr, p_corr, pillar_roles=roles)
    w12_18_c = opt18.apply_scale_down_tail_shield_bundle(b_corr, w12_c)
    assert float(np.max(np.abs(w12_18[:t0] - w12_18_c[:t0]))) == 0.0


def test_randomized_adversarial_invariant_fuzz_16_cases():
    """Adversarial property fuzz (16 diverse worlds, T in [8, 32], N in [2, 8]):
    exact ties, sparse/all-dead/1-alive rows, zero-variance coins, zero-OI worlds, extreme spikes."""
    rng = np.random.default_rng(5005)
    for case_i in range(16):
        T = int(rng.choice([8, 13, 21, 32]))
        N = int(rng.choice([2, 3, 5, 8]))
        pre_oos = int(rng.integers(0, max(T // 3, 1)))
        ts = pd.date_range('2025-08-01', periods=T, freq='4h')

        alive = rng.uniform(size=(T, N)) > float(rng.uniform(0.0, 0.35))
        # Inject adversarial rows: all-dead, 1-alive, 2-alive
        if T >= 6:
            alive[2, :] = False
            alive[3, :] = False
            alive[3, 0] = True
            if N >= 2:
                alive[4, :] = False
                alive[4, :2] = True

        ret1 = (rng.normal(0.0, 0.04, size=(T, N)) * alive).astype(np.float32)
        if N >= 2:
            # Exact ties & zero-variance coin stress
            ret1[:, 1] = ret1[:, 0] if (case_i % 3 == 0) else 0.0
        # Extreme spike bar
        ret1[T // 2] = np.where(alive[T // 2], rng.choice([-0.35, 0.35], size=N), 0.0).astype(np.float32)

        funding = (rng.normal(0.0, 0.001, size=(T, N)) * alive).astype(np.float32)
        vol_ref = np.clip(np.abs(rng.normal(0.02, 0.015, size=(T, N))), 0.005, 0.20).astype(np.float32)
        v6 = np.clip(vol_ref * rng.uniform(0.5, 3.0, size=(T, N)), 0.005, 0.40).astype(np.float32)
        X_odd = (rng.normal(0.0, 0.8, size=(T, N, 40)) * alive[:, :, None]).astype(np.float32)
        X_even = (rng.uniform(0.0, 1.2, size=(T, N, 24)) * alive[:, :, None]).astype(np.float32)
        if case_i % 2 == 0:
            # Missing OI/LSR outage world
            X_odd[:, :, 30:35] = 0.0
            X_even[:, :, 7:10] = 0.0

        bundle = CryptoMarketBundle(
            timestamps=ts, symbols=[f'Z{j}USDT' for j in range(N)], btc_idx=-1 if (case_i % 2 == 0) else 0,
            alive=alive, ret1=ret1, funding=funding, vol_ref=vol_ref, v6=v6,
            btc_beta=np.ones((T, N), dtype=np.float32),
            cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32) * (0.02 ** 2), (T, N, N)).copy(),
            X_odd=X_odd, X_even=X_even, data_sha256=f'fuzz_{case_i}',
        )

        # Intentionally stressed raw pillar weights (heavy net bias, large caps)
        pillars = {}
        for pk in ('momentum', 'carry', 'basis'):
            w = np.zeros((T, N), dtype=np.float32)
            raw = rng.normal(0.05, 0.14, size=(T - pre_oos, N))
            w[pre_oos:] = (raw * alive[pre_oos:]).astype(np.float32)
            pillars[pk] = w

        ezc = bool(case_i % 2 == 1)
        cfg = MomentumCrashShieldConfig(
            hazard_knee=float(rng.choice([0.05, 0.15, 0.25])),
            squeeze_knee=float(rng.choice([0.05, 0.20])),
            scale_floor=float(rng.choice([0.45, 0.65, 1.0])),
            mom_subspace_floor=float(rng.choice([0.15, 0.40, 1.0])),
            carry_subspace_floor=float(rng.choice([0.25, 0.50, 1.0])),
            enable_dual_subspace=bool(case_i % 3 != 0),
            rebalance_bars=int(rng.choice([1, 2, 3])),
            ema_alpha=float(rng.choice([0.6, 1.0])),
            deadband=float(rng.choice([0.0, 0.005])),
            extra_signal_lag=int(rng.choice([0, 1])),
            comom_chunk_size=int(rng.choice([4, 8, 64])),
            max_net=0.0 if ezc else 0.05,
            exact_zero_center=ezc,
        )

        b_flip = _flip_bundle(bundle)
        p_flip = {k: (-v).astype(np.float32) for k, v in pillars.items()}

        # Mode A invariants
        wa1, da1 = apply_momentum_crash_pillar_rotation(bundle, pillars, cfg=cfg)
        wa2, _ = apply_momentum_crash_pillar_rotation(b_flip, p_flip, cfg=cfg)
        assert np.all(np.isfinite(wa1)), case_i
        assert float(np.max(np.abs(wa1 + wa2))) == 0.0, f'ModeA sign-odd fail case={case_i}'
        assert float(np.max(da1['total_alloc'])) <= 1.0 + 1e-6, case_i
        assert float(np.max(da1['hazard_panel'].scale_mult)) <= 1.0 + 1e-6, case_i
        assert float(np.max(np.abs(wa1))) <= 0.18 + 1e-6, case_i
        assert float(np.max(np.sum(np.abs(wa1), axis=1))) <= 2.0 + 1e-6, case_i
        lim_net = 1e-5 if ezc else 0.05 + 1e-6
        assert float(np.max(np.abs(np.sum(wa1, axis=1)))) <= lim_net, case_i
        if np.any(~alive):
            assert float(np.max(np.abs(wa1[~alive]))) == 0.0, case_i
        if pre_oos > 0:
            assert float(np.max(np.abs(wa1[:pre_oos]))) == 0.0, case_i

        # Mode B invariants on C0-projected input (including strict L1 non-expansion)
        w_c0 = np.stack([
            project_c0_heavy_side_shield_np(pillars['momentum'][t], alive[t], exact_zero_center=ezc)
            for t in range(T)
        ], axis=0).astype(np.float32)
        wb1, db1 = apply_momentum_crash_shield_single(bundle, w_c0, cfg=cfg)
        wb2, _ = apply_momentum_crash_shield_single(b_flip, (-w_c0).astype(np.float32), cfg=cfg)
        assert np.all(np.isfinite(wb1)), case_i
        assert float(np.max(np.abs(wb1 + wb2))) == 0.0, f'ModeB sign-odd fail case={case_i}'
        assert np.all(np.sum(np.abs(wb1), axis=1) <= np.sum(np.abs(w_c0), axis=1) + 1e-5), case_i
        assert float(np.max(np.abs(np.sum(wb1, axis=1)))) <= lim_net, case_i

        # Exact prefix causality at t0
        t0 = max(2, T // 2)
        b_c = copy.deepcopy(bundle)
        b_c.ret1[t0:] = -0.28
        b_c.X_odd[t0:] = 2.5
        b_c.X_even[t0:] = 4.0
        p_c = {k: v.copy() for k, v in pillars.items()}
        for k in p_c:
            p_c[k][t0:] = 0.14
        wa_c, _ = apply_momentum_crash_pillar_rotation(b_c, p_c, cfg=cfg)
        assert float(np.max(np.abs(wa1[:t0] - wa_c[:t0]))) == 0.0, f'ModeA caus fail case={case_i}'
