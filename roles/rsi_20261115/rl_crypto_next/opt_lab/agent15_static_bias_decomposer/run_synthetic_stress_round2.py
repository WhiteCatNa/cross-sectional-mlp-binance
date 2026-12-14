"""Lightweight 5-Archetype Synthetic Stress Benchmark (`T=64, N=8`, `< 0.5s`) for Opt-15 Round 2.

Strictly obeys Cloud Rule V4: ZERO historical bundle loads, tiny synthetic tensors only.
Quantifies:
  - A1: Pure Static Coin Drift (`W = c`)
  - A2: Pro-Cyclical Vol-Target Static Drift (`W = m_t * c`, calm 1.8x / storm 0.2x)
  - A3: Scale-Down-Only Shielded Static Drift (`W = s_t * c`, calm 1.0x / storm 0.25x)
  - A4: Mixed Portfolio (50% Static Drift + 50% Dynamic Timing) under Vol-Targeting Risk Layer
  - A5: Pure Orthogonal Dynamic Timing (`E_dir ~ 1.0`) under Vol-Targeting Risk Layer
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent15_static_bias_decomposer.static_bias_neutralizer import (
    StaticBiasConfig,
    StaticDriftShieldConfig,
    apply_causal_static_shrinkage_np,
    audit_risk_layer_inflation_np,
    audit_static_vs_dynamic_np,
    shield_risk_layer_np,
)


def run_5_archetype_synthetic_stress() -> dict[str, Any]:
    t0 = time.perf_counter()
    T, N = 64, 8
    rng = np.random.default_rng(152026)

    c = np.array([0.10, 0.08, 0.06, 0.04, -0.04, -0.06, -0.08, -0.10], dtype=np.float64)
    W_static = np.broadcast_to(c[None, :], (T, N)).copy()

    # Pure orthogonal dynamic rotation (zero static drift)
    t_grid = np.arange(T, dtype=np.float64)[:, None]
    phases = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)[None, :]
    W_dyn = 0.075 * np.sin(2.0 * np.pi * t_grid / 8.0 + phases)
    W_dyn -= np.mean(W_dyn, axis=1, keepdims=True)

    # 2-regime market returns with calm vs storm vol + static drift + dynamic timing alpha
    storm = np.zeros(T, dtype=bool)
    storm[16:28] = True
    storm[44:54] = True
    vol_regime = np.where(storm, 0.055, 0.008)[:, None]
    noise = rng.normal(0.0, 1.0, size=(T, N)) * vol_regime
    static_drift = np.where(storm[:, None], -0.004 * np.sign(c)[None, :], 0.006 * np.sign(c)[None, :])
    dyn_alpha = 0.040 * W_dyn
    funding = np.broadcast_to((-0.0004 * np.sign(c))[None, :], (T, N)).copy()  # static carry aligns with c
    vol_ref = np.broadcast_to(vol_regime, (T, N)).copy()

    ret_static_env = static_drift + noise
    ret_mixed_env = 0.65 * static_drift + dyn_alpha + noise
    ret_dyn_env = dyn_alpha + 0.5 * noise

    # Risk multipliers
    m_vt = np.where(storm, 0.20, 1.80)[:, None]       # pro-cyclical vol-targeting
    s_down = np.where(storm, 0.25, 1.00)[:, None]     # scale-down-only shield
    vt_fn = lambda w: w * m_vt
    sd_fn = lambda w: w * s_down

    aud_cfg = StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, min_obs=1)
    shield_cfg = StaticDriftShieldConfig(
        placement='sandwich',
        pre_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.75, mode='coin_aligned_cap'),
        post_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.50, mode='orthogonal_aligned'),
        use_dir_energy_gate=True,
        dir_halflife=10.0,
        dir_lag=1,
        e_floor=0.05,
        e_knee=0.35,
    )
    orth_full_cfg = StaticBiasConfig(
        estimator='ewma', halflife=10.0, lag=1, shrink_strength=1.0, mode='orthogonal_aligned', apply_c0=True
    )

    def _summarize(name: str, W_raw: np.ndarray, W_risk: np.ndarray, W_shielded: np.ndarray, r: np.ndarray) -> dict[str, Any]:
        a_raw = audit_static_vs_dynamic_np(W_raw, r, funding=funding, vol_ref=vol_ref, cfg=aud_cfg)
        a_risk = audit_static_vs_dynamic_np(W_risk, r, funding=funding, vol_ref=vol_ref, cfg=aud_cfg)
        a_sh = audit_static_vs_dynamic_np(W_shielded, r, funding=funding, vol_ref=vol_ref, cfg=aud_cfg)
        inf = audit_risk_layer_inflation_np(W_raw, W_risk, r, funding=funding, vol_ref=vol_ref, cfg=aud_cfg)
        return {
            'archetype': name,
            'raw': {
                'sr_0x': round(a_raw['sharpe_contribution']['sr_0x_total'], 3),
                'sr_1x': round(a_raw['standalone_components']['total']['sr_1x'], 3),
                'static_ret_frac': round(a_raw['return_decomposition']['static_return_fraction_signed'], 4),
                'net1_static_frac': round(a_raw['shapley_net_attribution']['net1_static_fraction_signed'], 4),
                'ortho_ret_frac': round(a_raw['return_decomposition']['ortho_return_fraction_signed'], 4),
                'e_dir': round(a_raw['weight_geometry']['mean_dir_dynamic_energy'], 4),
            },
            'unshielded_risk': {
                'sr_0x': round(a_risk['sharpe_contribution']['sr_0x_total'], 3),
                'sr_1x': round(a_risk['standalone_components']['total']['sr_1x'], 3),
                'delta_sr_0x': round(inf['delta_sr_0x'], 3),
                'placebo_static_sr_lift_0x': round(inf['placebo_static_sr_lift_0x'], 3),
                'static_inflation_share': round(inf['static_plus_aligned_scale_inflation_share'], 4),
                'static_drift_inflation_flag': bool(inf['static_drift_inflation_flag']),
                'e_dir': round(a_risk['weight_geometry']['mean_dir_dynamic_energy'], 4),
            },
            'shielded_risk': {
                'sr_0x': round(a_sh['sharpe_contribution']['sr_0x_total'], 3),
                'sr_1x': round(a_sh['standalone_components']['total']['sr_1x'], 3),
                'max_abs_w': round(float(np.max(np.abs(W_shielded))), 6),
                'mean_gross': round(a_sh['standalone_components']['total']['mean_gross'], 4),
                'static_ret_frac': round(a_sh['return_decomposition']['static_return_fraction_signed'], 4),
                'sr_contrib_pure_timing': round(a_sh['sharpe_contribution']['sr_contrib_pure_timing'], 3),
                'c0_pass': bool(a_sh['c0_audit']['c0_pass']),
            },
        }

    # A1: Pure static coin drift (no risk layer vs full orthogonal neutralization)
    w_a1_neut, _ = apply_causal_static_shrinkage_np(W_static, cfg=orth_full_cfg)
    a1 = _summarize('A1_Pure_Static_Drift', W_static, W_static, w_a1_neut, ret_static_env)

    # A2: Pro-cyclical VT on pure static drift
    w_a2_risk = vt_fn(W_static)
    w_a2_sh, _ = shield_risk_layer_np(W_static, vt_fn, shield_cfg=shield_cfg)
    a2 = _summarize('A2_VolTarget_Static_Drift', W_static, w_a2_risk, w_a2_sh, ret_static_env)

    # A3: Scale-down-only shield on pure static drift (shows even scale-down-only inflates static SR unless Opt-15 shields!)
    w_a3_risk = sd_fn(W_static)
    w_a3_sh, _ = shield_risk_layer_np(W_static, sd_fn, shield_cfg=shield_cfg)
    a3 = _summarize('A3_ScaleDownOnly_Static_Drift', W_static, w_a3_risk, w_a3_sh, ret_static_env)

    # A4: Mixed 50% static + 50% dynamic under VT risk layer
    W_mixed = 0.55 * W_static + 0.85 * W_dyn
    w_a4_risk = vt_fn(W_mixed)
    w_a4_sh, _ = shield_risk_layer_np(W_mixed, vt_fn, shield_cfg=shield_cfg)
    a4 = _summarize('A4_Mixed_Static_Plus_Dynamic_VT', W_mixed, w_a4_risk, w_a4_sh, ret_mixed_env)

    # A5: Pure orthogonal dynamic timing under VT risk layer
    w_a5_risk = vt_fn(W_dyn)
    w_a5_sh, _ = shield_risk_layer_np(W_dyn, vt_fn, shield_cfg=shield_cfg)
    a5 = _summarize('A5_Pure_Dynamic_Timing_VT', W_dyn, w_a5_risk, w_a5_sh, ret_dyn_env)

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        'round': 2,
        'synthetic_shape': [T, N],
        'elapsed_sec': elapsed,
        'archetypes': [a1, a2, a3, a4, a5],
    }


if __name__ == '__main__':
    rep = run_5_archetype_synthetic_stress()
    out_p = Path(__file__).resolve().parent / 'ROUND_2_SYNTHETIC_REPORT.json'
    out_p.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(json.dumps(rep, indent=2))
