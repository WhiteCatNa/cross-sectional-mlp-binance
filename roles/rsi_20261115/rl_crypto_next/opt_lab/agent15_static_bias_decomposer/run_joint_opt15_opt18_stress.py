"""Lightweight Joint Opt-15 x Opt-18 Live Composition Synthetic Stress (`T=64, N=8`, `< 0.3s`).

Strictly obeys Cloud Rule V4: ZERO historical bundle loads on Mac.
Evaluates the real `Opt-18` `ScaleDownTailShield` standalone vs wrapped inside `Opt-15`'s
`StaticDriftShieldedRiskWrapper` across static-drift, mixed, and pure dynamic crash regimes.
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
    audit_risk_layer_inflation_np,
    audit_static_vs_dynamic_np,
    shield_risk_layer_np,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield import (
    TailShieldConfig,
    apply_scale_down_tail_shield,
)


def run_joint_stress() -> dict[str, Any]:
    t0 = time.perf_counter()
    T, N = 64, 8
    rng = np.random.default_rng(15182026)
    alive = np.ones((T, N), dtype=bool)

    c = np.array([0.10, 0.08, 0.06, 0.04, -0.04, -0.06, -0.08, -0.10], dtype=np.float64)
    W_static = np.broadcast_to(c[None, :], (T, N)).copy()

    t_grid = np.arange(T, dtype=np.float64)[:, None]
    phases = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)[None, :]
    W_dyn = 0.075 * np.sin(2.0 * np.pi * t_grid / 8.0 + phases)
    W_dyn -= np.mean(W_dyn, axis=1, keepdims=True)
    W_mixed = 0.55 * W_static + 0.85 * W_dyn

    # Calm-to-crash regime (bars 20..30 and 46..54 have volatility spikes + drawdown shocks)
    storm = np.zeros(T, dtype=bool)
    storm[20:30] = True
    storm[46:54] = True
    vol_ref = np.full((T, N), 0.010, dtype=np.float64)
    shock_vol = np.where(storm, 0.060, 0.008)[:, None]
    noise = rng.normal(0.0, 1.0, size=(T, N)) * shock_vol
    static_drift = np.where(storm[:, None], -0.008 * np.sign(c)[None, :], 0.005 * np.sign(c)[None, :])
    dyn_alpha = np.where(storm[:, None], -0.025 * W_dyn, 0.045 * W_dyn)
    funding = np.broadcast_to((-0.0003 * np.sign(c))[None, :], (T, N)).copy()

    tcfg = TailShieldConfig()
    aud_cfg = StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, min_obs=1)
    scfg = StaticDriftShieldConfig(
        placement='sandwich',
        pre_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.65, mode='coin_aligned_cap'),
        post_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.45, mode='orthogonal_aligned'),
        use_dir_energy_gate=True,
        dir_halflife=10.0,
        dir_lag=1,
        e_floor=0.05,
        e_knee=0.35,
    )

    cases = [
        ('J1_Pure_Static_Under_Opt18', W_static, static_drift + noise),
        ('J2_Mixed_50_50_Under_Opt18', W_mixed, 0.65 * static_drift + dyn_alpha + noise),
        ('J3_Pure_Dynamic_Under_Opt18', W_dyn, dyn_alpha + 0.6 * noise),
    ]
    rows: list[dict[str, Any]] = []
    for name, W_in, r_env in cases:
        w_opt18, d18 = apply_scale_down_tail_shield(
            W_in, r_env, vol_ref, alive, funding=funding, cfg=tcfg, return_diagnostics=True
        )
        w_joint, d_joint = shield_risk_layer_np(
            W_in,
            lambda w, r=r_env: apply_scale_down_tail_shield(w, r, vol_ref, alive, funding=funding, cfg=tcfg),
            alive=alive,
            shield_cfg=scfg,
        )
        a_raw = audit_static_vs_dynamic_np(W_in, r_env, funding=funding, vol_ref=vol_ref, alive=alive, cfg=aud_cfg)
        a_18 = audit_static_vs_dynamic_np(w_opt18, r_env, funding=funding, vol_ref=vol_ref, alive=alive, cfg=aud_cfg)
        a_jt = audit_static_vs_dynamic_np(w_joint, r_env, funding=funding, vol_ref=vol_ref, alive=alive, cfg=aud_cfg)
        inf_18 = audit_risk_layer_inflation_np(W_in, w_opt18, r_env, funding=funding, vol_ref=vol_ref, alive=alive, cfg=aud_cfg)

        rows.append({
            'case': name,
            'opt18_min_scale': round(float(np.min(d18['scale'])), 4),
            'opt18_mean_scale': round(float(np.mean(d18['scale'])), 4),
            'raw': {
                'sr_1x': round(a_raw['standalone_components']['total']['sr_1x'], 3),
                'mdd_1x_pct': round(a_raw['standalone_components']['total']['mdd_1x'] * 100.0, 2),
                'static_ret_frac': round(a_raw['return_decomposition']['static_return_fraction_signed'], 4),
                'e_dir': round(a_raw['weight_geometry']['mean_dir_dynamic_energy'], 4),
            },
            'opt18_alone': {
                'sr_1x': round(a_18['standalone_components']['total']['sr_1x'], 3),
                'mdd_1x_pct': round(a_18['standalone_components']['total']['mdd_1x'] * 100.0, 2),
                'delta_sr_0x': round(inf_18['delta_sr_0x'], 3),
                'static_inflation_share': round(inf_18['static_plus_aligned_scale_inflation_share'], 4),
                'static_drift_inflation_flag': bool(inf_18['static_drift_inflation_flag']),
            },
            'opt15_plus_opt18_joint': {
                'sr_1x': round(a_jt['standalone_components']['total']['sr_1x'], 3),
                'mdd_1x_pct': round(a_jt['standalone_components']['total']['mdd_1x'] * 100.0, 2),
                'max_abs_w': round(float(np.max(np.abs(w_joint))), 6),
                'static_ret_frac': round(a_jt['return_decomposition']['static_return_fraction_signed'], 4),
                'sr_contrib_pure_timing': round(a_jt['sharpe_contribution']['sr_contrib_pure_timing'], 3),
                'mean_dir_gate': round(d_joint['mean_dir_gate'], 4),
                'c0_pass': bool(d_joint['c0_audit']['c0_pass']),
            },
        })

    return {
        'round': 3,
        'synthetic_shape': [T, N],
        'elapsed_sec': round(time.perf_counter() - t0, 4),
        'joint_cases': rows,
    }


if __name__ == '__main__':
    rep = run_joint_stress()
    out_p = Path(__file__).resolve().parent / 'ROUND_3_JOINT_STRESS_REPORT.json'
    out_p.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(json.dumps(rep, indent=2))
