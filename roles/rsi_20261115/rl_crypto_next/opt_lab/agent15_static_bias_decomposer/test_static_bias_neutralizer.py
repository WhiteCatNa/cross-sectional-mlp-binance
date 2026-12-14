"""Lightweight synthetic unit test suite (`T <= 64, N <= 8`, `< 2s`) for Opt-15.

Strictly obeys Cloud Rule V4: ZERO historical bundle loads, ZERO heavy compute on Mac.
Verifies exact `0.00e+00` prefix causality, sign-odd symmetry, constant-weight zero-output,
hard C0 preservation, coin-permutation equivariance, online-vs-batch parity, autograd safety,
and risk-layer static-drift Sharpe inflation detection & neutralization.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent15_static_bias_decomposer.static_bias_neutralizer import (
    CausalStaticBiasRegularizer,
    CausalStaticBiasShrinkageLayer,
    StaticBiasConfig,
    StaticDriftShieldConfig,
    StaticDriftShieldedRiskWrapper,
    apply_causal_static_shrinkage_np,
    apply_static_bias_neutralizer_causal,
    audit_multi_horizon_spectrum_np,
    audit_risk_layer_inflation_np,
    audit_static_vs_dynamic_np,
    check_c0_compliance_np,
    compute_directional_dynamic_energy_np,
    compute_directional_dynamic_energy_torch,
    estimate_causal_static_bias_np,
    init_dir_energy_state,
    neutralize_static_bias_causal,
    shield_risk_layer_np,
    step_directional_dynamic_energy_torch,
)

SPEC_PATH = Path(__file__).resolve().parent / 'colab_bench_spec.json'


def _make_synthetic_weights(
    T: int = 64,
    N: int = 8,
    seed: int = 1501,
    pre_oos: int = 6,
    dtype: np.dtype = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.09, size=(T, N))
    static_tilt = np.linspace(-0.08, 0.08, N)
    W = W + static_tilt[None, :]
    alive = np.ones((T, N), dtype=bool)
    alive[:10, 0] = False  # staggered listing
    alive[45:, 7] = False  # delisting
    W[~alive] = 0.0
    if pre_oos > 0:
        W[:pre_oos, :] = 0.0
    oos_mask = np.ones(T, dtype=bool)
    if pre_oos > 0:
        oos_mask[:pre_oos] = False
    return W.astype(dtype), alive, oos_mask


def test_exact_prefix_causality_all_estimators_modes_lags() -> None:
    """Verify exact `0.00e+00` prefix causality across all estimators, modes, and lags (NP & Torch)."""
    T, N = 64, 8
    W, alive, _ = _make_synthetic_weights(T=T, N=N, seed=101, pre_oos=4, dtype=np.float64)
    rng = np.random.default_rng(777)

    # Full matrix of (estimator, mode, lag)
    for estimator in ('ewma', 'sma', 'expanding', 'multi_ewma'):
        for mode in ('additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive'):
            for lag in (1, 2):
                cfg = StaticBiasConfig(
                    estimator=estimator,
                    halflife=8.0,
                    halflives=(5.0, 16.0),
                    multi_weights=(0.4, 0.6),
                    window=10,
                    lag=lag,
                    min_obs=1,
                    shrink_strength=0.85,
                    mode=mode,
                    apply_c0=True,
                )
                bias_base = estimate_causal_static_bias_np(W, alive=alive, cfg=cfg)
                w_out_base, _ = apply_causal_static_shrinkage_np(W, alive=alive, cfg=cfg)

                t0 = 29
                W_corr = W.copy()
                alive_corr = alive.copy()
                W_corr[t0:] = rng.normal(0.0, 50.0, size=(T - t0, N))
                alive_corr[t0:] = rng.random((T - t0, N)) > 0.25

                w_out_corr, _ = apply_causal_static_shrinkage_np(W_corr, alive=alive_corr, cfg=cfg)
                assert float(np.max(np.abs(w_out_corr[:t0] - w_out_base[:t0]))) == 0.0

                # Strict lag boundary: corrupting W[t0:] leaves w_static[:t0 + lag] exact 0.00e+00!
                W_corr2 = W.copy()
                W_corr2[t0:] = W_corr2[t0:] * 13.7 + 1.25
                W_corr2[~alive] = 0.0
                bias_corr2 = estimate_causal_static_bias_np(W_corr2, alive=alive, cfg=cfg)
                assert float(np.max(np.abs(bias_corr2.w_static[: t0 + lag] - bias_base.w_static[: t0 + lag]))) == 0.0

    # PyTorch causality check on all 4 estimators & 4 modes at multiple cut points (T=64, N=8)
    Wt = torch.from_numpy(W)
    at = torch.from_numpy(alive)
    for estimator, mode in (
        ('ewma', 'additive'),
        ('sma', 'coin_aligned_cap'),
        ('expanding', 'orthogonal_aligned'),
        ('multi_ewma', 'adaptive'),
    ):
        cfg = StaticBiasConfig(estimator=estimator, halflife=8.0, window=10, lag=2, mode=mode, shrink_strength=0.8)
        layer = CausalStaticBiasShrinkageLayer(cfg)
        base_t = layer(Wt, alive=at)
        for t0 in (6, 24, 48):
            Wc = W.copy()
            Wc[t0:] = rng.normal(0.0, 40.0, size=(T - t0, N))
            corr_t = layer(torch.from_numpy(Wc), alive=at)
            assert float(torch.max(torch.abs(corr_t[:t0] - base_t[:t0])).item()) == 0.0


def test_exact_sign_odd_symmetry_fp32_and_fp64() -> None:
    """Verify exact `0.00e+00` sign-odd symmetry across FP32/FP64, estimators, modes, and C0 projections."""
    for np_dtype in (np.float32, np.float64):
        W, alive, _ = _make_synthetic_weights(T=32, N=8, seed=202, pre_oos=4, dtype=np_dtype)
        Wt = torch.from_numpy(W)
        at = torch.from_numpy(alive)
        for estimator in ('ewma', 'sma', 'expanding', 'multi_ewma'):
            for mode in ('additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive'):
                net_proj = 'heavy_side' if mode in ('additive', 'orthogonal_aligned') else 'uniform'
                exact_zc = estimator in ('sma', 'multi_ewma')
                cfg = StaticBiasConfig(
                    estimator=estimator,
                    halflife=8.0,
                    halflives=(5.0, 14.0),
                    window=8,
                    lag=1,
                    shrink_strength=0.75,
                    mode=mode,
                    apply_c0=True,
                    exact_zero_center=exact_zc,
                    net_projection=net_proj,
                )
                b_pos = estimate_causal_static_bias_np(W, alive=alive, cfg=cfg)
                b_neg = estimate_causal_static_bias_np(-W, alive=alive, cfg=cfg)
                assert float(np.max(np.abs(b_pos.w_static + b_neg.w_static))) == 0.0
                assert float(np.max(np.abs(b_pos.persistence_rho - b_neg.persistence_rho))) == 0.0

                w_pos, _ = apply_causal_static_shrinkage_np(W, alive=alive, cfg=cfg)
                w_neg, _ = apply_causal_static_shrinkage_np(-W, alive=alive, cfg=cfg)
                assert float(np.max(np.abs(w_pos + w_neg))) == 0.0

                layer = CausalStaticBiasShrinkageLayer(cfg)
                wt_pos = layer(Wt, alive=at)
                wt_neg = layer(-Wt, alive=at)
                assert float(torch.max(torch.abs(wt_pos + wt_neg)).item()) == 0.0


def test_exact_zero_output_on_constant_weight_portfolios() -> None:
    """Verify exact `0.00e+00` output on constant-weight synthetic portfolios (`T=64, N=8`)."""
    T, N = 64, 8
    for np_dtype in (np.float32, np.float64):
        const_vec = np.array([0.12, -0.10, 0.07, -0.09, 0.05, -0.05, 0.03, -0.03], dtype=np_dtype)
        W_const = np.broadcast_to(const_vec[None, :], (T, N)).copy()
        alive_full = np.ones((T, N), dtype=bool)

        # Also test staggered listing + delisting + pre-OOS zero prefix
        alive_staggered = np.ones((T, N), dtype=bool)
        alive_staggered[:12, 0] = False
        alive_staggered[50:, 3] = False
        W_masked = W_const.copy()
        W_masked[:5, :] = 0.0
        W_masked[~alive_staggered] = 0.0

        for estimator in ('ewma', 'sma', 'expanding', 'multi_ewma'):
            # Use T=64 for recurrent estimators and T=24 for O(T*W) SMA to keep Mac test suite < 2s
            sl = slice(0, 24) if estimator == 'sma' else slice(0, T)
            for mode in ('additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive'):
                cfg = StaticBiasConfig(
                    estimator=estimator,
                    halflife=9.0,
                    halflives=(4.0, 15.0),
                    multi_weights=(0.35, 0.65),
                    window=8,
                    lag=1,
                    min_obs=1,
                    shrink_strength=1.0,
                    mode=mode,
                    cold_start_mode='shrink_to_zero',
                    rho_free=0.25,
                    apply_c0=True,
                )
                layer = CausalStaticBiasShrinkageLayer(cfg)
                for W_case, al_case in ((W_const[sl], alive_full[sl]), (W_masked[sl], alive_staggered[sl])):
                    w_out_np, diag = apply_causal_static_shrinkage_np(W_case, alive=al_case, cfg=cfg)
                    assert float(np.max(np.abs(w_out_np))) == 0.0
                    assert diag['c0_audit']['c0_pass']
                    w_out_t = layer(torch.from_numpy(W_case), alive=torch.from_numpy(al_case))
                    assert float(torch.max(torch.abs(w_out_t)).item()) == 0.0

        # Exact identity at shrink_strength = 0.0
        cfg_id = StaticBiasConfig(estimator='ewma', shrink_strength=0.0, mode='additive', apply_c0=False)
        w_id, _ = apply_causal_static_shrinkage_np(W_const, cfg=cfg_id)
        assert float(np.max(np.abs(w_id - W_const))) == 0.0


def test_risk_layer_static_drift_inflation_detection_and_neutralization() -> None:
    """Verify audit catches risk-layer Sharpe inflation on static coin drift and shrinkage kills it."""
    T, N = 64, 8
    rng = np.random.default_rng(1515)

    c = np.array([0.10, 0.08, 0.06, 0.04, -0.04, -0.06, -0.08, -0.10], dtype=np.float64)
    W_base = np.broadcast_to(c[None, :], (T, N)).copy()

    storm = np.zeros(T, dtype=bool)
    storm[16:28] = True
    storm[44:54] = True
    vol_regime = np.where(storm, 0.06, 0.008)[:, None]
    drift = np.where(storm[:, None], -0.004 * np.sign(c)[None, :], 0.006 * np.sign(c)[None, :])
    ret = drift + rng.normal(0.0, 1.0, size=(T, N)) * vol_regime

    # Risk layer scales a 100% STATIC coin vector UP in calm bars (1.8x) and DOWN in storm bars (0.2x)
    m_t = np.where(storm, 0.20, 1.80)[:, None]
    W_risk = W_base * m_t

    cfg_aud = StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, min_obs=1)
    inf_rep = audit_risk_layer_inflation_np(W_base, W_risk, ret, cfg=cfg_aud)

    assert inf_rep['delta_sr_0x'] > 1.0
    assert inf_rep['placebo_static_sr_lift_0x'] > 1.0
    assert inf_rep['static_drift_inflation_flag'] is True
    assert abs(inf_rep['risk_summary']['ortho_ret_frac_signed']) < 1e-12

    # Orthogonal-aligned shrinkage annihilates risk-scaled static drift completely!
    cfg_orth = StaticBiasConfig(
        estimator='ewma',
        halflife=10.0,
        lag=1,
        min_obs=1,
        shrink_strength=1.0,
        mode='orthogonal_aligned',
        cold_start_mode='shrink_to_zero',
        apply_c0=True,
    )
    w_neut, _ = apply_causal_static_shrinkage_np(W_risk, cfg=cfg_orth)
    assert float(np.max(np.abs(w_neut))) < 1e-12

    # Genuine orthogonal dynamic timing is preserved and accurately attributed!
    t_grid = np.arange(T, dtype=np.float64)[:, None]
    phases = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)[None, :]
    W_dyn_true = 0.08 * np.sin(2.0 * np.pi * t_grid / 8.0 + phases)
    W_dyn_true -= np.mean(W_dyn_true, axis=1, keepdims=True)
    ret_dyn = 0.025 * W_dyn_true + rng.normal(0.0, 0.005, size=(T, N))
    aud_dyn = audit_static_vs_dynamic_np(W_dyn_true, ret_dyn, cfg=cfg_aud)
    assert aud_dyn['return_decomposition']['dyn_return_fraction_signed'] > 0.85
    assert aud_dyn['sharpe_contribution']['sr_contrib_pure_timing'] > 0.70 * aud_dyn['sharpe_contribution']['sr_0x_total']
    w_dyn_neut, _ = apply_causal_static_shrinkage_np(W_dyn_true, cfg=cfg_orth)
    assert float(np.mean(np.sum(np.abs(w_dyn_neut), axis=1))) > 0.75 * float(np.mean(np.sum(np.abs(W_dyn_true), axis=1)))


def test_exact_audit_accounting_identities() -> None:
    """Verify exact 2-way & 3-way return, Sharpe-contribution, and Euler variance identities."""
    T, N = 64, 8
    W, alive, oos_mask = _make_synthetic_weights(T=T, N=N, seed=303, pre_oos=4, dtype=np.float64)
    rng = np.random.default_rng(404)
    ret = rng.normal(0.0005, 0.02, size=(T, N))
    funding = rng.normal(0.0001, 0.0003, size=(T, N))
    vol_ref = np.full((T, N), 0.02, dtype=np.float64)

    cfg = StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, min_obs=1)
    aud = audit_static_vs_dynamic_np(
        W, ret, funding=funding, vol_ref=vol_ref, alive=alive,
        cfg=cfg, eval_mask=oos_mask,
    )

    res = aud['identity_residuals']
    assert res['max_weight_resid_2way'] < 1e-15
    assert res['max_weight_resid_3way'] < 1e-14
    assert res['max_ret_resid_2way'] < 1e-14
    assert res['max_ret_resid_3way'] < 1e-14

    rd = aud['return_decomposition']
    assert abs((rd['static_return_fraction_signed'] + rd['dyn_return_fraction_signed']) - 1.0) < 1e-12
    assert abs((rd['static_return_fraction_signed'] + rd['scale_return_fraction_signed'] + rd['ortho_return_fraction_signed']) - 1.0) < 1e-12
    assert abs((rd['static_return_fraction_abs'] + rd['dyn_return_fraction_abs']) - 1.0) < 1e-12
    assert abs((rd['static_3way_fraction_abs'] + rd['scale_3way_fraction_abs'] + rd['ortho_3way_fraction_abs']) - 1.0) < 1e-12

    sc = aud['sharpe_contribution']
    assert abs((sc['sr_contrib_unready'] + sc['sr_contrib_static'] + sc['sr_contrib_dyn']) - sc['sr_0x_total']) < 1e-12
    assert abs((sc['sr_contrib_unready'] + sc['sr_contrib_static'] + sc['sr_contrib_scale'] + sc['sr_contrib_ortho']) - sc['sr_0x_total']) < 1e-12
    assert abs((sc['sr_contrib_unready'] + sc['sr_contrib_static_plus_aligned_scale'] + sc['sr_contrib_pure_timing']) - sc['sr_0x_total']) < 1e-12

    va = aud['variance_attribution']
    assert abs((va['var_share_unready'] + va['var_share_static'] + va['var_share_dyn']) - 1.0) < 1e-12
    assert abs((va['var_share_unready'] + va['var_share_static'] + va['var_share_scale'] + va['var_share_ortho']) - 1.0) < 1e-12


def test_hard_c0_compliance_and_coin_permutation_equivariance() -> None:
    T, N = 64, 8
    rng = np.random.default_rng(505)
    W = rng.normal(0.18, 0.35, size=(T, N))
    alive = np.ones((T, N), dtype=bool)
    alive[:10, 1] = False
    alive[40:, 6] = False
    W[:6, :] = 0.0
    W[~alive] = 0.0
    oos_mask = np.ones(T, dtype=bool)
    oos_mask[:6] = False
    perm = np.array([5, 2, 7, 0, 4, 1, 6, 3])

    for net_proj in ('heavy_side', 'uniform'):
        for exact_zc in (False, True):
            cfg = StaticBiasConfig(
                estimator='ewma',
                halflife=12.0,
                lag=1,
                shrink_strength=0.65,
                mode='additive',
                apply_c0=True,
                max_coin=0.18,
                max_net=0.05,
                max_gross=2.0,
                exact_zero_center=exact_zc,
                net_projection=net_proj,
            )
            w_out, _ = apply_causal_static_shrinkage_np(W, alive=alive, active_mask=oos_mask, cfg=cfg)
            c0 = check_c0_compliance_np(
                w_out,
                alive=alive,
                oos_mask=oos_mask,
                max_coin=0.18,
                max_net=0.0 if exact_zc else 0.05,
                max_gross=2.0,
            )
            assert c0['c0_pass'], f'C0 violation ({net_proj}/{exact_zc}): {c0}'
            assert c0['dead_coin_max_abs_w'] == 0.0
            assert c0['pre_oos_max_abs_w'] == 0.0

            w_perm_out, _ = apply_causal_static_shrinkage_np(
                W[:, perm], alive=alive[:, perm], active_mask=oos_mask, cfg=cfg
            )
            assert float(np.max(np.abs(w_perm_out - w_out[:, perm]))) < 1e-13


def test_numpy_torch_and_online_step_parity() -> None:
    T, N = 32, 8
    W, alive, _ = _make_synthetic_weights(T=T, N=N, seed=606, pre_oos=3, dtype=np.float64)
    Wt = torch.from_numpy(W).unsqueeze(0)
    at = torch.from_numpy(alive).unsqueeze(0)

    for estimator in ('ewma', 'expanding', 'multi_ewma'):
        for mode in ('additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive'):
            lag = 2 if estimator == 'multi_ewma' else 1
            cfg = StaticBiasConfig(
                estimator=estimator,
                halflife=7.0,
                halflives=(4.0, 12.0),
                lag=lag,
                min_obs=2,
                shrink_strength=0.70,
                mode=mode,
                apply_c0=True,
            )
            w_np, _ = apply_causal_static_shrinkage_np(W, alive=alive, cfg=cfg)
            layer = CausalStaticBiasShrinkageLayer(cfg)
            w_batch = layer(Wt, alive=at)
            assert float(np.max(np.abs(w_batch[0].numpy() - w_np))) < 1e-14

            state = layer.init_state(batch_size=1, num_coins=N, dtype=torch.float64)
            step_outs = []
            for t in range(T):
                w_t, state, _ = layer.step(Wt[:, t, :], state, alive_t=at[:, t, :])
                step_outs.append(w_t)
            w_online = torch.stack(step_outs, dim=1)
            assert float(torch.max(torch.abs(w_online - w_batch)).item()) == 0.0


def test_differentiable_gradients_and_sign_even_regularizer() -> None:
    """Verify NaN-free finite gradients across zero/constant/mixed coins & exact sign-even penalty."""
    T, N = 32, 8
    W_np, alive_np, _ = _make_synthetic_weights(T=T, N=N, seed=808, pre_oos=2, dtype=np.float32)
    W_np[2:, 2] = 0.07  # constant coin
    W_np[:, 5] = 0.0    # all-zero coin
    alive = torch.from_numpy(alive_np)

    for mode in ('additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive'):
        cfg = StaticBiasConfig(
            estimator='ewma',
            halflife=6.0,
            lag=1,
            min_obs=1,
            shrink_strength=0.80,
            mode=mode,
            apply_c0=True,
        )
        layer = CausalStaticBiasShrinkageLayer(cfg)
        reg = CausalStaticBiasRegularizer(cfg)

        W = torch.tensor(W_np, dtype=torch.float32, requires_grad=True)
        w_out = layer(W, alive=alive)
        loss_reg, _ = reg(W, alive=alive)
        loss = (w_out * w_out).mean() + loss_reg
        loss.backward()

        assert W.grad is not None
        assert torch.isfinite(W.grad).all()
        assert float(torch.abs(W.grad).max().item()) > 0.0

        with torch.no_grad():
            l_pos, c_pos = reg(W.detach(), alive=alive)
            l_neg, c_neg = reg(-W.detach(), alive=alive)
            assert float(torch.abs(l_pos - l_neg).item()) == 0.0
            for k in c_pos:
                assert float(torch.abs(c_pos[k] - c_neg[k]).item()) == 0.0


def test_config_validation_and_colab_spec_schema() -> None:
    with pytest.raises(ValueError, match='lag'):
        StaticBiasConfig(lag=0).validate()
    with pytest.raises(ValueError, match='shrink_strength'):
        StaticBiasConfig(shrink_strength=1.5).validate()
    with pytest.raises(ValueError, match='min_obs'):
        StaticBiasConfig(min_obs=0).validate()

    assert SPEC_PATH.is_file()
    spec = json.loads(SPEC_PATH.read_text(encoding='utf-8'))
    assert spec['compute_target'] == 'colab_cpu'
    assert spec['bundle']['oos_end'] == '2026-09-01'
    for ac in spec['audit_configs']:
        StaticBiasConfig(**ac['params']).validate()
    for gc in spec['shrinkage_grid']:
        StaticBiasConfig(**gc['params']).validate()
    StaticBiasConfig(**spec['post_shrink_audit_cfg']).validate()

    # Cross-verify Opt-16 Colab runner firewall, symbol resolution & CPU CLI extraction (lightweight)
    try:
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
            _extract_cpu_cli_commands,
            _extract_spec_symbol_refs,
            _resolve_dotted_ref,
            audit_spec_data_firewall,
        )
    except ImportError:
        return

    fw = audit_spec_data_firewall(spec, str(SPEC_PATH))
    assert fw['ok'], f'Opt-16 firewall issues: {fw["issues"]}'
    refs = _extract_spec_symbol_refs(spec)
    assert len(refs) >= 2
    for ref in refs:
        ok, detail = _resolve_dotted_ref('agent15_static_bias_decomposer', ref)
        assert ok, f'Opt-16 symbol ref failed: {ref} -> {detail}'
    cmds = _extract_cpu_cli_commands(spec, cuda_available=False)
    assert len(cmds) == 1, f'Expected exactly 1 CPU CLI command, got {cmds}'


def test_directional_dynamic_energy_scale_invariance_and_sign_evenness() -> None:
    """Verify E_dir is exact 0.0 on constant/risk-scaled static, ~1 on dynamic, causal & sign-even."""
    T, N = 64, 8
    rng = np.random.default_rng(2026)
    c = np.array([0.11, -0.09, 0.08, -0.07, 0.05, -0.05, 0.03, -0.06], dtype=np.float64)
    W_const = np.broadcast_to(c[None, :], (T, N)).copy()
    # Arbitrarily jumping positive scalar risk multiplier m_t in [0.15, 2.40]
    m_t = rng.uniform(0.15, 2.40, size=(T, 1))
    W_scaled_static = W_const * m_t

    # 1. Exact 0.0 on constant and exact 0.0 gate on risk-scaled static!
    res_c = compute_directional_dynamic_energy_np(W_const, halflife=10.0, lag=1)
    assert float(np.max(np.abs(res_c['dir_dynamic_energy']))) == 0.0
    assert float(np.max(np.abs(res_c['dir_gate']))) == 0.0

    res_s = compute_directional_dynamic_energy_np(W_scaled_static, halflife=10.0, lag=1, e_floor=0.05, e_knee=0.35)
    assert float(np.max(res_s['dir_dynamic_energy'])) < 1e-12
    assert float(np.max(np.abs(res_s['dir_gate']))) == 0.0

    # 2. High E_dir (~1.0) and full pass-through gate on orthogonal dynamic timing
    t_grid = np.arange(T, dtype=np.float64)[:, None]
    phases = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)[None, :]
    W_dyn = 0.08 * np.sin(2.0 * np.pi * t_grid / 8.0 + phases)
    res_d = compute_directional_dynamic_energy_np(W_dyn, halflife=10.0, lag=1, e_floor=0.05, e_knee=0.35)
    assert float(np.mean(res_d['dir_dynamic_energy'][10:])) > 0.70
    assert float(np.min(res_d['dir_gate'][10:])) == 1.0

    # 3. Exact 0.00e+00 sign-evenness & exact prefix causality & NP/Torch parity & finite grad
    W_mix, alive, _ = _make_synthetic_weights(T=48, N=8, seed=909, pre_oos=4, dtype=np.float32)
    r_pos = compute_directional_dynamic_energy_np(W_mix, alive=alive, halflife=8.0, lag=2)
    r_neg = compute_directional_dynamic_energy_np(-W_mix, alive=alive, halflife=8.0, lag=2)
    assert float(np.max(np.abs(r_pos['dir_dynamic_energy'] - r_neg['dir_dynamic_energy']))) == 0.0
    assert float(np.max(np.abs(r_pos['dir_gate'] - r_neg['dir_gate']))) == 0.0

    t0 = 22
    W_corr = W_mix.copy()
    W_corr[t0:] = rng.normal(0.0, 25.0, size=(48 - t0, N)).astype(np.float32)
    r_corr = compute_directional_dynamic_energy_np(W_corr, alive=alive, halflife=8.0, lag=2)
    assert float(np.max(np.abs(r_corr['dir_dynamic_energy'][: t0 + 2] - r_pos['dir_dynamic_energy'][: t0 + 2]))) == 0.0

    Wt = torch.tensor(W_mix, dtype=torch.float32, requires_grad=True)
    at = torch.from_numpy(alive)
    rt = compute_directional_dynamic_energy_torch(Wt, alive=at, halflife=8.0, lag=2)
    assert float(np.max(np.abs(rt['dir_dynamic_energy'].detach().numpy() - r_pos['dir_dynamic_energy']))) < 1e-6
    (rt['dir_dynamic_energy'].mean() + rt['dir_gate'].mean()).backward()
    assert Wt.grad is not None and torch.isfinite(Wt.grad).all()


def test_static_drift_shielded_risk_wrapper_np_and_torch() -> None:
    """Verify StaticDriftShieldedRiskWrapper kills risk-layer static-drift inflation & preserves dynamic alpha."""
    T, N = 64, 8
    rng = np.random.default_rng(3030)
    c = np.array([0.10, 0.08, 0.06, 0.04, -0.04, -0.06, -0.08, -0.10], dtype=np.float64)
    W_const = np.broadcast_to(c[None, :], (T, N)).copy()
    # Risk layer that aggressively scales exposure by time-varying vol multiplier AND per-coin inverse-vol
    mult_t = np.where((np.arange(T) % 16) < 10, 1.8, 0.25)[:, None]
    coin_inv_vol = np.linspace(0.6, 1.6, N)[None, :]
    risk_np = lambda w: w * mult_t * coin_inv_vol
    mult_torch = torch.from_numpy(mult_t * coin_inv_vol)
    risk_torch = lambda w: w * mult_torch.to(dtype=w.dtype)

    scfg = StaticDriftShieldConfig(
        placement='sandwich',
        pre_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.75, mode='coin_aligned_cap'),
        post_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.50, mode='orthogonal_aligned'),
        use_dir_energy_gate=True,
        dir_halflife=10.0,
        dir_lag=1,
        e_floor=0.05,
        e_knee=0.35,
    )

    # 1. Constant-weight static input under aggressive risk layer -> EXACT 0.00e+00!
    w_sh_const, d_const = shield_risk_layer_np(W_const, risk_np, shield_cfg=scfg)
    assert float(np.max(np.abs(w_sh_const))) == 0.0
    assert d_const['c0_audit']['c0_pass']
    assert d_const['frac_bars_gate_zero'] == 1.0

    wrapper = StaticDriftShieldedRiskWrapper(risk_torch, scfg)
    wt_sh_const = wrapper(torch.from_numpy(W_const))
    assert float(torch.max(torch.abs(wt_sh_const)).item()) == 0.0

    # 2. Risk-scaled static input -> EXACT 0.00e+00!
    W_risk_static = W_const * mult_t
    w_sh_rs, _ = shield_risk_layer_np(W_risk_static, risk_np, shield_cfg=scfg)
    assert float(np.max(np.abs(w_sh_rs))) == 0.0

    # 3. Genuine dynamic orthogonal input -> full gate pass-through, exact sign-odd, C0 pass, finite grad!
    t_grid = np.arange(T, dtype=np.float64)[:, None]
    phases = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)[None, :]
    W_dyn = 0.08 * np.sin(2.0 * np.pi * t_grid / 8.0 + phases)
    W_dyn -= np.mean(W_dyn, axis=1, keepdims=True)
    w_sh_dyn, d_dyn = shield_risk_layer_np(W_dyn, risk_np, shield_cfg=scfg)
    w_sh_dyn_neg, _ = shield_risk_layer_np(-W_dyn, risk_np, shield_cfg=scfg)
    assert float(np.max(np.abs(w_sh_dyn + w_sh_dyn_neg))) == 0.0
    assert d_dyn['c0_audit']['c0_pass']
    assert d_dyn['mean_dir_dynamic_energy'] > 0.70
    assert d_dyn['frac_bars_gate_full'] > 0.85

    W_dyn_t = torch.tensor(W_dyn, dtype=torch.float32, requires_grad=True)
    out_t = wrapper(W_dyn_t)
    assert float(torch.max(torch.abs(wrapper(-W_dyn_t.detach()) + out_t.detach())).item()) == 0.0
    (out_t * out_t).mean().backward()
    assert W_dyn_t.grad is not None and torch.isfinite(W_dyn_t.grad).all()


def test_shapley_net_attribution_and_multi_horizon_spectrum() -> None:
    """Verify exact Shapley 1x/2x cost+net attribution and multi-horizon static decay spectrum."""
    T, N = 64, 8
    W, alive, oos_mask = _make_synthetic_weights(T=T, N=N, seed=4040, pre_oos=4, dtype=np.float64)
    rng = np.random.default_rng(5050)
    ret = rng.normal(0.0005, 0.015, size=(T, N))
    funding = rng.normal(0.0, 0.0002, size=(T, N))
    vol_ref = np.full((T, N), 0.02, dtype=np.float64)

    aud = audit_static_vs_dynamic_np(
        W, ret, funding=funding, vol_ref=vol_ref, alive=alive,
        cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1),
        eval_mask=oos_mask,
    )
    sh = aud['shapley_net_attribution']
    assert sh['max_net1_identity_resid'] < 1e-14
    assert abs((sh['shapley_cost_1x_static'] + sh['shapley_cost_1x_dyn']) - sh['cum_cost_1x_ready']) < 1e-12
    assert abs((sh['net1_static_fraction_signed'] + sh['net1_dyn_fraction_signed']) - 1.0) < 1e-12
    assert abs((sh['net2_static_fraction_signed'] + sh['net2_dyn_fraction_signed']) - 1.0) < 1e-12

    # Multi-horizon spectrum: constant portfolio stays ~1.0 static across all halflives,
    # whereas fast oscillating dynamic portfolio decays sharply as halflife grows!
    c = np.array([0.10, -0.10, 0.08, -0.08, 0.05, -0.05, 0.03, -0.03], dtype=np.float64)
    W_const = np.broadcast_to(c[None, :], (T, N)).copy()
    t_grid = np.arange(T, dtype=np.float64)[:, None]
    W_fast_dyn = 0.08 * np.sin(2.0 * np.pi * t_grid / 6.0 + np.linspace(0, 2 * np.pi, N, endpoint=False)[None, :])

    spec_const = audit_multi_horizon_spectrum_np(W_const, ret, halflives=(6.0, 18.0, 48.0), lag=1)
    spec_dyn = audit_multi_horizon_spectrum_np(W_fast_dyn, ret, halflives=(6.0, 18.0, 48.0), lag=1)
    assert all(row['static_l2_energy_share'] > 0.95 for row in spec_const)
    assert spec_dyn[-1]['static_l2_energy_share'] < spec_dyn[0]['static_l2_energy_share']
    assert spec_dyn[-1]['mean_dir_dynamic_energy'] > 0.70


def test_v18_dropin_hook_parity_and_no_pre_oos_dilution() -> None:
    """Verify Opt-11 drop-in hook contract, float32 C0 output, and zero pre-OOS zero dilution."""
    T_oos, N = 36, 8
    W_oos, al_oos, _ = _make_synthetic_weights(T=T_oos, N=N, seed=6060, pre_oos=0, dtype=np.float64)

    # Prepend 24 pre-OOS zero bars where alive is True (the exact trap in naive cumsum fallbacks!)
    pad = 24
    W_padded = np.vstack([np.zeros((pad, N), dtype=np.float64), W_oos])
    al_padded = np.vstack([np.ones((pad, N), dtype=bool), al_oos])

    out_direct = apply_static_bias_neutralizer_causal(W_oos, al_oos, window=16, strength=0.35)
    out_padded = neutralize_static_bias_causal(W_padded, al_padded, window=16, strength=0.35)

    assert out_direct.dtype == np.float32
    assert out_padded.dtype == np.float32
    # Pre-OOS stays strictly 0.0 AND OOS slice is BIT-EXACTLY identical (zero pre-OOS dilution!)
    assert float(np.max(np.abs(out_padded[:pad]))) == 0.0
    assert float(np.max(np.abs(out_padded[pad:] - out_direct))) == 0.0

    # Sign-odd exact 0.00e+00 & constant-weight zero-output at strength=1.0
    out_neg = apply_static_bias_neutralizer_causal(-W_oos, al_oos, window=16, strength=0.35)
    assert float(np.max(np.abs(out_direct + out_neg))) == 0.0

    const_w = np.broadcast_to(np.array([0.1, -0.1, 0.05, -0.05, 0.08, -0.08, 0.04, -0.04])[None, :], (32, N))
    out_const = apply_static_bias_neutralizer_causal(const_w, np.ones((32, N), dtype=bool), window=16, strength=1.0)
    assert float(np.max(np.abs(out_const))) == 0.0


def test_online_dir_energy_step_parity_and_static_net_xs_decomposition() -> None:
    """Verify exact 0.00e+00 online-vs-batch E_dir parity and exact static_net + static_xs split."""
    T, N = 40, 8
    W, alive, oos_mask = _make_synthetic_weights(T=T, N=N, seed=7070, pre_oos=3, dtype=np.float64)
    Wt = torch.from_numpy(W).unsqueeze(0)
    at = torch.from_numpy(alive).unsqueeze(0)

    for lag in (1, 2):
        batch = compute_directional_dynamic_energy_torch(Wt, alive=at, halflife=8.0, lag=lag)
        st = init_dir_energy_state(batch_size=1, num_coins=N, lag=lag, dtype=torch.float64)
        e_steps, g_steps = [], []
        for t in range(T):
            info, st = step_directional_dynamic_energy_torch(
                Wt[:, t, :], st, alive_t=at[:, t, :], halflife=8.0
            )
            e_steps.append(info['dir_dynamic_energy'])
            g_steps.append(info['dir_gate'])
        e_online = torch.stack(e_steps, dim=1)
        g_online = torch.stack(g_steps, dim=1)
        assert float(torch.max(torch.abs(e_online - batch['dir_dynamic_energy'])).item()) == 0.0
        assert float(torch.max(torch.abs(g_online - batch['dir_gate'])).item()) == 0.0

    # Static net vs static cross-sectional exact split
    rng = np.random.default_rng(7171)
    ret = rng.normal(0.001, 0.015, size=(T, N))
    aud = audit_static_vs_dynamic_np(
        W, ret, alive=alive, cfg=StaticBiasConfig(estimator='ewma', halflife=8.0, lag=1), eval_mask=oos_mask
    )
    rd = aud['return_decomposition']
    sc = aud['sharpe_contribution']
    assert abs((rd['static_net_return_fraction_signed'] + rd['static_xs_return_fraction_signed']) - rd['static_return_fraction_signed']) < 1e-12
    assert abs((sc['sr_contrib_static_net'] + sc['sr_contrib_static_xs']) - sc['sr_contrib_static']) < 1e-12

    # Pure net-long static -> 100% static_net, 0% static_xs; pure dollar-neutral static -> 100% static_xs, 0% static_net
    W_net_only = np.full((T, N), 0.04, dtype=np.float64)
    W_xs_only = np.broadcast_to(np.array([0.08, -0.08, 0.06, -0.06, 0.04, -0.04, 0.02, -0.02])[None, :], (T, N)).copy()
    r_pos = np.broadcast_to(np.linspace(0.001, 0.004, N)[None, :], (T, N)) + rng.normal(0.0, 0.001, size=(T, N))
    a_net = audit_static_vs_dynamic_np(W_net_only, r_pos, cfg=StaticBiasConfig(halflife=8.0, lag=1))
    a_xs = audit_static_vs_dynamic_np(W_xs_only, r_pos, cfg=StaticBiasConfig(halflife=8.0, lag=1))
    assert abs(a_net['return_decomposition']['static_net_return_fraction_signed'] - 1.0) < 1e-12
    assert abs(a_net['return_decomposition']['static_xs_return_fraction_signed']) < 1e-12
    assert abs(a_xs['return_decomposition']['static_xs_return_fraction_signed'] - 1.0) < 1e-12
    assert abs(a_xs['return_decomposition']['static_net_return_fraction_signed']) < 1e-12


def test_joint_opt15_opt18_composition_invariants() -> None:
    """Verify live composition of Opt-15 StaticDriftShieldedRiskWrapper + Opt-18 ScaleDownTailShield."""
    try:
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield import (
            TailShieldConfig,
            apply_scale_down_tail_shield,
        )
    except ImportError:
        pytest.skip('Opt-18 ScaleDownTailShield not available')

    T, N = 64, 8
    rng = np.random.default_rng(1518)
    alive = np.ones((T, N), dtype=bool)
    storm = np.zeros(T, dtype=bool)
    storm[20:32] = True
    vol_ref = np.where(storm, 0.05, 0.01)[:, None] * np.ones((1, N))
    ret = rng.normal(0.0, 1.0, size=(T, N)) * vol_ref
    funding = rng.normal(0.0, 0.0002, size=(T, N))

    scfg = StaticDriftShieldConfig(
        placement='sandwich',
        pre_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.60, mode='coin_aligned_cap'),
        post_cfg=StaticBiasConfig(estimator='ewma', halflife=10.0, lag=1, shrink_strength=0.40, mode='orthogonal_aligned'),
        use_dir_energy_gate=True,
        dir_halflife=10.0,
        dir_lag=1,
        e_floor=0.05,
        e_knee=0.35,
    )
    tcfg = TailShieldConfig()

    def _run_joint(W_in: np.ndarray, r_in: np.ndarray, f_in: np.ndarray) -> np.ndarray:
        out, _ = shield_risk_layer_np(
            W_in,
            lambda w: apply_scale_down_tail_shield(w, r_in, vol_ref, alive, funding=f_in, cfg=tcfg),
            alive=alive,
            shield_cfg=scfg,
        )
        return out

    # 1. Constant-weight static portfolio -> EXACT 0.00e+00 even under live Opt-18 crash scaling!
    c = np.array([0.10, -0.10, 0.08, -0.08, 0.06, -0.06, 0.04, -0.04], dtype=np.float64)
    W_const = np.broadcast_to(c[None, :], (T, N)).copy()
    assert float(np.max(np.abs(_run_joint(W_const, ret, funding)))) == 0.0

    # 2. Dynamic portfolio: exact 0.00e+00 joint sign-oddness under (-W, -ret, -funding) & prefix causality!
    W_mix, al_mix, _ = _make_synthetic_weights(T=T, N=N, seed=1815, pre_oos=4, dtype=np.float64)
    out_pos = _run_joint(W_mix, ret, funding)
    out_neg = _run_joint(-W_mix, -ret, -funding)
    assert float(np.max(np.abs(out_pos + out_neg))) == 0.0

    t0 = 30
    W_corr, r_corr, f_corr = W_mix.copy(), ret.copy(), funding.copy()
    W_corr[t0:] = rng.normal(0.0, 20.0, size=(T - t0, N))
    r_corr[t0:] = rng.normal(0.0, 0.3, size=(T - t0, N))
    f_corr[t0:] = rng.normal(0.0, 0.01, size=(T - t0, N))
    out_corr = _run_joint(W_corr, r_corr, f_corr)
    assert float(np.max(np.abs(out_corr[:t0] - out_pos[:t0]))) == 0.0
    assert check_c0_compliance_np(out_pos, alive=alive)['c0_pass']


def test_online_shield_wrapper_step_parity() -> None:
    """Verify bit-exact `0.00e+00` parity between StaticDriftShieldedRiskWrapper.step() and forward()."""
    T, N = 32, 8
    W, alive, _ = _make_synthetic_weights(T=T, N=N, seed=9090, pre_oos=3, dtype=np.float64)
    Wt = torch.from_numpy(W).unsqueeze(0)
    at = torch.from_numpy(alive).unsqueeze(0)
    mult = torch.linspace(0.5, 1.5, T, dtype=torch.float64).view(1, T, 1)

    for placement in ('pre', 'post', 'sandwich'):
        scfg = StaticDriftShieldConfig(
            placement=placement,
            pre_cfg=StaticBiasConfig(estimator='ewma', halflife=8.0, lag=1, shrink_strength=0.6, mode='coin_aligned_cap'),
            post_cfg=StaticBiasConfig(estimator='ewma', halflife=8.0, lag=2, shrink_strength=0.4, mode='orthogonal_aligned'),
            use_dir_energy_gate=True,
            dir_halflife=8.0,
            dir_lag=2,
            e_floor=0.05,
            e_knee=0.35,
        )
        wrapper = StaticDriftShieldedRiskWrapper(lambda w: w * mult, scfg)
        w_batch = wrapper(Wt, alive=at)

        st = wrapper.init_shield_state(batch_size=1, num_coins=N, dtype=torch.float64)
        outs = []
        for t in range(T):
            wt_out, st, _ = wrapper.step(
                Wt[:, t, :],
                st,
                alive_t=at[:, t, :],
                risk_step_fn=lambda w, m=mult[:, t, :]: w * m,
            )
            outs.append(wt_out)
        w_online = torch.stack(outs, dim=1)
        assert float(torch.max(torch.abs(w_online - w_batch)).item()) == 0.0


def test_opt11_v18_live_delegation_and_adversarial_edge_cases() -> None:
    """Verify Opt-11 native delegation to Opt-15 plus adversarial all-dead/single-coin/T=1/zero-W edge cases."""
    T, N = 32, 8
    W, alive, _ = _make_synthetic_weights(T=T, N=N, seed=9191, pre_oos=5, dtype=np.float64)

    # 1. Adversarial edge cases: all-dead bar, single-alive-coin bar, all-zero W, T=1, lag >= T
    W_adv = W.copy()
    al_adv = alive.copy()
    al_adv[12, :] = False        # all-dead bar
    al_adv[18, :] = False
    al_adv[18, 2] = True         # single-alive-coin bar
    W_adv[~al_adv] = 0.0

    for exact_zc in (False, True):
        cfg = StaticBiasConfig(estimator='ewma', halflife=6.0, lag=1, shrink_strength=0.8, mode='adaptive', exact_zero_center=exact_zc)
        w_out, _ = apply_causal_static_shrinkage_np(W_adv, alive=al_adv, cfg=cfg)
        assert np.isfinite(w_out).all()
        assert float(np.max(np.abs(w_out[12]))) == 0.0
        assert check_c0_compliance_np(w_out, alive=al_adv, max_net=0.0 if exact_zc else 0.05)['c0_pass']

        Wt = torch.tensor(W_adv, dtype=torch.float32, requires_grad=True)
        out_t = CausalStaticBiasShrinkageLayer(cfg)(Wt, alive=torch.from_numpy(al_adv))
        assert torch.isfinite(out_t).all()
        (out_t * out_t).mean().backward()
        assert Wt.grad is not None and torch.isfinite(Wt.grad).all()

    # All-zero weight matrix & T=1 edge cases
    W_zero = np.zeros((16, N), dtype=np.float64)
    w_z_out, _ = apply_causal_static_shrinkage_np(W_zero)
    assert float(np.max(np.abs(w_z_out))) == 0.0
    aud_z = audit_static_vs_dynamic_np(W_zero, np.ones((16, N)) * 0.01)
    assert aud_z['identity_residuals']['max_ret_resid_3way'] == 0.0

    W_one = np.array([[0.10, -0.10, 0.05, -0.05, 0.02, -0.02, 0.01, -0.01]], dtype=np.float64)
    w_one_out, _ = apply_causal_static_shrinkage_np(W_one, cfg=StaticBiasConfig(lag=2, shrink_strength=1.0))
    assert float(np.max(np.abs(w_one_out))) == 0.0

    # 2. Live Opt-11 V18 delegation verification (if Opt-11 is present)
    try:
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.models_v18_gpu import (
            apply_static_bias_neutralizer_causal as v18_apply_static,
            discover_v18_sibling_modules,
        )
    except ImportError:
        return

    sib = discover_v18_sibling_modules()
    assert sib['opt15_static_bias_neutralizer']['available'] is True
    assert 'agent15_static_bias_decomposer' in str(sib['opt15_static_bias_neutralizer']['module_name'])
    out_v18 = v18_apply_static(W, alive, window=16, strength=0.30)
    out_opt15 = apply_static_bias_neutralizer_causal(W, alive, window=16, strength=0.30)
    assert out_v18.dtype == np.float32
    assert float(np.max(np.abs(out_v18 - out_opt15))) == 0.0




