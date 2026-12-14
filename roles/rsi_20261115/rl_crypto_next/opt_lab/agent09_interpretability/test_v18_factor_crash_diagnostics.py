"""Lightweight synthetic unit tests (T <= 96, N <= 8, < 2s) for v18_factor_crash_diagnostics.py.

Strictly complies with Cloud Rule V4: ZERO disk bundle loads, ZERO heavy compute on Mac.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.v18_factor_crash_diagnostics import (
    FourLawBudgetGuardConfig,
    FourLawCrashConfig,
    StaticDriftConfig,
    apply_causal_4law_budget_guard,
    audit_v18_trainer_pre2024_val_weights,
    audit_weight_matrix_full,
    build_canonical_4law_signals_and_factors,
    build_matched_execution_lin_eq4,
    compare_v18_vs_v16_mechanistic_delta,
    decompose_weights_static_vs_dynamic_causal,
    diagnose_4law_loadings_and_crash_risk,
    diagnose_dynamic_vs_static_coin_bias,
    diagnose_film_crash_gating,
    diagnose_horizon_decay_and_oi_fragility,
    diagnose_seed_selection_vs_bagging,
    diagnose_transfer_factor_sign_stability,
    eval_weight_returns_4h,
    evaluate_v18_mechanistic_gates,
    project_c0_heavy_side,
    render_v18_colab_markdown_summary,
    run_colab_spec,
)


def _synth_market(T: int = 84, N: int = 6, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    alive = np.ones((T, N), dtype=bool)
    alive[:, -1] = False  # 1 dead coin to verify dead_coin == 0 everywhere
    vol_ref = np.full((T, N), 0.015, dtype=np.float32)

    # 5 synthetic odd channels: [Carry, Basis, Crowd, IdioMom, Rev24h]
    X_odd = rng.normal(0.0, 1.0, size=(T, N, 5)).astype(np.float32)
    X_even = np.abs(rng.normal(0.0, 1.0, size=(T, N, 2))).astype(np.float32)

    # Generate returns with genuine positive premia on Carry(0), Basis(1), Crowd(2), IdioMom(3)
    ret1 = rng.normal(0.0, 0.010, size=(T, N)).astype(np.float32)
    for t in range(1, T):
        sig = (
            0.0020 * X_odd[t - 1, :, 0]
            + 0.0018 * X_odd[t - 1, :, 1]
            + 0.0018 * X_odd[t - 1, :, 2]
            + 0.0022 * X_odd[t - 1, :, 3]
        )
        ret1[t] += sig.astype(np.float32)
    funding = rng.normal(0.0, 0.0001, size=(T, N)).astype(np.float32)
    return {
        'X_odd': X_odd,
        'X_even': X_even,
        'ret1': ret1,
        'funding': funding,
        'vol_ref': vol_ref,
        'alive': alive,
        'symbols': [f'SYN{i}USDT' for i in range(N)],
    }


def test_c0_and_static_dynamic_exact_causality_signodd_and_perm() -> None:
    T, N = 72, 6
    rng = np.random.default_rng(7)
    alive = np.ones((T, N), dtype=bool)
    alive[:, -1] = False
    W = rng.normal(0.0, 0.12, size=(T, N)).astype(np.float32)
    W[:5] = 0.0

    # Verify Hard C0 projection invariants (sign-odd, perm, caps, dead==0)
    w_bar = W[20]
    p_pos = project_c0_heavy_side(w_bar, alive[20]).astype(np.float32)
    p_neg = project_c0_heavy_side(-w_bar, alive[20]).astype(np.float32)
    assert float(np.max(np.abs(p_pos + p_neg))) == 0.0
    assert float(np.max(np.abs(p_pos))) <= 0.18 + 1e-6
    assert float(np.sum(np.abs(p_pos))) <= 2.0 + 1e-5
    assert abs(float(np.sum(p_pos))) <= 0.05 + 1e-5
    assert float(p_pos[-1]) == 0.0

    for est in ('ewma', 'expanding'):
        cfg = StaticDriftConfig(estimator=est, ewma_span=12, min_obs_for_bias=8)
        d_clean = decompose_weights_static_vs_dynamic_causal(W, alive, cfg=cfg)

        # Exact additive identity on alive coins
        w_clean = np.where(alive, W, 0.0)
        recon = d_clean['W_static_causal'] + d_clean['W_dynamic_causal']
        assert float(np.max(np.abs(w_clean - recon))) < 1e-6
        recon_stat = d_clean['W_static_cs_bias'] + d_clean['W_static_net_bias']
        assert float(np.max(np.abs(d_clean['W_static_causal'] - recon_stat))) < 1e-6

        # 1. Exact 0.00e+00 prefix causality (corrupt strictly >= cut+1)
        cut = 40
        W_p = W.copy()
        W_p[cut + 1:] = -5.0 * W_p[cut + 1:] + 0.25
        d_p = decompose_weights_static_vs_dynamic_causal(W_p, alive, cfg=cfg)
        for k in d_clean:
            assert float(np.max(np.abs(d_clean[k][:cut + 1] - d_p[k][:cut + 1]))) == 0.0

        # 2. Exact 0.00e+00 FP32 sign-odd equivariance
        d_neg = decompose_weights_static_vs_dynamic_causal((-W).astype(np.float32), alive, cfg=cfg)
        for k in d_clean:
            assert float(np.max(np.abs(d_clean[k] + d_neg[k]))) == 0.0

        # 3. Exact coin-permutation equivariance
        perm = rng.permutation(N)
        inv_perm = np.argsort(perm)
        d_perm = decompose_weights_static_vs_dynamic_causal(W[:, perm], alive[:, perm], cfg=cfg)
        for k in d_clean:
            assert float(np.max(np.abs(d_clean[k] - d_perm[k][:, inv_perm]))) < 1e-6


def test_pillar1_separates_static_coin_bias_from_pure_dynamic_alpha() -> None:
    m = _synth_market(T=84, N=6, seed=19)
    T, N = m['ret1'].shape
    cfg = StaticDriftConfig(estimator='ewma', ewma_span=10, min_obs_for_bias=6)

    # Case A: Pure static coin-bias portfolio (always long coin 0, short coin 1)
    W_bias = np.zeros((T, N), dtype=np.float32)
    W_bias[:, 0] = 0.15
    W_bias[:, 1] = -0.15
    # Give coin 0 positive drift so static bias generates PnL
    r_bias = m['ret1'].copy()
    r_bias[:, 0] += 0.004
    rep_bias = diagnose_dynamic_vs_static_coin_bias(
        W_bias, r_bias, m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        eval_slice=slice(15, T), cfg=cfg,
    )
    assert rep_bias['weight_energy_partition']['static_var_share_pct'] > 95.0
    assert rep_bias['weight_energy_partition']['max_abs_coin_sign_persistence'] > 0.99
    assert any('STATIC_VARIANCE_DOMINANCE' in a for a in rep_bias['alerts'])
    assert any('PERSISTENT_SINGLE_COIN_TILT' in a for a in rep_bias['alerts'])

    # Verify exact gross PnL additive identity: gross(W) == gross(W_static) + gross(W_dynamic)
    parts = decompose_weights_static_vs_dynamic_causal(W_bias, m['alive'], cfg=cfg)
    ev_t = eval_weight_returns_4h(W_bias, r_bias, m['funding'], m['vol_ref'], m['alive'], eval_slice=slice(15, T))
    ev_s = eval_weight_returns_4h(parts['W_static_causal'], r_bias, m['funding'], m['vol_ref'], m['alive'], eval_slice=slice(15, T))
    ev_d = eval_weight_returns_4h(parts['W_dynamic_causal'], r_bias, m['funding'], m['vol_ref'], m['alive'], eval_slice=slice(15, T))
    assert float(np.max(np.abs(ev_t['gross_0x'] - (ev_s['gross_0x'] + ev_d['gross_0x'])))) < 1e-12

    # Case B: Pure fast zero-mean dynamic alternating alpha (zero static bias)
    rng = np.random.default_rng(23)
    W_dyn = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        s = 1.0 if (t % 2 == 0) else -1.0
        raw = np.array([s, -s, 0.5 * s, -0.5 * s, 0.0, 0.0]) * 0.12
        W_dyn[t] = project_c0_heavy_side(raw, m['alive'][t]).astype(np.float32)
    r_dyn = rng.normal(0.0, 0.005, size=(T, N)).astype(np.float32)
    r_dyn[1:] += 0.04 * W_dyn[:-1]
    rep_dyn = diagnose_dynamic_vs_static_coin_bias(
        W_dyn, r_dyn, m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        eval_slice=slice(15, T), cfg=cfg,
    )
    assert rep_dyn['weight_energy_partition']['static_var_share_pct'] < 5.0
    assert rep_dyn['clean_dynamic_alpha_pass'] is True


def test_pillar2_detects_idiomom_overload_crash_and_matched_lin4_invariants() -> None:
    m = _synth_market(T=90, N=6, seed=31)
    T, N = m['ret1'].shape
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )

    # Verify matched-execution Lin_Equal4Laws exact causality & FP32 sign-odd
    w_lin = build_matched_execution_lin_eq4(fac['w_lin_eq4_unit'], m['alive'], target_gross=1.0)
    w_lin_neg = build_matched_execution_lin_eq4((-fac['w_lin_eq4_unit']), m['alive'], target_gross=1.0)
    assert float(np.max(np.abs(w_lin + w_lin_neg))) == 0.0
    assert float(np.max(np.abs(w_lin[:, -1]))) == 0.0

    # Inject a severe IdioMom crash on 9 bars (10% of T=90)
    r_crash = m['ret1'].copy()
    w_mom_only = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        w_mom_only[t] = project_c0_heavy_side(fac['factor_weights']['LAW_IDIOMOM'][t], m['alive'][t]).astype(np.float32)
    crash_bars = np.arange(20, 85, 7)
    for tb in crash_bars:
        r_crash[tb] -= 0.06 * fac['factor_weights']['LAW_IDIOMOM'][tb - 1].astype(np.float32)

    law_cfg = FourLawCrashConfig(rolling_window=24)
    rep_over = diagnose_4law_loadings_and_crash_risk(
        w_mom_only, m['X_odd'], m['X_even'], r_crash, m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, eval_slice=slice(10, T), cfg=law_cfg,
    )
    assert rep_over['weight_space_4law']['idiomom_weight_share'] > 0.85
    assert any('IDIOMOM_OVERLOAD_CRITICAL' in a for a in rep_over['alerts'])
    assert any('MOM_CRASH_VULNERABILITY' in a for a in rep_over['alerts'])

    # Balanced 4-Law portfolio should NOT trigger IdioMom overload
    rep_bal = audit_weight_matrix_full(
        'Balanced_4Law_Synth', w_lin,
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        btc_idx=0, eval_slice=slice(10, T),
        static_cfg=StaticDriftConfig(ewma_span=12, min_obs_for_bias=8),
        law_cfg=law_cfg,
    )
    assert rep_bal['pillar2_four_law_and_crash_radar']['weight_space_4law']['idiomom_weight_share'] < 0.45
    assert not any('IDIOMOM_OVERLOAD' in a for a in rep_bal['all_alerts'])


def test_pillar3_pre2024_guard_and_seed_selection_regimes() -> None:
    rng = np.random.default_rng(101)
    F, S, Tv, Tn = 4, 8, 60, 60

    # 1. Strict pre-2024 timestamp guard MUST reject >= 2024-01-01
    bad_ts = pd.date_range('2023-12-25', periods=Tv, freq='4h', tz='UTC')
    good_ts = pd.date_range('2023-06-01', periods=Tv, freq='4h', tz='UTC')
    dummy = rng.normal(0.0, 0.01, size=(F, S, Tv))
    with pytest.raises(ValueError, match='STRICT PRE-OOS GUARD VIOLATION'):
        diagnose_seed_selection_vs_bagging(dummy, dummy, val_timestamps=bad_ts)

    # 2. Regime A: Identical true skill + estimation noise -> low ICC -> recommends USE_EQWT
    common_v = rng.normal(0.0005, 0.008, size=(F, 1, Tv))
    common_n = rng.normal(0.0005, 0.008, size=(F, 1, Tn))
    rv_eq = common_v + rng.normal(0.0, 0.003, size=(F, S, Tv))
    rn_eq = common_n + rng.normal(0.0, 0.003, size=(F, S, Tn))
    rep_eq = diagnose_seed_selection_vs_bagging(rv_eq, rn_eq, val_timestamps=good_ts)
    assert rep_eq['summary']['mean_icc_lambda_js_star'] < 0.35
    assert rep_eq['summary']['recommended_aggregator'] in ('USE_EQWT', 'USE_SHRINK_JS')

    # 3. Regime B: 1 degenerate collapsed seed among healthy peers -> recommends USE_TRIMMED_MEAN
    rv_dead = common_v + rng.normal(0.0006, 0.002, size=(F, S, Tv))
    rn_dead = common_n + rng.normal(0.0006, 0.002, size=(F, S, Tn))
    rv_dead[:, 0, :] = rng.normal(-0.008, 0.006, size=(F, Tv))
    rn_dead[:, 0, :] = rng.normal(-0.008, 0.006, size=(F, Tn))
    rep_dead = diagnose_seed_selection_vs_bagging(rv_dead, rn_dead, val_timestamps=good_ts)
    assert rep_dead['summary']['mean_degenerate_seeds_per_fold'] >= 1.0
    assert (
        rep_dead['aggregator_comparison_pre2024']['TrimmedMean']['mean_fold_next_sr']
        > rep_dead['aggregator_comparison_pre2024']['EqWt']['mean_fold_next_sr']
    )

    # 4. Regime C: Strong genuine heterogeneous seed skill -> high ICC & Spearman -> recommends USE_VALGATED
    skill = np.linspace(-0.004, 0.006, S)[None, :, None]
    rv_het = skill + rng.normal(0.0, 0.006, size=(F, S, Tv))
    rn_het = skill + rng.normal(0.0, 0.006, size=(F, S, Tn))
    rep_het = diagnose_seed_selection_vs_bagging(rv_het, rn_het, val_timestamps=good_ts)
    assert rep_het['summary']['mean_icc_lambda_js_star'] >= 0.60
    assert rep_het['summary']['mean_val_to_next_spearman'] > 0.60
    assert rep_het['summary']['recommended_aggregator'] == 'USE_VALGATED'
    assert (
        rep_het['aggregator_comparison_pre2024']['ValGated_Softmax']['mean_fold_next_sr']
        > rep_het['aggregator_comparison_pre2024']['EqWt']['mean_fold_next_sr']
    )


def test_pillar4_causal_4law_budget_guard_invariants_and_crash_protection() -> None:
    m = _synth_market(T=84, N=6, seed=55)
    T, N = m['ret1'].shape
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )
    rng = np.random.default_rng(56)
    gcfg = FourLawBudgetGuardConfig(ewma_span=12, min_obs=4, max_idiomom_share=0.55)

    # 1. Overloaded portfolio: 85% IdioMom + 15% Carry
    W_over = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        raw = 0.85 * fac['factor_weights']['LAW_IDIOMOM'][t] + 0.15 * fac['factor_weights']['LAW_CARRY'][t]
        W_over[t] = project_c0_heavy_side(raw, m['alive'][t]).astype(np.float32)

    w_g, diag = apply_causal_4law_budget_guard(
        W_over, m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, cfg=gcfg, return_diagnostics=True,
    )
    assert diag['triggered_bars'] > 40
    assert diag['max_causal_idiomom_share'] > 0.70
    assert float(np.max(np.abs(w_g[:, -1]))) == 0.0
    assert float(np.max(np.abs(w_g))) <= 0.18 + 1e-6
    assert float(np.max(np.sum(np.abs(w_g), axis=1))) <= 2.0 + 1e-5
    assert float(np.max(np.abs(np.sum(w_g, axis=1)))) <= 0.05 + 1e-5

    # Exact 0.00e+00 prefix causality
    cut = 45
    W_p = W_over.copy()
    W_p[cut + 1:] = -2.0 * W_p[cut + 1:] + 0.05
    Xo_p = m['X_odd'].copy()
    Xo_p[cut + 1:] *= -3.0
    w_gp = apply_causal_4law_budget_guard(
        W_p, Xo_p, m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, cfg=gcfg,
    )
    assert float(np.max(np.abs(w_g[:cut + 1] - w_gp[:cut + 1]))) == 0.0

    # Exact 0.00e+00 FP32 sign-odd equivariance under (W, X_odd) -> (-W, -X_odd)
    w_gn = apply_causal_4law_budget_guard(
        (-W_over).astype(np.float32), (-m['X_odd']).astype(np.float32),
        m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, cfg=gcfg,
    )
    assert float(np.max(np.abs(w_g + w_gn))) == 0.0

    # Coin-permutation equivariance
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)
    btc_perm = int(np.where(perm == 0)[0][0])
    w_gperm = apply_causal_4law_budget_guard(
        W_over[:, perm], m['X_odd'][:, perm, :], m['X_even'][:, perm, :],
        m['ret1'][:, perm], m['funding'][:, perm], m['vol_ref'][:, perm], m['alive'][:, perm],
        btc_idx=btc_perm, cfg=gcfg,
    )
    assert float(np.max(np.abs(w_g - w_gperm[:, inv_perm]))) < 1e-5

    # 2. Balanced 4-Law portfolio: ZERO intervention pass-through!
    w_bal = build_matched_execution_lin_eq4(fac['w_lin_eq4_unit'], m['alive'], target_gross=1.0)
    _, diag_bal = apply_causal_4law_budget_guard(
        w_bal, m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, cfg=gcfg, return_diagnostics=True,
    )
    assert diag_bal['triggered_bars'] == 0


def test_pillar4_film_crash_gating_detects_procyclical_vs_healthy_laws() -> None:
    m = _synth_market(T=84, N=6, seed=77)
    T, N = m['ret1'].shape
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )
    # Standardize synthetic E_VOL_ABS (ch 0) and E_LIQ_RANK (ch 1)
    al = m['alive']
    ev0 = m['X_even'][:, :, 0].astype(np.float64)
    ev0 = (ev0 - float(np.mean(ev0[al]))) / max(float(np.std(ev0[al])), 1e-8)
    ev1 = m['X_even'][:, :, 1].astype(np.float64)
    ev1 = (ev1 - float(np.mean(ev1[al]))) / max(float(np.std(ev1[al])), 1e-8)

    f_mom = fac['factor_weights']['LAW_IDIOMOM']
    f_car = fac['factor_weights']['LAW_CARRY']

    # Case A: Dangerous pro-cyclical IdioMom x Vol amplifier
    W_bad = np.where(al, (1.0 + 0.9 * ev0) * f_mom, 0.0).astype(np.float32)
    rep_bad = diagnose_film_crash_gating(
        W_bad, m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], al,
        btc_idx=0, eval_slice=slice(5, T),
    )
    assert rep_bad['r2_partition']['film_incremental_r2'] > 0.15
    assert rep_bad['film_key_interactions']['gamma_IdioMom_x_Vol'] > 0.25
    assert any('PROCYCLICAL_MOM_VOL_AMPLIFIER' in a for a in rep_bad['alerts'])

    # Case B: Healthy counter-cyclical Vol de-risking + MegaCap Momentum / MidCap Carry tilt
    W_good = np.where(
        al,
        (1.0 - 0.6 * ev0 + 0.5 * ev1) * f_mom + (1.0 - 0.5 * ev1) * f_car,
        0.0,
    ).astype(np.float32)
    rep_good = diagnose_film_crash_gating(
        W_good, m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], al,
        btc_idx=0, eval_slice=slice(5, T),
    )
    assert rep_good['film_key_interactions']['gamma_IdioMom_x_Vol'] < -0.15
    assert rep_good['film_key_interactions']['liq_tilt_separation_Mom_minus_Carry'] > 0.25
    assert len(rep_good['alerts']) == 0


def test_pillar5_transfer_sign_stability_gates_and_markdown_renderer() -> None:
    rng = np.random.default_rng(202)
    T, N_s, N_t, C = 80, 8, 6, 5
    al_s = np.ones((T, N_s), dtype=bool)
    al_t = np.ones((T, N_t), dtype=bool)
    Xs = rng.normal(0.0, 1.0, size=(T, N_s, C)).astype(np.float32)
    Xt = rng.normal(0.0, 1.0, size=(T, N_t, C)).astype(np.float32)
    rs = rng.normal(0.0, 0.004, size=(T, N_s)).astype(np.float32)
    rt = rng.normal(0.0, 0.004, size=(T, N_t)).astype(np.float32)
    # ch0 flips sign (src +, tgt -); ch1..3 agree (+ on both)
    rs[1:] += (0.012 * Xs[:-1, :, 0] + 0.010 * Xs[:-1, :, 1] + 0.010 * Xs[:-1, :, 2]).astype(np.float32)
    rt[1:] += (-0.012 * Xt[:-1, :, 0] + 0.010 * Xt[:-1, :, 1] + 0.010 * Xt[:-1, :, 2]).astype(np.float32)

    bad_ts = pd.date_range('2023-12-25', periods=T, freq='4h', tz='UTC')
    good_ts = pd.date_range('2023-05-01', periods=T, freq='4h', tz='UTC')
    with pytest.raises(ValueError, match='STRICT PRE-OOS GUARD VIOLATION'):
        diagnose_transfer_factor_sign_stability(Xs, rs, al_s, Xt, rt, al_t, timestamps=bad_ts, horizons=(1, 4))

    tr = diagnose_transfer_factor_sign_stability(
        Xs, rs, al_s, Xt, rt, al_t,
        timestamps=good_ts,
        channel_names=['micro_flip', 'carry', 'basis', 'crowd', 'noise'],
        horizons=(1, 4),
    )
    h1 = tr['horizons']['H_1_bars']
    assert h1['n_significant_sign_flips'] >= 1
    assert any(fc['name'] == 'micro_flip' for fc in h1['sign_flip_channels'])
    assert 'carry' in h1['agree_channels']

    # Verify 8-gate scorecard differentiates overloaded crashy portfolio vs clean balanced portfolio
    m = _synth_market(T=84, N=6, seed=88)
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )
    w_bal = build_matched_execution_lin_eq4(fac['w_lin_eq4_unit'], m['alive'], target_gross=1.0)
    rep_clean = audit_weight_matrix_full(
        'Clean_Balanced', w_bal,
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        btc_idx=0, eval_slice=slice(10, 84),
        static_cfg=StaticDriftConfig(ewma_span=12, min_obs_for_bias=6),
        law_cfg=FourLawCrashConfig(rolling_window=20),
        guard_cfg=FourLawBudgetGuardConfig(ewma_span=12, min_obs=4),
    )
    assert rep_clean['v18_mechanistic_gates']['gates_total'] == 8
    assert rep_clean['v18_mechanistic_gates']['gates']['M3_4LAW_BALANCE_NO_IDIOMOM_OVERLOAD']['passed'] is True
    assert rep_clean['v18_mechanistic_gates']['gates']['M2_ZERO_NET_DRIFT_AND_C0']['passed'] is True

    # Overloaded IdioMom portfolio MUST fail blocker gate M3
    w_over = np.zeros_like(w_bal)
    for t in range(84):
        w_over[t] = project_c0_heavy_side(fac['factor_weights']['LAW_IDIOMOM'][t], m['alive'][t]).astype(np.float32)
    rep_bad = audit_weight_matrix_full(
        'Overloaded_IdioMom', w_over,
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        btc_idx=0, eval_slice=slice(10, 84),
        static_cfg=StaticDriftConfig(ewma_span=12, min_obs_for_bias=6),
        law_cfg=FourLawCrashConfig(rolling_window=20),
        guard_cfg=FourLawBudgetGuardConfig(ewma_span=12, min_obs=4),
    )
    assert rep_bad['v18_mechanistic_gates']['status'] == 'FAIL_MECHANISTIC_BLOCKER'
    assert 'M3_4LAW_BALANCE_NO_IDIOMOM_OVERLOAD' in rep_bad['v18_mechanistic_gates']['blocker_failures']

    # Verify Markdown renderer produces complete 3-section summary
    rep_clean['status'] = 'OK'
    rep_clean['agent'] = 'Opt-09'
    fake_seed = diagnose_seed_selection_vs_bagging(
        rng.normal(0.001, 0.005, size=(2, 6, 40)),
        rng.normal(0.001, 0.005, size=(2, 6, 40)),
    )
    fake_seed['name'] = 'Synth_Fam'
    fake_seed['status'] = 'OK'
    md = render_v18_colab_markdown_summary({
        'spec_version': 'v18.3',
        'bundle_rel_path': 'u16_synth.npz',
        'oos_window': {'start': '2024-01-01', 'end_exclusive': '2026-09-01'},
        'n_candidates': 1,
        'results': [rep_clean],
        'pre2024_transfer_stability': tr,
        'pre2024_seed_diagnostics': [fake_seed],
    })
    assert 'Master 8-Gate Mechanistic Scorecard' in md
    assert 'Pre-2024 Cross-Universe Transfer Sign-Stability' in md
    assert 'Pre-2024 Seed-Selection vs Equal-Bagging Diagnostics' in md


def test_drawdown_factor_attribution_pins_idiomom_crash_culprit() -> None:
    m = _synth_market(T=90, N=6, seed=31)
    T, N = m['ret1'].shape
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )
    w_mom = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        w_mom[t] = project_c0_heavy_side(fac['factor_weights']['LAW_IDIOMOM'][t], m['alive'][t]).astype(np.float32)
    # Inject a concentrated 5-bar IdioMom crash drawdown at bars 40..44
    r_dd = m['ret1'].copy()
    for tb in range(40, 45):
        r_dd[tb] -= 0.08 * fac['factor_weights']['LAW_IDIOMOM'][tb - 1].astype(np.float32)

    rep = diagnose_4law_loadings_and_crash_risk(
        w_mom, m['X_odd'], m['X_even'], r_dd, m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, eval_slice=slice(10, T), cfg=FourLawCrashConfig(rolling_window=20),
    )
    dds = rep['worst_drawdown_factor_attribution']
    assert len(dds) >= 1
    assert dds[0]['primary_culprit'] == 'LAW_IDIOMOM'
    assert dds[0]['factor_contribs_pct']['LAW_IDIOMOM'] < -1.0


def test_colab_spec_opt16_firewall_symbols_and_synthetic_e2e(tmp_path: Path) -> None:
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent16_colab_cpu_bench_runner.remote_optlab_suite import (
        _extract_cpu_cli_commands,
        _extract_spec_symbol_refs,
        _resolve_dotted_ref,
        _rewrite_python_cmd,
        audit_spec_data_firewall,
    )

    spec_path = Path(__file__).resolve().parent / 'colab_bench_spec.json'
    assert spec_path.exists()
    spec = json.loads(spec_path.read_text())

    # 1. Exact Opt-16 firewall, CLI extraction, and symbol resolution verification
    fw = audit_spec_data_firewall(spec, 'roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/colab_bench_spec.json')
    assert fw['ok'] is True, f'Opt-16 firewall failed: {fw["issues"]}'

    cmds = _extract_cpu_cli_commands(spec, cuda_available=False)
    assert len(cmds) == 1, f'Expected exactly 1 CPU CLI command, got {cmds}'
    argv = _rewrite_python_cmd(cmds[0][1])
    assert '-m' in argv

    refs = _extract_spec_symbol_refs(spec)
    assert len(refs) >= 6
    for ref in refs:
        ok, detail = _resolve_dotted_ref('agent09_interpretability', ref)
        assert ok is True, f'Symbol resolution failed for {ref}: {detail}'

    # 2. Tiny synthetic end-to-end `run_colab_spec` smoke test (T=72, N=6 + 10-coin u60 transfer, <0.3s)
    T, N = 72, 6
    rng = np.random.default_rng(404)
    ts_all = pd.date_range('2023-12-26', periods=T, freq='4h').as_unit('ns')  # tz-naive ns matching load_crypto_bundle
    al = np.ones((T, N), dtype=bool)
    al[:, -1] = False
    vol_ref = np.full((T, N), 0.015, dtype=np.float32)
    Xo = rng.normal(0.0, 1.0, size=(T, N, 40)).astype(np.float32)
    Xe = np.abs(rng.normal(0.0, 1.0, size=(T, N, 24))).astype(np.float32)
    ret1 = rng.normal(0.0, 0.008, size=(T, N)).astype(np.float32)
    fund = rng.normal(0.0, 0.0001, size=(T, N)).astype(np.float32)
    syms = np.array([f'C{i}USDT' for i in range(N)])
    b_path = tmp_path / 'u16_synth_bundle.npz'
    np.savez_compressed(
        b_path,
        timestamps_ns=ts_all.astype('int64').to_numpy(),
        symbols=syms,
        btc_idx=np.array([0], dtype=np.int64),
        alive=al,
        ret1=ret1,
        funding=fund,
        vol_ref=vol_ref,
        v6=vol_ref,
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32), (T, N, N)).copy(),
        X_odd=Xo,
        X_even=Xe,
        data_sha256='synth_sha',
    )
    # Synthetic u60 superset (N60 = 10 -> 4 disjoint U44 coins!)
    N60 = 10
    b60_path = tmp_path / 'u60_synth_bundle.npz'
    np.savez_compressed(
        b60_path,
        timestamps_ns=ts_all.astype('int64').to_numpy(),
        symbols=np.array([f'C{i}USDT' for i in range(N60)]),
        btc_idx=np.array([0], dtype=np.int64),
        alive=np.ones((T, N60), dtype=bool),
        ret1=rng.normal(0.0, 0.008, size=(T, N60)).astype(np.float32),
        funding=rng.normal(0.0, 0.0001, size=(T, N60)).astype(np.float32),
        vol_ref=np.full((T, N60), 0.015, dtype=np.float32),
        v6=np.full((T, N60), 0.015, dtype=np.float32),
        btc_beta=np.ones((T, N60), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N60, dtype=np.float32), (T, N60, N60)).copy(),
        X_odd=rng.normal(0.0, 1.0, size=(T, N60, 40)).astype(np.float32),
        X_even=np.abs(rng.normal(0.0, 1.0, size=(T, N60, 24))).astype(np.float32),
        data_sha256='synth_sha60',
    )
    fac = build_canonical_4law_signals_and_factors(Xo, Xe, ret1, fund, vol_ref, al, btc_idx=0)
    w_cand = build_matched_execution_lin_eq4(fac['w_lin_eq4_unit'], al, target_gross=1.0)
    w_path = tmp_path / 'cand_synth.npz'
    np.savez_compressed(w_path, weights_4h=w_cand)

    seed_ts = pd.date_range('2023-06-01', periods=24, freq='4h', tz='UTC').as_unit('ns').astype('int64').to_numpy()
    s_path = tmp_path / 'seed_pre2024.npz'
    np.savez_compressed(
        s_path,
        R_val=rng.normal(0.001, 0.005, size=(2, 5, 24)),
        R_next_val=rng.normal(0.001, 0.005, size=(2, 5, 24)),
        val_timestamps=seed_ts,
        next_val_timestamps=seed_ts,
    )

    synth_spec = {
        'spec_version': 'v18.4_synth',
        'repo_root': str(tmp_path),
        'bundle_rel_path': 'u16_synth_bundle.npz',
        'u60_transfer_bundle_rel_path': 'u60_synth_bundle.npz',
        'transfer_horizons_bars': [1, 4],
        'oos_start': '2024-01-01',
        'oos_end': '2026-09-01',
        'static_drift_config': {'ewma_span': 8, 'min_obs_for_bias': 4},
        'four_law_config': {'rolling_window': 12},
        'budget_guard_config': {'ewma_span': 8, 'min_obs': 4},
        'candidates': [{'name': 'Synth_Lin4', 'agent': 'Opt-09', 'rel_path': 'cand_synth.npz', 'key': 'weights_4h'}],
        'pre2024_seed_jobs': [{'name': 'Synth_Pre2024_Seeds', 'rel_path': 'seed_pre2024.npz'}],
    }
    sp = tmp_path / 'synth_spec.json'
    sp.write_text(json.dumps(synth_spec))
    out_dir = tmp_path / 'out'
    rep = run_colab_spec(sp, out_dir)
    assert rep['n_candidates'] == 1
    assert rep['results'][0]['status'] == 'OK'
    assert rep['pre2024_transfer_stability'] is not None
    assert rep['pre2024_seed_diagnostics'][0]['status'] == 'OK'
    assert (out_dir / 'COLAB_V18_DIAGNOSTICS_REPORT.json').exists()
    assert (out_dir / 'COLAB_V18_DIAGNOSTICS_SUMMARY.md').exists()


def test_v185_threeway_static_scaling_illusion_opt11_adapter_and_delta() -> None:
    m = _synth_market(T=84, N=6, seed=91)
    T, N = m['ret1'].shape
    cfg = StaticDriftConfig(estimator='ewma', ewma_span=10, min_obs_for_bias=6)

    # 1. Pure risk-scaled static coin drift: W_t = m_t * c (zero orthogonal cross-sectional timing!)
    c = np.array([0.10, -0.10, 0.05, -0.05, 0.0, 0.0], dtype=np.float64)
    mult = 1.0 + 0.65 * np.sin(np.linspace(0.0, 6.0 * np.pi, T))
    W_scaled = (mult[:, None] * c[None, :]).astype(np.float32)

    parts = decompose_weights_static_vs_dynamic_causal(W_scaled, m['alive'], cfg=cfg)
    # Exact 3-way additive identity after warmup: W == W_static + W_static_scaling + W_ortho_timing
    recon3 = parts['W_static_causal'] + parts['W_static_scaling'] + parts['W_ortho_timing']
    assert float(np.max(np.abs(np.where(m['alive'], W_scaled, 0.0) - recon3))) < 1e-6
    # Pure orthogonal timing MUST vanish after warmup!
    assert float(np.max(np.abs(parts['W_ortho_timing'][12:]))) < 1e-5
    # Exact 0.00e+00 FP32 sign-odd across all 6 tensors
    parts_neg = decompose_weights_static_vs_dynamic_causal((-W_scaled).astype(np.float32), m['alive'], cfg=cfg)
    for k in parts:
        assert float(np.max(np.abs(parts[k] + parts_neg[k]))) == 0.0

    rep_sc = diagnose_dynamic_vs_static_coin_bias(
        W_scaled, m['ret1'], m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        eval_slice=slice(15, T), cfg=cfg,
    )
    assert rep_sc['weight_energy_partition']['pure_ortho_timing_var_share_pct'] < 0.05
    assert rep_sc['weight_energy_partition']['static_plus_scaling_var_share_pct'] > 99.9
    assert any('STATIC_SCALING_ILLUSION_ALERT' in a for a in rep_sc['alerts'])

    # 2. Opt-11 pre-2024 fold validation weights adapter (strictly < 2024-01-01 & purge_bars >= 1)
    rng = np.random.default_rng(92)
    S, Tv = 6, 48
    ts_ok = pd.date_range('2023-07-01', periods=Tv, freq='4h', tz='UTC')
    ts_bad = pd.date_range('2023-12-26', periods=Tv, freq='4h', tz='UTC')
    W_seeds = rng.normal(0.0, 0.06, size=(S, Tv, N)).astype(np.float32)
    r_f = m['ret1'][:Tv]
    f_f = m['funding'][:Tv]
    v_f = m['vol_ref'][:Tv]
    a_f = m['alive'][:Tv]
    with pytest.raises(ValueError, match='STRICT PRE-OOS GUARD VIOLATION'):
        audit_v18_trainer_pre2024_val_weights([W_seeds], [r_f], [f_f], [v_f], [a_f], [ts_bad], purge_bars=4)
    with pytest.raises(ValueError, match='purge_bars must be >= 1'):
        audit_v18_trainer_pre2024_val_weights([W_seeds], [r_f], [f_f], [v_f], [a_f], [ts_ok], purge_bars=0)

    seed_rep = audit_v18_trainer_pre2024_val_weights(
        [W_seeds, W_seeds], [r_f, r_f], [f_f, f_f], [v_f, v_f], [a_f, a_f], [ts_ok, ts_ok], purge_bars=4
    )
    assert seed_rep['n_folds'] == 2
    assert seed_rep['n_seeds'] == S
    assert seed_rep['weight_cosine_diversity'] is not None
    assert seed_rep['adapter_meta']['purge_bars'] == 4

    # 3. Mechanistic baseline vs V18 delta comparator (PROMOTE vs REJECT)
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )
    w_bal = build_matched_execution_lin_eq4(fac['w_lin_eq4_unit'], m['alive'], target_gross=1.0)
    w_over = np.zeros_like(w_bal)
    for t in range(T):
        w_over[t] = project_c0_heavy_side(fac['factor_weights']['LAW_IDIOMOM'][t], m['alive'][t]).astype(np.float32)
    rep_over = audit_weight_matrix_full(
        'Base_Overloaded', w_over, m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        eval_slice=slice(10, T), static_cfg=cfg, law_cfg=FourLawCrashConfig(rolling_window=20),
        guard_cfg=FourLawBudgetGuardConfig(ewma_span=10, min_obs=4),
    )
    rep_bal = audit_weight_matrix_full(
        'V18_Balanced', w_bal, m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], m['symbols'],
        eval_slice=slice(10, T), static_cfg=cfg, law_cfg=FourLawCrashConfig(rolling_window=20),
        guard_cfg=FourLawBudgetGuardConfig(ewma_span=10, min_obs=4),
    )
    d_promote = compare_v18_vs_v16_mechanistic_delta(rep_over, rep_bal)
    assert d_promote['promotion_verdict'] == 'PROMOTE_V18'
    assert 'M3_4LAW_BALANCE_NO_IDIOMOM_OVERLOAD' in d_promote['resolved_blockers']

    d_reject = compare_v18_vs_v16_mechanistic_delta(rep_bal, rep_over)
    assert d_reject['promotion_verdict'] == 'REJECT_V18_BLOCKER'
    assert 'M3_4LAW_BALANCE_NO_IDIOMOM_OVERLOAD' in d_reject['new_blocker_regressions']


def test_pillar6_horizon_decay_turnover_efficiency_and_oi_fragility() -> None:
    m = _synth_market(T=84, N=6, seed=131)
    T, N = m['ret1'].shape
    rng = np.random.default_rng(132)

    # Case A: Fast 1-bar white-noise alpha (decays completely at lag=1 -> FAST_ALPHA_DECAY_FRAGILITY)
    W_fast = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        raw = rng.normal(0.0, 0.12, size=N)
        W_fast[t] = project_c0_heavy_side(raw, m['alive'][t]).astype(np.float32)
    r_fast = rng.normal(0.0, 0.004, size=(T, N)).astype(np.float32)
    r_fast[1:] += 0.05 * W_fast[:-1]
    p6_fast = diagnose_horizon_decay_and_oi_fragility(
        W_fast, r_fast, m['funding'], m['vol_ref'], m['alive'], eval_slice=slice(10, T)
    )
    assert p6_fast['alpha_halflife_hours'] is not None and p6_fast['alpha_halflife_hours'] < 8.0
    assert any('FAST_ALPHA_DECAY_FRAGILITY' in a for a in p6_fast['alerts'])

    # Case B: Persistent smooth alpha + pure LAW_CROWD OI-feed dependency -> slow decay, HIGH_OI_FEED_DEPENDENCY
    fac = build_canonical_4law_signals_and_factors(
        m['X_odd'], m['X_even'], m['ret1'], m['funding'], m['vol_ref'], m['alive'], btc_idx=0
    )
    W_slow = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(T):
        tgt = fac['factor_weights']['LAW_CROWD'][t]
        w_prev = 0.85 * w_prev + 0.15 * tgt
        W_slow[t] = project_c0_heavy_side(w_prev, m['alive'][t]).astype(np.float32)
    r_slow = rng.normal(0.0, 0.003, size=(T, N)).astype(np.float32)
    r_slow[1:] += 0.06 * W_slow[:-1]
    p2_crowd = diagnose_4law_loadings_and_crash_risk(
        W_slow, m['X_odd'], m['X_even'], r_slow, m['funding'], m['vol_ref'], m['alive'],
        btc_idx=0, eval_slice=slice(10, T), cfg=FourLawCrashConfig(rolling_window=20),
    )
    p6_slow = diagnose_horizon_decay_and_oi_fragility(
        W_slow, r_slow, m['funding'], m['vol_ref'], m['alive'],
        p2_report=p2_crowd, eval_slice=slice(10, T),
    )
    assert p6_slow['pos_autocorr_lag1'] > 0.70
    assert p6_slow['alpha_halflife_hours'] is not None and p6_slow['alpha_halflife_hours'] >= 12.0
    assert p6_slow['edge_per_turn_bps'] > 10.0
    assert p6_slow['crowd_oi_weight_share_pct'] > 50.0
    assert any('HIGH_OI_FEED_DEPENDENCY' in a for a in p6_slow['alerts'])


def test_colab_bench_spec_json_valid_and_clean() -> None:
    spec_path = Path(__file__).resolve().parent / 'colab_bench_spec.json'
    assert spec_path.exists()
    spec = json.loads(spec_path.read_text())
    assert spec['compute_target'] == 'colab_cpu'
    assert spec['oos_end'] == '2026-09-01'
    assert spec['bundle_rel_path'].endswith('u16_binance_4h_bundle.npz')
    assert len(spec['candidates']) >= 8
    allowed_prefixes = (
        'checkpoints/rl_crypto_next/',
        'roles/rsi_20261115/rl_crypto_next/opt_lab/',
    )
    for item in spec['candidates']:
        assert item['rel_path'].startswith(allowed_prefixes)
