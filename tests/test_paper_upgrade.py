"""Unit tests for paper_upgrade statistical, cross-market, and theoretical modules."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from paper_upgrade.external_validity import (
    replicate_anti_anchor_on_real_panel,
    run_monte_carlo_theorem_verification,
    simulate_two_sleeve_cross_market,
)
from paper_upgrade.multiple_testing import (
    _cumret_to_daily,
    deflated_sharpe_ratio,
    effective_num_trials,
    expected_max_sharpe,
    hansen_spa_test,
    model_confidence_set,
    probabilistic_sharpe_ratio,
    white_reality_check,
)
from paper_upgrade.structural_significance import ledoit_wolf_sharpe_test, paired_structural_bootstrap


def test_psr_dsr_monotonicity_and_zero_skill_behavior():
    rng = np.random.default_rng(42)
    r_pos = rng.normal(0.002, 0.01, size=1000)  # strong positive skill
    r_zero = rng.normal(0.0, 0.01, size=1000)
    r_zero = r_zero - np.mean(r_zero)  # exact zero sample Sharpe -> PSR == 0.5

    psr_pos = probabilistic_sharpe_ratio(r_pos, sr_benchmark_ann=0.0, periods_per_year=365.0)
    psr_zero = probabilistic_sharpe_ratio(r_zero, sr_benchmark_ann=0.0, periods_per_year=365.0)
    assert psr_pos > 0.99
    assert abs(psr_zero - 0.5) < 1e-6

    # DSR must strictly decrease as trial count K increases
    d10 = deflated_sharpe_ratio(r_pos, n_trials=10, sr_std_ann=0.5)['dsr']
    d100 = deflated_sharpe_ratio(r_pos, n_trials=100, sr_std_ann=0.5)['dsr']
    d500 = deflated_sharpe_ratio(r_pos, n_trials=500, sr_std_ann=0.5)['dsr']
    assert d10 >= d100 >= d500
    assert expected_max_sharpe(100, 0.5) > expected_max_sharpe(10, 0.5) > 0.0


def test_effective_trials_bounds():
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 0.01, size=(500, 1))
    # Identical columns -> N_eff == 1
    same_df = pd.DataFrame(np.repeat(base, 5, axis=1), columns=[f's{i}' for i in range(5)])
    eff_same = effective_num_trials(same_df)
    assert abs(eff_same['n_eff_eig'] - 1.0) < 1e-6

    # Independent columns -> N_eff close to M
    ind_df = pd.DataFrame(rng.normal(0.0, 0.01, size=(1000, 5)), columns=[f'i{i}' for i in range(5)])
    eff_ind = effective_num_trials(ind_df)
    assert 4.5 <= eff_ind['n_eff_eig'] <= 5.0


def test_wrc_spa_mcs_detect_dominant_model_and_reject_noise():
    rng = np.random.default_rng(123)
    T = 600
    noise = pd.DataFrame({f'm{i}': rng.normal(0.0, 0.01, size=T) for i in range(6)})
    wrc_n = white_reality_check(noise, block_len=10, n_boot=300, seed=1)
    spa_n = hansen_spa_test(noise, block_len=10, n_boot=300, seed=1)
    assert spa_n['p_lower'] <= spa_n['p_consistent'] <= spa_n['p_upper'] + 1e-12
    assert wrc_n['p_wrc'] > 0.05

    # Inject one genuinely superior model
    with_alpha = noise.copy()
    with_alpha['alpha'] = rng.normal(0.004, 0.01, size=T)
    wrc_a = white_reality_check(with_alpha, block_len=10, n_boot=300, seed=2)
    spa_a = hansen_spa_test(with_alpha, block_len=10, n_boot=300, seed=2)
    mcs_a = model_confidence_set(with_alpha, block_len=10, n_boot=300, seed=2)
    assert wrc_a['p_wrc'] < 0.01
    assert spa_a['p_consistent'] < 0.01
    assert mcs_a.iloc[0]['model'] == 'alpha'
    assert bool(mcs_a.iloc[0]['in_mcs_95']) is True


def test_ledoit_wolf_and_paired_structural_bootstrap():
    rng = np.random.default_rng(99)
    T = 500
    base = rng.normal(0.0002, 0.01, size=T)
    cand = base + rng.normal(0.0015, 0.004, size=T)
    lw = ledoit_wolf_sharpe_test(base, cand, block_len=10, n_boot=300, seed=11)
    assert lw['delta_sharpe_ann'] > 1.0
    assert lw['p_one_sided_lw'] < 0.05
    assert lw['p_two_sided_lw'] < 0.10

    st = paired_structural_bootstrap(
        base, cand,
        base_1d_2x=base - 0.0005, cand_1d_2x=cand - 0.0002,
        base_to_1d=np.full(T, 0.10), cand_to_1d=np.full(T, 0.06),
        base_net_1d=np.full(T, 0.08), cand_net_1d=np.full(T, 0.005),
        block_len=10, n_boot=200, seed=11,
    )
    assert st['turnover_reduction']['rel_reduction_pct'] > 30.0
    assert st['turnover_reduction']['p_one_sided_reduced'] == 0.0
    assert st['net_bias_reduction']['abs_bias_reduction'] > 0.07


def test_monte_carlo_propositions_match_closed_form_within_2pct():
    mc = run_monte_carlo_theorem_verification(seed=2026)
    for row in mc['proposition_1_blowup']:
        assert row['rel_err_c_pct'] < 2.0
        assert abs(row['theo_error_var_inflation'] - row['emp_error_var_inflation']) / row['theo_error_var_inflation'] < 0.05
    for row in mc['proposition_2_anti_anchor']:
        assert row['rel_err_gamma_pct'] < 2.0
        assert row['rel_err_corr_pct'] < 2.0
        assert abs(row['emp_ortho_corr_mean']) < 0.01


def test_cross_market_simulator_strict_prefix_causality():
    """Perturbing future prices after day K must not change simulated returns up to day K."""
    rng = np.random.default_rng(77)
    T, N = 220, 12
    dates = pd.date_range('2020-01-01', periods=T, freq='B')
    log_r = rng.normal(0.0002, 0.015, size=(T, N))
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(log_r, axis=0)), index=dates, columns=[f'A{i}' for i in range(N)])

    prices_pert = prices.copy()
    cut = 160
    prices_pert.iloc[cut:] *= 3.0  # Massive future shock after index 160

    r_orig = simulate_two_sleeve_cross_market(
        prices, modes=(('nr', 'no_reinflate', True),), cov_window=30, return_series=True,
    )
    r_pert = simulate_two_sleeve_cross_market(
        prices_pert, modes=(('nr', 'no_reinflate', True),), cov_window=30, return_series=True,
    )
    # Anti-anchor helper must also run cleanly on synthetic prices
    aa = replicate_anti_anchor_on_real_panel(prices)
    assert aa['raw_residual_corrector']['mean_gamma_hat'] < 0.0
    # Strict day-by-day prefix invariance before cut index (signal at t <= cut-2, return at t+1 <= cut-1)
    dates_orig = pd.DatetimeIndex(r_orig['series']['nr']['dates'])
    cut_date = prices.index[cut - 1]
    keep = dates_orig <= cut_date
    assert keep.sum() > 50
    assert np.allclose(r_orig['series']['nr']['r1'][keep], r_pert['series']['nr']['r1'][keep], atol=1e-12)


def test_cumret_to_daily_roundtrip():
    rng = np.random.default_rng(12)
    r = pd.DataFrame({'a': rng.normal(0.0005, 0.005, size=100), 'b': rng.normal(-0.0002, 0.004, size=100)})
    cum = (1.0 + r).cumprod() - 1.0
    rec = _cumret_to_daily(cum)
    assert np.allclose(r.to_numpy(), rec.to_numpy(), atol=1e-12)
