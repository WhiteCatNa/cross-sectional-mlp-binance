"""Opt-09 Mechanistic Interpretability & V18 Factor-Crash Diagnostic Package.

Exports lightweight pure-NumPy/SciPy V18 diagnostic primitives (Cloud Rule V4 compliant;
zero heavy disk loads on import).
"""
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
    diagnose_drawdown_factor_attribution,
    diagnose_dynamic_vs_static_coin_bias,
    diagnose_film_crash_gating,
    diagnose_horizon_decay_and_oi_fragility,
    diagnose_seed_selection_vs_bagging,
    diagnose_transfer_factor_sign_stability,
    evaluate_v18_mechanistic_gates,
    project_c0_heavy_side,
    render_v18_colab_markdown_summary,
    run_colab_spec,
)

__all__ = [
    'FourLawBudgetGuardConfig',
    'FourLawCrashConfig',
    'StaticDriftConfig',
    'apply_causal_4law_budget_guard',
    'audit_v18_trainer_pre2024_val_weights',
    'audit_weight_matrix_full',
    'build_canonical_4law_signals_and_factors',
    'build_matched_execution_lin_eq4',
    'compare_v18_vs_v16_mechanistic_delta',
    'decompose_weights_static_vs_dynamic_causal',
    'diagnose_4law_loadings_and_crash_risk',
    'diagnose_drawdown_factor_attribution',
    'diagnose_dynamic_vs_static_coin_bias',
    'diagnose_film_crash_gating',
    'diagnose_horizon_decay_and_oi_fragility',
    'diagnose_seed_selection_vs_bagging',
    'diagnose_transfer_factor_sign_stability',
    'evaluate_v18_mechanistic_gates',
    'project_c0_heavy_side',
    'render_v18_colab_markdown_summary',
    'run_colab_spec',
]
