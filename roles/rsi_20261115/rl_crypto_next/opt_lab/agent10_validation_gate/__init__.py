"""Opt-10: Statistical Validation, Bailey PBO/CSCV, Romano-Wolf StepM, and 8-Point Auto-Promotion Gatekeeper.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent10_validation_gate/`.
Operates strictly on frozen `<= 2026-09-01` bundles and existing/sibling checkpoints.
"""
from .promotion_gate import (
    GATE_VERSION,
    GateConfig,
    audit_sibling_reports,
    calibrate_hansen_spa_result,
    compare_strategies_paired_calibrated,
    compute_cscv_pbo,
    compute_effective_trials_diagnostics,
    compute_romano_wolf_stepm,
    discover_live_v_gen_records,
    evaluate_candidate,
    evaluate_disjoint_universe_transfer,
    phipson_smyth_p_and_cp_ci,
    run_gatekeeper_round,
    scan_opt_lab_artifacts,
    scan_trial_ledger,
    verify_transform_callable_invariants,
    verify_weight_callable_invariants,
)

__all__ = [
    'GATE_VERSION',
    'GateConfig',
    'audit_sibling_reports',
    'calibrate_hansen_spa_result',
    'compare_strategies_paired_calibrated',
    'compute_cscv_pbo',
    'compute_effective_trials_diagnostics',
    'compute_romano_wolf_stepm',
    'discover_live_v_gen_records',
    'evaluate_candidate',
    'evaluate_disjoint_universe_transfer',
    'phipson_smyth_p_and_cp_ci',
    'run_gatekeeper_round',
    'scan_opt_lab_artifacts',
    'scan_trial_ledger',
    'verify_transform_callable_invariants',
    'verify_weight_callable_invariants',
]
