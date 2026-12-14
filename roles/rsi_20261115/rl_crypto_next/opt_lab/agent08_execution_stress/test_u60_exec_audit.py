"""Unit & Invariant Tests for Opt-08 Round 8 Cross-Universe `u60` Execution Audit."""
from __future__ import annotations

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    apply_causal_trade_throttle,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.u60_exec_audit import (
    audit_u60_vs_u16_liquidity_structure,
    build_causal_4law_factor_weights,
    eval_4h_aum_capacity_and_ceiling,
    verify_u60_baseline_invariants,
)


def test_u60_baseline_and_throttle_exact_invariants():
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b60 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz')
    qv16 = load_causal_4h_quote_vol(b16)
    qv60 = load_causal_4h_quote_vol(b60)

    # 1. Liquidity structure sanity
    struct = audit_u60_vs_u16_liquidity_structure(b16, qv16, b60, qv60)
    assert struct['u60']['n_symbols'] == 60
    assert struct['u16']['n_symbols'] == 16
    assert struct['u16_share_of_u60_total_vol_pct'] > 75.0
    assert struct['u60']['n_coins_med4h_lt_1m'] >= 5

    # 2. Exact 0.00e+00 causality, FP32 sign-odd, <1e-5 perm, Hard C0 on u60 with 30d-median $2M floor
    inv = verify_u60_baseline_invariants(b60, qv60, liq_floor_4h_usd=2e6)
    assert inv['passed'], f'u60 baseline invariant fail: {inv}'
    assert inv['causal_prefix_max_err'] == 0.0
    assert inv['sign_odd_fp32_max_err'] == 0.0
    assert inv['coin_perm_max_err'] < 1e-5
    assert inv['max_abs_net'] <= 0.05 + 1e-5

    # 3. Verify Opt-08 LOCKED_UNIFORM_R3_CFG + $2M causal floor slashes u60 $25M peak participation & impact drag!
    w60_raw = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=0.0)
    w60_f2m = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=2e6)
    w60_opt = apply_causal_trade_throttle(b60, w60_f2m, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=qv60)

    cap_raw = eval_4h_aum_capacity_and_ceiling(b60, qv60, w60_raw, aum_grid=(1e6, 2.5e7))
    cap_opt = eval_4h_aum_capacity_and_ceiling(b60, qv60, w60_opt, aum_grid=(1e6, 2.5e7))
    assert cap_opt['aum_curve']['$25M']['max_4h_part_pct'] < cap_raw['aum_curve']['$25M']['max_4h_part_pct'] * 0.25
    assert cap_opt['aum_curve']['$25M']['ann_impact_drag_pct'] < cap_raw['aum_curve']['$25M']['ann_impact_drag_pct'] * 0.50
