"""Unit & Invariant Tests for Round 4 Triple-Agent 1h Stack & Live Binance Execution Stress Simulator."""
from __future__ import annotations

import numpy as np
import pytest

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import load_weights_4h_from_npz
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    eval_1h_aum_capacity_and_ceiling,
    eval_binance_vip_fee_tiers,
    export_1h_candidate_npz,
    run_triple_agent_1h_stack,
    simulate_api_blackout_stress,
    simulate_partial_fill_and_min_notional,
    verify_triple_stack_invariants,
)


@pytest.fixture(scope='module')
def bundles():
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    qv = load_causal_4h_quote_vol(b4)
    return b4, b1, qv


def test_triple_agent_1h_stack_exact_invariants(bundles) -> None:
    b4, b1, qv = bundles
    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5'])
    inv = verify_triple_stack_invariants(b4, b1, w4, qv)
    assert inv['passed'], inv
    assert inv['causal_prefix_max_err'] == 0.0
    assert inv['sign_odd_fp32_max_err'] == 0.0
    assert inv['coin_perm_max_err'] < 1e-5
    assert inv['dead_coin_max_abs_w'] == 0.0
    assert inv['pre_oos_max_abs_w'] == 0.0
    assert inv['max_coin_abs'] <= 0.18 + 1e-6
    assert inv['max_gross'] <= 2.0 + 1e-6
    assert inv['max_abs_net'] <= 0.05 + 1e-5


def test_live_binance_stress_simulators_and_1h_export(bundles, tmp_path) -> None:
    b4, b1, qv = bundles
    w4 = load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5'])
    _, w1 = run_triple_agent_1h_stack(b4, b1, w4, qv)

    # VIP fee tiers strictly monotonic in fee rate
    vip = eval_binance_vip_fee_tiers(b1, w1)
    assert vip['VIP3_Inst_2p2bp']['sr_1h'] > vip['VIP1_Canonical_4p0bp']['sr_1h'] > vip['VIP0_Retail_5p0bp']['sr_1h']
    assert vip['VIP0_Retail_5p0bp']['sr_1h'] > vip['Stress_2x_8p0bp']['sr_1h'] > vip['Stress_3x_12p0bp']['sr_1h']

    # API blackout stress runs cleanly and preserves positive Sharpe
    bo = simulate_api_blackout_stress(b1, w1, durations_h=(4, 8), n_mc=20)
    assert bo['worst_6x8h_crash_blackout']['sr_1h'] > 1.5
    assert bo['monte_carlo_outages']['blackout_8h']['sr_p05_worst'] > 1.5

    # Partial fill and min-notional quantization
    pf = simulate_partial_fill_and_min_notional(b1, w1, account_sizes_usd=(5e4, 1e6))
    assert pf['partial_fill_85pct']['sr_1h'] > 2.0
    assert pf['min_notional_20usd_accounts']['$50k']['sr_1h'] > 2.0

    # AUM capacity ceiling monotonic
    cap = eval_1h_aum_capacity_and_ceiling(b4, b1, qv, w1, aum_grid=(1e6, 5e6, 2.5e7))
    assert cap['aum_curve']['$1M']['sr_1h'] > cap['aum_curve']['$5M']['sr_1h'] > cap['aum_curve']['$25M']['sr_1h']
    assert cap['aum_ceiling_sr_ge_2p0_usd_m'] > 20.0
    assert cap['aum_ceiling_sr_ge_1p5_usd_m'] > cap['aum_ceiling_sr_ge_2p0_usd_m']

    # Export 1h candidate npz
    exp = export_1h_candidate_npz(tmp_path / 'triple_test.npz', w1, b1, {'test': True})
    assert (tmp_path / 'triple_test.npz').is_file()
    assert (tmp_path / 'triple_test.npz.sha256').is_file()
    assert exp['max_abs_net'] <= 0.05 + 1e-5
