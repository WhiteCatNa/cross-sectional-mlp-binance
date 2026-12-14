"""Unit Tests for Opt-08 Round 7 Extreme Binance Microstructure Stress & TWAP/POV Plateau Audit."""
from __future__ import annotations

import numpy as np

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    run_triple_agent_1h_stack_v22,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.stress_microstructure import (
    eval_crash_liquidity_drought_stress,
    eval_funding_shock_stress,
    eval_subhour_latency_curve,
    eval_twap_pov_plateau_audit,
    eval_vol_regime_spread_widening,
)


def test_microstructure_stress_suite_consistency():
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    qv4 = load_causal_4h_quote_vol(b4)
    with np.load(CHAMPION_PATHS['Hier2L_Balanced_8p5'], allow_pickle=False) as z:
        w4 = np.asarray(z['weights_4h'], dtype=np.float32)
    _, w1 = run_triple_agent_1h_stack_v22(b4, b1, w4, qv4, use_v22_brake=True)

    # 1. Funding shock stress
    fs = eval_funding_shock_stress(b1, w1)
    assert abs(fs['fund_0x']['ann_funding_pnl_pct']) < 1e-6
    assert abs(fs['fund_2x']['ann_funding_pnl_pct'] - 2.0 * fs['fund_1x']['ann_funding_pnl_pct']) < 0.02

    # 2. Vol-regime spread widening monotonically increases drag
    sw = eval_vol_regime_spread_widening(b1, w1)
    assert sw['base_canonical']['ann_extra_spread_drag_pct'] == 0.0
    assert sw['severe_2x_spread_shock']['ann_extra_spread_drag_pct'] > sw['realistic_spread_shock']['ann_extra_spread_drag_pct'] > 0.0
    assert sw['realistic_spread_shock']['sr_1h'] <= sw['base_canonical']['sr_1h'] + 1e-6

    # 3. Sub-hour latency curve finite & anchored cleanly at +0m..+60m
    lat = eval_subhour_latency_curve(b1, w1)
    assert lat['+0m']['sr_retention_pct'] == 100.0
    assert 85.0 <= lat['+60m']['sr_retention_pct'] <= 102.0

    # 4. Crash liquidity drought strictly increases impact / lowers ceiling
    dr = eval_crash_liquidity_drought_stress(b4, b1, qv4, w1, aum_grid=(5e7, 1e8))
    assert dr['drought_split_ac']['aum_ceiling_sr_ge_2p0_usd_m'] < dr['normal_split_ac']['aum_ceiling_sr_ge_2p0_usd_m']

    # 5. TWAP/POV plateau audit runs cleanly and shows flat plateau (>=95% across all neighbors)
    pl = eval_twap_pov_plateau_audit(
        b4, b1, qv4, w1,
        part_k2_grid=(0.015, 0.025),
        part_k4_grid=(0.040, 0.060),
        pov_grid=(0.75, 1.00),
    )
    assert pl['twap_3x3_summary']['frac_neighbors_ge_95pct'] == 1.0
    assert pl['emerg_pov_4pt_sweep'][0]['max_1h_part_at_100m_pct'] <= pl['emerg_pov_4pt_sweep'][1]['max_1h_part_at_100m_pct'] + 1e-3
