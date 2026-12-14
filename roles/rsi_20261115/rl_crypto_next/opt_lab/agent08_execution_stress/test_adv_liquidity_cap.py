"""Unit & Invariant Tests for Opt-08 Round 6 ADV Liquidity Cap, Emergency POV Guard & v2.2 Quad-Agent Stack."""
from __future__ import annotations

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    LOCKED_ADV_CAP_100M_50PCT,
    apply_causal_adv_weight_cap,
    run_triple_agent_1h_stack_v22,
    verify_stack_v22_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    hac_deflated_sharpe_ratio,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    eval_1h_metaorder_aum_capacity,
)

_FIXTURE = None


def _get_fixture():
    global _FIXTURE
    if _FIXTURE is None:
        b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
        b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
        qv4 = load_causal_4h_quote_vol(b4)
        with np.load(CHAMPION_PATHS['Hier2L_Balanced_8p5'], allow_pickle=False) as z:
            w4 = np.asarray(z['weights_4h'], dtype=np.float32)
        _FIXTURE = (b4, b1, qv4, w4)
    return _FIXTURE


def test_full_5stage_v22_adv_twap_pov_exact_invariants():
    b4, b1, qv4, w4 = _get_fixture()
    inv = verify_stack_v22_invariants(
        b4,
        b1,
        w4,
        qv4,
        adv_cap_cfg=LOCKED_ADV_CAP_100M_50PCT,
        twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG,
        emerg_max_1h_part=1.00,
    )
    assert inv['passed'], f'Full 5-stage invariants failed: {inv}'
    assert inv['causal_prefix_max_err'] == 0.0
    assert inv['sign_odd_fp32_max_err'] == 0.0
    assert inv['coin_perm_max_err'] < 1e-5
    assert inv['dead_coin_max_abs_w'] == 0.0
    assert inv['pre_oos_max_abs_w'] == 0.0
    assert inv['max_abs_net'] <= 0.05 + 1e-5


def test_adv_cap_and_emerg_pov_slash_peak_100m_participation():
    b4, b1, qv4, w4 = _get_fixture()
    _, diag = apply_causal_adv_weight_cap(b4, w4, qv4, LOCKED_ADV_CAP_100M_50PCT, return_diagnostics=True)
    assert diag['total_clipped_coin_bars'] > 0

    _, w1_uncapped = run_triple_agent_1h_stack_v22(b4, b1, w4, qv4, use_v22_brake=True)
    _, w1_guarded = run_triple_agent_1h_stack_v22(
        b4,
        b1,
        w4,
        qv4,
        adv_cap_cfg=LOCKED_ADV_CAP_100M_50PCT,
        use_v22_brake=True,
        twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG,
        emerg_pov_aum=100e6,
        emerg_max_1h_part=1.00,
    )
    cap_u = eval_1h_metaorder_aum_capacity(b4, b1, qv4, w1_uncapped, aum_grid=(1e8,))
    cap_g = eval_1h_metaorder_aum_capacity(b4, b1, qv4, w1_guarded, aum_grid=(1e8,))
    p_u = cap_u['metaorder_split_ac']['aum_curve']['$100M']['max_1h_part_pct']
    p_g = cap_g['metaorder_split_ac']['aum_curve']['$100M']['max_1h_part_pct']
    assert p_g < p_u * 0.40, f'Expected large drop in peak 1h part: uncapped={p_u}% vs guarded={p_g}%'
    assert p_g <= 100.05, f'Exact POV100 convex ray pullback violated: {p_g}% > 100.05%'


def test_v22_brake_cures_hier2l_kurtosis_below_50():
    b4, b1, qv4, w4 = _get_fixture()
    _, w1_v22 = run_triple_agent_1h_stack_v22(b4, b1, w4, qv4, use_v22_brake=True)
    ts = b1.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_idx = np.maximum(oix - 1, 0)
    we = w1_v22[prev_idx].astype(np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    nr1 = (
        np.sum(we * b1.ret1[oix] - we * b1.funding[oix], axis=1)
        - 0.0004 * np.sum(dw, axis=1)
        - 0.05 * np.sum(b1.vol_ref[prev_idx] * (dw ** 1.5), axis=1)
    )
    nr4 = pd.Series(nr1, index=ts[oix]).resample('4h').apply(lambda x: float(np.prod(1.0 + x) - 1.0)).to_numpy(np.float64)
    k4 = hac_deflated_sharpe_ratio(nr4, n_trials=390, max_lag=6)['excess_kurt']
    assert k4 <= 50.0, f'Expected Opt-02 v2.2 brake to cure Hier2L K4 <= 50, got {k4}'
