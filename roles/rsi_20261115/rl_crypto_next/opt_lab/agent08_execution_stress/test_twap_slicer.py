"""Unit & Invariant Tests for Opt-08 Round 5 1h Causal TWAP Slicer & Metaorder Capacity Engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    run_triple_agent_1h_stack,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_COIN_CFG,
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    TwapSlicerConfig,
    apply_1h_causal_twap_slicer,
    eval_1h_metaorder_aum_capacity,
    verify_twap_slicer_invariants,
)


_CACHE = None


def _load_real_fixture():
    global _CACHE
    if _CACHE is None:
        b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
        b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
        qv4 = load_causal_4h_quote_vol(b4)
        with np.load(CHAMPION_PATHS['Hier2L_Balanced_8p5'], allow_pickle=False) as z:
            key = 'weights_4h' if 'weights_4h' in z else 'weights'
            w4 = np.asarray(z[key], dtype=np.float32)
        _, w1_tri = run_triple_agent_1h_stack(b4, b1, w4, qv4)
        _CACHE = (b4, b1, qv4, w4, w1_tri)
    return _CACHE


def test_twap_slicer_all_modes_exact_invariants():
    b4, b1, qv4, _, w1_tri = _load_real_fixture()
    cfgs = [
        TwapSlicerConfig(slice_mode='fixed', fixed_k=2),
        TwapSlicerConfig(slice_mode='fixed', fixed_k=4),
        LOCKED_ADAPTIVE_TWAP_PORT_CFG,
        LOCKED_ADAPTIVE_TWAP_COIN_CFG,
    ]
    for cfg in cfgs:
        inv = verify_twap_slicer_invariants(b4, b1, qv4, w1_tri, cfg)
        assert inv['passed'], f'Failed invariants for {cfg.slice_mode}: {inv}'
        assert inv['causal_prefix_max_err'] == 0.0
        assert inv['sign_odd_fp32_max_err'] == 0.0
        assert inv['coin_perm_max_err'] < 1e-5
        assert inv['dead_coin_max_abs_w'] == 0.0
        assert inv['pre_oos_max_abs_w'] == 0.0
        assert inv['max_abs_net'] <= 0.05 + 1e-5


def test_twap_slicer_emergency_gross_cut_immediate_bypass():
    b4, b1, qv4, _, w1_tri = _load_real_fixture()
    # Construct synthetic 1h target with a sharp 50% flash-crash gross cut on a non-boundary bar
    w_syn = w1_tri.copy()
    oos1 = int(b1.timestamps.searchsorted(pd.Timestamp('2024-02-01'), side='left'))
    # Find a bar with substantial gross exposure and hour % 4 == 3
    t_start = oos1
    while int(b1.timestamps[t_start].hour) % 4 != 3 or float(np.sum(np.abs(w_syn[t_start]))) < 0.5:
        t_start += 1
    w_syn[t_start + 1] = (0.40 * w_syn[t_start]).astype(np.float32)

    cfg = TwapSlicerConfig(slice_mode='fixed', fixed_k=4, emergency_gross_ratio=0.90)
    w_out, diag = apply_1h_causal_twap_slicer(b4, b1, qv4, w_syn, cfg, return_diagnostics=True)
    # Emergency 60% gross cut MUST execute immediately (K=1), not slowly over 4 hours!
    assert diag['n_emergency_bypasses'] >= 1
    assert float(np.max(np.abs(w_out[t_start + 1] - w_syn[t_start + 1]))) < 1e-5


def test_metaorder_split_parity_at_k1_and_capacity_gain():
    b4, b1, qv4, w4, w1_tri = _load_real_fixture()
    # On pure 4h-boundary step weights (K=1 everywhere), metaorder_split_ac == bar_level_ac!
    w1_step = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)
    cap_step = eval_1h_metaorder_aum_capacity(
        b4, b1, qv4, w1_step, aum_grid=(1e6, 5e7)
    )
    sr_bar = cap_step['bar_level_ac']['aum_curve']['$50M']['sr_1h']
    sr_split = cap_step['metaorder_split_ac']['aum_curve']['$50M']['sr_1h']
    assert abs(sr_bar - sr_split) < 1e-3, f'K=1 parity violated: bar={sr_bar} vs split={sr_split}'

    # Under Adaptive TWAP, institutional $100M impact drag MUST drop and SR>=2.0 ceiling MUST expand!
    w1_twap = apply_1h_causal_twap_slicer(b4, b1, qv4, w1_tri, LOCKED_ADAPTIVE_TWAP_PORT_CFG)
    cap_1shot = eval_1h_metaorder_aum_capacity(b4, b1, qv4, w1_tri, aum_grid=(1e6, 5e7, 1e8))
    cap_twap = eval_1h_metaorder_aum_capacity(b4, b1, qv4, w1_twap, aum_grid=(1e6, 5e7, 1e8))
    assert (
        cap_twap['metaorder_split_ac']['aum_curve']['$100M']['ann_impact_drag_pct']
        < cap_1shot['metaorder_split_ac']['aum_curve']['$100M']['ann_impact_drag_pct']
    )
    assert (
        cap_twap['metaorder_split_ac']['aum_ceiling_sr_ge_2p0_usd_m']
        > cap_1shot['metaorder_split_ac']['aum_ceiling_sr_ge_2p0_usd_m']
    )


def test_auditor1_r29_explicit_sign_odd_with_flipped_ret1_on_twap_and_pov():
    """Explicit Auditor 1 R29 verification: flip BOTH target_w -> -target_w AND signed b1.ret1/funding/X_odd
    (keeping unsigned vol_ref / quote_vol positive) and verify 0.00e+00 on BOTH TWAP & TWAP+POV100."""
    import dataclasses
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
        apply_1h_causal_twap_with_emerg_pov,
    )

    b4, b1, qv4, _, w1_tri = _load_real_fixture()
    b4_f = dataclasses.replace(
        b4,
        ret1=(-b4.ret1).astype(np.float32),
        funding=(-b4.funding).astype(np.float32),
        X_odd=(-b4.X_odd).astype(np.float32),
    )
    b1_f = dataclasses.replace(
        b1,
        ret1=(-b1.ret1).astype(np.float32),
        funding=(-b1.funding).astype(np.float32),
        X_odd=(-b1.X_odd).astype(np.float32),
    )
    w_neg = (-w1_tri).astype(np.float32)

    for cfg in (
        TwapSlicerConfig(slice_mode='fixed', fixed_k=2),
        TwapSlicerConfig(slice_mode='fixed', fixed_k=4),
        LOCKED_ADAPTIVE_TWAP_PORT_CFG,
        LOCKED_ADAPTIVE_TWAP_COIN_CFG,
    ):
        wa = apply_1h_causal_twap_slicer(b4, b1, qv4, w1_tri, cfg)
        wb = apply_1h_causal_twap_slicer(b4_f, b1_f, qv4, w_neg, cfg)
        assert float(np.max(np.abs(wa + wb))) == 0.0, f'Non-zero odd error on {cfg.slice_mode}'

    wa_pov = apply_1h_causal_twap_with_emerg_pov(
        b4, b1, qv4, w1_tri, LOCKED_ADAPTIVE_TWAP_PORT_CFG, emerg_pov_aum=100e6, emerg_max_1h_part=1.00
    )
    wb_pov = apply_1h_causal_twap_with_emerg_pov(
        b4_f, b1_f, qv4, w_neg, LOCKED_ADAPTIVE_TWAP_PORT_CFG, emerg_pov_aum=100e6, emerg_max_1h_part=1.00
    )
    assert float(np.max(np.abs(wa_pov + wb_pov))) == 0.0, 'Non-zero odd error on TWAP+POV100'

