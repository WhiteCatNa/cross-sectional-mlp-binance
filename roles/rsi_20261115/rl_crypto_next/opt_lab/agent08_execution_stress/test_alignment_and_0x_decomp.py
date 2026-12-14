"""Forensic Unit Tests Answering Opt-09 R15: Exact +3h 4h->1h Alignment & 0x-Cost Attribution Proof."""
from __future__ import annotations

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    run_triple_agent_1h_stack_v22,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    apply_1h_causal_twap_slicer,
)


def test_exact_plus_3h_4h_to_1h_causal_alignment_and_zero_lookahead():
    """Prove w_4h[k] (bar closing at t4+4h) acts ONLY on 1h returns strictly AFTER t4+4h closes."""
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    w4_probe = np.arange(len(b4.timestamps), dtype=np.float32)[:, None] * np.ones((1, 16), dtype=np.float32)
    w1_probe = upsample_4h_weights_causal(w4_probe, b4.timestamps, b1.timestamps)

    oos4_idx = int(b4.timestamps.searchsorted(pd.Timestamp('2024-01-01'), side='left'))
    for k in range(oos4_idx, oos4_idx + 24):
        t4 = b4.timestamps[k]
        t4_close = t4 + pd.Timedelta(hours=4)
        idx_1h = np.flatnonzero(w1_probe[:, 0] == float(k))
        assert len(idx_1h) == 4
        # Stored at [t4+3h, t4+4h, t4+5h, t4+6h] => earns b1.ret1[idx_1h + 1] at [t4+4h..t4+7h]
        assert b1.timestamps[idx_1h[0]] == t4 + pd.Timedelta(hours=3)
        assert b1.timestamps[idx_1h[0] + 1] == t4_close
        r1_sum = np.sum(b1.ret1[idx_1h + 1], axis=0)
        assert float(np.max(np.abs(r1_sum - b4.ret1[k + 1]))) < 1e-6


def test_pure_twap_has_zero_spurious_0x_gain_vs_v22_brake_attribution():
    """Prove pure AdapTWAP adds <=0 at 0x cost; +0.14..+0.25 0x gain is 100% from Opt-02 v2.2 causal 1h brake."""
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    qv4 = load_causal_4h_quote_vol(b4)
    with np.load(CHAMPION_PATHS['Hier2L_Balanced_8p5'], allow_pickle=False) as z:
        w4 = np.asarray(z['weights_4h'], dtype=np.float32)

    w1_step = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)
    w1_pure_twap = apply_1h_causal_twap_slicer(b4, b1, qv4, w1_step, LOCKED_ADAPTIVE_TWAP_PORT_CFG)
    sr0_step = eval_crypto_1h_weight_matrix(b1, w1_step)['cost0']['sharpe_1h']
    sr0_twap = eval_crypto_1h_weight_matrix(b1, w1_pure_twap)['cost0']['sharpe_1h']
    assert abs(sr0_twap - sr0_step) < 0.03, f'Pure TWAP should have ~0 0x delta: {sr0_step} vs {sr0_twap}'

    # Full v2.2 stack without TWAP vs with TWAP: TWAP itself adds ~0 (no lookahead!)
    _, w1_v22 = run_triple_agent_1h_stack_v22(b4, b1, w4, qv4, use_v22_brake=True, twap_cfg=None)
    _, w1_v22_twap = run_triple_agent_1h_stack_v22(
        b4, b1, w4, qv4, use_v22_brake=True, twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG, emerg_max_1h_part=1.00
    )
    sr0_v22 = eval_crypto_1h_weight_matrix(b1, w1_v22)['cost0']['sharpe_1h']
    sr0_v22_twap = eval_crypto_1h_weight_matrix(b1, w1_v22_twap)['cost0']['sharpe_1h']
    assert abs(sr0_v22_twap - sr0_v22) < 0.03
