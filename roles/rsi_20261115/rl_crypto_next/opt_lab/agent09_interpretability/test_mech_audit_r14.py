"""Exact Causality, Sign-Odd, Convex-C0 & Theoretical TWAP Impact Tests for Opt-09 Round 14 (`mech_audit_r14.py`)."""
from __future__ import annotations

import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r14 import (
    apply_causal_1h_delay,
    apply_causal_1h_twap,
)


def test_causal_1h_delay_and_twap_exact_invariants_and_convex_c0() -> None:
    rng = np.random.default_rng(1414)
    T, N = 160, 16
    w1 = rng.normal(0.0, 0.05, size=(T, N))
    w1 -= np.mean(w1, axis=1, keepdims=True)
    w1 = np.clip(w1, -0.18, 0.18)
    w1[:20] = 0.0

    t0 = 100
    w2 = w1.copy()
    w2[t0:] = -w2[t0:] + 0.09
    perm = rng.permutation(N)

    for fn in (
        lambda x: apply_causal_1h_delay(x, 2),
        lambda x: apply_causal_1h_twap(x, 4),
    ):
        o1 = fn(w1)
        o2 = fn(w2)
        o_neg = fn(-w1)
        o_perm = fn(w1[:, perm])
        assert float(np.max(np.abs(o1[:t0] - o2[:t0]))) == 0.0
        assert float(np.max(np.abs(o1 + o_neg))) == 0.0
        assert float(np.max(np.abs(o1[:, perm] - o_perm))) == 0.0
        assert float(np.max(np.abs(o1))) <= float(np.max(np.abs(w1))) + 1e-12
        assert float(np.max(np.abs(np.sum(o1, axis=1)))) <= float(np.max(np.abs(np.sum(w1, axis=1)))) + 1e-12
        assert float(np.max(np.abs(o1[:20]))) == 0.0


def test_twap4_exact_50pct_impact_cost_reduction_on_step_rebalance() -> None:
    """Splitting a single step rebalance into 4 equal 1h slices cuts sum(|dw|^1.5) by EXACT 50.0%."""
    w_step = np.zeros((20, 2), dtype=np.float64)
    w_step[8:, 0] = 0.12
    w_step[8:, 1] = -0.12
    w_twap4 = apply_causal_1h_twap(w_step, 4)

    dw_step = np.abs(np.diff(w_step, axis=0, prepend=0.0))
    dw_twap = np.abs(np.diff(w_twap4, axis=0, prepend=0.0))
    imp_step = float(np.sum(dw_step ** 1.5))
    imp_twap = float(np.sum(dw_twap ** 1.5))
    assert abs(imp_twap / imp_step - 0.5) < 1e-12
    assert abs(float(np.sum(dw_twap)) - float(np.sum(dw_step))) < 1e-12  # identical L1 fee!
