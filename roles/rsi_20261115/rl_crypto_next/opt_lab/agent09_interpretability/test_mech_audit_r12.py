"""Bit-Exact Equivalence & Hard C0 Test for Opt-09 Round 12 (`mech_audit_r12.py`)."""
from __future__ import annotations

import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r6 import (
    build_v17_mechanistic_blend,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r12 import (
    build_plateau_point_exact,
    precompute_legacy_c1_exact,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit_r6 import (
    _make_synthetic_family_suite,
)


def test_plateau_fast_builder_bit_exact_with_round6_and_strict_maxnet() -> None:
    b, all40, seeds = _make_synthetic_family_suite(T=220, N=10, seed=1212)
    w_c1 = precompute_legacy_c1_exact(b, all40)

    u_ref, bal_ref = build_v17_mechanistic_blend(
        b, all40, seeds,
        seed_mode='shrink50_eq_vg', use_heavy_side_c0=True, use_ema25_basis=True,
        drop_v16_fam4_clone=True, oos_start_idx=30,
    )
    u_fast, bal_fast = build_plateau_point_exact(
        b, w_c1, all40, seeds,
        shrink_lambda=0.50, ema_alpha=0.25, oos_start_idx=30, max_net=0.05,
    )
    assert float(np.max(np.abs(u_ref - u_fast))) == 0.0
    assert float(np.max(np.abs(bal_ref - bal_fast))) == 0.0

    # Strict exact-zero max_net=0.00 check
    u_0, bal_0 = build_plateau_point_exact(
        b, w_c1, all40, seeds,
        shrink_lambda=0.50, ema_alpha=0.25, oos_start_idx=30, max_net=0.0,
    )
    assert float(np.max(np.abs(np.sum(u_0, axis=1)))) < 1e-11
    assert float(np.max(np.abs(np.sum(bal_0, axis=1)))) < 1e-11
