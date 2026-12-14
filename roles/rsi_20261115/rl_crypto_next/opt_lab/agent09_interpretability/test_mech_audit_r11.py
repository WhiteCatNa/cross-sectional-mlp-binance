"""Exact Causality, Sign-Odd, Permutation & Hard C0 Tests for Opt-09 Round 11 (`mech_audit_r11.py`)."""
from __future__ import annotations

import copy
import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r11 import (
    apply_causal_prestagger_v6_ddfreeze_heavyside,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def test_ddfreeze_heavyside_exact_causal_signodd_perm_and_c0() -> None:
    b1 = _make_synthetic_bundle(T=220, N=10, seed=1111)
    b2 = copy.deepcopy(b1)
    rng = np.random.default_rng(1112)
    w1 = rng.normal(0.005, 0.05, size=(220, 10))
    w1[:30] = 0.0
    w1[~b1.alive] = 0.0

    # Corrupt future >= t0
    t0 = 140
    w2 = w1.copy()
    w2[t0:] = -w2[t0:] + 0.08
    b2.ret1[t0:] = 0.25
    b2.funding[t0:] = -0.05
    b2.vol_ref[t0:] = 0.20
    b2.v6[t0:] = 0.25
    b2.cov_shrunk[t0:] = b2.cov_shrunk[t0:] * 3.0

    # Sign-flipped market + weights
    b_neg = copy.deepcopy(b1)
    b_neg.ret1 = -b1.ret1
    b_neg.funding = -b1.funding

    # Coin-permuted market + weights
    perm = rng.permutation(10)
    b_perm = copy.deepcopy(b1)
    b_perm.alive = b1.alive[:, perm]
    b_perm.ret1 = b1.ret1[:, perm]
    b_perm.funding = b1.funding[:, perm]
    b_perm.vol_ref = b1.vol_ref[:, perm]
    b_perm.v6 = b1.v6[:, perm]
    b_perm.cov_shrunk = b1.cov_shrunk[:, perm, :][:, :, perm]

    for kw in (
        dict(dd_freeze_start=None, dd_brake_slope=0.0),
        dict(dd_freeze_start=0.012, dd_brake_slope=0.0),
        dict(dd_freeze_start=0.012, dd_brake_slope=8.0, dd_brake_floor=0.65),
    ):
        o1 = apply_causal_prestagger_v6_ddfreeze_heavyside(b1, w1, max_net=0.05, **kw)
        o2 = apply_causal_prestagger_v6_ddfreeze_heavyside(b2, w2, max_net=0.05, **kw)
        o_neg = apply_causal_prestagger_v6_ddfreeze_heavyside(b_neg, -w1, max_net=0.05, **kw)
        o_perm = apply_causal_prestagger_v6_ddfreeze_heavyside(b_perm, w1[:, perm], max_net=0.05, **kw)

        assert float(np.max(np.abs(o1[:t0] - o2[:t0]))) == 0.0
        assert float(np.max(np.abs(o1 + o_neg))) < 1e-12
        assert float(np.max(np.abs(o1[:, perm] - o_perm))) < 1e-12
        assert float(np.max(np.abs(o1))) <= 0.18 + 1e-12
        assert float(np.max(np.sum(np.abs(o1), axis=1))) <= 2.0 + 1e-12
        assert float(np.max(np.abs(np.sum(o1, axis=1)))) <= 0.05 + 1e-10
        assert float(np.max(np.abs(o1[~b1.alive]))) == 0.0
        assert float(np.max(np.abs(o1[:30]))) == 0.0
