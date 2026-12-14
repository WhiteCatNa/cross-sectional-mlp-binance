"""End-to-End Causality, Exact Sign-Odd & C0 Tests for Opt-09 Round 13 (`mech_audit_r13.py`)."""
from __future__ import annotations

import copy
import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r12 import (
    precompute_legacy_c1_exact,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r13 import (
    build_plateau_averaged_portfolio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit_r6 import (
    _make_synthetic_family_suite,
)


def test_plateau_averaged_portfolio_exact_causal_signodd_and_c0() -> None:
    b1, all1, seeds1 = _make_synthetic_family_suite(T=220, N=10, seed=1313)
    b2 = copy.deepcopy(b1)
    all2 = copy.deepcopy(all1)
    seeds2 = copy.deepcopy(seeds1)

    t0 = 145
    b2.ret1[t0:] = 0.25
    b2.funding[t0:] = -0.05
    b2.vol_ref[t0:] = 0.20
    b2.v6[t0:] = 0.24
    b2.cov_shrunk[t0:] = b2.cov_shrunk[t0:] * 3.0
    b2.X_odd[t0:] = -b2.X_odd[t0:] + 0.5
    for k in all2:
        all2[k]['weights_4h'][t0:] = -all2[k]['weights_4h'][t0:] + 0.08
    for k in seeds2:
        sw, vg = seeds2[k]
        sw[:, t0:] = -sw[:, t0:] + 0.08
        vg[t0:] = -vg[t0:] + 0.08

    c1_1 = precompute_legacy_c1_exact(b1, all1)
    c1_2 = precompute_legacy_c1_exact(b2, all2)

    u1, bal1 = build_plateau_averaged_portfolio(
        b1, c1_1, all1, seeds1, lambdas=(0.25, 0.75), alphas=(0.20, 0.25), oos_start_idx=30, max_net=0.05,
    )
    u2, bal2 = build_plateau_averaged_portfolio(
        b2, c1_2, all2, seeds2, lambdas=(0.25, 0.75), alphas=(0.20, 0.25), oos_start_idx=30, max_net=0.05,
    )
    assert float(np.max(np.abs(u1[:t0] - u2[:t0]))) == 0.0
    assert float(np.max(np.abs(bal1[:t0] - bal2[:t0]))) == 0.0

    # Exact sign-odd equivariance
    b_neg = copy.deepcopy(b1)
    b_neg.ret1 = -b1.ret1
    b_neg.funding = -b1.funding
    b_neg.X_odd = -b1.X_odd
    all_neg = {k: {**v, 'weights_4h': -v['weights_4h']} for k, v in all1.items()}
    seeds_neg = {k: (-sw, -vg) for k, (sw, vg) in seeds1.items()}
    c1_neg = precompute_legacy_c1_exact(b_neg, all_neg)
    u_neg, bal_neg = build_plateau_averaged_portfolio(
        b_neg, c1_neg, all_neg, seeds_neg, lambdas=(0.25, 0.75), alphas=(0.20, 0.25), oos_start_idx=30, max_net=0.05,
    )
    assert float(np.max(np.abs(u1 + u_neg))) < 1e-12
    assert float(np.max(np.abs(bal1 + bal_neg))) < 1e-12

    for w_out in (u1, bal1):
        assert float(np.max(np.abs(w_out))) <= 0.18 + 1e-10
        assert float(np.max(np.sum(np.abs(w_out), axis=1))) <= 2.0 + 1e-10
        assert float(np.max(np.abs(np.sum(w_out, axis=1)))) <= 0.05 + 1e-10
        assert float(np.max(np.abs(w_out[~b1.alive]))) == 0.0
        assert float(np.max(np.abs(w_out[:30]))) == 0.0
