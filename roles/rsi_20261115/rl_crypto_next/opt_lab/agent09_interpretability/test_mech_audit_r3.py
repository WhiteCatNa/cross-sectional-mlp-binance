"""Unit & Hard-Invariant Tests for Opt-09 Round 3 (`mech_audit_r3.py`)."""
from __future__ import annotations

import copy
import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r3 import (
    aggregate_seeds_signodd,
    apply_causal_dispersion_vol_rescaling,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def test_seed_aggregators_exact_sign_odd_and_perm_equivariance() -> None:
    rng = np.random.default_rng(101)
    sw = rng.normal(0.0, 0.08, size=(12, 80, 16))
    vg = np.tensordot(np.linspace(0.05, 0.12, 12) / np.sum(np.linspace(0.05, 0.12, 12)), sw, axes=([0], [0]))
    perm = rng.permutation(16)

    for mode in ('val_gated', 'equal_weight', 'shrink50_eq_vg', 'trimmed_mean_2', 'median_seed'):
        out = aggregate_seeds_signodd(sw, vg, mode)
        out_neg = aggregate_seeds_signodd(-sw, -vg, mode)
        out_perm = aggregate_seeds_signodd(sw[:, :, perm], vg[:, perm], mode)
        assert float(np.max(np.abs(out + out_neg))) < 1e-12, f'{mode} violated sign-odd symmetry'
        assert float(np.max(np.abs(out[:, perm] - out_perm))) < 1e-12, f'{mode} violated coin-perm equivariance'


def test_dispersion_vol_rescaling_exact_causal_signodd_perm_and_c0() -> None:
    b1 = _make_synthetic_bundle(T=200, N=10, seed=55)
    b2 = copy.deepcopy(b1)
    rng = np.random.default_rng(77)
    w1 = rng.normal(0.0, 0.08, size=(200, 10))
    w1[:25] = 0.0
    w1[~b1.alive] = 0.0

    # Corrupt future >= t0
    t0 = 120
    w2 = w1.copy()
    w2[t0:] = -w2[t0:] + 0.15
    b2.vol_ref[t0:] = 0.25
    b2.X_even[t0:] = -0.95

    # Permuted bundle
    perm = rng.permutation(10)
    b_perm = copy.deepcopy(b1)
    b_perm.alive = b1.alive[:, perm]
    b_perm.vol_ref = b1.vol_ref[:, perm]
    b_perm.X_even = b1.X_even[:, perm, :]

    for mode, gamma in (
        ('const_gross_direction_only', 0.0),
        ('causal_inv_vol_timing', 0.0),
        ('actual_plus_disp_gate', 0.35),
        ('causal_inv_vol_plus_disp', 0.35),
    ):
        o1 = apply_causal_dispersion_vol_rescaling(w1, b1, mode=mode, gamma_disp=gamma)
        o2 = apply_causal_dispersion_vol_rescaling(w2, b2, mode=mode, gamma_disp=gamma)
        o_neg = apply_causal_dispersion_vol_rescaling(-w1, b1, mode=mode, gamma_disp=gamma)
        o_perm = apply_causal_dispersion_vol_rescaling(w1[:, perm], b_perm, mode=mode, gamma_disp=gamma)

        # 0.00e+00 causal prefix invariance
        assert float(np.max(np.abs(o1[:t0] - o2[:t0]))) == 0.0, f'{mode} leaked future info'
        # Exact sign-odd equivariance (X_even unchanged under sign flip)
        assert float(np.max(np.abs(o1 + o_neg))) < 1e-12, f'{mode} violated sign-odd'
        # Exact coin-permutation equivariance
        assert float(np.max(np.abs(o1[:, perm] - o_perm))) < 1e-12, f'{mode} violated perm'
        # Hard C0 compliance
        assert float(np.max(np.abs(o1))) <= 0.18 + 1e-12
        assert float(np.max(np.sum(np.abs(o1), axis=1))) <= 2.0 + 1e-12
        assert float(np.max(np.abs(np.sum(o1, axis=1)))) < 1e-10
        assert float(np.max(np.abs(o1[~b1.alive]))) == 0.0
        assert float(np.max(np.abs(o1[:25]))) == 0.0
