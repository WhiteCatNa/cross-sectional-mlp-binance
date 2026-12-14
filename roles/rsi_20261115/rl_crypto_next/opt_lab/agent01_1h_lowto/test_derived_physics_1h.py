"""Strict Invariant Tests for 1h Derived Macro Physics Engine (`derived_physics_1h.py`)."""
from __future__ import annotations

import copy

import numpy as np

from roles.rsi_20261115.rl_crypto_next.hourly_1h.test_hourly_1h_mode_b import _make_synthetic_1h_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.derived_physics_1h import (
    DERIVED_1H_EVEN_NAMES,
    DERIVED_1H_ODD_NAMES,
    augment_hourly_bundle_with_derived_physics,
    compute_derived_1h_macro_physics_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    resolve_1h_v2_stream_spec,
)


def test_derived_1h_physics_exact_causality_odd_even_perm_and_dead_zero() -> None:
    """Verify 0.00e+00 168-bar future-poison causality, sign-odd/even, perm equivariance & dead-coin zeroing."""
    bundle = _make_synthetic_1h_bundle(T=320, N=16, seed=404)
    d_odd, d_even = compute_derived_1h_macro_physics_panels(bundle)
    assert d_odd.shape == (320, 16, len(DERIVED_1H_ODD_NAMES))
    assert d_even.shape == (320, 16, len(DERIVED_1H_EVEN_NAMES))
    assert np.all(np.isfinite(d_odd)) and np.all(np.isfinite(d_even))

    # 1. Exact 0.00e+00 dead-coin masking
    dead = ~bundle.alive
    assert float(np.max(np.abs(d_odd[dead]))) == 0.0
    assert float(np.max(np.abs(d_even[dead]))) == 0.0

    # 2. Exact 0.00e+00 sign-odd / sign-even under BOTH X_odd-only flip AND full (X_odd, ret1, funding) flip!
    for full_flip in (False, True):
        b_neg = copy.deepcopy(bundle)
        b_neg.X_odd = -b_neg.X_odd
        if full_flip:
            b_neg.ret1 = -b_neg.ret1
            b_neg.funding = -b_neg.funding
        do_n, de_n = compute_derived_1h_macro_physics_panels(b_neg)
        assert float(np.max(np.abs(d_odd + do_n))) == 0.0, f'Odd parity err (full_flip={full_flip})'
        assert float(np.max(np.abs(d_even - de_n))) == 0.0, f'Even parity err (full_flip={full_flip})'

    # 3. Exact 0.00e+00 168-bar future-poison causal prefix invariance on [:cut]
    cut = 320 - 168
    b_pois = copy.deepcopy(bundle)
    rng = np.random.default_rng(999)
    b_pois.X_odd[cut:] = rng.normal(0.0, 50.0, size=b_pois.X_odd[cut:].shape).astype(np.float32)
    b_pois.X_even[cut:] = rng.uniform(0.0, 50.0, size=b_pois.X_even[cut:].shape).astype(np.float32)
    b_pois.ret1[cut:] = rng.uniform(-0.5, 0.5, size=b_pois.ret1[cut:].shape).astype(np.float32)
    b_pois.vol_ref[cut:] = rng.uniform(0.05, 1.0, size=b_pois.vol_ref[cut:].shape).astype(np.float32)
    b_pois.cov_shrunk[cut:] = b_pois.cov_shrunk[cut:] * 25.0
    do_p, de_p = compute_derived_1h_macro_physics_panels(b_pois)
    assert float(np.max(np.abs(d_odd[:cut] - do_p[:cut]))) == 0.0
    assert float(np.max(np.abs(d_even[:cut] - de_p[:cut]))) == 0.0

    # 4. Exact coin-permutation equivariance (strictly < 1e-6, target 0.00e+00)
    perm = rng.permutation(16)
    b_perm = copy.deepcopy(bundle)
    b_perm.symbols = [b_perm.symbols[i] for i in perm]
    b_perm.X_odd = b_perm.X_odd[:, perm, :]
    b_perm.X_even = b_perm.X_even[:, perm, :]
    b_perm.ret1 = b_perm.ret1[:, perm]
    b_perm.funding = b_perm.funding[:, perm]
    b_perm.v6 = b_perm.v6[:, perm]
    b_perm.vol_ref = b_perm.vol_ref[:, perm]
    b_perm.alive = b_perm.alive[:, perm]
    b_perm.cov_shrunk = b_perm.cov_shrunk[:, perm, :][:, :, perm]
    do_pm, de_pm = compute_derived_1h_macro_physics_panels(b_perm)
    assert float(np.max(np.abs(do_pm - d_odd[:, perm, :]))) < 1e-6
    assert float(np.max(np.abs(de_pm - d_even[:, perm, :]))) < 1e-6


def test_augmented_bundle_routes_all_derived_laws_to_macro_anchor() -> None:
    """Verify `resolve_1h_v2_stream_spec` routes ALL 9 derived laws strictly into Macro Anchor streams."""
    bundle = _make_synthetic_1h_bundle(T=120, N=16, seed=505)
    aug = augment_hourly_bundle_with_derived_physics(bundle)
    assert aug.X_odd.shape == (120, 16, 44)
    assert aug.X_even.shape == (120, 16, 19)
    # Original bundle untouched!
    assert bundle.X_odd.shape == (120, 16, 36)

    spec = resolve_1h_v2_stream_spec(aug.odd_names, aug.even_names)
    assert aug.even_names.index('e_mkt_pc1_absorb_168h') not in spec.base.even_xs_idx
    macro_all = {aug.odd_names[i] for i in spec.macro_price_idx + spec.macro_carry_full_idx + spec.macro_crowd_idx}
    micro_all = {aug.odd_names[i] for i in spec.micro_price_idx + spec.micro_carry_full_idx}
    for nm in DERIVED_1H_ODD_NAMES:
        assert nm in macro_all, f'{nm} was not routed to Macro Anchor!'
        assert nm not in micro_all, f'{nm} leaked into Micro stream!'
