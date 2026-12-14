"""Unit & Disjointness Tests for Opt-09 Round 7 (`mech_audit_r7.py`)."""
from __future__ import annotations

import copy
import numpy as np

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import (
    build_causal_canonical_factors,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r7 import (
    slice_bundle_by_indices,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def test_slice_bundle_disjointness_and_exact_tensor_preservation() -> None:
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b60 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz')
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    b44 = slice_bundle_by_indices(b60, u44_idx)

    assert len(b44.symbols) == 44
    assert len(set(b44.symbols) & u16_set) == 0
    assert b44.ret1.shape == (b60.ret1.shape[0], 44)
    assert b44.cov_shrunk.shape == (b60.ret1.shape[0], 44, 44)
    assert np.array_equal(b44.ret1[:, 0], b60.ret1[:, u44_idx[0]])
    assert np.array_equal(b44.cov_shrunk[:, 0, 1], b60.cov_shrunk[:, u44_idx[0], u44_idx[1]])


def test_sliced_bundle_causal_factors_exact_prefix_invariance() -> None:
    b1 = _make_synthetic_bundle(T=400, N=12, seed=707)
    s1 = slice_bundle_by_indices(b1, list(range(4, 12)))
    s2 = copy.deepcopy(s1)
    t0 = 260
    s2.ret1[t0:] = 0.25
    s2.X_odd[t0:] = -s2.X_odd[t0:] + 0.5
    s2.X_even[t0:] = 0.99

    f1 = build_causal_canonical_factors(s1, start='2023-12-01', end='2024-01-05')
    f2 = build_causal_canonical_factors(s2, start='2023-12-01', end='2024-01-05')
    for k in f1['factor_weights_full']:
        assert float(np.max(np.abs(f1['factor_weights_full'][k][:t0] - f2['factor_weights_full'][k][:t0]))) == 0.0
