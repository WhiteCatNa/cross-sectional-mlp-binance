"""Causality & Zero-Masking Tests for Opt-09 Round 8 (`mech_audit_r8.py`)."""
from __future__ import annotations

import copy
import numpy as np

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import compute_crypto_fold_splits, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r7 import (
    slice_bundle_by_indices,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r8 import (
    MICRO4_PREREG_MASK,
    detect_causal_domain_flip_channels,
    fit_causal_walkforward_ridge_transfer,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def test_detect_causal_domain_flip_exact_prefix_invariance() -> None:
    b1 = _make_synthetic_bundle(T=300, N=12, seed=808)
    u16_1 = slice_bundle_by_indices(b1, list(range(0, 4)))
    u44_1 = slice_bundle_by_indices(b1, list(range(4, 12)))

    u16_2 = copy.deepcopy(u16_1)
    u44_2 = copy.deepcopy(u44_1)
    t_end = 180
    u16_2.ret1[t_end:] = 0.25
    u16_2.X_odd[t_end:] = -u16_2.X_odd[t_end:] + 0.5
    u44_2.ret1[t_end:] = -0.25
    u44_2.X_odd[t_end:] = 0.99

    f1 = detect_causal_domain_flip_channels(u16_1, u44_1, 30, t_end, horizon_bars=6, gap_thresh=0.005)
    f2 = detect_causal_domain_flip_channels(u16_2, u44_2, 30, t_end, horizon_bars=6, gap_thresh=0.005)
    assert f1 == f2


def test_ridge_transfer_exact_channel_mask_and_double_purged_causality() -> None:
    b1 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b2 = copy.deepcopy(b1)
    sp0 = compute_crypto_fold_splits(b1.timestamps, end_exclusive='2026-09-01')[0]
    b2.ret1[sp0.train_end:] = 0.25
    b2.funding[sp0.train_end:] = -0.05
    b2.X_odd[sp0.train_end:] = -b2.X_odd[sp0.train_end:] + 0.5

    fmask = [list(MICRO4_PREREG_MASK)] * 6
    c1 = fit_causal_walkforward_ridge_transfer(b1, fold_mask_channels=fmask, horizon_bars=42, ridge_lam=5000.0)[0]
    c2 = fit_causal_walkforward_ridge_transfer(b2, fold_mask_channels=fmask, horizon_bars=42, ridge_lam=5000.0)[0]

    assert float(np.max(np.abs(c1 - c2))) == 0.0
    for ch in MICRO4_PREREG_MASK:
        assert c1[ch] == 0.0
