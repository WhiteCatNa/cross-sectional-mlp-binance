"""Unit & Hard-Invariant Tests for Opt-09 Round 5 (`mech_audit_r5.py`)."""
from __future__ import annotations

import copy
import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import compute_crypto_fold_splits, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r5 import (
    LinearSignOddActor,
    fit_causal_walkforward_ridge40_coefs,
    jobson_korkie_memmel_sharpe_test,
)


def test_linear_signodd_actor_exact_zero_fp32_odd_and_perm_equivariance() -> None:
    rng = np.random.default_rng(505)
    actor = LinearSignOddActor(rng.normal(size=40), scale=1.5)
    s_odd = torch.tensor(rng.normal(size=(4, 16, 42)), dtype=torch.float32)
    s_even = torch.tensor(rng.normal(size=(4, 16, 30)), dtype=torch.float32)

    out = actor(s_odd, s_even)
    out_neg = actor(-s_odd, s_even)
    assert float(torch.max(torch.abs(out + out_neg)).item()) == 0.0

    perm = torch.tensor(rng.permutation(16), dtype=torch.long)
    out_perm = actor(s_odd[:, perm, :], s_even[:, perm, :])
    assert float(torch.max(torch.abs(out[:, perm] - out_perm)).item()) == 0.0


def test_walkforward_ridge40_strict_double_purged_causality() -> None:
    """Corrupting fold-0 validation & test periods (>= sp0.train_end) MUST produce 0.00e+00 diff in fold-0 Ridge coefs."""
    b1 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b2 = copy.deepcopy(b1)
    sp0 = compute_crypto_fold_splits(b1.timestamps, end_exclusive='2026-09-01')[0]

    # Corrupt everything from train_end onward (purge + val + test)
    b2.ret1[sp0.train_end:] = 0.25
    b2.funding[sp0.train_end:] = -0.05
    b2.X_odd[sp0.train_end:] = -b2.X_odd[sp0.train_end:] + 0.5

    c1 = fit_causal_walkforward_ridge40_coefs(b1, horizon_bars=6, ridge_lam=5000.0)[0]
    c2 = fit_causal_walkforward_ridge40_coefs(b2, horizon_bars=6, ridge_lam=5000.0)[0]
    assert float(np.max(np.abs(c1 - c2))) == 0.0


def test_memmel_sharpe_difference_sanity() -> None:
    rng = np.random.default_rng(777)
    a = rng.normal(0.0012, 0.006, size=900)
    b = rng.normal(0.0001, 0.006, size=900)

    same = jobson_korkie_memmel_sharpe_test(a, a)
    assert same['delta_sr_ann'] == 0.0
    assert same['z_stat_memmel'] == 0.0

    diff = jobson_korkie_memmel_sharpe_test(a, b)
    assert diff['z_stat_memmel'] > 3.0
    assert diff['p_val_memmel'] < 0.003
