"""Unit tests for Opt-09 Round 16 (Clean-Tail Zero-Param Ortho-Meta, PnL Accounting & Bilateral Spanning)."""
from __future__ import annotations

import dataclasses
import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r16 import (
    bilateral_spanning_pair,
    blend_zero_param_clean_ortho_4h,
)


def _make_synthetic_bundle(T: int = 120, N: int = 16, seed: int = 42) -> CryptoMarketBundle:
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2024-01-01', periods=T, freq='4h', tz='UTC')
    syms = [f'COIN{i}USDT' for i in range(N)]
    ret1 = rng.normal(0.0, 0.015, size=(T, N)).astype(np.float32)
    funding = rng.normal(0.0, 0.0002, size=(T, N)).astype(np.float32)
    vol_ref = np.abs(rng.normal(0.015, 0.004, size=(T, N))).astype(np.float32) + 0.005
    alive = np.ones((T, N), dtype=bool)
    alive[:, -1] = False  # 1 dead coin to verify strict dead_coin == 0
    return CryptoMarketBundle(
        timestamps=ts,
        symbols=syms,
        btc_idx=0,
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=vol_ref.copy(),
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to(np.eye(N, dtype=np.float32), (T, N, N)).copy(),
        X_odd=np.zeros((T, N, 40), dtype=np.float32),
        X_even=np.zeros((T, N, 24), dtype=np.float32),
        data_sha256='synthetic',
    )


def test_blend_zero_param_clean_ortho_causal_signodd_perm_and_c0() -> None:
    T, N = 120, 16
    rng = np.random.default_rng(7)
    b = _make_synthetic_bundle(T=T, N=N, seed=7)
    wa = rng.normal(0.0, 0.09, size=(T, N)).astype(np.float32)
    wb = rng.normal(0.0, 0.06, size=(T, N)).astype(np.float32)
    wa[:10] = 0.0
    wb[:10] = 0.0

    for mode, max_net in [('raw_50_50', 0.05), ('causal_vol_parity', 0.05), ('causal_vol_parity', 0.0)]:
        w_clean, diag = blend_zero_param_clean_ortho_4h(
            b, wa, wb, mode=mode, warmup_bars=15, max_net=max_net
        )
        assert w_clean.shape == (T, N)
        assert w_clean.dtype == np.float32
        assert np.all(np.isfinite(w_clean))
        assert float(np.max(np.abs(w_clean[:, -1]))) == 0.0  # dead coin exact zero
        assert float(np.max(np.abs(w_clean[:10]))) == 0.0    # inactive pre-OOS zero
        assert float(np.max(np.abs(w_clean))) <= 0.18 + 1e-6
        assert float(np.max(np.sum(np.abs(w_clean), axis=1))) <= 2.0 + 1e-5
        assert float(np.max(np.abs(np.sum(w_clean, axis=1)))) <= max_net + 1e-5

        # 1. Exact 0.00e+00 prefix causality
        cut = 70
        wa_p, wb_p = wa.copy(), wb.copy()
        wa_p[cut + 1:] = -3.0 * wa_p[cut + 1:] + 0.07
        wb_p[cut + 1:] = 2.5 * wb_p[cut + 1:] - 0.04
        b_p = dataclasses.replace(
            b,
            ret1=b.ret1.copy(),
            funding=b.funding.copy(),
            vol_ref=b.vol_ref.copy(),
        )
        b_p.ret1[cut + 1:] *= -4.0
        b_p.funding[cut + 1:] += 0.01
        b_p.vol_ref[cut + 1:] *= 3.0
        w_poison, _ = blend_zero_param_clean_ortho_4h(
            b_p, wa_p, wb_p, mode=mode, warmup_bars=15, max_net=max_net
        )
        assert float(np.max(np.abs(w_clean[:cut + 1] - w_poison[:cut + 1]))) == 0.0

        # 2. Exact 0.00e+00 FP32 sign-odd equivariance
        b_neg = dataclasses.replace(
            b,
            ret1=(-b.ret1).astype(np.float32),
            funding=(-b.funding).astype(np.float32),
        )
        w_neg, _ = blend_zero_param_clean_ortho_4h(
            b_neg, (-wa).astype(np.float32), (-wb).astype(np.float32),
            mode=mode, warmup_bars=15, max_net=max_net,
        )
        assert float(np.max(np.abs(w_clean + w_neg))) == 0.0

        # 3. Coin-permutation equivariance
        perm = rng.permutation(N)
        inv_perm = np.argsort(perm)
        b_perm = dataclasses.replace(
            b,
            symbols=[b.symbols[i] for i in perm],
            ret1=b.ret1[:, perm].copy(),
            funding=b.funding[:, perm].copy(),
            vol_ref=b.vol_ref[:, perm].copy(),
            alive=b.alive[:, perm].copy(),
        )
        w_perm, _ = blend_zero_param_clean_ortho_4h(
            b_perm, wa[:, perm], wb[:, perm],
            mode=mode, warmup_bars=15, max_net=max_net,
        )
        assert float(np.max(np.abs(w_clean - w_perm[:, inv_perm]))) < 1e-6


def test_bilateral_spanning_pair_detects_orthogonal_alpha() -> None:
    rng = np.random.default_rng(123)
    idx = pd.date_range('2024-01-01', periods=800, freq='1D', tz='UTC')
    a = pd.Series(rng.normal(0.0005, 0.004, size=800), index=idx)
    eps = pd.Series(rng.normal(0.0006, 0.003, size=800), index=idx)
    b = 0.7 * a + eps
    res = bilateral_spanning_pair('A', a, 'B', b)
    assert res['b_over_a_t_nw'] > 3.0
    assert res['b_over_a_alpha_ann_pct'] > 10.0

    # Pure scaling has zero residual alpha
    b_scaled = 0.5 * a
    res0 = bilateral_spanning_pair('A', a, 'B_scaled', b_scaled)
    assert abs(res0['b_over_a_alpha_ann_pct']) < 1e-4
    assert abs(res0['a_over_b_alpha_ann_pct']) < 1e-4
