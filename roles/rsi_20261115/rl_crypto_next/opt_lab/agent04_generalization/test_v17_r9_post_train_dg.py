"""Unit tests for V17.1 / Round 9 Standalone DG-ValGate & Batched Exact Rank Kernels (Opt-04)."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    compute_crypto_fold_splits,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    sym_even_rank_torch,
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    compute_causal_dg_seed_weights,
    compute_val_per_coin_diagnostics_batch,
    sym_even_rank_batched,
    sym_odd_rank_batched,
)


@pytest.fixture(scope='module')
def frozen_b16_and_splits():
    _, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    return b16, splits


def test_dg_seed_gate_sign_even_perm_invariant_and_strictly_causal(frozen_b16_and_splits) -> None:
    b16, splits = frozen_b16_and_splits
    sp = splits[3]
    rng = np.random.default_rng(4901)
    S, N = 12, len(b16.symbols)
    L = sp.val_end - 1 - sp.val_start
    wv = rng.normal(0.0, 0.03, size=(S, L, N)).astype(np.float32)
    wv -= wv.mean(axis=-1, keepdims=True)
    wv *= b16.alive[sp.val_start:sp.val_end - 1][None, :, :]

    vm = eval_val_r6_metrics_batch(wv, b16, sp.val_start, sp.val_end)
    alpha, diag = compute_causal_dg_seed_weights(wv, vm, b16, sp.val_start, sp.val_end)
    assert abs(float(np.sum(alpha)) - 1.0) < 1e-10
    assert np.all(alpha >= 0.0)
    assert diag['n_eff'] >= 4.0

    # 1. Exact sign-evenness under (-w, -ret1, -funding)
    b_neg = copy.copy(b16)
    b_neg.ret1 = -b16.ret1
    b_neg.funding = -b16.funding
    vm_neg = eval_val_r6_metrics_batch(-wv, b_neg, sp.val_start, sp.val_end)
    alpha_neg, _ = compute_causal_dg_seed_weights(-wv, vm_neg, b_neg, sp.val_start, sp.val_end)
    assert float(np.max(np.abs(alpha - alpha_neg))) < 1e-12

    # 2. Exact coin-permutation invariance (zero TRX/XRP name bias!)
    perm = rng.permutation(N)
    b_perm = copy.copy(b16)
    b_perm.ret1 = b16.ret1[:, perm]
    b_perm.funding = b16.funding[:, perm]
    b_perm.vol_ref = b16.vol_ref[:, perm]
    b_perm.alive = b16.alive[:, perm]
    wv_perm = wv[:, :, perm]
    vm_perm = eval_val_r6_metrics_batch(wv_perm, b_perm, sp.val_start, sp.val_end)
    alpha_perm, _ = compute_causal_dg_seed_weights(wv_perm, vm_perm, b_perm, sp.val_start, sp.val_end)
    assert float(np.max(np.abs(alpha - alpha_perm))) < 1e-12

    # 3. Strict double-purged causality: corrupting ALL data >= val_end gives 0.00e+00 change!
    b_fut = copy.copy(b16)
    b_fut.ret1 = b16.ret1.copy(); b_fut.ret1[sp.val_end:] = 99.0
    b_fut.funding = b16.funding.copy(); b_fut.funding[sp.val_end:] = -50.0
    b_fut.vol_ref = b16.vol_ref.copy(); b_fut.vol_ref[sp.val_end:] = 10.0
    vm_fut = eval_val_r6_metrics_batch(wv, b_fut, sp.val_start, sp.val_end)
    alpha_fut, _ = compute_causal_dg_seed_weights(wv, vm_fut, b_fut, sp.val_start, sp.val_end)
    assert float(np.max(np.abs(alpha - alpha_fut))) == 0.0


def test_dg_seed_gate_penalizes_single_coin_hijacker_and_clones(frozen_b16_and_splits) -> None:
    b16, splits = frozen_b16_and_splits
    sp = splits[3]
    L = sp.val_end - 1 - sp.val_start
    N = len(b16.symbols)
    S = 12
    idx = np.arange(sp.val_start, sp.val_end - 1)
    r_val = b16.ret1[idx + 1]  # [L, N]
    al_val = b16.alive[idx].astype(np.float64)

    # Seed 0: Broad alpha across ALL 16 coins (small sign(r) on every coin)
    w_broad = 0.015 * np.sign(r_val) * al_val
    w_broad -= w_broad.mean(axis=-1, keepdims=True)

    # Seed 1: Single-coin hero (concentrated solely on coin 0, near-zero on others)
    w_hero = np.zeros((L, N), dtype=np.float64)
    w_hero[:, 0] = 0.14 * np.sign(r_val[:, 0])
    w_hero[:, 1:] = -w_hero[:, [0]] / float(N - 1)
    w_hero *= al_val

    rng = np.random.default_rng(4902)
    wv = np.zeros((S, L, N), dtype=np.float32)
    wv[0] = w_broad.astype(np.float32)
    wv[1] = w_hero.astype(np.float32)
    for s in range(2, S):
        w_r = rng.normal(0.0, 0.02, size=(L, N))
        w_r -= w_r.mean(axis=-1, keepdims=True)
        wv[s] = (w_r * al_val).astype(np.float32)

    cd = compute_val_per_coin_diagnostics_batch(wv, b16, sp.val_start, sp.val_end)
    # Broad seed must have strictly higher ex_top1_sr2, higher breadth, and lower HHI excess than single-coin hero!
    assert cd['ex_top1_sr2'][0] > cd['ex_top1_sr2'][1] + 1.0
    assert cd['coin_breadth_frac'][0] > cd['coin_breadth_frac'][1] + 0.20
    assert cd['gross_hhi_excess'][1] > cd['gross_hhi_excess'][0] + 0.05

    vm = eval_val_r6_metrics_batch(wv, b16, sp.val_start, sp.val_end)
    alpha, _ = compute_causal_dg_seed_weights(wv, vm, b16, sp.val_start, sp.val_end)
    assert alpha[0] > alpha[1], f'Broad seed should beat single-coin hero: {alpha[0]} vs {alpha[1]}'


def test_batched_exact_rank_bit_exact_fp32_parity_and_equivariance() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4903)
    for N in (60, 45, 28, 16, 11):
        B, C = 8, 22
        x = torch.randn((B, N, C), generator=g)
        x[:, 0, 0] = x[:, 1, 0]  # Exact ties!
        alive = (torch.rand((B, N), generator=g) > 0.25).to(torch.float32)
        alive[:, :3] = 1.0

        for sm in ('core_env', 'unit_span'):
            rb = sym_odd_rank_batched(x, alive, scale_mode=sm)
            ref = torch.stack([sym_odd_rank_torch(x[:, :, c], alive, scale_mode=sm) for c in range(C)], dim=-1)
            # Bit-exact 0.00e+00 FP32 parity!
            assert float((rb - ref).abs().max().item()) == 0.0
            # Exact 0.00e+00 sign-odd equivariance!
            rb_neg = sym_odd_rank_batched(-x, alive, scale_mode=sm)
            assert float((rb + rb_neg).abs().max().item()) == 0.0
            # Exact 0.00e+00 coin-permutation equivariance!
            perm = torch.randperm(N, generator=g)
            rb_p = sym_odd_rank_batched(x[:, perm, :], alive[:, perm], scale_mode=sm)
            assert float((rb_p - rb[:, perm, :]).abs().max().item()) == 0.0

            eb = sym_even_rank_batched(x.abs(), alive, scale_mode=sm)
            eref = torch.stack([sym_even_rank_torch(x[:, :, c].abs(), alive, scale_mode=sm) for c in range(C)], dim=-1)
            assert float((eb - eref).abs().max().item()) == 0.0
