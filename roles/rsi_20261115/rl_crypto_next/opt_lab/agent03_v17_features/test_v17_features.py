"""Unit, invariance, causality, parity, permutation, routing, and BTC-absent tests for V17 Physics Features (Round 3)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import eval_crypto_weight_matrix, load_transfer_bundles_60_to_16
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    make_synthetic_btc_absent_bundle,
    permute_bundle,
    signal_to_c0_weights,
    verify_panel_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    CARRY_V17_BASIS_ONLY_IDX,
    CARRY_V17_FULL_IDX,
    CROWD_V17_IDX,
    EVEN_CARRY_CROWD_V17_IDX,
    ORTHO_PHYSICS_V17_ALL_IDX,
    ORTHO_PHYSICS_V17_BASIS_IDX,
    ORTHO_PHYSICS_V17_NONBASIS_IDX,
    PRICE_V17_CLEAN_IDX,
    PRICE_V17_FULL_IDX,
    PRICE_V17_PURE_IDX,
    PRICE_V17_SLOW_IDX,
    V17_NEW_EVEN_DIM,
    V17_NEW_ODD_DIM,
    V17_STATE_EVEN_DIM,
    V17_STATE_ODD_DIM,
    XS_EVEN_V17_IDX,
    causal_even_gate_route_sleeves,
    compute_derived_physics_v17_panels,
    compute_v17_new_physics_panels,
)


@pytest.fixture(scope='module')
def frozen_bundles():
    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    return b60, b16


def test_v17_stream_index_contracts():
    assert V17_STATE_ODD_DIM == 67
    assert V17_STATE_EVEN_DIM == 42
    for idx_t in (
        PRICE_V17_FULL_IDX, PRICE_V17_CLEAN_IDX, PRICE_V17_PURE_IDX, PRICE_V17_SLOW_IDX,
        CARRY_V17_FULL_IDX, CARRY_V17_BASIS_ONLY_IDX, CROWD_V17_IDX,
        ORTHO_PHYSICS_V17_ALL_IDX, ORTHO_PHYSICS_V17_BASIS_IDX, ORTHO_PHYSICS_V17_NONBASIS_IDX,
    ):
        assert all(0 <= i < V17_STATE_ODD_DIM for i in idx_t)
    assert all(0 <= i < V17_STATE_EVEN_DIM for i in XS_EVEN_V17_IDX)
    assert all(0 <= i < V17_STATE_EVEN_DIM for i in EVEN_CARRY_CROWD_V17_IDX)
    assert 2 not in PRICE_V17_CLEAN_IDX and 14 not in PRICE_V17_CLEAN_IDX
    assert 2 not in PRICE_V17_PURE_IDX and 14 not in PRICE_V17_PURE_IDX
    assert set(PRICE_V17_PURE_IDX).isdisjoint(set(CARRY_V17_FULL_IDX))
    assert set(PRICE_V17_PURE_IDX).isdisjoint(set(CROWD_V17_IDX))
    assert set(CARRY_V17_BASIS_ONLY_IDX).isdisjoint(set(CROWD_V17_IDX))
    assert set(ORTHO_PHYSICS_V17_BASIS_IDX).isdisjoint(set(ORTHO_PHYSICS_V17_NONBASIS_IDX))
    assert 44 not in PRICE_V17_PURE_IDX and 62 not in PRICE_V17_PURE_IDX
    assert 38 in EVEN_CARRY_CROWD_V17_IDX and 40 in EVEN_CARRY_CROWD_V17_IDX


def test_v17_new_physics_exact_invariants_u16_and_u60(frozen_bundles):
    b60, b16 = frozen_bundles
    for lbl, b, sd in [('u16', b16, 3701), ('u60', b60, 3702)]:
        inv = verify_panel_invariants(compute_v17_new_physics_panels, b, cut=6500, seed=sd)
        assert inv['all_pass'], (lbl, inv)
        assert inv['caus_err'] == 0.0
        assert inv['odd_err'] == 0.0
        assert inv['even_err'] == 0.0
        assert inv['perm_err'] < 1e-6
        assert inv['dead_err'] == 0.0


def test_v17_new_physics_btc_absent_universes(frozen_bundles):
    _, b16 = frozen_bundles
    for with_ref in (True, False):
        b_syn = make_synthetic_btc_absent_bundle(b16, with_btc_ref=with_ref)
        inv = verify_panel_invariants(compute_v17_new_physics_panels, b_syn, cut=6500, seed=3703 + int(with_ref))
        assert inv['all_pass'], (with_ref, inv)
        assert inv['caus_err'] == 0.0
        assert inv['odd_err'] == 0.0
        assert inv['even_err'] == 0.0
        assert inv['perm_err'] < 1e-6


def test_v17_full_dropin_builder_u16_and_btc_absent(frozen_bundles):
    _, b16 = frozen_bundles
    d_odd, d_even = compute_derived_physics_v17_panels(b16)
    assert d_odd.shape == (b16.X_odd.shape[0], b16.X_odd.shape[1], 12 + V17_NEW_ODD_DIM)
    assert d_even.shape == (b16.X_even.shape[0], b16.X_even.shape[1], 7 + V17_NEW_EVEN_DIM)
    inv_full = verify_panel_invariants(compute_derived_physics_v17_panels, b16, cut=6500, seed=3705)
    assert inv_full['all_pass'], inv_full

    b_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    do_r, de_r = compute_derived_physics_v17_panels(b_ref)
    assert np.all(np.isfinite(do_r)) and np.all(np.isfinite(de_r))
    b_ref_neg = copy.copy(b_ref)
    b_ref_neg.X_odd = -b_ref.X_odd
    b_ref_neg.ret1 = -b_ref.ret1
    b_ref_neg.funding = -b_ref.funding
    setattr(b_ref_neg, 'btc_ref_ret1', -getattr(b_ref, 'btc_ref_ret1'))
    do_rn, de_rn = compute_derived_physics_v17_panels(b_ref_neg)
    assert float(np.max(np.abs(do_r + do_rn))) == 0.0
    assert float(np.max(np.abs(de_r - de_rn))) == 0.0

    perm = np.random.default_rng(3706).permutation(len(b_ref.symbols))
    b_ref_p = permute_bundle(b_ref, perm)
    do_rp, de_rp = compute_derived_physics_v17_panels(b_ref_p)
    assert float(np.max(np.abs(do_r[:, perm, :] - do_rp))) < 1e-6
    assert float(np.max(np.abs(de_r[:, perm, :] - de_rp))) < 1e-6

    b_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    inv_none = verify_panel_invariants(compute_derived_physics_v17_panels, b_none, cut=6500, seed=3707)
    assert inv_none['all_pass'], inv_none


def test_v17_causal_even_gate_router_and_c0_compliance(frozen_bundles):
    _, b16 = frozen_bundles
    d_odd, d_even = compute_v17_new_physics_panels(b16)
    r_sig, r_mult = causal_even_gate_route_sleeves(d_odd, d_even, b16.alive)
    r_sig_n, r_mult_n = causal_even_gate_route_sleeves(-d_odd, d_even, b16.alive)
    assert float(np.max(np.abs(r_sig + r_sig_n))) == 0.0
    assert float(np.max(np.abs(r_mult - r_mult_n))) == 0.0
    assert float(np.max(np.abs(r_sig[~b16.alive]))) == 0.0

    w = (signal_to_c0_weights(b16, r_sig) * r_mult).astype(np.float32)
    m = eval_crypto_weight_matrix(b16, w)
    aud = m['risk_and_bias_audit']
    assert aud['dead_coin_max_abs_w'] == 0.0
    assert aud['pre_oos_max_abs_w'] == 0.0
    assert aud['max_coin_abs'] <= 0.18 + 1e-6
    assert aud['max_gross'] <= 2.0 + 1e-6
    assert aud['max_abs_net'] <= 0.05 + 1e-6
    w_neg = (signal_to_c0_weights(b16, -r_sig) * r_mult).astype(np.float32)
    assert float(np.max(np.abs(w + w_neg))) < 1e-6


def test_v17_4stream_actor_fp32_equivariance_sealing_and_grad():
    import torch
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_actor_blueprint import (
        V17_PILLAR_BLUEPRINTS,
        build_v17_actor_and_critic,
        probe_v17_equivariance,
    )

    for spec in V17_PILLAR_BLUEPRINTS:
        actor, critic = build_v17_actor_and_critic(spec, device='cpu')
        probe = probe_v17_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16, 15))
        assert probe['exact_fp32_zero'], (spec.name, probe)
        assert probe['mu_sign_odd_max_err'] == 0.0
        assert probe['q10_sign_even_max_err'] == 0.0
        assert probe['dead_max_err'] == 0.0
        assert probe['perm_max_err'] < 1e-5

    # Strict sealing test on V17_Fam4_Sealed_OrthoNonBasis7 (corrupting ALL Price/Carry/Crowd odd & carry/crowd even -> 0.00e+00!)
    spec4 = V17_PILLAR_BLUEPRINTS[3]
    actor4, _ = build_v17_actor_and_critic(spec4, device='cpu')
    actor4.eval()
    g = torch.Generator().manual_seed(4044)
    so = torch.randn((4, 16, V17_STATE_ODD_DIM), generator=g)
    se = torch.rand((4, 16, V17_STATE_EVEN_DIM), generator=g) + 0.1
    so_p, se_p = so.clone(), se.clone()
    keep_odd = set(ORTHO_PHYSICS_V17_NONBASIS_IDX) | {40, 41}  # ortho stream + port odd
    for ch in range(V17_STATE_ODD_DIM):
        if ch not in keep_odd:
            so_p[:, :, ch] = torch.randn((4, 16), generator=g) * 50.0
    for ch in EVEN_CARRY_CROWD_V17_IDX:
        se_p[:, :, ch] = torch.rand((4, 16), generator=g) * 50.0 + 5.0
    with torch.no_grad():
        mu1, _ = actor4(so, se)
        mu2, _ = actor4(so_p, se_p)
    assert float((mu1 - mu2).abs().max().item()) == 0.0

    # Full 4-stream gradient flow & Stream-RMS-Lock check on V17_Fam1
    actor1, _ = build_v17_actor_and_critic(V17_PILLAR_BLUEPRINTS[0], device='cpu')
    actor1.train()
    se_live = se.clone()
    se_live[:, :, 33] = 1.0  # lsr_avail = 1 so all 4 streams active
    mu, _ = actor1(so, se_live)
    loss = (mu * mu).sum()
    loss.backward()
    for rms_val in actor1.last_stream_rms:
        assert 0.30 <= rms_val <= 0.40, actor1.last_stream_rms
    for enc_name, enc in [('price', actor1.enc_price), ('carry', actor1.enc_carry), ('crowd', actor1.enc_crowd), ('ortho', actor1.enc_ortho)]:
        assert enc.weight.grad is not None and float(enc.weight.grad.abs().sum().item()) > 0.0, enc_name


def test_v17_crossfreq_1h_to_4h_exact_invariants(frozen_bundles):
    _, b16 = frozen_bundles
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round6_crossfreq import (
        load_1h_arrays,
        verify_crossfreq_invariants,
    )
    d1h = load_1h_arrays()
    inv = verify_crossfreq_invariants(b16, d1h, cut4=6500)
    assert inv['all_pass'], inv
    assert inv['caus_err'] == 0.0
    assert inv['odd_err'] == 0.0
    assert inv['even_err'] == 0.0
    assert inv['perm_err'] < 1e-6
    assert inv['dead_err'] == 0.0


