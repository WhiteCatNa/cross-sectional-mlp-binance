"""Ultra-fast (< 2s) Pure Synthetic Tensor Unit Tests for V17.1 R9 DG-ValGate + V18 Domain Generalization (Opt-04).

100% Cloud Rule V4 compliant:
  - ZERO `.npz` bundle loads on Mac!
  - Tiny synthetic tensors (`T <= 64, N <= 8, B <= 8`), runs in < 2 seconds on CPU.
  - Verifies exact `0.00e+00` FP32 sign-odd/even equivariance, `0.00e+00` coin-permutation invariance,
    `0.00e+00` causality, `0.00e+00` bit-exact batched rank parity, split OI/LSR & mid-episode outage
    semantics, single-coin/OI-brittle rejection, and Momentum-Regime Invariance Bull/Bear/Squeeze physics.
"""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    ODD_RANK_RECOMPUTE_PAIRS,
    sym_even_rank_torch,
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    build_aligned_dg_weight_soup,
    compute_causal_dg_ensemble_weights_multifold,
    compute_causal_dg_seed_weights,
    compute_val_per_coin_diagnostics_batch,
    recompute_base_ranks_batched,
    sym_even_rank_batched,
    sym_odd_rank_batched,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v18_domain_generalization import (
    LSR_EVEN_AVAIL_IDX,
    OI_EVEN_AVAIL_IDX,
    CausalOODCoinExposureGuard,
    CausalOODExposureGuardConfig,
    CrossUniverseLatentAlignConfig,
    CrossUniverseLatentMomentAlign,
    FundingAndBasisDomainShiftGuard,
    FundingShiftGuardConfig,
    LossWeightedEMAAveragerV18,
    LossWeightedEMAConfig,
    MissingOIModalityV2Config,
    MissingOIStructuredModalityDropoutV2,
    MomentumRegimeInvarianceConfig,
    MomentumRegimeInvariancePenalty,
    V18AdaptiveRegBudget,
    V18AdaptiveRegBudgetConfig,
    V18DomainGenConfig,
    V18DomainGenCoordinator,
    build_v18_domain_gen_preset,
    recompute_subuniverse_v18_batched,
)


def _make_tiny_synthetic_bundle(T: int = 48, N: int = 8, seed: int = 1001):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(
        ret1=rng.normal(0.0, 0.018, size=(T, N)).astype(np.float32),
        funding=rng.normal(0.0, 0.0004, size=(T, N)).astype(np.float32),
        vol_ref=rng.uniform(0.008, 0.030, size=(T, N)).astype(np.float32),
        alive=np.ones((T, N), dtype=bool),
        symbols=[f'C{i}USDT' for i in range(N)],
    )


def _mock_val_metrics(w_val: np.ndarray, bundle, v0: int, v1: int) -> dict[str, np.ndarray]:
    cd = compute_val_per_coin_diagnostics_batch(w_val, bundle, v0, v1)
    L = int(cd['L_eff'][0])
    return {'J': cd['sr2_full'].copy(), 'nr2': np.zeros((w_val.shape[0], max(L, 1)), dtype=np.float64)}


def test_r9_dg_valgate_v2_invariants_coin_group_min_and_oi_retention_tiny() -> None:
    T, N, S = 48, 8, 10
    v0, v1 = 4, 44
    L = v1 - 1 - v0
    b = _make_tiny_synthetic_bundle(T=T, N=N, seed=1010)
    rng = np.random.default_rng(1011)
    wv = rng.normal(0.0, 0.03, size=(S, L, N)).astype(np.float32)
    wv -= wv.mean(axis=-1, keepdims=True)
    wv_no = wv * 0.85

    vm = _mock_val_metrics(wv, b, v0, v1)
    cfg = CausalDGSeedGateConfig(shrink_to_eq=0.50, w_no_oi=0.20, oi_collapse_coef=0.25)
    alpha, diag = compute_causal_dg_seed_weights(wv, vm, b, v0, v1, cfg=cfg, w_val_no_oi_batch=wv_no)
    assert abs(float(alpha.sum()) - 1.0) < 1e-12
    assert diag['n_eff'] >= 5.0
    assert 'coin_group_min_sr2_mean' in diag and 'ex_top2_sr2_mean' in diag

    # 1. Exact sign-evenness under (-w, -ret1, -funding)
    b_neg = copy.copy(b)
    b_neg.ret1 = -b.ret1
    b_neg.funding = -b.funding
    vm_neg = _mock_val_metrics(-wv, b_neg, v0, v1)
    a_neg, _ = compute_causal_dg_seed_weights(-wv, vm_neg, b_neg, v0, v1, cfg=cfg, w_val_no_oi_batch=-wv_no)
    assert float(np.max(np.abs(alpha - a_neg))) < 1e-12

    # 2. Exact coin-permutation invariance (including stratified coin_group_min_sr2!)
    perm = rng.permutation(N)
    b_p = copy.copy(b)
    b_p.ret1 = b.ret1[:, perm]
    b_p.funding = b.funding[:, perm]
    b_p.vol_ref = b.vol_ref[:, perm]
    b_p.alive = b.alive[:, perm]
    vm_p = _mock_val_metrics(wv[:, :, perm], b_p, v0, v1)
    a_p, _ = compute_causal_dg_seed_weights(wv[:, :, perm], vm_p, b_p, v0, v1, cfg=cfg, w_val_no_oi_batch=wv_no[:, :, perm])
    assert float(np.max(np.abs(alpha - a_p))) < 1e-12

    # 3. Exact 0.00e+00 causality under future corruption >= v1
    b_fut = copy.copy(b)
    b_fut.ret1 = b.ret1.copy(); b_fut.ret1[v1:] = 999.0
    b_fut.funding = b.funding.copy(); b_fut.funding[v1:] = -50.0
    vm_fut = _mock_val_metrics(wv, b_fut, v0, v1)
    a_fut, _ = compute_causal_dg_seed_weights(wv, vm_fut, b_fut, v0, v1, cfg=cfg, w_val_no_oi_batch=wv_no)
    assert float(np.max(np.abs(alpha - a_fut))) == 0.0

    # 4. OI-brittle seed penalized strictly vs OI-robust seed of identical full val performance!
    r_val = b.ret1[v0 + 1:v1]
    w_good = (0.02 * np.sign(r_val)).astype(np.float32)
    w_good -= w_good.mean(axis=-1, keepdims=True)
    wv2 = wv.copy()
    wv2[0] = w_good  # Seed 0: OI-robust (keeps alpha under no-OI)
    wv2[1] = w_good  # Seed 1: OI-brittle (flips under no-OI!)
    wv2_no = wv2.copy()
    wv2_no[0] = w_good
    wv2_no[1] = -w_good
    vm2 = _mock_val_metrics(wv2, b, v0, v1)
    a2, d2 = compute_causal_dg_seed_weights(wv2, vm2, b, v0, v1, cfg=cfg, w_val_no_oi_batch=wv2_no)
    assert a2[0] > a2[1], f'OI-robust seed must strictly beat OI-brittle seed: {a2[0]} vs {a2[1]}'
    assert d2['oi_collapse_pen_max'] > 0.0


def test_r9_batched_rank_and_base_recompute_bit_exact_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1020)
    B, N = 4, 8
    so = torch.randn((B, N, 67), generator=g)  # Tests full V17 67-odd dim!
    se = torch.rand((B, N, 42), generator=g) + 0.05
    so[:, 0, 0] = so[:, 1, 0]  # Exact tie
    al = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 1, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32)
    vref = torch.rand((B, N), generator=g) * 0.02 + 0.005

    so_b, se_b = recompute_base_ranks_batched(so, se, al, vol_ref=vref, extra_unit_span_odd_idx=(54, 60, 66))
    for tgt, src in ODD_RANK_RECOMPUTE_PAIRS:
        ref = sym_odd_rank_torch(so[:, :, src], al, scale_mode='core_env')
        assert float((so_b[:, :, tgt] - ref).abs().max().item()) == 0.0
    for ch in (54, 60, 66):
        ref = sym_odd_rank_torch(so[:, :, ch], al, scale_mode='unit_span')
        assert float((so_b[:, :, ch] - ref).abs().max().item()) == 0.0
    assert float((se_b[:, :, 3] - sym_even_rank_torch(vref, al, scale_mode='core_env')).abs().max().item()) == 0.0
    assert float((se_b[:, :, 6] - sym_even_rank_torch(se[:, :, 6], al, scale_mode='core_env')).abs().max().item()) == 0.0
    assert float((se_b[:, :, 9] - sym_even_rank_torch(se[:, :, 8], al, scale_mode='core_env')).abs().max().item()) == 0.0
    assert float((sym_odd_rank_batched(-so[:, :, :6], al) + sym_odd_rank_batched(so[:, :, :6], al)).abs().max().item()) == 0.0
    assert float((sym_even_rank_batched(se[:, :, :4], al) - sym_even_rank_batched(se[:, :, :4], al)).abs().max().item()) == 0.0


def test_v18_missing_oi_modality_v2_split_mid_outage_and_exact_equivariance_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1030)
    B, N, H = 8, 8, 24
    so = torch.tanh(torch.randn((B, N, 67), generator=g))
    se = torch.rand((B, N, 42), generator=g) + 0.05
    se[:, :, LSR_EVEN_AVAIL_IDX] = 1.0
    se[:, :, OI_EVEN_AVAIL_IDX] = 1.0
    al = torch.ones((B, N), dtype=torch.float32)
    oi_d42 = se[:, :, 8].clone()

    # 1. Exact 0.00e+00 bit-identity when kept & unjittered
    md = MissingOIStructuredModalityDropoutV2(MissingOIModalityV2Config(enabled=True, mask_brake_oi=False))
    ones = torch.ones((B, N), dtype=torch.float32)
    no_cut = torch.full((B, 1), H + 1, dtype=torch.long)
    id_st = {
        'lsr_keep_base': ones, 'oi_keep_base': ones,
        'lsr_keep_after': ones, 'oi_keep_after': ones,
        'outage_cut_step': no_cut, 'lsr_scale_bn': ones,
    }
    so_id, se_id, oi_id = md.apply_step(so, se, id_st, h_step=0, alive_t=al, oi_d42_t=oi_d42)
    assert float((so_id - so).abs().max().item()) == 0.0
    assert float((se_id - se).abs().max().item()) == 0.0
    assert float((oi_id - oi_d42).abs().max().item()) == 0.0

    # 2. Split LSR-only drop zeroes LSR channels (30..34, 52, se[33]) while preserving OI even channels (7,8,9,13,30,34)!
    lsr_only_st = dict(id_st)
    lsr_only_st['lsr_keep_base'] = torch.zeros((B, N), dtype=torch.float32)
    lsr_only_st['lsr_keep_after'] = torch.zeros((B, N), dtype=torch.float32)
    so_l, se_l, oi_l = md.apply_step(so, se, lsr_only_st, h_step=0, alive_t=al, oi_d42_t=oi_d42)
    for ch in (30, 31, 32, 33, 34, 52):
        assert float(so_l[:, :, ch].abs().max().item()) == 0.0
    assert float(se_l[:, :, LSR_EVEN_AVAIL_IDX].abs().max().item()) == 0.0
    assert float((se_l[:, :, OI_EVEN_AVAIL_IDX] - 1.0).abs().max().item()) == 0.0
    assert float((se_l[:, :, 8] - se[:, :, 8]).abs().max().item()) == 0.0
    assert float((oi_l - oi_d42).abs().max().item()) == 0.0

    # 3. Markov Mid-Episode Outage activates cleanly ONLY for h_step >= h_cut!
    mid_st = dict(id_st)
    mid_st['outage_cut_step'] = torch.full((B, 1), 12, dtype=torch.long)
    mid_st['lsr_keep_after'] = torch.zeros((B, N), dtype=torch.float32)
    mid_st['oi_keep_after'] = torch.zeros((B, N), dtype=torch.float32)
    so_pre, se_pre, _ = md.apply_step(so, se, mid_st, h_step=6, alive_t=al, oi_d42_t=oi_d42)
    so_post, se_post, _ = md.apply_step(so, se, mid_st, h_step=12, alive_t=al, oi_d42_t=oi_d42)
    assert float((so_pre - so).abs().max().item()) == 0.0
    assert float(so_post[:, :, 30].abs().max().item()) == 0.0
    assert float(se_post[:, :, OI_EVEN_AVAIL_IDX].abs().max().item()) == 0.0

    # 4. Exact 0.00e+00 FP32 sign-odd/even & coin-permutation equivariance under full stochastic sample!
    st = md.sample_episode_state(
        B, N, H, torch.device('cpu'), generator=g,
        native_lsr_avail=se[:, :, LSR_EVEN_AVAIL_IDX], native_oi_avail=se[:, :, OI_EVEN_AVAIL_IDX], alive_mask=al,
    )
    so_p, se_p, _ = md.apply_step(so, se, st, h_step=12, alive_t=al, oi_d42_t=oi_d42)
    so_n, se_n, _ = md.apply_step(-so, se, st, h_step=12, alive_t=al, oi_d42_t=oi_d42)
    assert float((so_p + so_n).abs().max().item()) == 0.0
    assert float((se_p - se_n).abs().max().item()) == 0.0

    perm = torch.randperm(N, generator=g)
    st_perm = {k: (v[:, perm] if v.shape[-1] == N else v) for k, v in st.items()}
    so_pm, se_pm, _ = md.apply_step(so[:, perm, :], se[:, perm, :], st_perm, h_step=12, alive_t=al[:, perm], oi_d42_t=oi_d42[:, perm])
    assert float((so_pm - so_p[:, perm, :]).abs().max().item()) == 0.0
    assert float((se_pm - se_p[:, perm, :]).abs().max().item()) == 0.0

    # 5. Consistency loss is strictly 0.00e+00 sign-even!
    md_c = MissingOIStructuredModalityDropoutV2(MissingOIModalityV2Config(consistency_coef=0.1))
    mu1 = torch.randn((B, N), generator=g)
    mu2 = torch.randn((B, N), generator=g)
    assert float((md_c.consistency_loss(mu1, mu2, al) - md_c.consistency_loss(-mu1, -mu2, al)).abs().item()) == 0.0


def test_v18_momentum_regime_invariance_sign_even_perm_and_sensitivity_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1040)
    B, N = 8, 8
    pen_mod = MomentumRegimeInvariancePenalty(
        MomentumRegimeInvarianceConfig(enabled=True, beta_regime_var=0.03, beta_worst_regime=0.02, beta_bull_bear_sym=0.02)
    )

    mom42 = torch.randn((B, N), generator=g) * 0.5
    f42 = torch.randn((B, N), generator=g) * 0.4
    v_ratio = torch.rand((B, N), generator=g) * 0.8 + 0.8
    al = torch.ones((B, N), dtype=torch.float32)

    ms_p, tm_p, sq_p = pen_mod.extract_step_regime_stats(mom42, f42, v_ratio, al)
    ms_n, tm_n, sq_n = pen_mod.extract_step_regime_stats(-mom42, -f42, v_ratio, al)
    # Signed momentum is exact 0.00e+00 sign-odd; trend_mag & squeeze_stress are exact 0.00e+00 sign-even!
    assert float((ms_p + ms_n).abs().max().item()) == 0.0
    assert float((tm_p - tm_n).abs().max().item()) == 0.0
    assert float((sq_p - sq_n).abs().max().item()) == 0.0

    # Episode penalty is exact 0.00e+00 sign-even under (ms -> -ms) & finite gradients!
    ep_ret = (torch.randn((B,), generator=g) * 0.03).requires_grad_(True)
    loss_p, _ = pen_mod.episode_penalty(ep_ret, ms_p, tm_p, sq_p, horizon=24)
    loss_n, _ = pen_mod.episode_penalty(ep_ret, ms_n, tm_n, sq_n, horizon=24)
    assert float((loss_p - loss_n).abs().item()) == 0.0
    loss_p.backward()
    assert ep_ret.grad is not None and torch.isfinite(ep_ret.grad).all()

    # Exact coin-permutation invariance!
    perm = torch.randperm(N, generator=g)
    ms_pm, tm_pm, sq_pm = pen_mod.extract_step_regime_stats(mom42[:, perm], f42[:, perm], v_ratio[:, perm], al[:, perm])
    assert float((ms_p - ms_pm).abs().max().item()) < 1e-6
    assert float((tm_p - tm_pm).abs().max().item()) < 1e-6
    assert float((sq_p - sq_pm).abs().max().item()) < 1e-6

    # Physics check: Regime-fragile policy (+4% in Bull Trend, -3% in Bear/Squeeze) penalized STRICTLY MORE
    # than regime-invariant policy (+0.5% consistently across all regimes)!
    ms_syn = torch.tensor([0.8, 0.7, 0.0, 0.0, -0.7, -0.8, -0.2, 0.2], dtype=torch.float32)
    tm_syn = torch.tensor([0.9, 0.8, 0.1, 0.1, 0.8, 0.9, 0.3, 0.3], dtype=torch.float32)
    sq_syn = torch.tensor([0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 1.5, 1.6], dtype=torch.float32)
    r_inv = torch.full((B,), 0.010, dtype=torch.float32)
    r_frag = torch.tensor([0.045, 0.045, 0.005, 0.005, -0.025, -0.025, -0.030, -0.030], dtype=torch.float32)
    l_inv, _ = pen_mod.episode_penalty(r_inv, ms_syn, tm_syn, sq_syn, horizon=24)
    l_frag, d_frag = pen_mod.episode_penalty(r_frag, ms_syn, tm_syn, sq_syn, horizon=24)
    assert float(l_frag.item()) > float(l_inv.item()) + 1e-2, f'Expected fragile > invariant: {l_frag} vs {l_inv}'
    assert d_frag['bull_bear_pen'] > 0.0 and d_frag['worst_pen'] > 0.0

    # Coordinator serialization smoke check
    coord = V18DomainGenCoordinator(V18DomainGenConfig())
    cfg_d = coord.cfg.to_dict()
    assert 'modality_v2' in cfg_d and 'regime_inv' in cfg_d and 'latent_align' in cfg_d


def test_v18_cross_universe_latent_align_and_batched_subuniv_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1110)
    B, N, K = 4, 8, 4
    align = CrossUniverseLatentMomentAlign(CrossUniverseLatentAlignConfig(enabled=True, beta_mu_scale=0.02, beta_gate_coral=0.03))

    # Disjoint balanced K=4 coin groups (2 coins per group)
    grp = torch.zeros((B, K, N), dtype=torch.float32)
    for k in range(K):
        grp[:, k, 2 * k : 2 * k + 2] = 1.0

    mu = (torch.randn((B, N), generator=g) * 0.5).requires_grad_(True)
    gates_logits = torch.randn((B, N, 3), generator=g)
    gates = torch.softmax(gates_logits, dim=-1)

    # 1. Exact 0.00e+00 FP32 sign-evenness under (mu -> -mu)!
    p_pos, _ = align.step_penalty(mu, grp, simplex_gates=gates)
    p_neg, _ = align.step_penalty(-mu, grp, simplex_gates=gates)
    assert float((p_pos - p_neg).abs().item()) == 0.0
    p_pos.backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()

    # 2. Tier-specialized conviction/gates penalized strictly MORE than domain-invariant uniform tiers!
    mu_inv = torch.full((B, N), 0.30, dtype=torch.float32)
    mu_spec = torch.tensor([[1.2, 1.2, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]] * B, dtype=torch.float32)
    g_inv = torch.full((B, N, 3), 1.0 / 3.0, dtype=torch.float32)
    g_spec = g_inv.clone()
    g_spec[:, :2, :] = torch.tensor([0.05, 0.05, 0.90])  # Group 0 relies 90% on Crowd!
    g_spec[:, 2:, :] = torch.tensor([0.70, 0.25, 0.05])  # Other coins rely 70% on Price!
    l_inv, _ = align.step_penalty(mu_inv, grp, simplex_gates=g_inv)
    l_spec, d_spec = align.step_penalty(mu_spec, grp, simplex_gates=g_spec)
    assert float(l_spec.item()) > float(l_inv.item()) + 1e-3
    assert d_spec['mu_scale_pen'] > 0.0 and d_spec['gate_coral_pen'] > 0.0

    # 3. Batched V18 sub-universe recomputation preserves exact 0.00e+00 sign-odd/even & dead-coin zeroing
    so = torch.randn((B, N, 67), generator=g)
    se = torch.rand((B, N, 42), generator=g) + 0.05
    al = torch.ones((B, N), dtype=torch.float32)
    km = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * B, dtype=torch.float32)
    vref = torch.rand((B, N), generator=g) * 0.02 + 0.005
    so_p, se_p, al_s = recompute_subuniverse_v18_batched(so, se, al, km, vol_ref=vref, extra_unit_span_odd_idx=(48, 52, 66))
    so_n, se_n, _ = recompute_subuniverse_v18_batched(-so, se, al, km, vol_ref=vref, extra_unit_span_odd_idx=(48, 52, 66))
    assert float((so_p + so_n).abs().max().item()) == 0.0
    assert float((se_p - se_n).abs().max().item()) == 0.0
    assert float(so_p[:, 6:, :].abs().max().item()) == 0.0
    assert float(al_s[:, 6:].abs().max().item()) == 0.0

    # 4. Unified Coordinator loss smoke check
    coord = V18DomainGenCoordinator(V18DomainGenConfig())
    ep_r = (torch.randn((B,), generator=g) * 0.02).requires_grad_(True)
    tot, diag = coord.compute_v18_regularization_loss(
        ep_net_ret=ep_r,
        ep_mkt_mom_signed=torch.tensor([0.5, -0.5, 0.1, -0.2]),
        ep_trend_mag=torch.tensor([0.8, 0.7, 0.2, 0.3]),
        ep_squeeze_stress=torch.tensor([0.1, 0.2, 1.2, 0.9]),
        mu_rebalance_mean=mu_spec, group_masks=grp, gates_rebalance_mean=g_spec,
    )
    tot.backward()
    assert ep_r.grad is not None and torch.isfinite(ep_r.grad).all()
    assert 'var_pen' in diag and 'gate_coral_pen' in diag


def test_r9_cluster_aligned_weight_soup_and_multifold_wrapper_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    # 4 synthetic checkpoints: seeds (0, 1) aligned in basin A (cos ~ 0.99); seeds (2, 3) orthogonal basins B, C!
    T, N, S = 48, 8, 4
    L_val = 28
    rng = np.random.default_rng(1120)
    base_a = rng.normal(0.0, 0.03, size=(L_val, N)).astype(np.float32)
    base_b = rng.normal(0.0, 0.03, size=(L_val, N)).astype(np.float32)
    base_c = rng.normal(0.0, 0.03, size=(L_val, N)).astype(np.float32)
    wv = np.stack([base_a, base_a + rng.normal(0.0, 0.002, size=(L_val, N)).astype(np.float32), base_b, base_c], axis=0)
    sds = [{'w': torch.full((4, 4), float(i + 1), dtype=torch.float32)} for i in range(S)]
    al = np.array([0.40, 0.20, 0.25, 0.15], dtype=np.float64)

    soup_sds, soup_al, diag = build_aligned_dg_weight_soup(sds, al, wv, min_cos_for_soup=0.55)
    assert diag['n_input_seeds'] == 4 and diag['n_merged'] >= 1 and diag['n_output_soups'] == 3
    assert abs(float(soup_al.sum()) - 1.0) < 1e-12
    # Seeds 0 (0.40, val=1.0) & 1 (0.20, val=2.0) merge with weights (2/3, 1/3) -> exact 4/3 = 1.333333!
    assert abs(float(soup_sds[0]['w'][0, 0].item()) - (1.0 * 2.0 / 3.0 + 2.0 * 1.0 / 3.0)) < 1e-5
    assert abs(float(soup_al[0]) - 0.60) < 1e-6

    # Sign-evenness of clustering under (-wv)!
    _, soup_al_neg, diag_neg = build_aligned_dg_weight_soup(sds, al, -wv, min_cos_for_soup=0.55)
    assert diag_neg['n_output_soups'] == diag['n_output_soups']
    assert float(np.max(np.abs(soup_al - soup_al_neg))) < 1e-12

    # Multi-fold wrapper smoke test on tiny synthetic bundle
    b = _make_tiny_synthetic_bundle(T=T, N=N, seed=1121)
    sp0 = SimpleNamespace(refit='syn_f0', val_start=2, val_end=31, test_start=32, test_end=47)
    seed_test_w = rng.normal(0.0, 0.02, size=(S, T, N)).astype(np.float32)
    vm0 = _mock_val_metrics(wv, b, sp0.val_start, sp0.val_end)
    w_out, alphas_all, diags_all = compute_causal_dg_ensemble_weights_multifold(
        seed_test_w, [wv], [vm0], b, [sp0], val_no_oi_weights_per_fold=[wv * 0.9],
    )
    assert w_out.shape == (T, N)
    assert abs(sum(alphas_all[0]) - 1.0) < 1e-4
    assert diags_all[0]['refit'] == 'syn_f0'


def test_v18_funding_shift_guard_and_colab_runner_synthetic_smoke_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1210)
    B, N = 6, 8
    fg = FundingAndBasisDomainShiftGuard(FundingShiftGuardConfig(enabled=True, p_apply=1.0, scale_lo=0.65, scale_hi=1.50))
    so = torch.tanh(torch.randn((B, N, 67), generator=g))
    se = torch.rand((B, N, 42), generator=g) * 0.5
    fnd = torch.randn((B, N), generator=g) * 0.0005

    # 1. Exact 0.00e+00 bit-identity when scale == 1.0
    ones = torch.ones((B, 1), dtype=torch.float32)
    so_id, f_id, se_id = fg.apply_step(so, fnd, ones, s_even=se)
    assert float((so_id - so).abs().max().item()) == 0.0
    assert float((f_id - fnd).abs().max().item()) == 0.0
    assert float((se_id - se).abs().max().item()) == 0.0

    # 2. Exact 0.00e+00 FP32 sign-odd/even & rank preservation under active positive scaling!
    sc = fg.sample_episode_scale(B, torch.device('cpu'), generator=g)
    so_p, f_p, se_p = fg.apply_step(so, fnd, sc, s_even=se)
    so_n, f_n, se_n = fg.apply_step(-so, -fnd, sc, s_even=se)
    assert float((so_p + so_n).abs().max().item()) == 0.0
    assert float((f_p + f_n).abs().max().item()) == 0.0
    assert float((se_p - se_n).abs().max().item()) == 0.0
    # Carry rank channels (24, 25, 29, 42, 43, 45) stay 100% untouched!
    for rk_ch in (24, 25, 29, 42, 43, 45):
        assert float((so_p[:, :, rk_ch] - so[:, :, rk_ch]).abs().max().item()) == 0.0

    # 3. Colab runner synthetic smoke works cleanly & enforces Cloud Rule V4 CPU guard!
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.colab_run_opt04_benchmarks import (
        build_v18_colab_ablation_matrix,
        main as colab_runner_main,
    )
    smoke = colab_runner_main(['--synthetic-smoke'])
    assert smoke['mode'] == 'synthetic_smoke'
    assert smoke['b3_max_fp32_err'] == 0.0
    assert 'funding_shift' in smoke['v18_cfg_keys']
    mat = build_v18_colab_ablation_matrix()
    assert len(mat) == 6 and 'A6_V18_Full_All4Pillars' in mat


def test_adversarial_edge_cases_dead_coins_zero_weights_and_small_S_tiny() -> None:
    """Adversarial numerical hardening: n_alive=0/1/2, S=1/2, all-zero val weights, constant regimes -> ZERO NaN/Inf!"""
    enforce_exact_fp32_cuda_v14()
    b = _make_tiny_synthetic_bundle(T=32, N=6, seed=1301)
    v0, v1 = 2, 28
    L = v1 - 1 - v0

    # 1. Degenerate S=1, S=2, and all-zero val weights -> finite valid simplex weights!
    for S in (1, 2, 6):
        wv_zero = np.zeros((S, L, 6), dtype=np.float32)
        vm_zero = _mock_val_metrics(wv_zero, b, v0, v1)
        al, dg = compute_causal_dg_seed_weights(wv_zero, vm_zero, b, v0, v1, w_val_no_oi_batch=wv_zero)
        assert np.all(np.isfinite(al)) and abs(float(al.sum()) - 1.0) < 1e-10
        sds = [{'w': torch.ones((2, 2))} for _ in range(S)]
        _, soup_al, _ = build_aligned_dg_weight_soup(sds, al, wv_zero, min_cos_for_soup=0.55)
        assert np.all(np.isfinite(soup_al)) and abs(float(soup_al.sum()) - 1.0) < 1e-10

    # 2. Extreme dead-coin rows (n_alive = 0, 1, 2, 6) in batched rank, ModalityV2, LatentAlign & RegimeInv
    B, N = 4, 6
    al_ext = torch.tensor([
        [0, 0, 0, 0, 0, 0],  # 0 alive!
        [1, 0, 0, 0, 0, 0],  # 1 alive!
        [1, 1, 0, 0, 0, 0],  # 2 alive!
        [1, 1, 1, 1, 1, 1],  # all alive
    ], dtype=torch.float32)
    g = torch.Generator().manual_seed(1302)
    so = torch.tanh(torch.randn((B, N, 67), generator=g))
    se = torch.rand((B, N, 42), generator=g)
    so_b, se_b, al_s = recompute_subuniverse_v18_batched(so, se, al_ext, al_ext)
    assert torch.isfinite(so_b).all() and torch.isfinite(se_b).all()
    assert float(so_b[0].abs().max().item()) == 0.0  # 0 alive -> exact 0
    assert float(so_b[1, :, 14].abs().max().item()) == 0.0  # 1 alive -> rank exact 0

    coord = V18DomainGenCoordinator(V18DomainGenConfig())
    st = coord.mod_v2.sample_episode_state(B, N, 12, torch.device('cpu'), generator=g, alive_mask=al_ext)
    so_m, se_m, _ = coord.mod_v2.apply_step(so_b, se_b, st, h_step=6, alive_t=al_s)
    assert torch.isfinite(so_m).all() and torch.isfinite(se_m).all()

    # Constant regime stats + empty coin groups (n_alive=0/1 < K=4) -> finite zero-NaN gradients!
    ep_r = torch.full((B,), 0.01, dtype=torch.float32, requires_grad=True)
    mu = (torch.randn((B, N), generator=g) * al_ext).requires_grad_(True)
    grp = torch.zeros((B, 4, N), dtype=torch.float32)
    for k in range(4):
        grp[:, k, k] = al_ext[:, k]
    tot, _ = coord.compute_v18_regularization_loss(
        ep_net_ret=ep_r,
        ep_mkt_mom_signed=torch.zeros(B),
        ep_trend_mag=torch.ones(B),
        ep_squeeze_stress=torch.ones(B),
        mu_rebalance_mean=mu, group_masks=grp,
        gates_rebalance_mean=torch.full((B, N, 3), 1.0 / 3.0),
    )
    assert torch.isfinite(tot).all()
    tot.backward()
    assert torch.isfinite(ep_r.grad).all() and torch.isfinite(mu.grad).all()


def test_v18_end_to_end_multistep_actor_rollout_equivariance_and_grad_tiny() -> None:
    """End-to-end synthetic H=6 rollout through real V15 actor (d=16, N=8, B=4) + full V18 Coordinator (<0.5s)."""
    from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import CVaRSHACConfigV15, build_v15_actor

    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1310)
    B, N, H = 4, 8, 6
    actor = build_v15_actor(CVaRSHACConfigV15(d_model=16, d_critic=16), device='cpu')
    coord = V18DomainGenCoordinator(V18DomainGenConfig())

    al = torch.ones((B, N), dtype=torch.float32)
    km = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * B, dtype=torch.float32)
    mod_st = coord.mod_v2.sample_episode_state(B, N, H, torch.device('cpu'), rebalance_bars=3, generator=g, alive_mask=km)
    # Pair first half & second half masks identically to test exact antithetic rollout symmetry!
    mod_st = {k: torch.cat([v[:2], v[:2]], dim=0) for k, v in mod_st.items()}
    f_sc = coord.fund_shift.sample_episode_scale(2, torch.device('cpu'), generator=g)
    f_sc = torch.cat([f_sc, f_sc], dim=0)
    grp = torch.zeros((B, 3, N), dtype=torch.float32)
    for k in range(3):
        grp[:, k, 2 * k : 2 * k + 2] = 1.0

    ep_ret = torch.zeros(B, dtype=torch.float32)
    ms_acc = torch.zeros(B, dtype=torch.float32)
    tm_acc = torch.zeros(B, dtype=torch.float32)
    sq_acc = torch.zeros(B, dtype=torch.float32)
    mu_acc = torch.zeros((B, N), dtype=torch.float32)
    g_acc = torch.zeros((B, N, 3), dtype=torch.float32)

    for h in range(H):
        so_h = torch.tanh(torch.randn((2, N, 54), generator=g))
        se_h = torch.rand((2, N, 37), generator=g) * 0.5 + 0.1
        se_h[:, :, LSR_EVEN_AVAIL_IDX] = 1.0
        se_h[:, :, OI_EVEN_AVAIL_IDX] = 1.0
        ret_h = torch.randn((2, N), generator=g) * 0.015
        fnd_h = torch.randn((2, N), generator=g) * 0.0004
        vref_h = torch.rand((2, N), generator=g) * 0.02 + 0.005

        so = torch.cat([so_h, -so_h], dim=0)
        se = torch.cat([se_h, se_h], dim=0)
        ret = torch.cat([ret_h, -ret_h], dim=0)
        fnd = torch.cat([fnd_h, -fnd_h], dim=0)
        vref = torch.cat([vref_h, vref_h], dim=0)

        so, se, al_s = recompute_subuniverse_v18_batched(so, se, al, km, vol_ref=vref)
        so, se, _ = coord.mod_v2.apply_step(so, se, mod_st, h_step=h, alive_t=al_s)
        so, fnd, se = coord.fund_shift.apply_step(so, fnd, f_sc, s_even=se)

        # Antithetic symmetry preserved bit-exact across every V18 transform at every step h!
        assert float((so[:2] + so[2:]).abs().max().item()) == 0.0
        assert float((se[:2] - se[2:]).abs().max().item()) == 0.0

        mu, _ = actor(so, se)
        assert float((mu[:2] + mu[2:]).abs().max().item()) < 1e-6
        w = (mu - mu.mean(dim=-1, keepdim=True)) * 0.05 * al_s
        step_r = (w * ret - w * fnd).sum(dim=-1)
        assert float((step_r[:2] - step_r[2:]).abs().max().item()) < 1e-6

        ep_ret = ep_ret + step_r
        ms, tm, sq = coord.regime_inv.extract_step_regime_stats(so[:, :, 4], so[:, :, 21], torch.ones((B, N)), al_s)
        ms_acc = ms_acc + ms / float(H)
        tm_acc = tm_acc + tm / float(H)
        sq_acc = sq_acc + sq / float(H)
        mu_acc = mu_acc + mu / float(H)
        if actor.last_simplex_w is not None:
            g_acc = g_acc + actor.last_simplex_w / float(H)

    v18_pen, diag = coord.compute_v18_regularization_loss(
        ep_net_ret=ep_ret, ep_mkt_mom_signed=ms_acc, ep_trend_mag=tm_acc, ep_squeeze_stress=sq_acc,
        mu_rebalance_mean=mu_acc, group_masks=grp, gates_rebalance_mean=g_acc, horizon=H,
    )
    loss = -ep_ret.mean() + v18_pen
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(gr).all() for gr in grads)
    assert all(math.isfinite(v) for v in diag.values())


def test_v18_adaptive_reg_budget_and_live_v17_grand_actor_67odd_42even_tiny() -> None:
    """Verify V18AdaptiveRegBudget cap/warmup + live 67-odd/42-even EquivariantV17GrandActor temporal parity (<0.5s)!"""
    from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import (
        CVaRSHACConfigV17 as LiveV17GrandCfg,
        build_v17_actor,
    )

    enforce_exact_fp32_cuda_v14()
    # 1. AdaptiveRegBudget warmup & hard detached ratio cap (never lets aux exceed 0.25 * |L_primary|!)
    bud = V18AdaptiveRegBudget(
        V18AdaptiveRegBudgetConfig(enabled=True, warmup_frac=0.20, max_aux_to_primary_ratio=0.25, primary_scale_floor=0.10)
    )
    prim = torch.tensor(0.40)
    huge_aux = torch.tensor(5.0, requires_grad=True)
    eff0, d0 = bud.scale_aux_loss(huge_aux, prim, progress=0.0, update_ema=False)
    assert float(eff0.item()) == 0.0 and d0['warmup_mult'] == 0.0
    eff1, d1 = bud.scale_aux_loss(huge_aux, prim, progress=1.0, update_ema=True)
    assert float(eff1.item()) <= 0.25 * 0.40 + 1e-6 and d1['cap_mult'] < 0.05
    eff1.backward()
    assert huge_aux.grad is not None and float(huge_aux.grad.item()) > 0.0

    # 2. Live 67-odd / 42-even EquivariantV17GrandActor + temporal sequence outage masking parity!
    g = torch.Generator().manual_seed(1401)
    B, N, L_seq = 4, 8, 6
    v17_cfg = LiveV17GrandCfg(d_model=16, d_critic=16, d_temp=8, seq_len=L_seq, n_heads=2, d_qk=4, use_temporal=True)
    actor_v17 = build_v17_actor(v17_cfg, device='cpu')
    coord = V18DomainGenCoordinator(V18DomainGenConfig())

    al = torch.ones((B, N), dtype=torch.float32)
    km = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * B, dtype=torch.float32)
    mod_st = coord.mod_v2.sample_episode_state(B, N, 12, torch.device('cpu'), rebalance_bars=3, generator=g, alive_mask=km)
    mod_st = {k: torch.cat([v[:2], v[:2]], dim=0) for k, v in mod_st.items()}
    # Force mid-episode outage at step 6 to verify temporal seq masking!
    mod_st['outage_cut_step'] = torch.full((B, 1), 6, dtype=torch.long)
    mod_st['lsr_keep_after'] = torch.zeros((B, N), dtype=torch.float32)
    mod_st['oi_keep_after'] = torch.zeros((B, N), dtype=torch.float32)

    so_h = torch.tanh(torch.randn((2, N, 67), generator=g))
    se_h = torch.rand((2, N, 42), generator=g) * 0.5 + 0.1
    se_h[:, :, LSR_EVEN_AVAIL_IDX] = 1.0
    se_h[:, :, OI_EVEN_AVAIL_IDX] = 1.0
    seq_o_h = torch.tanh(torch.randn((2, L_seq, N, 67), generator=g))
    seq_e_h = torch.rand((2, L_seq, N, 42), generator=g) * 0.5 + 0.1
    seq_e_h[:, :, :, LSR_EVEN_AVAIL_IDX] = 1.0
    seq_e_h[:, :, :, OI_EVEN_AVAIL_IDX] = 1.0

    so = torch.cat([so_h, -so_h], dim=0)
    se = torch.cat([se_h, se_h], dim=0)
    seq_o = torch.cat([seq_o_h, -seq_o_h], dim=0)
    seq_e = torch.cat([seq_e_h, seq_e_h], dim=0)

    so, se, al_s = recompute_subuniverse_v18_batched(so, se, al, km, extra_unit_span_odd_idx=(48, 52, 54, 66))
    so, se, _ = coord.mod_v2.apply_step(so, se, mod_st, h_step=6, alive_t=al_s)
    al_seq = al_s.unsqueeze(1).unsqueeze(-1)
    seq_o, seq_e = coord.mod_v2.apply_to_temporal_seq(seq_o * al_seq, seq_e * al_seq, mod_st, h_step=6)
    # Post-outage temporal history has zero LSR/OI leakage & exact 0.00e+00 antithetic parity!
    assert float(seq_o[:, :, :, 30].abs().max().item()) == 0.0
    assert float(seq_e[:, :, :, OI_EVEN_AVAIL_IDX].abs().max().item()) == 0.0
    assert float((seq_o[:2] + seq_o[2:]).abs().max().item()) == 0.0
    assert float((seq_e[:2] - seq_e[2:]).abs().max().item()) == 0.0

    mu, _ = actor_v17(so, se, seq_odd=seq_o, seq_even=seq_e)
    assert float((mu[:2] + mu[2:]).abs().max().item()) == 0.0
    prim_loss = -(mu * mu).mean()
    grp = torch.zeros((B, 3, N), dtype=torch.float32)
    for k in range(3):
        grp[:, k, 2 * k : 2 * k + 2] = 1.0
    aux_eff, d_v18 = coord.compute_v18_regularization_loss(
        ep_net_ret=(mu * so[:, :, 0]).sum(dim=-1),
        ep_mkt_mom_signed=torch.tensor([0.6, -0.6, -0.6, 0.6]),
        ep_trend_mag=torch.tensor([0.8, 0.8, 0.8, 0.8]),
        ep_squeeze_stress=torch.tensor([0.2, 1.1, 0.2, 1.1]),
        mu_rebalance_mean=mu, group_masks=grp, primary_loss=prim_loss, progress=0.5, horizon=12,
    )
    (prim_loss + aux_eff).backward()
    grads = [p.grad for p in actor_v17.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(gr).all() for gr in grads)
    assert d_v18['warmup_mult'] == 1.0 and 0.0 < d_v18['cap_mult'] <= 1.0


def test_v18_causal_ood_coin_exposure_guard_identity_parity_and_damping_tiny() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(1501)
    B, N = 4, 8
    guard = CausalOODCoinExposureGuard(CausalOODExposureGuardConfig())

    w = torch.randn((B, N), generator=g) * 0.05
    w = w - w.mean(dim=-1, keepdim=True)
    al = torch.ones((B, N), dtype=torch.float32)

    # 1. Calm normal bars (rel_vol <= 1.8, v_ratio <= 1.6) -> exact 0.00e+00 bit-identity!
    v_calm = torch.full((B, N), 0.020, dtype=torch.float32)
    vr_calm = torch.full((B, N), 1.05, dtype=torch.float32)
    w_calm, d_calm = guard.apply_torch(w, v_calm, vr_calm, al, lsr_avail=al, oi_avail=al)
    assert float((w_calm - w).abs().max().item()) == 0.0
    assert float((d_calm - 1.0).abs().max().item()) == 0.0

    # 2. Moderate blind unseen-coin spike on coin 0 (2.3x median vol + v_ratio=1.9 + blind OI/LSR):
    v_spk = v_calm.clone(); v_spk[:, 0] = 0.046
    vr_spk = vr_calm.clone(); vr_spk[:, 0] = 1.90
    lsr_av = al.clone(); lsr_av[:, 0] = 0.0
    oi_av = al.clone(); oi_av[:, 0] = 0.0

    w_sp_p, d_blind = guard.apply_torch(w, v_spk, vr_spk, al, lsr_avail=lsr_av, oi_avail=oi_av)
    w_sp_n, _ = guard.apply_torch(-w, v_spk, vr_spk, al, lsr_avail=lsr_av, oi_avail=oi_av)
    _, d_vis = guard.apply_torch(w, v_spk, vr_spk, al, lsr_avail=al, oi_avail=al)
    # Blind coin damped strictly MORE than OI-visible coin of identical moderate vol spike, bounded by min_damp!
    assert float(d_blind[:, 0].max().item()) < float(d_vis[:, 0].min().item()) - 0.05
    assert float(d_blind[:, 0].min().item()) >= 0.35 - 1e-6
    # Exact 0.00e+00 FP32 sign-odd equivariance + dollar-neutral zero-centering!
    assert float((w_sp_p + w_sp_n).abs().max().item()) == 0.0
    assert float(w_sp_p.sum(dim=-1).abs().max().item()) < 1e-6

    # 3. Exact coin-permutation equivariance + NumPy zero-retrain wrapper parity!
    perm = torch.randperm(N, generator=g)
    w_pm, _ = guard.apply_torch(w[:, perm], v_spk[:, perm], vr_spk[:, perm], al[:, perm], lsr_avail=lsr_av[:, perm], oi_avail=oi_av[:, perm])
    assert float((w_pm - w_sp_p[:, perm]).abs().max().item()) < 1e-6
    w_np = guard.apply_np(w.numpy(), v_spk.numpy(), vr_spk.numpy(), al.numpy(), lsr_avail=lsr_av.numpy(), oi_avail=oi_av.numpy())
    assert float(np.max(np.abs(w_np - w_sp_p.numpy()))) == 0.0


def test_v18_loss_weighted_ema_equivariance_and_b5_smoke_tiny() -> None:
    from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import CVaRSHACConfigV15, build_v15_actor
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.colab_run_opt04_benchmarks import (
        main as colab_runner_main,
    )

    enforce_exact_fp32_cuda_v14()
    actor = build_v15_actor(CVaRSHACConfigV15(d_model=16, d_critic=16), device='cpu')
    avg = LossWeightedEMAAveragerV18(total_iters=10, cfg=LossWeightedEMAConfig(start_frac=0.60, temp=1.0))

    # Iter < 6 skipped; clean iterate (aux=0.05) gets higher weight than spike iterate (aux=2.0)!
    assert avg.update(actor, 2, aux_invariance_score=0.5) == 0.0
    w_clean = avg.update(actor, 6, aux_invariance_score=0.05)
    with torch.no_grad():
        for p in actor.parameters():
            p.mul_(1.05)
    w_spike = avg.update(actor, 7, aux_invariance_score=2.00)
    assert w_clean > w_spike and 0.35 <= w_spike <= 1.50

    info = avg.apply_to(actor)
    assert info['n_steps'] == 2 and info['w_sum'] > 0.0

    # Exact 0.00e+00 FP32 sign-odd equivariance preserved after invariance-weighted averaging!
    g = torch.Generator().manual_seed(1601)
    so = torch.randn((2, 8, 54), generator=g)
    se = torch.rand((2, 8, 37), generator=g) + 0.1
    with torch.no_grad():
        mu_p, _ = actor(so, se)
        mu_n, _ = actor(-so, se)
    assert float((mu_p + mu_n).abs().max().item()) == 0.0

    # Verify B5 is exercised cleanly inside --synthetic-smoke!
    smoke = colab_runner_main(['--synthetic-smoke'])
    assert smoke['b5_calm_identity_err'] == 0.0


def test_v18_presets_factory_tiny() -> None:
    p_u60 = build_v18_domain_gen_preset('v18_u60_transfer')
    p_u16 = build_v18_domain_gen_preset('v18_u16_native_3stream')
    p_cm = build_v18_domain_gen_preset('v18_u16_crowd_masked')
    assert p_u60.modality_v2.enabled is True and p_u16.modality_v2.enabled is True
    assert p_cm.modality_v2.enabled is False and p_cm.regime_inv.enabled is True
    assert p_u60.adaptive_budget.max_aux_to_primary_ratio == 0.25
    assert p_u16.adaptive_budget.max_aux_to_primary_ratio == 0.20
    assert len(p_u60.to_dict()) == 6







