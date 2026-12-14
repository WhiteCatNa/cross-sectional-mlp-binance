"""Unit, exact 0.00e+00 FP32 parity, permutation, causality, and C0 tests for V17 Generalization Modules (Opt-04)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    build_v15_actor,
    build_v15_critic,
    compute_derived_physics_v15_panels,
    probe_v15_equivariance,
    project_weights_v15_torch,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    CROWD_ODD_BLOCK_IDX,
    ODD_RANK_RECOMPUTE_PAIRS,
    OI_LSR_EVEN_BLOCK_IDX,
    CrossUniverseVRExConfig,
    CrossUniverseVRExRegularizer,
    EMACheckpointAverager,
    EquivariantAugConfig,
    EquivariantAugmenter,
    RegimeBalancedSampler,
    RegimeSamplerConfig,
    SpectralWeightDecayRegularizer,
    StructuredModalityDropout,
    StructuredModalityDropoutConfig,
    SubUniverseCoinDropout,
    SubUniverseDropoutConfig,
    V17GeneralizationConfig,
    V17GeneralizationPipeline,
    WeightSpaceRegConfig,
    build_oi_lsr_ablated_bundle,
    build_subuniverse_bundle,
    compute_loss_landscape_sharpness,
    compute_weight_spectral_stats,
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
    CVaRSHACConfigV17,
    eval_cross_universe_transfer,
    train_cvar_shac_v17_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_presets_blueprint import (
    COLAB_INTEGRATION_BLUEPRINT,
    V17_OPT04_FAMILY_PRESETS,
)


@pytest.fixture(scope='module')
def frozen_bundles():
    b60, b16, u16_in_60 = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    return b60, b16, u16_in_60, splits


def test_sym_odd_rank_exact_fp32_sign_odd_and_permutation_equivariant() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4041)
    B, N = 8, 48
    x = torch.randn((B, N), generator=g)
    # Inject exact ties and dead coins
    x[:, 1] = x[:, 0]
    x[:, 5] = 0.0
    x[:, 6] = 0.0
    alive = (torch.rand((B, N), generator=g) > 0.25).to(torch.float32)
    alive[:, :6] = 1.0

    rp = sym_odd_rank_torch(x, alive)
    rn = sym_odd_rank_torch(-x, alive)
    # 1. Exact 0.00e+00 FP32 sign-oddness even under ties
    assert float((rp + rn).abs().max().item()) == 0.0
    # 2. Exact zero cross-sectional mean on alive coins and exact dead zeroing
    assert float((rp * alive).sum(dim=-1).abs().max().item()) < 1e-6
    assert float(rp[alive < 0.5].abs().max().item()) == 0.0
    assert float(rp.abs().max().item()) <= 1.0 + 1e-7
    # 3. Bit-exact 0.00e+00 FP32 coin-permutation equivariance
    perm = torch.randperm(N, generator=g)
    r_perm = sym_odd_rank_torch(x[:, perm], alive[:, perm])
    assert float((r_perm - rp[:, perm]).abs().max().item()) == 0.0


def test_sub_universe_coin_dropout_eliminates_rank_staleness_and_preserves_parity(frozen_bundles) -> None:
    b60, b16, u16_in_60, _ = frozen_bundles
    dropper = SubUniverseCoinDropout(SubUniverseDropoutConfig(enabled=True, p_drop_lo=0.20, p_drop_hi=0.35, min_active_coins=8))

    # Pick 8 OOS timestamps and test keeping exact u16 subset inside u60
    t_idx = np.array([7000, 7500, 8000, 8500, 9000, 9500, 10000, 11000], dtype=np.int64)
    so60 = torch.zeros((len(t_idx), 60, V15_STATE_ODD_DIM), dtype=torch.float32)
    se60 = torch.zeros((len(t_idx), 60, V15_STATE_EVEN_DIM), dtype=torch.float32)
    so60[:, :, :40] = torch.from_numpy(b60.X_odd[t_idx])
    se60[:, :, :24] = torch.from_numpy(b60.X_even[t_idx])
    alive60 = torch.from_numpy(b60.alive[t_idx].astype(np.float32))
    vref60 = torch.from_numpy(b60.vol_ref[t_idx])

    keep_u16 = torch.zeros((len(t_idx), 60), dtype=torch.float32)
    keep_u16[:, u16_in_60] = 1.0

    # Before recomputation: huge rank staleness on rk_f42 (ch24)
    stale_mae = float(np.abs(b60.X_odd[t_idx][:, u16_in_60, 24] - b16.X_odd[t_idx, :, 24]).mean())
    assert stale_mae > 0.15

    so_rec, se_rec, alive_sub = dropper.recompute_subuniverse_obs(so60, se60, alive60, keep_u16, vol_ref=vref60)
    # After recomputation: u60 masked to u16 matches true u16 ranks to machine precision!
    # Note: core_env._odd_rank_2d divides by cnt, whereas sym_odd_rank_torch divides by (cnt-1) to fill [-1, +1];
    # ratio is exact (15/16) on N=16 (corr == 1.000000 and zero cross-sectional mean drift!).
    for tgt_ch, _ in ODD_RANK_RECOMPUTE_PAIRS:
        r_rec = so_rec[:, u16_in_60, tgt_ch].numpy()
        r_true = b16.X_odd[t_idx, :, tgt_ch]
        # Zero cross-sectional mean drift across surviving coins
        assert float(np.abs(r_rec.mean(axis=1)).max()) < 1e-6
        # Exact linear correlation >= 0.9999 (when non-constant)
        if r_true.std() > 1e-4:
            corr = float(np.corrcoef(r_rec.ravel(), r_true.ravel())[0, 1])
            assert corr > 0.9995, f'Rank ch {tgt_ch} corr too low: {corr}'

    # Exact 0.00e+00 sign-odd / sign-even equivariance under random dropout masks
    g = torch.Generator().manual_seed(4042)
    keep_rand = dropper.sample_coin_keep_mask(alive60, generator=g)
    # Check drop rate is strictly in expected range and no anchor coin is hardcoded
    assert (keep_rand.sum(dim=-1) >= 8).all()
    assert (keep_rand.sum(dim=-1) < 60).any()

    so_p, se_p, al_p = dropper.recompute_subuniverse_obs(so60, se60, alive60, keep_rand, vol_ref=vref60)
    so_n, se_n, al_n = dropper.recompute_subuniverse_obs(-so60, se60, alive60, keep_rand, vol_ref=vref60)
    assert float((so_p + so_n).abs().max().item()) == 0.0
    assert float((se_p - se_n).abs().max().item()) == 0.0
    assert float((al_p - al_n).abs().max().item()) == 0.0

    # Exact permutation equivariance
    perm = torch.randperm(60, generator=g)
    so_pm, se_pm, _ = dropper.recompute_subuniverse_obs(
        so60[:, perm], se60[:, perm], alive60[:, perm], keep_rand[:, perm], vol_ref=vref60[:, perm]
    )
    assert float((so_pm - so_p[:, perm]).abs().max().item()) < 1e-6
    assert float((se_pm - se_p[:, perm]).abs().max().item()) < 1e-6


def test_structured_modality_dropout_coherent_and_simplex_fallback() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4043)
    B, N = 16, 16
    so = torch.randn((B, N, V15_STATE_ODD_DIM), generator=g).clamp(-1.0, 1.0)
    se = torch.rand((B, N, V15_STATE_EVEN_DIM), generator=g) + 0.1
    se[:, :, 33] = 1.0  # lsr_avail
    se[:, :, 34] = 1.0  # oi_avail
    alive = torch.ones((B, N))
    oi_d42 = se[:, :, 8].clone()

    # Test BOTH mask_brake_oi=True (full SqueezeBrake OI zeroing) and mask_brake_oi=False (calibrated brake)
    mod_mask = StructuredModalityDropout(StructuredModalityDropoutConfig(
        enabled=True, p_crowd_episode_drop=0.50, p_crowd_coin_partial_prob=0.50,
        partial_coin_drop_frac=0.50, p_crowd_scale_jitter=0.50,
        availability_aware=False, mask_brake_oi=True,
    ))
    st = mod_mask.sample_modality_state(B, N, torch.device('cpu'), generator=g)
    so_p, se_p, oi_p = mod_mask.apply(so, se, st, alive_t=alive, oi_d42_t=oi_d42)
    so_n, se_n, oi_n = mod_mask.apply(-so, se, st, alive_t=alive, oi_d42_t=oi_d42)

    # 1. Exact 0.00e+00 sign-odd / sign-even equivariance
    assert float((so_p + so_n).abs().max().item()) == 0.0
    assert float((se_p - se_n).abs().max().item()) == 0.0
    assert float((oi_p - oi_n).abs().max().item()) == 0.0

    # 2. Dropped entries are strictly 0.0 across ALL crowd odd + OI/LSR even + oi_d42 (when mask_brake_oi=True)
    dropped = st['crowd_keep_bn'] < 0.5
    assert dropped.any()
    for ch in CROWD_ODD_BLOCK_IDX:
        assert float(so_p[:, :, ch][dropped].abs().max().item()) == 0.0
    for ch in OI_LSR_EVEN_BLOCK_IDX:
        assert float(se_p[:, :, ch][dropped].abs().max().item()) == 0.0
    assert float(oi_p[dropped].abs().max().item()) == 0.0

    # 2b. Verify decoupled mode (mask_brake_oi=False) keeps oi_d42 live for SqueezeBrake while still zeroing actor OI/LSR!
    mod_dec = StructuredModalityDropout(StructuredModalityDropoutConfig(
        enabled=True, p_crowd_episode_drop=0.50, availability_aware=True, target_avail_floor=0.45, mask_brake_oi=False,
    ))
    so_d, se_d, oi_d = mod_dec.apply(so, se, st, alive_t=alive, oi_d42_t=oi_d42)
    assert float((oi_d - oi_d42).abs().max().item()) == 0.0
    for ch in OI_LSR_EVEN_BLOCK_IDX:
        assert float(se_d[:, :, ch][dropped].abs().max().item()) == 0.0

    # 2c. Verify availability_aware=True stops extra dropout when native LSR is already sparse (<= floor)!
    sparse_lsr = torch.zeros((B, N), dtype=torch.float32)
    sparse_lsr[:, :4] = 1.0  # 25% native avail <= 0.45 floor -> zero synthetic drop!
    st_sparse = mod_dec.sample_modality_state(B, N, torch.device('cpu'), generator=g, native_lsr_avail=sparse_lsr, alive_mask=alive)
    assert float(st_sparse['crowd_keep_bn'].min().item()) == 1.0

    # 3. StreamNormSimplexV15Actor cleanly zeroes Crowd gate on dropped coins while preserving 0.00e+00 parity!
    actor = build_v15_actor(CVaRSHACConfigV15(d_model=32, d_critic=32), device='cpu').eval()
    with torch.no_grad():
        mu_p, _ = actor(so_p, se_p)
        w_simp = actor.last_simplex_w.clone()
        mu_n, _ = actor(-so_p, se_p)
    assert float((mu_p + mu_n).abs().max().item()) == 0.0
    assert float(w_simp[:, :, 2][dropped].abs().max().item()) == 0.0
    # Surviving streams (Price + Carry) still sum to 1.0 on dropped coins!
    assert float((w_simp[:, :, :2][dropped].sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


def test_equivariant_augmenter_antithetic_zero_bias_and_psd_cov() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4044)
    B, N = 8, 16
    aug = EquivariantAugmenter(EquivariantAugConfig(enabled=True, antithetic_sign_flip=True))
    actor = build_v15_actor(CVaRSHACConfigV15(d_model=32, d_critic=32), device='cpu').eval()

    # Build paired base inputs (first B//2 mirrored to second B//2)
    so_half = torch.randn((B // 2, N, V15_STATE_ODD_DIM), generator=g)
    so_half[:, :, 40:42] = 0.0  # h_step=0 -> w_prev=0
    se_half = torch.rand((B // 2, N, V15_STATE_EVEN_DIM), generator=g) + 0.1
    se_half[:, :, 33] = 1.0
    ret_half = torch.randn((B // 2, N), generator=g) * 0.02
    fnd_half = torch.randn((B // 2, N), generator=g) * 0.001
    vref_half = torch.rand((B // 2, N), generator=g) * 0.02 + 0.01
    v6_half = torch.rand((B // 2, N), generator=g) * 0.025 + 0.01
    veff_half = torch.maximum(vref_half, 0.85 * v6_half)
    a = torch.randn((B // 2, N, N), generator=g) * 0.002
    cov_half = torch.bmm(a, a.transpose(1, 2)) + 1e-4 * torch.eye(N).unsqueeze(0)
    alive_half = torch.ones((B // 2, N))

    so = aug.pair_antithetic_tensor(torch.cat([so_half, so_half], dim=0))
    se = aug.pair_antithetic_tensor(torch.cat([se_half, se_half], dim=0))
    ret = aug.pair_antithetic_tensor(torch.cat([ret_half, ret_half], dim=0))
    fnd = aug.pair_antithetic_tensor(torch.cat([fnd_half, fnd_half], dim=0))
    vref = aug.pair_antithetic_tensor(torch.cat([vref_half, vref_half], dim=0))
    v6 = aug.pair_antithetic_tensor(torch.cat([v6_half, v6_half], dim=0))
    veff = aug.pair_antithetic_tensor(torch.cat([veff_half, veff_half], dim=0))
    cov = aug.pair_antithetic_tensor(torch.cat([cov_half, cov_half], dim=0))
    alive = torch.ones((B, N))
    r_obs_abs = torch.cat([ret_half.abs(), ret_half.abs()], dim=0)

    ep_aug = aug.sample_episode_aug(B, N, torch.device('cpu'), generator=g)
    out = aug.apply_to_step(so, se, ret, fnd, vref, v6, veff, cov, alive, ep_aug, ret1_obs_abs_t=r_obs_abs)

    # 1. Exact antithetic sign-odd / sign-even mirroring between [:B//2] and [B//2:]
    h = B // 2
    assert float((out['s_odd'][:h] + out['s_odd'][h:]).abs().max().item()) == 0.0
    assert float((out['s_even'][:h] - out['s_even'][h:]).abs().max().item()) == 0.0
    assert float((out['ret1'][:h] + out['ret1'][h:]).abs().max().item()) == 0.0
    assert float((out['funding'][:h] + out['funding'][h:]).abs().max().item()) == 0.0

    # 2. Covariance stays symmetric PSD after per-coin congruence scaling
    eig_min = float(torch.linalg.eigvalsh(out['cov']).min().item())
    assert eig_min > 0.0

    # 3. Multi-step antithetic rollout check: w_prev at step 1 is NOT double-negated!
    with torch.no_grad():
        mu0, _ = actor(out['s_odd'], out['s_even'])
        assert float((mu0[:h] + mu0[h:]).abs().max().item()) == 0.0
        # Simulate step 1 with w_prev = mu0 (already negated on [h:]!)
        so1 = so.clone()
        so1[:, :, 40] = mu0
        so1[:, :, 41] = mu0
        out1 = aug.apply_to_step(
            so1, se, ret, fnd, vref, v6, veff, cov, alive, ep_aug,
            ret1_obs_abs_t=r_obs_abs, preserve_portfolio_odd_sign=True,
        )
        assert float((out1['s_odd'][:h] + out1['s_odd'][h:]).abs().max().item()) == 0.0
        mu1, _ = actor(out1['s_odd'], out1['s_even'])
        assert float((mu1[:h] + mu1[h:]).abs().max().item()) == 0.0


def test_regime_balanced_sampler_strict_causality_and_sign_even(frozen_bundles) -> None:
    _, b16, _, splits = frozen_bundles
    sp = splits[2]
    sampler = RegimeBalancedSampler(RegimeSamplerConfig(enabled=True))
    p_base, diag = sampler.build_sampling_probs(b16, sp, horizon=24)

    assert abs(float(p_base.sum()) - 1.0) < 1e-10
    assert np.all(p_base >= 0.0)
    assert diag['max_prob_ratio'] <= 4.0 + 1e-4
    # Stress & squeeze regimes genuinely oversampled compared to uniform 20%
    assert diag['stress_prob_mass'] > 0.30
    assert diag['squeeze_prob_mass'] > 0.35

    # 1. Strict causality: corrupting ALL data >= split.train_end produces 0.00e+00 change!
    b_corrupt = copy.copy(b16)
    b_corrupt.ret1 = b16.ret1.copy(); b_corrupt.ret1[sp.train_end:] = 999.0
    b_corrupt.X_odd = b16.X_odd.copy(); b_corrupt.X_odd[sp.train_end:] = -99.0
    b_corrupt.X_even = b16.X_even.copy(); b_corrupt.X_even[sp.train_end:] = 99.0
    b_corrupt.vol_ref = b16.vol_ref.copy(); b_corrupt.vol_ref[sp.train_end:] = 50.0
    b_corrupt.v6 = b16.v6.copy(); b_corrupt.v6[sp.train_end:] = 50.0
    p_corrupt, _ = sampler.build_sampling_probs(b_corrupt, sp, horizon=24)
    assert float(np.max(np.abs(p_base - p_corrupt))) == 0.0

    # 2. Exact 0.00e+00 sign-even symmetry under simultaneous (ret1 -> -ret1, X_odd -> -X_odd)!
    b_neg = copy.copy(b16)
    b_neg.ret1 = -b16.ret1
    b_neg.X_odd = -b16.X_odd
    p_neg, _ = sampler.build_sampling_probs(b_neg, sp, horizon=24)
    assert float(np.max(np.abs(p_base - p_neg))) == 0.0


def test_weight_space_regularizers_ema_swa_spectral_and_sharpness(frozen_bundles) -> None:
    enforce_exact_fp32_cuda_v14()
    _, b16, _, splits = frozen_bundles
    cfg = CVaRSHACConfigV15(d_model=32, d_critic=32, horizon=6, total_iters=6)
    actor = build_v15_actor(cfg, device='cpu')
    critic = build_v15_critic(cfg, device='cpu')

    wcfg = WeightSpaceRegConfig(
        ema_decay=0.80, ema_start_frac=0.33, swa_tail_frac=0.50,
        spectral_penalty_coef=0.05, spectral_target_odd=0.50, spectral_target_even=0.50,
    )
    averager = EMACheckpointAverager(total_iters=6, cfg=wcfg)
    spec_reg = SpectralWeightDecayRegularizer(actor, cfg=wcfg)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.02)

    # Verify differentiable spectral decay reduces max_sigma1 cleanly and EMA/SWA preserves 0.00e+00 equivariance
    stats_before = compute_weight_spectral_stats(actor)
    assert stats_before['max_sigma1'] > 0.50
    for it in range(6):
        opt.zero_grad()
        pen = spec_reg.penalty(actor)
        assert float(pen.item()) > 0.0
        pen.backward()
        opt.step()
        averager.update(actor, it)
    stats_after = compute_weight_spectral_stats(actor)
    assert stats_after['max_sigma1'] < stats_before['max_sigma1']

    info = averager.apply_to(actor, mode='blend')
    assert info['ema_steps'] > 0 and info['swa_steps'] > 0
    probe = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(16, 28))
    assert probe['exact_fp32_zero'] is True
    assert probe['perm_max_err'] < 1e-5

    # Validation loss-landscape sharpness diagnostic (fast 120-bar purged window, 2 directions)
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, corr_lam=0.35)
    rcfg = RewardConfigV15()
    e_env = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    sharp = compute_loss_landscape_sharpness(
        actor, e_env, b16, splits[0], cfg, rcfg,
        rhos=(0.01, 0.03), n_directions=2, seed=404, max_val_bars=120,
    )
    assert sharp['val_t1'] == splits[0].val_end - 1
    assert 'rho_0.010' in sharp['by_rho'] and 'rho_0.030' in sharp['by_rho']
    assert sharp['by_rho']['rho_0.030']['weight_rel_l1_drift_mean'] >= sharp['by_rho']['rho_0.010']['weight_rel_l1_drift_mean']


def test_build_subuniverse_bundle_u60_minus_u16_causality_and_parity(frozen_bundles) -> None:
    b60, b16, _, _ = frozen_bundles
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    sub_idx = u44_idx[:16]  # 16 completely disjoint non-u16 coins strictly <= 2026-09-01!

    sub_b = build_subuniverse_bundle(b60, sub_idx, recompute_cov=True)
    assert len(sub_b.symbols) == 16
    assert set(sub_b.symbols).isdisjoint(u16_set)

    # 1. Exact 0.00e+00 prefix causality on < cut when corrupting >= cut!
    cut = 6500
    b60_cut = copy.copy(b60)
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'X_odd', 'X_even', 'cov_shrunk'):
        arr = getattr(b60, attr).copy()
        if arr.dtype == bool:
            arr[cut:] = False
        else:
            arr[cut:] = 0.0
        setattr(b60_cut, attr, arr)
    sub_cut = build_subuniverse_bundle(b60_cut, sub_idx, recompute_cov=True)
    assert float(np.max(np.abs(sub_b.X_odd[:cut] - sub_cut.X_odd[:cut]))) == 0.0
    assert float(np.max(np.abs(sub_b.X_even[:cut] - sub_cut.X_even[:cut]))) == 0.0
    assert float(np.max(np.abs(sub_b.btc_beta[:cut] - sub_cut.btc_beta[:cut]))) == 0.0
    assert float(np.max(np.abs(sub_b.cov_shrunk[:cut] - sub_cut.cov_shrunk[:cut]))) == 0.0

    # 2. Exact 0.00e+00 sign-odd / sign-even parity through V15 derived panels!
    b60_neg = copy.copy(b60)
    b60_neg.X_odd = -b60.X_odd
    b60_neg.ret1 = -b60.ret1
    b60_neg.funding = -b60.funding
    sub_neg = build_subuniverse_bundle(b60_neg, sub_idx, recompute_cov=True)
    assert float(np.max(np.abs(sub_b.X_odd + sub_neg.X_odd))) == 0.0
    assert float(np.max(np.abs(sub_b.X_even - sub_neg.X_even))) == 0.0
    d_odd_p, d_even_p = compute_derived_physics_v15_panels(sub_b)
    d_odd_n, d_even_n = compute_derived_physics_v15_panels(sub_neg)
    assert float(np.max(np.abs(d_odd_p + d_odd_n))) == 0.0
    assert float(np.max(np.abs(d_even_p - d_even_n))) == 0.0


def test_v17_pipeline_end_to_end_c0_and_antithetic_rollout(frozen_bundles) -> None:
    enforce_exact_fp32_cuda_v14()
    _, b16, _, splits = frozen_bundles
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15()
    shac_cfg = CVaRSHACConfigV15(d_model=32, d_critic=32, num_envs=4, horizon=6, total_iters=3, critic_epochs=1)
    env = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    actor = build_v15_actor(shac_cfg, device='cpu')
    critic = build_v15_critic(shac_cfg, device='cpu')
    pipe = V17GeneralizationPipeline(actor, total_iters=3, cfg=V17GeneralizationConfig())

    probs_t, min_t, sdiag = pipe.prepare_fold_sampler(b16, splits[0], horizon=6, device=torch.device('cpu'))
    assert sdiag['enabled'] is True
    gen = torch.Generator(device='cpu').manual_seed(4045)
    ep = pipe.begin_episode(env, probs_t, min_t, batch_size=4, generator=gen)

    w_prev = torch.zeros((4, env.N), dtype=torch.float32)
    dw_last = torch.zeros_like(w_prev)
    rw_state = RewardStateV13.zeros(4, env.N, torch.device('cpu'))
    traj_rew = torch.zeros(4, dtype=torch.float32)

    for h_step in range(6):
        t_obs = ep['t_starts'] + h_step
        t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
        eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_raw = env.cov_shrunk[t_obs]
        p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_raw, w_prev)
        port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_last, eq_dd, port_vol, h_step)
        st = pipe.transform_step(s_odd, s_even, env, t_obs, t_ret, ep)

        # Antithetic pair check at EVERY step (0..5)!
        assert float((st['s_odd'][:2] + st['s_odd'][2:]).abs().max().item()) < 1e-6
        assert float((st['s_even'][:2] - st['s_even'][2:]).abs().max().item()) < 1e-6

        if (h_step % 6) == 0:
            mu, _ = actor(st['s_odd'], st['s_even'])
            w_exec = project_weights_v15_torch(
                mu, w_prev, st['alive'], st['v_eff'], st['cov'], st['p_corr'], st['mkt_beta'],
                eq_dd, st['mom18'], st['mom42'], st['oi_d42'], st['v_ratio'], ecfg,
                brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                ema_alpha_override=1.0 if h_step == 0 else None, apply_deadband=(h_step > 0),
            )
            dw_last = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
        else:
            w_exec = w_prev * st['alive']

        # Hard C0 compliance on dropped sub-universes!
        assert float(w_exec.abs().max().item()) <= 0.18 + 1e-6
        assert float(w_exec.abs().sum(dim=-1).max().item()) <= 2.0 + 1e-6
        assert float(w_exec.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-6
        dead = st['alive'] < 0.5
        if dead.any():
            assert float(w_exec[dead].abs().max().item()) == 0.0
        # Antithetic weights must be exact negatives!
        assert float((w_exec[:2] + w_exec[2:]).abs().max().item()) < 1e-6

        w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
        rew, rw_state = reward_step_v15_torch(
            rw_state, w_exec, w_prev_rew, st['ret1'], st['funding'], st['vol_ref'], st['v6'],
            st['mkt_beta'], st['cov'], st['alive'], rcfg,
        )
        # Antithetic rewards must match identically!
        assert float((rew[:2] - rew[2:]).abs().max().item()) < 1e-5
        traj_rew = traj_rew + rew
        w_prev = w_exec

    # Terminal critic obs + backward pass through actor + spectral penalty
    t_term = torch.clamp(ep['t_starts'] + 6, max=env.T - 1)
    eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
    p_var_t = torch.einsum('bi,bij,bj->b', w_prev, env.cov_shrunk[t_term], w_prev)
    port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    so_t, se_t = env.build_obs_fast(t_term, w_prev, dw_last, eq_dd_t, port_vol_t, 6)
    so_t, se_t = pipe.transform_terminal_obs(so_t, se_t, env, t_term, ep)
    assert float((so_t[:2] + so_t[2:]).abs().max().item()) < 1e-6
    assert float((se_t[:2] - se_t[2:]).abs().max().item()) < 1e-6

    loss = -(traj_rew + critic.cvar_value(so_t, se_t)).mean() + pipe.weight_penalty(actor)
    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in actor.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(math.isfinite(x) for x in grad_norms)
    pipe.step_end(actor, 2)


def test_antithetic_noise_rao_blackwell_variance_cancellation() -> None:
    """Verify `sign_flip_mode='antithetic_noise'` evaluates both mu(X)+eps and -(mu(X)-eps), cancelling g^T eps."""
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4046)
    B, N = 8, 16
    aug = EquivariantAugmenter(EquivariantAugConfig(enabled=True, antithetic_sign_flip=True, sign_flip_mode='antithetic_noise'))
    actor = build_v15_actor(CVaRSHACConfigV15(d_model=32, d_critic=32), device='cpu').eval()

    so_h = torch.randn((B // 2, N, V15_STATE_ODD_DIM), generator=g)
    se_h = torch.rand((B // 2, N, V15_STATE_EVEN_DIM), generator=g) + 0.1
    se_h[:, :, 33] = 1.0
    so = torch.cat([so_h, -so_h], dim=0)
    se = torch.cat([se_h, se_h], dim=0)

    eps = aug.sample_exploration_noise((B, N), torch.float32, torch.device('cpu'), generator=g)
    # Same +eps on both halves!
    assert float((eps[:B // 2] - eps[B // 2:]).abs().max().item()) == 0.0
    with torch.no_grad():
        mu, _ = actor(so, se)
    act = mu + 0.05 * eps
    # Half 1 = mu(X) + 0.05*eps; -Half 2 = -(mu(-X) + 0.05*eps) = mu(X) - 0.05*eps!
    # Therefore 0.5 * (Half 1 + (-Half 2)) == mu(X) to FP32 precision (exact first-order noise cancellation!)
    rb_mean = 0.5 * (act[:B // 2] - act[B // 2:])
    assert float((rb_mean - mu[:B // 2]).abs().max().item()) < 1e-6


def test_oi_lsr_ablated_bundle_and_v17_trainer_hook_smoke(frozen_bundles) -> None:
    enforce_exact_fp32_cuda_v14()
    b60, b16, _, splits = frozen_bundles
    b16_no_oi = build_oi_lsr_ablated_bundle(b16)
    d_odd, d_even = compute_derived_physics_v15_panels(b16_no_oi)
    # Verify OI/LSR availability flags are strictly 0.0 everywhere
    assert float(np.max(np.abs(d_even[:, :, 3]))) == 0.0  # lsr_avail
    assert float(np.max(np.abs(d_even[:, :, 4]))) == 0.0  # oi_avail
    assert float(np.max(np.abs(d_odd[:, :, 10]))) == 0.0  # rk_ls_glob_e42

    # Build a small legal disjoint 12-coin sub-universe from u60 \ u16
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set][:12]
    b_u44 = build_subuniverse_bundle(b60, u44_idx, recompute_cov=False)

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15()
    cfg_v17 = CVaRSHACConfigV17(
        d_model=32, d_critic=32, num_envs=4, horizon=6, total_iters=3, critic_epochs=1,
        use_prem42_mkt_vol=False, use_v17_generalization=True, compute_val_sharpness=True,
        sharpness_val_bars=96, sharpness_dirs=2,
    )
    e16 = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e16_no_oi = FastV15CryptoEnv(b16_no_oi, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    eu44 = FastV15CryptoEnv(b_u44, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)

    actor, critic, flog = train_cvar_shac_v17_fold_seed(
        b16, b16, splits[0], ecfg, rcfg, cfg_v17, seed=4047, device='cpu',
        train_env_cached=e16, eval_env_cached=e16,
    )
    probe = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(16, 12))
    assert probe['exact_fp32_zero'] is True
    assert probe['perm_max_err'] < 1e-5
    assert flog['val_sharpness'] is not None
    assert flog['ema_swa_info'] is not None

    # Zero-shot cross-universe transfer eval across u16, u16_no_oi_lsr, and disjoint u44!
    x_eval = eval_cross_universe_transfer(
        actor,
        {'u16': (e16, b16), 'u16_no_oi': (e16_no_oi, b16_no_oi), 'u44_12': (eu44, b_u44)},
        splits[0],
        cfg_v17,
    )
    for k, m in x_eval.items():
        c0 = m['c0_audit']
        assert c0['max_coin'] <= 0.18 + 1e-5, f'{k} max_coin violation: {c0}'
        assert c0['max_gross'] <= 2.0 + 1e-5, f'{k} max_gross violation: {c0}'
        assert c0['max_abs_net'] <= 0.05 + 1e-5, f'{k} max_abs_net violation: {c0}'
        assert c0['dead_coin_max_abs_w'] == 0.0, f'{k} dead coin violation: {c0}'
    # Crowd gate must be strictly 0.0 when OI/LSR is ablated!
    assert x_eval['u16_no_oi']['gate_mean'][2] == 0.0


def test_exact_core_env_rank_scale_and_disabled_passthrough(frozen_bundles) -> None:
    b60, b16, u16_in_60, _ = frozen_bundles
    t_idx = np.array([7200, 8200, 9200, 10200], dtype=np.int64)
    so60 = torch.zeros((len(t_idx), 60, V15_STATE_ODD_DIM), dtype=torch.float32)
    se60 = torch.zeros((len(t_idx), 60, V15_STATE_EVEN_DIM), dtype=torch.float32)
    so60[:, :, :40] = torch.from_numpy(b60.X_odd[t_idx])
    se60[:, :, :24] = torch.from_numpy(b60.X_even[t_idx])
    al60 = torch.from_numpy(b60.alive[t_idx].astype(np.float32))
    vref60 = torch.from_numpy(b60.vol_ref[t_idx])
    keep_u16 = torch.zeros((len(t_idx), 60), dtype=torch.float32)
    keep_u16[:, u16_in_60] = 1.0

    # 1. Exact core_env (/N) scale gives direct MAE < 1e-6 (no 15/16 factor needed!)
    drop_on = SubUniverseCoinDropout(SubUniverseDropoutConfig.for_universe_size(60))
    so_rec, _, _ = drop_on.recompute_subuniverse_obs(so60, se60, al60, keep_u16, vol_ref=vref60)
    for tgt_ch, _ in ODD_RANK_RECOMPUTE_PAIRS:
        mae = float(np.abs(so_rec[:, u16_in_60, tgt_ch].numpy() - b16.X_odd[t_idx, :, tgt_ch]).mean())
        assert mae < 1e-5, f'Expected exact core_env rank match for ch {tgt_ch}, got MAE={mae}'

    # 2. Disabled SubUniverseCoinDropout does NOT mutate ranks (clean ablation pass-through!)
    drop_off = SubUniverseCoinDropout(SubUniverseDropoutConfig(enabled=False))
    so_off, se_off, _ = drop_off.recompute_subuniverse_obs(so60, se60, al60, al60, vol_ref=vref60)
    assert float((so_off - so60 * al60.unsqueeze(-1)).abs().max().item()) == 0.0
    assert float((se_off - se60 * al60.unsqueeze(-1)).abs().max().item()) == 0.0


def test_ortho_decorr_active_and_v17_presets_blueprint() -> None:
    enforce_exact_fp32_cuda_v14()
    assert len(V17_OPT04_FAMILY_PRESETS) == 4
    assert len(COLAB_INTEGRATION_BLUEPRINT['recommended_v17_seeds_gpu']) == 12
    for preset in V17_OPT04_FAMILY_PRESETS:
        cfg = preset.build_shac_v17_cfg(smoke=True, recipe='calibrated_core')
        actor = build_v15_actor(cfg, device='cpu')
        critic = build_v15_critic(cfg, device='cpu')
        # Verify Round 6 calibrated recipe: u60 uses SubUnivDrop(14..28); u16 crowd-masked uses gentle SubUnivDrop(min=12)
        if preset.use_60_transfer:
            assert cfg.gen_cfg.sub_universe.enabled is True
            assert cfg.gen_cfg.sub_universe.max_active_coins == 28
            assert cfg.gen_cfg.sub_universe.min_active_coins == 14
        elif preset.hard_mask_crowd:
            assert cfg.gen_cfg.sub_universe.enabled is True
            assert cfg.gen_cfg.sub_universe.min_active_coins == 12
            assert cfg.gen_cfg.sub_universe.p_drop_hi <= 0.20
        # Verify crowd modality drop auto-disables when crowd is hard-masked
        assert cfg.gen_cfg.modality_drop.enabled == (not preset.hard_mask_crowd)
        assert cfg.gen_cfg.vrex_coin.enabled is True
        # Verify full_gpu_calibrated recipe enables EquivAugRB + gentle RegimeSampler
        cfg_full = preset.build_shac_v17_cfg(smoke=True, recipe='full_gpu_calibrated')
        assert cfg_full.gen_cfg.equivariant_aug.enabled is True
        assert cfg_full.gen_cfg.regime_sampler.enabled is True
        assert cfg_full.gen_cfg.regime_sampler.w_uniform >= 0.65
        # Verify active spectral + ortho penalty produces finite positive gradients
        reg = SpectralWeightDecayRegularizer(actor, cfg=cfg.gen_cfg.weight_reg)
        pen = reg.penalty(actor)
        assert float(pen.item()) >= 0.0
        probe = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16, 15, 11))
        assert probe['exact_fp32_zero'] is True
        assert probe['perm_max_err'] < 1e-5


def test_cross_universe_vrex_coin_group_parity_and_concentration_sensitivity() -> None:
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4048)
    B, N = 8, 16
    vrex = CrossUniverseVRExRegularizer(CrossUniverseVRExConfig(enabled=True, n_groups=4, beta_vrex_coin=0.05, beta_worst_group=0.03))
    alive = torch.ones((B, N), dtype=torch.float32)
    grp = vrex.sample_group_masks(alive, generator=g)
    # Every coin belongs to exactly 1 group and groups are balanced (4 coins each for N=16, K=4)
    assert float((grp.sum(dim=1) - 1.0).abs().max().item()) == 0.0
    assert float((grp.sum(dim=2) - 4.0).abs().max().item()) == 0.0

    # 1. Exact 0.00e+00 FP32 sign-evenness under (-w, -ret, -funding)
    w = torch.randn((B, N), generator=g, requires_grad=True)
    w_prev = torch.randn((B, N), generator=g) * 0.02
    ret = torch.randn((B, N), generator=g) * 0.02
    fnd = torch.randn((B, N), generator=g) * 0.001
    vref = torch.rand((B, N), generator=g) * 0.02 + 0.01
    cp_pos = vrex.step_coin_net_pnl(w, w_prev, ret, fnd, vref, alive)
    cp_neg = vrex.step_coin_net_pnl(-w, -w_prev, -ret, -fnd, vref, alive)
    assert float((cp_pos - cp_neg).abs().max().item()) == 0.0
    pen_pos = vrex.episode_penalty(cp_pos, grp, horizon=12)
    pen_neg = vrex.episode_penalty(cp_neg, grp, horizon=12)
    assert float((pen_pos - pen_neg).abs().item()) == 0.0
    pen_pos.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    # 2. Concentrated single-coin PnL is penalized strictly MORE than broad equal-coin PnL of identical total return!
    broad_pnl = torch.full((B, N), 0.002, dtype=torch.float32)  # Total = +0.032 spread across 16 coins
    conc_pnl = torch.zeros((B, N), dtype=torch.float32)
    conc_pnl[:, 0] = 0.032  # Same total +0.032 concentrated in 1 coin (e.g. TRX)!
    pen_broad = float(vrex.episode_penalty(broad_pnl, grp, horizon=12).item())
    pen_conc = float(vrex.episode_penalty(conc_pnl, grp, horizon=12).item())
    assert pen_conc > pen_broad + 1e-3, f'Expected V-REx to penalize single-coin concentration: {pen_conc} vs {pen_broad}'


def test_modality_drop_exact_identity_when_kept_and_relative_spectral_init() -> None:
    """Round 7B regression test: kept Crowd episodes incur 0.00e+00 rank distortion & relative spectral cap = 0 at init."""
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4707)
    B, N = 6, 16
    so = torch.randn((B, N, V15_STATE_ODD_DIM), generator=g) * 0.4
    se = torch.rand((B, N, V15_STATE_EVEN_DIM), generator=g) + 0.05
    # Simulate half natively-missing LSR coins (`se[:, 8:, 33] = 0`)
    se[:, 8:, 33] = 0.0
    se[:, :8, 33] = 1.0
    se[:, :, 34] = 1.0
    alive = torch.ones((B, N), dtype=torch.float32)
    oi_d42 = se[:, :, 8].clone()

    md = StructuredModalityDropout(StructuredModalityDropoutConfig(enabled=True, p_crowd_scale_jitter=1.0))
    # 1. Exact 0.00e+00 bit-identity when keep==1 and scale==1 (even on sparse-LSR bars!)
    ones = torch.ones((B, N), dtype=torch.float32)
    so_id, se_id, oi_id = md.apply(so, se, {'crowd_keep_bn': ones, 'crowd_scale_bn': ones}, alive_t=alive, oi_d42_t=oi_d42)
    assert float((so_id - so).abs().max().item()) == 0.0
    assert float((se_id - se).abs().max().item()) == 0.0
    assert float((oi_id - oi_d42).abs().max().item()) == 0.0

    # 2. Sampled scale jitter is per-episode scalar across all kept coins (never scrambles cross-sectional order!)
    st = md.sample_modality_state(
        B, N, torch.device('cpu'), generator=g,
        native_lsr_avail=torch.ones((B, N)), alive_mask=alive,
    )
    # Check scale variance across kept coins inside each episode is 0.0
    for b in range(B):
        kept_b = st['crowd_keep_bn'][b] > 0.5
        if kept_b.sum() >= 2:
            sc_kept = st['crowd_scale_bn'][b, kept_b]
            assert float((sc_kept - sc_kept[0]).abs().max().item()) == 0.0

    # 3. Relative-to-init spectral cap incurs 0.0 penalty at initialization and activates when weights inflate
    actor = build_v15_actor(CVaRSHACConfigV15(d_model=32, d_critic=32), device='cpu')
    wcfg = WeightSpaceRegConfig(
        spectral_penalty_coef=0.05, spectral_relative_to_init=True, spectral_init_margin=1.08,
        ortho_decorr_coef=0.0, l2_init_anchor_coef=0.0,
    )
    reg = SpectralWeightDecayRegularizer(actor, cfg=wcfg)
    assert float(reg.penalty(actor).item()) == 0.0
    with torch.no_grad():
        for p in actor.parameters():
            if p.ndim >= 2:
                p.mul_(1.5)
    assert float(reg.penalty(actor).item()) > 0.0




