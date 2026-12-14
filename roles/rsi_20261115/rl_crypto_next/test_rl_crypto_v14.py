"""Unit, causality, poison-invariance & exact FP32 equivariance tests for RL Crypto V14 Engine."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    CARRY_V13_FULL_IDX,
    CROWD_V13_IDX,
    V13_STATE_EVEN_DIM,
    V13_STATE_ODD_DIM,
    FastV13CryptoEnv,
    RewardConfigV13,
    RewardStateV13,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    EVEN_CARRY_CROWD_IDX,
    CVaRSHACConfigV14,
    _project_c0_v14_torch,
    build_v14_actor,
    build_v14_critic,
    compute_eb_condrg_fold_weights,
    deterministic_rollout_v14_actor,
    eval_val_r6_metrics_batch,
    probe_v14_equivariance,
    project_weights_v14_torch,
    reward_step_v14_torch,
)
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import main as train_v14_main


def test_v14_exact_fp32_equivariance_all_4_modes() -> None:
    for mode_kw in [
        dict(carry_mode='full', hard_mask_price=False, hard_mask_carry=False, hard_mask_crowd=False, use_regime_risk_head=False),
        dict(carry_mode='full', hard_mask_price=False, hard_mask_carry=True, hard_mask_crowd=True, use_regime_risk_head=False),
        dict(carry_mode='basis_only', hard_mask_price=True, hard_mask_carry=False, hard_mask_crowd=True, use_regime_risk_head=False),
        dict(carry_mode='full', hard_mask_price=True, hard_mask_carry=True, hard_mask_crowd=False, use_regime_risk_head=True),
    ]:
        cfg = CVaRSHACConfigV14(d_model=32, d_critic=32, **mode_kw)
        actor = build_v14_actor(cfg, device='cpu')
        critic = build_v14_critic(cfg, device='cpu')
        probe = probe_v14_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16))
        assert probe['exact_fp32_zero'], f'Failed FP32 zero equivariance for {mode_kw}: {probe}'
        assert probe['perm_max_err'] < 1e-5


def test_v14_sealed_pure_price_idio_zero_carry_crowd_leakage() -> None:
    """W4_09: Verify ch44 (rk_sq_esc) AND even carry/crowd/collision channels have 0.00e+00 effect."""
    cfg = CVaRSHACConfigV14(d_model=32, d_critic=32, hard_mask_carry=True, hard_mask_crowd=True)
    actor = build_v14_actor(cfg, device='cpu').eval()
    g = torch.Generator().manual_seed(14)
    so = torch.randn((4, 16, V13_STATE_ODD_DIM), generator=g)
    se = torch.rand((4, 16, V13_STATE_EVEN_DIM), generator=g) + 0.1
    so_pert = so.clone()
    se_pert = se.clone()
    for ch in list(CARRY_V13_FULL_IDX) + list(CROWD_V13_IDX) + [44]:
        so_pert[:, :, ch] = torch.randn((4, 16), generator=g) * 10.0
    for ch in EVEN_CARRY_CROWD_IDX:
        se_pert[:, :, ch] = torch.rand((4, 16), generator=g) * 10.0 + 1.0
    with torch.no_grad():
        mu1, rm1 = actor(so, se)
        mu2, rm2 = actor(so_pert, se_pert)
    assert float((mu1 - mu2).abs().max().item()) == 0.0
    assert float((rm1 - rm2).abs().max().item()) == 0.0


def test_v14_exact_c0_stress_and_reward_equivariance() -> None:
    """W4_17: Extreme asymmetric [+1]*14, [-1]*2 stress MUST satisfy hard C0 exactly."""
    w_bad = torch.tensor([[1.0] * 14 + [-1.0, -1.0]], dtype=torch.float32)
    alive = torch.ones((1, 16), dtype=torch.float32)
    w_proj = _project_c0_v14_torch(w_bad, alive, max_coin=0.18, max_net=0.50, max_gross=2.0, rel_share_cap=0.125)
    assert float(w_proj.abs().max().item()) <= 0.18 + 1e-6
    assert float(w_proj.sum().abs().item()) <= 0.50 + 1e-6
    assert float(w_proj.abs().sum().item()) <= 2.0 + 1e-6
    w_proj_n = _project_c0_v14_torch(-w_bad, alive, max_coin=0.18, max_net=0.50, max_gross=2.0, rel_share_cap=0.125)
    assert float((w_proj + w_proj_n).abs().max().item()) == 0.0

    torch.manual_seed(140)
    B, N = 4, 16
    score = torch.randn(B, N) * 0.5
    w_prev = torch.randn(B, N) * 0.02
    v_eff = torch.rand(B, N) * 0.02 + 0.01
    a = torch.randn(B, N, N) * 0.002
    cov_t = torch.bmm(a, a.transpose(1, 2)) + 1e-4 * torch.eye(N).unsqueeze(0)
    p_corr = torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    beta = torch.rand(B, N) * 0.8 + 0.6
    eq_dd = torch.rand(B) * 0.03
    mom18, mom42 = torch.randn(B, N), torch.randn(B, N)
    oi_d42, v_ratio = torch.rand(B, N), torch.rand(B, N) * 1.8 + 0.5
    rm = torch.rand(B) * 0.7 + 0.6
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.30, deadband=0.008, corr_lam=0.35)
    wp = project_weights_v14_torch(score, w_prev, torch.ones(B, N), v_eff, cov_t, p_corr, beta, eq_dd, mom18, mom42, oi_d42, v_ratio, ecfg, reg_mult=rm)
    wn = project_weights_v14_torch(-score, -w_prev, torch.ones(B, N), v_eff, cov_t, p_corr, beta, eq_dd, -mom18, -mom42, oi_d42, v_ratio, ecfg, reg_mult=rm)
    assert float((wp + wn).abs().max().item()) < 1e-6

    rcfg = RewardConfigV13()
    ret, fnd = torch.randn(B, N) * 0.02, torch.randn(B, N) * 0.0005
    rp, _ = reward_step_v14_torch(RewardStateV13.zeros(B, N, torch.device('cpu')), wp, w_prev, ret, fnd, v_eff, v_eff * v_ratio, beta, cov_t, torch.ones(B, N), rcfg)
    rn, _ = reward_step_v14_torch(RewardStateV13.zeros(B, N, torch.device('cpu')), -wp, -w_prev, -ret, -fnd, v_eff, v_eff * v_ratio, beta, cov_t, torch.ones(B, N), rcfg)
    assert float((rp - rn).abs().max().item()) < 1e-6


def test_v14_val_gating_42bar_poison_invariance_and_sign_equivariance() -> None:
    """W4_06: Exact 0.00e+00 42-bar poison invariance & FP32 sign-flip equivariance of EB_CondRG_Soft."""
    b = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits = compute_crypto_fold_splits(b.timestamps, REFITS)
    sp = splits[0]
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.30, deadband=0.008)
    rcfg = RewardConfigV13()
    cfg = CVaRSHACConfigV14(d_model=32, d_critic=32)
    actor = build_v14_actor(cfg, device='cpu').eval()

    env_clean = FastV13CryptoEnv(b, env_cfg=ecfg, reward_cfg=rcfg, device='cpu')
    wv_clean, _ = deterministic_rollout_v14_actor(actor, env_clean, t_start=sp.val_start, t_end=sp.val_end - 1, cfg=cfg)

    # Poison EVERYTHING from val_end onward (exact 42-bar purge before test_start!)
    b_pois = copy.copy(b)
    b_pois.ret1 = b.ret1.copy()
    b_pois.funding = b.funding.copy()
    b_pois.X_odd = b.X_odd.copy()
    b_pois.X_even = b.X_even.copy()
    b_pois.alive = b.alive.copy()
    b_pois.ret1[sp.val_end:] = 999.0
    b_pois.funding[sp.val_end:] = 999.0
    b_pois.X_odd[sp.val_end:] = 999.0
    b_pois.X_even[sp.val_end:] = 999.0
    b_pois.alive[sp.val_end:] = False
    env_pois = FastV13CryptoEnv(b_pois, env_cfg=ecfg, reward_cfg=rcfg, device='cpu')
    wv_pois, _ = deterministic_rollout_v14_actor(actor, env_pois, t_start=sp.val_start, t_end=sp.val_end - 1, cfg=cfg)
    assert float(np.max(np.abs(wv_clean - wv_pois))) == 0.0

    # EB_CondRG_Soft exact sign-flip equivariance across 12 synthetic seeds
    rng = np.random.default_rng(1414)
    wv_batch = (wv_clean[None, :, :] + rng.standard_normal((12, wv_clean.shape[0], 16)) * 0.005).astype(np.float32)
    vm_p = eval_val_r6_metrics_batch(wv_batch, b, sp.val_start, sp.val_end)
    a_p, _ = compute_eb_condrg_fold_weights(wv_batch, vm_p, rebalance_bars=6)

    b_neg = copy.copy(b)
    b_neg.ret1 = -b.ret1
    b_neg.funding = -b.funding
    vm_n = eval_val_r6_metrics_batch(-wv_batch, b_neg, sp.val_start, sp.val_end)
    a_n, _ = compute_eb_condrg_fold_weights(-wv_batch, vm_n, rebalance_bars=6)
    assert float(np.max(np.abs(a_p - a_n))) < 1e-12


def test_v14_smoke_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / 'v14_smoke.json'
    ckpt_dir = tmp_path / 'v14_ckpts'
    rep = train_v14_main([
        '--device', 'cpu',
        '--smoke',
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
    ])
    assert out_json.is_file()
    assert out_json.with_suffix('.json.sha256').is_file()
    assert rep['allow_tf32_disabled'] is True
    assert len(rep['families']) == 2
    for fe in rep['families'].values():
        assert fe['equivariance_probe']['exact_fp32_zero'] is True
        assert 'metrics_equal_weight' in fe
