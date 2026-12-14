"""Unit, parity, causality & smoke tests for RL Crypto V15 60-Agent Grand Breakthrough Engine."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import CryptoEnvConfig, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_FULL_IDX,
    CROWD_V15_IDX,
    EVEN_CARRY_CROWD_V15_IDX,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    CVaRSHACConfigV15,
    RewardConfigV15,
    build_v15_actor,
    build_v15_critic,
    compute_causal_ew_mkt_beta_panel,
    compute_derived_physics_v15_panels,
    probe_v15_equivariance,
    project_weights_v15_torch,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import main as train_v15_main


def test_v15_exact_fp32_equivariance_all_4_modes() -> None:
    for mode_kw in [
        dict(price_mode='full', carry_mode='full', hard_mask_price=False, hard_mask_carry=False, hard_mask_crowd=False),
        dict(price_mode='slow_trend', carry_mode='full', hard_mask_price=False, hard_mask_carry=True, hard_mask_crowd=True),
        dict(price_mode='full', carry_mode='basis_only', hard_mask_price=True, hard_mask_carry=False, hard_mask_crowd=True),
        dict(price_mode='full', carry_mode='full', hard_mask_price=True, hard_mask_carry=True, hard_mask_crowd=False),
    ]:
        cfg = CVaRSHACConfigV15(d_model=32, d_critic=32, **mode_kw)
        actor = build_v15_actor(cfg, device='cpu')
        critic = build_v15_critic(cfg, device='cpu')
        probe = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16))
        assert probe['exact_fp32_zero'], f'Failed FP32 zero equivariance for {mode_kw}: {probe}'
        assert probe['perm_max_err'] < 1e-5


def test_v15_w4_10_derived_laws_exact_causality_and_parity() -> None:
    b = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    d_odd, d_even = compute_derived_physics_v15_panels(b)
    b_neg = copy.copy(b)
    b_neg.X_odd = -b.X_odd
    d_odd_n, d_even_n = compute_derived_physics_v15_panels(b_neg)
    assert float(np.max(np.abs(d_odd + d_odd_n))) == 0.0
    assert float(np.max(np.abs(d_even - d_even_n))) == 0.0
    cut = 6500
    b_cut = copy.copy(b)
    for attr in ('X_odd', 'X_even', 'vol_ref', 'btc_beta', 'alive', 'ret1'):
        setattr(b_cut, attr, getattr(b, attr)[:cut])
    d_odd_c, d_even_c = compute_derived_physics_v15_panels(b_cut)
    assert float(np.max(np.abs(d_odd[:cut] - d_odd_c))) == 0.0
    assert float(np.max(np.abs(d_even[:cut] - d_even_c))) == 0.0

    mb = compute_causal_ew_mkt_beta_panel(b, window=126)
    mb_c = compute_causal_ew_mkt_beta_panel(b_cut, window=126)
    b_rneg = copy.copy(b); b_rneg.ret1 = -b.ret1
    mb_n = compute_causal_ew_mkt_beta_panel(b_rneg, window=126)
    assert float(np.max(np.abs(mb[:cut] - mb_c))) == 0.0
    assert float(np.max(np.abs(mb - mb_n))) == 0.0


def test_v15_post_brake_zero_centering_and_r61_antihack() -> None:
    torch.manual_seed(151)
    B, N = 4, 16
    score = torch.randn(B, N) * 0.6
    w_prev = torch.randn(B, N) * 0.02
    alive = torch.ones(B, N)
    v_eff = torch.rand(B, N) * 0.02 + 0.01
    a = torch.randn(B, N, N) * 0.002
    cov_t = torch.bmm(a, a.transpose(1, 2)) + 1e-4 * torch.eye(N).unsqueeze(0)
    p_corr = torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    mb = torch.rand(B, N) * 0.8 + 0.6
    eq_dd = torch.rand(B) * 0.03
    mom18, mom42 = torch.randn(B, N) * 1.5, torch.randn(B, N) * 1.5
    oi_d42, v_ratio = torch.rand(B, N), torch.rand(B, N) * 2.0 + 0.5
    mm = torch.rand(B) * 0.4 + 0.8
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.30, deadband=0.008, corr_lam=0.35, zero_center=True)

    wp = project_weights_v15_torch(score, w_prev, alive, v_eff, cov_t, p_corr, mb, eq_dd, mom18, mom42, oi_d42, v_ratio, ecfg, m_mkt_t=mm)
    wn = project_weights_v15_torch(-score, -w_prev, alive, v_eff, cov_t, p_corr, mb, eq_dd, -mom18, -mom42, oi_d42, v_ratio, ecfg, m_mkt_t=mm)
    assert float((wp + wn).abs().max().item()) < 1e-6
    assert float(wp.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-6  # W4_12/14 strict zero-center net bound!

    rcfg = RewardConfigV15(funding_reward_mult=0.0)
    ret, fnd = torch.randn(B, N) * 0.02, torch.randn(B, N) * 0.001
    rp, _ = reward_step_v15_torch(RewardStateV13.zeros(B, N, torch.device('cpu')), wp, w_prev, ret, fnd, v_eff, v_eff * v_ratio, mb, cov_t, alive, rcfg, m_mkt_t=mm)
    rn, _ = reward_step_v15_torch(RewardStateV13.zeros(B, N, torch.device('cpu')), -wp, -w_prev, -ret, -fnd, v_eff, v_eff * v_ratio, mb, cov_t, alive, rcfg, m_mkt_t=mm)
    assert float((rp - rn).abs().max().item()) < 1e-6


def test_v15_sealed_pure_price_invariance() -> None:
    cfg = CVaRSHACConfigV15(d_model=32, d_critic=32, hard_mask_carry=True, hard_mask_crowd=True)
    actor = build_v15_actor(cfg, device='cpu').eval()
    g = torch.Generator().manual_seed(15)
    so = torch.randn((4, 16, V15_STATE_ODD_DIM), generator=g)
    se = torch.rand((4, 16, V15_STATE_EVEN_DIM), generator=g) + 0.1
    so_p, se_p = so.clone(), se.clone()
    for ch in list(CARRY_V15_FULL_IDX) + list(CROWD_V15_IDX) + [44]:
        so_p[:, :, ch] = torch.randn((4, 16), generator=g) * 10.0
    for ch in EVEN_CARRY_CROWD_V15_IDX:
        se_p[:, :, ch] = torch.rand((4, 16), generator=g) * 10.0 + 1.0
    with torch.no_grad():
        mu1, _ = actor(so, se)
        mu2, _ = actor(so_p, se_p)
    assert float((mu1 - mu2).abs().max().item()) == 0.0


def test_v15_smoke_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / 'v15_smoke.json'
    ckpt_dir = tmp_path / 'v15_ckpts'
    rep = train_v15_main(['--device', 'cpu', '--smoke', '--ckpt-dir', str(ckpt_dir), '--out-json', str(out_json)])
    assert out_json.is_file() and out_json.with_suffix('.json.sha256').is_file()
    assert rep['allow_tf32_disabled'] is True
    assert len(rep['families']) == 2
    for fe in rep['families'].values():
        assert fe['equivariance_probe']['exact_fp32_zero'] is True
