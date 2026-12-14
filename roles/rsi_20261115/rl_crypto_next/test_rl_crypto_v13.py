"""Unit & invariance tests for RL Crypto V13 40-Agent Synthesized Engine."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoEnvConfig,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_invcorr_dd_blend,
    apply_causal_squeeze_brake_and_share_cap,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    CARRY_V13_FULL_IDX,
    CROWD_V13_IDX,
    V13_STATE_EVEN_DIM,
    V13_STATE_ODD_DIM,
    CVaRSHACConfigV13,
    RewardConfigV13,
    RewardStateV13,
    build_v13_actor,
    build_v13_critic,
    compute_derived_physics_panels,
    probe_v13_equivariance,
    project_weights_v13_torch,
    reward_step_v13_torch,
)
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import main as train_v13_main


def test_v13_exact_fp32_equivariance_all_modes() -> None:
    for mode_kw in [
        dict(carry_mode='full', hard_mask_carry=False, hard_mask_crowd=False),
        dict(carry_mode='basis_fast', hard_mask_carry=False, hard_mask_crowd=False),
        dict(carry_mode='full', hard_mask_carry=True, hard_mask_crowd=True),
    ]:
        cfg = CVaRSHACConfigV13(d_model=32, d_critic=32, **mode_kw)
        actor = build_v13_actor(cfg, device='cpu')
        critic = build_v13_critic(cfg, device='cpu')
        probe = probe_v13_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16))
        assert probe['exact_fp32_zero'], f'Failed FP32 zero equivariance for {mode_kw}: {probe}'
        assert probe['perm_max_err'] < 1e-5


def test_v13_derived_physics_exact_causality_and_parity() -> None:
    b = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    d_odd, d_even = compute_derived_physics_panels(b)
    b_neg = copy.copy(b)
    b_neg.X_odd = -b.X_odd
    d_odd_n, d_even_n = compute_derived_physics_panels(b_neg)
    assert float(np.max(np.abs(d_odd + d_odd_n))) == 0.0
    assert float(np.max(np.abs(d_even - d_even_n))) == 0.0
    cut = 6500
    b_cut = copy.copy(b)
    for attr in ('X_odd', 'X_even', 'vol_ref', 'btc_beta', 'alive'):
        setattr(b_cut, attr, getattr(b, attr)[:cut])
    d_odd_c, d_even_c = compute_derived_physics_panels(b_cut)
    assert float(np.max(np.abs(d_odd[:cut] - d_odd_c))) == 0.0
    assert float(np.max(np.abs(d_even[:cut] - d_even_c))) == 0.0


def test_v13_pure_price_idio_carry_and_crowd_invariance() -> None:
    cfg = CVaRSHACConfigV13(d_model=32, d_critic=32, hard_mask_carry=True, hard_mask_crowd=True)
    actor = build_v13_actor(cfg, device='cpu').eval()
    g = torch.Generator().manual_seed(13)
    so = torch.randn((4, 16, V13_STATE_ODD_DIM), generator=g)
    se = torch.rand((4, 16, V13_STATE_EVEN_DIM), generator=g) + 0.1
    so_pert = so.clone()
    for ch in list(CARRY_V13_FULL_IDX) + list(CROWD_V13_IDX):
        so_pert[:, :, ch] = torch.randn((4, 16), generator=g) * 5.0
    with torch.no_grad():
        mu1, sd1 = actor(so, se)
        mu2, sd2 = actor(so_pert, se)
    assert float((mu1 - mu2).abs().max().item()) == 0.0
    assert float((sd1 - sd2).abs().max().item()) == 0.0


def test_v13_projection_and_reward_sign_equivariance() -> None:
    torch.manual_seed(77)
    B, N = 4, 16
    score = torch.randn(B, N) * 0.5
    w_prev = torch.randn(B, N) * 0.02
    alive = torch.ones(B, N)
    v_eff = torch.rand(B, N) * 0.02 + 0.01
    a = torch.randn(B, N, N) * 0.002
    cov_t = torch.bmm(a, a.transpose(1, 2)) + 1e-4 * torch.eye(N).unsqueeze(0)
    p_corr = torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    beta = torch.rand(B, N) * 0.8 + 0.6
    eq_dd = torch.rand(B) * 0.03
    mom18 = torch.randn(B, N)
    mom42 = torch.randn(B, N)
    oi_d42 = torch.rand(B, N)
    v_ratio = torch.rand(B, N) * 1.8 + 0.5
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.35, deadband=0.006, corr_lam=0.35)

    wp = project_weights_v13_torch(score, w_prev, alive, v_eff, cov_t, p_corr, beta, eq_dd, mom18, mom42, oi_d42, v_ratio, ecfg)
    wn = project_weights_v13_torch(-score, -w_prev, alive, v_eff, cov_t, p_corr, beta, eq_dd, -mom18, -mom42, oi_d42, v_ratio, ecfg)
    assert float((wp + wn).abs().max().item()) < 1e-6
    assert float(wp.abs().max().item()) <= ecfg.max_coin + 1e-6
    assert float(wp.abs().sum(dim=-1).max().item()) <= ecfg.max_gross + 1e-6
    assert float(wp.sum(dim=-1).abs().max().item()) <= ecfg.max_net + 1e-6

    rcfg = RewardConfigV13()
    ret = torch.randn(B, N) * 0.02
    fnd = torch.randn(B, N) * 0.0005
    v6 = v_eff * v_ratio
    rp, _ = reward_step_v13_torch(RewardStateV13.zeros(B, N, torch.device('cpu')), wp, w_prev, ret, fnd, v_eff, v6, beta, cov_t, alive, rcfg)
    rn, _ = reward_step_v13_torch(RewardStateV13.zeros(B, N, torch.device('cpu')), -wp, -w_prev, -ret, -fnd, v_eff, v6, beta, cov_t, alive, rcfg)
    assert float((rp - rn).abs().max().item()) < 1e-6


def test_v13_causal_invcorr_dd_and_squeezebrake_invariance() -> None:
    b = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    T, N = b.X_odd.shape[0], b.X_odd.shape[1]
    rng = np.random.default_rng(1300)
    fams = {f'F{i}': (rng.standard_normal((T, N)) * 0.02).astype(np.float32) for i in range(3)}
    w_full = apply_causal_invcorr_dd_blend(
        b, fams, vol_window=84, corr_window=168, dd_k=50.0,
        rebalance_bars=6, ema_alpha=0.55, deadband=0.005, apply_squeeze_brake=True, rel_share_cap=0.125,
    )
    cut = 6500
    b_cut = copy.copy(b)
    for attr in ('ret1', 'funding', 'vol_ref', 'v6', 'alive', 'X_odd', 'X_even'):
        setattr(b_cut, attr, getattr(b, attr)[:cut])
    w_cut = apply_causal_invcorr_dd_blend(
        b_cut, {k: v[:cut] for k, v in fams.items()}, vol_window=84, corr_window=168, dd_k=50.0,
        rebalance_bars=6, ema_alpha=0.55, deadband=0.005, apply_squeeze_brake=True, rel_share_cap=0.125,
    )
    assert float(np.max(np.abs(w_full[:cut] - w_cut))) == 0.0

    b_neg = copy.copy(b)
    b_neg.X_odd = -b.X_odd
    wp = apply_causal_squeeze_brake_and_share_cap(b, w_full)
    wn = apply_causal_squeeze_brake_and_share_cap(b_neg, -w_full)
    assert float(np.max(np.abs(wp + wn))) == 0.0


def test_v13_smoke_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / 'v13_smoke.json'
    ckpt_dir = tmp_path / 'v13_ckpts'
    rep = train_v13_main([
        '--device', 'cpu',
        '--smoke',
        '--ckpt-dir', str(ckpt_dir),
        '--out-json', str(out_json),
    ])
    assert out_json.is_file()
    assert out_json.with_suffix('.json.sha256').is_file()
    assert len(rep['families']) == 2
    for fe in rep['families'].values():
        assert fe['equivariance_probe']['exact_fp32_zero'] is True
