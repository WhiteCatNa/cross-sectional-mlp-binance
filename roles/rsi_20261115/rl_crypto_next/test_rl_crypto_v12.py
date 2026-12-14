"""Unit & Causality Tests for RL Crypto V12 Multi-Horizon Orthogonal Engine."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import STATE_EVEN_DIM, STATE_ODD_DIM, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.forensics import apply_causal_sharpe_vol_blend
from roles.rsi_20261115.rl_crypto_next.models_v7 import CARRY_ODD_IDX
from roles.rsi_20261115.rl_crypto_next.models_v10_gpu import probe_v10_equivariance
from roles.rsi_20261115.rl_crypto_next.models_v12_gpu import (
    CVaRSHACConfigV12,
    build_v12_actor,
    build_v12_critic,
)
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import main as train_v12_main


def test_v12_equivariance_and_hard_carry_mask() -> None:
    torch.manual_seed(1201)
    for actor_type, hard_mask in [
        ('dual_stream', False),
        ('active_gate_v12', False),
        ('ortho_nocarry_v12', True),
    ]:
        cfg = CVaRSHACConfigV12(actor_type=actor_type, d_model=32, d_critic=32, hard_mask_carry=hard_mask)
        actor = build_v12_actor(cfg, device='cpu')
        critic = build_v12_critic(cfg, device='cpu')
        probe = probe_v10_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16), lambda_cvar=cfg.lambda_cvar)
        assert probe['exact_fp32_zero'] is True, f'Expected exact 0.00e+00 for {actor_type}, got {probe}'
        assert probe['mu_sign_odd_max_err'] == 0.0
        assert probe['q9_sign_even_max_err'] == 0.0
        assert probe['perm_max_err'] < 1e-5

    # Verify ortho_nocarry_v12 output is strictly invariant (0.0 diff) to arbitrary carry feature perturbations
    cfg_nc = CVaRSHACConfigV12(actor_type='ortho_nocarry_v12', d_model=32, d_critic=32, hard_mask_carry=True)
    actor_nc = build_v12_actor(cfg_nc, device='cpu')
    actor_nc.eval()
    s_odd = torch.randn(4, 16, STATE_ODD_DIM)
    s_even = torch.rand(4, 16, STATE_EVEN_DIM) + 0.1
    s_odd_pert = s_odd.clone()
    s_odd_pert[:, :, CARRY_ODD_IDX] += 7.5
    with torch.no_grad():
        mu1, _ = actor_nc(s_odd, s_even)
        mu2, _ = actor_nc(s_odd_pert, s_even)
    assert float((mu1 - mu2).abs().max().item()) == 0.0


def test_causal_sharpe_vol_blend_prefix_invariance() -> None:
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    rng = np.random.default_rng(1202)
    T, N = b16.alive.shape
    w_a = (rng.standard_normal((T, N)) * 0.03).astype(np.float32) * b16.alive
    w_b = (rng.standard_normal((T, N)) * 0.03).astype(np.float32) * b16.alive
    out1 = apply_causal_sharpe_vol_blend(b16, {'a': w_a, 'b': w_b}, vol_window=84, sr_window=540, rebalance_bars=6)

    cut = T - 500
    w_a2, w_b2 = w_a.copy(), w_b.copy()
    w_a2[cut:] = -w_a2[cut:] * 2.5
    w_b2[cut:] = w_b2[cut:] * 0.1
    b16_mut = type(b16)(
        symbols=b16.symbols, timestamps=b16.timestamps,
        X_odd=b16.X_odd, X_even=b16.X_even,
        ret1=b16.ret1.copy(), funding=b16.funding.copy(),
        vol_ref=b16.vol_ref, v6=b16.v6, btc_beta=b16.btc_beta,
        alive=b16.alive, cov_shrunk=b16.cov_shrunk, btc_idx=b16.btc_idx,
        data_sha256=b16.data_sha256,
    )
    b16_mut.ret1[cut:] *= -3.0
    b16_mut.funding[cut:] += 0.01
    out2 = apply_causal_sharpe_vol_blend(b16_mut, {'a': w_a2, 'b': w_b2}, vol_window=84, sr_window=540, rebalance_bars=6)
    max_prefix_diff = float(np.max(np.abs(out1[:cut] - out2[:cut])))
    assert max_prefix_diff == 0.0, f'Lookahead leak detected in causal_sharpe_vol_blend: {max_prefix_diff}'


def test_v12_smoke_runner(tmp_path: Path) -> None:
    out_json = tmp_path / 'v12_smoke.json'
    rep = train_v12_main([
        '--device', 'cpu',
        '--smoke',
        '--ckpt-dir', str(tmp_path / 'ckpts'),
        '--out-json', str(out_json),
    ])
    assert out_json.is_file()
    assert out_json.with_suffix('.json.sha256').is_file()
    assert len(rep['families']) == 2
    for fn, fe in rep['families'].items():
        assert fe['equivariance_probe']['exact_fp32_zero'] is True
