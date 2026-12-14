"""Unit verification suite for RL Crypto V8 (TemporalConv, Hybrid Traj-Sharpe, Causal Risk-Parity)."""
from __future__ import annotations

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    MARKET_ODD_DIM,
    STATE_EVEN_DIM,
    STATE_ODD_DIM,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import apply_causal_risk_parity_blend
from roles.rsi_20261115.rl_crypto_next.models_v7 import EvenQuantileCritic
from roles.rsi_20261115.rl_crypto_next.models_v8 import (
    TemporalConvDualStreamOddSymActor,
    build_causal_temporal_odd_window,
    probe_v8_equivariance,
)


def test_v8_temporal_actor_exact_fp32_equivariance_and_temporal_causality():
    torch.manual_seed(28)
    actor = TemporalConvDualStreamOddSymActor(STATE_ODD_DIM, STATE_EVEN_DIM, d_model=32, hist_len=6)
    critic = EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=32)
    probe = probe_v8_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16))
    assert probe['exact_fp32_zero'] is True, probe
    assert probe['mu_sign_odd_max_err'] == 0.0
    assert probe['std_sign_even_max_err'] == 0.0
    assert probe['perm_max_err'] < 1e-5

    # Temporal window strictly causal under future perturbation
    rng = np.random.default_rng(11)
    T, N = 50, 16
    x_a = torch.tensor(rng.normal(0.0, 1.0, size=(T, N, MARKET_ODD_DIM)).astype(np.float32))
    x_b = x_a.clone()
    cut = 25
    x_b[cut + 1:] += 5.0
    t_obs = torch.tensor([10, 20, cut], dtype=torch.long)
    h_a = build_causal_temporal_odd_window(x_a, t_obs, hist_len=6)
    h_b = build_causal_temporal_odd_window(x_b, t_obs, hist_len=6)
    assert float((h_a - h_b).abs().max().item()) == 0.0


def test_v8_traj_sharpe_gradient_and_causal_risk_parity_blend():
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    T, N = b16.ret1.shape
    rng = np.random.default_rng(31)
    w_a = rng.normal(0.0, 0.06, size=(T, N)).astype(np.float32)
    w_b = rng.normal(0.0, 0.12, size=(T, N)).astype(np.float32)

    cut = 8500
    blend_1 = apply_causal_risk_parity_blend(b16, {'a': w_a, 'b': w_b}, vol_window=84, ema_alpha=0.65)
    w_a_fut, w_b_fut = w_a.copy(), w_b.copy()
    w_a_fut[cut + 1:] += 0.3
    w_b_fut[cut + 1:] -= 0.3
    blend_2 = apply_causal_risk_parity_blend(b16, {'a': w_a_fut, 'b': w_b_fut}, vol_window=84, ema_alpha=0.65)
    assert np.max(np.abs(blend_1[:cut + 1] - blend_2[:cut + 1])) == 0.0, 'Risk-parity blend leaked future!'

    # Exact equivariance under simultaneous market sign-flip (-w, -ret1, -funding)
    import copy
    b16_neg = copy.copy(b16)
    b16_neg.ret1 = -b16.ret1
    b16_neg.funding = -b16.funding
    blend_neg = apply_causal_risk_parity_blend(b16_neg, {'a': -w_a, 'b': -w_b}, vol_window=84, ema_alpha=0.65)
    assert np.max(np.abs(blend_1 + blend_neg)) < 1e-6
    assert float(np.max(np.abs(blend_1))) <= 0.18 + 1e-5
    assert float(np.max(np.sum(np.abs(blend_1), axis=1))) <= 2.0 + 1e-5
    assert float(np.max(np.abs(np.sum(blend_1, axis=1)))) <= 0.50 + 1e-5

    # Verify V8 Trainer runs with TemporalConv + Hybrid Trajectory-Sharpe gradient flow
    from roles.rsi_20261115 import REFITS
    from roles.rsi_20261115.rl_crypto_next.core_env import CryptoEnvConfig, RewardConfigV7, compute_crypto_fold_splits
    from roles.rsi_20261115.rl_crypto_next.models_v8 import CVaRSHACConfigV8, train_cvar_shac_v8_fold_seed
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    cfg = CVaRSHACConfigV8(d_model=32, d_critic=32, num_envs=4, horizon=4, total_iters=2, critic_epochs=1, critic_batch_size=8, lambda_traj_sharpe=0.35)
    actor, critic, flog = train_cvar_shac_v8_fold_seed(
        b16, b16, splits[0], CryptoEnvConfig(), RewardConfigV7(), cfg, seed=77, device='cpu'
    )
    assert np.isfinite(flog['actor_loss']) and np.isfinite(flog['critic_loss'])
    assert probe_v8_equivariance(actor, critic, n_coins_list=(16,))['exact_fp32_zero'] is True


def test_v8_smoke_cli_end_to_end(tmp_path):
    import hashlib
    from roles.rsi_20261115.rl_crypto_next.train_v8 import main as v8_main
    out_json = tmp_path / 'v8_smoke.json'
    rep = v8_main([
        '--workers', '1',
        '--threads-per-worker', '2',
        '--ckpt-dir', str(tmp_path / 'ckpts_v8'),
        '--v7-ckpt-dir', str(tmp_path / 'empty_v7'),
        '--bundle-dir', str(BUNDLE_CACHE_DIR),
        '--out-json', str(out_json),
        '--smoke',
    ])
    assert out_json.is_file()
    sha_f = out_json.with_suffix('.json.sha256')
    assert hashlib.sha256(out_json.read_bytes()).hexdigest() == sha_f.read_text().strip().split()[0]
    for fam in rep['families'].values():
        assert fam['equivariance_probe']['exact_fp32_zero'] is True
        audit = fam['metrics']['risk_and_bias_audit']
        assert audit['dead_coin_max_abs_w'] == 0.0
        assert audit['pre_oos_max_abs_w'] == 0.0
        assert audit['max_coin_abs'] <= 0.1801
        assert audit['max_gross'] <= 2.001
        assert audit['max_abs_net'] <= 0.501
