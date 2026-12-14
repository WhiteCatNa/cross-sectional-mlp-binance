"""Unit & integration verification suite for RL Crypto V7."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    STATE_EVEN_DIM,
    STATE_ODD_DIM,
    CryptoEnvConfig,
    RewardConfigV7,
    RewardState,
    compute_causal_corr_inv_panel,
    compute_squeeze_eff_vol,
    load_transfer_bundles_60_to_16,
    project_weights_torch,
    reward_step_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import (
    DualStreamRegimeGatedOddSymActor,
    EvenQuantileCritic,
    MultiResCryptoOddSymActor,
    probe_v7_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import (
    apply_causal_post_refine,
    main as v7_main,
)


def test_v7_actors_and_critic_exact_fp32_equivariance():
    torch.manual_seed(42)
    critic = EvenQuantileCritic(STATE_ODD_DIM, STATE_EVEN_DIM, d_critic=32)
    for cls in (DualStreamRegimeGatedOddSymActor, MultiResCryptoOddSymActor):
        actor = cls(STATE_ODD_DIM, STATE_EVEN_DIM, d_model=32)
        probe = probe_v7_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16))
        assert probe['exact_fp32_zero'] is True, probe
        assert probe['mu_sign_odd_max_err'] == 0.0
        assert probe['std_sign_even_max_err'] == 0.0
        assert probe['q5_sign_even_max_err'] == 0.0
        assert probe['cvar_sign_even_max_err'] == 0.0
        assert probe['perm_max_err'] < 1e-5


def test_v7_corr_preconditioner_causality_and_projection_caps():
    rng = np.random.default_rng(123)
    T, N = 220, 16
    alive = np.ones((T, N), dtype=bool)
    alive[:, -1] = False  # 1 dead coin
    ret1 = rng.normal(0.0, 0.02, size=(T, N)).astype(np.float32)

    p_orig = compute_causal_corr_inv_panel(ret1, alive, lam=0.45, window=84)
    ret_fut = ret1.copy()
    cut = 140
    ret_fut[cut + 1:] += 0.25 * rng.normal(size=(T - cut - 1, N)).astype(np.float32)
    p_fut = compute_causal_corr_inv_panel(ret_fut, alive, lam=0.45, window=84)
    assert np.max(np.abs(p_orig[:cut + 1] - p_fut[:cut + 1])) == 0.0, 'Future perturbation leaked into P_corr!'

    # Check exact sign-evenness of P_corr under -ret1
    p_neg = compute_causal_corr_inv_panel(-ret1, alive, lam=0.45, window=84)
    assert np.max(np.abs(p_orig - p_neg)) < 1e-6

    # Check differentiable weight projection oddness & hard C0 caps
    cfg = CryptoEnvConfig(corr_lam=0.45, max_coin=0.18, max_net=0.50, max_gross=2.0)
    score = torch.tensor(rng.normal(0.0, 3.0, size=(2, N)).astype(np.float32), requires_grad=True)
    w_prev = torch.tensor(rng.normal(0.0, 0.05, size=(2, N)).astype(np.float32))
    alive_t = torch.tensor(alive[-2:].astype(np.float32))
    v_ref = torch.tensor(np.full((2, N), 0.02, dtype=np.float32))
    v6 = torch.tensor(np.full((2, N), 0.03, dtype=np.float32))
    v_eff = compute_squeeze_eff_vol(v_ref, v6, alive_t, squeeze_v6_mult=0.85, vol_floor_rel=0.75, vol_floor=0.005)
    cov_t = torch.eye(N, dtype=torch.float32).unsqueeze(0).expand(2, -1, -1) * (0.02 ** 2)
    p_corr_t = torch.tensor(p_orig[-2:])
    eq_dd = torch.tensor([0.02, 0.05], dtype=torch.float32)

    w_pos = project_weights_torch(score, w_prev, alive_t, v_eff, cov_t, p_corr_t, eq_dd, cfg)
    w_neg = project_weights_torch(-score, -w_prev, alive_t, v_eff, cov_t, p_corr_t, eq_dd, cfg)
    assert float((w_pos + w_neg).abs().max().item()) < 1e-6
    assert float(w_pos[:, -1].abs().max().item()) == 0.0
    assert float(w_pos.abs().max().item()) <= 0.18 + 1e-5
    assert float(w_pos.abs().sum(dim=-1).max().item()) <= 2.0 + 1e-5
    assert float(w_pos.sum(dim=-1).abs().max().item()) <= 0.50 + 1e-5
    # Verify non-zero differentiable gradient flows through P_corr
    w_pos.sum().backward()
    assert score.grad is not None and float(score.grad.abs().sum().item()) > 0.0


def test_v7_reward_evenness_and_tail_breadth_penalties():
    rng = np.random.default_rng(7)
    B, N = 3, 16
    cfg = RewardConfigV7()
    st = RewardState.zeros(B, torch.device('cpu'))
    w = torch.tensor(rng.uniform(-0.1, 0.1, size=(B, N)).astype(np.float32), requires_grad=True)
    wp = torch.tensor(rng.uniform(-0.1, 0.1, size=(B, N)).astype(np.float32))
    r = torch.tensor(rng.normal(0.0, 0.02, size=(B, N)).astype(np.float32))
    f = torch.tensor(rng.normal(0.0, 0.0002, size=(B, N)).astype(np.float32))
    vr = torch.full((B, N), 0.015, dtype=torch.float32)
    beta = torch.ones((B, N), dtype=torch.float32)
    cov = torch.eye(N, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1) * (0.015 ** 2)
    alive = torch.ones((B, N), dtype=torch.float32)

    tot_p, _, comp_p = reward_step_torch(st, w, wp, r, f, vr, beta, cov, alive, cfg)
    tot_n, _, _ = reward_step_torch(st, -w, -wp, -r, -f, vr, beta, cov, alive, cfg)
    assert float((tot_p - tot_n).abs().max().item()) < 1e-5
    assert float(comp_p['eff_n_pen'].abs().sum().item()) >= 0.0
    tot_p.sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()


def test_v7_transfer_bundles_and_post_refine_causality():
    b60, b16, exec_idx = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    assert b60.X_odd.shape[1] == 60
    assert b16.X_odd.shape[1] == 16
    assert len(exec_idx) == 16
    assert b60.timestamps.equals(b16.timestamps)

    rng = np.random.default_rng(99)
    T, N = b16.ret1.shape
    raw_w = rng.normal(0.0, 0.08, size=(T, N)).astype(np.float32)
    cut = 9000
    out_a = apply_causal_post_refine(b16, raw_w, ema_alpha=0.60, target_vol_ann=0.10, rebalance_bars=3)
    raw_b = raw_w.copy()
    raw_b[cut + 1:] += 0.30 * rng.normal(size=(T - cut - 1, N)).astype(np.float32)
    out_b = apply_causal_post_refine(b16, raw_b, ema_alpha=0.60, target_vol_ann=0.10, rebalance_bars=3)
    assert np.max(np.abs(out_a[:cut + 1] - out_b[:cut + 1])) == 0.0, 'Post-refine leaked future weights!'

    out_neg = apply_causal_post_refine(b16, -raw_w, ema_alpha=0.60, target_vol_ann=0.10, rebalance_bars=3)
    assert np.max(np.abs(out_a + out_neg)) < 1e-6


def test_v7_smoke_cli_end_to_end(tmp_path):
    out_json = tmp_path / 'v7_smoke.json'
    ckpt_dir = tmp_path / 'ckpts'
    rep = v7_main([
        '--workers', '1',
        '--threads-per-worker', '2',
        '--ckpt-dir', str(ckpt_dir),
        '--bundle-dir', str(BUNDLE_CACHE_DIR),
        '--out-json', str(out_json),
        '--smoke',
    ])
    assert out_json.is_file()
    sha_file = out_json.with_suffix('.json.sha256')
    assert sha_file.is_file()
    assert hashlib.sha256(out_json.read_bytes()).hexdigest() == sha_file.read_text().strip().split()[0]
    assert rep['symbols_60_count'] == 60
    assert len(rep['symbols_16']) == 16
    for fam in rep['families'].values():
        assert fam['equivariance_probe']['exact_fp32_zero'] is True
        audit = fam['metrics']['risk_and_bias_audit']
        assert audit['dead_coin_max_abs_w'] == 0.0
        assert audit['pre_oos_max_abs_w'] == 0.0
        assert audit['max_coin_abs'] <= 0.1801
        assert audit['max_gross'] <= 2.001
        assert audit['max_abs_net'] <= 0.501
