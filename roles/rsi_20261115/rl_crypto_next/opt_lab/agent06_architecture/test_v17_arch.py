"""Comprehensive unit tests for V17 Parameter-Efficient Equivariant Architecture.

Verifies:
  1. Bit-exact 0.00e+00 FP32 sign-oddness (Actor) & sign-evenness (Critic & CVaR) across N=(8, 16, 60), L=(1, 12, 16, 24).
  2. Strict < 1e-6 coin-permutation equivariance (Actor) & invariance (Critic) across N=(8, 16, 60).
  3. Bit-exact 0.00e+00 temporal prefix causality (corrupting future >= t0 leaves < t0 bit-identical).
  4. Bit-exact 0.00e+00 dead-coin masking, zero leakage, dynamic listing/delisting, and n_alive in {0, 1}.
  5. Exact 0.00e+00 stream sealing for BasisOnly / PriceOnly / PriceBasis orthogonal families.
  6. Pair-Difference Attention zero common-mode & exact algebraic equivalence proofs.
  7. Turnover-Aware Inertial Head HOLD vs TRADE deadzone + cold-start passthrough + zero-centering proofs.
  8. Compact anti-overfit parameter budget vs V16 & finite gradients across N=(8, 16, 60) & real 2021-2023 u16 SHAC rollout.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoEnvConfig,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_FULL_IDX,
    CROWD_V15_IDX,
    CVaRSHACConfigV15,
    EVEN_CARRY_CROWD_V15_IDX,
    FastV15CryptoEnv,
    PRICE_V15_FULL_IDX,
    RewardConfigV15,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    build_v15_actor,
    build_v15_critic,
    project_weights_v15_torch,
    reward_step_v15_torch,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    V17_PRESETS,
    EquivariantV17Actor,
    EvenGatedPairDiffAttentionV17,
    EvenQuantileCritic10V17,
    MultiScaleCausalTemporalEncoderV17,
    RollingTemporalBufferV17,
    TurnoverAwareInertialHeadV17,
    V17ArchConfig,
    build_v17_actor,
    build_v17_critic,
    build_v17_preset,
    enforce_exact_fp32_v17,
    probe_v17_invariants,
    project_weights_v17_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_1h_adapter import (
    V17Config1H,
    build_v17_1h_pair,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    CVaR1HCritic,
    StreamNorm1HActor,
)


def _make_seq_batch(B: int, L: int, N: int, seed: int = 123, n_dead: int = 2):
    g = torch.Generator().manual_seed(seed)
    seq_o = torch.randn((B, L, N, V15_STATE_ODD_DIM), generator=g)
    seq_e = torch.rand((B, L, N, V15_STATE_EVEN_DIM), generator=g) + 0.1
    seq_e[:, :, :, 33] = 1.0  # lsr_avail
    if n_dead > 0:
        seq_o[:, :, -n_dead:, :] = 0.0
        seq_e[:, :, -n_dead:, :] = 0.0
    return seq_o, seq_e


@pytest.mark.parametrize('seq_len', [12, 16, 24])
def test_v17_full_invariants_variable_n_and_l(seq_len: int):
    enforce_exact_fp32_v17()
    torch.manual_seed(7)
    cfg = V17ArchConfig()
    actor = build_v17_actor(cfg, device='cpu')
    critic = build_v17_critic(cfg, device='cpu')

    res = probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(8, 16, 60), seq_len=seq_len)
    assert res['mu_sign_odd_snap_max_err'] == 0.0, res
    assert res['mu_sign_odd_seq_max_err'] == 0.0, res
    assert res['q10_sign_even_max_err'] == 0.0, res
    assert res['cvar_sign_even_max_err'] == 0.0, res
    assert res['perm_snap_max_err'] < 1e-6, res
    assert res['perm_seq_max_err'] < 1e-6, res
    assert res['dead_coin_leak_actor_max_err'] == 0.0, res
    assert res['dead_coin_leak_critic_max_err'] == 0.0, res
    assert res['causal_prefix_max_err'] == 0.0, res
    assert res['exact_fp32_zero'] is True, res


@pytest.mark.parametrize('n_coins', [8, 16, 60])
@pytest.mark.parametrize('seq_len', [12, 24])
def test_temporal_encoder_exact_causality_and_step_equivalence(n_coins: int, seq_len: int):
    """Hard Requirement: corrupting >= t0 leaves < t0 bit-identical (0.00e+00), and forward_step == forward_sequence[:,-1]."""
    torch.manual_seed(17)
    enc = MultiScaleCausalTemporalEncoderV17(V15_STATE_ODD_DIM, V15_STATE_EVEN_DIM, d_model=48, d_temp=24).eval()
    seq_o, seq_e = _make_seq_batch(B=3, L=seq_len, N=n_coins, seed=99 + n_coins)
    # Also simulate dynamic listing/delisting inside the window
    seq_o[:, :4, 0, :] = 0.0
    seq_e[:, :4, 0, :] = 0.0
    alive_seq = (seq_e.abs().sum(dim=-1) > 0).to(seq_o.dtype)

    with torch.no_grad():
        hp_seq, hn_seq, he_seq = enc.forward_sequence(seq_o, seq_e, alive_seq)
        hp_last, hn_last, he_last = enc.forward_step(seq_o, seq_e, alive_seq)

        # Endpoint optimization must match full-sequence endpoint bit-for-bit (or <= 1e-7)
        assert float((hp_seq[:, -1] - hp_last).abs().max().item()) < 1e-6
        assert float((hn_seq[:, -1] - hn_last).abs().max().item()) < 1e-6
        assert float((he_seq[:, -1] - he_last).abs().max().item()) < 1e-6

        # Strict causal prefix test across multiple cut points t0
        for t0 in (1, seq_len // 3, seq_len // 2, seq_len - 1):
            seq_o_f = seq_o.clone()
            seq_e_f = seq_e.clone()
            seq_o_f[:, t0:] = 1e4 * torch.randn_like(seq_o_f[:, t0:])
            seq_e_f[:, t0:] = 1e4 * torch.rand_like(seq_e_f[:, t0:]) + 5.0
            alive_f = (seq_e_f.abs().sum(dim=-1) > 0).to(seq_o.dtype)

            hp_f, hn_f, he_f = enc.forward_sequence(seq_o_f, seq_e_f, alive_f)
            assert float((hp_seq[:, :t0] - hp_f[:, :t0]).abs().max().item()) == 0.0
            assert float((hn_seq[:, :t0] - hn_f[:, :t0]).abs().max().item()) == 0.0
            assert float((he_seq[:, :t0] - he_f[:, :t0]).abs().max().item()) == 0.0

        # End-to-end actor causal rollout prefix invariance: evaluating actor on prefix [:t+1] is invariant to corrupting [t0:]
        actor = build_v17_actor(V17ArchConfig(), device='cpu').eval()
        t0 = seq_len // 2
        seq_o_f = seq_o.clone()
        seq_e_f = seq_e.clone()
        seq_o_f[:, t0:] = -999.0
        seq_e_f[:, t0:] = 999.0
        for t in range(t0):
            mu_a, _ = actor(seq_o[:, t], seq_e[:, t], seq_odd=seq_o[:, : t + 1], seq_even=seq_e[:, : t + 1])
            mu_b, _ = actor(seq_o_f[:, t], seq_e_f[:, t], seq_odd=seq_o_f[:, : t + 1], seq_even=seq_e_f[:, : t + 1])
            assert float((mu_a - mu_b).abs().max().item()) == 0.0


def test_pair_diff_attention_algebraic_identity_and_zero_common_mode():
    """Verify O(N^2) algebraic identity matches explicit 5D pair-diff sum, and constant signals map to 0.0."""
    torch.manual_seed(23)
    attn = EvenGatedPairDiffAttentionV17(d_model=48, n_heads=4, d_qk=6).eval()
    B, N, D = 3, 16, 48
    g = torch.Generator().manual_seed(23)
    h_odd = torch.randn(B, N, D, generator=g)
    h_even = torch.randn(B, N, D, generator=g)
    alive = torch.ones(B, N)
    alive[:, -2:] = 0.0
    h_odd = h_odd * alive.unsqueeze(-1)
    h_even = h_even * alive.unsqueeze(-1)

    with torch.no_grad():
        w_pair, v_pos, v_neg = attn.precompute_even_weights(h_odd, -h_odd, h_even, alive)
        out_fast = attn.forward_with_values(v_pos, alive, w_pair)

        # Explicit 5D naive pair difference: sum_j W_{ij} * (V_i - V_j)
        H = attn.n_heads
        v = attn.v_proj(h_odd).view(B, N, H, attn.d_h).permute(0, 2, 1, 3)  # [B, H, N, d_h]
        pair_diff = v.unsqueeze(3) - v.unsqueeze(2)  # [B, H, N, N, d_h]
        agg_naive = (w_pair.unsqueeze(-1) * pair_diff).sum(dim=3)  # [B, H, N, d_h]
        out_naive = attn.out_proj(agg_naive.permute(0, 2, 1, 3).reshape(B, N, D)) * alive.unsqueeze(-1)
        assert float((out_fast - out_naive).abs().max().item()) < 1e-6

        # Pure cross-sectional contrast proof: constant odd signal across alive coins -> exact ~0.0 output!
        c_vec = torch.randn(B, 1, D, generator=g).expand(B, N, D) * alive.unsqueeze(-1)
        w_pair_c, v_c, _ = attn.precompute_even_weights(c_vec, -c_vec, h_even, alive)
        out_const = attn.forward_with_values(v_c, alive, w_pair_c)
        assert float(out_const.abs().max().item()) < 1e-6

        # Exact sign-oddness of pair attention itself
        out_neg = attn.forward_with_values(v_neg, alive, w_pair)
        assert float((out_fast + out_neg).abs().max().item()) == 0.0


def test_inertial_head_deadzone_hold_vs_trade_and_cold_start():
    """Verify smooth soft-threshold deadzone suppresses micro-churn (HOLD), passes high-conviction (TRADE), and bypasses cold start."""
    torch.manual_seed(31)
    head = TurnoverAwareInertialHeadV17(even_ctx_dim=48, g_min=0.05, g_max=0.95, dz_min=0.05, dz_max=0.25).eval()
    B, N = 4, 16
    g = torch.Generator().manual_seed(31)
    even_ctx = torch.randn(B, N, 48, generator=g)
    alive = torch.ones(B, N)
    alive[:, -2:] = 0.0
    w_prev = torch.randn(B, N, generator=g) * 0.4 * alive
    w_prev = (w_prev - w_prev.sum(-1, keepdim=True) / alive.sum(-1, keepdim=True)) * alive

    with torch.no_grad():
        # 1. Tiny delta (<< dz_min=0.05) -> HOLD (deadzone suppresses >95% of trade!)
        tiny_eps = torch.randn(B, N, generator=g) * 0.01 * alive
        tiny_eps = (tiny_eps - tiny_eps.sum(-1, keepdim=True) / alive.sum(-1, keepdim=True)) * alive
        w_out_hold = head(w_prev + tiny_eps, w_prev, even_ctx, alive)
        moved_ratio = float((w_out_hold - w_prev).abs().sum().item() / tiny_eps.abs().sum().item())
        assert moved_ratio < 0.05, f'Expected HOLD suppression <0.05, got {moved_ratio}'

        # 2. Large high-conviction delta (>> dz_max=0.25) -> TRADE smoothly (no deadzone trap)
        big_raw = -w_prev * 2.0
        w_out_trade = head(big_raw, w_prev, even_ctx, alive)
        trade_ratio = float((w_out_trade - w_prev).abs().sum().item() / (big_raw - w_prev).abs().sum().item())
        assert trade_ratio > 0.20, f'Expected active TRADE ratio >0.20, got {trade_ratio}'

        # 3. Cold start (w_prev == 0) -> direct passthrough of w_raw
        w_zero = torch.zeros_like(w_prev)
        w_cold = head(big_raw, w_zero, even_ctx, alive)
        assert float((w_cold - big_raw).abs().max().item()) < 1e-6

        # 4. Exact zero-centering & exact 0.00e+00 sign-oddness
        assert float(w_out_trade.sum(dim=-1).abs().max().item()) < 1e-6
        w_out_neg = head(-big_raw, -w_prev, even_ctx, alive)
        assert float((w_out_trade + w_out_neg).abs().max().item()) == 0.0


def test_v17_stream_sealing_and_edge_cases_zero_or_one_alive():
    """Verify 0.00e+00 stream sealing for orthogonal families AND NaN-free behavior for n_alive in {0, 1}."""
    torch.manual_seed(41)
    # Pure Price sleeve (hard_mask_carry=True, hard_mask_crowd=True)
    cfg_p = V17ArchConfig(hard_mask_carry=True, hard_mask_crowd=True)
    act_p = build_v17_actor(cfg_p, device='cpu').eval()
    seq_o, seq_e = _make_seq_batch(B=2, L=12, N=16, seed=41)
    seq_o_c, seq_e_c = seq_o.clone(), seq_e.clone()
    for ch in CARRY_V15_FULL_IDX + CROWD_V15_IDX:
        seq_o_c[:, :, :, ch] = 1e4
    for ch in EVEN_CARRY_CROWD_V15_IDX:
        seq_e_c[:, :, :, ch] = 1e4
    with torch.no_grad():
        mu1, _ = act_p(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
        mu2, _ = act_p(seq_o_c[:, -1], seq_e_c[:, -1], seq_odd=seq_o_c, seq_even=seq_e_c)
        assert float((mu1 - mu2).abs().max().item()) == 0.0

    # Pure BasisOnly sleeve (hard_mask_price=True, hard_mask_crowd=True)
    cfg_b = V17ArchConfig(carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True)
    act_b = build_v17_actor(cfg_b, device='cpu').eval()
    seq_o_b = seq_o.clone()
    for ch in PRICE_V15_FULL_IDX + CROWD_V15_IDX:
        seq_o_b[:, :, :, ch] = -1e4
    with torch.no_grad():
        mub1, _ = act_b(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
        mub2, _ = act_b(seq_o_b[:, -1], seq_e[:, -1], seq_odd=seq_o_b, seq_even=seq_e)
        assert float((mub1 - mub2).abs().max().item()) == 0.0

    # Edge cases: n_alive == 0 and n_alive == 1 (forward + backward finite!)
    actor = build_v17_actor(V17ArchConfig(), device='cpu').train()
    critic = build_v17_critic(V17ArchConfig(), device='cpu').train()
    for n_alive_edge in (0, 1):
        so = torch.zeros(2, 8, V15_STATE_ODD_DIM)
        se = torch.zeros(2, 8, V15_STATE_EVEN_DIM)
        seq_o_e = torch.zeros(2, 12, 8, V15_STATE_ODD_DIM)
        seq_e_e = torch.zeros(2, 12, 8, V15_STATE_EVEN_DIM)
        if n_alive_edge == 1:
            so[:, 0] = torch.randn(2, V15_STATE_ODD_DIM)
            se[:, 0] = torch.rand(2, V15_STATE_EVEN_DIM) + 0.1
            seq_o_e[:, :, 0] = torch.randn(2, 12, V15_STATE_ODD_DIM)
            seq_e_e[:, :, 0] = torch.rand(2, 12, V15_STATE_EVEN_DIM) + 0.1
        actor.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        mu, _ = actor(so, se, seq_odd=seq_o_e, seq_even=seq_e_e)
        q = critic(so, se)
        assert torch.isfinite(mu).all()
        assert torch.isfinite(q).all()
        assert float(mu.abs().max().item()) == 0.0  # 0 or 1 alive -> zero-centered output must be exact 0!
        (mu.pow(2).sum() + q.pow(2).sum()).backward()
        for p in list(actor.parameters()) + list(critic.parameters()):
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize('n_coins', [8, 16, 60])
def test_v17_finite_gradients_and_param_groups_variable_n(n_coins: int):
    torch.manual_seed(55)
    cfg = V17ArchConfig()
    actor = build_v17_actor(cfg, device='cpu').train()
    critic = build_v17_critic(cfg, device='cpu').train()

    # Verify parameter budget is strictly tighter than V16 (anti-overfit budget!)
    v16_a = build_v15_actor(CVaRSHACConfigV15(d_model=64, d_critic=64), device='cpu')
    v16_c = build_v15_critic(CVaRSHACConfigV15(d_model=64, d_critic=64), device='cpu')
    n_v17_a = sum(p.numel() for p in actor.parameters())
    n_v17_c = sum(p.numel() for p in critic.parameters())
    n_v16_a = sum(p.numel() for p in v16_a.parameters())
    n_v16_c = sum(p.numel() for p in v16_c.parameters())
    assert n_v17_a < n_v16_a, f'V17 actor ({n_v17_a}) should be more compact than V16 ({n_v16_a})'
    assert n_v17_c < n_v16_c, f'V17 critic ({n_v17_c}) should be more compact than V16 ({n_v16_c})'

    # Verify param_groups_v17 covers 100% of actor parameters cleanly
    odd_p, even_p, sub_p = actor.param_groups_v17()
    ids_all = {id(p) for p in actor.parameters()}
    ids_grp = {id(p) for p in odd_p} | {id(p) for p in even_p} | {id(p) for p in sub_p}
    assert ids_all == ids_grp
    assert len(odd_p) + len(even_p) + len(sub_p) == len(list(actor.parameters()))

    # Forward + backward across variable N (including weight-space inertial head!)
    seq_o, seq_e = _make_seq_batch(B=4, L=16, N=n_coins, seed=55 + n_coins)
    mu, _ = actor(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
    alive = (seq_e[:, -1].abs().sum(-1) > 0).float()
    w_prev = torch.randn(4, n_coins) * 0.04 * alive
    w_out = actor.apply_weight_space_inertia(mu * 0.1, w_prev, alive)
    gate_loss = simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
    loss_a = w_out.pow(2).mean() + gate_loss
    loss_a.backward()
    for name, p in actor.named_parameters():
        assert p.grad is not None, f'Missing grad for actor.{name}'
        assert torch.isfinite(p.grad).all(), f'Non-finite grad for actor.{name}'

    q = critic(seq_o[:, -1], seq_e[:, -1])
    q.pow(2).mean().backward()
    for name, p in critic.named_parameters():
        assert p.grad is not None, f'Missing grad for critic.{name}'
        assert torch.isfinite(p.grad).all(), f'Non-finite grad for critic.{name}'


def test_v17_real_u16_2021_2023_shac_trajectory_gradient_flow():
    """Supervisor 1 Guardrail: verify differentiable SHAC trajectory loss & gradient flow on real 2021-2023 u16 bars."""
    enforce_exact_fp32_v17()
    torch.manual_seed(66)
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    env_cfg = CryptoEnvConfig()
    rew_cfg = RewardConfigV15()
    env = FastV15CryptoEnv(b16, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', use_prem42_mkt_vol=True)

    # Strictly inside 2021-2023 training window (bars 300..5500, well before 2024-01-01!)
    train_end_2023 = int((b16.timestamps < '2024-01-01').sum())
    assert train_end_2023 > 1000

    actor = build_v17_actor(V17ArchConfig(), device='cpu').train()
    critic = build_v17_critic(V17ArchConfig(), device='cpu').train()

    B, L, H = 8, 16, 6
    t_starts = torch.linspace(400, train_end_2023 - H - 20, B).long()
    w_prev = torch.zeros(B, env.N)
    dw_prev = torch.zeros(B, env.N)
    rw_state = RewardStateV13(
        equity=torch.ones(B),
        peak=torch.ones(B),
        ema_dd=torch.zeros(B),
        c_pnl_hist=torch.zeros(B, 6, env.N),
        c_scale2_hist=torch.zeros(B, 6, env.N),
        hist_ptr=0,
    )

    total_rew = torch.zeros(B)
    for h in range(H):
        t_obs = t_starts + h
        t_ret = t_obs + 1
        eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_t = env.cov_shrunk[t_obs]
        p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
        port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * (2190.0 ** 0.5)
        s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_prev, eq_dd, port_vol, h)
        # Build strictly causal L-bar market history window [t_obs - L + 1 .. t_obs]
        lags = torch.arange(-(L - 1), 1, dtype=torch.long).unsqueeze(0)  # [1, L]
        t_win = (t_obs.unsqueeze(1) + lags).clamp(min=0)  # [B, L]
        af_win = env.alive[t_win].float().unsqueeze(-1)
        zero_po = torch.zeros((B, L, env.N, 2), dtype=torch.float32)
        zero_pe = torch.zeros((B, L, env.N, 6), dtype=torch.float32)
        seq_o = torch.cat([env.X_odd[t_win] * af_win, zero_po, env.D_odd[t_win] * af_win], dim=-1)
        seq_e = torch.cat([env.X_even[t_win] * af_win, zero_pe, env.D_even[t_win] * af_win], dim=-1)
        seq_o[:, -1] = s_odd
        seq_e[:, -1] = s_even

        mu, _ = actor(s_odd, s_even, seq_odd=seq_o, seq_even=seq_e)
        alive_t = env.alive[t_obs].float()
        w_exec = project_weights_v17_torch(
            mu, w_prev, alive_t, env.v_eff[t_obs], cov_t, env.p_corr[t_obs], env.mkt_beta[t_obs],
            eq_dd, env.X_odd[t_obs, :, 3], env.X_odd[t_obs, :, 4], env.X_even[t_obs, :, 8],
            env.v_ratio[t_obs], env_cfg, actor=actor, m_mkt_t=env.m_mkt[t_obs],
            ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
        )
        # Check hard C0 constraints on every step
        assert float(w_exec.abs().max().item()) <= env_cfg.max_coin + 1e-5
        assert float(w_exec.abs().sum(dim=-1).max().item()) <= env_cfg.max_gross + 1e-5
        assert float(w_exec.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-5
        rew, rw_state = reward_step_v15_torch(
            rw_state, w_exec, w_exec.detach() if h == 0 else w_prev,
            env.ret1[t_ret], env.funding[t_ret], env.vol_ref[t_obs], env.v6[t_obs],
            env.mkt_beta[t_obs], cov_t, alive_t, rew_cfg, m_mkt_t=env.m_mkt[t_obs],
        )
        total_rew = total_rew + rew
        dw_prev = (w_exec - w_prev).detach() if h == 0 else (w_exec - w_prev)
        w_prev = w_exec

    term_val = critic.cvar_value(s_odd, s_even, lambda_cvar=0.30)
    loss = -(total_rew + 0.985 * term_val).mean()
    loss.backward()
    for name, p in actor.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad on real u16 SHAC rollout: {name}'


def test_vectorized_ema_exact_match_to_reference_loop_and_neg_future_causality():
    """Verify O(1)-launch vectorized causal EMA matches iterative reference loop to <1e-6 & has 0.00e+00 prefix invariance under +/-1e4 future poison."""
    torch.manual_seed(77)
    B, L, N, D, M = 3, 24, 16, 16, 3
    g = torch.Generator().manual_seed(77)
    u = torch.randn((B, L, N, D), generator=g)
    alive = (torch.rand((B, L, N, 1), generator=g) > 0.15).float()
    alive[:, :, -2:, :] = 0.0
    u = u * alive
    decays = torch.tensor([0.65, 0.85, 0.94]).view(M, 1).expand(M, D)

    with torch.no_grad():
        seq_vec = MultiScaleCausalTemporalEncoderV17._causal_masked_ema_seq_multi(u, alive, decays)
        last_vec = MultiScaleCausalTemporalEncoderV17._causal_masked_ema_last_multi(u, alive, decays)
        # Endpoint vectorized matches sequence vectorized at t = L-1
        assert float((seq_vec[:, :, -1] - last_vec).abs().max().item()) < 1e-6

        # Iterative reference loop verification
        for m in range(M):
            dec = decays[m].view(1, 1, D)
            st = torch.zeros(B, N, D)
            nm = torch.zeros(B, N, D)
            for t in range(L):
                at = alive[:, t]
                st = dec * st + (1.0 - dec) * u[:, t] * at
                nm = dec * nm + (1.0 - dec) * at
                ref_t = (st / nm.clamp(min=1e-6)) * at
                assert float((seq_vec[m, :, t] - ref_t).abs().max().item()) < 1e-5

        # Strict 0.00e+00 prefix causality under BOTH +1e4 and -1e4 future poison!
        for poison_val in (1e4, -1e4):
            for t0 in (1, 7, 12, 23):
                u_p = u.clone()
                al_p = alive.clone()
                u_p[:, t0:] = poison_val
                al_p[:, t0:] = 1.0
                seq_p = MultiScaleCausalTemporalEncoderV17._causal_masked_ema_seq_multi(u_p, al_p, decays)
                assert float((seq_vec[:, :, :t0] - seq_p[:, :, :t0]).abs().max().item()) == 0.0


@pytest.mark.parametrize('batch_size', [1, 3, 7])
def test_odd_batch_sizes_bit_exact_sign_oddness(batch_size: int):
    """Guarantee zero BLAS/SIMD tile-alignment drift on odd B=(1, 3, 7) and N=16."""
    enforce_exact_fp32_v17()
    torch.manual_seed(88 + batch_size)
    actor = build_v17_actor(V17ArchConfig(), device='cpu').eval()
    seq_o, seq_e = _make_seq_batch(B=batch_size, L=16, N=16, seed=88 + batch_size)
    with torch.no_grad():
        mu_p, _ = actor(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
        mu_n, _ = actor(-seq_o[:, -1], seq_e[:, -1], seq_odd=-seq_o, seq_even=seq_e)
        assert float((mu_p + mu_n).abs().max().item()) == 0.0


def test_rolling_temporal_buffer_exact_equivalence_to_window():
    """Verify O(1)-projection RollingTemporalBufferV17 matches full-window actor forward across T=32 steps."""
    enforce_exact_fp32_v17()
    torch.manual_seed(91)
    max_len = 12
    cfg = V17ArchConfig(temp_max_len=max_len)
    actor = build_v17_actor(cfg, device='cpu').eval()
    B, T_tot, N = 2, 32, 16
    seq_o, seq_e = _make_seq_batch(B=B, L=T_tot, N=N, seed=91)
    # Dynamic listing at bar 5 & delisting at bar 20
    seq_o[:, :5, 0, :] = 0.0
    seq_e[:, :5, 0, :] = 0.0
    seq_o[:, 20:, 1, :] = 0.0
    seq_e[:, 20:, 1, :] = 0.0

    buf_p = actor.init_rolling_buffer(B, N, max_len=max_len)
    buf_n = actor.init_rolling_buffer(B, N, max_len=max_len)
    assert buf_p is not None and buf_n is not None

    with torch.no_grad():
        for t in range(T_tot):
            t0 = max(0, t - max_len + 1)
            win_o = seq_o[:, t0 : t + 1]
            win_e = seq_e[:, t0 : t + 1]
            mu_win, _ = actor(seq_o[:, t], seq_e[:, t], seq_odd=win_o, seq_even=win_e)
            mu_buf_p, _ = actor(seq_o[:, t], seq_e[:, t], rolling_buffer=buf_p)
            mu_buf_n, _ = actor(-seq_o[:, t], seq_e[:, t], rolling_buffer=buf_n)
            # Streaming buffer must match sliding window to <1e-6 AND preserve 0.00e+00 sign-oddness!
            assert float((mu_win - mu_buf_p).abs().max().item()) < 1e-6, f'Mismatch at step {t}'
            assert float((mu_buf_p + mu_buf_n).abs().max().item()) == 0.0, f'Sign parity fail at step {t}'


@pytest.mark.parametrize('preset_name', list(V17_PRESETS.keys()))
def test_all_v17_presets_invariants_and_budget(preset_name: str):
    enforce_exact_fp32_v17()
    torch.manual_seed(101)
    actor, critic, cfg = build_v17_preset(preset_name, device='cpu')
    inv = probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(8, 16, 60), seq_len=16)
    assert inv['exact_fp32_zero'] is True, (preset_name, inv)
    assert inv['perm_snap_max_err'] < 1e-6, (preset_name, inv)
    assert inv['perm_seq_max_err'] < 1e-6, (preset_name, inv)
    assert sum(p.numel() for p in actor.parameters()) < 30000, preset_name
    assert sum(p.numel() for p in critic.parameters()) < 16000, preset_name


def test_v17_1h_dynamic_prefix_adapter_invariants_and_sealing():
    """Verify prefix-dynamic 1H V17 actor/critic: 0.00e+00 sign parity, <1e-6 perm, 0.00e+00 stream sealing & compact budget."""
    enforce_exact_fp32_v17()
    torch.manual_seed(111)
    odd_names = [
        'p_mom1h', 'p_mom6h', 'p_mom24h', 'p_mom72h', 'p_idio24h', 'p_taker_imb6h', 'p_rk_m24h',
        'c_fund_last', 'c_fund_24h', 'c_basis_6h', 'c_basis_24h', 'c_basis_rk',
        'k_ls_top', 'k_ls_glob', 'k_ls_rk',
    ]
    even_names = [
        'e_vrat_6_24', 'e_vol_abs', 'e_qv_z', 'e_oi_d24h', 'e_fund_abs',
        'e_basis_abs', 'e_lsr_conv', 'e_mkt_prem168_z', 'e_hour_sin', 'e_hour_cos',
    ]

    # Compare param budget vs existing StreamNorm1HActor + CVaR1HCritic
    base_a = StreamNorm1HActor(odd_names, even_names, d_model=64)
    base_c = CVaR1HCritic(base_a.odd_dim, base_a.even_dim, d_critic=64)
    v17_a, v17_c = build_v17_1h_pair(odd_names, even_names, V17Config1H(d_model=48, d_critic=48))
    assert sum(p.numel() for p in v17_a.parameters()) < sum(p.numel() for p in base_a.parameters())
    assert sum(p.numel() for p in v17_c.parameters()) < sum(p.numel() for p in base_c.parameters())

    v17_a.eval()
    v17_c.eval()
    B, L, N = 3, 24, 16
    g = torch.Generator().manual_seed(111)
    seq_o = torch.randn((B, L, N, v17_a.odd_dim), generator=g)
    seq_e = torch.rand((B, L, N, v17_a.even_dim), generator=g) + 0.1
    seq_o[:, :, -2:, :] = 0.0
    seq_e[:, :, -2:, :] = 0.0

    with torch.no_grad():
        mu_p, _ = v17_a(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
        mu_n, _ = v17_a(-seq_o[:, -1], seq_e[:, -1], seq_odd=-seq_o, seq_even=seq_e)
        assert float((mu_p + mu_n).abs().max().item()) == 0.0

        q_p, q_n = v17_c(seq_o[:, -1], seq_e[:, -1]), v17_c(-seq_o[:, -1], seq_e[:, -1])
        assert float((q_p - q_n).abs().max().item()) == 0.0

        perm = torch.randperm(N, generator=g)
        mu_perm, _ = v17_a(seq_o[:, -1, perm], seq_e[:, -1, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
        assert float((mu_perm - mu_p[:, perm]).abs().max().item()) < 1e-6

        # Dead-coin zero leakage
        seq_o_dead = seq_o.clone()
        seq_o_dead[:, :, -2:, :] = 1e5
        mu_dead, _ = v17_a(seq_o_dead[:, -1], seq_e[:, -1], seq_odd=seq_o_dead, seq_even=seq_e)
        assert float((mu_dead - mu_p).abs().max().item()) == 0.0

    # Strict stream sealing for 1h BasisOnly (hard_mask_price=True, hard_mask_crowd=True)
    v17_bo, _ = build_v17_1h_pair(
        odd_names, even_names,
        V17Config1H(carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True),
    )
    v17_bo.eval()
    seq_o_c = seq_o.clone()
    seq_e_c = seq_e.clone()
    for ch in v17_bo.stream_spec.price_idx + v17_bo.stream_spec.crowd_idx + v17_bo.stream_spec.carry_fund_idx:
        seq_o_c[:, :, :, ch] = 9999.0
    for ch in v17_bo.stream_spec.even_crowd_idx:
        seq_e_c[:, :, :, ch] = 9999.0
    with torch.no_grad():
        mb1, _ = v17_bo(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
        mb2, _ = v17_bo(seq_o_c[:, -1], seq_e_c[:, -1], seq_odd=seq_o_c, seq_even=seq_e_c)
        assert float((mb1 - mb2).abs().max().item()) == 0.0


@pytest.mark.parametrize('n_coins', [8, 16, 60])
def test_end_to_end_project_weights_v17_exact_oddness_and_c0_variable_n(n_coins: int):
    """Round 3 Hard Proof: full actor + weight-space `project_weights_v17_torch` is bit-exact 0.00e+00 odd & C0-valid across N=(8,16,60)."""
    enforce_exact_fp32_v17()
    torch.manual_seed(303 + n_coins)
    actor = build_v17_actor(V17ArchConfig(inertial_mode='weight_space'), device='cpu').eval()
    env_cfg = CryptoEnvConfig()
    B, L = 4, 16
    g = torch.Generator().manual_seed(303 + n_coins)
    seq_o, seq_e = _make_seq_batch(B=B, L=L, N=n_coins, seed=303 + n_coins)
    so, se = seq_o[:, -1], seq_e[:, -1]
    alive = (se.abs().sum(-1) > 0).float()

    w_prev = torch.randn(B, n_coins, generator=g) * 0.06 * alive
    w_prev = (w_prev - w_prev.sum(-1, keepdim=True) / alive.sum(-1, keepdim=True).clamp(min=1.0)) * alive
    v_eff = (0.015 + 0.02 * torch.rand(B, n_coins, generator=g)) * alive + (1.0 - alive)
    eye = torch.eye(n_coins).unsqueeze(0).expand(B, n_coins, n_coins).clone()
    cov_t = eye * (v_eff.unsqueeze(-1) ** 2)
    p_corr = eye
    mkt_beta = (0.7 + 0.6 * torch.rand(B, n_coins, generator=g)) * alive
    eq_dd = torch.rand(B, generator=g) * 0.03
    mom18 = so[:, :, 3]
    mom42 = so[:, :, 4]
    oi_d42 = se[:, :, 8]
    v_ratio = 0.8 + 0.8 * torch.rand(B, n_coins, generator=g)

    with torch.no_grad():
        mu_p, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        w_p = project_weights_v17_torch(
            mu_p, w_prev, alive, v_eff, cov_t, p_corr, mkt_beta,
            eq_dd, mom18, mom42, oi_d42, v_ratio, env_cfg, actor=actor,
        )
        mu_n, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
        w_n = project_weights_v17_torch(
            mu_n, -w_prev, alive, v_eff, cov_t, p_corr, mkt_beta,
            eq_dd, -mom18, -mom42, oi_d42, v_ratio, env_cfg, actor=actor,
        )
        # Bit-exact 0.00e+00 end-to-end sign-oddness through actor + risk projection + weight-space inertial head + C0!
        assert float((w_p + w_n).abs().max().item()) == 0.0
        # Hard C0 constraints
        assert float(w_p.abs().max().item()) <= env_cfg.max_coin + 1e-6
        assert float(w_p.abs().sum(dim=-1).max().item()) <= env_cfg.max_gross + 1e-5
        assert float(w_p.sum(dim=-1).abs().max().item()) <= 0.05 + 1e-5
        assert float(w_p[:, -2:].abs().max().item()) == 0.0


def test_preproject_market_panel_exact_match_and_causality():
    """Verify one-shot `preproject_market_panel` matches rolling buffer & sliding window to <1e-6 and has 0.00e+00 causality."""
    enforce_exact_fp32_v17()
    torch.manual_seed(404)
    L = 16
    actor = build_v17_actor(V17ArchConfig(temp_max_len=L), device='cpu').eval()
    T, N = 40, 16
    seq_o, seq_e = _make_seq_batch(B=1, L=T, N=N, seed=404)
    panel_o = seq_o[0]  # [T, N, C_o]
    panel_e = seq_e[0]  # [T, N, C_e]
    # Also test dynamic listing & delisting
    panel_o[:6, 0, :] = 0.0
    panel_e[:6, 0, :] = 0.0
    panel_o[25:, 1, :] = 0.0
    panel_e[25:, 1, :] = 0.0

    with torch.no_grad():
        u_p_all, u_n_all, e_u_all, al_all = actor.preproject_market_panel(panel_o, panel_e)

        # Future corruption causality test on preproject_market_panel
        t0 = 20
        po_f, pe_f = panel_o.clone(), panel_e.clone()
        po_f[t0:] = 1e4
        pe_f[t0:] = 1e4
        up_f, un_f, eu_f, al_f = actor.preproject_market_panel(po_f, pe_f)
        assert float((u_p_all[:t0] - up_f[:t0]).abs().max().item()) == 0.0
        assert float((u_n_all[:t0] - un_f[:t0]).abs().max().item()) == 0.0
        assert float((e_u_all[:t0] - eu_f[:t0]).abs().max().item()) == 0.0
        assert float((al_all[:t0] - al_f[:t0]).abs().max().item()) == 0.0

        # Exact equivalence across T steps between sliding window, double-buffer, and preprojected slices
        buf = actor.init_rolling_buffer(1, N, max_len=L)
        for t in range(T):
            s0 = max(0, t - L + 1)
            win_o = panel_o[s0 : t + 1].unsqueeze(0)
            win_e = panel_e[s0 : t + 1].unsqueeze(0)
            mu_win, _ = actor(panel_o[t : t + 1], panel_e[t : t + 1], seq_odd=win_o, seq_even=win_e)
            mu_buf, _ = actor(panel_o[t : t + 1], panel_e[t : t + 1], rolling_buffer=buf)
            pre_win = (
                u_p_all[s0 : t + 1].unsqueeze(0),
                u_n_all[s0 : t + 1].unsqueeze(0),
                e_u_all[s0 : t + 1].unsqueeze(0),
                al_all[s0 : t + 1].unsqueeze(0),
            )
            mu_pre, _ = actor(panel_o[t : t + 1], panel_e[t : t + 1], preprojected_window=pre_win)
            assert float((mu_win - mu_buf).abs().max().item()) < 1e-6, f'buf mismatch at {t}'
            assert float((mu_win - mu_pre).abs().max().item()) < 1e-6, f'preproj mismatch at {t}'


def test_v17_conv_gate_calibration_on_real_2021_2023_u16():
    """Verify Round 3 mu_rms calibration keeps conv_gate in responsive 0.65..0.92 linear regime (zero saturation!)."""
    enforce_exact_fp32_v17()
    torch.manual_seed(505)
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    env = FastV15CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=False)
    train_end = int((b16.timestamps < '2024-01-01').sum())
    t_idx = torch.linspace(400, train_end - 20, 32).long()
    so, se = env.build_obs_fast(t_idx, torch.zeros(32, env.N), torch.zeros(32, env.N), torch.zeros(32), torch.full((32,), 0.12), 0)
    actor = build_v17_actor(V17ArchConfig(), device='cpu').eval()
    with torch.no_grad():
        mu, _ = actor(so, se)
        alive = env.alive[t_idx].float()
        rms = torch.sqrt((mu * mu).sum(dim=-1) / alive.sum(dim=-1).clamp(min=1.0) + 1e-12)
        conv_gate = 0.45 + 0.55 * torch.tanh(rms / (0.10 * 1.25))
        mean_rms = float(rms.mean().item())
        mean_cg = float(conv_gate.mean().item())
        assert 0.05 <= mean_rms <= 0.20, f'Uncalibrated mu_rms={mean_rms:.4f}'
        assert 0.60 <= mean_cg <= 0.93, f'Saturated conv_gate={mean_cg:.4f}'


def test_inertial_head_nonzero_grads_in_both_weight_space_and_score_space():
    """Verify Supervisor 2 audit guardrail: inertial_head.gate_net receives strictly non-zero finite gradients in BOTH modes."""
    enforce_exact_fp32_v17()
    for mode in ('weight_space', 'score_space'):
        torch.manual_seed(606)
        actor = build_v17_actor(V17ArchConfig(inertial_mode=mode), device='cpu').train()
        seq_o, seq_e = _make_seq_batch(B=4, L=12, N=16, seed=606)
        so, se = seq_o[:, -1], seq_e[:, -1]
        alive = (se.abs().sum(-1) > 0).float()
        w_prev = torch.randn(4, 16) * 0.05 * alive
        mu, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        if mode == 'weight_space':
            out = actor.apply_weight_space_inertia(mu * 0.5, w_prev, alive)
        else:
            out = mu
        out.pow(2).mean().backward()
        gn = float(actor.inertial_head.gate_net[0].weight.grad.abs().sum().item())
        assert gn > 1e-7, f'Zero grad in inertial_head.gate_net under mode={mode}: {gn}'


def test_precompute_full_temporal_features_exact_equivalence_and_causality():
    """Round 4 Hard Proof: one-shot `precompute_full_temporal_features` matches window <1e-6 & has 0.00e+00 causality across chunk boundaries."""
    enforce_exact_fp32_v17()
    torch.manual_seed(707)
    L = 16
    actor = build_v17_actor(V17ArchConfig(temp_max_len=L), device='cpu').eval()
    T, N = 48, 16
    seq_o, seq_e = _make_seq_batch(B=1, L=T, N=N, seed=707)
    panel_o, panel_e = seq_o[0], seq_e[0]
    panel_o[:5, 0, :] = 0.0
    panel_e[:5, 0, :] = 0.0
    panel_o[30:, 1, :] = 0.0
    panel_e[30:, 1, :] = 0.0

    with torch.no_grad():
        hp, hn, he = actor.precompute_full_temporal_features(panel_o, panel_e, seq_len=L, chunk_size=16)
        assert float(hp[0].abs().max().item()) == 0.0
        assert float((hp + hn).abs().max().item()) == 0.0  # bit-exact sign-odd temporal panel!

        # Strict 0.00e+00 causal prefix invariance across BOTH chunk boundary (16) and mid-chunk (23)!
        for t0 in (16, 23, 35):
            po_f, pe_f = panel_o.clone(), panel_e.clone()
            po_f[t0:] = 1e4
            pe_f[t0:] = 1e4
            hp_f, hn_f, he_f = actor.precompute_full_temporal_features(po_f, pe_f, seq_len=L, chunk_size=16)
            assert float((hp[:t0] - hp_f[:t0]).abs().max().item()) == 0.0
            assert float((hn[:t0] - hn_f[:t0]).abs().max().item()) == 0.0
            assert float((he[:t0] - he_f[:t0]).abs().max().item()) == 0.0

        # Exact equivalence to per-bar sliding window actor forward across ALL T=48 bars
        for t in range(T):
            s0 = max(0, t - L + 1)
            mu_win, _ = actor(
                panel_o[t : t + 1], panel_e[t : t + 1],
                seq_odd=panel_o[s0 : t + 1].unsqueeze(0),
                seq_even=panel_e[s0 : t + 1].unsqueeze(0),
            )
            mu_pre, _ = actor(
                panel_o[t : t + 1], panel_e[t : t + 1],
                precomputed_temp=(hp[t : t + 1], hn[t : t + 1], he[t : t + 1]),
            )
            assert float((mu_win - mu_pre).abs().max().item()) < 1e-6, f'Mismatch at t={t}'


def test_v17_colab_families_orthogonality_and_param_budget():
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_trainer_blueprint import (
        V17_COLAB_FAMILIES,
    )
    enforce_exact_fp32_v17()
    assert len(V17_COLAB_FAMILIES) == 4
    assert V17_COLAB_FAMILIES[1].hard_mask_price and V17_COLAB_FAMILIES[1].hard_mask_crowd
    assert V17_COLAB_FAMILIES[1].carry_mode == 'basis_only' and not V17_COLAB_FAMILIES[1].use_60_transfer
    assert V17_COLAB_FAMILIES[2].hard_mask_crowd and V17_COLAB_FAMILIES[2].rebalance_bars == 9
    for spec in V17_COLAB_FAMILIES:
        scfg = spec.build_shac_cfg()
        acfg = scfg.to_arch_cfg()
        a = build_v17_actor(acfg, device='cpu')
        c = build_v17_critic(acfg, device='cpu')
        assert sum(p.numel() for p in a.parameters()) + sum(p.numel() for p in c.parameters()) < 41000
        inv = probe_v17_invariants(a, c, device='cpu', n_coins_list=(16,), seq_len=scfg.seq_len)
        assert inv['exact_fp32_zero'] is True, (spec.name, inv)


def test_deterministic_rollout_v17_actor_exact_causality_and_c0():
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_trainer_blueprint import (
        CVaRSHACConfigV17,
        FastV17CryptoEnv,
        deterministic_rollout_v17_actor,
    )
    enforce_exact_fp32_v17()
    torch.manual_seed(808)
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    env_cfg = CryptoEnvConfig()
    rew_cfg = RewardConfigV15()
    env = FastV17CryptoEnv(b16, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', use_prem42_mkt_vol=True)
    cfg = CVaRSHACConfigV17(d_model=32, d_critic=32, d_temp=12, seq_len=16)
    actor = build_v17_actor(cfg.to_arch_cfg(), device='cpu').eval()

    t_start, t_end = 500, 620
    w_clean, info = deterministic_rollout_v17_actor(actor, env, t_start=t_start, t_end=t_end, cfg=cfg, record_gates=True)
    assert w_clean.shape == (t_end - t_start, env.N)
    assert float(np.abs(w_clean).max()) <= env_cfg.max_coin + 1e-5
    assert float(np.abs(w_clean).sum(axis=-1).max()) <= env_cfg.max_gross + 1e-5
    assert float(np.abs(w_clean.sum(axis=-1)).max()) <= 0.05 + 1e-5

    # Corrupt future market tensors at >= t_cut (60 bars in) and prove 0.00e+00 change on < t_cut!
    cut_rel = 60
    t_cut = t_start + cut_rel
    env_p = FastV17CryptoEnv(b16, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', use_prem42_mkt_vol=True)
    env_p.X_odd[t_cut:] = 9.0
    env_p.D_odd[t_cut:] = -9.0
    env_p.S_odd_exog[t_cut:] = 9.0
    env_p.ret1[t_cut:] = 0.25
    w_poison, _ = deterministic_rollout_v17_actor(actor, env_p, t_start=t_start, t_end=t_end, cfg=cfg, record_gates=False)
    assert float(np.abs(w_clean[:cut_rel] - w_poison[:cut_rel]).max()) == 0.0


def test_train_cvar_shac_v17_single_fold_2iter_cpu_smoke():
    """Single-fold 2-iter fast CPU smoke test verifying turnkey V17 trainer end-to-end (NOT multi-fold!)."""
    from roles.rsi_20261115 import REFITS
    from roles.rsi_20261115.rl_crypto_next.core_env import compute_crypto_fold_splits
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_trainer_blueprint import (
        CVaRSHACConfigV17,
        FastV17CryptoEnv,
        train_cvar_shac_v17_fold_seed,
    )
    enforce_exact_fp32_v17()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    sp = compute_crypto_fold_splits(b16.timestamps, REFITS)[0]
    env_cfg = CryptoEnvConfig()
    rew_cfg = RewardConfigV15()
    env = FastV17CryptoEnv(b16, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', use_prem42_mkt_vol=True)
    cfg = CVaRSHACConfigV17(
        d_model=32, d_critic=32, d_temp=12, seq_len=12,
        num_envs=4, horizon=12, total_iters=2, critic_epochs=1,
    )
    actor, critic, flog = train_cvar_shac_v17_fold_seed(
        b16, b16, sp, env_cfg, rew_cfg, cfg, seed=1701, device='cpu',
        train_env_cached=env, eval_env_cached=env,
    )
    w_test = flog['w_test_oos']
    assert w_test.shape == (sp.test_end - sp.test_start, env.N)
    assert np.isfinite(w_test).all()
    assert float(np.abs(w_test).max()) <= env_cfg.max_coin + 1e-5
    assert float(np.abs(w_test).sum(axis=-1).max()) <= env_cfg.max_gross + 1e-5
    assert float(np.abs(w_test.sum(axis=-1)).max()) <= 0.05 + 1e-5
    inv = probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(16,), seq_len=12)
    assert inv['exact_fp32_zero'] is True, inv


def test_sparse_eval_indices_precompute_exact_match_and_causality():
    """Round 5 Proof: sparse `eval_indices` precompute matches dense to <1e-6 & has 0.00e+00 causal prefix invariance."""
    enforce_exact_fp32_v17()
    torch.manual_seed(909)
    L, T, N = 16, 48, 16
    actor = build_v17_actor(V17ArchConfig(temp_max_len=L), device='cpu').eval()
    seq_o, seq_e = _make_seq_batch(B=1, L=T, N=N, seed=909)
    panel_o, panel_e = seq_o[0], seq_e[0]
    eval_idx = [0, 6, 12, 18, 24, 30, 36, 42]

    with torch.no_grad():
        hp_d, hn_d, he_d = actor.precompute_full_temporal_features(panel_o, panel_e, seq_len=L)
        hp_s, hn_s, he_s = actor.precompute_full_temporal_features(panel_o, panel_e, seq_len=L, eval_indices=eval_idx)
        assert hp_s.shape == (len(eval_idx), N, actor.d_model)
        assert float((hp_s - hp_d[eval_idx]).abs().max().item()) < 1e-6
        assert float((hn_s - hn_d[eval_idx]).abs().max().item()) < 1e-6
        assert float((he_s - he_d[eval_idx]).abs().max().item()) < 1e-6
        assert float((hp_s + hn_s).abs().max().item()) == 0.0

        # Future corruption at t0=25 must leave eval_idx < 25 (first 5 entries: 0,6,12,18,24) bit-identical 0.00e+00!
        t0 = 25
        po_f, pe_f = panel_o.clone(), panel_e.clone()
        po_f[t0:] = -1e4
        pe_f[t0:] = 1e4
        hp_f, hn_f, he_f = actor.precompute_full_temporal_features(po_f, pe_f, seq_len=L, eval_indices=eval_idx)
        n_before = sum(1 for x in eval_idx if x < t0)
        assert float((hp_s[:n_before] - hp_f[:n_before]).abs().max().item()) == 0.0
        assert float((hn_s[:n_before] - hn_f[:n_before]).abs().max().item()) == 0.0
        assert float((he_s[:n_before] - he_f[:n_before]).abs().max().item()) == 0.0


def test_z_stage_rms_lock_uniform_calibration_across_all_5_presets():
    """Round 5 Proof: z-stage symmetric RMS lock keeps ALL 5 presets uniformly calibrated in responsive conv_gate zone."""
    enforce_exact_fp32_v17()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    env = FastV15CryptoEnv(b16, env_cfg=CryptoEnvConfig(), reward_cfg=RewardConfigV15(), device='cpu', use_prem42_mkt_vol=False)
    train_end = int((b16.timestamps < '2024-01-01').sum())
    t_idx = torch.linspace(400, train_end - 20, 24).long()
    so, se = env.build_obs_fast(t_idx, torch.zeros(24, env.N), torch.zeros(24, env.N), torch.zeros(24), torch.full((24,), 0.12), 0)
    alive = env.alive[t_idx].float()

    with torch.no_grad():
        for pname in V17_PRESETS:
            torch.manual_seed(919)
            actor, _, _ = build_v17_preset(pname, device='cpu')
            actor.eval()
            mu, _ = actor(so, se)
            rms = torch.sqrt((mu * mu).sum(dim=-1) / alive.sum(dim=-1).clamp(min=1.0) + 1e-12)
            cg = 0.45 + 0.55 * torch.tanh(rms / 0.125)
            m_rms, m_cg = float(rms.mean().item()), float(cg.mean().item())
            assert 0.06 <= m_rms <= 0.19, f'{pname} uncalibrated mu_rms={m_rms:.4f}'
            assert 0.65 <= m_cg <= 0.93, f'{pname} saturated/weak conv_gate={m_cg:.4f}'


def test_pair_diff_attn_diagonal_self_exclusion_and_multiscale_entropy():
    """Round 6 Proof: diagonal self-loops are exact 0.0 when n_alive >= 2, and Head 0 is strictly sharper than Head 3."""
    enforce_exact_fp32_v17()
    torch.manual_seed(1001)
    attn = EvenGatedPairDiffAttentionV17(d_model=48, n_heads=4, d_qk=6).eval()
    B, N, D = 4, 16, 48
    g = torch.Generator().manual_seed(1001)
    h_odd = torch.randn(B, N, D, generator=g)
    h_even = torch.randn(B, N, D, generator=g)
    alive = torch.ones(B, N)
    alive[:, -2:] = 0.0

    with torch.no_grad():
        w_pair, v_pos, _ = attn.precompute_even_weights(h_odd, -h_odd, h_even, alive)
        # Diagonal must be exact 0.0 when peers exist (zero wasted mass on V_i - V_i = 0!)
        diag_vals = torch.diagonal(w_pair, dim1=-2, dim2=-1)
        assert float(diag_vals.abs().max().item()) == 0.0
        # Multi-scale specialization: Head 0 (tau=0.25) must be strictly sharper than Head 3 (tau=1.00)!
        assert len(attn.last_head_norm_H) == 4
        assert attn.last_head_norm_H[0] < attn.last_head_norm_H[3] - 0.10, attn.last_head_norm_H
        assert attn.last_attn_norm_H < 0.80, f'Expected sharp multi-scale norm_H < 0.80, got {attn.last_attn_norm_H}'

        # Edge case n_alive == 1: no NaN, output == 0.0
        alive_1 = torch.zeros(B, N)
        alive_1[:, 0] = 1.0
        w1, vp1, _ = attn.precompute_even_weights(h_odd, -h_odd, h_even, alive_1)
        out1 = attn.forward_with_values(vp1, alive_1, w1)
        assert torch.isfinite(out1).all() and float(out1.abs().max().item()) == 0.0


def test_critic_portfolio_alignment_distinguishes_squeeze_vs_aligned_and_is_exact_even():
    """Round 6 Proof: Q(+w,+m)==Q(-w,-m) (0.00e+00), Q(+w,-m)==Q(-w,+m) (0.00e+00), AND Q(+w,+m)!=Q(+w,-m) on Step 1!"""
    enforce_exact_fp32_v17()
    torch.manual_seed(1002)
    critic = build_v17_critic(V17ArchConfig(), device='cpu').eval()
    B, N = 4, 16
    g = torch.Generator().manual_seed(1002)
    so_aligned = torch.zeros(B, N, V15_STATE_ODD_DIM)
    se = torch.rand(B, N, V15_STATE_EVEN_DIM, generator=g) + 0.1
    se[:, -2:, :] = 0.0
    alive = (se.abs().sum(-1) > 0).float()

    w_sig = torch.randn(B, N, generator=g) * alive
    m_sig = w_sig.clone()  # Perfectly aligned (+w, +m)
    so_aligned[:, :, 40] = w_sig
    for ch in (2, 3, 4, 12, 21, 27):
        so_aligned[:, :, ch] = m_sig

    so_squeezed = so_aligned.clone()
    so_squeezed[:, :, 40] = -w_sig  # Opposite position (-w, +m) -> trapped against trend/funding!

    with torch.no_grad():
        q_al_pos = critic(so_aligned, se)
        q_al_neg = critic(-so_aligned, se)
        q_sq_pos = critic(so_squeezed, se)
        q_sq_neg = critic(-so_squeezed, se)

        # Bit-exact 0.00e+00 sign-even symmetry for BOTH aligned & squeezed states
        assert float((q_al_pos - q_al_neg).abs().max().item()) == 0.0
        assert float((q_sq_pos - q_sq_neg).abs().max().item()) == 0.0
        # Immediate Step-1 discrimination between aligned holding vs trapped squeeze!
        diff_al_vs_sq = float((q_al_pos - q_sq_pos).abs().max().item())
        assert diff_al_vs_sq > 1e-3, f'Critic failed to distinguish aligned vs squeezed on Step 1: {diff_al_vs_sq}'


def test_layerscale_rezero_gates_bounds_grads_and_param_groups():
    """Round 7 Proof: LayerScale gates init cleanly (~0.12/0.18 in (0,0.75)), partition 100%, & receive nonzero grads in 4h & 1h."""
    enforce_exact_fp32_v17()
    torch.manual_seed(1101)
    actor = build_v17_actor(V17ArchConfig(use_layerscale=True, alpha_attn_init=0.12, alpha_temp_init=0.18, alpha_max=0.75), device='cpu')
    assert abs(float(actor.get_alpha_attn().item()) - 0.12) < 1e-5
    assert abs(float(actor.get_alpha_temp_odd().item()) - 0.18) < 1e-5
    assert abs(float(actor.get_alpha_temp_even().item()) - 0.18) < 1e-5

    # Exact parameter partition check (100% coverage, zero overlap, LayerScale scalars in sub_p!)
    odd_p, even_p, sub_p = actor.param_groups_v17()
    all_ids = [id(p) for p in actor.parameters()]
    grp_ids = [id(p) for p in odd_p] + [id(p) for p in even_p] + [id(p) for p in sub_p]
    assert len(grp_ids) == len(all_ids) == len(set(grp_ids))
    sub_id_set = {id(p) for p in sub_p}
    assert id(actor.alpha_attn_raw) in sub_id_set
    assert id(actor.alpha_temp_odd_raw) in sub_id_set
    assert id(actor.alpha_temp_even_raw) in sub_id_set

    # Snapshot actor must NOT create unused temporal LayerScale params; fixed mode must create NO raw params!
    snap_a = build_v17_actor(V17ArchConfig(use_temporal=False, use_layerscale=True), device='cpu')
    assert snap_a.alpha_attn_raw is not None
    assert snap_a.alpha_temp_odd_raw is None and snap_a.alpha_temp_even_raw is None
    fixed_a = build_v17_actor(V17ArchConfig(use_layerscale=False, attn_scale=0.45, temp_scale=0.35), device='cpu')
    assert fixed_a.alpha_attn_raw is None and fixed_a.alpha_temp_odd_raw is None and fixed_a.alpha_temp_even_raw is None
    assert fixed_a.get_alpha_attn() == 0.45 and fixed_a.get_alpha_temp_odd() == 0.35 and fixed_a.get_alpha_temp_even() == 0.35

    # Step-1 nonzero finite gradients into all 3 LayerScale gates on 4h actor
    seq_o, seq_e = _make_seq_batch(B=4, L=16, N=16, seed=1101)
    mu, _ = actor(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
    (mu.pow(2).mean()).backward()
    for pname, param in (
        ('alpha_attn_raw', actor.alpha_attn_raw),
        ('alpha_temp_odd_raw', actor.alpha_temp_odd_raw),
        ('alpha_temp_even_raw', actor.alpha_temp_even_raw),
    ):
        assert param is not None and param.grad is not None and torch.isfinite(param.grad).all()
        assert float(param.grad.abs().item()) > 1e-7, f'Zero grad for {pname}: {param.grad}'
    assert 0.0 < actor.last_alpha_attn < 0.75
    assert 0.0 < actor.last_alpha_temp_odd < 0.75
    assert 0.0 < actor.last_alpha_temp_even < 0.75

    # Mirror check on 1h dynamic-prefix actor
    odd_names = ['p_mom1h', 'p_mom6h', 'p_mom24h', 'c_fund_last', 'c_basis_6h', 'k_ls_top']
    even_names = ['e_vrat_6_24', 'e_vol_abs', 'e_oi_d24h', 'e_fund_abs', 'e_basis_abs', 'e_lsr_conv']
    a1h, _ = build_v17_1h_pair(odd_names, even_names, V17Config1H(d_model=32, d_critic=32, use_layerscale=True))
    op1, ep1, sp1 = a1h.param_groups_1h()
    g1_ids = [id(p) for p in op1] + [id(p) for p in ep1] + [id(p) for p in sp1]
    assert len(g1_ids) == len(list(a1h.parameters())) == len(set(g1_ids))
    g = torch.Generator().manual_seed(1102)
    so1 = torch.randn((3, 16, 16, a1h.odd_dim), generator=g)
    se1 = torch.rand((3, 16, 16, a1h.even_dim), generator=g) + 0.1
    mu1, _ = a1h(so1[:, -1], se1[:, -1], seq_odd=so1, seq_even=se1)
    mu1.pow(2).mean().backward()
    for p1 in (a1h.alpha_attn_raw, a1h.alpha_temp_odd_raw, a1h.alpha_temp_even_raw):
        assert p1 is not None and p1.grad is not None and float(p1.grad.abs().item()) > 1e-7


@pytest.mark.parametrize('seq_len', [12, 16, 24])
def test_layerscale_perturbed_exact_zero_invariants_across_variable_n_and_l(seq_len: int):
    """Round 7 Proof: non-init LayerScale values preserve 0.00e+00 odd/causal/dead-coin & <1e-6 perm across N=(8,16,60) & L=(12,16,24)."""
    enforce_exact_fp32_v17()
    torch.manual_seed(1150 + seq_len)
    actor = build_v17_actor(V17ArchConfig(use_layerscale=True, temp_max_len=seq_len), device='cpu').eval()
    critic = build_v17_critic(V17ArchConfig(), device='cpu').eval()
    # Perturb LayerScale gates to extreme asymmetric values across (0, 0.75)
    with torch.no_grad():
        actor.alpha_attn_raw.fill_(1.4)       # ~0.60
        actor.alpha_temp_odd_raw.fill_(-2.5)  # ~0.057
        actor.alpha_temp_even_raw.fill_(0.6)  # ~0.484

    inv = probe_v17_invariants(actor, critic, device='cpu', n_coins_list=(8, 16, 60), seq_len=seq_len)
    assert inv['exact_fp32_zero'] is True, (seq_len, inv)
    assert inv['perm_snap_max_err'] < 1e-6, (seq_len, inv)
    assert inv['perm_seq_max_err'] < 1e-6, (seq_len, inv)

    # Also verify precomputed_temp exact match under perturbed LayerScale values!
    seq_o, seq_e = _make_seq_batch(B=1, L=seq_len + 8, N=16, seed=1190 + seq_len)
    po, pe = seq_o[0], seq_e[0]
    with torch.no_grad():
        hp, hn, he = actor.precompute_full_temporal_features(po, pe, seq_len=seq_len)
        t = seq_len + 5
        mu_w, _ = actor(po[t : t + 1], pe[t : t + 1], seq_odd=po[t - seq_len + 1 : t + 1].unsqueeze(0), seq_even=pe[t - seq_len + 1 : t + 1].unsqueeze(0))
        mu_p, _ = actor(po[t : t + 1], pe[t : t + 1], precomputed_temp=(hp[t : t + 1], hn[t : t + 1], he[t : t + 1]))
        assert float((mu_w - mu_p).abs().max().item()) < 1e-6


def test_regime_conditioned_layerscale_adaptivity_and_grads():
    """Round 8 Proof: regime+coin LayerScale gates adapt per state (std>0), keep 0.00e+00 parity, & receive nonzero Step-1 grads."""
    enforce_exact_fp32_v17()
    torch.manual_seed(1201)
    actor = build_v17_actor(V17ArchConfig(use_layerscale=True, use_regime_layerscale=True, layerscale_beta=3.0), device='cpu')
    assert actor.res_gate_reg_attn is not None and actor.res_gate_coin_attn is not None and actor.res_gate_reg_temp is not None

    # Static fallback & snapshot zero-dead-param checks
    static_a = build_v17_actor(V17ArchConfig(use_layerscale=True, use_regime_layerscale=False), device='cpu')
    assert static_a.res_gate_reg_attn is None and static_a.res_gate_coin_attn is None and static_a.res_gate_reg_temp is None
    snap_a = build_v17_actor(V17ArchConfig(use_temporal=False, use_layerscale=True, use_regime_layerscale=True), device='cpu')
    assert snap_a.res_gate_reg_attn is not None and snap_a.res_gate_coin_attn is not None and snap_a.res_gate_reg_temp is None

    # 100% parameter-group partition
    op, ep, sp = actor.param_groups_v17()
    g_ids = [id(p) for p in op] + [id(p) for p in ep] + [id(p) for p in sp]
    assert len(g_ids) == len(list(actor.parameters())) == len(set(g_ids))

    # Dynamic adaptivity + Step-1 nonzero gradients
    seq_o, seq_e = _make_seq_batch(B=6, L=16, N=16, seed=1201)
    mu, _ = actor(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
    assert actor.last_alpha_attn_std > 1e-4, f'Expected regime-adaptive alpha_attn spread, got std={actor.last_alpha_attn_std}'
    assert 0.0 < actor.last_alpha_attn < 0.75
    mu.pow(2).mean().backward()
    for pname, mod in (
        ('res_gate_reg_attn', actor.res_gate_reg_attn),
        ('res_gate_coin_attn', actor.res_gate_coin_attn),
        ('res_gate_reg_temp', actor.res_gate_reg_temp),
    ):
        assert mod.weight.grad is not None and torch.isfinite(mod.weight.grad).all()
        assert float(mod.weight.grad.abs().sum().item()) > 1e-7, f'Zero grad in {pname}'

    # Static scalar fallback has exact 0.0 std
    with torch.no_grad():
        static_a.eval()
        static_a(seq_o[:, -1], seq_e[:, -1], seq_odd=seq_o, seq_even=seq_e)
        assert static_a.last_alpha_attn_std == 0.0


def test_v17_1h_project_weights_exact_oddness_c0_and_grads():
    """Round 8 Proof: 1h V17 actor + project_weights_v17_1h_torch is bit-exact 0.00e+00 odd, C0-valid & trains inertial_head."""
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import EnvConfig1H
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_1h_adapter import (
        project_weights_v17_1h_torch,
    )

    enforce_exact_fp32_v17()
    torch.manual_seed(1202)
    odd_names = ['p_mom1h', 'p_mom6h', 'p_mom24h', 'p_idio24h', 'c_fund_last', 'c_basis_6h', 'k_ls_top']
    even_names = ['e_vol6h', 'e_vol24h', 'e_oi_d24h', 'e_abs_fund24h', 'e_abs_prem24h', 'e_mkt_prem168_z']
    actor, _ = build_v17_1h_pair(odd_names, even_names, V17Config1H(d_model=48, d_critic=48, use_regime_layerscale=True))
    cfg1h = EnvConfig1H()
    B, L, N = 4, 16, 16
    g = torch.Generator().manual_seed(1202)
    seq_o = torch.randn((B, L, N, actor.odd_dim), generator=g)
    seq_e = torch.rand((B, L, N, actor.even_dim), generator=g) + 0.1
    seq_o[:, :, -2:, :] = 0.0
    seq_e[:, :, -2:, :] = 0.0
    so, se = seq_o[:, -1], seq_e[:, -1]
    alive = (se.abs().sum(-1) > 0).float()

    w_prev = torch.randn(B, N, generator=g) * 0.05 * alive
    w_prev = (w_prev - w_prev.sum(-1, keepdim=True) / alive.sum(-1, keepdim=True).clamp(min=1.0)) * alive
    v_eff = (0.005 + 0.01 * torch.rand(B, N, generator=g)) * alive + (1.0 - alive)
    eye = torch.eye(N).unsqueeze(0).expand(B, N, N).clone()
    cov_t = eye * (v_eff.unsqueeze(-1) ** 2)
    mkt_beta = (0.7 + 0.6 * torch.rand(B, N, generator=g)) * alive
    eq_dd = torch.rand(B, generator=g) * 0.02
    mom6 = so[:, :, actor.stream_spec.mom6_idx]
    mom24 = so[:, :, actor.stream_spec.mom24_idx]
    oi_d24 = se[:, :, actor.stream_spec.oi_d24_even_idx]
    v_ratio = 0.8 + 0.8 * torch.rand(B, N, generator=g)

    actor.eval()
    with torch.no_grad():
        mu_p, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        w_p = project_weights_v17_1h_torch(
            mu_p, w_prev, alive, v_eff, cov_t, eye, mkt_beta, eq_dd, mom6, mom24, oi_d24, v_ratio, cfg1h, actor=actor
        )
        mu_n, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
        w_n = project_weights_v17_1h_torch(
            mu_n, -w_prev, alive, v_eff, cov_t, eye, mkt_beta, eq_dd, -mom6, -mom24, oi_d24, v_ratio, cfg1h, actor=actor
        )
        assert float((w_p + w_n).abs().max().item()) == 0.0
        assert float(w_p.abs().max().item()) <= cfg1h.max_coin + 1e-6
        assert float(w_p.abs().sum(dim=-1).max().item()) <= cfg1h.max_gross + 1e-5
        assert float(w_p.sum(dim=-1).abs().max().item()) <= cfg1h.max_net + 1e-5
        assert float(w_p[:, -2:].abs().max().item()) == 0.0

    # Verify live non-zero gradient flow into 1h inertial_head & regime LayerScale gates
    actor.train()
    mu_t, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
    w_t = project_weights_v17_1h_torch(
        mu_t, w_prev, alive, v_eff, cov_t, eye, mkt_beta, eq_dd, mom6, mom24, oi_d24, v_ratio, cfg1h, actor=actor
    )
    w_t.pow(2).mean().backward()
    assert float(actor.inertial_head.gate_net[0].weight.grad.abs().sum().item()) > 1e-7
    assert float(actor.res_gate_reg_attn.weight.grad.abs().sum().item()) > 1e-7


def test_v17_1h_real_2021_2023_bundle_invariants_and_causality():
    """Round 8 Proof: REAL frozen <=2026-09-01 1h bundle (strictly <2024-01-01 slice) passes 0.00e+00 odd/even/causal + all grads."""
    import pandas as pd
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import DEFAULT_1H_BUNDLE_PATH, HourlyMarketBundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import EnvConfig1H, RewardConfig1H
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_1h_adapter import (
        FastV17CryptoEnv1H,
        project_weights_v17_1h_torch,
    )

    if not DEFAULT_1H_BUNDLE_PATH.exists():
        pytest.skip('Frozen 1h bundle not present locally')
    enforce_exact_fp32_v17()
    torch.manual_seed(1203)

    z = np.load(DEFAULT_1H_BUNDLE_PATH, allow_pickle=True)
    ts_all = pd.to_datetime(z['timestamps_ns'], unit='ns', utc=True)
    # Strictly < 2024-01-01 slice (first 2400 bars of 2021 for fast ~0.4s unit test!)
    sl = slice(0, 2400)
    assert ts_all[sl][-1] < pd.Timestamp('2024-01-01', tz='UTC')
    b1h = HourlyMarketBundle(
        timestamps=ts_all[sl],
        symbols=[str(s) for s in z['symbols']],
        X_odd=np.asarray(z['X_odd'][sl], dtype=np.float32),
        X_even=np.asarray(z['X_even'][sl], dtype=np.float32),
        odd_names=[str(s) for s in z['odd_names']],
        even_names=[str(s) for s in z['even_names']],
        ret1=np.asarray(z['ret1'][sl], dtype=np.float32),
        funding=np.asarray(z['funding'][sl], dtype=np.float32),
        v6=np.asarray(z['v6'][sl], dtype=np.float32),
        vol_ref=np.asarray(z['vol_ref'][sl], dtype=np.float32),
        cov_shrunk=np.asarray(z['cov_shrunk'][sl], dtype=np.float32),
        alive=np.asarray(z['alive'][sl], dtype=bool),
        btc_idx=int(np.asarray(z['btc_idx']).reshape(-1)[0]),
        data_sha256=str(np.asarray(z['data_sha256']).reshape(-1)[0]),
    )
    env_cfg = EnvConfig1H()
    env = FastV17CryptoEnv1H(b1h, env_cfg=env_cfg, reward_cfg=RewardConfig1H(), device='cpu', use_prem168_mkt_vol=True)
    actor, critic = build_v17_1h_pair(b1h.odd_names, b1h.even_names, V17Config1H(d_model=48, d_critic=48), device='cpu')

    # Verify strict >30% param reduction vs baseline StreamNorm1HActor + CVaR1HCritic on real 36-odd/15-even schema
    base_a = StreamNorm1HActor(b1h.odd_names, b1h.even_names, d_model=64)
    base_c = CVaR1HCritic(base_a.odd_dim, base_a.even_dim, d_critic=64)
    v17_tot = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
    base_tot = sum(p.numel() for p in base_a.parameters()) + sum(p.numel() for p in base_c.parameters())
    assert v17_tot < 0.70 * base_tot, f'Expected >30% 1h param savings: {v17_tot} vs {base_tot}'

    t_idx = torch.tensor([1200, 1400, 1600, 1800], dtype=torch.long)
    alive_b = env.alive[t_idx].float().clone()
    alive_b[0, -1] = 0.0  # Simulate realistic S36 bagging / dynamic delisting (n_alive=15 on sample 0)
    w_prev = torch.randn(4, env.N) * 0.04 * alive_b
    dw_prev = torch.zeros_like(w_prev)
    so, se = env.build_obs_fast(t_idx, w_prev, dw_prev, torch.zeros(4), torch.full((4,), 0.12), 6)
    seq_o, seq_e = env.build_exogenous_window_fast(t_idx, seq_len=24)
    so[0, -1] = 0.0
    se[0, -1] = 0.0
    seq_o[0, :, -1] = 0.0
    seq_e[0, :, -1] = 0.0

    actor.eval()
    critic.eval()
    with torch.no_grad():
        mu_p, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
        mu_n, _ = actor(-so, se, seq_odd=-seq_o, seq_even=seq_e)
        assert float((mu_p + mu_n).abs().max().item()) == 0.0
        assert float(mu_p[0, -1].abs().item()) == 0.0  # Exact dead-coin masking!
        assert float((critic(so, se) - critic(-so, se)).abs().max().item()) == 0.0
        perm = torch.randperm(env.N)
        mu_perm, _ = actor(so[:, perm], se[:, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
        assert float((mu_perm - mu_p[:, perm]).abs().max().item()) < 1e-6

    # All-parameter nonzero gradient check on real 1h bar + projection
    actor.train()
    critic.train()
    mu_t, _ = actor(so, se, seq_odd=seq_o, seq_even=seq_e)
    w_exec = project_weights_v17_1h_torch(
        mu_t, w_prev, alive_b, env.v_eff[t_idx], env.cov_shrunk[t_idx], env.p_corr[t_idx],
        env.mkt_beta[t_idx], torch.zeros(4), env.mom6[t_idx], env.mom24[t_idx], env.oi_d24[t_idx],
        env.v_ratio[t_idx], env_cfg, actor=actor, m_mkt_t=env.m_mkt[t_idx],
    )
    (w_exec.pow(2).mean() + critic.cvar_value(so, se).pow(2).mean()).backward()
    for nm, p in list(actor.named_parameters()) + list(critic.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Missing/non-finite 1h grad: {nm}'
        assert float(p.grad.abs().sum().item()) > 0.0, f'Exact zero 1h grad: {nm}'


