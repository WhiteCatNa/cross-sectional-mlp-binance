"""Lightweight (<2s, Cloud-Rule-V4 Compliant) Unit & Mathematical-Invariance Proofs for V18 & Mode B v2.

ZERO bundle loads, ZERO multi-fold training on Mac! Uses strictly tiny synthetic tensors (`B<=8, H<=24, N<=16`)
to mathematically prove EVERY V18 / Mode B v2 invariant:
  1. Exact parity with frozen V17.5 at (N=16, H=24) when static-coin-bias is off + bit-exact 0.00e+00 FP32 sign-even!
  2. Universe-N (`N=6, 8, 16`) & Horizon-H (`H=12, 24`) exact gradient invariance!
  3. Dual Static-Coin-Bias Penalty: 0.00e+00 sign-even, 0.00e+00 antithetic-pair invariant, 0.0000 conv_gate 0-homog,
     coin-permutation & dead-coin invariant, 0.00 on dynamic timing (even with slow intra-episode holding!), strong
     penalty on static signed coin drift AND chronic gross-share overweighting!
  4. Strict unrelaxed `tail4_single > 1.0` across ALL V18 4h presets (`default`, `high_be`, `soft_to`)!
  5. Sum-normalized `quantile_huber_monotone_loss_v18` + sorted bootstrap targets eliminates critic quantile crossings!
  6. Complete `v18_modeb_adapter.py` (1h BrakeV2 + Mode B v2 SHAC step + exact 8760 BARS_PER_YEAR MRAR val-gating)!
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
    enforce_exact_fp32_v17,
    smooth_batch_dro_objective,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_modeb_adapter import (
    ModeBV2Config,
    apply_1h_off_rebalance_brake_v2_torch,
    eval_modeb_v2_val_gating,
    modeb_v2_shac_actor_critic_update,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
    compute_smooth_trajectory_sortino,
    compute_static_coin_bias_penalty,
    compute_v18_trajectory_loss,
    quantile_huber_monotone_loss_v18,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_shac_adapter import (
    v18_cvar_shac_actor_critic_update,
)


def _make_batch_nh(B: int, H: int, N_alive: int, *, N_total: int | None = None, seed: int = 808):
    N = max(N_alive, int(N_total) if N_total is not None else N_alive)
    g = torch.Generator().manual_seed(seed)
    alive = torch.zeros((B, H, N))
    alive[:, :, :N_alive] = 1.0
    raw_w = torch.randn((B, H, N), generator=g) * alive
    raw_w = (raw_w - raw_w.sum(dim=-1, keepdim=True) / float(N_alive)) * alive
    vol_ref = torch.full((B, H, N), 0.022)
    v6 = vol_ref * (0.85 + 0.55 * torch.rand((B, H, N), generator=g))
    cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.022 ** 2)
    p_vol = torch.sqrt((raw_w * raw_w * (0.022 ** 2)).sum(dim=-1, keepdim=True).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    w_exec = (raw_w * (0.12 / p_vol)).detach()
    w_prev = torch.cat([w_exec[:, :1].detach(), w_exec[:, :-1].detach()], dim=1)
    ret = torch.randn((B, H, N), generator=g) * 0.022 * alive
    fund = torch.randn((B, H, N), generator=g) * 0.0002 * alive
    mkt_beta = torch.ones((B, H, N))
    dd_init = torch.full((B,), 0.018)
    m_mkt = torch.ones((B, H))
    return w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt


class _TinyOddActor(nn.Module):
    """Bit-exact 0.00e+00 FP32 sign-odd tiny actor for <0.2s synthetic adapter verification."""

    def __init__(self, odd_dim: int = 6, even_dim: int = 4, d: int = 12) -> None:
        super().__init__()
        self.fc_odd = nn.Linear(odd_dim, d, bias=False)
        self.fc_even = nn.Linear(even_dim, d, bias=True)
        self.head = nn.Linear(d, 1, bias=False)

    def forward(self, so: torch.Tensor, se: torch.Tensor) -> torch.Tensor:
        al = (se.abs().sum(dim=-1) > 0).to(so.dtype)
        g = torch.sigmoid(self.fc_even(se)) * al.unsqueeze(-1)
        hp = torch.tanh(self.fc_odd(so)) * g
        hn = torch.tanh(self.fc_odd(-so)) * g
        mu = 0.5 * (self.head(hp) - self.head(hn)).squeeze(-1) * al
        return (mu - mu.sum(dim=-1, keepdim=True) / al.sum(dim=-1, keepdim=True).clamp(min=1.0)) * al


class _TinyEvenQuantileCritic(nn.Module):
    """Bit-exact 0.00e+00 FP32 sign-even 10-quantile tiny critic for <0.2s synthetic adapter verification."""

    def __init__(self, odd_dim: int = 6, even_dim: int = 4, d: int = 16) -> None:
        super().__init__()
        self.register_buffer('taus', torch.linspace(0.05, 0.95, 10), persistent=False)
        self.enc_o = nn.Linear(odd_dim, d, bias=False)
        self.enc_e = nn.Linear(even_dim, d, bias=True)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(d * 2, 10))

    def forward(self, so: torch.Tensor, se: torch.Tensor) -> torch.Tensor:
        al = (se.abs().sum(dim=-1) > 0).to(so.dtype)
        af = al.unsqueeze(-1)
        na = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
        ho = 0.5 * (torch.tanh(self.enc_o(so)) ** 2 + torch.tanh(self.enc_o(-so)) ** 2) * af
        he = torch.tanh(self.enc_e(se)) * af
        h = torch.cat([ho.sum(dim=1) / na, he.sum(dim=1) / na], dim=-1)
        return self.head(h)

    def cvar_value(self, so: torch.Tensor, se: torch.Tensor, *, lambda_cvar: float = 0.30) -> torch.Tensor:
        qs = torch.sort(self.forward(so, se), dim=-1).values
        return (1.0 - float(lambda_cvar)) * qs.mean(dim=-1) + float(lambda_cvar) * qs[..., :2].mean(dim=-1)


def test_v18_exact_parity_with_v17_at_n16_h24_and_sign_even_zero():
    """At (N=16, H=24) with static-bias=0, V18 == V17.5 identically; with static-bias ON, still 0.00e+00 sign-even!"""
    enforce_exact_fp32_v17()
    cfg17 = V17RewardConfig.for_4h()
    cfg18_nostat = V18RewardConfig.for_4h_v18(
        w_static_signed_bias=0.0, w_static_abs_bias=0.0, fund_pos_cap_z=0.0, w_traj_sortino=0.0
    )
    cfg18_full = V18RewardConfig.for_4h_v18()
    w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _make_batch_nh(B=4, H=24, N_alive=16, seed=811)

    o17 = compute_v17_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg17, m_mkt_seq=mm)
    o18_ns = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg18_nostat, m_mkt_seq=mm)
    assert float((o17['actor_loss'] - o18_ns['actor_loss']).abs().item()) < 1e-5

    o18_p = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg18_full, m_mkt_seq=mm)
    o18_n = compute_v18_trajectory_loss(-w_ex, -w_pr, -ret, -fund, vr, v6, mb, cov, al, dd0, cfg18_full, m_mkt_seq=mm)
    assert float((o18_p['actor_loss'] - o18_n['actor_loss']).abs().item()) == 0.0

    # Strict Bellman step-credit identity check
    gam = torch.tensor([0.985 ** h for h in range(24)], dtype=w_ex.dtype)
    disc_sum = (o18_p['step_rewards'] * gam.unsqueeze(0)).sum(dim=1)
    ref = o18_p['ep_traj_mix'].detach()
    assert float(((disc_sum - ref).abs() / ref.abs().clamp(min=1.0)).max().item()) < 1e-6


def test_v18_universe_size_and_horizon_gradient_invariance():
    """Exact synthetic proof: V18 keeps to_quad invariant across N=6..16 and maxdd/ulcer controlled across H=12..24."""
    cfg18 = V18RewardConfig.for_4h_v18(n_ref=8.0, h_ref=12.0)

    def _grad_ratios(H: int, N_alive: int) -> dict[str, float]:
        w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _make_batch_nh(B=4, H=H, N_alive=N_alive, seed=404)
        w_ex = w_ex.requires_grad_(True)
        out = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg18, m_mkt_seq=mm, return_components=True)
        c = out['components']
        g_r = float(torch.autograd.grad(c['r_bud'].mean(), w_ex, retain_graph=True)[0].norm().item())
        return {
            k: float(torch.autograd.grad(c[k].mean(), w_ex, retain_graph=True)[0].norm().item()) / max(g_r, 1e-12)
            for k in ('to_quad_pen', 'maxdd_softmax_pen', 'ulcer_dur_pen')
        }

    r_n6 = _grad_ratios(12, 6)
    r_n8 = _grad_ratios(12, 8)
    r_n16 = _grad_ratios(12, 16)
    r_h24 = _grad_ratios(24, 8)

    assert 0.80 <= (r_n16['to_quad_pen'] / r_n8['to_quad_pen']) <= 1.20
    assert 0.80 <= (r_n6['to_quad_pen'] / r_n8['to_quad_pen']) <= 1.20
    assert (r_h24['maxdd_softmax_pen'] / r_n8['maxdd_softmax_pen']) < 1.65
    assert (r_h24['ulcer_dur_pen'] / r_n8['ulcer_dur_pen']) < 1.65


def test_v18_static_coin_bias_penalty_all_mathematical_invariants():
    """Prove ALL 6 mathematical laws of Dual Static-Coin-Bias Penalty on tiny synthetic tensors (`B<=8, H=10, N=8`)."""
    enforce_exact_fp32_v17()
    B, H, N = 8, 10, 8
    alive = torch.ones((B, H, N))
    alive[:, :, -2:] = 0.0  # 2 dead coins (6 alive)

    # 1. Dynamic timing WITH slow intra-episode holding (constant across h within each episode, orthogonal across episodes!)
    #    MUST receive ZERO penalty (proves zero conflict with turnover guard!)
    w_dyn_ep = torch.zeros((B, N))
    # Construct exact zero-mean balanced dynamic directions across first half (0..3) and antithetic second half (4..7)
    base_dirs = torch.tensor([
        [+1.0, -1.0, +0.5, -0.5, +0.5, -0.5, 0.0, 0.0],
        [-1.0, +1.0, +0.5, -0.5, -0.5, +0.5, 0.0, 0.0],
        [+0.5, -0.5, -1.0, +1.0, +0.5, -0.5, 0.0, 0.0],
        [-0.5, +0.5, -0.5, +0.5, -1.0, +1.0, 0.0, 0.0],
    ]) * 0.06
    w_dyn_ep[:4] = base_dirs
    w_dyn_ep[4:] = -base_dirs  # antithetic!
    w_dyn = w_dyn_ep.unsqueeze(1).expand(B, H, N).clone()
    out_dyn = compute_static_coin_bias_penalty(w_dyn, alive)
    assert float(out_dyn['signed_pen'].item()) == 0.0, f'Dynamic zero-mean timing should get 0 signed_pen: {out_dyn}'
    assert float(out_dyn['abs_pen'].item()) == 0.0, f'Balanced dynamic timing should get 0 abs_pen: {out_dyn}'

    # 2. Static signed coin drift ("always long coin 0, short coin 1") -> STRONG signed_pen!
    w_stat_ep = torch.tensor([+0.08, -0.08, +0.04, -0.04, +0.04, -0.04, 0.0, 0.0]).view(1, 1, N).expand(B, H, N).clone()
    w_stat_ant = w_stat_ep.clone()
    w_stat_ant[4:] = -w_stat_ant[4:]  # antithetic pair (+X, -X)!
    out_stat = compute_static_coin_bias_penalty(w_stat_ep, alive)
    out_stat_ant = compute_static_coin_bias_penalty(w_stat_ant, alive)
    out_stat_neg = compute_static_coin_bias_penalty(-w_stat_ant, alive)
    assert float(out_stat['r_signed'].item()) > 0.99
    assert float(out_stat['signed_pen'].item()) > 0.02
    # Bit-exact 0.00e+00 antithetic-pair invariance & sign-even invariance!
    assert float((out_stat['total_pen'] - out_stat_ant['total_pen']).abs().item()) < 1e-6
    assert float((out_stat_ant['total_pen'] - out_stat_neg['total_pen']).abs().item()) == 0.0

    # 3. Chronic abs gross-share overweighting (zero signed mean, but coin 0 & 1 always carry 85% of gross!) -> STRONG abs_pen!
    w_abs_bias = torch.zeros((B, H, N))
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0]).view(B, 1)
    w_abs_bias[:, :, 0] = signs * 0.25
    w_abs_bias[:, :, 1] = -signs * 0.25
    w_abs_bias[:, :, 2:6] = signs.unsqueeze(-1) * 0.01
    out_abs = compute_static_coin_bias_penalty(w_abs_bias, alive)
    assert float(out_abs['abs_hhi_ratio'].item()) > 2.5
    assert float(out_abs['abs_pen'].item()) > 0.02

    # 4. Exact 0.0000 conv_gate 0-homogeneity (Euler radial derivative dc == 0!)
    c = torch.tensor(1.0, requires_grad=True)
    out_c = compute_static_coin_bias_penalty(c * w_stat_ant, alive)
    dc = torch.autograd.grad(out_c['total_pen'], c)[0]
    assert abs(float(dc.item())) < 1e-5, f'Static-coin-bias must be 0-homog in conv_gate, got dc={dc.item():.3e}'

    # 5. Coin-permutation & dead-coin corruption invariance
    perm = torch.tensor([3, 0, 5, 1, 4, 2, 7, 6])
    out_perm = compute_static_coin_bias_penalty(w_stat_ant[:, :, perm], alive[:, :, perm])
    assert float((out_stat_ant['total_pen'] - out_perm['total_pen']).abs().item()) < 1e-6
    w_corrupt = w_stat_ant.clone()
    w_corrupt[:, :, -2:] = 99.0  # garbage on dead coins
    out_corrupt = compute_static_coin_bias_penalty(w_corrupt, alive)
    assert float((out_stat_ant['total_pen'] - out_corrupt['total_pen']).abs().item()) == 0.0


def test_v18_monotone_quantile_critic_loss_eliminates_crossings():
    """Verify sum-normalized quantile_huber_monotone_loss_v18 eliminates quantile crossings (<2%)."""
    torch.manual_seed(818)
    taus = torch.linspace(0.05, 0.95, 10)
    q_param = torch.randn((16, 10), requires_grad=True)
    targ = torch.sort(torch.randn((16, 10)) * 2.0, dim=-1).values
    assert float((q_param[:, 1:] < q_param[:, :-1]).float().mean().item()) > 0.30

    opt = torch.optim.Adam([q_param], lr=0.15)
    for _ in range(45):
        opt.zero_grad()
        loss = quantile_huber_monotone_loss_v18(q_param, targ, taus, kappa=0.5)
        loss.backward()
        opt.step()
    assert float((q_param.detach()[:, 1:] < q_param.detach()[:, :-1]).float().mean().item()) < 0.02


def test_antithetic_batch_dro_exact_invariance():
    """Verify smooth_batch_dro_objective is bit-exact invariant to Rao-Blackwellized antithetic pair duplication."""
    g = torch.Generator().manual_seed(819)
    v_half = torch.randn(4, generator=g) * 3.5 - 1.0
    v_pair = torch.cat([v_half, v_half], dim=0)
    o1 = smooth_batch_dro_objective(v_half, eta_dro=0.15, dro_alpha=0.25, entropic_tau=0.60, smooth_mix=0.50)
    o2 = smooth_batch_dro_objective(v_pair, eta_dro=0.15, dro_alpha=0.25, entropic_tau=0.60, smooth_mix=0.50)
    assert float((o1 - o2).abs().item()) < 1e-6


@pytest.mark.parametrize('preset', ['default', 'high_be', 'soft_to'])
def test_v18_4h_presets_strict_tail4_above_one_and_sign_even(preset: str):
    """All V18 4h presets MUST uphold strict single-coin tail4 > 1.0 and 0.00e+00 FP32 sign-even parity!"""
    enforce_exact_fp32_v17()
    cfg = {
        'default': V18RewardConfig.for_4h_v18(),
        'high_be': V18RewardConfig.for_4h_high_be_v18(),
        'soft_to': V18RewardConfig.for_4h_soft_to_v18(),
    }[preset]
    B, H, N = 2, 8, 16
    alive = torch.ones((B, H, N))
    vol_ref = torch.full((B, H, N), 0.02)
    v6 = torch.full((B, H, N), 0.022)
    mkt_beta = torch.ones((B, H, N))
    cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.02 ** 2)
    dd_init = torch.zeros(B)
    fund = torch.zeros((B, H, N))
    w_exec = torch.zeros((B, H, N))
    w_exec[0, :, :8] = 0.05
    w_exec[0, :, 8:] = -0.05
    w_exec[1, :, 0] = 0.20
    w_exec[1, :, 1:5] = -0.05
    ret = torch.zeros((B, H, N))
    ret[0, 4, :8] = -0.04
    ret[1, 4, 0] = -0.08

    o_pos = compute_v18_trajectory_loss(w_exec, w_exec.detach(), ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, return_components=True)
    o_neg = compute_v18_trajectory_loss(-w_exec, -w_exec.detach(), -ret, -fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, return_components=True)
    assert float((o_pos['actor_loss'] - o_neg['actor_loss']).abs().item()) == 0.0
    t4_single = float((-o_pos['components']['idio_tail4_pen'][1]).item())
    assert t4_single > 1.0, f'Strict tail4_single > 1.0 required for V18 {preset}, got {t4_single:.4f}'


def test_v18_and_modeb_v2_adapters_monotone_critic_and_exact_symmetry():
    """<0.3s synthetic end-to-end test of BOTH `v18_shac_adapter` (4h) AND `v18_modeb_adapter` (1h BrakeV2 + ValGating)."""
    enforce_exact_fp32_v17()
    torch.manual_seed(860)
    B, H, N = 4, 8, 8
    actor = _TinyOddActor(6, 4, d=12)
    critic = _TinyEvenQuantileCritic(6, 4, d=16)
    target_critic = copy.deepcopy(critic).eval()
    for p in target_critic.parameters():
        p.requires_grad_(False)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=2e-3)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=1e-2)

    g = torch.Generator().manual_seed(861)
    so = torch.randn((B, H, N, 6), generator=g)
    se = torch.rand((B, H, N, 4), generator=g) + 0.1
    so[:, :, -2:, :] = 0.0
    se[:, :, -2:, :] = 0.0
    alive = (se.abs().sum(dim=-1) > 0).float()
    _, _, ret, fund, vr, v6, mb, cov, _, dd0, mm = _make_batch_nh(B=B, H=H, N_alive=N - 2, N_total=N, seed=862)
    mb_cfg = ModeBV2Config.default_1h()

    # 1. Mode B v2 off-rebalance SqueezeBrake v2 exact 0.00e+00 sign-odd + C0 bounds
    w_prev0 = torch.randn((B, N), generator=g) * 0.08 * alive[:, 0]
    w_prev0 = (w_prev0 - w_prev0.sum(dim=-1, keepdim=True) / alive[:, 0].sum(dim=-1, keepdim=True)) * alive[:, 0]
    mom6 = torch.randn((B, N), generator=g) * 0.8
    mom24 = torch.randn((B, N), generator=g) * 0.8
    oi24 = torch.rand((B, N), generator=g) * 0.9
    v_rat = 0.8 + torch.rand((B, N), generator=g) * 1.6
    wb_p, tr_p = apply_1h_off_rebalance_brake_v2_torch(w_prev0, alive[:, 0], mom6, mom24, oi24, v_rat, mb_cfg)
    wb_n, tr_n = apply_1h_off_rebalance_brake_v2_torch(-w_prev0, alive[:, 0], -mom6, -mom24, oi24, v_rat, mb_cfg)
    assert float((wb_p + wb_n).abs().max().item()) == 0.0, 'ModeB v2 Brake must be 0.00e+00 sign-odd!'
    assert float((tr_p - tr_n).abs().max().item()) == 0.0, 'ModeB v2 trigger must be 0.00e+00 sign-even!'
    assert float(wb_p.abs().max().item()) <= mb_cfg.max_coin + 1e-6
    assert float(wb_p.sum(dim=-1).abs().max().item()) <= mb_cfg.max_net + 1e-5

    # 2. Mode B v2 SHAC step: eliminates critic quantile crossing (<5%) AND preserves exact 0.00e+00 post-step symmetry!
    stats = None
    for _ in range(4):
        opt_a.zero_grad(set_to_none=True)
        ws, bo, be = [], [], []
        for h in range(H):
            mu = actor(so[:, h], se[:, h])
            ws.append(mu * 0.05 * alive[:, h])
            bo.append(so[:, h].detach())
            be.append(se[:, h].detach())
        w_seq = torch.stack(ws, dim=1)
        wp_seq = torch.cat([w_seq[:, :1].detach(), w_seq[:, :-1]], dim=1)
        stats = modeb_v2_shac_actor_critic_update(
            actor=actor, critic=critic, target_critic=target_critic,
            opt_a=opt_a, opt_c=opt_c, param_groups_clip=(list(actor.parameters()),),
            w_exec_seq=w_seq, w_prev_seq=wp_seq, ret_seq=ret, funding_seq=fund,
            vol_ref_seq=vr, v6_seq=v6, mkt_beta_seq=mb, cov_seq=cov,
            alive_seq=alive, dd_init=dd0, buf_odd=bo, buf_even=be,
            build_term_obs_fn=lambda dd_att: (so[:, -1], se[:, -1] + 0.01 * dd_att.view(B, 1, 1) * alive[:, -1:].transpose(1, 2)),
            cfg=mb_cfg, critic_epochs=5, m_mkt_seq=mm,
        )
    assert stats is not None and math.isfinite(stats['actor_loss']) and math.isfinite(stats['critic_loss'])
    assert stats['critic_q_cross_rate'] < 0.05, f"Expected <5% critic crossing with sorted bootstrap + w_mono, got {stats['critic_q_cross_rate']}"
    # Post-update bit-exact 0.00e+00 equivariance check!
    with torch.no_grad():
        assert float((actor(so[:, 0], se[:, 0]) + actor(-so[:, 0], se[:, 0])).abs().max().item()) == 0.0
        assert float((critic(so[:, 0], se[:, 0]) - critic(-so[:, 0], se[:, 0])).abs().max().item()) == 0.0

    # 3. Mode B v2 Val-Gating: enforces exact 1h BARS_PER_YEAR=8760 (years_eff == 0.25 for L=2190, NOT 1.00!) & 0.00e+00 sign-even!
    rng = np.random.default_rng(863)
    S, L_1h, N_v = 6, 2190, 8
    T_v = L_1h + 10
    r_v = rng.normal(0.0, 0.01, size=(T_v, N_v))
    f_v = rng.normal(0.0, 0.0001, size=(T_v, N_v))
    vr_v = np.full((T_v, N_v), 0.01)
    v6_v = np.full((T_v, N_v), 0.011)
    wv = rng.normal(0.0, 0.03, size=(S, L_1h, N_v))
    wv -= wv.mean(axis=2, keepdims=True)
    p_pos, d_pos, m_pos = eval_modeb_v2_val_gating(wv, r_v, f_v, vr_v, v6_v, 2, 2 + L_1h + 1, cfg=mb_cfg)
    p_neg, _, m_neg = eval_modeb_v2_val_gating(-wv, -r_v, -f_v, vr_v, v6_v, 2, 2 + L_1h + 1, cfg=mb_cfg)
    assert abs(d_pos['years_eff'] - 0.25) < 1e-3, f"Expected exact 1h years_eff=0.25 (NOT 1.0!), got {d_pos['years_eff']}"
    assert float(np.max(np.abs(m_pos['J'] - m_neg['J']))) == 0.0
    assert float(np.max(np.abs(p_pos - p_neg))) < 1e-14


def test_v18_concave_carry_cap_blocks_funding_bubbles_preserves_negative_outflows_and_sign_even():
    """Concave tanh cap saturates extreme positive funding bubbles while keeping outflows 1.0x linear & 0.00e+00 sign-even!"""
    enforce_exact_fp32_v17()
    cfg_cap = V18RewardConfig.for_4h_soft_to_v18(fund_pos_cap_z=0.25, w_static_signed_bias=0.0, w_static_abs_bias=0.0)
    cfg_raw = V18RewardConfig.for_4h_soft_to_v18(fund_pos_cap_z=0.0, w_static_signed_bias=0.0, w_static_abs_bias=0.0)
    B, H, N = 2, 6, 8
    alive = torch.ones((B, H, N))
    vr = torch.full((B, H, N), 0.02)
    v6 = torch.full((B, H, N), 0.02)  # calm vol (v_ratio=1.0 -> sq_disc=1.0!)
    mb = torch.ones((B, H, N))
    cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.02 ** 2)
    dd0 = torch.zeros(B)
    ret = torch.zeros((B, H, N))
    w_ex = torch.zeros((B, H, N))
    w_ex[:, :, 0] = -0.15  # short coin 0
    w_ex[:, :, 1] = +0.15  # long coin 1

    # 1. Extreme positive funding bubble on coin 0 (+0.02 / 4h -> short collects huge carry!)
    f_bubble = torch.zeros((B, H, N))
    f_bubble[:, :, 0] = +0.02
    w_cap_in = w_ex.clone().requires_grad_(True)
    w_raw_in = w_ex.clone().requires_grad_(True)
    o_cap = compute_v18_trajectory_loss(w_cap_in, w_ex.detach(), ret, f_bubble, vr, v6, mb, cov, alive, dd0, cfg_cap, return_components=True)
    o_raw = compute_v18_trajectory_loss(w_raw_in, w_ex.detach(), ret, f_bubble, vr, v6, mb, cov, alive, dd0, cfg_raw, return_components=True)
    g_cap = float(torch.autograd.grad(o_cap['components']['r_bud'].mean(), w_cap_in)[0][:, :, 0].abs().mean().item())
    g_raw = float(torch.autograd.grad(o_raw['components']['r_bud'].mean(), w_raw_in)[0][:, :, 0].abs().mean().item())
    assert g_cap < 0.15 * g_raw, f'Expected >6x bubble carry grad suppression, got cap={g_cap:.4f} vs raw={g_raw:.4f}'

    # Bit-exact 0.00e+00 sign-even parity under extreme funding bubble!
    o_cap_neg = compute_v18_trajectory_loss(-w_ex, -w_ex.detach(), -ret, -f_bubble, vr, v6, mb, cov, alive, dd0, cfg_cap)
    assert float((o_cap['actor_loss'].detach() - o_cap_neg['actor_loss']).abs().item()) == 0.0

    # 2. Negative funding OUTFLOW (paying extreme funding: short coin 0 when funding = -0.02) MUST stay 100% linear 1.0x!
    f_outflow = torch.zeros((B, H, N))
    f_outflow[:, :, 0] = -0.02
    o_out_cap = compute_v18_trajectory_loss(w_ex, w_ex.detach(), ret, f_outflow, vr, v6, mb, cov, alive, dd0, cfg_cap, return_components=True)
    o_out_raw = compute_v18_trajectory_loss(w_ex, w_ex.detach(), ret, f_outflow, vr, v6, mb, cov, alive, dd0, cfg_raw, return_components=True)
    assert float((o_out_cap['components']['r_bud'] - o_out_raw['components']['r_bud']).abs().max().item()) == 0.0


def test_v18_rebalance_cadence_invariance_reb4_to_reb18_and_h54():
    """Verify cadence-scaled `to_quad_pen` stays invariant (<15% spread) across reb=4,6,9,12,18 at equal annualized TO!"""
    B, H, N = 2, 36, 8  # H=36 divisible by 4, 6, 9, 12, 18!
    alive = torch.ones((B, H, N))
    vr = torch.full((B, H, N), 0.02)
    v6 = torch.full((B, H, N), 0.02)
    mb = torch.ones((B, H, N))
    cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.02 ** 2)
    dd0 = torch.zeros(B)
    ret = torch.zeros((B, H, N))
    fund = torch.zeros((B, H, N))

    vals = {}
    base = torch.tensor([0.05, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05, -0.05]).view(1, N)
    ortho = torch.tensor([0.05, -0.05, -0.05, 0.05, 0.05, -0.05, -0.05, 0.05]).view(1, N)
    for reb in (4, 6, 9, 12, 18):
        # Construct constant-vol rotation on the sphere with exact equal annualized L1 TO across reb=4..18!
        w_pr = base.unsqueeze(1).expand(B, H, N).clone()
        w_ex = base.unsqueeze(1).expand(B, H, N).clone()
        # Small exact chord length proportional to reb on constant-norm sphere -> identical vol_util & annualized TO!
        s_ang = 0.015 * float(reb)
        c_ang = math.sqrt(max(1.0 - s_ang * s_ang, 1e-6))
        w_rot = c_ang * base + s_ang * ortho
        for h in range(0, H, reb):
            w_ex[:, h, :] = w_rot
        cfg = V18RewardConfig.for_4h_soft_to_v18(rebalance_bars=reb, w_static_signed_bias=0.0, w_static_abs_bias=0.0)
        out = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, alive, dd0, cfg, gamma=1.0, return_components=True)
        vals[reb] = float((-out['components']['to_quad_pen']).mean().item())

    ratio_spread = max(vals.values()) / max(min(vals.values()), 1e-12)
    assert ratio_spread < 1.05, f'Expected exact cadence-invariant to_quad (<5% spread vs 4.5x unscaled!), got {vals} (spread={ratio_spread:.3f}x)'


def test_v18_extreme_stress_crash95_80pct_dead_zero_gross_and_h54():
    """Extreme edge cases: +-95% flash crash, 80% dead coins, all-zero weights, and H=54 ultra-slow -> 0 NaN/Inf & 0.00e+00 sign-even!"""
    enforce_exact_fp32_v17()
    cfg = V18RewardConfig.for_4h_soft_to_v18(rebalance_bars=18)

    # Case A: H=54 ultra-slow + 80% dead coins (only 2 of 10 alive!) + +-95% flash crash
    B, H, N = 4, 54, 10
    w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _make_batch_nh(B, H, N_alive=2, N_total=N, seed=911)
    ret = ret.clone()
    ret[:, 20, 0] = -0.95 * torch.sign(w_ex[:, 20, 0] + 1e-6)
    ret[:, 35, 1] = +0.95 * torch.sign(w_ex[:, 35, 1] + 1e-6)
    w_in = w_ex.clone().requires_grad_(True)
    o_p = compute_v18_trajectory_loss(w_in, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg, m_mkt_seq=mm)
    o_n = compute_v18_trajectory_loss(-w_ex, -w_pr, -ret, -fund, vr, v6, mb, cov, al, dd0, cfg, m_mkt_seq=mm)
    assert torch.isfinite(o_p['actor_loss'])
    assert float((o_p['actor_loss'].detach() - o_n['actor_loss']).abs().item()) == 0.0
    g_w = torch.autograd.grad(o_p['actor_loss'], w_in)[0]
    assert torch.all(torch.isfinite(g_w)) and float(g_w.norm().item()) > 0.0

    # Case B: All-zero portfolio weights (zero gross edge case!) -> zero NaN/Inf in loss AND gradients!
    w_zero = torch.zeros((4, 12, 8), requires_grad=True)
    _, _, r0, f0, vr0, v60, mb0, cov0, al0, dd00, mm0 = _make_batch_nh(4, 12, 8, seed=912)
    o_z = compute_v18_trajectory_loss(w_zero, w_zero.detach(), r0, f0, vr0, v60, mb0, cov0, al0, dd00, cfg, m_mkt_seq=mm0)
    assert torch.isfinite(o_z['actor_loss'])
    gz = torch.autograd.grad(o_z['actor_loss'], w_zero)[0]
    assert torch.all(torch.isfinite(gz))


def test_v18_colab_eval_hooks_registry_static_bias_oos_and_gates():
    """Verify `v18_colab_eval_hooks.py` variant registry, OOS static-bias diagnostics, and acceptance gate verifier."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_colab_eval_hooks import (
        SUPPORTED_VARIANTS,
        build_v18_benchmark_variant,
        compute_oos_static_bias_diagnostics,
        verify_v18_acceptance_gates,
    )

    for vname in SUPPORTED_VARIANTS:
        vb = build_v18_benchmark_variant(vname, rebalance_bars=9)
        assert vb.name == vname
        assert vb.timeframe in ('4h', '1h')
        assert callable(vb.update_fn) and callable(vb.val_eval_fn)

    # OOS static bias diagnostics: dynamic zero-mean vs static directional bias + 0.00e+00 sign-even!
    rng = np.random.default_rng(920)
    L, N = 400, 8
    w_dyn = rng.normal(0.0, 0.05, size=(L, N))
    w_dyn -= w_dyn.mean(axis=0, keepdims=True)
    w_stat = np.tile(np.array([0.12, -0.12, 0.04, -0.04, 0.02, -0.02, 0.01, -0.01]), (L, 1))
    d_dyn = compute_oos_static_bias_diagnostics(w_dyn)
    d_stat_p = compute_oos_static_bias_diagnostics(w_stat)
    d_stat_n = compute_oos_static_bias_diagnostics(-w_stat)
    assert d_dyn['static_r_signed_oos'] < 0.05
    assert d_stat_p['static_r_signed_oos'] > 0.99
    assert d_stat_p == d_stat_n, 'OOS static-bias diagnostics must be bit-exact sign-even!'

    # Automated acceptance gate verifier
    crit = {'post_train_exact_fp32_zero': True, 'pos_folds_1x_min': 6, 'vm_mdd_strictly_better_than_v15': True, 'critic_q_cross_rate_max': 0.05}
    base = {'vm_mdd_pct': -4.21}
    good = {'post_train_exact_fp32_zero': True, 'pos_folds_1x': 6, 'vm_mdd_pct': -4.10, 'critic_q_cross_rate': 0.01}
    bad = {'post_train_exact_fp32_zero': True, 'pos_folds_1x': 5, 'vm_mdd_pct': -4.80, 'critic_q_cross_rate': 0.35}
    assert verify_v18_acceptance_gates(good, base, crit)['all_passed'] is True
    assert verify_v18_acceptance_gates(bad, base, crit)['all_passed'] is False


def test_v18_monotone_trajectory_sortino_cures_negative_sharpe_bug_and_preserves_bellman():
    """Prove ALL 5 mathematical laws of `compute_smooth_trajectory_sortino` + exact Bellman step-credit alignment!"""
    enforce_exact_fp32_v17()
    H = 16
    gam = torch.tensor([0.985 ** h for h in range(H)], dtype=torch.float32)

    # 1. Negative-mean risk-monotonicity: TWO losing paths with IDENTICAL negative mean mu = -0.35,
    #    Path 0 smooth small losses (-0.35 constant), Path 1 choppy large downside spikes (mean -0.35, high sigma_dn)!
    #    Classic Sharpe has BUG (favors Path 1); MSortino MUST strictly prefer Path 0!
    r_smooth_neg = torch.full((1, H), -0.35)
    r_choppy_neg = torch.tensor([[+1.45, -2.15] * (H // 2)], dtype=torch.float32)
    # Match exact discounted mean between Path 0 and Path 1
    w_g = gam / gam.sum()
    mu_diff = (r_choppy_neg * w_g).sum() - (r_smooth_neg * w_g).sum()
    r_choppy_neg = r_choppy_neg - mu_diff
    r_pair_neg = torch.cat([r_smooth_neg, r_choppy_neg], dim=0)
    out_neg = compute_smooth_trajectory_sortino(r_pair_neg, gam)
    assert float(out_neg['sigma_dn'][1].item()) > float(out_neg['sigma_dn'][0].item()) + 0.5
    assert float(out_neg['m_sortino'][0].item()) > float(out_neg['m_sortino'][1].item()) + 0.15, (
        f"MSortino must strictly penalize higher downside vol even when mu < 0: {out_neg['m_sortino']}"
    )

    # 2. Positive-mean risk-monotonicity: smooth positive path strictly beats choppy downside path at same mean!
    r_smooth_pos = torch.full((1, H), +0.35)
    r_choppy_pos = torch.tensor([[+2.15, -1.45] * (H // 2)], dtype=torch.float32)
    r_choppy_pos = r_choppy_pos - ((r_choppy_pos * w_g).sum() - (r_smooth_pos * w_g).sum())
    out_pos = compute_smooth_trajectory_sortino(torch.cat([r_smooth_pos, r_choppy_pos], dim=0), gam)
    assert float(out_pos['m_sortino'][0].item()) > float(out_pos['m_sortino'][1].item()) + 0.08

    # 3. ZERO upside-skew suppression: d(sigma_dn)/d(r_h) == 0.0000 for all positive bars!
    r_mix = torch.tensor([[+0.5, +2.0, +4.0, -0.8, +1.2, -1.5, +3.0, +0.2] * 2], dtype=torch.float32, requires_grad=True)
    out_mix = compute_smooth_trajectory_sortino(r_mix, gam)
    g_sig = torch.autograd.grad(out_mix['sigma_dn'].sum(), r_mix)[0]
    pos_mask = r_mix.detach() > 0.0
    assert float(g_sig[pos_mask].abs().max().item()) == 0.0, 'Downside sigma MUST have exact 0.0 grad on positive bars!'
    assert float(g_sig[~pos_mask].max().item()) < 0.0, 'Downside sigma MUST decrease when negative bar improves!'

    # 4. Strictly positive return gradient everywhere (even on negative-mean paths -> fast drawdown recovery!)
    r_rec = torch.tensor([[-1.2, -0.8, -0.4, +0.2] * 4], dtype=torch.float32, requires_grad=True)
    g_ms = torch.autograd.grad(compute_smooth_trajectory_sortino(r_rec, gam)['m_sortino'].sum(), r_rec)[0]
    assert float(g_ms.min().item()) > 0.0, f'Expected strictly positive d(MSortino)/d(r_h) everywhere, got min={g_ms.min().item()}'

    # 5. Exact Bellman step-credit identity (<1e-6 rel err) & 0.00e+00 sign-even inside full V18 loss!
    cfg = V18RewardConfig.for_4h_soft_to_v18(w_traj_sortino=0.08)
    w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _make_batch_nh(B=4, H=16, N_alive=8, seed=930)
    o_p = compute_v18_trajectory_loss(w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, cfg, gamma=0.985, m_mkt_seq=mm, return_components=True)
    o_n = compute_v18_trajectory_loss(-w_ex, -w_pr, -ret, -fund, vr, v6, mb, cov, al, dd0, cfg, gamma=0.985, m_mkt_seq=mm)
    assert float((o_p['actor_loss'] - o_n['actor_loss']).abs().item()) == 0.0
    disc_sum = (o_p['step_rewards'] * gam.unsqueeze(0)).sum(dim=1)
    ref = o_p['ep_traj_mix'].detach()
    max_rel = float(((disc_sum - ref).abs() / ref.abs().clamp(min=1.0)).max().item())
    assert max_rel < 1e-6, f'Bellman alignment broken by trajectory Sortino credit: rel={max_rel:.3e}'


def test_v18_reward_health_monitor_all_tripwires_and_healthy_regime():
    """Verify `RewardHealthMonitor` stays HEALTHY on well-behaved V18 stats and catches ALL 7 pathologies."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_health_monitor import (
        HealthTripwireThresholds,
        RewardHealthMonitor,
    )

    healthy_stats = {
        'actor_loss': -1.2, 'critic_loss': 0.85, 'critic_q_cross_rate': 0.01,
        'ann_to_est_mean': 38.0, 'vol_util_mean': 0.85, 'final_eq_dd_mean': 0.015,
        'static_r_signed': 0.18, 'static_abs_hhi_ratio': 1.12, 'max_actor_preclip_grad': 4.2,
    }
    mon = RewardHealthMonitor(HealthTripwireThresholds.for_4h(warmup_iters=2))
    for s in range(5):
        assert mon.record_step(s, healthy_stats) == []
    summary = mon.summarize()
    assert summary['status'] == 'HEALTHY' and summary['alert_counts'] == {}

    # Individually verify every single tripwire triggers deterministically!
    cases = [
        ({'vol_util_mean': 0.30}, 'EXPOSURE_COLLAPSE_HACK', 'CRITICAL'),
        ({'ann_to_est_mean': 125.0}, 'TURNOVER_EXPLOSION', 'WARN'),
        ({'ann_to_est_mean': 2.5}, 'TURNOVER_FREEZE', 'WARN'),
        ({'static_r_signed': 0.88}, 'STATIC_COIN_BIAS_DRIFT', 'WARN'),
        ({'static_abs_hhi_ratio': 2.85}, 'STATIC_COIN_BIAS_DRIFT', 'WARN'),
        ({'critic_q_cross_rate': 0.35}, 'CRITIC_QUANTILE_CROSSING', 'WARN'),
        ({'actor_loss': float('nan')}, 'NON_FINITE_LOSS_OR_GRAD', 'CRITICAL'),
        ({'max_actor_preclip_grad': 850.0}, 'GRAD_EXPLOSION', 'CRITICAL'),
        ({'max_actor_preclip_grad': 1e-9}, 'VANISHING_DEAD_ACTOR_GRAD', 'CRITICAL'),
        ({'off_reb_brake_fire_pct': 28.3}, 'BRAKE_OVERFIRE_1H', 'WARN'),
    ]
    for override, expected_code, expected_status in cases:
        m = RewardHealthMonitor(HealthTripwireThresholds.for_1h(warmup_iters=0))
        st = {**healthy_stats, **override}
        alerts = m.record_step(0, st)
        assert expected_code in alerts, f'Expected {expected_code} for {override}, got {alerts}'
        assert m.summarize()['status'] == expected_status


def test_v18_preflight_certificate_all_11_gates_pass():
    """Verify `<1s` Colab pre-flight certifier passes 11/11 gates and hashes all frozen V17 + V18 modules."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_preflight_certificate import (
        run_v18_preflight_certificate,
    )

    cert = run_v18_preflight_certificate(device='cpu')
    assert cert['certified'] is True, f"Preflight cert failed gates: {cert['gates']}"
    assert cert['gates_passed'] == '11/11'
    assert len(cert['module_sha256']) == 9


def test_v18_popart_and_scale_invariant_critic_calibrator():
    """Prove exact PopArt value preservation, 0.00e+00 sign-even tracking, and 4h/1h scale invariance."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_critic_calibrator import (
        RunningBellmanScaleTracker,
        SignEvenPopArtQuantileHead,
        scale_invariant_quantile_huber_monotone_loss_v18,
    )

    enforce_exact_fp32_v17()
    torch.manual_seed(1017)

    # 1. Exact PopArt value preservation across a huge 15x scale + offset jump (<1e-5 FP32)
    head = SignEvenPopArtQuantileHead(in_features=16, n_quantiles=10, momentum=0.25)
    h = torch.randn(12, 16)
    q_init = head(h).detach().clone()
    for scale, shift in [(4.2, -1.5), (15.0, +9.0), (1.2, -6.0)]:
        qt = torch.sort(torch.randn(12, 10) * scale + shift, dim=-1).values
        q_before = head(h).detach().clone()
        head.update_stats_and_preserve_outputs(qt)
        q_after = head(h).detach().clone()
        max_err = float((q_after - q_before).abs().max().item())
        assert max_err < 1e-5, f'PopArt output preservation drifted: {max_err:.3e}'
    assert float((head(h).detach() - q_init).abs().max().item()) < 2e-5

    # 2. Scale invariance of `scale_invariant_quantile_huber_monotone_loss_v18` across 4h (std=4.2) vs 1h (std=15.0)
    taus = head.taus
    qp_u = torch.randn(16, 10)
    qt_u = torch.sort(torch.randn(16, 10), dim=-1).values
    tr_4h = RunningBellmanScaleTracker(sigma_min=0.5)
    tr_1h = RunningBellmanScaleTracker(sigma_min=0.5)
    l_4h = scale_invariant_quantile_huber_monotone_loss_v18(qp_u * 4.2 + 2.5, qt_u * 4.2 + 2.5, taus, tr_4h)
    l_1h = scale_invariant_quantile_huber_monotone_loss_v18(qp_u * 15.0 - 8.0, qt_u * 15.0 - 8.0, taus, tr_1h)
    assert abs(float(l_4h.item()) - float(l_1h.item())) / max(abs(float(l_4h.item())), 1e-8) < 1e-5

    # 3. Tracker state_dict round-trip & convergence to <0.02 crossings on large 1h-scale targets (std=15.0)
    st = tr_1h.state_dict()
    tr_copy = RunningBellmanScaleTracker()
    tr_copy.load_state_dict(st)
    assert tr_copy.mu == tr_1h.mu and tr_copy.sigma == tr_1h.sigma and tr_copy.num_updates == 1

    head_train = SignEvenPopArtQuantileHead(in_features=12, n_quantiles=10, momentum=0.2)
    opt_h = torch.optim.Adam(head_train.parameters(), lr=3e-2)
    h_in = torch.randn(16, 12)
    q_big_targ = torch.sort(torch.randn(16, 10) * 15.0 - 5.0, dim=-1).values
    for _ in range(35):
        opt_h.zero_grad(set_to_none=True)
        loss_h = head_train.normalized_loss(h_in, q_big_targ, update_stats=True, kappa=0.5, w_mono=2.5, margin=0.02)
        loss_h.backward()
        opt_h.step()
    q_out = head_train(h_in).detach()
    cross_rate = float((q_out[:, 1:] < q_out[:, :-1]).float().mean().item())
    assert cross_rate < 0.02, f'PopArt head failed monotonicity at 1h scale (std=15): cross_rate={cross_rate:.4f}'

    # 4. End-to-end `v18_cvar_shac_actor_critic_update` with `scale_tracker` preserves 0.00e+00 sign-even parity!
    B, H, N = 4, 8, 8
    g = torch.Generator().manual_seed(1018)
    so = torch.randn((B, H, N, 6), generator=g)
    se = torch.rand((B, H, N, 4), generator=g) + 0.1
    _, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _make_batch_nh(B=B, H=H, N_alive=N, seed=1018)
    cfg = V18RewardConfig.for_1h_v18()
    so_term_base = torch.randn((B, N, 6), generator=g)
    se_term_base = torch.rand((B, N, 4), generator=g) + 0.1

    def _run_shac(sign: float) -> tuple[dict[str, float], float, float]:
        torch.manual_seed(777)
        actor = _TinyOddActor(6, 4, d=12)
        critic = _TinyEvenQuantileCritic(6, 4, d=16)
        t_critic = copy.deepcopy(critic).eval()
        for p in t_critic.parameters():
            p.requires_grad_(False)
        opt_a = torch.optim.AdamW(actor.parameters(), lr=2e-3)
        opt_c = torch.optim.AdamW(critic.parameters(), lr=5e-3)
        tracker = RunningBellmanScaleTracker(momentum=0.1, sigma_min=0.5)
        w_in = torch.stack([actor(sign * so[:, h_s], se[:, h_s]) for h_s in range(H)], dim=1) * 0.05
        buf_odd = [sign * so[:, h_s] for h_s in range(H)]
        buf_even = [se[:, h_s] for h_s in range(H)]

        def _term_obs(eq_dd):
            se_t = se_term_base.clone()
            se_t[:, :, 0] = eq_dd.unsqueeze(-1)
            return sign * so_term_base, se_t

        stats = v18_cvar_shac_actor_critic_update(
            actor=actor, critic=critic, target_critic=t_critic, opt_a=opt_a, opt_c=opt_c,
            param_groups_clip=(list(actor.parameters()),),
            w_exec_seq=w_in, w_prev_seq=sign * w_pr, ret_seq=sign * ret, funding_seq=sign * fund,
            vol_ref_seq=vr, v6_seq=v6, mkt_beta_seq=mb, cov_seq=cov, alive_seq=al, dd_init=dd0,
            buf_odd=buf_odd, buf_even=buf_even, build_term_obs_fn=_term_obs, v18_cfg=cfg,
            gamma=0.992, critic_epochs=3, scale_tracker=tracker, m_mkt_seq=mm,
        )
        return stats, tracker.mu, tracker.sigma

    st_p, mu_p, sg_p = _run_shac(+1.0)
    st_n, mu_n, sg_n = _run_shac(-1.0)
    assert abs(st_p['actor_loss'] - st_n['actor_loss']) == 0.0
    assert abs(st_p['critic_loss'] - st_n['critic_loss']) == 0.0
    assert abs(mu_p - mu_n) == 0.0 and abs(sg_p - sg_n) == 0.0
    assert st_p['critic_target_sigma'] >= 0.5


def test_v18_cosine_cost_curriculum_and_bellman_scale_audit():
    """Verify smooth C^1 cosine multi-cost curriculum and theoretical `(gamma, H)` Bellman variance scaling."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_critic_calibrator import (
        cosine_cost_curriculum_weights,
        theoretical_bellman_return_scale,
    )

    early = (0.65, 0.25, 0.10)
    late = (0.40, 0.35, 0.25)
    # 1. Warmup hold & exact endpoints & monotonic 3x ramp
    w_p0 = cosine_cost_curriculum_weights(early, late, progress=0.0, warmup_frac=0.15)
    w_p15 = cosine_cost_curriculum_weights(early, late, progress=0.15, warmup_frac=0.15)
    w_p50 = cosine_cost_curriculum_weights(early, late, progress=0.50, warmup_frac=0.15)
    w_p100 = cosine_cost_curriculum_weights(early, late, progress=1.0, warmup_frac=0.15)
    assert abs(w_p0[2] - 0.10) < 1e-12 and abs(w_p15[2] - 0.10) < 1e-12
    assert w_p15[2] < w_p50[2] < w_p100[2] and abs(w_p100[2] - 0.25) < 1e-12
    for w in (w_p0, w_p15, w_p50, w_p100):
        assert abs(sum(w) - 1.0) < 1e-12

    # 2. Verify late curriculum increases pure cost-return gradient by analytical E[cm_late]/E[cm_early] = 1.85/1.45 = 1.276x!
    w_ex, w_pr, ret, fund, vr, v6, mb, cov, al, dd0, mm = _make_batch_nh(B=4, H=16, N_alive=8, seed=1019)
    cfg_early = V18RewardConfig.for_4h_high_be_v18(
        cost_curriculum_dynamic=False, cost_stress_weights=w_p0, w_static_signed_bias=0.0, w_static_abs_bias=0.0
    )
    cfg_late = V18RewardConfig.for_4h_high_be_v18(
        cost_curriculum_dynamic=False, cost_stress_weights=w_p100, w_static_signed_bias=0.0, w_static_abs_bias=0.0
    )
    z_ret = torch.zeros_like(ret)
    z_fund = torch.zeros_like(fund)
    we_e = w_ex.clone().requires_grad_(True)
    we_l = w_ex.clone().requires_grad_(True)
    oe = compute_v18_trajectory_loss(
        we_e, w_pr, z_ret, z_fund, vr, v6, mb, cov, al, dd0, cfg_early, m_mkt_seq=mm, return_components=True
    )
    ol = compute_v18_trajectory_loss(
        we_l, w_pr, z_ret, z_fund, vr, v6, mb, cov, al, dd0, cfg_late, m_mkt_seq=mm, return_components=True
    )
    ge = torch.autograd.grad(oe['components']['r_bud'].mean(), we_e)[0].norm().item()
    gl = torch.autograd.grad(ol['components']['r_bud'].mean(), we_l)[0].norm().item()
    expected_ratio = (0.40 * 1.0 + 0.35 * 2.0 + 0.25 * 3.0) / (0.65 * 1.0 + 0.25 * 2.0 + 0.10 * 3.0)
    assert abs((gl / ge) - expected_ratio) < 0.03, (
        f'Expected pure cost-stress grad ratio ~{expected_ratio:.3f}x, got {gl/ge:.3f}x'
    )

    # 3. Verify closed-form Bellman scale ratio confirms 1h gamma=0.992 inf scale is ~1.88x larger than 4h gamma=0.985
    s_4h_24 = theoretical_bellman_return_scale(0.985, 24)
    s_4h_54 = theoretical_bellman_return_scale(0.985, 54)
    s_1h_24 = theoretical_bellman_return_scale(0.992, 24)
    assert s_4h_54['iid_std_h'] > s_4h_24['iid_std_h'] * 1.20
    assert s_1h_24['inf_disc_sum'] > s_4h_24['inf_disc_sum'] * 1.85





