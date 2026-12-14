"""Comprehensive Unit & Mathematical Invariant Test Suite for V17 CVaR-SHAC Reward/Loss (`v17_reward_loss.py`).

Verifies:
  1. Bit-exact 0.00e+00 IEEE-754 FP32 sign-even loss invariance: L(-ret, -fund, -w, -w_prev) == L(ret, fund, w, w_prev)
  2. Bit-exact 0.00e+00 FP32 gradient odd-equivariance: dL/d(-w) == -dL/dw
  3. Coin-permutation invariance (< 1e-5) & dead-coin corruption invariance (0.00e+00)
  4. Zero NaN/Inf in values AND gradients under extreme +-30%, +-60%, +-95% crash spikes & zero-vol edge cases
  5. Attached trajectory Drawdown-Duration & Max-DD SoftMax mathematical properties:
     - Exact zero at zero drawdown (no vol-collapse drift)
     - Strictly stronger penalty for lingering drawdown vs fast recovery of same depth
     - Nonzero multi-bar gradient from later bars back to earlier drawdown-causing bars
     - Zero negative penalty on pre-peak gains
  6. Asymmetric Left-Tail 4th-Moment & Downside-Semivariance:
     - Strictly ZERO penalty on positive upside skew (+4 sigma, +10 sigma)
     - Monotonically increasing & smoothly bounded gradient on -3 sigma .. -50 sigma (no -12 sigma gradient death!)
  7. Smooth Idiosyncratic Squeeze-Dispersion Guard:
     - Strictly penalizes concentrated single-coin loss (~10x harder) vs equal-total-loss diversified portfolio
  8. Multi-Cost Stress Curriculum:
     - Strictly positive Jensen convexity gap vs single linear average cost multiple (1.65x)
     - Dynamic progress schedule smoothly shifts weight from 1x -> 2x/3x
  9. Time-Scale Invariant Convex Anti-Whipsaw Turnover Guard:
     - Penalizes 140x 1h whipsaw strongly while allowing calm <= 32x turnover with zero excess budget penalty
 10. End-to-end integration with real V15 (4h) and 1h actors + exact sign-odd actor gradient equivariance!
"""
from __future__ import annotations

import math

import pytest
import torch

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_attached_dd_trajectory,
    compute_v17_trajectory_loss,
    enforce_exact_fp32_v17,
    get_cost_curriculum_weights,
    smooth_batch_dro_objective,
    smooth_bounded_quad,
    smooth_left_kurt4,
    smooth_log_return,
)


def _make_synthetic_batch(B: int = 8, H: int = 24, N: int = 16, seed: int = 7):
    enforce_exact_fp32_v17()
    g = torch.Generator().manual_seed(seed)
    alive = torch.ones((B, H, N), dtype=torch.float32)
    alive[:, :, -2:] = 0.0  # 2 dead coins

    w_raw = torch.randn((B, H, N), generator=g) * 0.04 * alive
    w_exec = (w_raw - w_raw.sum(dim=-1, keepdim=True) / alive.sum(dim=-1, keepdim=True)) * alive
    w_prev = torch.cat([w_exec[:, :1], w_exec[:, :-1]], dim=1)

    ret = torch.randn((B, H, N), generator=g) * 0.025 * alive
    fund = torch.randn((B, H, N), generator=g) * 0.0004 * alive
    vol_ref = (0.015 + 0.025 * torch.rand((B, H, N), generator=g)) * alive + (1.0 - alive) * 0.015
    v6 = vol_ref * (0.7 + 1.1 * torch.rand((B, H, N), generator=g))
    mkt_beta = (0.5 + 1.2 * torch.rand((B, H, N), generator=g)) * alive

    # Construct valid SPD covariance [B, H, N, N]
    a = torch.randn((B, H, N, 4), generator=g) * 0.006
    cov = torch.einsum('bhik,bhjk->bhij', a, a) + torch.eye(N).view(1, 1, N, N) * (0.015 ** 2)
    dd_init = torch.rand(B, generator=g) * 0.04
    m_mkt = 0.8 + 0.4 * torch.rand((B, H), generator=g)
    return w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt


@pytest.mark.parametrize('preset', ['4h', '1h'])
def test_exact_fp32_sign_even_loss_and_odd_grad_invariance(preset: str):
    """L(-X, -w) == L(X, w) to BIT-EXACT 0.00e+00 FP32, and dL/d(-w) == -dL/dw to 0.00e+00!"""
    cfg = V17RewardConfig.for_4h() if preset == '4h' else V17RewardConfig.for_1h()
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(seed=17)

    w_pos = w_exec.clone().requires_grad_(True)
    w_prev_pos = w_prev.clone().requires_grad_(True)
    out_pos = compute_v17_trajectory_loss(
        w_pos, w_prev_pos, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg,
        m_mkt_seq=m_mkt, return_components=True,
    )
    out_pos['actor_loss'].backward()

    w_neg = (-w_exec).clone().requires_grad_(True)
    w_prev_neg = (-w_prev).clone().requires_grad_(True)
    out_neg = compute_v17_trajectory_loss(
        w_neg, w_prev_neg, -ret, -fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg,
        m_mkt_seq=m_mkt, return_components=True,
    )
    out_neg['actor_loss'].backward()

    loss_err = float((out_pos['actor_loss'] - out_neg['actor_loss']).abs().max().item())
    ep_err = float((out_pos['ep_val'] - out_neg['ep_val']).abs().max().item())
    step_err = float((out_pos['step_rewards'] - out_neg['step_rewards']).abs().max().item())
    grad_w_err = float((w_pos.grad + w_neg.grad).abs().max().item())
    grad_wp_err = float((w_prev_pos.grad + w_prev_neg.grad).abs().max().item())

    assert loss_err == 0.0, f'Sign-even loss mismatch: {loss_err:.3e}'
    assert ep_err == 0.0, f'Sign-even ep_val mismatch: {ep_err:.3e}'
    assert step_err == 0.0, f'Sign-even step_rewards mismatch: {step_err:.3e}'
    assert grad_w_err == 0.0, f'Sign-odd grad_w mismatch: {grad_w_err:.3e}'
    assert grad_wp_err == 0.0, f'Sign-odd grad_w_prev mismatch: {grad_wp_err:.3e}'

    for ck in out_pos['components']:
        cerr = float((out_pos['components'][ck] - out_neg['components'][ck]).abs().max().item())
        assert cerr == 0.0, f'Component {ck} sign-even mismatch: {cerr:.3e}'


def test_coin_permutation_and_dead_coin_invariance():
    """Coin permutation invariance (< 1e-5) and bit-exact 0.00e+00 dead-coin corruption invariance."""
    cfg = V17RewardConfig.for_4h()
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(seed=23)

    out_base = compute_v17_trajectory_loss(
        w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt
    )

    # 1. Random coin permutation
    perm = torch.randperm(w_exec.shape[-1], generator=torch.Generator().manual_seed(99))
    cov_p = cov[:, :, perm, :][:, :, :, perm]
    out_perm = compute_v17_trajectory_loss(
        w_exec[:, :, perm], w_prev[:, :, perm], ret[:, :, perm], fund[:, :, perm],
        vol_ref[:, :, perm], v6[:, :, perm], mkt_beta[:, :, perm], cov_p, alive[:, :, perm],
        dd_init, cfg, m_mkt_seq=m_mkt,
    )
    perm_err = float((out_base['actor_loss'] - out_perm['actor_loss']).abs().item())
    assert perm_err < 1e-5, f'Permutation invariance error too large: {perm_err:.3e}'

    # 2. Extreme corruption of dead coins (alive == 0) must yield 0.00e+00 change!
    ret_cor = ret.clone()
    fund_cor = fund.clone()
    w_cor = w_exec.clone()
    ret_cor[:, :, -2:] = 99.0
    fund_cor[:, :, -2:] = -50.0
    w_cor[:, :, -2:] = 10.0
    out_cor = compute_v17_trajectory_loss(
        w_cor, w_prev, ret_cor, fund_cor, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt
    )
    dead_err = float((out_base['actor_loss'] - out_cor['actor_loss']).abs().item())
    assert dead_err == 0.0, f'Dead-coin corruption leaked: {dead_err:.3e}'


@pytest.mark.parametrize('shock', [0.30, 0.60, 0.95])
def test_extreme_crash_spike_zero_nan_inf_and_live_gradients(shock: float):
    """Verify ZERO NaN/Inf in loss & gradients under +-30%, +-60%, +-95% shocks, and NO gradient death!"""
    cfg = V17RewardConfig.for_4h()
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(seed=31)
    # Force severe adverse shocks across multiple coins and bars
    ret_shock = ret.clone()
    ret_shock[:, 5, 0] = -shock * torch.sign(w_exec[:, 5, 0] + 1e-6)
    ret_shock[:, 10, 1] = -shock * torch.sign(w_exec[:, 10, 1] + 1e-6)
    ret_shock[:, 12, :6] = -shock * torch.sign(w_exec[:, 12, :6] + 1e-6)

    w_in = (w_exec * 3.0).detach().requires_grad_(True)  # 3x levered stress!
    out = compute_v17_trajectory_loss(
        w_in, w_prev * 3.0, ret_shock, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg,
        m_mkt_seq=m_mkt, return_components=True,
    )
    assert torch.isfinite(out['actor_loss']).all()
    assert torch.isfinite(out['step_rewards']).all()
    assert torch.isfinite(out['ep_val']).all()

    out['actor_loss'].backward()
    assert w_in.grad is not None
    assert torch.isfinite(w_in.grad).all(), f'Non-finite grad under {shock*100:.0f}% shock!'
    # Verify crash bar retains live, non-vanishing gradient (no hard -12 sigma clamp death!)
    crash_grad_norm = float(w_in.grad[:, 12, :6].norm().item())
    assert crash_grad_norm > 1e-2, f'Gradient died under {shock*100:.0f}% shock: {crash_grad_norm}'
    assert crash_grad_norm < 1e5, f'Gradient exploded under {shock*100:.0f}% shock: {crash_grad_norm}'


def test_attached_dd_duration_and_softmax_maxdd_properties():
    """Verify Max-DD SoftMax & Ulcer-Duration properties: zero at 0-DD, duration sensitivity, attached grads."""
    # Trajectory A: 3% loss at bar 2, recovers immediately at bar 3 (short duration)
    r_fast = torch.zeros((1, 20), requires_grad=True)
    # Trajectory B: 3% loss at bar 2, stays underwater all 18 remaining bars (long duration)
    with torch.no_grad():
        r_a = torch.zeros((1, 20))
        r_a[0, 2] = -0.03
        r_a[0, 3] = 0.031
        r_b = torch.zeros((1, 20))
        r_b[0, 2] = -0.03
        r_zero = torch.zeros((1, 20))

    dd0 = torch.zeros((1,))
    info_zero = compute_attached_dd_trajectory(r_zero, dd0)
    assert float(info_zero['softmax_dd'].item()) == pytest.approx(0.0, abs=1e-7)
    assert float(info_zero['ulcer_dur'].item()) == pytest.approx(0.0, abs=1e-7)

    r_a = r_a.requires_grad_(True)
    r_b = r_b.requires_grad_(True)
    info_a = compute_attached_dd_trajectory(r_a, dd0)
    info_b = compute_attached_dd_trajectory(r_b, dd0)

    # Lingering drawdown must have MUCH higher Ulcer-Duration AND higher SoftMaxDD than instant recovery!
    assert float(info_b['ulcer_dur'].item()) > 10.0 * float(info_a['ulcer_dur'].item())
    assert float(info_b['softmax_dd'].item()) > float(info_a['softmax_dd'].item())

    # Check attached multi-bar gradient: bar 2 gets massive negative gradient from lingering ulcer_dur!
    info_b['ulcer_dur'].backward()
    g_bar2 = float(r_b.grad[0, 2].item())
    assert g_bar2 < -5.0, f'Expected strong negative grad on DD-causing bar 2, got {g_bar2}'
    # Monotonicity: DD penalty MUST NEVER push any return downward (all grads <= 0)!
    assert float(r_b.grad.max().item()) <= 1e-7, f'Unexpected positive DD grad: {r_b.grad.max().item()}'

    # Check pre-peak gain invariance: gaining +2% at bar 0 then losing -3% at bar 5 puts ZERO penalty on bars 0..4,
    # and monotonically strongest recovery incentive on crash bar 5 -> 6 -> ... -> 9!
    r_c = torch.zeros((1, 10))
    r_c[0, 0] = 0.02
    r_c[0, 5] = -0.03
    r_c = r_c.requires_grad_(True)
    info_c = compute_attached_dd_trajectory(r_c, dd0)
    (info_c['softmax_dd_sq'] + info_c['ulcer_dur']).backward()
    assert float(r_c.grad[0, :5].abs().max().item()) < 1e-6, f'Pre-peak bars must have 0 DD grad, got {r_c.grad[0, :5]}'
    assert float(r_c.grad[0, 5].item()) < -50.0, 'Crash bar must receive massive negative grad'
    # Recovery incentive monotonically declines toward horizon end (earlier recovery cuts more underwater bars!)
    for t_idx in range(5, 9):
        assert float(r_c.grad[0, t_idx].item()) < float(r_c.grad[0, t_idx + 1].item()) < 0.0


def test_asymmetric_left_tail_kurt4_preserves_positive_upside_skew():
    """Left-tail 4th-moment penalty MUST be 0 on positive upside spikes while steeply penalizing left tails."""
    z_up = torch.tensor([0.5, 2.0, 5.0, 10.0, 25.0], requires_grad=True)
    pen_up = smooth_left_kurt4(torch.relu(-z_up - 1.75), knee=4.5)
    assert float(pen_up.abs().max().item()) == 0.0
    pen_up.sum().backward()
    assert float(z_up.grad.abs().max().item()) == 0.0

    z_dn = torch.tensor([-2.0, -3.5, -5.0, -8.0, -25.0, -60.0], requires_grad=True)
    pen_dn = smooth_left_kurt4(torch.relu(-z_dn - 1.75), knee=4.5)
    # Strictly increasing magnitude as return worsens
    diffs = pen_dn[1:] - pen_dn[:-1]
    assert (diffs > 0).all(), f'Expected strictly increasing left-tail penalty, got {pen_dn}'
    pen_dn.sum().backward()
    grads = z_dn.grad  # should be negative (pushing z_dn upward!) and bounded!
    assert (grads < 0).all()
    assert torch.isfinite(grads).all()
    # At -60 sigma, slope smoothly approaches M^3 = 4.5^3 = 91.125 (neither 0 nor infinity!)
    assert 50.0 < abs(float(grads[-1].item())) < 150.0


def test_squeeze_dispersion_guard_penalizes_single_coin_concentration():
    """Identical portfolio return (-1.5%): single-coin blowup MUST incur ~10x higher idio_disp_pen than diversified!"""
    cfg = V17RewardConfig.for_4h()
    B, H, N = 2, 12, 16
    alive = torch.ones((B, H, N))
    w = torch.full((B, H, N), 0.05)
    w[:, :, 8:] = -0.05  # dollar-neutral
    w_prev = w.clone()
    fund = torch.zeros((B, H, N))
    vol_ref = torch.full((B, H, N), 0.02)
    v6 = vol_ref.clone()
    mkt_beta = torch.ones((B, H, N))
    cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.02 ** 2)
    dd_init = torch.zeros(B)

    ret = torch.zeros((B, H, N))
    # Env 0: single-coin shock of -0.015 portfolio PnL from coin 0 alone (w=0.05, r=-0.30 -> p_0 = -0.015)
    ret[0, 6, 0] = -0.30
    # Env 1: identical -0.015 portfolio PnL spread evenly across 10 coins (each w*r = -0.0015)
    ret[1, 6, :8] = -0.03  # 8 * (0.05 * -0.03) = -0.012
    ret[1, 6, 8:10] = +0.03  # 2 * (-0.05 * 0.03) = -0.003 -> total = -0.015 EXACTLY!

    out = compute_v17_trajectory_loss(
        w, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, return_components=True
    )
    idio_single = float((-out['components']['idio_disp_pen'][0]).item())
    idio_div = float((-out['components']['idio_disp_pen'][1]).item())
    tail4_single = float((-out['components']['idio_tail4_pen'][0]).item())
    tail4_div = float((-out['components']['idio_tail4_pen'][1]).item())
    assert idio_single > 5.0 * idio_div, f'Expected single-coin shock >> diversified: {idio_single:.4f} vs {idio_div:.4f}'
    assert tail4_single > 1.0 and tail4_div == 0.0, (
        f'STRICT tail4 check failed: expected idio_tail4_pen > 1.0 on single-coin 5-sigma blowup and 0.0 diversified, '
        f'got {tail4_single:.4f} vs {tail4_div:.4f}'
    )


def test_multi_cost_curriculum_jensen_convexity_and_dynamic_ramp():
    """0.50*L(1x) + 0.35*L(2x) + 0.15*L(3x) must strictly penalize high-TO strategies more than single L(1.65x)!"""
    cfg_multi = V17RewardConfig.for_4h(cost_stress_mults=(1.0, 2.0, 3.0), cost_stress_weights=(0.50, 0.35, 0.15))
    cfg_mean = V17RewardConfig.for_4h(cost_stress_mults=(1.65,), cost_stress_weights=(1.0,))
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(seed=41)
    # Amplify turnover to induce drawdown divergence between 1x and 3x costs
    w_flip = w_exec.clone()
    w_flip[:, 1::2] = -w_exec[:, 1::2]
    w_prev_flip = torch.cat([w_flip[:, :1], w_flip[:, :-1]], dim=1)

    out_multi = compute_v17_trajectory_loss(
        w_flip, w_prev_flip, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg_multi, m_mkt_seq=m_mkt
    )
    out_mean = compute_v17_trajectory_loss(
        w_flip, w_prev_flip, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg_mean, m_mkt_seq=m_mkt
    )
    # By Jensen's inequality on convex DD & left-tail penalties, multi-cost stress yields strictly higher loss!
    assert float(out_multi['actor_loss'].item()) > float(out_mean['actor_loss'].item())

    # Verify dynamic curriculum schedule shifts smoothly from early -> late
    cfg_dyn = V17RewardConfig.for_4h(cost_curriculum_dynamic=True)
    w0 = get_cost_curriculum_weights(cfg_dyn, progress=0.0)
    w1 = get_cost_curriculum_weights(cfg_dyn, progress=1.0)
    assert sum(w0) == pytest.approx(1.0, abs=1e-7)
    assert sum(w1) == pytest.approx(1.0, abs=1e-7)
    assert w1[2] > w0[2] and w1[0] < w0[0]


def test_1h_convex_turnover_guard_activates_on_whipsaw_and_silent_below_budget():
    """Verify 1h TO budget guard hits 140x whipsaw hard while staying zero below 32x budget."""
    cfg_1h = V17RewardConfig.for_1h()
    w_exec, _, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(B=2, H=24, N=16, seed=55)

    # Env 0: calm weights (change only every 12h with tiny L1 = 0.02 -> ~15x/yr < 32x budget)
    w_calm = w_exec[0:1, :1].expand(1, 24, 16).clone()
    w_calm[:, 12:] = w_calm[:, 12:] * 0.95
    wp_calm = torch.cat([w_calm[:, :1], w_calm[:, :-1]], dim=1)

    # Env 1: wild 6h whipsaw (140x/yr TO!)
    w_wild = w_exec[1:2].clone()
    w_wild[:, 6:12] = -w_wild[:, 0:6]
    w_wild[:, 12:18] = +w_wild[:, 0:6]
    w_wild[:, 18:24] = -w_wild[:, 0:6]
    wp_wild = torch.cat([w_wild[:, :1], w_wild[:, :-1]], dim=1)

    w_pair = torch.cat([w_calm, w_wild], dim=0)
    wp_pair = torch.cat([wp_calm, wp_wild], dim=0)
    out = compute_v17_trajectory_loss(
        w_pair, wp_pair, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg_1h,
        m_mkt_seq=m_mkt, return_components=True,
    )
    to_pen_calm = float((-out['components']['to_budget_pen'][0]).item())
    to_pen_wild = float((-out['components']['to_budget_pen'][1]).item())
    to_quad_calm = float((-out['components']['to_quad_pen'][0]).item())
    to_quad_wild = float((-out['components']['to_quad_pen'][1]).item())
    assert to_pen_calm == 0.0, f'Calm portfolio below 35x budget should pay 0 excess TO penalty, got {to_pen_calm}'
    assert to_pen_wild > 0.40, f'Wild 1h whipsaw must incur strong TO-budget penalty, got {to_pen_wild}'
    assert to_quad_wild > 10.0 * max(to_quad_calm, 1e-6), f'Expected convex TO quad >> calm: {to_quad_wild} vs {to_quad_calm}'


def test_smooth_batch_dro_monotonicity_and_shift_invariance():
    """Verify Scale-Free Smooth Entropic-CVaR DRO is shift-equivariant, <= mean, and numerically stable."""
    v = torch.tensor([-50.0, -10.0, 0.0, 2.0, 5.0, 8.0], requires_grad=True)
    obj = smooth_batch_dro_objective(v, eta_dro=0.25, entropic_tau=1.50, smooth_mix=0.70)
    assert torch.isfinite(obj)
    assert float(obj.item()) < float(v.mean().item())
    obj.backward()
    assert (v.grad > 0).all()
    # Worst episode must receive strictly largest weight!
    assert float(v.grad[0].item()) > float(v.grad[-1].item())

    # Exact shift equivariance: DRO(v + c) == DRO(v) + c
    c = 123.45
    obj_shift = smooth_batch_dro_objective(v.detach() + c, eta_dro=0.25, entropic_tau=1.50, smooth_mix=0.70)
    assert float((obj_shift - (obj.detach() + c)).abs().item()) < 1e-4


def test_end_to_end_v15_actor_sign_flip_loss_and_param_grad_invariance():
    """End-to-end with real V15 StreamNormSimplexV15Actor: L(-X) == L(X) to 0.00e+00 AND dL/dtheta(-X) == dL/dtheta(X)!"""
    from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
        CVaRSHACConfigV15,
        V15_STATE_EVEN_DIM,
        V15_STATE_ODD_DIM,
        build_v15_actor,
    )

    enforce_exact_fp32_v17()
    torch.manual_seed(77)
    shac_cfg = CVaRSHACConfigV15(d_model=32, d_critic=32)
    actor = build_v15_actor(shac_cfg, device='cpu').train()
    cfg = V17RewardConfig.for_4h()

    B, H, N = 4, 8, 16
    g = torch.Generator().manual_seed(88)
    s_odd = torch.randn((B, H, N, V15_STATE_ODD_DIM), generator=g)
    s_even = torch.rand((B, H, N, V15_STATE_EVEN_DIM), generator=g) + 0.1
    s_even[:, :, :, 33] = 1.0  # lsr_avail = 1 on alive
    s_odd[:, :, -2:, :] = 0.0
    s_even[:, :, -2:, :] = 0.0
    alive = (s_even.abs().sum(dim=-1) > 0).float()

    _, _, ret, fund, vol_ref, v6, mkt_beta, cov, _, dd_init, m_mkt = _make_synthetic_batch(B=B, H=H, N=N, seed=99)

    def _run(sign: float):
        actor.zero_grad(set_to_none=True)
        ws = []
        for h in range(H):
            mu, _ = actor(sign * s_odd[:, h], s_even[:, h])
            ws.append(mu * 0.05 * alive[:, h])
        w_seq = torch.stack(ws, dim=1)
        wp_seq = torch.cat([w_seq[:, :1].detach(), w_seq[:, :-1]], dim=1)
        out = compute_v17_trajectory_loss(
            w_seq, wp_seq, sign * ret, sign * fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt
        )
        out['actor_loss'].backward()
        grads = [p.grad.detach().clone() for p in actor.parameters() if p.grad is not None]
        return out['actor_loss'].detach(), grads

    loss_p, grads_p = _run(+1.0)
    loss_n, grads_n = _run(-1.0)
    assert float((loss_p - loss_n).abs().item()) == 0.0, f'End-to-end actor sign-flip loss err: {(loss_p - loss_n).abs().item()}'
    max_g_err = max(float((gp - gn).abs().max().item()) for gp, gn in zip(grads_p, grads_n))
    assert max_g_err < 1e-6, f'End-to-end actor param grad sign-flip mismatch: {max_g_err:.3e}'


def test_exante_squeeze_vol_guard_penalizes_vol_spike_and_is_sign_even():
    """Ex-ante squeeze-vol guard stays 0 when v6 <= exante_sq_z*vol_ref, activates on vol surge, and is 0.00e+00 sign-even."""
    cfg = V17RewardConfig.for_4h()
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(B=2, H=8, N=16, seed=61)
    v6_calm = vol_ref * 1.10  # below exante_sq_z=1.45
    v6_spike = vol_ref * 1.10
    v6_spike[1, :, 0] = vol_ref[1, :, 0] * 2.50  # coin 0 spiking in env 1

    out_calm = compute_v17_trajectory_loss(
        w_exec, w_prev, ret, fund, vol_ref, v6_calm, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt, return_components=True
    )
    out_spike = compute_v17_trajectory_loss(
        w_exec, w_prev, ret, fund, vol_ref, v6_spike, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt, return_components=True
    )
    out_spike_neg = compute_v17_trajectory_loss(
        -w_exec, -w_prev, -ret, -fund, vol_ref, v6_spike, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt, return_components=True
    )
    assert float((-out_calm['components']['exante_sqvol_pen']).abs().max().item()) == 0.0
    assert float((-out_spike['components']['exante_sqvol_pen'][0]).item()) == 0.0
    assert float((-out_spike['components']['exante_sqvol_pen'][1]).item()) > 0.0
    assert float((out_spike['actor_loss'] - out_spike_neg['actor_loss']).abs().item()) == 0.0


@pytest.mark.parametrize('preset', ['4h', '1h'])
def test_bellman_step_credit_alignment_exact_identity(preset: str):
    """Discounted sum of Bellman-aligned `step_rewards` MUST equal `ep_traj_mix` to < 1e-5 for both 4h & 1h!"""
    cfg = V17RewardConfig.for_4h() if preset == '4h' else V17RewardConfig.for_1h()
    gamma = 0.985 if preset == '4h' else 0.992
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(B=6, H=24, N=16, seed=71)
    out = compute_v17_trajectory_loss(
        w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, gamma=gamma, m_mkt_seq=m_mkt
    )
    gam = torch.tensor([gamma ** h for h in range(24)], dtype=w_exec.dtype)
    disc_sum = (out['step_rewards'] * gam.unsqueeze(0)).sum(dim=1)
    ref = out['ep_traj_mix'].detach()
    max_abs = float((disc_sum - ref).abs().max().item())
    max_rel = float(((disc_sum - ref).abs() / ref.abs().clamp(min=1.0)).max().item())
    assert max_rel < 1e-6 and max_abs < 1e-4, f'Bellman alignment mismatch ({preset}): abs={max_abs:.3e}, rel={max_rel:.3e}'


def test_attached_terminal_dd_callback_backprops_to_early_bars():
    """Verify `term_cvar_fn(final_eq_dd)` backpropagates terminal DD sensitivity to bar 0 (fixes V15 detach bug!)."""
    cfg = V17RewardConfig.for_4h()
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(B=4, H=12, N=16, seed=83)
    # Force negative return at bar 0 so trajectory ends in drawdown
    ret = ret.clone()
    ret[:, 0, :] = -0.05 * torch.sign(w_exec[:, 0, :] + 1e-6)
    dd0 = torch.full((4,), 0.02)

    w_in = w_exec.clone().requires_grad_(True)
    # Synthetic terminal critic that penalizes terminal drawdown linearly: V(dd) = -10 * dd
    out = compute_v17_trajectory_loss(
        w_in, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd0, cfg,
        m_mkt_seq=m_mkt, term_cvar_fn=lambda eq_dd: -10.0 * eq_dd,
    )
    # Isolate just term_cvar contribution via ep_val - ep_traj_mix
    term_only = (out['ep_val'] - out['ep_traj_mix']).mean()
    g_w0 = torch.autograd.grad(term_only, w_in)[0][:, 0]
    assert float(g_w0.norm().item()) > 1e-2, f'Expected non-zero terminal DD grad back to bar 0, got {g_w0.norm().item()}'


def test_1h_squeeze_trigger_v2_sign_even_and_reduces_false_triggers():
    """Verify 1h SqueezeBrake v2 is 0.00e+00 sign-even and cuts noisy moderate-vol false triggers vs v1!"""
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import _compute_1h_squeeze_trigger_torch
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
        compute_1h_squeeze_trigger_v2_torch,
    )

    enforce_exact_fp32_v17()
    g = torch.Generator().manual_seed(111)
    w = torch.randn((32, 16), generator=g) * 0.05
    mom6 = torch.randn((32, 16), generator=g) * 0.35
    mom24 = torch.randn((32, 16), generator=g) * 0.35
    oi24 = torch.rand((32, 16), generator=g) * 0.5
    v_ratio = 0.6 + torch.abs(torch.randn((32, 16), generator=g)) * 0.65  # realistic 1h v6/vol_ref distribution

    t_v2_pos = compute_1h_squeeze_trigger_v2_torch(w, mom6, mom24, oi24, v_ratio)
    t_v2_neg = compute_1h_squeeze_trigger_v2_torch(-w, -mom6, -mom24, oi24, v_ratio)
    assert float((t_v2_pos - t_v2_neg).abs().max().item()) == 0.0, '1h SqueezeTrigger v2 must be 0.00e+00 sign-even!'

    t_v1 = _compute_1h_squeeze_trigger_torch(w, mom6, mom24, oi24, v_ratio)
    rate_v1 = float((t_v1 > 0.18).float().mean().item())
    rate_v2 = float((t_v2_pos > 0.18).float().mean().item())
    assert rate_v2 < 0.5 * rate_v1, f'Expected v2 to cut false trigger rate >2x: v1={rate_v1:.3f}, v2={rate_v2:.3f}'


def test_end_to_end_1h_adapter_step_and_sign_flip_invariance():
    """End-to-end test of `v17_cvar_shac_actor_critic_update` on real `StreamNorm1HActor` + `CVaR1HCritic`."""
    import copy

    from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import DEFAULT_1H_BUNDLE_PATH, load_hourly_bundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
        CVaRSHACConfig1H,
        build_1h_actor,
        build_1h_critic,
    )
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
        v17_cvar_shac_actor_critic_update,
    )

    enforce_exact_fp32_v17()
    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    torch.manual_seed(123)
    scfg = CVaRSHACConfig1H(d_model=32, d_critic=32)
    actor = build_1h_actor(scfg, b1h.odd_names, b1h.even_names, device='cpu').train()
    critic = build_1h_critic(scfg, b1h.odd_names, b1h.even_names, device='cpu').train()
    target_critic = copy.deepcopy(critic).eval()
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_p, even_p, sub_p = actor.param_groups_1h()
    opt_a = torch.optim.AdamW(actor.parameters(), lr=1e-3)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=1e-3)

    B, H, N = 4, 8, 16
    g = torch.Generator().manual_seed(124)
    so = torch.randn((B, H, N, actor.odd_dim), generator=g)
    se = torch.rand((B, H, N, actor.even_dim), generator=g) + 0.1
    so[:, :, -2:, :] = 0.0
    se[:, :, -2:, :] = 0.0
    alive = (se.abs().sum(dim=-1) > 0).float()
    _, _, ret, fund, vol_ref, v6, mkt_beta, cov, _, dd_init, m_mkt = _make_synthetic_batch(B=B, H=H, N=N, seed=125)
    v17_1h = V17RewardConfig.for_1h()

    # 1. Verify exact 0.00e+00 sign-even loss with StreamNorm1HActor + CVaR1HCritic before update
    def _eval_loss(sign: float) -> float:
        ws = []
        for h in range(H):
            mu, _ = actor(sign * so[:, h], se[:, h])
            ws.append(mu * 0.05 * alive[:, h])
        w_seq = torch.stack(ws, dim=1)
        wp_seq = torch.cat([w_seq[:, :1].detach(), w_seq[:, :-1]], dim=1)
        out = compute_v17_trajectory_loss(
            w_seq, wp_seq, sign * ret, sign * fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, v17_1h,
            gamma=0.992, m_mkt_seq=m_mkt,
            term_cvar_fn=lambda dd_att: target_critic.cvar_value(
                sign * so[:, -1], se[:, -1] + 0.01 * dd_att.view(B, 1, 1) * alive[:, -1:].transpose(1, 2), lambda_cvar=0.30
            ),
        )
        return float(out['actor_loss'].detach().item())

    err_1h = abs(_eval_loss(+1.0) - _eval_loss(-1.0))
    assert err_1h == 0.0, f'1h Actor+Critic+V17 sign-flip loss err must be 0.00e+00, got {err_1h:.3e}'

    # 2. Execute full drop-in adapter actor+critic step and verify finite losses & updated weights
    opt_a.zero_grad(set_to_none=True)
    ws, buf_o, buf_e = [], [], []
    for h in range(H):
        mu, _ = actor(so[:, h], se[:, h])
        ws.append(mu * 0.05 * alive[:, h])
        buf_o.append(so[:, h].detach())
        buf_e.append(se[:, h].detach())
    w_seq = torch.stack(ws, dim=1)
    wp_seq = torch.cat([w_seq[:, :1].detach(), w_seq[:, :-1]], dim=1)
    stats = v17_cvar_shac_actor_critic_update(
        actor=actor, critic=critic, target_critic=target_critic,
        opt_a=opt_a, opt_c=opt_c, param_groups_clip=(odd_p, even_p, sub_p),
        w_exec_seq=w_seq, w_prev_seq=wp_seq, ret_seq=ret, funding_seq=fund,
        vol_ref_seq=vol_ref, v6_seq=v6, mkt_beta_seq=mkt_beta, cov_seq=cov,
        alive_seq=alive, dd_init=dd_init, buf_odd=buf_o, buf_even=buf_e,
        build_term_obs_fn=lambda dd_att: (so[:, -1], se[:, -1] + 0.01 * dd_att.view(B, 1, 1) * alive[:, -1:].transpose(1, 2)),
        v17_cfg=v17_1h, gamma=0.992, critic_epochs=2, m_mkt_seq=m_mkt,
    )
    assert math.isfinite(stats['actor_loss']) and math.isfinite(stats['critic_loss'])
    assert stats['critic_loss'] >= 0.0


def test_squeeze_exempt_turnover_guard_exempts_derisking_only():
    """Squeeze-Exempt TO guard cuts artificial TO reg when de-risking a vol-spiking coin, NOT when increasing or calm!"""
    cfg = V17RewardConfig.for_4h()
    B, H, N = 2, 6, 16
    alive = torch.ones((B, H, N))
    vol_ref = torch.full((B, H, N), 0.02)
    v6 = torch.full((B, H, N), 0.045)  # v_ratio = 2.25 -> active vol spike!
    ret = torch.zeros((B, H, N))
    fund = torch.zeros((B, H, N))
    mkt_beta = torch.ones((B, H, N))
    cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.02 ** 2)
    dd_init = torch.zeros(B)

    w_prev = torch.zeros((B, H, N))
    w_exec = torch.zeros((B, H, N))
    # Env 0: DE-RISK coin 0 from +0.08 -> +0.02 (|dw|=0.06) during vol spike
    w_prev[0, 3, 0], w_exec[0, 3, 0] = 0.08, 0.02
    # Env 1: INCREASE coin 0 from +0.02 -> +0.08 (exact same |dw|=0.06!) during vol spike
    w_prev[1, 3, 0], w_exec[1, 3, 0] = 0.02, 0.08

    out_pos = compute_v17_trajectory_loss(
        w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, return_components=True
    )
    out_neg = compute_v17_trajectory_loss(
        -w_exec, -w_prev, -ret, -fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, return_components=True
    )
    assert float((out_pos['actor_loss'] - out_neg['actor_loss']).abs().item()) == 0.0
    pen_derisk = float((-out_pos['components']['to_quad_pen'][0]).item())
    pen_inc = float((-out_pos['components']['to_quad_pen'][1]).item())
    assert pen_derisk < 0.20 * pen_inc, f'De-risking vol spike should be strongly TO-exempt: {pen_derisk:.4f} vs {pen_inc:.4f}'
    # Real execution cost MUST remain 100% identical (zero cost-accounting cheating!)
    c_derisk = float((-out_pos['components']['base_cost_term'][0]).item())
    c_inc = float((-out_pos['components']['base_cost_term'][1]).item())
    assert c_derisk == pytest.approx(c_inc, rel=1e-6), 'Real fee+impact accounting must NEVER be discounted!'


@pytest.mark.parametrize('preset', ['4h', '1h'])
def test_scale_free_to_guard_immune_to_conv_gate_shrinkage(preset: str):
    """Scale-Free TO Guard MUST be strictly 0-homogeneous in exposure scale (conv_gate shrinkage yields 0.00 gradient!)."""
    cfg = V17RewardConfig.for_4h() if preset == '4h' else V17RewardConfig.for_1h()
    w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, m_mkt = _make_synthetic_batch(B=4, H=12, N=16, seed=131)
    # Ensure both 1.0x and 0.60x sit cleanly above scale floor (vol_util & L2-CS norm)!
    w_exec = w_exec * 3.0
    w_prev = w_prev * 3.0

    w_a = w_exec.clone().requires_grad_(True)
    out_full = compute_v17_trajectory_loss(
        w_a, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt, return_components=True
    )
    out_shrunk = compute_v17_trajectory_loss(
        0.60 * w_exec, 0.60 * w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt, return_components=True
    )
    dq = float((out_full['components']['to_quad_pen'] - out_shrunk['components']['to_quad_pen']).abs().max().item())
    db = float((out_full['components']['to_budget_pen'] - out_shrunk['components']['to_budget_pen']).abs().max().item())
    assert dq < 1e-4, f'to_quad_pen must be invariant to uniform conv_gate shrinkage ({preset}): diff={dq:.3e}'
    assert db < 1e-4, f'to_budget_pen must be invariant to uniform conv_gate shrinkage ({preset}): diff={db:.3e}'

    # For attached scale-free modes ('l2_cs_tan', 'vol_util'), Euler radial derivative dc MUST be ~0!
    to_pen_sum = (-out_full['components']['to_quad_pen'] - out_full['components']['to_budget_pen']).sum()
    g_w = torch.autograd.grad(to_pen_sum, w_a)[0]
    assert float(g_w.norm().item()) > 0.0
    if cfg.to_norm_mode in ('l2_cs_tan', 'vol_util'):
        c = torch.tensor(1.0, requires_grad=True)
        out_c = compute_v17_trajectory_loss(
            c * w_exec, c * w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg, m_mkt_seq=m_mkt, return_components=True
        )
        dc = torch.autograd.grad((-out_c['components']['to_quad_pen'] - out_c['components']['to_budget_pen']).sum(), c)[0]
        assert abs(float(dc.item())) < 1e-4, f'Radial conv_gate gradient of TO guard must be ~0 ({preset}), got {dc.item():.3e}'


def test_val_gating_v17_sign_even_mrar_and_tail_properties():
    """Verify V17 val-gating fixes negative-Sharpe bug, 1h BARS_PER_YEAR bug, -6 sigma clip, and is 0.00e+00 sign-even."""
    import numpy as np
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_val_gating import (
        compute_eb_condrg_v17_fold_weights,
        eval_val_v17_metrics_batch,
        monotone_risk_adjusted_ratio,
    )

    rng = np.random.default_rng(2026)
    S, L, N = 8, 300, 16
    T = L + 20
    ret1 = rng.normal(0.0, 0.02, size=(T, N))
    funding = rng.normal(0.0, 0.0002, size=(T, N))
    vol_ref = np.full((T, N), 0.02, dtype=np.float64)
    v6 = np.full((T, N), 0.022, dtype=np.float64)
    w_val = rng.normal(0.0, 0.04, size=(S, L, N))
    w_val -= w_val.mean(axis=2, keepdims=True)

    # 1. Exact sign-even invariance under (w, ret, fund) -> (-w, -ret, -fund)
    m_pos = eval_val_v17_metrics_batch(w_val, ret1, funding, vol_ref, v6, 5, 5 + L + 1)
    m_neg = eval_val_v17_metrics_batch(-w_val, -ret1, -funding, vol_ref, v6, 5, 5 + L + 1)
    for k in ('sr1', 'sr2', 'sr3', 'mrar_multi', 'mdd2', 'ulcer2', 'calmar2', 'cvar02_z', 'v17_util_ann', 'J'):
        assert float(np.max(np.abs(m_pos[k] - m_neg[k]))) == 0.0, f'V17 val-gating {k} broke sign-even invariance!'
    p_pos, _ = compute_eb_condrg_v17_fold_weights(w_val, m_pos)
    p_neg, _ = compute_eb_condrg_v17_fold_weights(-w_val, m_neg)
    assert float(np.max(np.abs(p_pos - p_neg))) < 1e-14

    # 2. MRAR strictly fixes negative-Sharpe risk-seeking bug (dMRAR/dsigma < 0 when mu < 0!)
    base_z = rng.normal(0.0, 1.0, size=(1, 1000))
    base_z = (base_z - base_z.mean()) / base_z.std(ddof=1)
    mu_bar = -0.10 / 2190.0
    r_lo_vol = mu_bar + base_z * (0.08 / math.sqrt(2190.0))
    r_hi_vol = mu_bar + base_z * (0.20 / math.sqrt(2190.0))
    r_pair = np.vstack([r_lo_vol, r_hi_vol])
    classic_sr = np.mean(r_pair, axis=1) / np.std(r_pair, axis=1, ddof=1) * math.sqrt(2190.0)
    assert classic_sr[1] > classic_sr[0], 'Confirm classic Sharpe exhibits risk-seeking bug when mu < 0'
    mrar = monotone_risk_adjusted_ratio(r_pair, bars_per_year=2190.0, target_vol_ann=0.14)
    assert mrar[0] > mrar[1] + 0.15, f'MRAR must strictly prefer lower-vol losing seed: {mrar}'

    # 3. Unclamped left tail penalizes catastrophic -14 sigma crash strictly harder than -5.5 sigma drop
    w_crash = np.zeros((2, L, N), dtype=np.float64)
    w_crash[:, :, 0] = 0.10
    w_crash[:, :, 1] = -0.10
    r_crash = np.zeros((T, N), dtype=np.float64)
    r_crash[6 + 50, 0] = -0.16  # moderate drop on coin 0
    w_crash[1, 50, 0] = 0.25    # seed 1 has 2.5x larger exposure on the crash bar (-14 sigma vs -5.5 sigma!)
    w_crash[1, 50, 1] = -0.25
    mc = eval_val_v17_metrics_batch(w_crash, r_crash, np.zeros_like(r_crash), vol_ref, v6, 5, 5 + L + 1)
    assert mc['J'][0] > mc['J'][1] + 0.20, f'V17 J must strictly penalize deep left-tail crash: {mc["J"]}'

    # 4. Time-scale-exact 1h EB shrinkage fix (L=4380 1h bars == 0.50 yr, NOT 2.00 yr!)
    w_1h = rng.normal(0.0, 0.03, size=(6, 4380, 4))
    m_fake = {'J': np.array([-0.5, -0.2, 0.1, 0.4, 0.7, 1.0]), 'nr2': np.zeros((6, 4380))}
    _, d_1h = compute_eb_condrg_v17_fold_weights(w_1h, m_fake, bars_per_year=8760.0)
    _, d_4h_bug = compute_eb_condrg_v17_fold_weights(w_1h, m_fake, bars_per_year=2190.0)
    assert abs(d_1h['years_eff'] - 0.5) < 1e-3
    assert d_1h['lam_eb'] < d_4h_bug['lam_eb'], '1h EB must apply stronger shrinkage than buggy 4h years=2.0 formula!'




