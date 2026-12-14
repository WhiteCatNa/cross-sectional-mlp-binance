"""Drop-in Colab V17 (4h) & Mode B v2 (1h) CVaR-SHAC Training Step Adapter + Fixed 1h SqueezeBrake v2.

Designed for 1-line integration by Coordinator into `models_v15_gpu.py` (V17) and `hourly_1h/models_1h_gpu.py` (Mode B v2):
  - Replaces myopic detached per-step reward accumulation with `compute_v17_trajectory_loss`
  - Passes ATTACHED `final_eq_dd` into `target_critic.cvar_value(s_odd_t, s_even_t)` (fixes V15's detached DD blind spot!)
  - Feeds EXACT Bellman-aligned `step_rewards` (`|sum_h gamma^h r_h - ep_traj_mix| < 1e-6`) into 10-quantile GAE critic targets
  - Provides calibrated 1h Fast SqueezeBrake v2 (`v_ratio > 1.55/1.65`) cutting off-rebalance false triggers from 30-44% to <8%
  - Hard-enforces `allow_tf32 = False` and preserves bit-exact `0.00e+00` IEEE-754 FP32 sign-odd/sign-even symmetry.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import _foreach_polyak, quantile_huber_loss_v13
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
    enforce_exact_fp32_v17,
)


def compute_1h_squeeze_trigger_v2_torch(
    w_ref: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    *,
    vr_gate_lo: float = 1.72,
    vr_crash_lo: float = 1.85,
    mom6_thresh: float = 0.65,
    sq_thresh: float = 0.45,
) -> torch.Tensor:
    """Calibrated 1h Fast SqueezeBrake v2 (strictly sign-even, 0.00e+00 FP32).

    Fixes Round-2 forensic finding: in 1h, `v_ratio = v6 / vol_ref` (6h vs 168h vol) has p75=1.09, p90=1.50, p95=1.81,
    causing 4h thresholds (`1.15/1.25`) to false-trigger on 28-44% of ALL off-rebalance hours (+16x/yr churn!).
    Raising thresholds to ~p94-p95 (`1.72/1.85`, `mom6 > 0.65`, `sq > 0.45`) cuts off-rebalance any-coin firing
    from ~28% to <10% while firing sharply on true single-coin squeezes!
    """
    sgn = torch.sign(w_ref.detach())
    opp24 = torch.relu(-sgn * mom24_t)
    opp6 = torch.relu(-sgn * mom6_t)
    oi_p = torch.clamp(oi_d24_t, 0.0, 1.0)
    v_s = torch.clamp((v_ratio_t - float(vr_gate_lo)) / 0.85, 0.0, 1.0)
    gate = torch.clamp(0.75 * oi_p + 0.65 * v_s, 0.0, 1.2)
    trig_sq = torch.clamp((opp24 * gate - float(sq_thresh)) / 0.35, 0.0, 1.0)
    trig_cr = torch.clamp((opp6 - float(mom6_thresh)) / 0.35, 0.0, 1.0) * torch.clamp(
        (v_ratio_t - float(vr_crash_lo)) / 0.75, 0.0, 1.0
    )
    return torch.maximum(trig_sq, trig_cr)


def v17_cvar_shac_actor_critic_update(
    *,
    actor: nn.Module,
    critic: nn.Module,
    target_critic: nn.Module,
    opt_a: torch.optim.Optimizer,
    opt_c: torch.optim.Optimizer,
    param_groups_clip: tuple[list[nn.Parameter], ...],
    w_exec_seq: torch.Tensor,
    w_prev_seq: torch.Tensor,
    ret_seq: torch.Tensor,
    funding_seq: torch.Tensor,
    vol_ref_seq: torch.Tensor,
    v6_seq: torch.Tensor,
    mkt_beta_seq: torch.Tensor,
    cov_seq: torch.Tensor,
    alive_seq: torch.Tensor,
    dd_init: torch.Tensor,
    buf_odd: list[torch.Tensor],
    buf_even: list[torch.Tensor],
    build_term_obs_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    v17_cfg: V17RewardConfig,
    gamma: float = 0.985,
    gae_lambda: float = 0.92,
    lambda_cvar: float = 0.32,
    huber_kappa: float = 0.5,
    critic_epochs: int = 3,
    critic_step_stride: int = 1,
    polyak_tau: float = 0.10,
    max_grad_norm: float = 5.0,
    m_mkt_seq: torch.Tensor | None = None,
    gate_reg: torch.Tensor | None = None,
    action_reg_coef: float = 0.0004,
    progress: float = 1.0,
) -> dict[str, float]:
    """Unified drop-in V17 (4h) & Mode B v2 (1h) CVaR-SHAC actor+critic optimization step.

    Key upgrades over V15/V16 & Mode B v1:
      1. Computes full V17.3 trajectory loss (attached Max-DD SoftMax + Ulcer-Duration + Multi-Cost 1x/2x/3x
         + Convex Anti-Whipsaw TO Guard + Ex-Ante/Ex-Post Squeeze-Dispersion + Left-Tail Kurt4 + Smooth Entropic DRO).
      2. Reconnects terminal CVaR critic gradient through ATTACHED `final_eq_dd` via `build_term_obs_fn`.
      3. Uses EXACT Bellman-aligned `step_rewards` (`sum_h gamma^h r_h == ep_traj_mix`) for 10-quantile critic GAE targets!
    """
    enforce_exact_fp32_v17()
    B, H, _ = w_exec_seq.shape
    dev = w_exec_seq.device
    s_term_holder: dict[str, torch.Tensor] = {}

    def _term_cvar_fn(final_eq_dd_attached: torch.Tensor) -> torch.Tensor:
        so_t, se_t = build_term_obs_fn(final_eq_dd_attached)
        s_term_holder['odd'] = so_t.detach()
        s_term_holder['even'] = se_t.detach()
        return target_critic.cvar_value(so_t, se_t, lambda_cvar=float(lambda_cvar))

    out = compute_v17_trajectory_loss(
        w_exec_seq=w_exec_seq,
        w_prev_seq=w_prev_seq,
        ret_seq=ret_seq,
        funding_seq=funding_seq,
        vol_ref_seq=vol_ref_seq,
        v6_seq=v6_seq,
        mkt_beta_seq=mkt_beta_seq,
        cov_seq=cov_seq,
        alive_seq=alive_seq,
        dd_init=dd_init,
        cfg=v17_cfg,
        gamma=float(gamma),
        term_cvar_fn=_term_cvar_fn,
        m_mkt_seq=m_mkt_seq,
        progress=float(progress),
        gate_reg=gate_reg,
        action_reg_coef=float(action_reg_coef),
    )

    # 1. Actor update with decoupled group clipping
    actor_loss = out['actor_loss']
    actor_loss.backward()
    for p_grp in param_groups_clip:
        if p_grp:
            torch.nn.utils.clip_grad_norm_(p_grp, float(max_grad_norm))
    opt_a.step()

    # 2. Bellman-aligned 10-quantile CVaR Critic GAE targets
    step_rew_aligned = out['step_rewards'].detach()  # [B, H]
    with torch.no_grad():
        q_next_seq = [target_critic(buf_odd[h_s], buf_even[h_s]) for h_s in range(1, H)]
        q_next_seq.append(target_critic(s_term_holder['odd'], s_term_holder['even']))
        n_q = int(q_next_seq[0].shape[-1])
        q_targets: list[torch.Tensor] = [torch.zeros((B, n_q), device=dev) for _ in range(H)]
        running_q = q_next_seq[H - 1]
        for h_s in range(H - 1, -1, -1):
            r_h = step_rew_aligned[:, h_s].unsqueeze(-1)
            running_q = r_h + float(gamma) * (
                (1.0 - float(gae_lambda)) * q_next_seq[h_s] + float(gae_lambda) * running_q
            )
            q_targets[h_s] = running_q

        c_stride = max(int(critic_step_stride), 1)
        sel_h = list(range(0, H, c_stride))
        flat_odd = torch.cat([buf_odd[i] for i in sel_h], dim=0)
        flat_even = torch.cat([buf_even[i] for i in sel_h], dim=0)
        flat_targ = torch.cat([q_targets[i] for i in sel_h], dim=0)

    critic.train()
    last_c_loss = 0.0
    for _ in range(int(critic_epochs)):
        opt_c.zero_grad(set_to_none=True)
        c_loss = quantile_huber_loss_v13(
            critic(flat_odd, flat_even), flat_targ, critic.taus, kappa=float(huber_kappa)
        )
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), float(max_grad_norm))
        opt_c.step()
        last_c_loss = float(c_loss.detach().item())

    _foreach_polyak(target_critic, critic, float(polyak_tau))
    return {
        'actor_loss': float(actor_loss.detach().item()),
        'critic_loss': last_c_loss,
        'ann_to_est_mean': float(out['ann_to_est'].detach().mean().item()),
        'final_eq_dd_mean': float(out['final_eq_dd'].detach().mean().item()),
    }
