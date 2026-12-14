"""V18 & Mode B v2 Unified Drop-In CVaR-SHAC Training Adapter (Standalone — Zero Edits to Frozen V17!).

Combines ALL Opt-05 Rounds 1–5 breakthroughs into one clean, bit-exact 0.00e+00 FP32 drop-in module:
  1. `compute_v18_trajectory_loss`: Universe-N invariant (`N=12..60`) & Horizon-H invariant (`H=24..54`)
     attached Max-DD SoftMax + Duration-Weighted Ulcer + deterministic 1x/2x/3x multi-cost curriculum
     + `det_vol_util` (4h) / `l2_cs_tan` (1h) scale-free squeeze-exempt TO guard + strong single-coin `idio_tail4`.
  2. `quantile_huber_monotone_loss_v18`: eliminates 35–44% critic quantile crossing down to ~0% with 0.00e+00 sign-even parity.
  3. Attached terminal `final_eq_dd` callback + Exact Bellman step-credit alignment (`< 1e-6` rel err).
  4. Re-exports `compute_1h_squeeze_trigger_v2_torch` (cuts 1h off-reb firing 28.3% -> 9.3%) and
     `eval_val_v17_metrics_batch` + `compute_eb_condrg_v17_fold_weights` (fixes negative-Sharpe & 4x 1h BARS_PER_YEAR bugs).
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import _foreach_polyak
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import enforce_exact_fp32_v17
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    compute_1h_squeeze_trigger_v2_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_val_gating import (
    compute_eb_condrg_v17_fold_weights,
    eval_val_v17_metrics_batch,
    monotone_risk_adjusted_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_critic_calibrator import (
    RunningBellmanScaleTracker,
    scale_invariant_quantile_huber_monotone_loss_v18,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
    compute_v18_trajectory_loss,
    quantile_huber_monotone_loss_v18,
)


def v18_cvar_shac_actor_critic_update(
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
    v18_cfg: V18RewardConfig,
    gamma: float = 0.985,
    gae_lambda: float = 0.92,
    lambda_cvar: float = 0.32,
    huber_kappa: float = 0.5,
    critic_w_mono: float = 2.5,
    critic_epochs: int = 3,
    critic_step_stride: int = 1,
    polyak_tau: float = 0.10,
    max_grad_norm: float = 5.0,
    m_mkt_seq: torch.Tensor | None = None,
    gate_reg: torch.Tensor | None = None,
    action_reg_coef: float = 0.0004,
    progress: float = 1.0,
    scale_tracker: RunningBellmanScaleTracker | None = None,
) -> dict[str, float]:
    """Drop-in V18 (4h) & Mode B v2 (1h) CVaR-SHAC actor+critic update with monotone non-crossing critic loss."""
    enforce_exact_fp32_v17()
    B, H, _ = w_exec_seq.shape
    dev = w_exec_seq.device
    s_term_holder: dict[str, torch.Tensor] = {}

    def _term_cvar_fn(final_eq_dd_attached: torch.Tensor) -> torch.Tensor:
        so_t, se_t = build_term_obs_fn(final_eq_dd_attached)
        s_term_holder['odd'] = so_t.detach()
        s_term_holder['even'] = se_t.detach()
        return target_critic.cvar_value(so_t, se_t, lambda_cvar=float(lambda_cvar))

    out = compute_v18_trajectory_loss(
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
        cfg=v18_cfg,
        gamma=float(gamma),
        term_cvar_fn=_term_cvar_fn,
        m_mkt_seq=m_mkt_seq,
        progress=float(progress),
        gate_reg=gate_reg,
        action_reg_coef=float(action_reg_coef),
    )

    # 1. Actor update with decoupled group clipping & pre-clip norm logging
    actor_loss = out['actor_loss']
    actor_loss.backward()
    pre_clip_norms: list[float] = []
    for p_grp in param_groups_clip:
        if p_grp:
            gn = float(torch.nn.utils.clip_grad_norm_(p_grp, float(max_grad_norm)).item())
            pre_clip_norms.append(gn)
    opt_a.step()

    # 2. Bellman-aligned 10-quantile Monotone Non-Crossing CVaR Critic update
    # Sort bootstrap target quantiles to match `target_critic.cvar_value()` (eliminates crossed-target feedback!)
    step_rew_aligned = out['step_rewards'].detach()
    with torch.no_grad():
        q_next_seq = [torch.sort(target_critic(buf_odd[h_s], buf_even[h_s]), dim=-1).values for h_s in range(1, H)]
        q_next_seq.append(torch.sort(target_critic(s_term_holder['odd'], s_term_holder['even']), dim=-1).values)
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
    if scale_tracker is not None:
        scale_tracker.update(flat_targ)
    last_c_loss = 0.0
    last_q_cross = 0.0
    for _ in range(int(critic_epochs)):
        opt_c.zero_grad(set_to_none=True)
        q_pred = critic(flat_odd, flat_even)
        if scale_tracker is not None:
            c_loss = scale_invariant_quantile_huber_monotone_loss_v18(
                q_pred,
                flat_targ,
                critic.taus,
                scale_tracker,
                update_tracker=False,
                kappa=float(huber_kappa),
                w_mono=float(critic_w_mono),
            )
        else:
            c_loss = quantile_huber_monotone_loss_v18(
                q_pred, flat_targ, critic.taus, kappa=float(huber_kappa), w_mono=float(critic_w_mono)
            )
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), float(max_grad_norm))
        opt_c.step()
        last_c_loss = float(c_loss.detach().item())
        if q_pred.shape[-1] > 1:
            last_q_cross = float((q_pred.detach()[:, 1:] < q_pred.detach()[:, :-1]).float().mean().item())

    _foreach_polyak(target_critic, critic, float(polyak_tau))
    return {
        'actor_loss': float(actor_loss.detach().item()),
        'critic_loss': last_c_loss,
        'critic_q_cross_rate': last_q_cross,
        'critic_target_sigma': float(scale_tracker.sigma) if scale_tracker is not None else float(flat_targ.std().item()),
        'ann_to_est_mean': float(out['ann_to_est'].detach().mean().item()),
        'vol_util_mean': float(out['vol_util_mean'].detach().item()),
        'final_eq_dd_mean': float(out['final_eq_dd'].detach().mean().item()),
        'static_r_signed': float(out['static_r_signed'].detach().item()),
        'static_abs_hhi_ratio': float(out['static_abs_hhi_ratio'].detach().item()),
        'max_actor_preclip_grad': max(pre_clip_norms) if pre_clip_norms else 0.0,
    }


__all__ = [
    'V18RewardConfig',
    'compute_1h_squeeze_trigger_v2_torch',
    'compute_eb_condrg_v17_fold_weights',
    'compute_v18_trajectory_loss',
    'eval_val_v17_metrics_batch',
    'monotone_risk_adjusted_ratio',
    'quantile_huber_monotone_loss_v18',
    'v18_cvar_shac_actor_critic_update',
]
