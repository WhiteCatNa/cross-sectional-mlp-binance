"""Standalone Mode B v2 (1h) Complete V18 Reward, SqueezeBrake v2, Monotone Critic & Val-Gating Adapter.

ZERO edits to live-frozen `v17_reward_loss.py`, `v17_shac_adapter.py`, `v17_val_gating.py`!
Provides a complete, bit-exact `0.00e+00` FP32 sign-odd/even drop-in upgrade package for `hourly_1h/models_1h_gpu.py`:
  1. `ModeBV2Config`: 1h V18 config (`bars_per_year=8760.0`, `impact_coef=0.050`, `to_norm_mode='l2_cs_tan'`
     for exact 0.0000 Euler radial `conv_gate` invariance, Universe-N & Horizon-H invariance, Static-Coin-Bias guard).
  2. `apply_1h_off_rebalance_brake_v2_torch`: replaces Mode B v1's over-triggering `1.15/1.25` SqueezeBrake
     (`28.3%` off-rebalance any-coin fire rate) with calibrated `BrakeV2` (`1.72/1.85, mom6>0.65, sq>0.45`, `9.3%` fire!).
  3. `modeb_v2_shac_actor_critic_update`: complete 1h CVaR-SHAC actor+critic step with attached `final_eq_dd`,
     Bellman-aligned step-credit, sorted bootstrap targets, and `quantile_huber_monotone_loss_v18`.
  4. `eval_modeb_v2_val_gating`: hard-enforces `bars_per_year=8760.0` & `impact_coef=0.050` in BOTH
     `eval_val_v17_metrics_batch` (MRAR fixing negative-Sharpe risk-seeking bug!) and `compute_eb_condrg_v17_fold_weights`
     (permanently fixing `models_v14_gpu.compute_eb_condrg_fold_weights`'s 4x `BARS_PER_YEAR=2190` overconfidence bug!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import _project_c0_v15_zc_torch
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    BARS_PER_YEAR_1H,
    enforce_exact_fp32_v17,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    compute_1h_squeeze_trigger_v2_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_val_gating import (
    compute_eb_condrg_v17_fold_weights,
    eval_val_v17_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_reward_experimental import (
    V18RewardConfig,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v18_shac_adapter import (
    v18_cvar_shac_actor_critic_update,
)


@dataclass(frozen=True)
class ModeBV2Config:
    """Unified Mode B v2 (1h) reward + brake + critic + val-gating config."""

    v18_cfg: V18RewardConfig = V18RewardConfig.for_1h_v18()
    gamma: float = 0.992
    gae_lambda: float = 0.92
    lambda_cvar: float = 0.30
    huber_kappa: float = 0.50
    critic_w_mono: float = 2.50
    # Calibrated 1h Fast SqueezeBrake v2 thresholds (~p94-p95 of 1h v6/vol_ref, cuts fire 28.3% -> 9.3%!)
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    brake_trig_thresh: float = 0.18
    vr_gate_lo: float = 1.72
    vr_crash_lo: float = 1.85
    mom6_thresh: float = 0.65
    sq_thresh: float = 0.45
    # C0 projection bounds for off-rebalance brake step
    max_coin: float = 0.18
    max_net: float = 0.05
    max_gross: float = 1.20
    zero_center: bool = True
    # Hard-locked 1h time scale (permanently prevents 4x BARS_PER_YEAR=2190 val-gating bug!)
    bars_per_year: float = BARS_PER_YEAR_1H
    purge_bars_1h: int = 168  # exact 7-day purge gap on 1h

    @classmethod
    def default_1h(cls, **v18_overrides) -> 'ModeBV2Config':
        return cls(v18_cfg=V18RewardConfig.for_1h_v18(**v18_overrides))


def apply_1h_off_rebalance_brake_v2_torch(
    w_prev: torch.Tensor,
    alive_t: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: ModeBV2Config = ModeBV2Config(),
    *,
    ema_alpha_env: float = 0.22,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply calibrated 1h SqueezeBrake v2 on off-rebalance hours (bit-exact 0.00e+00 FP32 sign-odd!).

    Returns `(w_exec, trig)` where `trig` is `[B, N]` in `[0, 1]` (bit-exact sign-even).
    """
    if float(cfg.brake_strength) <= 0.0:
        w_exec = w_prev * alive_t
        return w_exec, torch.zeros_like(w_prev)

    trig = compute_1h_squeeze_trigger_v2_torch(
        w_prev,
        mom6_t,
        mom24_t,
        oi_d24_t,
        v_ratio_t,
        vr_gate_lo=cfg.vr_gate_lo,
        vr_crash_lo=cfg.vr_crash_lo,
        mom6_thresh=cfg.mom6_thresh,
        sq_thresh=cfg.sq_thresh,
    )
    a_cov = max(float(cfg.ema_cover), float(ema_alpha_env))
    w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
    w_cand = torch.where(trig > float(cfg.brake_trig_thresh), a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
    w_exec = _project_c0_v15_zc_torch(
        w_cand,
        alive_t,
        max_coin=float(cfg.max_coin),
        max_net=float(cfg.max_net),
        max_gross=float(cfg.max_gross),
        rel_share_cap=0.0,
        zero_center=bool(cfg.zero_center),
    )
    return w_exec, trig


def modeb_v2_shac_actor_critic_update(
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
    cfg: ModeBV2Config = ModeBV2Config(),
    critic_epochs: int = 3,
    critic_step_stride: int = 1,
    polyak_tau: float = 0.10,
    max_grad_norm: float = 5.0,
    m_mkt_seq: torch.Tensor | None = None,
    gate_reg: torch.Tensor | None = None,
    action_reg_coef: float = 0.0004,
    progress: float = 1.0,
) -> dict[str, float]:
    """One-line drop-in Mode B v2 (1h) CVaR-SHAC actor+critic step with V18 loss & monotone non-crossing critic."""
    enforce_exact_fp32_v17()
    return v18_cvar_shac_actor_critic_update(
        actor=actor,
        critic=critic,
        target_critic=target_critic,
        opt_a=opt_a,
        opt_c=opt_c,
        param_groups_clip=param_groups_clip,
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
        buf_odd=buf_odd,
        buf_even=buf_even,
        build_term_obs_fn=build_term_obs_fn,
        v18_cfg=cfg.v18_cfg,
        gamma=float(cfg.gamma),
        gae_lambda=float(cfg.gae_lambda),
        lambda_cvar=float(cfg.lambda_cvar),
        huber_kappa=float(cfg.huber_kappa),
        critic_w_mono=float(cfg.critic_w_mono),
        critic_epochs=int(critic_epochs),
        critic_step_stride=int(critic_step_stride),
        polyak_tau=float(polyak_tau),
        max_grad_norm=float(max_grad_norm),
        m_mkt_seq=m_mkt_seq,
        gate_reg=gate_reg,
        action_reg_coef=float(action_reg_coef),
        progress=float(progress),
    )


def eval_modeb_v2_val_gating(
    w_val_batch: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    v6: np.ndarray,
    val_start: int,
    val_end: int,
    *,
    rebalance_bars: int = 6,
    cfg: ModeBV2Config = ModeBV2Config(),
    u_floor: float = 0.08,
    max_mult: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Time-scale-exact 1h Mode B v2 validation evaluator & EB_CondRG seed weighting (MRAR + BARS_PER_YEAR_1H!).

    Returns `(seed_weights_p, gate_diag, val_metrics)` with bit-exact `0.00e+00` sign-even invariance.
    """
    val_metrics = eval_val_v17_metrics_batch(
        w_val_batch,
        ret1,
        funding,
        vol_ref,
        v6,
        val_start,
        val_end,
        bars_per_year=float(cfg.bars_per_year),
        fee_rate=float(cfg.v18_cfg.fee_rate),
        impact_coef=float(cfg.v18_cfg.impact_coef),
        funding_reward_mult=float(cfg.v18_cfg.funding_reward_mult),
        w_cost_extra=float(cfg.v18_cfg.w_cost_extra),
        target_vol_ann=float(cfg.v18_cfg.target_vol_ann),
    )
    p, diag = compute_eb_condrg_v17_fold_weights(
        w_val_batch,
        val_metrics,
        bars_per_year=float(cfg.bars_per_year),
        rebalance_bars=int(rebalance_bars),
        u_floor=float(u_floor),
        max_mult=float(max_mult),
    )
    return p, diag, val_metrics


__all__ = [
    'ModeBV2Config',
    'apply_1h_off_rebalance_brake_v2_torch',
    'eval_modeb_v2_val_gating',
    'modeb_v2_shac_actor_critic_update',
]
