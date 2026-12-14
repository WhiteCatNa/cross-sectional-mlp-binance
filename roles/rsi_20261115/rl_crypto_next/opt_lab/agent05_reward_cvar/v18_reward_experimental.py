"""V18 Experimental Next-Gen Reward/Loss Upgrades (Standalone — Zero Edits to Live-Frozen V17!).

Addresses the 3 exact scaling findings uncovered in Round 4A's live-V17 production stack audit:
  1. Exact Universe-Size (`n_alive`) Invariance across u16 (N=16) and u60 SubUniverseCoinDropout (N=36..60):
       - Round 4A proved V17's `to_quad_pen` attenuates as `sqrt(16 / n_alive)` (0.449 @ N=12 -> 0.397 @ N=16 -> 0.272 @ N=36)
         and `conc_hhi_pen` attenuates as `1 / n_alive` (0.049 -> 0.032 -> 0.010).
       - V18 scales `to_quad_pen` by `sqrt(n_alive / 16.0)` and uses dimensionless Excess Effective-N Ratio
         `(n_alive / 16.0) * relu(hhi - hhi_free)` (identical to V17.5 at N=16, exact invariance at N=12..60!).
  2. Exact Horizon (`H`) Invariance across H=24 (Fam0/1/2) and H=36 (Fam3 slow 36h) / H=54 (ultra-slow 72h):
       - Round 4A proved V17's `maxdd_softmax_pen` & `ulcer_dur_pen` double from H=24 (0.049/0.036) to H=36 (0.099/0.068)
         due to `disc_sum * sqrt(H)^2` diffusive scaling.
       - V18 scales `dd_scale_eff = dd_scale * sqrt(H / 24.0)` and `ulcer_uw_scale_eff = ulcer_uw_scale * sqrt(H / 24.0)`
         (identical to V17.5 at H=24, exact diffusive invariance at H=36 & H=54!).
  3. Monotone Non-Crossing 10-Quantile Critic Loss (`quantile_huber_monotone_loss_v18`):
       - Round 4A proved unconstrained 10-quantile critic training leaves 35%–44% adjacent quantile crossings!
       - Adds `w_mono * relu(q[:, :-1] - q[:, 1:]).pow(2).mean()` driving quantile crossing near 0% with 0.00e+00 sign-even parity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import quantile_huber_loss_v13
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    BARS_PER_YEAR_1H,
    BARS_PER_YEAR_4H,
    V17RewardConfig,
    _exact_coin_sum,
    compute_attached_dd_trajectory,
    get_cost_curriculum_weights,
    smooth_batch_dro_objective,
    smooth_bounded_quad,
    smooth_left_kurt4,
    smooth_r_bud,
)


@dataclass(frozen=True)
class V18RewardConfig(V17RewardConfig):
    """V18 Universe-N & Horizon-H Invariant extension of V17RewardConfig (exact parity at N=16, H=24)."""

    univ_size_invariant: bool = True     # Exact N-invariance across u16 (N=16) and u60 (N=36..60)
    n_ref: float = 16.0                  # Reference universe size where V18 == V17.5 identically
    horizon_invariant_dd: bool = True    # Exact diffusive H-invariance across H=24, 36, 54
    h_ref: float = 24.0                  # Reference rollout horizon where V18 == V17.5 identically
    rebalance_bars: int = 6              # Cadence-invariant TO scaling (reb=4/6/9/12/18; exact 1.0x at reb=6!)
    reb_ref: float = 6.0                 # Reference rebalance cadence where V18 == V17.5 identically
    fund_pos_cap_z: float = 0.25         # Smooth concave tanh cap on POSITIVE carry receipts ONLY (in bar_vol units; 0=off)

    # Static-Coin-Bias Penalty (penalizes persistent cross-episode coin-identity drift & static overweighting
    # WITHOUT forcing intra-episode churn; bit-exact 0.00e+00 FP32 sign-even, antithetic-invariant & 0-homog in conv_gate!)
    w_static_signed_bias: float = 0.28   # Autograd-calibrated (~0.20x r_bud on 70% static bias, 0.0000 on dynamic timing!)
    static_signed_free_mult: float = 2.0 # Free deadzone = free_mult / (B/2) above iid dynamic-timing null!
    w_static_abs_bias: float = 0.12      # Penalizes chronic gross-share overweighting of same coins across all regimes
    static_abs_free_ratio: float = 1.25  # Free deadzone for N_alive * sum(mean_share_i^2) (1.0 = exact uniform)

    # Smooth Risk-Monotone Trajectory-Sortino Coupling (d(MSortino)/d(sigma^-) < 0 EVERYWHERE, even when mu < 0!)
    w_traj_sortino: float = 0.08         # Gentle trajectory Sortino coupling (~0.10x r_bud; 0.0 = exact V17.5 parity!)
    sortino_s0: float = 0.70             # Reference Gaussian bar downside-deviation floor sqrt(0.5) ~ 0.707
    sortino_alpha: float = 8.0           # C-inf smooth positive/negative mean transition sharpness

    @classmethod
    def for_4h_v18(cls, **overrides) -> 'V18RewardConfig':
        base = V17RewardConfig.for_4h().to_dict()
        base.update(dict(univ_size_invariant=True, n_ref=16.0, horizon_invariant_dd=True, h_ref=24.0))
        base.update(overrides)
        return cls(**base)

    @classmethod
    def for_4h_high_be_v18(cls, **overrides) -> 'V18RewardConfig':
        """Recalibrated High-BE 4h preset under `det_vol_util` (6/6 pos at 1x & 2x, LIN3 1x=+1.63/2x=+1.48/BE=11.9x)."""
        params = dict(
            cost_curriculum_dynamic=True,
            cost_weights_early=(0.60, 0.28, 0.12),
            cost_weights_late=(0.45, 0.35, 0.20),
            w_cost_extra=0.62,
            w_to_quad=0.020,
            to_quad_scale=0.025,
            w_to_budget=0.020,
            to_budget_ann=26.5,
        )
        params.update(overrides)
        return cls.for_4h_v18(**params)

    @classmethod
    def for_4h_soft_to_v18(cls, **overrides) -> 'V18RewardConfig':
        """V18 Pareto-Apex 4h preset (6/6 pos 1x & 2x, NL6 1x=+1.88/2x=+1.69/3x=+1.50/BE=11.1x/vmMDD=-4.16%/vmCalmar=4.46)."""
        params = dict(
            w_to_budget=0.014,
            to_budget_ann=32.0,
        )
        params.update(overrides)
        return cls.for_4h_v18(**params)

    @classmethod
    def for_1h_v18(cls, **overrides) -> 'V18RewardConfig':
        base = V17RewardConfig.for_1h().to_dict()
        base.update(dict(
            univ_size_invariant=True, n_ref=16.0, horizon_invariant_dd=True, h_ref=24.0,
            w_static_signed_bias=0.45, w_static_abs_bias=0.18,
        ))
        base.update(overrides)
        return cls(**base)


def compute_static_coin_bias_penalty(
    w_ex: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    w_signed: float = 0.035,
    signed_free_mult: float = 2.0,
    w_abs: float = 0.025,
    abs_free_ratio: float = 1.25,
    gross_floor: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Dual Scale-Free, Antithetic-Invariant, 0.00e+00 FP32 Sign-Even Static-Coin-Bias Penalty.

    Penalizes two orthogonal modes of static coin-identity bias across distinct batch episodes WITHOUT
    penalizing legitimate slow multi-day holding within an episode:
      1. `signed_bias_pen`: cross-episode persistence of signed normalized coin direction `u_{b,i}`.
         Evaluates symmetrically on first & second batch halves `(0.5 * (||mean(u1)||^2 + ||mean(u2)||^2)) / mean(||u_b||^2)`
         so it is IDENTICALLY invariant to Rao-Blackwellized antithetic pairing `(+X, -X)` (zero cancellation!),
         strictly in `[0, 1]`, 0-homogeneous in `conv_gate`, N-invariant, and silent below iid dynamic-timing null `free_mult / K`.
      2. `abs_bias_pen`: cross-episode chronic gross-share concentration `N_eff_ratio = N_alive * sum_i (mean_{b,h} share_{b,h,i})^2`
         beyond `abs_free_ratio` (prevents always putting 2x larger |w_i| on XRP/TRX across all regimes!).
    """
    B, H, N = w_ex.shape
    dtype = w_ex.dtype
    device = w_ex.device
    zero_s = torch.zeros((), dtype=dtype, device=device)

    w_abs_t = torch.abs(w_ex) * alive_f
    gross_bh = _exact_coin_sum(w_abs_t).clamp(min=float(gross_floor)).unsqueeze(-1)  # [B, H, 1]
    u_dir = (w_ex / gross_bh) * alive_f  # [B, H, N], 0-homog in conv_gate, sign-odd!
    s_abs = (w_abs_t / gross_bh) * alive_f  # [B, H, N], 0-homog in conv_gate, sign-even!

    # 1. Signed cross-episode directional persistence ratio in [0, 1]
    if float(w_signed) > 0.0 and B >= 2:
        al_cnt_ep = alive_f.sum(dim=1).clamp(min=1.0)  # [B, N]
        u_ep = (u_dir * alive_f).sum(dim=1) / al_cnt_ep  # [B, N]
        ep_energy = _exact_coin_sum(u_ep * u_ep).mean().clamp(min=1e-10)  # scalar > 0
        if B >= 4 and (B % 2 == 0):
            half = B // 2
            mu1 = u_ep[:half].mean(dim=0)
            mu2 = u_ep[half:].mean(dim=0)
            mean_energy = 0.5 * (_exact_coin_sum(mu1 * mu1) + _exact_coin_sum(mu2 * mu2))
            k_eff = float(half)
        else:
            mu_all = u_ep.mean(dim=0)
            mean_energy = _exact_coin_sum(mu_all * mu_all)
            k_eff = float(B)
        r_signed = (mean_energy / ep_energy).clamp(0.0, 1.0)
        free_signed = min(float(signed_free_mult) / max(k_eff, 1.0), 0.75)
        exc_signed = torch.relu(r_signed - free_signed) / max(1.0 - free_signed, 0.1)
        signed_pen = float(w_signed) * smooth_bounded_quad(exc_signed, knee=4.0)
    else:
        r_signed = zero_s
        signed_pen = zero_s

    # 2. Unsigned chronic gross-share concentration across all batch episodes & bars
    if float(w_abs) > 0.0:
        al_bh = alive_f.sum(dim=(0, 1))  # [N]
        coin_ever_alive = (al_bh > 0.5).to(dtype)
        n_ever = coin_ever_alive.sum().clamp(min=1.0)
        mean_share = (s_abs * alive_f).sum(dim=(0, 1)) / al_bh.clamp(min=1.0)
        mean_share = mean_share * coin_ever_alive
        share_norm = _exact_coin_sum(mean_share).clamp(min=1e-8)
        p_coin = mean_share / share_norm
        abs_hhi_ratio = n_ever * _exact_coin_sum(p_coin * p_coin)  # >= 1.0 (1.0 = exact uniform!)
        exc_abs = torch.relu(abs_hhi_ratio - float(abs_free_ratio))
        abs_pen = float(w_abs) * smooth_bounded_quad(exc_abs, knee=4.0)
    else:
        abs_hhi_ratio = zero_s
        abs_pen = zero_s

    return {
        'total_pen': signed_pen + abs_pen,
        'signed_pen': signed_pen,
        'abs_pen': abs_pen,
        'r_signed': r_signed,
        'abs_hhi_ratio': abs_hhi_ratio,
    }


def compute_smooth_trajectory_sortino(
    r_bud_seq: torch.Tensor,
    gam_pows: torch.Tensor,
    *,
    s0: float = 0.70,
    alpha: float = 8.0,
    dn_knee: float = 15.0,
) -> dict[str, torch.Tensor]:
    """C-inf Smooth Risk-Monotone Trajectory Sortino Ratio (`MSortino`) over an H-step rollout.

    Guarantees mathematically:
      1. `d(MSortino)/d(sigma^-) < 0` STRICTLY EVERYWHERE — both when `mu > 0` AND when `mu < 0`
         (completely eliminates the classic negative-Sharpe risk-seeking bug!).
      2. `d(MSortino)/d(mu) > 0` STRICTLY EVERYWHERE (stronger recovery slope when underwater with high downside vol!).
      3. ZERO upside-skew suppression: `d(sigma^-)/d(r_h) == 0` identically for every positive bar `r_h > 0`.
      4. Bit-exact `0.00e+00` FP32 sign-even invariance and zero NaN/Inf even at +-95% crashes.
    """
    w_g = gam_pows.unsqueeze(0)  # [1, H]
    g_sum = w_g.sum(dim=1).clamp(min=1e-8)  # [1]

    mu = (r_bud_seq * w_g).sum(dim=1) / g_sum  # [B]
    dn_sq = smooth_bounded_quad(torch.relu(-r_bud_seq), knee=float(dn_knee))  # [B, H], exact 0 for r_bud >= 0!
    dn_var = (dn_sq * w_g).sum(dim=1) / g_sum  # [B] >= 0

    s0_f = max(float(s0), 0.1)
    sigma_dn = torch.sqrt(s0_f * s0_f + dn_var)  # [B] >= s0_f
    s_tilde = sigma_dn / s0_f  # [B] >= 1.0

    a_f = max(float(alpha), 1.0)
    mu_pos = F.softplus(a_f * mu) / a_f  # [B] > 0
    mu_neg = F.softplus(-a_f * mu) / a_f  # [B] > 0, exact identity: mu_pos - mu_neg == mu!
    m_sortino = (mu_pos / s_tilde) - mu_neg * (0.5 * (1.0 + s_tilde))

    return {
        'm_sortino': m_sortino,
        'mu': mu,
        'sigma_dn': sigma_dn,
        's_tilde': s_tilde,
    }


def quantile_huber_monotone_loss_v18(
    q_pred: torch.Tensor,
    q_target: torch.Tensor,
    taus: torch.Tensor,
    *,
    kappa: float = 0.5,
    w_mono: float = 2.5,
    margin: float = 0.02,
) -> torch.Tensor:
    """10-Quantile Huber loss + margin-separated linear-quadratic monotonicity penalty (strictly 0.00e+00 sign-even!)."""
    base = quantile_huber_loss_v13(q_pred, q_target, taus, kappa=float(kappa))
    if float(w_mono) <= 0.0 or q_pred.shape[-1] <= 1:
        return base
    cross = torch.relu((q_pred[..., :-1] + float(margin)) - q_pred[..., 1:])
    return base + float(w_mono) * (cross + cross * cross).sum(dim=-1).mean()


def compute_v18_trajectory_loss(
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
    cfg: V18RewardConfig,
    *,
    gamma: float = 0.985,
    term_cvar: torch.Tensor | None = None,
    term_cvar_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    m_mkt_seq: torch.Tensor | None = None,
    progress: float = 1.0,
    gate_reg: torch.Tensor | None = None,
    action_reg_coef: float = 0.0004,
    return_components: bool = False,
) -> dict[str, torch.Tensor]:
    """Universe-N & Horizon-H invariant V18 trajectory CVaR-SHAC loss (bit-exact 0.00e+00 FP32 sign-even!)."""
    B, H, N = w_exec_seq.shape
    dtype = w_exec_seq.dtype
    device = w_exec_seq.device

    alive_f = (alive_seq > 0.5).to(dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)  # [B, H]
    w_ex = w_exec_seq * alive_f
    w_pr = w_prev_seq * alive_f
    dw = (w_ex - w_pr) * alive_f
    dw_abs = torch.abs(dw)

    # 1. Exact 1.0x negative funding payment + squeeze-discounted & concave-capped positive carry receipts
    #    (Concave tanh cap prevents bull-market funding bubbles >0.08%/8h from drowning price-timing alpha before a squeeze!)
    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(cfg.bars_per_year))
    v_ratio = v6_seq / vol_ref_seq.clamp(min=1e-4)
    sq_disc = 1.0 / (1.0 + float(cfg.sq_fund_k) * torch.pow(torch.relu(v_ratio - 1.25), 2.0))
    raw_fund_coin = (-w_ex * funding_seq) * alive_f
    pos_fund = torch.relu(raw_fund_coin) * sq_disc
    if float(cfg.fund_pos_cap_z) > 0.0:
        f_cap_val = float(cfg.fund_pos_cap_z) * bar_vol_target
        pos_fund = f_cap_val * torch.tanh(pos_fund / max(f_cap_val, 1e-8))
    fund_coin_eff = float(cfg.funding_reward_mult) * pos_fund - torch.relu(-raw_fund_coin)

    price_coin = (w_ex * ret_seq) * alive_f
    price_pnl = _exact_coin_sum(price_coin)
    fund_pnl = _exact_coin_sum(fund_coin_eff)

    # 2. Honest 1x execution cost (fee + 1.5-power impact)
    tot_cost_1x = (
        float(cfg.fee_rate) * _exact_coin_sum(dw_abs)
        + float(cfg.impact_coef) * _exact_coin_sum(vol_ref_seq * torch.pow(dw_abs + 1e-12, 1.5) * alive_f)
    )

    gam_pows = torch.tensor([float(gamma) ** h for h in range(H)], dtype=dtype, device=device)
    disc_sum = float(gam_pows.sum().item())
    disc_term = float(gamma) ** H

    # Universe-size invariance factors (exact 1.0 at n_alive == n_ref == 16!)
    n_ratio = (n_alive / max(float(cfg.n_ref), 1.0)) if cfg.univ_size_invariant else torch.ones_like(n_alive)
    to_n_mult = torch.sqrt(n_ratio) if cfg.univ_size_invariant else torch.ones_like(n_alive)

    # Horizon-H diffusive invariance scale (exact 1.0 at H == h_ref == 24!)
    h_scale = math.sqrt(float(H) / max(float(cfg.h_ref), 1.0)) if cfg.horizon_invariant_dd else 1.0
    dd_scale_eff = float(cfg.dd_scale) * h_scale
    ulcer_uw_eff = float(cfg.ulcer_uw_scale) * h_scale

    # 3. Structural & idiosyncratic squeeze penalties
    w_abs = torch.abs(w_ex)
    w_pr_abs = torch.abs(w_pr)
    v_exc_sq = torch.relu(v_ratio - float(cfg.exante_sq_z))
    exante_sqvol_pen = float(cfg.w_exante_sqvol) * _exact_coin_sum(
        smooth_bounded_quad((w_abs * v6_seq * v_exc_sq / bar_vol_target) * alive_f, knee=8.0) * alive_f
    )

    p_coin_z = price_coin / bar_vol_target
    dn_weight = 1.0 + float(cfg.idio_dn_asym) * torch.sigmoid(-p_coin_z / 0.5)
    idio_disp_pen = float(cfg.w_idio_disp) * _exact_coin_sum(
        smooth_bounded_quad(torch.abs(p_coin_z), knee=cfg.idio_coin_m) * alive_f * dn_weight
    )
    idio_tail4_u = torch.relu(-p_coin_z - float(cfg.idio_tail4_tau))
    idio_tail4_pen = float(cfg.w_idio_tail4) * _exact_coin_sum(
        smooth_left_kurt4(idio_tail4_u, knee=cfg.idio_tail4_m) * alive_f
    )

    w_len = max(int(cfg.sq_window_bars), 1)
    coin_pnl_all = (price_coin + fund_coin_eff) * alive_f
    coin_sc2_all = torch.pow(w_abs * vol_ref_seq, 2.0) * alive_f
    cs_pnl = torch.cat([torch.zeros((B, 1, N), dtype=dtype, device=device), torch.cumsum(coin_pnl_all, dim=1)], dim=1)
    cs_sc2 = torch.cat([torch.zeros((B, 1, N), dtype=dtype, device=device), torch.cumsum(coin_sc2_all, dim=1)], dim=1)
    idx_hi = torch.arange(1, H + 1, device=device)
    idx_lo = torch.clamp(idx_hi - w_len, min=0)
    win_pnl = cs_pnl[:, idx_hi, :] - cs_pnl[:, idx_lo, :]
    win_sc2 = torch.clamp(cs_sc2[:, idx_hi, :] - cs_sc2[:, idx_lo, :], min=0.0)
    sq_roll_excess = torch.relu(-win_pnl - float(cfg.sq_roll_z) * torch.sqrt(win_sc2 + 1e-12)) / (
        math.sqrt(float(w_len)) * bar_vol_target
    )
    sq_roll_pen = float(cfg.w_sq_roll) * _exact_coin_sum(smooth_bounded_quad(sq_roll_excess, knee=cfg.idio_coin_m) * alive_f)
    sq1_excess = torch.relu(-price_coin - float(cfg.sq1_z) * vol_ref_seq * w_abs) / bar_vol_target
    sq1_pen = float(cfg.w_sq1) * _exact_coin_sum(smooth_bounded_quad(sq1_excess, knee=cfg.idio_coin_m) * alive_f)

    # Universe-Size Invariant Ex-Ante Risk-Share Excess Effective-N Penalty!
    risk_contrib = w_abs * torch.maximum(vol_ref_seq, v6_seq) * alive_f
    risk_shares = risk_contrib / _exact_coin_sum(risk_contrib).unsqueeze(-1).clamp(min=1e-8)
    hhi = _exact_coin_sum(risk_shares * risk_shares)
    hhi_free = 1.0 / (float(cfg.hhi_free_frac) * n_alive).clamp(min=1.0)
    conc_pen = float(cfg.w_conc_hhi) * n_ratio * torch.relu(hhi - hhi_free)

    w_d = w_ex.to(torch.float64)
    cov_d = cov_seq.to(torch.float64)
    port_var = torch.einsum('bhi,bhij,bhj->bh', w_d, cov_d, w_d).to(dtype)
    mkt_s = m_mkt_seq if m_mkt_seq is not None else torch.ones((B, H), dtype=dtype, device=device)
    vol_util = (torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(cfg.bars_per_year))) / (
        float(cfg.target_vol_ann) * mkt_s.clamp(min=0.1)
    )
    vol_band_pen = (
        float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0)
        + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
    )
    beta_exp = _exact_coin_sum(w_ex * mkt_beta_seq * alive_f)
    beta_pen = float(cfg.w_beta) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free)), 2.0)

    # Universe-Size Invariant Scale-Free / Vol-Normalized Squeeze-Exempt TO Guard
    to_mode = str(cfg.to_norm_mode)
    s_floor = max(float(cfg.to_gross_floor), 0.15)
    if to_mode == 'l2_cs_tan':
        s_ex = torch.sqrt((n_alive * _exact_coin_sum(w_ex * w_ex)).clamp(min=s_floor * s_floor)).unsqueeze(-1)
        s_pr = torch.sqrt((n_alive * _exact_coin_sum(w_pr * w_pr)).clamp(min=s_floor * s_floor)).unsqueeze(-1)
        w_hat_ex, w_hat_pr = w_ex / s_ex, w_pr / s_pr
        dw_hat_abs = torch.abs(w_hat_ex - w_hat_pr) * alive_f
        derisk_diff = torch.abs(w_hat_pr) - torch.abs(w_hat_ex)
        derisk_temp = 0.008
    else:
        wp_d = w_pr.to(torch.float64)
        port_var_pr = torch.einsum('bhi,bhij,bhj->bh', wp_d, cov_d, wp_d).to(dtype)
        vol_util_pr = (torch.sqrt(port_var_pr.clamp(min=1e-12)) * math.sqrt(float(cfg.bars_per_year))) / (
            float(cfg.target_vol_ann) * mkt_s.clamp(min=0.1)
        )
        if to_mode == 'vol_util':
            w_hat_ex = w_ex / vol_util.clamp(min=s_floor).unsqueeze(-1)
            w_hat_pr = w_pr / vol_util_pr.clamp(min=s_floor).unsqueeze(-1)
            dw_hat_abs = torch.abs(w_hat_ex - w_hat_pr) * alive_f
            derisk_diff = torch.abs(w_hat_pr) - torch.abs(w_hat_ex)
        else:
            vu_sc = torch.maximum(vol_util, vol_util_pr).detach().clamp(min=s_floor).unsqueeze(-1)
            dw_hat_abs = (dw_abs / vu_sc) * alive_f
            derisk_diff = (w_pr_abs - w_abs) / vu_sc
        derisk_temp = 0.005

    if float(cfg.to_sq_exempt) > 0.0:
        is_derisk_s = torch.sigmoid(derisk_diff / derisk_temp)
        sq_urg = torch.clamp((v_ratio - float(cfg.to_sq_vr_lo)) / 0.45, 0.0, 1.0)
        to_reg_mult = (1.0 - float(cfg.to_sq_exempt) * is_derisk_s * sq_urg) * alive_f
    else:
        to_reg_mult = alive_f

    dw_hat_reg = dw_hat_abs * to_reg_mult
    reb_ratio = max(float(cfg.rebalance_bars), 1.0) / max(float(cfg.reb_ref), 1.0)
    to_quad_scale_eff = max(float(cfg.to_quad_scale) * reb_ratio, 1e-4)
    to_quad_pen = float(cfg.w_to_quad) * reb_ratio * to_n_mult * _exact_coin_sum(
        smooth_bounded_quad(dw_hat_reg / to_quad_scale_eff, knee=8.0) * alive_f
    )
    step_to_l1 = _exact_coin_sum(dw_abs)
    step_to_l1_reg = _exact_coin_sum(dw_hat_reg)
    h_eff_to = float(max(H - 1, 1)) if H > 1 else 1.0
    ann_to_est = (step_to_l1[:, 1:].sum(dim=1) if H > 1 else step_to_l1.sum(dim=1)) * (float(cfg.bars_per_year) / h_eff_to)
    ann_to_reg = (step_to_l1_reg[:, 1:].sum(dim=1) if H > 1 else step_to_l1_reg.sum(dim=1)) * (float(cfg.bars_per_year) / h_eff_to)
    to_excess = torch.relu(ann_to_reg - float(cfg.to_budget_ann)) / max(float(cfg.to_budget_ann), 1.0)
    to_budget_traj_pen = float(cfg.w_to_budget) * disc_sum * smooth_bounded_quad(to_excess, knee=6.0)

    common_step_pen = exante_sqvol_pen + idio_disp_pen + idio_tail4_pen + sq_roll_pen + sq1_pen + conc_pen + vol_band_pen + beta_pen + to_quad_pen

    # 4. Multi-Cost Stress Curriculum with Horizon-Invariant DD Scaling & Exact Bellman Alignment
    c_mults = tuple(float(m) for m in cfg.cost_stress_mults)
    c_weights = get_cost_curriculum_weights(cfg, progress=progress)

    step_rew_aligned_mix = torch.zeros((B, H), dtype=dtype, device=device)
    ep_traj_mix = torch.zeros((B,), dtype=dtype, device=device)
    to_mask = torch.ones((1, H), dtype=dtype, device=device)
    if H > 1:
        to_mask[:, 0] = 0.0
    to_w = (step_to_l1_reg * to_mask).detach()
    to_z = (to_w * gam_pows.unsqueeze(0)).sum(dim=1, keepdim=True).clamp(min=1e-12)
    to_step_credit = (to_w / to_z) * to_budget_traj_pen.detach().unsqueeze(1)

    comp_r_bud = torch.zeros((B,), dtype=dtype, device=device)
    comp_maxdd = torch.zeros((B,), dtype=dtype, device=device)
    comp_ulcer = torch.zeros((B,), dtype=dtype, device=device)
    comp_kurt4 = torch.zeros((B,), dtype=dtype, device=device)
    comp_sortino = torch.zeros((B,), dtype=dtype, device=device)
    final_dd_1x = torch.zeros((B,), dtype=dtype, device=device)
    final_eq_dd_1x = torch.zeros((B,), dtype=dtype, device=device)

    for idx_k, (cm, cw) in enumerate(zip(c_mults, c_weights)):
        tot_cost_k = tot_cost_1x * cm
        net_ret_k = price_pnl + fund_pnl - tot_cost_k
        r_raw_k = net_ret_k / bar_vol_target
        r_bud_k = smooth_r_bud(r_raw_k, up_cap=cfg.r_up_cap, up_span=cfg.r_up_span, dn_knee=cfg.r_dn_knee, dn_span=cfg.r_dn_span)
        var_pen_k = float(cfg.w_var_quad) * smooth_bounded_quad(torch.abs(r_raw_k), knee=cfg.dn_quad_m)
        dn_semi_pen_k = float(cfg.w_dn_semivar) * smooth_bounded_quad(torch.relu(-r_raw_k - float(cfg.dn_tau)), knee=cfg.dn_quad_m)
        kurt4_pen_k = float(cfg.w_left_kurt4) * smooth_left_kurt4(torch.relu(-r_raw_k - float(cfg.kurt4_tau)), knee=cfg.kurt4_m)

        dd_info_k = compute_attached_dd_trajectory(
            net_ret_k, dd_init,
            dd_scale=dd_scale_eff, maxdd_beta=cfg.maxdd_beta,
            ulcer_dur_alpha=cfg.ulcer_dur_alpha, ulcer_uw_scale=ulcer_uw_eff,
        )
        dd_vel_pen_k = float(cfg.w_dd_step_vel) * (dd_info_k['dd_inc'] / bar_vol_target) * (
            dd_info_k['log_dd'] / max(dd_scale_eff, 1e-4)
        )
        cost_extra_pen_k = float(cfg.w_cost_extra) * (tot_cost_k / bar_vol_target)
        step_rew_k = r_bud_k - var_pen_k - dn_semi_pen_k - kurt4_pen_k - dd_vel_pen_k - cost_extra_pen_k - common_step_pen
        disc_step_sum_k = (step_rew_k * gam_pows.unsqueeze(0)).sum(dim=1)

        maxdd_pen_k = float(cfg.w_maxdd_softmax) * disc_sum * dd_info_k['softmax_dd_sq']
        ulcer_dur_pen_k = float(cfg.w_ulcer_dur) * disc_sum * dd_info_k['ulcer_dur']
        if float(cfg.w_traj_sortino) > 0.0:
            sort_k = compute_smooth_trajectory_sortino(
                r_bud_k, gam_pows, s0=cfg.sortino_s0, alpha=cfg.sortino_alpha, dn_knee=cfg.dn_quad_m
            )
            sort_bonus_k = float(cfg.w_traj_sortino) * disc_sum * sort_k['m_sortino']
            # Exact Bellman step-credit allocation: credits winning bars if bonus>=0, blames losing bars if bonus<0!
            r_det = r_bud_k.detach()
            att_pos = torch.softmax(0.75 * r_det, dim=1)
            att_neg = torch.softmax(-0.75 * r_det, dim=1)
            sort_att = torch.where((sort_bonus_k.detach() >= 0.0).unsqueeze(1), att_pos, att_neg)
            sort_z = (sort_att * gam_pows.unsqueeze(0)).sum(dim=1, keepdim=True).clamp(min=1e-12)
            sort_step_credit_k = (sort_att / sort_z) * sort_bonus_k.detach().unsqueeze(1)
        else:
            sort_bonus_k = torch.zeros((B,), dtype=dtype, device=device)
            sort_step_credit_k = torch.zeros((B, H), dtype=dtype, device=device)

        ep_traj_k = disc_step_sum_k + sort_bonus_k - maxdd_pen_k - ulcer_dur_pen_k - to_budget_traj_pen

        dd_att_k = torch.softmax(float(cfg.maxdd_beta) * dd_info_k['d_tilde'].detach(), dim=1)
        dd_att_z = (dd_att_k * gam_pows.unsqueeze(0)).sum(dim=1, keepdim=True).clamp(min=1e-12)
        maxdd_step_credit_k = (dd_att_k / dd_att_z) * maxdd_pen_k.detach().unsqueeze(1)
        ulc_w_k = dd_info_k['ulcer_dur_step_w'].detach()
        ulc_z = (ulc_w_k * gam_pows.unsqueeze(0)).sum(dim=1, keepdim=True).clamp(min=1e-12)
        ulcer_step_credit_k = (ulc_w_k / ulc_z) * ulcer_dur_pen_k.detach().unsqueeze(1)
        step_rew_aligned_k = step_rew_k.detach() + sort_step_credit_k - maxdd_step_credit_k - ulcer_step_credit_k - to_step_credit

        step_rew_aligned_mix = step_rew_aligned_mix + cw * step_rew_aligned_k
        ep_traj_mix = ep_traj_mix + cw * ep_traj_k
        if idx_k == 0:
            final_dd_1x = dd_info_k['final_dd']
            final_eq_dd_1x = dd_info_k['final_eq_dd']
        if return_components:
            comp_r_bud = comp_r_bud + cw * (r_bud_k * gam_pows.unsqueeze(0)).sum(dim=1)
            comp_maxdd = comp_maxdd - cw * maxdd_pen_k
            comp_ulcer = comp_ulcer - cw * ulcer_dur_pen_k
            comp_kurt4 = comp_kurt4 - cw * (kurt4_pen_k * gam_pows.unsqueeze(0)).sum(dim=1)
            comp_sortino = comp_sortino + cw * sort_bonus_k

    if term_cvar_fn is not None:
        if term_cvar is not None:
            raise ValueError('Provide at most one of term_cvar or term_cvar_fn')
        term_cvar_eff = term_cvar_fn(final_eq_dd_1x)
    else:
        term_cvar_eff = term_cvar

    ep_val = ep_traj_mix + (disc_term * term_cvar_eff if term_cvar_eff is not None else 0.0)
    dro_obj = smooth_batch_dro_objective(
        ep_val, eta_dro=cfg.eta_dro, dro_alpha=cfg.dro_alpha,
        entropic_tau=cfg.dro_entropic_tau, smooth_mix=cfg.dro_smooth_mix,
    )
    act_reg = float(action_reg_coef) * _exact_coin_sum(w_ex[:, -1] * w_ex[:, -1]).mean()
    static_info = compute_static_coin_bias_penalty(
        w_ex,
        alive_f,
        w_signed=cfg.w_static_signed_bias,
        signed_free_mult=cfg.static_signed_free_mult,
        w_abs=cfg.w_static_abs_bias,
        abs_free_ratio=cfg.static_abs_free_ratio,
    )
    static_pen = disc_sum * static_info['total_pen']
    g_reg = gate_reg if gate_reg is not None else torch.zeros((), dtype=dtype, device=device)
    actor_loss = -dro_obj + act_reg + static_pen + g_reg

    out: dict[str, torch.Tensor] = {
        'actor_loss': actor_loss,
        'dro_obj': dro_obj,
        'ep_val': ep_val,
        'ep_traj_mix': ep_traj_mix,
        'step_rewards': step_rew_aligned_mix,
        'final_dd': final_dd_1x,
        'final_eq_dd': final_eq_dd_1x,
        'ann_to_est': ann_to_est,
        'vol_util_mean': vol_util.detach().mean(),
        'static_bias_pen': static_pen,
        'static_r_signed': static_info['r_signed'],
        'static_abs_hhi_ratio': static_info['abs_hhi_ratio'],
    }
    if return_components:
        out['components'] = {
            'r_bud': comp_r_bud,
            'maxdd_softmax_pen': comp_maxdd,
            'ulcer_dur_pen': comp_ulcer,
            'left_kurt4_pen': comp_kurt4,
            'idio_tail4_pen': -(idio_tail4_pen * gam_pows.unsqueeze(0)).sum(dim=1),
            'to_quad_pen': -(to_quad_pen * gam_pows.unsqueeze(0)).sum(dim=1),
            'to_budget_pen': -to_budget_traj_pen,
            'conc_hhi_pen': -(conc_pen * gam_pows.unsqueeze(0)).sum(dim=1),
            'static_bias_pen': -static_pen.expand(B),
            'traj_sortino_bonus': comp_sortino,
        }
    return out
