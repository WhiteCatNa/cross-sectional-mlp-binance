"""Differentiable PyTorch V18 Scale-Adaptive Cross-Universe Execution-Friction Module (`Opt-08`).

Closes the train-vs-live execution gap for `Opt-11` (`train_v18_gpu.py` / `FastV18CryptoEnv`),
`Opt-05` (SHAC differentiable rollout loss), and `Opt-06` (Factor-Isolated V18 actors) across
heterogeneous universes (`u16` / `u44` / `u60`) and AUM tiers (`$5M` / `$25M` / `$100M`):

1. `reconstruct_causal_qvol_torch`: Reconstructs strictly causal, sign-EVEN, coin-permutation-exact
   4h USD quote volume directly from `bundle.X_even[..., 5:7]` (`qv_z`, `qv_rk`) so Colab GPU
   training works with ZERO raw `data/` CSV files!
2. `compute_v18_scale_adaptive_exec_cost_torch`: Differentiable fee + liquidity-weighted
   Almgren-Chriss nonlinear impact (`eta * vol_ref * sqrt(AUM * |dw| / V_eff) * |dw|`) + smooth
   scale-adaptive `lim_soft` POV excess penalty. Uses `sqrt(dw^2 + eps^2)` Charbonnier smoothing
   (zero `NaN` grad at `dw=0`, exact `0.00e+00` sign-odd gradient!) and sorted-sum reduction
   (exact `0.00e+00` FP32 coin-permutation invariance in BOTH forward & backward!).
3. `DifferentiableV18SoftThrottle`: Zero-parameter smooth differentiable twin of V18's
   `16 / N_alive(t)` deadband + scale-adaptive relative liquidity budget (`lim_soft * tanh(dw / lim_soft)`),
   guaranteeing exact `0.00e+00` sign-odd, `0.00e+00` coin-perm, and `0.00e+00` prefix causality.

Strict Cloud Rule V4: Unit tests run ONLY on tiny synthetic tensors (`B<=4, T<=16, N<=8`, `< 1s`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
    EVEN_QV_RK_CH_IDX,
    EVEN_QV_Z_CH_IDX,
)


@dataclass(frozen=True)
class V18TorchExecFrictionConfig:
    """Locked V18 differentiable execution friction & scale-adaptive liquidity budget parameters."""

    fee_rate: float = 0.0005                 # 5 bps Binance VIP0 taker
    ac_eta: float = 0.14                     # Almgren-Chriss temporary impact coef
    target_aum_usd: float = 25e6             # Target deployment AUM in USD
    soft_part_frac: float = 0.20             # Soft 4h participation budget (20% of 4h vol == 3.3% 24h ADV)
    rel_liq_power: float = 0.50              # Concave sqrt(V_i / V_med_xs) budget preserving midcaps
    midcap_step_floor_frac: float = 0.60     # Relative midcap rebalance step floor
    max_part_hard_4h: float = 1.00           # Hard physical 4h participation ceiling (<= 100%)
    pov_penalty_weight: float = 0.15         # Smooth quadratic hinge weight for |dw| > lim_soft
    pov_smooth_beta: float = 0.005           # Softplus smoothing scale for POV hinge
    charbonnier_eps: float = 1e-6            # C^inf smoothing at dw=0 (zero NaN grad, exact odd grad)
    u16_med_4h_usd: float = 25e6             # u16 median 4h quote volume calibration
    qvol_floor_usd: float = 5e4              # Minimum 4h USD quote volume floor
    exact_perm_reduce: bool = True           # Sort along coin axis before sum for bit-exact 0.00e+00 perm

    # Soft throttle parameters (matches LOCKED_V18_DEFAULT_25M_CFG)
    tau: float = 0.35
    gamma: float = 0.85
    base_scale_u16: float = 0.02
    vol_band_power: float = 0.35
    throttle_sharpness: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LOCKED_V18_TORCH_25M_CFG = V18TorchExecFrictionConfig(target_aum_usd=25e6)
LOCKED_V18_TORCH_100M_CFG = V18TorchExecFrictionConfig(target_aum_usd=100e6)


def _perm_exact_sum(x: torch.Tensor, *, exact_perm_reduce: bool = True) -> torch.Tensor:
    """Sum over last axis with optional sorted order for bit-exact `0.00e+00` FP32 coin-permutation invariance."""
    if exact_perm_reduce:
        return torch.sort(x, dim=-1).values.sum(dim=-1)
    return x.sum(dim=-1)


@torch.no_grad()
def reconstruct_causal_qvol_torch(
    x_even: torch.Tensor,
    alive: torch.Tensor,
    *,
    qv_z_idx: int = EVEN_QV_Z_CH_IDX,
    qv_rk_idx: int = EVEN_QV_RK_CH_IDX,
    u16_med_4h_usd: float = 25e6,
    floor_usd: float = 5e4,
) -> torch.Tensor:
    """PyTorch twin of `reconstruct_causal_quote_vol_from_bundle`: `[..., N, C_even]` -> `[..., N]` USD/4h.

    Strictly causal, strictly sign-EVEN, `0.00e+00` coin-permutation equivariant, zero raw CSV dependency.
    """
    al = alive.to(dtype=torch.bool)
    al_f = al.to(dtype=torch.float32)
    qv_z = torch.nan_to_num(x_even[..., int(qv_z_idx)].to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    qv_rk = torch.nan_to_num(x_even[..., int(qv_rk_idx)].to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

    n_al = al_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    v_med = float(u16_med_4h_usd) * torch.pow(torch.clamp(16.0 / n_al, max=1.0), 1.60)
    s_xs = 2.15 + 1.35 * torch.clamp((n_al - 16.0) / 44.0, min=0.0, max=1.0)
    log_qv = torch.log(v_med.clamp(min=float(floor_usd))) + s_xs * qv_rk + 0.85 * qv_z
    qv = torch.where(al, torch.exp(log_qv.clamp(min=0.0, max=25.0)).clamp(min=float(floor_usd)), torch.zeros_like(log_qv))
    return qv


@torch.no_grad()
def compute_v18_scale_adaptive_limits_torch(
    quote_vol: torch.Tensor,
    alive: torch.Tensor,
    g_ref: torch.Tensor | float = 1.6,
    cfg: V18TorchExecFrictionConfig = LOCKED_V18_TORCH_25M_CFG,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(lim_soft, lim_hard)` with shape `[..., N]` matching V18's scale-adaptive liquidity budget.

    Uses exact alive-subset sorted median (deterministic, `0.00e+00` coin-permutation invariant!).
    """
    al = alive.to(dtype=torch.bool)
    al_f = al.to(dtype=torch.float32)
    v = quote_vol.to(dtype=torch.float32).clamp(min=float(cfg.qvol_floor_usd))
    aum = max(float(cfg.target_aum_usd), 1.0)

    lim_hard = (float(cfg.max_part_hard_4h) * v) / aum
    n_al_int = al.sum(dim=-1, keepdim=True).clamp(min=1)  # [..., 1]
    n_al_f = n_al_int.to(dtype=torch.float32)

    # Exact permutation-invariant median of alive coins by placing dead coins at +inf and indexing mid of [0, n_al-1]
    v_for_sort = torch.where(al, v, torch.full_like(v, float('inf')))
    v_sorted = torch.sort(v_for_sort, dim=-1).values
    idx_lo = ((n_al_int - 1) // 2).clamp(min=0, max=v.shape[-1] - 1)
    idx_hi = (n_al_int // 2).clamp(min=0, max=v.shape[-1] - 1)
    v_med_xs = 0.5 * (v_sorted.gather(-1, idx_lo) + v_sorted.gather(-1, idx_hi))
    v_med_xs = torch.where(torch.isfinite(v_med_xs), v_med_xs.clamp(min=1.0), torch.full_like(v_med_xs, float(cfg.qvol_floor_usd)))

    rel_liq = torch.where(al, v / v_med_xs, torch.zeros_like(v))
    rel_factor = torch.pow(rel_liq.clamp(min=0.0), float(cfg.rel_liq_power))
    if isinstance(g_ref, torch.Tensor):
        g_t = g_ref.to(dtype=torch.float32, device=v.device)
        if g_t.ndim == v.ndim - 1:
            g_t = g_t.unsqueeze(-1)
        g_t = g_t.clamp(min=0.10)
    else:
        g_t = torch.full_like(n_al_f, max(float(g_ref), 0.10))

    avg_coin_w = g_t / n_al_f
    lim_raw_soft = (float(cfg.soft_part_frac) * v) / aum
    lim_rel_floor = float(cfg.midcap_step_floor_frac) * avg_coin_w * rel_factor
    lim_soft = torch.minimum(lim_hard, torch.maximum(lim_raw_soft, lim_rel_floor))
    return lim_soft * al_f, lim_hard * al_f


def compute_v18_scale_adaptive_exec_cost_torch(
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    vol_ref: torch.Tensor,
    alive: torch.Tensor,
    *,
    x_even: torch.Tensor | None = None,
    quote_vol: torch.Tensor | None = None,
    cfg: V18TorchExecFrictionConfig = LOCKED_V18_TORCH_25M_CFG,
) -> dict[str, torch.Tensor]:
    """Differentiable V18 execution cost decomposition for `[B, N]` or `[B, T, N]` tensors.

    Returns dict of `[B]` or `[B, T]` tensors:
    - `fee_cost`: linear taker fee (`fee_rate * sum |dw|`)
    - `ac_impact_cost`: liquidity-weighted Almgren-Chriss impact (`ac_eta * vol_ref * sqrt(AUM*|dw|/V_eff) * |dw|`)
    - `pov_penalty`: smooth quadratic excess-participation hinge above V18's scale-adaptive `lim_soft`
    - `total_cost`: `fee_cost + ac_impact_cost + pov_penalty`
    - `max_part_ratio`: detached diagnostic `max_i (AUM * |dw_i| / V_eff_i)` (not differentiated)

    Exact invariants:
    - `cost(-w_exec, -w_prev) == cost(w_exec, w_prev)` to `0.00e+00` (EVEN!)
    - `grad_w(-w_exec, -w_prev) == -grad_w(w_exec, w_prev)` to `0.00e+00` (ODD!)
    - `0.00e+00` coin-permutation invariance in BOTH forward & backward!
    - Smooth finite gradients everywhere including `dw == 0`!
    """
    al = alive.to(dtype=torch.bool)
    al_f = al.to(dtype=w_exec.dtype)
    vref = vol_ref.to(dtype=w_exec.dtype).clamp(min=0.002)

    if quote_vol is not None:
        v_eff = quote_vol.detach().to(dtype=w_exec.dtype).clamp(min=float(cfg.qvol_floor_usd))
    elif x_even is not None:
        v_eff = reconstruct_causal_qvol_torch(
            x_even, al, u16_med_4h_usd=cfg.u16_med_4h_usd, floor_usd=cfg.qvol_floor_usd
        ).to(dtype=w_exec.dtype).clamp(min=float(cfg.qvol_floor_usd))
    else:
        raise ValueError('Either quote_vol or x_even must be provided.')

    dw = (w_exec - w_prev) * al_f
    eps = float(cfg.charbonnier_eps)
    abs_dw_smooth = torch.sqrt(dw * dw + eps * eps)
    abs_dw_charb = (abs_dw_smooth - eps) * al_f

    fee_per_coin = float(cfg.fee_rate) * abs_dw_charb
    fee_cost = _perm_exact_sum(fee_per_coin, exact_perm_reduce=cfg.exact_perm_reduce)

    aum = max(float(cfg.target_aum_usd), 1.0)
    part_smooth = (aum * abs_dw_smooth) / v_eff
    ac_per_coin = float(cfg.ac_eta) * vref * torch.sqrt(part_smooth) * abs_dw_charb * al_f
    ac_impact_cost = _perm_exact_sum(ac_per_coin, exact_perm_reduce=cfg.exact_perm_reduce)

    with torch.no_grad():
        g_ref = torch.maximum(
            _perm_exact_sum(w_exec.detach().abs() * al_f, exact_perm_reduce=cfg.exact_perm_reduce),
            _perm_exact_sum(w_prev.detach().abs() * al_f, exact_perm_reduce=cfg.exact_perm_reduce),
        ).clamp(min=0.10)
        lim_soft, _ = compute_v18_scale_adaptive_limits_torch(v_eff, al, g_ref=g_ref, cfg=cfg)
        lim_soft = lim_soft.to(dtype=w_exec.dtype)

    beta = max(float(cfg.pov_smooth_beta), 1e-5)
    # Shift by softplus((eps - lim_soft)/beta) so penalty is strictly 0 at dw == 0 and >= 0 everywhere
    raw_excess = F.softplus((abs_dw_smooth - lim_soft) / beta) * beta
    zero_offset = F.softplus((eps - lim_soft) / beta) * beta
    pov_excess = (raw_excess - zero_offset).clamp(min=0.0) * al_f
    pov_per_coin = float(cfg.pov_penalty_weight) * (pov_excess * pov_excess)
    pov_penalty = _perm_exact_sum(pov_per_coin, exact_perm_reduce=cfg.exact_perm_reduce)

    total_cost = fee_cost + ac_impact_cost + pov_penalty
    with torch.no_grad():
        max_part = ((aum * dw.detach().abs()) / v_eff * al_f).max(dim=-1).values
    return {
        'fee_cost': fee_cost,
        'ac_impact_cost': ac_impact_cost,
        'pov_penalty': pov_penalty,
        'total_cost': total_cost,
        'max_part_ratio': max_part,
    }


class DifferentiableV18SoftThrottle(nn.Module):
    """Zero-parameter differentiable smooth twin of V18's `16 / N_alive` deadband + scale-adaptive POV cap.

    Maps `(w_target, w_prev, alive, vol_ref, vol_med, quote_vol/x_even) -> w_exec_soft` with:
    - Exact `0.00e+00` sign-odd symmetry (`f(-w_t, -w_p) == -f(w_t, w_p)`)
    - Exact `0.00e+00` coin-permutation equivariance
    - Strict per-coin step cap `|w_exec_soft - w_prev| < lim_soft <= lim_hard` via smooth `lim * tanh(step / lim)`!
    - Clean finite gradients flowing directly back into `w_target`!
    """

    def __init__(self, cfg: V18TorchExecFrictionConfig = LOCKED_V18_TORCH_25M_CFG):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        w_target: torch.Tensor,
        w_prev: torch.Tensor,
        alive: torch.Tensor,
        vol_ref: torch.Tensor,
        vol_med: torch.Tensor | None = None,
        *,
        x_even: torch.Tensor | None = None,
        quote_vol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        al = alive.to(dtype=torch.bool)
        al_f = al.to(dtype=w_target.dtype)
        wt = w_target * al_f
        wp = w_prev * al_f

        if quote_vol is not None:
            v_eff = quote_vol.detach().to(dtype=w_target.dtype).clamp(min=float(self.cfg.qvol_floor_usd))
        elif x_even is not None:
            v_eff = reconstruct_causal_qvol_torch(
                x_even, al, u16_med_4h_usd=self.cfg.u16_med_4h_usd, floor_usd=self.cfg.qvol_floor_usd
            ).to(dtype=w_target.dtype).clamp(min=float(self.cfg.qvol_floor_usd))
        else:
            raise ValueError('Either quote_vol or x_even must be provided.')

        # 1. Universe-normalized (16 / N_alive) smooth odd-symmetric SCAD-like gate (strictly EVEN gate * odd dw!)
        n_al = al_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        g_t = _perm_exact_sum(wt.detach().abs(), exact_perm_reduce=self.cfg.exact_perm_reduce).unsqueeze(-1)
        g_p = _perm_exact_sum(wp.detach().abs(), exact_perm_reduce=self.cfg.exact_perm_reduce).unsqueeze(-1)
        g_ref = torch.maximum(g_t, g_p).clamp(min=0.10)

        vref = vol_ref.detach().to(dtype=w_target.dtype).clamp(min=0.005)
        if vol_med is None:
            vmed = vref
        else:
            vmed = vol_med.detach().to(dtype=w_target.dtype).clamp(min=0.005)
        vol_mult = torch.pow((vref / vmed).clamp(min=0.5, max=2.5), float(self.cfg.vol_band_power))
        band = (
            float(self.cfg.tau)
            * float(self.cfg.base_scale_u16)
            * (16.0 / n_al)
            * g_ref
            * vol_mult
        )

        dw = wt - wp
        eps = float(self.cfg.charbonnier_eps)
        abs_dw = torch.sqrt(dw * dw + eps * eps)
        # Smooth odd-preserving gate in (0, 1): ~0 inside band, smoothly approaches 1 for |dw| >= 2 * band!
        k = float(self.cfg.throttle_sharpness)
        gate = torch.sigmoid(k * ((abs_dw / band.clamp(min=1e-5)) - 1.0))
        step_unbounded = float(self.cfg.gamma) * gate * dw

        # 2. Smooth scale-adaptive POV cap: lim_soft * tanh(step / lim_soft) -> strictly EVEN scaling * odd step!
        lim_soft, _ = compute_v18_scale_adaptive_limits_torch(v_eff, al, g_ref=g_ref.squeeze(-1), cfg=self.cfg)
        lim_s = lim_soft.to(dtype=w_target.dtype).clamp(min=1e-6)
        step_capped = lim_s * torch.tanh(step_unbounded / lim_s)
        return (wp + step_capped) * al_f
