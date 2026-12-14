"""Pure, Momentum-Isolated Carry + Basis + Funding-Term-Structure Specialist (Opt-14, Round 2).

Strictly isolated standalone architecture module inside:
    roles/rsi_20261115/rl_crypto_next/opt_lab/agent14_basis_carry_specialist/

Core Guarantees (Bit-Exact IEEE-754 FP32):
  1. STRICT MOMENTUM FIREWALL (Slice-Only Isolation):
     Never indexes, reads, or propagates gradients from ANY momentum, price-return,
     idio-return, order-flow, crowd/LSR, OI, or momentum-dispersion channel in `X_odd` or
     `X_even` (neither 4h nor 1h). Corrupting all momentum channels by +/- 1e3 or NaN/Inf
     produces `0.00e+00` identical weights and `0.00e+00` autograd leak.
  2. FOUR-PILLAR PURE CARRY / BASIS / FUNDING-TERM-STRUCTURE PHYSICS (8 Odd + 8 Even):
     - Causal Funding-Carry Persistence (slow FIP sign stability + vol-normalized carry yield)
     - Funding Term-Structure Slope & Curvature (short-vs-long contango/backwardation + kink damp)
     - Calm-Basis Dislocation & Persistence (low-turbulence basis carry + slow basis-minus-funding)
     - Exact `hr % 8 == 6` Pre-Settlement Safety (1 full hour before 00/08/16 UTC settlements;
       hard `0.00e+00` trade lockout on `hr % 8 == 7` 0ms snapshot race bars)
     - Round 2 Pure Carry/Basis Funding-Inversion Shield (`ce_inv_hazard`): zero-momentum detector
       of leading basis-vs-funding flip, spot-vs-slow term inversion, and basis turbulence; dampens
       stale trailing-funding pillars and triggers fast-cover deadband bypass on adverse inversions!
  3. DUAL ARCHITECTURE + V18 STREAMING/BATCHED ADAPTER:
     - `CanonicalCarryBasisSpecialist`: 0 trainable parameters, locked pre-2024 theoretical priors.
     - `EquivariantCarryBasisV18Head`: ~1.4k-param bit-exact equivariant PyTorch specialist ready
       for V18 Mixture-of-Specialists / SHAC end-to-end training.
     - `V18CarryBasisExpertAdapter` + `CarryBasisRecurrentState`: drop-in `[B, N, D]` batched &
       O(1) streaming interface matching batch rollout to `0.00e+00`!
  4. LOW-TURNOVER EXECUTION & HARD C0 RISK PROJECTION:
     - Unbiased Differentiable Firm/SCAD Deadband (`tau_lo`, `firm_gamma=2.5`) with active-set
       zero-centering, lazy C0 hold guard, live STE gradients, and inversion fast-cover bypass.
     - Exact C0 Projection (`|w_i| <= 0.18`, `gross <= 2.0`, `|net| <= 0.05`, `w[~alive] == 0.0`).
  5. MATHEMATICAL INVARIANTS (Verified `0.00e+00` on Synthetic Tensors):
     - Sign-odd equivariance: `||w(-X) + w(X)||_inf == 0.00e+00`
     - Coin-permutation equivariance: `||w(P X) - P w(X)||_inf == 0.00e+00` (incl. ties & delisting)
     - Strict prefix causality: `max_abs_diff(< t0) == 0.00e+00` under `>= t0` corruption
     - Streaming-vs-Batch exact parity: `max_abs_diff == 0.00e+00`
     - Strict momentum-channel & OI-outage isolation: `max_abs_diff == 0.00e+00`
     - `torch.backends.cuda.matmul.allow_tf32 = False`, `cudnn.allow_tf32 = False`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# ==============================================================================
# 0. Strict IEEE-754 FP32 & Bit-Exact Equivariant Primitives
# ==============================================================================

def enforce_exact_fp32() -> bool:
    """Disable TF32 on CUDA matmul & cuDNN to guarantee bit-exact IEEE-754 FP32 parity."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return (
            not bool(torch.backends.cuda.matmul.allow_tf32)
            and not bool(torch.backends.cudnn.allow_tf32)
        )
    return True


def exact_sym_sum(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Bit-exact 0.00e+00 permutation-invariant AND sign-preserving reduction along `dim`.

    For any tensor `x`:
      - Permutation `pi`: `sort(pi(x)) == sort(x)` bit-exact -> `0.00e+00` perm error.
      - Sign-odd `x -> -x`: `S(x)` and `S(-x)` swap -> `0.5*(S(-x) - S(x)) == -0.5*(S(x) - S(-x))`
        bit-exact in IEEE-754 FP32!
      - Sign-even `x -> +x`: unchanged bit-exact -> `0.00e+00` sign-even error.
    Fully differentiable: gradient is identically `1.0` for every element.
    """
    s_pos = torch.sort(x, dim=dim).values.sum(dim=dim, keepdim=keepdim)
    s_neg = torch.sort(-x, dim=dim).values.sum(dim=dim, keepdim=keepdim)
    return 0.5 * (s_pos - s_neg)


def exact_odd_rank_cs(
    x: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    chunk_rows: int = 1024,
) -> torch.Tensor:
    """Bit-exact 0.00e+00 sign-odd & 0.00e+00 permutation-equivariant alive rank in [-1, +1].

    Uses exact integer pairwise comparison counts over alive coins (order-free, tie-symmetric).
    Supports shapes `[..., N]`. Automatically chunks along axis 0 when `T * N * N > 4_000_000`
    so Colab Standard CPU (~12.7 GB RAM) stays < 20 MB peak on u60_4h / u16_1h with 0.00e+00 parity!
    """
    n_coins = int(x.shape[-1])
    if x.ndim == 2 and int(x.shape[0]) > int(chunk_rows) and (int(x.shape[0]) * n_coins * n_coins > 4_000_000):
        chunks = [
            exact_odd_rank_cs(x[s : s + chunk_rows], alive_f[s : s + chunk_rows], chunk_rows=chunk_rows)
            for s in range(0, int(x.shape[0]), int(chunk_rows))
        ]
        return torch.cat(chunks, dim=0)

    af = (alive_f > 0.5).to(x.dtype)
    n_alive = exact_sym_sum(af, dim=-1, keepdim=True)
    x_clean = torch.where(af > 0.5, torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x))
    pair_alive = (af.unsqueeze(-1) > 0.5) & (af.unsqueeze(-2) > 0.5)
    xi = x_clean.unsqueeze(-1)
    xj = x_clean.unsqueeze(-2)
    lt_cnt = ((xj < xi) & pair_alive).to(x.dtype).sum(dim=-1)
    gt_cnt = ((xj > xi) & pair_alive).to(x.dtype).sum(dim=-1)
    denom = (n_alive - 1.0).clamp(min=1.0)
    valid = (n_alive >= 2.0) & (af > 0.5)
    return torch.where(valid, (lt_cnt - gt_cnt) / denom, torch.zeros_like(x))


def perm_exact_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Bit-exact 0.00e+00 permutation-equivariant masked softmax using `exact_sym_sum`."""
    m = mask > 0.5
    big_neg = torch.finfo(logits.dtype).min / 4.0
    masked_logits = torch.where(m, logits, torch.full_like(logits, big_neg))
    max_val = masked_logits.max(dim=dim, keepdim=True).values
    shifted = torch.where(m, masked_logits - max_val, torch.full_like(logits, -80.0))
    exp_w = torch.where(m, torch.exp(shifted), torch.zeros_like(logits))
    denom = exact_sym_sum(exp_w, dim=dim, keepdim=True).clamp(min=1e-12)
    return torch.where(m, exp_w / denom, torch.zeros_like(logits))


def exact_linear_no_bias(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Row-independent zero-bias linear projection immune to BLAS GEMM row-tiling drift.

    Guarantees `0.00e+00` permutation equivariance across coin axis AND `0.00e+00` sign-oddness.
    `x`: `[..., D_in]`, `weight`: `[D_out, D_in]` -> `[..., D_out]`.
    """
    return (x.unsqueeze(-2) * weight).sum(dim=-1)


def exact_linear_with_bias(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Row-independent affine projection immune to BLAS GEMM row-tiling drift across coins."""
    return (x.unsqueeze(-2) * weight).sum(dim=-1) + bias


def causal_ewma_torch(x: torch.Tensor, span: float) -> torch.Tensor:
    """Strictly causal per-coin EWMA along axis 0 (`[T, N]` or `[T, B, N]`).

    Exact `0.00e+00` sign-odd/even, `0.00e+00` permutation-equivariant, `0.00e+00` prefix causal.
    Uses preallocated contiguous buffer in inference mode for fast Colab CPU execution on T=49,656.
    """
    t_len = int(x.shape[0])
    if t_len <= 1:
        return x.clone()
    alpha = 2.0 / (max(float(span), 1.0) + 1.0)
    one_m = 1.0 - alpha
    if not torch.is_grad_enabled():
        out = torch.empty_like(x)
        out[0] = x[0]
        prev = out[0]
        for t in range(1, t_len):
            prev = alpha * x[t] + one_m * prev
            out[t] = prev
        return out
    out_list = [x[0]]
    prev = x[0]
    for t in range(1, t_len):
        cur = alpha * x[t] + one_m * prev
        out_list.append(cur)
        prev = cur
    return torch.stack(out_list, dim=0)


def causal_rolling_range_torch(x: torch.Tensor, alive_f: torch.Tensor, window: int) -> torch.Tensor:
    """Vectorized strictly causal sign-even rolling peak-to-trough range `max(x) - min(x)` over `<= t`.

    Uses `Tensor.unfold` for `t >= window - 1` (~100x faster on Colab 1h `T=49,656` vs Python loop!)
    while maintaining bit-exact `0.00e+00` sign-even, `0.00e+00` perm-equivariant, `0.00e+00` causal,
    and `0.00e+00` parity with step-by-step streaming state!
    """
    t_len = int(x.shape[0])
    w = max(int(window), 1)
    af = alive_f > 0.5
    x_hi = torch.where(af, x, torch.full_like(x, -1e9))
    x_lo = torch.where(af, x, torch.full_like(x, 1e9))

    k_pre = min(t_len, w - 1)
    parts: list[torch.Tensor] = []
    if k_pre > 0:
        hi_pre = torch.cummax(x_hi[:k_pre], dim=0).values
        lo_pre = torch.cummin(x_lo[:k_pre], dim=0).values
        any_pre = (torch.cumsum(af[:k_pre].to(torch.int32), dim=0) > 0) & af[:k_pre]
        parts.append(torch.where(any_pre, (hi_pre - lo_pre).clamp(min=0.0), torch.zeros_like(x[:k_pre])))

    if t_len >= w:
        hi_win = x_hi.unfold(0, w, 1).max(dim=-1).values
        lo_win = x_lo.unfold(0, w, 1).min(dim=-1).values
        any_win = af.unfold(0, w, 1).any(dim=-1) & af[w - 1 :]
        parts.append(torch.where(any_win, (hi_win - lo_win).clamp(min=0.0), torch.zeros_like(x[w - 1 :])))

    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


# ==============================================================================
# 1. Explicit Momentum Firewall Channel Schemas (4h and 1h)
# ==============================================================================

# 4h CryptoMarketBundle (`core_env.py`: 40 base odd, 24 base even; V15/V17/V18 extensions allowed)
SCHEMA_4H_ALLOWED_ODD_IDX: tuple[int, ...] = (19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29)
SCHEMA_4H_ALLOWED_EVEN_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 15, 18, 19, 23)
# Explicitly sealed FORBIDDEN channels on 4h (all momentum, price, idio, crowd, OI, momentum-even):
SCHEMA_4H_FORBIDDEN_ODD_IDX: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
)
SCHEMA_4H_FORBIDDEN_EVEN_IDX: tuple[int, ...] = (7, 8, 9, 13, 14, 20, 21, 22)

# 1h HourlyMarketBundle (`hourly_1h/data_1h.py`: 36 odd, 15 even)
# NOTE: index 22 (`c_fund_pre_settle`) and 11..12 (`e_hours_to_funding_norm`, `e_near_funding_1h`)
# are excluded from raw ingestion because `data_1h.py` builds them on `hr%8==7` (0ms race bar);
# we recompute exact `hr%8==6` safe settlement signals directly from `hours_utc`!
SCHEMA_1H_ALLOWED_ODD_IDX: tuple[int, ...] = (18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29)
SCHEMA_1H_ALLOWED_EVEN_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 10, 14)
SCHEMA_1H_FORBIDDEN_ODD_IDX: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    22, 30, 31, 32, 33, 34, 35,
)
SCHEMA_1H_FORBIDDEN_EVEN_IDX: tuple[int, ...] = (8, 9, 11, 12, 13)

CB_PHYSICS_ODD_NAMES: tuple[str, ...] = (
    'cb_fund_persist_slow',      # 0: Slow FIP funding-sign persistence (carry stability)
    'cb_fund_yield_volnorm',     # 1: Vol-normalized multi-horizon funding carry yield
    'cb_fund_term_slope',        # 2: Funding term-structure slope (short vs long)
    'cb_fund_term_curv',         # 3: Funding term-structure curvature (kink / inversion warning)
    'cb_calm_basis_carry',       # 4: Calmness-modulated vol-normalized slow basis carry
    'cb_basis_fip_persist',      # 5: Slow FIP basis-sign persistence (low-TO structural anchor)
    'cb_bf_disloc_calm',         # 6: Calm basis-minus-funding dislocation
    'cb_presettle_carry_safe',   # 7: Exact hr%8==6 confirmed pre-settlement carry signal
)

CB_PHYSICS_EVEN_NAMES: tuple[str, ...] = (
    'ce_basis_calm',             # 0: Calmness factor (high when basis range/jitter is low)
    'ce_bf_agree',               # 1: Sign-even agreement between funding & basis (+agree / -conflict)
    'ce_bf_disloc_mag',          # 2: Magnitude of basis-minus-funding dislocation
    'ce_carry_disp',             # 3: Cross-sectional carry/basis dispersion (opportunity gate)
    'ce_vol_expand',             # 4: Non-directional vol expansion ratio log(v6/vol_ref)
    'ce_settle_safe_window',     # 5: 1.0 on safe pre-settlement bar (hr%8==6 on 1h; hr%8==4 on 4h)
    'ce_hours_to_safe_settle',   # 6: Causal countdown to next safe pre-settlement window in [0, 1]
    'ce_inv_hazard',             # 7: Round 2 pure carry/basis funding-inversion & term-flip hazard [0,1]
)

CB_ODD_DIM = len(CB_PHYSICS_ODD_NAMES)    # 8
CB_EVEN_DIM = len(CB_PHYSICS_EVEN_NAMES)  # 8


# ==============================================================================
# 2. Configurations (Physics, Settlement Safety, Inversion Shield, Deadband, C0)
# ==============================================================================

@dataclass(frozen=True)
class CarryBasisConfig:
    """Complete configuration for Pure Carry + Basis + Funding-Term-Structure Specialist."""

    freq: str = '1h'                     # '1h' or '4h'
    bar_hours: int = 1                   # 1 for 1h, 4 for 4h
    # Rebalance & hr%8==6 settlement safety
    rebalance_bars: int = 24             # 24h default (6 bars on 4h, 24 bars on 1h)
    funding_window_only: bool = True     # On 1h: trade strictly on hr%8==6 spaced >= rebalance_bars
    block_race_hour_mod8_7: bool = True  # Hard 0.00 turnover lockout on hr%8==7 (0ms snapshot race)
    enable_presettle_guard: bool = True  # Trim extreme adverse funding payers at hr%8==6 ONLY
    presettle_fund_thresh: float = 0.55  # Adverse funding threshold in tanh-space
    presettle_prem_thresh: float = 0.30  # Adverse basis confirmation threshold in tanh-space
    presettle_trim_strength: float = 0.35
    # Round 2: Pure Carry/Basis Funding-Inversion & Term-Flip Shield (ZERO momentum!)
    enable_inversion_shield: bool = True
    inv_shield_funding_damp: float = 0.75  # Dampens stale trailing funding pillars up to -75% on inversion
    inv_shield_lead_boost: float = 0.20    # Gently favors real-time leading basis/term-slope during transition
    inv_port_scale_slope: float = 0.35     # Scale-down-only portfolio gross throttle on market-wide inversion
    inv_port_scale_thresh: float = 0.25    # Mean inversion hazard knee before throttling gross
    inv_port_scale_floor: float = 0.55     # Minimum scale-down-only multiplier (strictly <= 1.0)
    inv_cover_thresh: float = 0.45         # Per-coin inversion hazard triggering fast-cover deadband bypass
    inv_cover_alpha: float = 0.72          # Faster reduction step when exiting an inverting carry position
    # Causal physics spans (in days, automatically converted to bars!)
    persist_days: float = 28.0           # Slow FIP persistence span (28d -> 168 4h / 672 1h)
    calm_basis_days: float = 7.0         # Calm basis smoothing span (7d -> 42 4h / 168 1h)
    disloc_days: float = 14.0            # Basis-minus-funding dislocation span (14d)
    term_smooth_days: float = 3.0        # Term-structure slope/curvature smoothing span (3d)
    basis_range_hours: int = 24          # Causal basis range window for 1h calmness calculation
    # Canonical zero-parameter pillar weights (pre-2024 locked theoretical priors)
    w_fund_persist: float = 0.18
    w_fund_yield: float = 0.14
    w_term_slope: float = 0.14
    w_term_curv_damp: float = -0.06      # Positive kink => dampen chase / guard funding flip
    w_calm_basis: float = 0.22
    w_basis_fip: float = 0.14
    w_bf_disloc: float = 0.18
    w_presettle_safe: float = 0.06
    # Risk sizing, Effective-Breadth Guard & Firm/SCAD deadband turnover control
    target_vol_ann: float = 0.12
    vol_power: float = 0.85
    vol_floor_rel: float = 0.80
    beta_neut: float = 0.75              # Optional EW/BTC beta neutralization (0.0 disables)
    corr_lam: float = 0.35               # Optional row-norm ZCA corr preconditioning
    conviction_knee: float = 0.12
    enable_breadth_guard: bool = True    # Round 3: scale-down-only N_eff guard against flat-funding concentration
    min_eff_breadth_frac: float = 0.45   # Target N_eff / N_alive knee (e.g. 7.2 / 16)
    breadth_scale_floor: float = 0.50    # Minimum breadth multiplier (strictly <= 1.0, never levers up!)
    ema_alpha: float = 0.35              # Smooth inertial step toward target on rebalance bars
    deadband_tau: float = 0.014          # Lower no-trade threshold (firm deadband)
    firm_upper_mult: float | None = 2.5  # Firm/SCAD upper mult (>1 => zero large-move shrinkage!)
    vol_db_mult: float = 0.45            # Widen deadband proportionally in elevated coin vol
    active_set_zc: bool = True           # Zero-center ONLY traded coins -> 0.00 churn on holds
    ste_smooth_mix: float = 0.15         # Differentiable STE blend during torch grad training
    # Hard C0 constraints
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    rel_share_cap: float = 0.115         # Safe across N=4, 8, 16, 60 (0.115 * 16 / N * gross)
    zero_center: bool = True

    @classmethod
    def for_4h(cls, **overrides: Any) -> 'CarryBasisConfig':
        defaults: dict[str, Any] = dict(
            freq='4h',
            bar_hours=4,
            rebalance_bars=6,
            funding_window_only=False,
            block_race_hour_mod8_7=False,
            enable_presettle_guard=True,
            deadband_tau=0.012,
            ema_alpha=0.32,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def for_1h(cls, **overrides: Any) -> 'CarryBasisConfig':
        defaults: dict[str, Any] = dict(
            freq='1h',
            bar_hours=1,
            rebalance_bars=24,
            funding_window_only=True,
            block_race_hour_mod8_7=True,
            enable_presettle_guard=True,
            deadband_tau=0.015,
            ema_alpha=0.38,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @property
    def bars_per_day(self) -> int:
        return 24 // max(int(self.bar_hours), 1)

    @property
    def bars_per_year(self) -> int:
        return 365 * self.bars_per_day

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class V18HeadConfig:
    """Tiny bit-exact equivariant PyTorch specialist head configuration (~1.4k params)."""

    d_odd: int = 16
    d_even: int = 16
    d_att: int = 8
    attn_scale: float = 0.25
    canonical_anchor: float = 1.0
    residual_scale_init: float = 0.15
    tau_log_cap: float = 0.50            # tau_mult in [exp(-0.5), exp(+0.5)] = [0.606, 1.649]
    conv_min: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ==============================================================================
# 3. Exact Settlement Clock & Safety Masks (`hr % 8 == 6` Safe, `hr % 8 == 7` Blocked)
# ==============================================================================

def compute_settlement_clock_masks(
    hours_utc: torch.Tensor | np.ndarray,
    *,
    bar_hours: int = 1,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Compute exact causal funding-settlement clock tensors from UTC bar hours `[T]` or `[B]`.

    On 1h bars (`bar_hours == 1`):
      - Binance 8h funding settles at `00, 08, 16 UTC` (`hr % 8 == 0`).
      - `hr % 8 == 6` (`06, 14, 22 UTC`, closing `07, 15, 23 UTC`) is the **exact safe pre-settlement**
        bar with 1 full hour of execution margin before settlement.
      - `hr % 8 == 7` (`07, 15, 23 UTC`, closing `08, 16, 00 UTC`) is the **0ms snapshot race bar**
        and is strictly flagged `is_race_bar = True` (hard zero-trade lockout!).
    On 4h bars (`bar_hours == 4`):
      - `hr % 8 == 4` (`04, 12, 20 UTC`) is the pre-settlement decision bar; `is_race_bar` is False.
    """
    if isinstance(hours_utc, torch.Tensor):
        hrs = hours_utc.to(dtype=torch.long, device=device)
    else:
        hrs = torch.as_tensor(np.asarray(hours_utc, dtype=np.int64), dtype=torch.long, device=device)
    mod8 = torch.remainder(hrs, 8)
    if int(bar_hours) == 1:
        is_safe = mod8 == 6
        is_race = mod8 == 7
        hrs_to_safe = torch.remainder(6 - mod8, 8).to(dtype) / 7.0
    else:
        is_safe = mod8 == 4
        is_race = torch.zeros_like(is_safe, dtype=torch.bool)
        hrs_to_safe = torch.remainder(4 - mod8, 8).to(dtype) / 4.0
    return {
        'hours_mod8': mod8,
        'is_safe_pre_settle': is_safe,
        'is_race_bar': is_race,
        'hrs_to_safe_norm': hrs_to_safe,
    }


# ==============================================================================
# 4. Strictly Momentum-Isolated Carry + Basis + Funding-Term-Structure Extractor
#    (Both Batch Vectorized AND Exact O(1) Streaming Recurrent State!)
# ==============================================================================

def _atanh_safe(x: torch.Tensor, clip: float = 0.995) -> torch.Tensor:
    return torch.atanh(torch.clamp(x, -float(clip), float(clip)))


def _compute_inversion_hazard(
    f_last_odd: torch.Tensor,
    f_med_odd: torch.Tensor,
    f_long_odd: torch.Tensor,
    prem_fast_odd: torch.Tensor,
    basis_calm: torch.Tensor,
    af: torch.Tensor,
) -> torch.Tensor:
    """Pure Carry+Basis funding-inversion & term-flip hazard in [0, 1] (ZERO momentum, 0.00e+00 even!).

    Fires when:
      1. Leading fast basis has ALREADY flipped opposite to trailing medium funding (`-f_med * prem_fast > 0`).
      2. Spot funding has ALREADY inverted opposite to structural 28d funding (`-f_last * f_long > 0`).
      3. Basis range turbulence spikes (`0.55 - basis_calm > 0`).
    """
    inv_bf_conflict = torch.relu(-(f_med_odd * prem_fast_odd))
    inv_term_flip = torch.relu(-(f_last_odd * f_long_odd))
    inv_turb = torch.relu(0.55 - basis_calm)
    raw = 1.5 * inv_bf_conflict + 1.2 * inv_term_flip + 0.6 * inv_turb
    return torch.where(af > 0.5, torch.clamp(raw, 0.0, 1.0), torch.zeros_like(af))


def extract_carry_basis_physics_torch(
    X_odd: torch.Tensor,
    X_even: torch.Tensor,
    vol_ref: torch.Tensor,
    v6: torch.Tensor,
    alive: torch.Tensor,
    hours_utc: torch.Tensor,
    cfg: CarryBasisConfig,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Build strictly causal, momentum-isolated `[T, N, 8]` sign-odd & `[T, N, 8]` sign-even panels.

    CRITICAL MOMENTUM FIREWALL:
      ONLY slices allowed Carry/Basis/Funding indices from `X_odd` and pure BasisRange from `X_even`.
      NO momentum, price-return, idio-return, taker-flow, crowd/LSR, OI, or momentum-dispersion
      channel is EVER indexed.
    """
    dtype = X_odd.dtype
    dev = X_odd.device
    t_len, n_coins = int(X_odd.shape[0]), int(X_odd.shape[1])
    af = (alive > 0.5).to(dtype)
    n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)
    bpd = float(cfg.bars_per_day)

    v_floor = 0.002 if cfg.freq == '1h' else 0.005
    v_ref = torch.where(af > 0.5, vol_ref.to(dtype).clamp(min=v_floor), torch.full_like(af, v_floor))
    v_fast = torch.where(af > 0.5, v6.to(dtype).clamp(min=v_floor), torch.full_like(af, v_floor))

    clk = compute_settlement_clock_masks(hours_utc, bar_hours=cfg.bar_hours, device=dev, dtype=dtype)
    safe_mask_tn = clk['is_safe_pre_settle'].to(dtype).unsqueeze(-1) * af
    hrs_to_safe_tn = clk['hrs_to_safe_norm'].to(dtype).unsqueeze(-1) * af

    span_persist = max(float(cfg.persist_days) * bpd, 2.0)
    span_calm = max(float(cfg.calm_basis_days) * bpd, 2.0)
    span_disloc = max(float(cfg.disloc_days) * bpd, 2.0)
    span_term = max(float(cfg.term_smooth_days) * bpd, 2.0)

    if cfg.freq == '4h':
        # --- SLICE-ONLY INGESTION (4h schema: works for 40, 42, 48, 54, 66, 67 odd dims!) ---
        f_last_odd = X_odd[:, :, 19] * af
        f_short_odd = X_odd[:, :, 20] * af   # f_18 (3d)
        f_med_odd = X_odd[:, :, 21] * af     # f_42 (7d)
        f_long_odd = X_odd[:, :, 22] * af    # f_168 (28d)
        f_acc_odd = X_odd[:, :, 23] * af     # term slope
        prem_cur_odd = X_odd[:, :, 26] * af
        prem_fast_odd = X_odd[:, :, 27] * af  # prem_e6 (24h)
        prem_slow_odd = X_odd[:, :, 28] * af  # prem_e42 (7d)

        prem_rng_even = torch.where(af > 0.5, X_even[:, :, 12].clamp(min=0.0), torch.zeros_like(af))

        f_last_raw = _atanh_safe(f_last_odd) * 0.0005 * af
        f_short_bar = (_atanh_safe(f_short_odd) * 0.003 / 18.0) * af
        f_med_bar = (_atanh_safe(f_med_odd) * 0.006 / 42.0) * af
        f_long_bar = (_atanh_safe(f_long_odd) * 0.020 / 168.0) * af
        prem_cur_raw = _atanh_safe(prem_cur_odd) * 0.002 * af
        prem_med_raw = _atanh_safe(prem_slow_odd) * 0.002 * af
        fund_to_prem_mult = 6.0
        f_spot_bar = f_last_raw / 2.0
        term_slope_raw = (f_short_bar - f_long_bar) + 0.25 * (_atanh_safe(f_acc_odd) * 0.0002 * af)
        term_curv_raw = f_spot_bar - 2.0 * f_med_bar + f_long_bar
        basis_calm = torch.where(af > 0.5, (1.0 - prem_rng_even).clamp(0.10, 1.50), torch.zeros_like(af))
    elif cfg.freq == '1h':
        # --- SLICE-ONLY INGESTION (1h schema: 36 odd; excludes 0..17 price, 22 stale clock, 30..35 crowd) ---
        f_last_odd = X_odd[:, :, 18] * af
        f_short_odd = X_odd[:, :, 19] * af    # c_fund_24h (1d)
        f_med_odd = X_odd[:, :, 20] * af      # c_fund_168h (7d)
        prem_cur_odd = X_odd[:, :, 23] * af   # c_basis_prem1h
        prem_fast_odd = X_odd[:, :, 24] * af  # c_basis_prem6h
        prem_slow_odd = X_odd[:, :, 26] * af  # c_basis_prem168h

        f_last_raw = _atanh_safe(f_last_odd) * 0.0005 * af
        f_short_bar = (_atanh_safe(f_short_odd) * 0.0015 / 24.0) * af
        f_med_bar = (_atanh_safe(f_med_odd) * 0.0060 / 168.0) * af
        f_long_bar = causal_ewma_torch(f_med_bar, span=span_persist) * af
        f_long_odd = torch.where(af > 0.5, torch.tanh(f_long_bar * 672.0 / 0.020), torch.zeros_like(af))
        prem_cur_raw = _atanh_safe(prem_cur_odd) * 0.002 * af
        prem_med_raw = _atanh_safe(prem_slow_odd) * 0.002 * af
        fund_to_prem_mult = 24.0
        f_spot_bar = f_last_raw / 8.0
        term_slope_raw = f_short_bar - f_long_bar
        term_curv_raw = f_spot_bar - 2.0 * f_med_bar + f_long_bar
        prem_rng_raw = causal_rolling_range_torch(prem_cur_raw, af, window=int(cfg.basis_range_hours))
        prem_rng_even = torch.where(af > 0.5, torch.tanh(prem_rng_raw / 0.004), torch.zeros_like(af))
        basis_calm = torch.where(af > 0.5, (1.0 - prem_rng_even).clamp(0.10, 1.50), torch.zeros_like(af))
    else:
        raise ValueError(f'Unsupported freq={cfg.freq!r}; expected "4h" or "1h".')

    # --- 8 PURE CARRY / BASIS / FUNDING-TERM-STRUCTURE SIGN-ODD LAWS ---
    f_sign_smooth = torch.where(af > 0.5, torch.tanh(f_last_raw / (0.04 * v_ref)), torch.zeros_like(af))
    cb_fund_persist_slow = -exact_odd_rank_cs(causal_ewma_torch(f_sign_smooth, span_persist), af)

    f_yield = torch.where(af > 0.5, (0.60 * f_med_bar + 0.40 * f_long_bar) / v_ref, torch.zeros_like(af))
    cb_fund_yield_volnorm = -exact_odd_rank_cs(causal_ewma_torch(f_yield, span_term), af)

    slope_vn = torch.where(af > 0.5, term_slope_raw / v_ref, torch.zeros_like(af))
    cb_fund_term_slope = -exact_odd_rank_cs(causal_ewma_torch(slope_vn, span_term), af)

    curv_vn = torch.where(af > 0.5, term_curv_raw / v_ref, torch.zeros_like(af))
    cb_fund_term_curv = -exact_odd_rank_cs(causal_ewma_torch(curv_vn, span_term), af)

    calm_basis_raw = torch.where(af > 0.5, (prem_med_raw / v_ref) * basis_calm, torch.zeros_like(af))
    cb_calm_basis_carry = -exact_odd_rank_cs(causal_ewma_torch(calm_basis_raw, span_calm), af)

    prem_sign_smooth = torch.where(af > 0.5, torch.tanh(prem_cur_raw / (0.04 * v_ref)), torch.zeros_like(af))
    cb_basis_fip_persist = -exact_odd_rank_cs(causal_ewma_torch(prem_sign_smooth, span_persist), af)

    bf_disloc_raw = torch.where(
        af > 0.5,
        ((prem_med_raw - fund_to_prem_mult * f_long_bar) / v_ref) * basis_calm,
        torch.zeros_like(af),
    )
    cb_bf_disloc_calm = -exact_odd_rank_cs(causal_ewma_torch(bf_disloc_raw, span_disloc), af)

    confirm_even = 0.5 + 0.5 * torch.tanh(f_last_odd * prem_fast_odd * 4.0)
    cb_presettle_carry_safe = (-f_last_odd * confirm_even * safe_mask_tn) * af

    cb_odd = torch.stack([
        cb_fund_persist_slow,
        cb_fund_yield_volnorm,
        cb_fund_term_slope,
        cb_fund_term_curv,
        cb_calm_basis_carry,
        cb_basis_fip_persist,
        cb_bf_disloc_calm,
        cb_presettle_carry_safe,
    ], dim=-1)

    # --- 8 PURE CARRY / BASIS / VOL / SETTLEMENT-CLOCK / INVERSION SIGN-EVEN CHANNELS ---
    ce_basis_calm = torch.where(af > 0.5, basis_calm - 1.0, torch.zeros_like(af))
    ce_bf_agree = torch.where(af > 0.5, torch.tanh(f_med_odd * prem_slow_odd * 4.0), torch.zeros_like(af))
    ce_bf_disloc_mag = torch.where(
        af > 0.5,
        torch.tanh(torch.abs(prem_med_raw - fund_to_prem_mult * f_long_bar) / v_ref * 8.0),
        torch.zeros_like(af),
    )
    comb_sq = (0.5 * (f_med_odd * f_med_odd + prem_slow_odd * prem_slow_odd)) * af
    disp_rms = torch.sqrt(exact_sym_sum(comb_sq, dim=-1, keepdim=True) / n_alive + 1e-8)
    ce_carry_disp = torch.where(af > 0.5, torch.tanh((disp_rms - 0.25) * 3.0).expand(t_len, n_coins), torch.zeros_like(af))
    ce_vol_expand = torch.where(af > 0.5, torch.tanh(torch.log(v_fast / v_ref)), torch.zeros_like(af))
    ce_settle_safe_window = safe_mask_tn
    ce_hours_to_safe_settle = hrs_to_safe_tn
    ce_inv_hazard = _compute_inversion_hazard(f_last_odd, f_med_odd, f_long_odd, prem_fast_odd, basis_calm, af)

    ce_even = torch.stack([
        ce_basis_calm,
        ce_bf_agree,
        ce_bf_disloc_mag,
        ce_carry_disp,
        ce_vol_expand,
        ce_settle_safe_window,
        ce_hours_to_safe_settle,
        ce_inv_hazard,
    ], dim=-1)

    aux = {
        'f_last_odd': f_last_odd,
        'prem_fast_odd': prem_fast_odd,
        'basis_calm': basis_calm,
        'inv_hazard': ce_inv_hazard,
        'is_safe_pre_settle': clk['is_safe_pre_settle'],
        'is_race_bar': clk['is_race_bar'],
        'hours_mod8': clk['hours_mod8'],
    }
    return cb_odd, ce_even, aux


@dataclass
class CarryBasisRecurrentState:
    """Exact O(1)-memory streaming causal state matching `extract_carry_basis_physics_torch` to 0.00e+00."""

    step: int
    ewma_f_long: torch.Tensor | None
    ewma_f_sign: torch.Tensor
    ewma_f_yield: torch.Tensor
    ewma_slope: torch.Tensor
    ewma_curv: torch.Tensor
    ewma_calm_b: torch.Tensor
    ewma_prem_sign: torch.Tensor
    ewma_disloc: torch.Tensor
    prem_buf: torch.Tensor | None       # [<=W, B, N] for 1h causal rolling range
    alive_buf: torch.Tensor | None      # [<=W, B, N] bool for 1h causal rolling range


def _ewma_step(prev: torch.Tensor | None, cur: torch.Tensor, span: float) -> torch.Tensor:
    if prev is None:
        return cur
    alpha = 2.0 / (max(float(span), 1.0) + 1.0)
    return alpha * cur + (1.0 - alpha) * prev


def step_carry_basis_physics_torch(
    X_odd_t: torch.Tensor,
    X_even_t: torch.Tensor,
    vol_ref_t: torch.Tensor,
    v6_t: torch.Tensor,
    alive_t: torch.Tensor,
    hours_utc_t: torch.Tensor,
    cfg: CarryBasisConfig,
    state: CarryBasisRecurrentState | None = None,
) -> tuple[torch.Tensor, torch.Tensor, CarryBasisRecurrentState, dict[str, torch.Tensor]]:
    """Single-step batched `[B, N, ...]` streaming physics extractor with 0.00e+00 batch parity!

    Directly supports online live execution and batched V18 SHAC rollouts (`[B, N, D]`).
    """
    dtype = X_odd_t.dtype
    dev = X_odd_t.device
    b_sz, n_coins = int(X_odd_t.shape[0]), int(X_odd_t.shape[1])
    af = (alive_t > 0.5).to(dtype)
    n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)
    bpd = float(cfg.bars_per_day)

    v_floor = 0.002 if cfg.freq == '1h' else 0.005
    v_ref = torch.where(af > 0.5, vol_ref_t.to(dtype).clamp(min=v_floor), torch.full_like(af, v_floor))
    v_fast = torch.where(af > 0.5, v6_t.to(dtype).clamp(min=v_floor), torch.full_like(af, v_floor))

    clk = compute_settlement_clock_masks(hours_utc_t, bar_hours=cfg.bar_hours, device=dev, dtype=dtype)
    safe_mask_bn = clk['is_safe_pre_settle'].to(dtype).view(b_sz, 1) * af
    hrs_to_safe_bn = clk['hrs_to_safe_norm'].to(dtype).view(b_sz, 1) * af

    span_persist = max(float(cfg.persist_days) * bpd, 2.0)
    span_calm = max(float(cfg.calm_basis_days) * bpd, 2.0)
    span_disloc = max(float(cfg.disloc_days) * bpd, 2.0)
    span_term = max(float(cfg.term_smooth_days) * bpd, 2.0)

    if cfg.freq == '4h':
        f_last_odd = X_odd_t[:, :, 19] * af
        f_short_odd = X_odd_t[:, :, 20] * af
        f_med_odd = X_odd_t[:, :, 21] * af
        f_long_odd = X_odd_t[:, :, 22] * af
        f_acc_odd = X_odd_t[:, :, 23] * af
        prem_cur_odd = X_odd_t[:, :, 26] * af
        prem_fast_odd = X_odd_t[:, :, 27] * af
        prem_slow_odd = X_odd_t[:, :, 28] * af

        prem_rng_even = torch.where(af > 0.5, X_even_t[:, :, 12].clamp(min=0.0), torch.zeros_like(af))
        f_last_raw = _atanh_safe(f_last_odd) * 0.0005 * af
        f_short_bar = (_atanh_safe(f_short_odd) * 0.003 / 18.0) * af
        f_med_bar = (_atanh_safe(f_med_odd) * 0.006 / 42.0) * af
        f_long_bar = (_atanh_safe(f_long_odd) * 0.020 / 168.0) * af
        prem_cur_raw = _atanh_safe(prem_cur_odd) * 0.002 * af
        prem_med_raw = _atanh_safe(prem_slow_odd) * 0.002 * af
        fund_to_prem_mult = 6.0
        f_spot_bar = f_last_raw / 2.0
        term_slope_raw = (f_short_bar - f_long_bar) + 0.25 * (_atanh_safe(f_acc_odd) * 0.0002 * af)
        term_curv_raw = f_spot_bar - 2.0 * f_med_bar + f_long_bar
        basis_calm = torch.where(af > 0.5, (1.0 - prem_rng_even).clamp(0.10, 1.50), torch.zeros_like(af))
        new_ewma_f_long = None
        new_prem_buf = None
        new_alive_buf = None
    elif cfg.freq == '1h':
        f_last_odd = X_odd_t[:, :, 18] * af
        f_short_odd = X_odd_t[:, :, 19] * af
        f_med_odd = X_odd_t[:, :, 20] * af
        prem_cur_odd = X_odd_t[:, :, 23] * af
        prem_fast_odd = X_odd_t[:, :, 24] * af
        prem_slow_odd = X_odd_t[:, :, 26] * af

        f_last_raw = _atanh_safe(f_last_odd) * 0.0005 * af
        f_short_bar = (_atanh_safe(f_short_odd) * 0.0015 / 24.0) * af
        f_med_bar = (_atanh_safe(f_med_odd) * 0.0060 / 168.0) * af
        prev_fl = None if state is None else state.ewma_f_long
        new_ewma_f_long = _ewma_step(prev_fl, f_med_bar, span_persist)
        f_long_bar = new_ewma_f_long * af
        f_long_odd = torch.where(af > 0.5, torch.tanh(f_long_bar * 672.0 / 0.020), torch.zeros_like(af))
        prem_cur_raw = _atanh_safe(prem_cur_odd) * 0.002 * af
        prem_med_raw = _atanh_safe(prem_slow_odd) * 0.002 * af
        fund_to_prem_mult = 24.0
        f_spot_bar = f_last_raw / 8.0
        term_slope_raw = f_short_bar - f_long_bar
        term_curv_raw = f_spot_bar - 2.0 * f_med_bar + f_long_bar

        w = max(int(cfg.basis_range_hours), 1)
        cur_p = prem_cur_raw.unsqueeze(0)
        cur_a = (af > 0.5).unsqueeze(0)
        if state is None or state.prem_buf is None or state.alive_buf is None:
            new_prem_buf = cur_p
            new_alive_buf = cur_a
        else:
            new_prem_buf = torch.cat([state.prem_buf, cur_p], dim=0)[-w:]
            new_alive_buf = torch.cat([state.alive_buf, cur_a], dim=0)[-w:]
        hi = torch.where(new_alive_buf, new_prem_buf, torch.full_like(new_prem_buf, -1e9)).max(dim=0).values
        lo = torch.where(new_alive_buf, new_prem_buf, torch.full_like(new_prem_buf, 1e9)).min(dim=0).values
        valid_r = new_alive_buf.any(dim=0) & (af > 0.5)
        prem_rng_raw = torch.where(valid_r, (hi - lo).clamp(min=0.0), torch.zeros_like(af))
        prem_rng_even = torch.where(af > 0.5, torch.tanh(prem_rng_raw / 0.004), torch.zeros_like(af))
        basis_calm = torch.where(af > 0.5, (1.0 - prem_rng_even).clamp(0.10, 1.50), torch.zeros_like(af))
    else:
        raise ValueError(f'Unsupported freq={cfg.freq!r}')

    f_sign_smooth = torch.where(af > 0.5, torch.tanh(f_last_raw / (0.04 * v_ref)), torch.zeros_like(af))
    f_yield = torch.where(af > 0.5, (0.60 * f_med_bar + 0.40 * f_long_bar) / v_ref, torch.zeros_like(af))
    slope_vn = torch.where(af > 0.5, term_slope_raw / v_ref, torch.zeros_like(af))
    curv_vn = torch.where(af > 0.5, term_curv_raw / v_ref, torch.zeros_like(af))
    calm_basis_raw = torch.where(af > 0.5, (prem_med_raw / v_ref) * basis_calm, torch.zeros_like(af))
    prem_sign_smooth = torch.where(af > 0.5, torch.tanh(prem_cur_raw / (0.04 * v_ref)), torch.zeros_like(af))
    bf_disloc_raw = torch.where(
        af > 0.5,
        ((prem_med_raw - fund_to_prem_mult * f_long_bar) / v_ref) * basis_calm,
        torch.zeros_like(af),
    )

    ew_fs = _ewma_step(None if state is None else state.ewma_f_sign, f_sign_smooth, span_persist)
    ew_fy = _ewma_step(None if state is None else state.ewma_f_yield, f_yield, span_term)
    ew_sl = _ewma_step(None if state is None else state.ewma_slope, slope_vn, span_term)
    ew_cv = _ewma_step(None if state is None else state.ewma_curv, curv_vn, span_term)
    ew_cb = _ewma_step(None if state is None else state.ewma_calm_b, calm_basis_raw, span_calm)
    ew_ps = _ewma_step(None if state is None else state.ewma_prem_sign, prem_sign_smooth, span_persist)
    ew_dl = _ewma_step(None if state is None else state.ewma_disloc, bf_disloc_raw, span_disloc)

    confirm_even = 0.5 + 0.5 * torch.tanh(f_last_odd * prem_fast_odd * 4.0)
    cb_odd_t = torch.stack([
        -exact_odd_rank_cs(ew_fs, af),
        -exact_odd_rank_cs(ew_fy, af),
        -exact_odd_rank_cs(ew_sl, af),
        -exact_odd_rank_cs(ew_cv, af),
        -exact_odd_rank_cs(ew_cb, af),
        -exact_odd_rank_cs(ew_ps, af),
        -exact_odd_rank_cs(ew_dl, af),
        (-f_last_odd * confirm_even * safe_mask_bn) * af,
    ], dim=-1)

    ce_basis_calm = torch.where(af > 0.5, basis_calm - 1.0, torch.zeros_like(af))
    ce_bf_agree = torch.where(af > 0.5, torch.tanh(f_med_odd * prem_slow_odd * 4.0), torch.zeros_like(af))
    ce_bf_disloc_mag = torch.where(
        af > 0.5,
        torch.tanh(torch.abs(prem_med_raw - fund_to_prem_mult * f_long_bar) / v_ref * 8.0),
        torch.zeros_like(af),
    )
    comb_sq = (0.5 * (f_med_odd * f_med_odd + prem_slow_odd * prem_slow_odd)) * af
    disp_rms = torch.sqrt(exact_sym_sum(comb_sq, dim=-1, keepdim=True) / n_alive + 1e-8)
    ce_carry_disp = torch.where(af > 0.5, torch.tanh((disp_rms - 0.25) * 3.0).expand(b_sz, n_coins), torch.zeros_like(af))
    ce_vol_expand = torch.where(af > 0.5, torch.tanh(torch.log(v_fast / v_ref)), torch.zeros_like(af))
    ce_inv_hazard = _compute_inversion_hazard(f_last_odd, f_med_odd, f_long_odd, prem_fast_odd, basis_calm, af)

    ce_even_t = torch.stack([
        ce_basis_calm,
        ce_bf_agree,
        ce_bf_disloc_mag,
        ce_carry_disp,
        ce_vol_expand,
        safe_mask_bn,
        hrs_to_safe_bn,
        ce_inv_hazard,
    ], dim=-1)

    new_state = CarryBasisRecurrentState(
        step=(0 if state is None else state.step + 1),
        ewma_f_long=new_ewma_f_long,
        ewma_f_sign=ew_fs,
        ewma_f_yield=ew_fy,
        ewma_slope=ew_sl,
        ewma_curv=ew_cv,
        ewma_calm_b=ew_cb,
        ewma_prem_sign=ew_ps,
        ewma_disloc=ew_dl,
        prem_buf=new_prem_buf,
        alive_buf=new_alive_buf,
    )
    aux_t = {
        'f_last_odd': f_last_odd,
        'prem_fast_odd': prem_fast_odd,
        'basis_calm': basis_calm,
        'inv_hazard': ce_inv_hazard,
        'is_safe_pre_settle': clk['is_safe_pre_settle'],
        'is_race_bar': clk['is_race_bar'],
    }
    return cb_odd_t, ce_even_t, new_state, aux_t


# ==============================================================================
# 5. Firm / SCAD Differentiable Deadband & Exact C0 (MaxNet <= 0.05) Projection
# ==============================================================================

def project_c0_exact_torch(
    w: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    rel_share_cap: float = 0.115,
    zero_center: bool = True,
) -> torch.Tensor:
    """Provably exact C0 projection (`|w_i| <= max_coin`, `gross <= max_gross`, `|net| <= max_net`,
    `dead == 0.0`) with bit-exact `0.00e+00` sign-oddness AND `0.00e+00` permutation equivariance.
    """
    af = (alive_f > 0.5).to(w.dtype)
    n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)
    w = w * af
    eff_net = float(max_net) if zero_center else max(float(max_net), 0.50)

    for _ in range(6):
        if zero_center:
            mean_w = exact_sym_sum(w, dim=-1, keepdim=True) / n_alive
            w = (w - mean_w) * af
        w = torch.clamp(w, -float(max_coin), float(max_coin)) * af
        if float(rel_share_cap) > 0.0:
            gross_cur = exact_sym_sum(torch.abs(w), dim=-1, keepdim=True)
            cap_rel = (float(rel_share_cap) * (16.0 / n_alive) * gross_cur).clamp(min=1e-6)
            w = torch.clamp(w, -cap_rel, cap_rel) * af

    if zero_center:
        mean_w = exact_sym_sum(w, dim=-1, keepdim=True) / n_alive
        w = (w - mean_w) * af
    w = torch.clamp(w, -float(max_coin), float(max_coin)) * af

    pos = torch.relu(w)
    neg = torch.relu(-w)
    sum_p = exact_sym_sum(pos, dim=-1, keepdim=True)
    sum_n = exact_sym_sum(neg, dim=-1, keepdim=True)
    net = sum_p - sum_n
    scale_p = torch.where(
        net > eff_net,
        (sum_n + eff_net) / sum_p.clamp(min=1e-8),
        torch.ones_like(sum_p),
    ).clamp(0.0, 1.0)
    scale_n = torch.where(
        net < -eff_net,
        (sum_p + eff_net) / sum_n.clamp(min=1e-8),
        torch.ones_like(sum_n),
    ).clamp(0.0, 1.0)
    w = (pos * scale_p - neg * scale_n) * af

    gross = exact_sym_sum(torch.abs(w), dim=-1, keepdim=True)
    gross_scale = torch.clamp(float(max_gross) / gross.clamp(min=1e-8), max=1.0)
    return (w * gross_scale) * af


def firm_deadband_step_torch(
    w_target: torch.Tensor,
    w_prev: torch.Tensor,
    alive_f: torch.Tensor,
    tau_eff: torch.Tensor,
    *,
    alpha_eff: float | torch.Tensor = 0.35,
    firm_upper_mult: float | None = 2.5,
    active_set_zc: bool = True,
    ste_smooth_mix: float = 0.15,
    bypass_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact `0.00e+00` sign-odd & perm-equivariant Firm/SCAD proximal deadband update.

    Returns `(w_next, has_active_trade)`:
      - `|dw| <= tau`: exact `0.0` trade (no churn!)
      - `tau < |dw| < gamma * tau`: smooth linear ramp `( |dw| - tau ) / ( (gamma - 1) * tau )`
      - `|dw| >= gamma * tau`: unbiased `1.0 * dw` (ZERO large-move shrinkage bias!)
      - When `firm_upper_mult is None`: falls back to exact L1 proximal soft-thresholding.
    """
    af = (alive_f > 0.5).to(w_target.dtype)
    dw = (w_target - w_prev) * af
    abs_dw = torch.abs(dw)
    tau_safe = torch.clamp(tau_eff, min=0.0) * af
    if bypass_mask is not None:
        tau_use = torch.where(bypass_mask > 0.5, torch.zeros_like(tau_safe), tau_safe)
    else:
        tau_use = tau_safe

    if firm_upper_mult is not None and float(firm_upper_mult) > 1.0:
        span = (float(firm_upper_mult) - 1.0) * tau_use + 1e-12
        shrink_exact = torch.where(
            tau_use <= 1e-12,
            torch.ones_like(abs_dw),
            torch.clamp((abs_dw - tau_use) / span, 0.0, 1.0),
        )
    else:
        shrink_exact = torch.where(
            tau_use <= 1e-12,
            torch.ones_like(abs_dw),
            torch.relu(abs_dw - tau_use) / (abs_dw + 1e-12),
        )
    dw_hard = (dw * shrink_exact) * af

    if active_set_zc:
        act = ((torch.abs(dw_hard.detach()) > 1e-12) & (af > 0.5)).to(dw.dtype)
        n_act = exact_sym_sum(act, dim=-1, keepdim=True)
        has_pair = (n_act >= 2.0).to(dw.dtype)
        mean_act_hard = exact_sym_sum(dw_hard * act, dim=-1, keepdim=True) / n_act.clamp(min=1.0)
        dw_exec_hard = (dw_hard - mean_act_hard * act) * act * has_pair
        has_trade = (n_act.squeeze(-1) >= 2.0)
    else:
        dw_exec_hard = dw_hard
        has_trade = (exact_sym_sum(torch.abs(dw_hard.detach()), dim=-1) > 1e-12)

    if float(ste_smooth_mix) > 0.0 and torch.is_grad_enabled():
        sharp = 0.25 * tau_use + 1e-5
        shrink_soft = torch.sigmoid((abs_dw - tau_use) / sharp)
        dw_soft = (dw * shrink_soft) * af
        if active_set_zc:
            n_al = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)
            dw_soft_zc = (dw_soft - exact_sym_sum(dw_soft, dim=-1, keepdim=True) / n_al) * af
        else:
            dw_soft_zc = dw_soft
        dw_grad = (1.0 - float(ste_smooth_mix)) * dw_exec_hard + float(ste_smooth_mix) * dw_soft_zc
        dw_exec = dw_exec_hard.detach() + (dw_grad - dw_grad.detach())
    else:
        dw_exec = dw_exec_hard

    w_next = (w_prev + alpha_eff * dw_exec) * af
    return w_next, has_trade


def apply_presettle_adverse_guard_step(
    w_cur: torch.Tensor,
    f_last_odd: torch.Tensor,
    prem_fast_odd: torch.Tensor,
    alive_f: torch.Tensor,
    cfg: CarryBasisConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure carry+basis pre-settlement adverse-funding trim executed strictly at `hr % 8 == 6`.

    Trims ONLY positions about to PAY extreme adverse funding confirmed by adverse short basis:
        pay_fund = relu(sgn(w) * f_last_odd)     (strictly sign-even!)
        adv_prem = relu(sgn(w) * prem_fast_odd)  (strictly sign-even!)
    Zero momentum channels used; bit-exact `0.00e+00` sign-odd & perm-equivariant.
    """
    af = (alive_f > 0.5).to(w_cur.dtype)
    sgn = torch.sign(w_cur.detach())
    pay_fund = torch.relu(sgn * f_last_odd)
    adv_prem = torch.relu(sgn * prem_fast_odd)

    f_exc = torch.clamp((pay_fund - float(cfg.presettle_fund_thresh)) / max(1.0 - float(cfg.presettle_fund_thresh), 1e-4), 0.0, 1.0)
    p_exc = torch.clamp((adv_prem - float(cfg.presettle_prem_thresh)) / max(1.0 - float(cfg.presettle_prem_thresh), 1e-4), 0.0, 1.0)
    trig = (f_exc * p_exc) * af
    fired = exact_sym_sum(trig, dim=-1) > 1e-8

    damp = 1.0 - float(cfg.presettle_trim_strength) * trig
    w_trimmed = (w_cur * damp) * af
    w_out = torch.where(
        fired.unsqueeze(-1),
        project_c0_exact_torch(
            w_trimmed,
            af,
            max_coin=cfg.max_coin,
            max_net=cfg.max_net,
            max_gross=cfg.max_gross,
            rel_share_cap=cfg.rel_share_cap,
            zero_center=cfg.zero_center,
        ),
        w_cur * af,
    )
    return w_out, fired


def risk_scale_carry_score_torch(
    score: torch.Tensor,
    alive_f: torch.Tensor,
    vol_ref: torch.Tensor,
    cfg: CarryBasisConfig,
    *,
    cov_t: torch.Tensor | None = None,
    p_corr_t: torch.Tensor | None = None,
    mkt_beta_t: torch.Tensor | None = None,
    conv_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact sign-odd & perm-equivariant target weight sizing from pure carry/basis score."""
    af = (alive_f > 0.5).to(score.dtype)
    n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)

    a_c = score * af
    if cfg.zero_center:
        a_c = (a_c - exact_sym_sum(a_c, dim=-1, keepdim=True) / n_alive) * af

    rms_ac = torch.sqrt(exact_sym_sum(a_c * a_c, dim=-1) / n_alive.squeeze(-1) + 1e-12)
    conv_gate = 0.45 + 0.55 * torch.tanh(rms_ac / max(float(cfg.conviction_knee), 1e-5))
    if conv_scale is not None:
        conv_gate = conv_gate * conv_scale

    if p_corr_t is not None and float(cfg.corr_lam) > 1e-8:
        a_p = exact_sym_sum(p_corr_t * a_c.unsqueeze(-2), dim=-1) * af
        if cfg.zero_center:
            a_p = (a_p - exact_sym_sum(a_p, dim=-1, keepdim=True) / n_alive) * af
    else:
        a_p = a_c

    v_floor_abs = 0.002 if cfg.freq == '1h' else 0.005
    v_clean = torch.where(af > 0.5, vol_ref.clamp(min=v_floor_abs), torch.zeros_like(vol_ref))
    v_mean = exact_sym_sum(v_clean, dim=-1, keepdim=True) / n_alive
    v_eff = torch.maximum(vol_ref.clamp(min=v_floor_abs), float(cfg.vol_floor_rel) * v_mean).clamp(min=v_floor_abs)

    w_risk = (a_p / torch.pow(v_eff, float(cfg.vol_power))) * af
    if cfg.zero_center:
        w_risk = (w_risk - exact_sym_sum(w_risk, dim=-1, keepdim=True) / n_alive) * af

    if mkt_beta_t is not None and float(cfg.beta_neut) > 0.0:
        b_mean = exact_sym_sum(mkt_beta_t * af, dim=-1, keepdim=True) / n_alive
        bt = (mkt_beta_t - b_mean) * af
        bt_dot = exact_sym_sum(w_risk * bt, dim=-1, keepdim=True)
        bt_norm2 = exact_sym_sum(bt * bt, dim=-1, keepdim=True).clamp(min=1e-6)
        w_risk = (w_risk - float(cfg.beta_neut) * (bt_dot / bt_norm2) * bt) * af
        if cfg.zero_center:
            w_risk = (w_risk - exact_sym_sum(w_risk, dim=-1, keepdim=True) / n_alive) * af

    if cov_t is not None:
        cov_w = exact_sym_sum(cov_t * w_risk.unsqueeze(-2), dim=-1)
        var_p = exact_sym_sum(w_risk * cov_w, dim=-1).clamp(min=1e-12)
    else:
        var_p = exact_sym_sum((w_risk * v_eff) ** 2, dim=-1).clamp(min=1e-12)
    vol_ann = torch.sqrt(var_p) * math.sqrt(float(cfg.bars_per_year))

    # Round 3: Scale-down-only Effective-Breadth (N_eff) guard against flat-funding single-coin concentration
    if cfg.enable_breadth_guard:
        w_abs = torch.abs(w_risk) * af
        gross_r = exact_sym_sum(w_abs, dim=-1, keepdim=True).clamp(min=1e-12)
        shares = w_abs / gross_r
        hhi = exact_sym_sum(shares * shares, dim=-1).clamp(min=1e-8)
        n_eff = 1.0 / hhi
        breadth_frac = n_eff / n_alive.squeeze(-1)
        b_scale = torch.clamp(
            breadth_frac / max(float(cfg.min_eff_breadth_frac), 1e-4),
            min=float(cfg.breadth_scale_floor),
            max=1.0,
        )
    else:
        b_scale = torch.ones_like(conv_gate)

    target_ann = float(cfg.target_vol_ann) * conv_gate * b_scale
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * af
    return w_target


# ==============================================================================
# 6. Model A: Zero-Parameter Canonical Carry + Basis Specialist
# ==============================================================================

class CanonicalCarryBasisSpecialist:
    """Zero-parameter canonical Pure Carry + Basis + Funding-Term-Structure Specialist.

    Locked theoretical pre-2024 priors (0 trainable parameters), strictly momentum-isolated,
    bit-exact `0.00e+00` sign-odd / perm-equivariant / causal, `hr%8==6` settlement-safe,
    Round 2 funding-inversion shielded, Firm/SCAD deadband controlled, and exact C0 projected.
    """

    def __init__(self, cfg: CarryBasisConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else CarryBasisConfig.for_1h()

    def score_step(
        self,
        cb_odd_t: torch.Tensor,
        ce_even_t: torch.Tensor,
        alive_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute canonical `(score, tau_mult, conv_scale)` for a batch `[B, N, ...]`."""
        c = self.cfg
        af = (alive_f > 0.5).to(cb_odd_t.dtype)
        n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)

        ce_calm = ce_even_t[..., 0]       # basis_calm - 1.0 in [-0.9, +0.5]
        ce_agree = ce_even_t[..., 1]      # tanh(f * prem * 4) in [-1, +1]
        ce_disp = ce_even_t[..., 3]       # cross-sectional carry dispersion in [-1, +1]
        ce_vexp = ce_even_t[..., 4]       # tanh(log(v6 / vol_ref)) in [-1, +1]
        ce_inv = ce_even_t[..., 7]        # funding-inversion & term-flip hazard in [0, 1]

        # Round 2 Pure Carry/Basis Inversion Shield: dampen stale trailing funding pillars
        # while preserving real-time leading basis & term-structure transition signals!
        if c.enable_inversion_shield:
            stale_mult = (1.0 - float(c.inv_shield_funding_damp) * ce_inv).clamp(0.15, 1.0)
            lead_mult = (1.0 + float(c.inv_shield_lead_boost) * ce_inv).clamp(1.0, 1.4)
        else:
            stale_mult = torch.ones_like(ce_inv)
            lead_mult = torch.ones_like(ce_inv)

        raw_odd = (
            float(c.w_fund_persist) * stale_mult * cb_odd_t[..., 0]
            + float(c.w_fund_yield) * stale_mult * cb_odd_t[..., 1]
            + float(c.w_term_slope) * lead_mult * cb_odd_t[..., 2]
            + float(c.w_term_curv_damp) * cb_odd_t[..., 3]
            + float(c.w_calm_basis) * lead_mult * cb_odd_t[..., 4]
            + float(c.w_basis_fip) * cb_odd_t[..., 5]
            + float(c.w_bf_disloc) * lead_mult * cb_odd_t[..., 6]
            + float(c.w_presettle_safe) * cb_odd_t[..., 7]
        ) * af

        coin_conf = (0.80 + 0.20 * torch.tanh(ce_calm * 2.0)) * (0.85 + 0.15 * ce_agree)
        score = (raw_odd * coin_conf) * af

        # Widen deadband in vol expansion / disagreement; modestly tighten when calm & agreed
        tau_mult = torch.exp(0.30 * torch.relu(ce_vexp) - 0.15 * ce_agree).clamp(0.70, 1.65)

        # Scale-down-only portfolio conviction: responds to carry dispersion AND market-wide inversion hazard
        disp_bar = exact_sym_sum(ce_disp * af, dim=-1) / n_alive.squeeze(-1)
        conv_disp = (0.75 + 0.25 * torch.tanh(disp_bar + 0.35)).clamp(0.50, 1.0)
        if c.enable_inversion_shield:
            inv_bar = exact_sym_sum(ce_inv * af, dim=-1) / n_alive.squeeze(-1)
            inv_scale = torch.clamp(
                1.0 - float(c.inv_port_scale_slope) * torch.relu(inv_bar - float(c.inv_port_scale_thresh)),
                min=float(c.inv_port_scale_floor),
                max=1.0,
            )
            conv_scale = (conv_disp * inv_scale).clamp(0.35, 1.0)
        else:
            conv_scale = conv_disp
        return score, tau_mult, conv_scale

    @torch.no_grad()
    def rollout_sequence(
        self,
        X_odd: torch.Tensor,
        X_even: torch.Tensor,
        vol_ref: torch.Tensor,
        v6: torch.Tensor,
        alive: torch.Tensor,
        hours_utc: torch.Tensor,
        *,
        cov_shrunk: torch.Tensor | None = None,
        p_corr: torch.Tensor | None = None,
        mkt_beta: torch.Tensor | None = None,
        start_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Run full causal rollout over `[T, N]` returning C0-compliant weights & telemetry."""
        return rollout_carry_basis_specialist(
            self,
            X_odd=X_odd,
            X_even=X_even,
            vol_ref=vol_ref,
            v6=v6,
            alive=alive,
            hours_utc=hours_utc,
            cfg=self.cfg,
            cov_shrunk=cov_shrunk,
            p_corr=p_corr,
            mkt_beta=mkt_beta,
            start_idx=start_idx,
        )


# ==============================================================================
# 7. Model B: Tiny Differentiable PyTorch Equivariant Specialist Head (V18-Ready)
# ==============================================================================

class EquivariantCarryBasisV18Head(nn.Module):
    """Tiny (~1.4k-param) Differentiable Bit-Exact Equivariant Carry+Basis Specialist for V18.

    Guarantees:
      - `0.00e+00` FP32 sign-odd equivariance (`score(-X) == -score(X)`)
      - `0.00e+00` FP32 coin-permutation equivariance (`score(P X) == P score(X)`)
      - `0.00e+00` momentum-channel dependence (operates ONLY on sealed 8-odd / 8-even CB panels)
      - Anchored around the zero-parameter canonical baseline for stable low-turnover V18 SHAC init!
    """

    def __init__(
        self,
        cb_cfg: CarryBasisConfig | None = None,
        head_cfg: V18HeadConfig | None = None,
    ) -> None:
        super().__init__()
        self.cb_cfg = cb_cfg if cb_cfg is not None else CarryBasisConfig.for_1h()
        self.head_cfg = head_cfg if head_cfg is not None else V18HeadConfig()
        self.canonical = CanonicalCarryBasisSpecialist(self.cb_cfg)

        d_o = int(self.head_cfg.d_odd)
        d_e = int(self.head_cfg.d_even)
        d_a = int(self.head_cfg.d_att)

        # Strictly zero-bias odd encoder & readout (exact sign-oddness!)
        self.odd_in_w = nn.Parameter(torch.empty(d_o, CB_ODD_DIM))
        self.odd_out_w = nn.Parameter(torch.empty(1, d_o))

        # Strictly sign-even context encoder (ingests [ce_even, cs_mean, cs_rms] = 3 * 8 = 24)
        even_in_dim = 3 * CB_EVEN_DIM
        self.even_fc1_w = nn.Parameter(torch.empty(d_e, even_in_dim))
        self.even_fc1_b = nn.Parameter(torch.zeros(d_e))
        self.even_fc2_w = nn.Parameter(torch.empty(d_e, d_e))
        self.even_fc2_b = nn.Parameter(torch.zeros(d_e))

        # Even-only pair-diff attention projections (strictly sign-even attention weights!)
        self.att_q_w = nn.Parameter(torch.empty(d_a, d_e))
        self.att_q_b = nn.Parameter(torch.zeros(d_a))
        self.att_k_w = nn.Parameter(torch.empty(d_a, d_e))
        self.att_k_b = nn.Parameter(torch.zeros(d_a))

        # Sign-even FiLM gate, per-coin deadband multiplier, and portfolio conviction head
        self.film_w = nn.Parameter(torch.empty(d_o, d_e))
        self.film_b = nn.Parameter(torch.zeros(d_o))
        self.tau_w = nn.Parameter(torch.empty(1, d_e))
        self.tau_b = nn.Parameter(torch.zeros(1))
        self.conv_w = nn.Parameter(torch.empty(1, d_e))
        self.conv_b = nn.Parameter(torch.full((1,), 0.85))

        self.residual_scale = nn.Parameter(torch.tensor(float(self.head_cfg.residual_scale_init)))
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.orthogonal_(self.odd_in_w, gain=1.0)
        nn.init.orthogonal_(self.odd_out_w, gain=0.5)
        nn.init.orthogonal_(self.even_fc1_w, gain=0.8)
        nn.init.orthogonal_(self.even_fc2_w, gain=0.8)
        nn.init.orthogonal_(self.att_q_w, gain=0.8)
        nn.init.orthogonal_(self.att_k_w, gain=0.8)
        nn.init.orthogonal_(self.film_w, gain=0.5)
        nn.init.orthogonal_(self.tau_w, gain=0.25)
        nn.init.orthogonal_(self.conv_w, gain=0.25)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def score_step(
        self,
        cb_odd_t: torch.Tensor,
        ce_even_t: torch.Tensor,
        alive_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute differentiable `(score, tau_mult, conv_scale)` for batch `[B, N, ...]`."""
        af = (alive_f > 0.5).to(cb_odd_t.dtype)
        af_e = af.unsqueeze(-1)
        n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(-1)

        s_canon, tau_canon, conv_canon = self.canonical.score_step(cb_odd_t, ce_even_t, af)

        ce_a = ce_even_t * af_e
        ce_mean = exact_sym_sum(ce_a, dim=-2, keepdim=True) / n_alive
        ce_rms = torch.sqrt(exact_sym_sum(ce_a * ce_a, dim=-2, keepdim=True) / n_alive + 1e-8)
        ce_ctx = torch.cat(
            [ce_a, ce_mean.expand_as(ce_a) * af_e, ce_rms.expand_as(ce_a) * af_e],
            dim=-1,
        )
        h_e = torch.nn.functional.gelu(exact_linear_with_bias(ce_ctx, self.even_fc1_w, self.even_fc1_b))
        h_e = torch.nn.functional.gelu(exact_linear_with_bias(h_e, self.even_fc2_w, self.even_fc2_b)) * af_e

        h_o = exact_linear_no_bias(cb_odd_t * af_e, self.odd_in_w) * af_e
        rms_o = torch.sqrt((h_o * h_o).mean(dim=-1, keepdim=True) + 1e-6)
        h_o = torch.tanh(h_o / rms_o) * af_e

        q = exact_linear_with_bias(h_e, self.att_q_w, self.att_q_b) * af_e
        k = exact_linear_with_bias(h_e, self.att_k_w, self.att_k_b) * af_e
        logits = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(dim=-1) / math.sqrt(float(self.head_cfg.d_att))
        pair_mask = af.unsqueeze(-1) * af.unsqueeze(-2)
        attn = perm_exact_softmax(logits, pair_mask, dim=-1)
        diff_ij = h_o.unsqueeze(-2) - h_o.unsqueeze(-3)
        pair_agg = exact_sym_sum(attn.unsqueeze(-1) * diff_ij, dim=-2) * af_e

        film_gamma = 2.0 * torch.sigmoid(exact_linear_with_bias(h_e, self.film_w, self.film_b))
        h_mod = (h_o + float(self.head_cfg.attn_scale) * pair_agg) * film_gamma * af_e
        s_res = exact_linear_no_bias(h_mod, self.odd_out_w).squeeze(-1) * af

        score = (float(self.head_cfg.canonical_anchor) * s_canon + self.residual_scale * s_res) * af

        tau_raw = exact_linear_with_bias(h_e, self.tau_w, self.tau_b).squeeze(-1)
        tau_learned = torch.exp(float(self.head_cfg.tau_log_cap) * torch.tanh(tau_raw))
        tau_mult = (tau_canon * tau_learned).clamp(0.50, 2.0)

        h_e_pool = exact_sym_sum(h_e, dim=-2) / n_alive.squeeze(-1)
        conv_raw = exact_linear_with_bias(h_e_pool, self.conv_w, self.conv_b).squeeze(-1)
        conv_learned = float(self.head_cfg.conv_min) + (1.0 - float(self.head_cfg.conv_min)) * torch.sigmoid(conv_raw)
        conv_scale = (0.5 * conv_canon + 0.5 * conv_learned).clamp(float(self.head_cfg.conv_min), 1.0)
        return score, tau_mult, conv_scale

    def forward(
        self,
        cb_odd_t: torch.Tensor,
        ce_even_t: torch.Tensor,
        alive_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.score_step(cb_odd_t, ce_even_t, alive_f)

    def rollout_sequence(
        self,
        X_odd: torch.Tensor,
        X_even: torch.Tensor,
        vol_ref: torch.Tensor,
        v6: torch.Tensor,
        alive: torch.Tensor,
        hours_utc: torch.Tensor,
        *,
        cov_shrunk: torch.Tensor | None = None,
        p_corr: torch.Tensor | None = None,
        mkt_beta: torch.Tensor | None = None,
        start_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Differentiable full causal rollout over `[T, N]` (supports backprop for V18 SHAC!)."""
        return rollout_carry_basis_specialist(
            self,
            X_odd=X_odd,
            X_even=X_even,
            vol_ref=vol_ref,
            v6=v6,
            alive=alive,
            hours_utc=hours_utc,
            cfg=self.cb_cfg,
            cov_shrunk=cov_shrunk,
            p_corr=p_corr,
            mkt_beta=mkt_beta,
            start_idx=start_idx,
        )


# ==============================================================================
# 8. V18 Batched & Streaming Expert Adapter (Drop-in for Opt-11 / Opt-06)
# ==============================================================================

class V18CarryBasisExpertAdapter(nn.Module):
    """Drop-in V18 Specialist Expert wrapper for `Opt-11` (`V18SiblingRegistry`) & `Opt-06`.

    Supports BOTH:
      1. `precompute_panels(...)` + `forward_precomputed(cb_odd_t, ce_even_t, alive_t)`:
         fast zero-recomputation GPU SHAC rollout over `[B, N]` batches.
      2. `forward_raw_step(X_odd_t, X_even_t, vol_ref_t, v6_t, alive_t, hours_utc_t, state=None)`:
         streaming `[B, N, D]` interface accepting 40/42/48/54/66/67 (4h) or 36 (1h) state tensors
         with automatic slice-only Momentum Firewall and `0.00e+00` batch parity!
    """

    def __init__(
        self,
        cb_cfg: CarryBasisConfig | None = None,
        head_cfg: V18HeadConfig | None = None,
        *,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.cb_cfg = cb_cfg if cb_cfg is not None else CarryBasisConfig.for_4h()
        self.head_cfg = head_cfg if head_cfg is not None else V18HeadConfig()
        self.trainable = bool(trainable)
        if self.trainable:
            self.head: EquivariantCarryBasisV18Head | None = EquivariantCarryBasisV18Head(self.cb_cfg, self.head_cfg)
            self.canonical = self.head.canonical
        else:
            self.head = None
            self.canonical = CanonicalCarryBasisSpecialist(self.cb_cfg)

    def precompute_panels(
        self,
        X_odd: torch.Tensor,
        X_even: torch.Tensor,
        vol_ref: torch.Tensor,
        v6: torch.Tensor,
        alive: torch.Tensor,
        hours_utc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return extract_carry_basis_physics_torch(
            X_odd=X_odd,
            X_even=X_even,
            vol_ref=vol_ref,
            v6=v6,
            alive=alive,
            hours_utc=hours_utc,
            cfg=self.cb_cfg,
        )

    def forward_precomputed(
        self,
        cb_odd_t: torch.Tensor,
        ce_even_t: torch.Tensor,
        alive_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.head is not None:
            return self.head.score_step(cb_odd_t, ce_even_t, alive_t)
        return self.canonical.score_step(cb_odd_t, ce_even_t, alive_t)

    def forward_raw_step(
        self,
        X_odd_t: torch.Tensor,
        X_even_t: torch.Tensor,
        vol_ref_t: torch.Tensor,
        v6_t: torch.Tensor,
        alive_t: torch.Tensor,
        hours_utc_t: torch.Tensor,
        state: CarryBasisRecurrentState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, CarryBasisRecurrentState]:
        cb_odd_t, ce_even_t, new_state, _ = step_carry_basis_physics_torch(
            X_odd_t=X_odd_t,
            X_even_t=X_even_t,
            vol_ref_t=vol_ref_t,
            v6_t=v6_t,
            alive_t=alive_t,
            hours_utc_t=hours_utc_t,
            cfg=self.cb_cfg,
            state=state,
        )
        score, tau_mult, conv_scale = self.forward_precomputed(cb_odd_t, ce_even_t, alive_t)
        return score, tau_mult, conv_scale, new_state

    def forward(
        self,
        cb_odd_t: torch.Tensor,
        ce_even_t: torch.Tensor,
        alive_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_precomputed(cb_odd_t, ce_even_t, alive_t)


# ==============================================================================
# 9. Unified Causal Rollout Engine (Exact hr%8==6 Safety + Inversion Shield + Firm DB + C0)
# ==============================================================================

def rollout_carry_basis_specialist(
    model: CanonicalCarryBasisSpecialist | EquivariantCarryBasisV18Head | V18CarryBasisExpertAdapter,
    *,
    X_odd: torch.Tensor,
    X_even: torch.Tensor,
    vol_ref: torch.Tensor,
    v6: torch.Tensor,
    alive: torch.Tensor,
    hours_utc: torch.Tensor,
    cfg: CarryBasisConfig,
    cov_shrunk: torch.Tensor | None = None,
    p_corr: torch.Tensor | None = None,
    mkt_beta: torch.Tensor | None = None,
    start_idx: int = 0,
) -> dict[str, torch.Tensor]:
    """Run strictly causal sequence rollout for Canonical, V18 Head, or V18 Expert Adapter.

    Execution contract:
      - Pre-OOS bars `< start_idx`: strictly `0.0` weight (`pre_oos_max_abs_w == 0.0`).
      - On `hr % 8 == 7` (1h 0ms snapshot race bar, when `block_race_hour_mod8_7=True`):
        HARD ZERO-TRADE LOCKOUT (`w[t] = w[t-1]` for continuously alive coins; only dead-coin
        cleanup runs if a coin delists). Even `t == start_idx` stays flat until a non-race bar!
      - On `funding_window_only=True` (1h): rebalances strictly on `hr % 8 == 6` spaced by
        `>= rebalance_bars` (initial entry also snapped to safe `hr % 8 == 6`).
      - On non-rebalance `hr % 8 == 6` bars: optional pure carry+basis pre-settlement adverse
        funding trim fires ONLY when paying extreme adverse funding confirmed by adverse basis.
      - Round 2 Inversion Fast-Cover Bypass: on rebalance bars, coins with `ce_inv_hazard >= inv_cover_thresh`
        whose target reduces risk (`|w_target| < |w_prev|`) bypass the deadband with `inv_cover_alpha`.
      - Every trade passes through Firm/SCAD deadband + active-set ZC + exact C0 (`MaxNet <= 0.05`).
    """
    enforce_exact_fp32()
    dtype = X_odd.dtype
    dev = X_odd.device
    t_len, n_coins = int(X_odd.shape[0]), int(X_odd.shape[1])

    cb_odd, ce_even, aux = extract_carry_basis_physics_torch(
        X_odd=X_odd,
        X_even=X_even,
        vol_ref=vol_ref,
        v6=v6,
        alive=alive,
        hours_utc=hours_utc,
        cfg=cfg,
    )

    is_safe_arr = aux['is_safe_pre_settle'].detach().cpu().numpy().astype(bool)
    is_race_arr = aux['is_race_bar'].detach().cpu().numpy().astype(bool)
    alive_np = (alive.detach().cpu().numpy() > 0.5)
    f_last_odd = aux['f_last_odd']
    prem_fast_odd = aux['prem_fast_odd']
    inv_hazard = aux['inv_hazard']

    score_fn = model.forward_precomputed if isinstance(model, V18CarryBasisExpertAdapter) else model.score_step

    w_prev = torch.zeros((1, n_coins), dtype=dtype, device=dev)
    prev_alive_b = torch.zeros((1, n_coins), dtype=torch.bool, device=dev)
    w_hist: list[torch.Tensor] = []
    reb_flags = np.zeros(t_len, dtype=bool)
    guard_flags = np.zeros(t_len, dtype=bool)
    race_locked_flags = np.zeros(t_len, dtype=bool)
    inv_cover_flags = np.zeros(t_len, dtype=bool)

    reb = max(int(cfg.rebalance_bars), 1)
    last_reb_t = -10**9
    has_entered = False

    for t in range(t_len):
        if t < int(start_idx):
            w_prev = torch.zeros((1, n_coins), dtype=dtype, device=dev)
            w_hist.append(w_prev[0])
            prev_alive_b = (alive[t : t + 1] > 0.5)
            continue

        is_race = bool(cfg.block_race_hour_mod8_7 and is_race_arr[t])
        is_safe = bool(is_safe_arr[t])

        # Fast-path check for delisting (avoids unnecessary tensor ops on quiet hold bars!)
        any_died_np = bool(t > int(start_idx) and np.any(alive_np[t - 1] & (~alive_np[t])))

        if is_race:
            race_locked_flags[t] = True
            al_t_b = (alive[t : t + 1] > 0.5)
            al_t = al_t_b.to(dtype)
            coin_died = bool(any_died_np and (prev_alive_b & (~al_t_b) & (torch.abs(w_prev.detach()) > 1e-12)).any().item())
            if coin_died:
                w_exec = project_c0_exact_torch(
                    w_prev * al_t,
                    al_t,
                    max_coin=cfg.max_coin,
                    max_net=cfg.max_net,
                    max_gross=cfg.max_gross,
                    rel_share_cap=cfg.rel_share_cap,
                    zero_center=cfg.zero_center,
                )
            else:
                w_exec = w_prev * al_t
            w_prev = w_exec
            prev_alive_b = al_t_b
            w_hist.append(w_exec[0])
            continue

        if bool(cfg.funding_window_only):
            is_reb = is_safe and ((not has_entered) or ((t - last_reb_t) >= reb))
        else:
            is_reb = (not has_entered) or ((t - last_reb_t) >= reb)

        # Ultra-fast hold path (skips heavy ops on ~95% of 1h bars when neither reb, guard, nor delist!)
        if (not is_reb) and (not (bool(cfg.enable_presettle_guard) and is_safe and has_entered)) and (not any_died_np):
            w_hist.append(w_prev[0])
            prev_alive_b = (alive[t : t + 1] > 0.5)
            continue

        al_t_b = (alive[t : t + 1] > 0.5)
        al_t = al_t_b.to(dtype)
        n_al = exact_sym_sum(al_t, dim=-1, keepdim=True).clamp(min=1.0)
        coin_died = bool(any_died_np and (prev_alive_b & (~al_t_b) & (torch.abs(w_prev.detach()) > 1e-12)).any().item())

        if is_reb:
            score_t, tau_mult_t, conv_t = score_fn(
                cb_odd[t : t + 1],
                ce_even[t : t + 1],
                al_t,
            )
            cov_t = cov_shrunk[t : t + 1] if cov_shrunk is not None else None
            pcorr_t = p_corr[t : t + 1] if p_corr is not None else None
            beta_t = mkt_beta[t : t + 1] if mkt_beta is not None else None
            w_target = risk_scale_carry_score_torch(
                score_t,
                al_t,
                vol_ref[t : t + 1].to(dtype),
                cfg,
                cov_t=cov_t,
                p_corr_t=pcorr_t,
                mkt_beta_t=beta_t,
                conv_scale=conv_t,
            )
            if bool(cfg.enable_presettle_guard and is_safe):
                w_target, g_fired = apply_presettle_adverse_guard_step(
                    w_target, f_last_odd[t : t + 1], prem_fast_odd[t : t + 1], al_t, cfg
                )
                guard_flags[t] = bool(g_fired.any().item())

            if not has_entered:
                w_exec = project_c0_exact_torch(
                    w_target,
                    al_t,
                    max_coin=cfg.max_coin,
                    max_net=cfg.max_net,
                    max_gross=cfg.max_gross,
                    rel_share_cap=cfg.rel_share_cap,
                    zero_center=cfg.zero_center,
                )
                has_entered = True
            else:
                v_clean = torch.where(al_t > 0.5, vol_ref[t : t + 1].to(dtype), torch.zeros_like(al_t))
                v_med = (exact_sym_sum(v_clean, dim=-1, keepdim=True) / n_al).clamp(min=1e-4)
                vol_rel = torch.clamp(v_clean / v_med - 1.0, -0.5, 1.5)
                tau_eff = (
                    float(cfg.deadband_tau)
                    * tau_mult_t
                    * (16.0 / n_al)
                    * (1.0 + float(cfg.vol_db_mult) * vol_rel)
                ) * al_t

                # Round 2 Inversion Fast-Cover Bypass (strictly sign-even!)
                if cfg.enable_inversion_shield:
                    inv_t = inv_hazard[t : t + 1]
                    is_inv_cov = (inv_t >= float(cfg.inv_cover_thresh)) & (
                        torch.abs(w_target.detach()) < torch.abs(w_prev.detach())
                    ) & (al_t > 0.5)
                    inv_cover_flags[t] = bool(is_inv_cov.any().item())
                    a_cov = max(float(cfg.inv_cover_alpha), float(cfg.ema_alpha))
                    alpha_eff_t: float | torch.Tensor = torch.where(
                        is_inv_cov,
                        torch.full_like(w_target, a_cov),
                        torch.full_like(w_target, float(cfg.ema_alpha)),
                    )
                    bypass_m: torch.Tensor | None = is_inv_cov.to(dtype)
                else:
                    alpha_eff_t = float(cfg.ema_alpha)
                    bypass_m = None

                w_cand, has_trade = firm_deadband_step_torch(
                    w_target,
                    w_prev,
                    al_t,
                    tau_eff,
                    alpha_eff=alpha_eff_t,
                    firm_upper_mult=cfg.firm_upper_mult,
                    active_set_zc=cfg.active_set_zc,
                    ste_smooth_mix=cfg.ste_smooth_mix,
                    bypass_mask=bypass_m,
                )
                need_proj = bool(has_trade.any().item()) or coin_died
                if need_proj:
                    w_exec = project_c0_exact_torch(
                        w_cand,
                        al_t,
                        max_coin=cfg.max_coin,
                        max_net=cfg.max_net,
                        max_gross=cfg.max_gross,
                        rel_share_cap=cfg.rel_share_cap,
                        zero_center=cfg.zero_center,
                    )
                else:
                    w_exec = w_cand if torch.is_grad_enabled() else (w_prev * al_t)
            last_reb_t = t
            reb_flags[t] = True
        elif bool(cfg.enable_presettle_guard and is_safe and has_entered):
            w_exec, g_fired = apply_presettle_adverse_guard_step(
                w_prev * al_t, f_last_odd[t : t + 1], prem_fast_odd[t : t + 1], al_t, cfg
            )
            guard_flags[t] = bool(g_fired.any().item())
            if coin_died and not guard_flags[t]:
                w_exec = project_c0_exact_torch(
                    w_exec,
                    al_t,
                    max_coin=cfg.max_coin,
                    max_net=cfg.max_net,
                    max_gross=cfg.max_gross,
                    rel_share_cap=cfg.rel_share_cap,
                    zero_center=cfg.zero_center,
                )
        else:
            if coin_died:
                w_exec = project_c0_exact_torch(
                    w_prev * al_t,
                    al_t,
                    max_coin=cfg.max_coin,
                    max_net=cfg.max_net,
                    max_gross=cfg.max_gross,
                    rel_share_cap=cfg.rel_share_cap,
                    zero_center=cfg.zero_center,
                )
            else:
                w_exec = w_prev * al_t

        w_prev = w_exec
        prev_alive_b = al_t_b
        w_hist.append(w_exec[0])

    weights = torch.stack(w_hist, dim=0)
    return {
        'weights': weights,
        'cb_odd': cb_odd,
        'ce_even': ce_even,
        'reb_flags': torch.from_numpy(reb_flags),
        'guard_flags': torch.from_numpy(guard_flags),
        'race_locked_flags': torch.from_numpy(race_locked_flags),
        'inv_cover_flags': torch.from_numpy(inv_cover_flags),
    }


@dataclass(frozen=True)
class CarryLossConfig:
    """Differentiable sign-even trajectory training objective for EquivariantCarryBasisV18Head."""

    fee_rate: float = 0.0004
    impact_coef_1h: float = 0.05
    impact_coef_4h: float = 0.025
    funding_reward_mult: float = 1.0     # Positive funding inflow mult; negative outflow ALWAYS 1.0x (R6.1 Anti-Hack!)
    w_cost_1x: float = 0.50
    w_cost_2x: float = 0.35
    w_cost_3x: float = 0.15
    w_downside: float = 0.25
    w_maxdd_soft: float = 2.50
    dd_softmax_temp: float = 35.0
    w_to_budget: float = 0.40
    to_budget_ann: float = 20.0
    w_hhi: float = 0.05
    min_eff_breadth_frac: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_carry_specialist_loss_torch(
    weights: torch.Tensor,
    ret1: torch.Tensor,
    funding: torch.Tensor,
    vol_ref: torch.Tensor,
    alive: torch.Tensor,
    cfg: CarryBasisConfig,
    loss_cfg: CarryLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bit-exact sign-even differentiable trajectory objective for V18 Carry+Basis Specialist.

    Enforces:
      - Exact 1-bar causal execution lag (`w[t-1]` applied to `ret1[t]`, `funding[t]`).
      - R6.1 Anti-Hack funding accounting: negative funding bills ALWAYS charged 1.0x.
      - Deterministic 1x/2x/3x multi-cost stress (`0.50/0.35/0.15`), smooth downside semivariance,
        attached log-equity SoftMax Max-DD, HHI breadth penalty, and annualized TO budget barrier.
      - Exact `0.00e+00` sign-even invariance under `(w, ret1, funding) -> (-w, -ret1, -funding)`.
    """
    lc = loss_cfg if loss_cfg is not None else CarryLossConfig()
    dtype = weights.dtype
    af = (alive > 0.5).to(dtype)
    t_len = int(weights.shape[0])
    if t_len < 3:
        zero = (weights * 0.0).sum()
        return zero, {'sr_eff': 0.0, 'ann_to': 0.0}

    # Causal 1-bar execution alignment: we[t] = weights[t-1]
    we = weights[:-1] * af[1:]
    wp = torch.cat([torch.zeros_like(we[:1]), we[:-1]], dim=0)
    dw_abs = torch.abs(we - wp)
    r_next = ret1[1:].to(dtype) * af[1:]
    f_next = funding[1:].to(dtype) * af[1:]
    sig_prev = vol_ref[:-1].to(dtype).clamp(min=0.002)

    price_bar = exact_sym_sum(we * r_next, dim=-1)
    fund_raw = -exact_sym_sum(we * f_next, dim=-1)
    # R6.1 Anti-Hack: negative funding payment always penalized 1.0x even if funding_reward_mult < 1
    fund_bar = float(lc.funding_reward_mult) * torch.relu(fund_raw) - torch.relu(-fund_raw)

    imp_c = float(lc.impact_coef_1h) if cfg.freq == '1h' else float(lc.impact_coef_4h)
    cost_1x = (
        float(lc.fee_rate) * exact_sym_sum(dw_abs, dim=-1)
        + imp_c * exact_sym_sum(sig_prev * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
    )
    eff_mult = float(lc.w_cost_1x) * 1.0 + float(lc.w_cost_2x) * 2.0 + float(lc.w_cost_3x) * 3.0
    nr = price_bar + fund_bar - eff_mult * cost_1x

    bpy = float(cfg.bars_per_year)
    mu = nr.mean()
    sd = torch.sqrt(((nr - mu) ** 2).mean() + 1e-8)
    sr_eff = (mu / sd) * math.sqrt(bpy)

    dn = torch.relu(-nr)
    dn_pen = torch.sqrt((dn * dn).mean() + 1e-8) * math.sqrt(bpy)

    # Attached log-equity SoftMax drawdown (exact sign-even in (w, r, f)!)
    log_eq = torch.cumsum(torch.log(torch.clamp(1.0 + nr, min=0.5)), dim=0)
    run_max = torch.cummax(log_eq, dim=0).values
    dd = torch.relu(run_max - log_eq)
    temp = float(lc.dd_softmax_temp)
    max_dd_soft = torch.logsumexp(dd * temp, dim=0) / temp - math.log(float(len(dd))) / temp

    # Annualized turnover budget barrier
    years = max(float(len(nr)) / bpy, 1e-6)
    ann_to = exact_sym_sum(dw_abs, dim=-1).sum() / years
    to_pen = torch.relu(ann_to - float(lc.to_budget_ann)) ** 2 / max(float(lc.to_budget_ann) ** 2, 1.0)

    # Scale-free HHI concentration penalty
    n_al = exact_sym_sum(af[1:], dim=-1, keepdim=True).clamp(min=1.0)
    w_abs = torch.abs(we)
    gross = exact_sym_sum(w_abs, dim=-1, keepdim=True)
    active_bar = (gross.squeeze(-1) > 1e-4).to(dtype)
    shares = w_abs / gross.clamp(min=1e-6)
    hhi = exact_sym_sum(shares * shares, dim=-1)
    hhi_free = 1.0 / (float(lc.min_eff_breadth_frac) * n_al.squeeze(-1)).clamp(min=1.0)
    hhi_pen = (torch.relu(hhi - hhi_free) * active_bar).mean()

    loss = (
        -sr_eff
        + float(lc.w_downside) * dn_pen
        + float(lc.w_maxdd_soft) * max_dd_soft
        + float(lc.w_to_budget) * to_pen
        + float(lc.w_hhi) * hhi_pen
    )
    info = {
        'loss': float(loss.detach().item()),
        'sr_eff': float(sr_eff.detach().item()),
        'ann_to': float(ann_to.detach().item()),
        'max_dd_soft': float(max_dd_soft.detach().item()),
        'hhi_pen': float(hhi_pen.detach().item()),
    }
    return loss, info


def fuse_4h_1h_carry_scores_safe(
    score_4h_held: torch.Tensor,
    score_1h: torch.Tensor,
    inv_hazard_1h: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    base_w_4h: float = 0.65,
    inv_shift_strength: float = 0.65,
    inv_scale_down_slope: float = 0.25,
    inv_scale_down_thresh: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure Carry+Basis 4h/1h MTF score fusion with intraday inversion handoff (`0.00e+00` odd/perm).

    - In calm carry regimes (`inv_hazard_1h ~ 0`): anchors on low-turnover 4h structural carry (`base_w_4h`).
    - When 1h leading basis detects an intraday funding inversion (`inv_hazard_1h > 0`) BEFORE the 4h
      bar closes: dynamically shifts blend weight toward real-time 1h carry/basis and applies a
      strictly scale-down-only (`<= 1.0`) risk multiplier.
    - ZERO momentum channels; bit-exact `0.00e+00` sign-odd & permutation-equivariant!
    """
    af = (alive_f > 0.5).to(score_1h.dtype)
    haz = torch.clamp(inv_hazard_1h, 0.0, 1.0) * af
    w4 = torch.clamp(float(base_w_4h) * (1.0 - float(inv_shift_strength) * haz), 0.15, 0.90)
    w1 = 1.0 - w4
    fused_raw = (w4 * score_4h_held + w1 * score_1h) * af
    n_alive = exact_sym_sum(af, dim=-1, keepdim=True).clamp(min=1.0)
    fused_zc = (fused_raw - exact_sym_sum(fused_raw, dim=-1, keepdim=True) / n_alive) * af
    scale_mult = torch.clamp(
        1.0 - float(inv_scale_down_slope) * torch.relu(haz - float(inv_scale_down_thresh)),
        min=0.55,
        max=1.0,
    )
    return (fused_zc * scale_mult) * af, scale_mult


def probe_carry_basis_invariants(
    *,
    freq: str = '1h',
    model_kind: str = 'v18_head',
    T: int = 32,
    N: int = 8,
    seed: int = 1490,
) -> dict[str, Any]:
    """1-call self-audit verifying ALL 0.00e+00 invariants on a tiny synthetic (T<=32, N<=8) tensor."""
    tf32_ok = enforce_exact_fp32()
    rng = np.random.default_rng(seed)
    odd_dim = 36 if freq == '1h' else 40
    even_dim = 15 if freq == '1h' else 24
    bar_hours = 1 if freq == '1h' else 4

    x_odd = np.tanh(rng.normal(0.0, 0.5, size=(T, N, odd_dim))).astype(np.float32)
    x_even = np.tanh(rng.normal(0.0, 0.5, size=(T, N, even_dim))).astype(np.float32)
    if freq == '4h':
        x_even[:, :, 12] = np.abs(x_even[:, :, 12]) * 0.7
    vol_ref = rng.uniform(0.005 if freq == '1h' else 0.010, 0.015 if freq == '1h' else 0.028, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.8, 1.3, size=(T, N))).astype(np.float32)
    alive = np.ones((T, N), dtype=bool)
    alive[:6, N - 1] = False
    alive[22:, N - 2] = False
    hrs = (np.arange(T, dtype=np.int64) * bar_hours) % 24

    panel = {
        'X_odd': torch.from_numpy(np.where(alive[:, :, None], x_odd, 0.0)),
        'X_even': torch.from_numpy(np.where(alive[:, :, None], x_even, 0.0)),
        'vol_ref': torch.from_numpy(vol_ref),
        'v6': torch.from_numpy(v6),
        'alive': torch.from_numpy(alive),
        'hours_utc': torch.from_numpy(hrs),
    }
    cfg = CarryBasisConfig.for_1h(rebalance_bars=8) if freq == '1h' else CarryBasisConfig.for_4h(rebalance_bars=2)
    if model_kind == 'canonical':
        model: CanonicalCarryBasisSpecialist | EquivariantCarryBasisV18Head = CanonicalCarryBasisSpecialist(cfg)
    else:
        torch.manual_seed(31401)
        model = EquivariantCarryBasisV18Head(cfg, V18HeadConfig())
        model.eval()

    forb_odd = SCHEMA_1H_FORBIDDEN_ODD_IDX if freq == '1h' else SCHEMA_4H_FORBIDDEN_ODD_IDX
    forb_even = SCHEMA_1H_FORBIDDEN_EVEN_IDX if freq == '1h' else SCHEMA_4H_FORBIDDEN_EVEN_IDX

    with torch.no_grad():
        r0 = model.rollout_sequence(start_idx=2, **panel)
        p_neg = dict(panel, X_odd=-panel['X_odd'])
        r_neg = model.rollout_sequence(start_idx=2, **p_neg)

        perm = torch.tensor(list(reversed(range(N))), dtype=torch.long)
        p_perm = {
            k: (v.clone() if k == 'hours_utc' else (v[:, perm] if v.ndim == 2 else v[:, perm, :]))
            for k, v in panel.items()
        }
        r_perm = model.rollout_sequence(start_idx=2, **p_perm)

        t0 = T // 2
        p_caus = {k: v.clone() for k, v in panel.items()}
        p_caus['X_odd'][t0:] = -p_caus['X_odd'][t0:] * 2.0 + 0.5
        p_caus['X_even'][t0:] = p_caus['X_even'][t0:] * 2.0
        r_caus = model.rollout_sequence(start_idx=2, **p_caus)

        p_mom = {k: v.clone() for k, v in panel.items()}
        p_mom['X_odd'][:, :, list(forb_odd)] = float('nan')
        p_mom['X_even'][:, :, list(forb_even)] = float('inf')
        r_mom = model.rollout_sequence(start_idx=2, **p_mom)

        st = None
        cb_s = []
        for t in range(T):
            cbt, _, st, _ = step_carry_basis_physics_torch(
                panel['X_odd'][t : t + 1],
                panel['X_even'][t : t + 1],
                panel['vol_ref'][t : t + 1],
                panel['v6'][t : t + 1],
                panel['alive'][t : t + 1],
                panel['hours_utc'][t : t + 1],
                cfg,
                state=st,
            )
            cb_s.append(cbt[0])
        stream_err = float((r0['cb_odd'] - torch.stack(cb_s, dim=0)).abs().max().item())

    w = r0['weights']
    dw = torch.diff(w, dim=0, prepend=torch.zeros_like(w[:1])).abs().sum(dim=-1)
    race_to = float(dw[(hrs % 8) == 7].sum().item()) if freq == '1h' else 0.0
    sign_odd_err = float((w + r_neg['weights']).abs().max().item())
    perm_err = float((r_perm['weights'] - w[:, perm]).abs().max().item())
    caus_err = float((w[:t0] - r_caus['weights'][:t0]).abs().max().item())
    mom_err = float((w - r_mom['weights']).abs().max().item())
    c0_ok = bool(
        float(w.abs().max().item()) <= cfg.max_coin + 1e-6
        and float(w.abs().sum(dim=-1).max().item()) <= cfg.max_gross + 1e-6
        and float(w.sum(dim=-1).abs().max().item()) <= cfg.max_net + 1e-6
        and float(w[~panel['alive']].abs().max().item()) == 0.0
        and float(w[:2].abs().max().item()) == 0.0
    )
    return {
        'freq': freq,
        'model_kind': model_kind,
        'allow_tf32_disabled': tf32_ok,
        'sign_odd_err': sign_odd_err,
        'perm_err': perm_err,
        'prefix_caus_err': caus_err,
        'streaming_parity_err': stream_err,
        'momentum_nan_leak_err': mom_err,
        'race_hr7_to': race_to,
        'c0_pass': c0_ok,
        'all_pass': bool(
            tf32_ok
            and sign_odd_err == 0.0
            and perm_err == 0.0
            and caus_err == 0.0
            and stream_err == 0.0
            and mom_err == 0.0
            and race_to == 0.0
            and c0_ok
        ),
    }


# ==============================================================================
# 10. Clean Colab CPU Benchmark Entry Point (Exported for Opt-16 Runner)
# ==============================================================================

def run_colab_benchmark_variant(
    bundle: Any,
    variant_cfg: dict[str, Any],
    *,
    start_date: str = '2024-01-01',
    end_date: str = '2026-09-01',
) -> dict[str, Any]:
    """Single-call Colab CPU benchmark adapter invoked by `Opt-16` using `colab_bench_spec.json`.

    NEVER called locally on Mac on real bundles (Cloud Rule V4)!
    Accepts either a 4h `CryptoMarketBundle` or 1h `HourlyMarketBundle`.
    """
    enforce_exact_fp32()
    freq = str(variant_cfg.get('freq', '1h'))
    cfg_overrides = dict(variant_cfg.get('cfg_overrides', {}))
    cfg = CarryBasisConfig.for_1h(**cfg_overrides) if freq == '1h' else CarryBasisConfig.for_4h(**cfg_overrides)

    model_kind = str(variant_cfg.get('model_kind', 'canonical'))
    if model_kind == 'canonical':
        model: CanonicalCarryBasisSpecialist | EquivariantCarryBasisV18Head = CanonicalCarryBasisSpecialist(cfg)
    elif model_kind == 'v18_head_init':
        torch.manual_seed(int(variant_cfg.get('seed', 31401)))
        head_cfg = V18HeadConfig(**dict(variant_cfg.get('head_overrides', {})))
        model = EquivariantCarryBasisV18Head(cfg, head_cfg)
        model.eval()
    else:
        raise ValueError(f'Unknown model_kind={model_kind!r}')

    ts = bundle.timestamps
    hours_utc = torch.as_tensor(ts.hour.to_numpy(np.int64), dtype=torch.long)
    start_mask = np.flatnonzero(ts >= np.datetime64(start_date))
    start_idx = int(start_mask[0]) if len(start_mask) > 0 else 0

    X_odd = torch.from_numpy(np.asarray(bundle.X_odd, dtype=np.float32))
    X_even = torch.from_numpy(np.asarray(bundle.X_even, dtype=np.float32))
    vol_ref = torch.from_numpy(np.asarray(bundle.vol_ref, dtype=np.float32))
    v6 = torch.from_numpy(np.asarray(bundle.v6, dtype=np.float32))
    alive = torch.from_numpy(np.asarray(bundle.alive, dtype=bool))
    cov_shrunk = torch.from_numpy(np.asarray(bundle.cov_shrunk, dtype=np.float32)) if hasattr(bundle, 'cov_shrunk') else None
    mkt_beta = torch.from_numpy(np.asarray(bundle.btc_beta, dtype=np.float32)) if hasattr(bundle, 'btc_beta') else None

    with torch.no_grad():
        res = model.rollout_sequence(
            X_odd=X_odd,
            X_even=X_even,
            vol_ref=vol_ref,
            v6=v6,
            alive=alive,
            hours_utc=hours_utc,
            cov_shrunk=cov_shrunk,
            mkt_beta=mkt_beta,
            start_idx=start_idx,
        )

    w_np = res['weights'].cpu().numpy().astype(np.float32)
    dw = np.abs(np.diff(w_np, axis=0, prepend=0.0))
    hrs_mod8 = ts.hour.to_numpy(np.int64) % 8
    to_total = float(dw[start_idx:].sum())
    to_by_h8 = {
        int(h): round(float(dw[start_idx:][hrs_mod8[start_idx:] == h].sum() / max(to_total, 1e-12) * 100.0), 2)
        for h in range(8)
    }

    alive_np = np.asarray(bundle.alive, dtype=bool)
    max_coin = float(np.max(np.abs(w_np)))
    gross_ts = np.sum(np.abs(w_np), axis=1)
    net_ts = np.abs(np.sum(w_np, axis=1))
    max_gross = float(np.max(gross_ts))
    max_net = float(np.max(net_ts))
    dead_max = float(np.max(np.abs(w_np[~alive_np]))) if np.any(~alive_np) else 0.0
    pre_oos_max = float(np.max(np.abs(w_np[:start_idx]))) if start_idx > 0 else 0.0

    # Round 3 Breadth & Inversion-Shield Telemetry on OOS slice
    w_oos = np.abs(w_np[start_idx:])
    g_oos = np.sum(w_oos, axis=1)
    act_oos = g_oos > 1e-6
    if np.any(act_oos):
        sh_oos = w_oos[act_oos] / g_oos[act_oos, None]
        n_eff_oos = 1.0 / np.maximum(np.sum(sh_oos * sh_oos, axis=1), 1e-8)
        mean_n_eff = round(float(np.mean(n_eff_oos)), 2)
    else:
        mean_n_eff = 0.0
    inv_oos = res['ce_even'][start_idx:, :, 7].cpu().numpy()
    reb_oos = res['reb_flags'][start_idx:].cpu().numpy().astype(bool)
    inv_active_pct = (
        round(float(np.mean(np.max(inv_oos[reb_oos], axis=1) >= cfg.inv_cover_thresh) * 100.0), 2)
        if np.any(reb_oos) else 0.0
    )

    return {
        'variant_name': str(variant_cfg.get('name', 'unnamed')),
        'freq': freq,
        'model_kind': model_kind,
        'weights': w_np,
        'c0_audit': {
            'max_coin': max_coin,
            'max_gross': max_gross,
            'max_abs_net': max_net,
            'dead_coin_max_abs_w': dead_max,
            'pre_oos_max_abs_w': pre_oos_max,
            'c0_pass': bool(
                max_coin <= cfg.max_coin + 1e-6
                and max_gross <= cfg.max_gross + 1e-6
                and max_net <= cfg.max_net + 1e-6
                and dead_max == 0.0
                and pre_oos_max == 0.0
            ),
        },
        'portfolio_telemetry': {
            'mean_gross_oos': round(float(np.mean(g_oos)), 4) if len(g_oos) > 0 else 0.0,
            'mean_abs_net_oos': round(float(np.mean(net_ts[start_idx:])), 5) if start_idx < len(net_ts) else 0.0,
            'mean_n_eff_oos': mean_n_eff,
            'inv_shield_active_reb_pct': inv_active_pct,
        },
        'turnover_pct_by_hour_mod8': to_by_h8,
        'n_rebalance_bars': int(res['reb_flags'].sum().item()),
        'n_presettle_guard_bars': int(res['guard_flags'].sum().item()),
        'n_race_locked_bars': int(res['race_locked_flags'].sum().item()),
        'n_inv_cover_bars': int(res['inv_cover_flags'].sum().item()),
    }


def _eval_weight_matrix_honest(
    bundle: Any,
    weights: np.ndarray,
    *,
    freq: str,
    start_date: str = '2024-01-01',
    end_date: str = '2026-09-01',
    extra_lag_bars: int = 0,
) -> dict[str, Any]:
    """Compute honest multi-cost OOS metrics (`0x/1x/2x/3x` SR, BE, MDD, Calmar, TO/yr, Bear, JulAug26)."""
    import pandas as pd

    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start_date)) & (ts < pd.Timestamp(end_date)))
    if len(oix) < 8:
        return {'error': 'insufficient_oos_bars'}
    lag = 1 + max(int(extra_lag_bars), 0)
    prev_idx = np.maximum(oix - lag, 0)
    we = np.asarray(weights[prev_idx], dtype=np.float64)
    we[oix < lag] = 0.0

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[np.maximum(oix - 1, 0)], dtype=np.float64)
    ts_oos = ts[oix]
    syms = list(bundle.symbols)

    bars_per_year = 8760.0 if freq == '1h' else 2190.0
    fee_rate = 0.0004
    impact_coef = 0.05 if freq == '1h' else 0.025

    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(we * f_oos, axis=1)
    fee_1x = fee_rate * np.sum(dw_abs, axis=1)
    imp_1x = impact_coef * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    cost_1x = fee_1x + imp_1x
    years = float(len(oix)) / bars_per_year
    ann_to = float(np.sum(dw_abs) / max(years, 1e-6))

    def _sr(nr: np.ndarray) -> float:
        sd = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
        return float(np.mean(nr) / sd * math.sqrt(bars_per_year)) if sd > 1e-12 else 0.0

    gross_nr = price_bar + fund_bar
    sr0 = _sr(gross_nr)
    sr1 = _sr(gross_nr - cost_1x)
    sr2 = _sr(gross_nr - 2.0 * cost_1x)
    sr3 = _sr(gross_nr - 3.0 * cost_1x)
    be_mult = float(np.mean(gross_nr) / max(float(np.mean(cost_1x)), 1e-12)) if np.mean(cost_1x) > 1e-12 else 99.0

    nr1 = gross_nr - cost_1x
    eq = np.cumprod(np.maximum(1.0 + nr1, 1e-6))
    peak = np.maximum.accumulate(eq)
    mdd_pct = float(np.min(eq / peak - 1.0) * 100.0)
    ann_ret_pct = float(((eq[-1] ** (1.0 / max(years, 1e-6))) - 1.0) * 100.0)
    calmar = float(ann_ret_pct / max(-mdd_pct, 1e-4))

    bear_m = (ts_oos >= pd.Timestamp('2025-09-01')) & (ts_oos < pd.Timestamp('2026-09-01'))
    ja_m = (ts_oos >= pd.Timestamp('2026-07-01')) & (ts_oos < pd.Timestamp('2026-09-01'))
    bear_sr1 = _sr(nr1[bear_m]) if int(np.sum(bear_m)) > 10 else None
    ja_sr1 = _sr(nr1[ja_m]) if int(np.sum(ja_m)) > 10 else None

    coin_nr = we * r_oos - we * f_oos - fee_rate * dw_abs - impact_coef * sig_oos * (dw_abs ** 1.5)
    coin_tot = np.sum(coin_nr, axis=0)
    pos_coins = int(np.sum(coin_tot > 0.0))
    ex_trx_sr1 = None
    if 'TRXUSDT' in syms:
        ti = syms.index('TRXUSDT')
        keep = [i for i in range(len(syms)) if i != ti]
        ex_trx_sr1 = round(_sr(np.sum(coin_nr[:, keep], axis=1)), 4)
    xrp_pct = round(float(coin_tot[syms.index('XRPUSDT')] * 100.0), 2) if 'XRPUSDT' in syms else None

    return {
        'lag_bars': int(extra_lag_bars),
        'sr_0x': round(sr0, 4),
        'sr_1x': round(sr1, 4),
        'sr_2x': round(sr2, 4),
        'sr_3x': round(sr3, 4),
        'be_cost_mult': round(be_mult, 2),
        'ann_ret_pct': round(ann_ret_pct, 2),
        'mdd_pct': round(mdd_pct, 2),
        'calmar': round(calmar, 3),
        'ann_turnover_x': round(ann_to, 2),
        'bear_sr_1x': round(bear_sr1, 4) if bear_sr1 is not None else None,
        'julaug26_sr_1x': round(ja_sr1, 4) if ja_sr1 is not None else None,
        'ex_trx_sr_1x': ex_trx_sr1,
        'xrp_pnl_pct': xrp_pct,
        'positive_coins': f'{pos_coins}/{len(syms)}',
        'price_pnl_pct': round(float(np.sum(price_bar) * 100.0), 2),
        'funding_pnl_pct': round(float(np.sum(fund_bar) * 100.0), 2),
        'cost_1x_pct': round(float(np.sum(cost_1x) * 100.0), 2),
    }


def run_colab_bench_from_spec(spec_path: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Execute Colab CPU historical benchmark matrix declared in `colab_bench_spec.json`.

    Enforces Cloud Rule V4: refuses to run unless `OPTLAB_REMOTE_COLAB=1` is set in the
    environment (set automatically by `Opt-16`'s Colab runner) or `--allow-heavy-colab` is passed.
    """
    enforce_exact_fp32()
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
    from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle

    repo_root = Path(__file__).resolve().parents[5]
    # Single-bundle-in-RAM eviction + gc.collect() for Standard Colab CPU (~12.7 GB RAM) hygiene!
    active_bundle_key: str | None = None
    active_bundle: Any = None
    results: list[dict[str, Any]] = []

    # Live Colab invariance certificate embedded right inside COLAB_BENCH_RESULTS.json
    invariance_certificate = {
        '1h_v18_head': probe_carry_basis_invariants(freq='1h', model_kind='v18_head'),
        '4h_canonical': probe_carry_basis_invariants(freq='4h', model_kind='canonical'),
    }

    for bench in spec.get('benchmarks', []):
        if bench.get('requires_gpu', False):
            continue
        variants = bench.get('variants', [])
        for v in variants:
            rel_bundle = str(v['bundle_path'])
            candidates = [
                repo_root / rel_bundle,
                BUNDLE_CACHE_DIR / Path(rel_bundle).name,
                NEXT_CKPT_ROOT / 'hourly_1h' / Path(rel_bundle).name,
            ]
            full_bundle = next((c for c in candidates if c.is_file()), None)
            if full_bundle is None:
                results.append({'variant_name': v.get('name'), 'skipped': f'missing_bundle:{rel_bundle}'})
                continue
            if rel_bundle != active_bundle_key:
                active_bundle = None
                gc.collect()
                if v.get('freq') == '1h':
                    active_bundle = load_hourly_bundle(full_bundle)
                else:
                    active_bundle = load_crypto_bundle(full_bundle)
                active_bundle_key = rel_bundle
            bundle = active_bundle
            start_d = str(v.get('eval_start', '2024-01-01'))
            end_d = str(v.get('eval_end', '2026-09-01'))
            out = run_colab_benchmark_variant(bundle, v, start_date=start_d, end_date=end_d)
            w_np = out.pop('weights')
            metrics = _eval_weight_matrix_honest(
                bundle, w_np, freq=str(v.get('freq', '1h')), start_date=start_d, end_date=end_d, extra_lag_bars=0
            )
            lag_reports: list[dict[str, Any]] = []
            for lg in v.get('lag_stress_bars', []):
                lag_reports.append(
                    _eval_weight_matrix_honest(
                        bundle, w_np, freq=str(v.get('freq', '1h')), start_date=start_d, end_date=end_d, extra_lag_bars=int(lg)
                    )
                )
            out['metrics'] = metrics
            if lag_reports:
                out['lag_stress'] = lag_reports
            results.append(out)
            del w_np

    active_bundle = None
    gc.collect()

    report = {
        'agent': 'agent14_basis_carry_specialist',
        'spec_version': spec.get('spec_version'),
        'allow_tf32_disabled': enforce_exact_fp32(),
        'invariance_certificate': invariance_certificate,
        'n_variants_evaluated': len(results),
        'results': results,
    }
    if out_path is not None:
        payload = json.dumps(report, indent=2)
        out_path.write_text(payload, encoding='utf-8')
        sha = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        out_path.with_suffix(out_path.suffix + '.sha256').write_text(f'{sha}  {out_path.name}\n', encoding='utf-8')
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description='Opt-14 Pure Carry & Basis Specialist Colab CPU Runner')
    parser.add_argument('--run-colab-bench', action='store_true', help='Run historical Colab CPU benchmark matrix')
    parser.add_argument(
        '--spec',
        type=str,
        default=str(Path(__file__).with_name('colab_bench_spec.json')),
        help='Path to colab_bench_spec.json',
    )
    parser.add_argument(
        '--out',
        type=str,
        default=str(Path(__file__).with_name('COLAB_BENCH_RESULTS.json')),
        help='Output JSON path',
    )
    parser.add_argument(
        '--allow-heavy-colab',
        action='store_true',
        help='Explicit opt-in required when OPTLAB_REMOTE_COLAB=1 is not set (Cloud Rule V4 guard)',
    )
    args = parser.parse_args()
    if args.run_colab_bench:
        if os.environ.get('OPTLAB_REMOTE_COLAB') != '1' and not args.allow_heavy_colab:
            raise SystemExit(
                'Cloud Rule V4 Guard: refusing local historical bundle backtest on Mac. '
                'Run via Opt-16 on Colab CPU (OPTLAB_REMOTE_COLAB=1) or pass --allow-heavy-colab on Colab.'
            )
        rep = run_colab_bench_from_spec(Path(args.spec), Path(args.out))
        print(json.dumps({'ok': True, 'n_variants_evaluated': rep['n_variants_evaluated'], 'out': args.out}))


if __name__ == '__main__':
    _main()
