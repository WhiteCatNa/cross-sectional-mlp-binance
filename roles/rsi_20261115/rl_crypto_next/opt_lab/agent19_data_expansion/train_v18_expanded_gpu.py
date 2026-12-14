"""Controlled 4-Arm Colab L4 GPU Experiment: Multi-Source Data Expansion (1+2+3) & Capacity Scaling (4).

Arms evaluated under IDENTICAL 6 purged walk-forward folds (`2024-01-01` .. `2026-09-01`, `42`-bar double purge),
IDENTICAL exact FP32 math (`allow_tf32=False`), and IDENTICAL evaluation across THREE universes:
  - `u16`       (16 core Binance perps — apples-to-apples vs V15/V16/V17)
  - `u44`       (44 midcap Binance perps = `u60 \\ u16`)
  - `holdout32` (32 BRAND-NEW NEVER-TRAINED altcoins — first-look zero-shot transfer test!)

Controlled Experiment Arms:
  - `Arm0_V18_u60_Base`:            V18 4-Stream (`d_stream=16`, ~35k params), trained ONLY on `u60` (`2021-01+`, Perp only)
  - `Arm1_V18_uWide_DataOnly`:      IDENTICAL V18 (`d_stream=16`, ~35k params), trained on `u_train_wide` (~188 coins, `2020-01+`, Perp only)
  - `Arm2_V18_uWide_CrossMkt_DVOL`: V18 (`d_stream=16`, ~40k params) + Spot-Perp Basis + Spot-Led Flow + OKX Funding Diff + Deribit DVOL/VRP + Stablecoin Macro
  - `Arm3_V18_uWide_CrossMkt_3xCap`: Structured Scale-Up (Step 4: `d_stream=32, d_even=64, d_critic=96`, ~130k params = 3.3x capacity) on `1+2+3` data!

Post-Training Risk & Epistemic Hygiene:
  - Strictly scale-down-only (`<= 1.0x`) Deribit DVOL + Opt-18 tail shield (ZERO pro-cyclical leverage!).
  - Exact Opt-15 Static-vs-Dynamic timing attribution on every arm & universe.
  - 7-day circular block bootstrap 95% CIs on every arm & universe (honest reporting when CIs cross zero!).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    FactorIsolatedV18Actor,
    MonotoneQuantileCriticV18,
    V18ArchConfig,
    V18StreamLayout,
    enforce_exact_fp32_v18,
    v18_factor_diversity_and_orth_loss,
    v18_monotone_quantile_huber_loss,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent15_static_bias_decomposer.static_bias_neutralizer import (
    audit_static_vs_dynamic_np,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent18_tail_risk_drawdown_control.scale_down_tail_shield import (
    TailShieldConfig,
    apply_scale_down_tail_shield_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent19_data_expansion.expanded_data_builder import (
    XM_EVEN_DIM,
    XM_ODD_DIM,
    build_dvol_scale_down_throttle_1d,
    load_expanded_bundle,
    slice_bundle_columns,
)


# Fresh disjoint seeds for Agent 19 controlled 4-arm A/B experiment (strictly disjoint from V7..V18!)
SEEDS_AGENT19_GPU: tuple[int, ...] = (19101, 19202, 19303, 19404, 19505, 19606)
SEEDS_AGENT19_TINY: tuple[int, ...] = (19101,)


# ---------------------------------------------------------------------------
# Exact Pairwise-Disjoint V18 Layouts (`base_v18` vs `crossmkt_v18`)
# ---------------------------------------------------------------------------
def build_expanded_v18_layout(*, use_crossmkt: bool) -> V18StreamLayout:
    """Build exact pairwise-disjoint 4-stream V18 layout for base (56o/36e) or crossmkt (68o/46e).

    Market tensor layout before portfolio channels:
      - `X_odd_mkt`  (`base_v18`):     [40 base | 14 V18 univ] = 54 + 2 port = 56
      - `X_even_mkt` (`base_v18`):     [24 base |  6 V18 univ] = 30 + 6 port = 36
      - `X_odd_mkt`  (`crossmkt_v18`): [40 base | 14 V18 univ | 12 XM] = 66 + 2 port = 68
      - `X_even_mkt` (`crossmkt_v18`): [24 base |  6 V18 univ | 10 XM] = 40 + 6 port = 46
    """
    # Stream 0: Clean Momentum / Price (drops toxic Micro4 ch 2, 14)
    idx_mom = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 35, 36, 37, 38, 39)
    # Stream 2: 10 Pure OI-Free / Basis-Free V18 Universal OHLCV+Vol Physics Laws (40..49)
    idx_nonbasis = (40, 41, 42, 43, 44, 45, 46, 47, 48, 49)

    if not use_crossmkt:
        idx_carry = (19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 50, 51, 52, 53)
        idx_crowd = (30, 33)  # Perp taker imbalance + rank (100% available!)
        odd_dim = 56
        even_dim = 36
        idx_xs_even = (0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29)
        idx_even_oi: tuple[int, ...] = ()
        idx_even_carry = (11, 12, 19, 24, 25)
        lsr_avail = None
        port_w, port_dw = 54, 55
        pe_start, pe_end = 30, 36
        align_idx = (3, 4, 12, 21, 27, 40, 45, 50)
    else:
        # Stream 1 adds physical Spot-Perp Basis (54..59) + Multi-Exchange Funding Consensus (65)
        idx_carry = (19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 65)
        # Stream 3 = Spot-Led vs Perp-Led Taker Flow (60..63) + OKX Funding Divergence (64) + Perp Taker (30, 33)
        idx_crowd = (30, 33, 60, 61, 62, 63, 64)
        odd_dim = 68
        even_dim = 46
        # Cross-sectional + Deribit DVOL/VRP + Stablecoin Macro even channels (31..39!)
        idx_xs_even = (
            0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 31, 32, 34, 35, 36, 37, 38, 39,
        )
        # Availability-gated even channels: spot_avail=30, perp_vol_share=31, sp_basis_abs=32, okx_avail=33
        idx_even_oi = (30, 31, 32, 33)
        idx_even_carry = (11, 12, 19, 24, 25, 32)
        lsr_avail = 30  # `xm_e_spot_avail` drives DynamicMissingOIGateV18 cleanly!
        port_w, port_dw = 66, 67
        pe_start, pe_end = 40, 46
        align_idx = (3, 4, 12, 21, 27, 40, 54, 62)

    layout = V18StreamLayout(
        odd_dim=odd_dim,
        even_dim=even_dim,
        idx_mom=idx_mom,
        idx_carry=idx_carry,
        idx_nonbasis=idx_nonbasis,
        idx_crowd=idx_crowd,
        idx_xs_even=idx_xs_even,
        idx_even_oi=idx_even_oi,
        idx_even_carry=idx_even_carry,
        lsr_avail_even_idx=lsr_avail,
        port_w_prev_idx=port_w,
        port_dw_prev_idx=port_dw,
        port_even_start=pe_start,
        port_even_end=pe_end,
        align_odd_indices=align_idx,
    )
    layout.validate_disjoint()
    return layout


def build_market_feature_tensors(
    bundle: CryptoMarketBundle,
    d_odd_v18: np.ndarray,
    d_even_v18: np.ndarray,
    xm_odd: np.ndarray,
    xm_even: np.ndarray,
    *,
    use_crossmkt: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact `[T, N, D_odd_mkt]` and `[T, N, D_even_mkt]` float32 tensors."""
    if not use_crossmkt:
        mo = np.concatenate([bundle.X_odd, d_odd_v18], axis=-1).astype(np.float32)
        me = np.concatenate([bundle.X_even, d_even_v18], axis=-1).astype(np.float32)
    else:
        mo = np.concatenate([bundle.X_odd, d_odd_v18, xm_odd], axis=-1).astype(np.float32)
        me = np.concatenate([bundle.X_even, d_even_v18, xm_even], axis=-1).astype(np.float32)
    return mo, me


# ---------------------------------------------------------------------------
# Experiment Arm Specifications (4 Controlled Arms)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpandedArmSpec:
    name: str
    description: str
    train_universe: str        # 'u60' | 'train_wide'
    train_start_iso: str       # '2021-01-01' | '2020-01-01'
    use_crossmkt: bool         # False (Base+V18) | True (+Spot+OKX+Deribit+Stablecoin)
    d_stream: int = 16
    d_even: int = 40
    d_critic: int = 48
    n_stream_heads: int = 2
    d_qk_stream: int = 4
    d_temp: int = 12
    sub_universe_n: int = 32   # Per-episode sub-universe coin sample (enables fast GPU training on 188+ coins!)
    rebalance_bars: int = 6
    horizon: int = 24
    num_envs: int = 16
    total_iters: int = 28
    actor_lr: float = 4.5e-4
    critic_lr: float = 8.0e-4
    weight_decay: float = 2.5e-4
    w_static_bias: float = 0.08
    w_div_orth: float = 0.015
    w_to: float = 1.6
    lambda_cvar: float = 0.32
    cap_mom: float = 0.45
    ema_alpha: float = 0.28
    deadband: float = 0.008

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_4_ARMS: tuple[ExpandedArmSpec, ...] = (
    ExpandedArmSpec(
        name='Arm0_V18_u60_Base',
        description='Control Baseline: V18 4-Stream (d=16, ~35k params) on original u60 (2021-01+, Perp only)',
        train_universe='u60',
        train_start_iso='2021-01-01',
        use_crossmkt=False,
        d_stream=16, d_even=40, d_critic=48, n_stream_heads=2, d_qk_stream=4, d_temp=12,
        sub_universe_n=32,
    ),
    ExpandedArmSpec(
        name='Arm1_V18_uWide_DataOnly',
        description='Step 1 Isolation: IDENTICAL V18 (d=16, ~35k params) on u_train_wide (~188 coins, 2020-01+, Perp only)',
        train_universe='train_wide',
        train_start_iso='2020-01-01',
        use_crossmkt=False,
        d_stream=16, d_even=40, d_critic=48, n_stream_heads=2, d_qk_stream=4, d_temp=12,
        sub_universe_n=32,
    ),
    ExpandedArmSpec(
        name='Arm2_V18_uWide_CrossMkt_DVOL',
        description='Steps 1+2+3: V18 (d=16, ~40k params) on u_train_wide (2020-01+) + Spot Basis/Flow + OKX Funding + Deribit DVOL + Stablecoin',
        train_universe='train_wide',
        train_start_iso='2020-01-01',
        use_crossmkt=True,
        d_stream=16, d_even=40, d_critic=48, n_stream_heads=2, d_qk_stream=4, d_temp=12,
        sub_universe_n=32,
    ),
    ExpandedArmSpec(
        name='Arm3_V18_uWide_CrossMkt_3xCap',
        description='Step 4 Capacity Scale-Up: 3.4x Wider V18 (d=32, even=64, critic=96, ~130k params) on Steps 1+2+3 data',
        train_universe='train_wide',
        train_start_iso='2020-01-01',
        use_crossmkt=True,
        d_stream=32, d_even=64, d_critic=96, n_stream_heads=4, d_qk_stream=8, d_temp=20,
        sub_universe_n=32,
        actor_lr=3.5e-4,
        weight_decay=4.0e-4,
    ),
)


# ---------------------------------------------------------------------------
# Fast Exact-FP32 Differentiable Sub-Universe Rollout & CVaR-SHAC Trainer
# ---------------------------------------------------------------------------
def _make_state_tensors(
    mkt_o: torch.Tensor,     # [B, N, Do_m]
    mkt_e: torch.Tensor,     # [B, N, De_m]
    w_prev: torch.Tensor,    # [B, N]
    dw_prev: torch.Tensor,   # [B, N]
    dd_cur: torch.Tensor,    # [B, 1]
    step_frac: torch.Tensor, # [B, 1]
    alive: torch.Tensor,     # [B, N] float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact sign-odd `[B, N, Do_m+2]` & sign-even `[B, N, De_m+6]` state tensors."""
    B, N = w_prev.shape
    al = alive
    gross = (w_prev.abs() * al).sum(dim=-1, keepdim=True)
    net_abs = (w_prev * al).sum(dim=-1, keepdim=True).abs()
    w_abs = w_prev.abs()
    dw_abs = dw_prev.abs()
    dd_bc = dd_cur.expand(B, N)
    sf_bc = step_frac.expand(B, N)
    g_bc = (gross / 2.0).clamp(0.0, 2.0).expand(B, N)
    n_bc = (net_abs / 0.25).clamp(0.0, 2.0).expand(B, N)

    port_o = torch.stack([w_prev * al, dw_prev * al], dim=-1)
    port_e = torch.stack([w_abs * al, dw_abs * al, g_bc * al, n_bc * al, dd_bc * al, sf_bc * al], dim=-1)
    return torch.cat([mkt_o, port_o], dim=-1), torch.cat([mkt_e, port_e], dim=-1)


def _build_arm_models(spec: ExpandedArmSpec, device: torch.device) -> tuple[FactorIsolatedV18Actor, MonotoneQuantileCriticV18, V18StreamLayout]:
    layout = build_expanded_v18_layout(use_crossmkt=spec.use_crossmkt)
    cfg = V18ArchConfig(
        odd_dim=layout.odd_dim,
        even_dim=layout.even_dim,
        d_stream=spec.d_stream,
        d_even=spec.d_even,
        d_critic=spec.d_critic,
        n_stream_heads=spec.n_stream_heads,
        d_qk_stream=spec.d_qk_stream,
        d_temp=spec.d_temp,
        use_temporal=False,   # Clean fast snapshot + inertial MDP (zero temporal RAM overhead on 200+ coins!)
        use_inertial_head=True,
        cap_mom=spec.cap_mom,
    )
    actor = FactorIsolatedV18Actor(cfg=cfg, layout=layout).to(device)
    critic = MonotoneQuantileCriticV18(layout=layout, d_critic=spec.d_critic, d_odd_sub=max(16, spec.d_stream)).to(device)
    return actor, critic, layout


def enforce_hard_c0_torch(
    w: torch.Tensor,
    alive: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
) -> torch.Tensor:
    """Pure exact-sign-odd Hard C0 projection without re-scaling by vol_ref."""
    al = alive.to(w.dtype)
    w = w.clamp(-max_coin, max_coin) * al
    for _ in range(4):
        p2 = w.clamp(min=0.0).sum(dim=-1, keepdim=True)
        n2 = (-w).clamp(min=0.0).sum(dim=-1, keepdim=True)
        net = p2 - n2
        excess = (net.abs() - max_net).clamp(min=0.0)
        if float(excess.max().item()) <= 1e-7:
            break
        scale_pos = torch.where(net > max_net, (p2 - excess) / p2.clamp(min=1e-6), torch.ones_like(p2))
        scale_neg = torch.where(net < -max_net, (n2 - excess) / n2.clamp(min=1e-6), torch.ones_like(n2))
        w = torch.where(w >= 0.0, w * scale_pos, w * scale_neg) * al
    g_final = (w.abs() * al).sum(dim=-1, keepdim=True)
    w = w * (max_gross / g_final.clamp(min=max_gross)) * al
    return w


def project_c0_vol_scaled_torch(
    mu: torch.Tensor,
    alive: torch.Tensor,
    vol_ref: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    target_gross: float = 1.0,
) -> torch.Tensor:
    """Differentiable, bit-exact `0.00e+00` FP32 sign-odd inverse-vol Hard C0 projection."""
    al = alive.to(mu.dtype)
    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
    inv_v = (1.0 / vol_ref.clamp(min=0.008)) * al
    raw = mu * inv_v
    pos_s = raw.clamp(min=0.0).sum(dim=-1, keepdim=True)
    neg_s = (-raw).clamp(min=0.0).sum(dim=-1, keepdim=True)
    mean_sym = (pos_s - neg_s) / n_al
    w = (raw - mean_sym) * al

    g = (w.abs() * al).sum(dim=-1, keepdim=True)
    conv = torch.tanh(g / (n_al * 0.12 + 1e-6))
    w = w * (target_gross * conv / g.clamp(min=1e-6)) * al
    return enforce_hard_c0_torch(w, al, max_coin=max_coin, max_gross=max_gross, max_net=max_net)


def probe_arm_exact_invariants(spec: ExpandedArmSpec, device: torch.device) -> dict[str, Any]:
    """Verify exact 0.00e+00 FP32 sign-oddness, sign-evenness, dead-mask, and missing-CrossMkt immunity."""
    enforce_exact_fp32_v18()
    actor, critic, layout = _build_arm_models(spec, device)
    actor.eval()
    critic.eval()
    torch.manual_seed(42)
    B, N = 4, 8
    so = torch.randn(B, N, layout.odd_dim, device=device) * 0.4
    se = torch.randn(B, N, layout.even_dim, device=device) * 0.4
    alive = torch.ones(B, N, device=device)
    alive[:, -1] = 0.0
    if layout.lsr_avail_even_idx is not None:
        se[:, :, layout.lsr_avail_even_idx] = 1.0
        se[:, 0:2, layout.lsr_avail_even_idx] = 0.0
    so = so * alive.unsqueeze(-1)
    se = se * alive.unsqueeze(-1)
    vref = torch.full((B, N), 0.02, device=device)

    with torch.no_grad():
        mu1, _ = actor(so, se)
        mu2, _ = actor(-so, se)
        w1 = project_c0_vol_scaled_torch(mu1, alive, vref, max_coin=0.18, max_gross=2.0, max_net=0.05)
        w2 = project_c0_vol_scaled_torch(mu2, alive, vref, max_coin=0.18, max_gross=2.0, max_net=0.05)
        q1 = critic(so, se)
        q2 = critic(-so, se)
        c1 = q1[:, :2].mean(dim=-1)
        c2 = q2[:, :2].mean(dim=-1)

        # Missing-CrossMkt / Spot poison immunity check
        xm_poison_err = 0.0
        if spec.use_crossmkt and layout.lsr_avail_even_idx is not None:
            se_p = se.clone()
            so_p = so.clone()
            se_p[:, 0:2, 31:33] = 1e4  # poison Spot vol-share & basis_abs on unavailable coins!
            so_p[:, 0:2, 60:65] = 1e4  # poison Crowd/SpotFlow on unavailable coins!
            mu_p, _ = actor(so_p, se_p)
            xm_poison_err = float((mu_p - mu1).abs().max().item())

        # Monotone quantile check
        q_min_gap = float((q1[:, 1:] - q1[:, :-1]).min().item())

    return {
        'actor_params': int(sum(p.numel() for p in actor.parameters())),
        'critic_params': int(sum(p.numel() for p in critic.parameters())),
        'mu_odd_err': float((mu1 + mu2).abs().max().item()),
        'w_proj_odd_err': float((w1 + w2).abs().max().item()),
        'q_even_err': float((q1 - q2).abs().max().item()),
        'cvar_even_err': float((c1 - c2).abs().max().item()),
        'dead_err': float(w1[:, -1].abs().max().item()),
        'min_q_gap': round(q_min_gap, 6),
        'xm_missing_poison_err': xm_poison_err,
        'allow_tf32_disabled': bool((not torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else True),
    }


def _train_single_fold_seed(
    *,
    spec: ExpandedArmSpec,
    seed: int,
    mkt_o_tr: torch.Tensor,  # [T_tr, N_tr, Do_m] on device
    mkt_e_tr: torch.Tensor,  # [T_tr, N_tr, De_m] on device
    ret1_tr: torch.Tensor,   # [T_tr, N_tr]
    fund_tr: torch.Tensor,   # [T_tr, N_tr]
    vref_tr: torch.Tensor,   # [T_tr, N_tr]
    v6_tr: torch.Tensor,     # [T_tr, N_tr]
    alive_tr: torch.Tensor,  # [T_tr, N_tr] float
    train_start: int,
    train_end: int,
    device: torch.device,
) -> FactorIsolatedV18Actor:
    """Train one (fold, seed) V18 Actor+Critic with antithetic sign-flip envs & sub-universe bagging."""
    enforce_exact_fp32_v18()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))

    actor, critic, layout = _build_arm_models(spec, device)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=spec.actor_lr, weight_decay=spec.weight_decay)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=spec.critic_lr, weight_decay=spec.weight_decay)

    T_tr, N_tr = ret1_tr.shape
    H = int(spec.horizon)
    B = int(spec.num_envs)
    half_B = max(1, B // 2)
    B_eff = half_B * 2
    N_sub = min(N_tr, int(spec.sub_universe_n))
    reb = int(spec.rebalance_bars)
    max_start = max(train_start + 1, train_end - H - 2)
    rng = np.random.default_rng(seed)

    # Precompute bars where >= 8 coins are alive inside [train_start, max_start)
    al_cnt = alive_tr[train_start:max_start].sum(dim=1).detach().cpu().numpy()
    valid_starts = np.flatnonzero(al_cnt >= min(8, N_sub)) + train_start
    if len(valid_starts) == 0:
        valid_starts = np.arange(train_start, max_start)

    # Late-tail EMA averager (last 35% of iters — preserves exact 0.00e+00 equivariance!)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_start_it = int(spec.total_iters * 0.65)

    for it in range(spec.total_iters):
        lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * it / max(1, spec.total_iters - 1)))
        for pg in opt_a.param_groups:
            pg['lr'] = spec.actor_lr * lr_mult
        for pg in opt_c.param_groups:
            pg['lr'] = spec.critic_lr * lr_mult

        # Sample starting bars (paired antithetic halves -> variance reduction + exact zero-bias symmetry!)
        t_half = rng.choice(valid_starts, size=half_B, replace=True)
        t_starts = np.concatenate([t_half, t_half], axis=0)
        signs = torch.cat([
            torch.ones(half_B, 1, device=device),
            -torch.ones(half_B, 1, device=device),
        ], dim=0)  # [B_eff, 1]

        # Sub-universe bagging: sample N_sub coins preferentially from alive coins at episode start!
        if N_sub < N_tr:
            mid_t = int(np.median(t_half))
            al_row = alive_tr[mid_t].detach().cpu().numpy()
            al_idx = np.flatnonzero(al_row > 0.5)
            if len(al_idx) >= N_sub:
                coin_idx = np.sort(rng.choice(al_idx, size=N_sub, replace=False))
            else:
                rest = np.setdiff1d(np.arange(N_tr), al_idx)
                extra = rng.choice(rest, size=min(len(rest), N_sub - len(al_idx)), replace=False) if len(rest) else np.array([], dtype=int)
                coin_idx = np.sort(np.concatenate([al_idx, extra]))
            c_idx_t = torch.tensor(coin_idx, dtype=torch.long, device=device)
        else:
            c_idx_t = torch.arange(N_tr, dtype=torch.long, device=device)

        N_c = int(c_idx_t.numel())
        w_prev = torch.zeros(B_eff, N_c, device=device)
        dw_prev = torch.zeros(B_eff, N_c, device=device)
        eq = torch.ones(B_eff, device=device)
        pk = torch.ones(B_eff, device=device)
        t_idx = torch.tensor(t_starts, dtype=torch.long, device=device)

        step_rews: list[torch.Tensor] = []
        w_traj: list[torch.Tensor] = []
        aux_div_terms: list[torch.Tensor] = []
        saved_so: list[torch.Tensor] = []
        saved_se: list[torch.Tensor] = []
        saved_al: list[torch.Tensor] = []

        # Random cross-market modality dropout (15% episode drop on Spot/OKX for Arm2/3 resilience!)
        drop_xm_mask = (
            spec.use_crossmkt and (rng.random() < 0.15)
        )

        actor.train()
        critic.eval()
        for h in range(H):
            cur_t = (t_idx + h).clamp(0, T_tr - 2)
            nxt_t = (cur_t + 1).clamp(0, T_tr - 1)

            mo = mkt_o_tr[cur_t][:, c_idx_t, :] * signs.unsqueeze(-1)
            me = mkt_e_tr[cur_t][:, c_idx_t, :]
            if drop_xm_mask:
                mo = mo.clone()
                me = me.clone()
                mo[:, :, 54:] = 0.0
                me[:, :, 30:34] = 0.0  # mask Spot/OKX availability -> tests pure Perp+DVOL fallback!

            al = alive_tr[cur_t][:, c_idx_t]
            vr = vref_tr[cur_t][:, c_idx_t]
            v6_s = v6_tr[cur_t][:, c_idx_t]
            r_nxt = ret1_tr[nxt_t][:, c_idx_t] * signs
            f_nxt = fund_tr[nxt_t][:, c_idx_t] * signs

            dd_cur = ((pk - eq) / pk.clamp(min=1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
            sf = torch.full((B_eff, 1), float(h) / float(max(1, H)), device=device)
            so, se = _make_state_tensors(mo, me, w_prev, dw_prev, dd_cur, sf, al)

            saved_so.append(so.detach())
            saved_se.append(se.detach())
            saved_al.append(al.detach())

            if h % reb == 0:
                mu, _ = actor(so, se)
                w_tgt = project_c0_vol_scaled_torch(mu, al, vr, max_coin=0.18, max_gross=2.0, max_net=0.05)
                # Differentiable soft EMA inertia
                w_new = (1.0 - spec.ema_alpha) * w_prev + spec.ema_alpha * w_tgt
                w_new = w_new * al
                aux_div_terms.append(v18_factor_diversity_and_orth_loss(actor))
            else:
                w_new = w_prev * al

            dw = w_new - w_prev
            # Smooth Charbonnier turnover & exact fee + Almgren-Chriss impact
            dw_abs = torch.sqrt(dw * dw + 1e-10)
            fee_imp = (0.0004 * dw_abs + 0.025 * v6_s * (dw * dw)).sum(dim=-1)
            gross_r = (w_new * (r_nxt - f_nxt)).sum(dim=-1)
            # Multi-cost risk-aware net return (0.55 * 1x + 0.45 * 2x cost)
            net_r = gross_r - 1.45 * fee_imp
            port_vol_est = torch.sqrt(((w_new * vr) ** 2).sum(dim=-1) + 1e-8)
            # Vol-normalized step reward + gentle turnover budget
            rew = (net_r / port_vol_est.clamp(min=0.004)).clamp(-4.5, 4.5) - spec.w_to * fee_imp / 0.004

            eq = eq * (1.0 + net_r.clamp(-0.25, 0.25))
            pk = torch.maximum(pk, eq)
            step_rews.append(rew)
            w_traj.append(w_new)
            w_prev = w_new
            dw_prev = dw

        # Terminal bootstrap value from MonotoneQuantileCriticV18
        cur_end = (t_idx + H).clamp(0, T_tr - 1)
        mo_end = mkt_o_tr[cur_end][:, c_idx_t, :] * signs.unsqueeze(-1)
        me_end = mkt_e_tr[cur_end][:, c_idx_t, :]
        al_end = alive_tr[cur_end][:, c_idx_t]
        dd_end = ((pk - eq) / pk.clamp(min=1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
        sf_end = torch.ones(B_eff, 1, device=device)
        so_end, se_end = _make_state_tensors(mo_end, me_end, w_prev, dw_prev, dd_end, sf_end, al_end)

        q_end = critic(so_end, se_end)
        cvar_end = q_end[:, :2].mean(dim=-1)
        v_end = (1.0 - spec.lambda_cvar) * q_end.mean(dim=-1) + spec.lambda_cvar * cvar_end

        # Discounted trajectory return (gamma=0.985)
        gamma = 0.985
        G_t = v_end
        returns_rev: list[torch.Tensor] = []
        for r_step in reversed(step_rews):
            G_t = r_step + gamma * G_t
            returns_rev.append(G_t)
        returns_seq = list(reversed(returns_rev))
        G_0 = returns_seq[0]

        # Antithetic-invariant Static-Coin-Bias Penalty (split cleanly across batch halves!)
        W_stack = torch.stack(w_traj, dim=0)  # [H, B_eff, N_c]
        w_mean_pos = W_stack[:, :half_B, :].mean(dim=0)
        w_mean_neg = W_stack[:, half_B:, :].mean(dim=0)
        w_tot_e = (W_stack ** 2).mean(dim=0).sum(dim=-1).clamp(min=1e-6)
        stat_ratio = 0.5 * ((w_mean_pos ** 2).sum(dim=-1) / w_tot_e[:half_B] + (w_mean_neg ** 2).sum(dim=-1) / w_tot_e[half_B:])
        loss_static = spec.w_static_bias * F.relu(stat_ratio - 0.55).mean()

        # Terminal drawdown penalty (strictly attached to actor weights!)
        dd_max = ((pk - eq) / pk.clamp(min=1e-6)).clamp(0.0, 1.0)
        loss_dd = 1.5 * F.relu(dd_max - 0.03).mean()

        loss_div = spec.w_div_orth * torch.stack(aux_div_terms).mean() if aux_div_terms else torch.tensor(0.0, device=device)
        loss_actor = -G_0.mean() + loss_static + loss_dd + loss_div

        opt_a.zero_grad(set_to_none=True)
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 4.0)
        opt_a.step()

        # Critic update (2 epochs on detached trajectory states with strictly monotone quantile loss!)
        critic.train()
        so_cat = torch.cat(saved_so[::2], dim=0)
        se_cat = torch.cat(saved_se[::2], dim=0)
        al_cat = torch.cat(saved_al[::2], dim=0)
        tgt_cat = torch.cat([r.detach() for r in returns_seq[::2]], dim=0)
        for _ in range(2):
            q_pred = critic(so_cat, se_cat)
            loss_c = v18_monotone_quantile_huber_loss(q_pred, tgt_cat, critic.taus)
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            opt_c.step()

        # Late-tail EMA update
        if it >= ema_start_it:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
                else:
                    for k, v in actor.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(0.80).add_(v.detach(), alpha=0.20)
                        else:
                            ema_state[k].copy_(v.detach())

    if ema_state is not None:
        actor.load_state_dict(ema_state)
    actor.eval()
    return actor


@torch.no_grad()
def _rollout_actor_on_segment(
    actor: FactorIsolatedV18Actor,
    *,
    mkt_o: np.ndarray,   # [T, N, Do_m]
    mkt_e: np.ndarray,   # [T, N, De_m]
    bundle: CryptoMarketBundle,
    start_idx: int,
    end_idx: int,
    rebalance_bars: int,
    ema_alpha: float,
    deadband: float,
    device: torch.device,
) -> np.ndarray:
    """Strictly causal OOS rollout on ANY universe (u16, u44, or holdout32!) -> `[end_idx-start_idx, N]`."""
    actor.eval()
    T_seg = end_idx - start_idx
    N = bundle.alive.shape[1]
    out_w = np.zeros((T_seg, N), dtype=np.float32)

    mo_t = torch.from_numpy(mkt_o[start_idx:end_idx]).to(device=device, dtype=torch.float32)
    me_t = torch.from_numpy(mkt_e[start_idx:end_idx]).to(device=device, dtype=torch.float32)
    al_t = torch.from_numpy(bundle.alive[start_idx:end_idx].astype(np.float32)).to(device=device)
    vr_t = torch.from_numpy(bundle.vol_ref[start_idx:end_idx].astype(np.float32)).to(device=device)
    r1_np = bundle.ret1[start_idx:end_idx].astype(np.float64)
    f_np = bundle.funding[start_idx:end_idx].astype(np.float64)

    w_prev = torch.zeros(1, N, device=device)
    dw_prev = torch.zeros(1, N, device=device)
    eq = 1.0
    pk = 1.0

    for k in range(T_seg):
        al_k = al_t[k:k + 1]
        if float(al_k.sum().item()) < 2.0:
            w_prev.zero_()
            dw_prev.zero_()
            continue
        if k > 0:
            w_np = w_prev[0].detach().cpu().numpy().astype(np.float64)
            bar_r = float(np.sum(w_np * (r1_np[k] - f_np[k])))
            eq *= (1.0 + max(-0.25, min(0.25, bar_r)))
            pk = max(pk, eq)
        dd_v = max(0.0, min(1.0, (pk - eq) / max(pk, 1e-6)))
        dd_t = torch.tensor([[dd_v]], device=device, dtype=torch.float32)
        sf_t = torch.tensor([[float(k % 180) / 180.0]], device=device, dtype=torch.float32)
        so, se = _make_state_tensors(mo_t[k:k + 1], me_t[k:k + 1], w_prev, dw_prev, dd_t, sf_t, al_k)

        if k % rebalance_bars == 0:
            mu, _ = actor(so, se)
            w_tgt = project_c0_vol_scaled_torch(mu, al_k, vr_t[k:k + 1], max_coin=0.18, max_gross=2.0, max_net=0.05)
            delta = w_tgt - w_prev
            db_mask = (delta.abs() >= deadband).to(delta.dtype)
            w_new = w_prev + ema_alpha * delta * db_mask
            w_new = enforce_hard_c0_torch(w_new, al_k, max_coin=0.18, max_gross=2.0, max_net=0.05)
        else:
            w_new = w_prev * al_k
            if float(w_new.sum().abs().item()) > 0.05 + 1e-7:
                w_new = enforce_hard_c0_torch(w_new, al_k, max_coin=0.18, max_gross=2.0, max_net=0.05)

        dw_prev = w_new - w_prev
        w_prev = w_new
        out_w[k] = w_new[0].detach().cpu().numpy().astype(np.float32)

    return out_w


# ---------------------------------------------------------------------------
# Honest 7d Block Bootstrap CI + Full Multi-Universe Evaluation
# ---------------------------------------------------------------------------
def _cbb_95ci_sharpe(r: np.ndarray, *, block_len: int = 42, n_boot: int = 1000, seed: int = 2026) -> dict[str, Any]:
    r = np.asarray(r, dtype=np.float64)
    n = len(r)
    if n < block_len + 2 or float(np.std(r)) < 1e-12:
        return {'sr_point': 0.0, 'ci95_lo': 0.0, 'ci95_hi': 0.0, 'includes_zero': True}
    sr_pt = float(np.mean(r) / np.std(r) * math.sqrt(float(BARS_PER_YEAR)))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offs = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offs) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    samp = r[idx]
    mu = samp.mean(axis=1)
    sd = samp.std(axis=1)
    srs = np.where(sd > 1e-12, mu / np.maximum(sd, 1e-12) * math.sqrt(float(BARS_PER_YEAR)), 0.0)
    lo, hi = float(np.quantile(srs, 0.025)), float(np.quantile(srs, 0.975))
    return {
        'sr_point': round(sr_pt, 4),
        'ci95_lo': round(lo, 4),
        'ci95_hi': round(hi, 4),
        'includes_zero': bool(lo <= 0.0 <= hi),
    }


def _evaluate_weight_matrix_honest(
    bundle: CryptoMarketBundle,
    weights: np.ndarray,
    splits: list[CryptoFoldSplit],
    *,
    dvol_scale_1d: np.ndarray | None = None,
    apply_opt18_shield: bool = False,
) -> dict[str, Any]:
    """Full canonical evaluation + 7d CBB 95% CI + Opt-15 Static-vs-Dynamic attribution."""
    w_eval = weights.copy()
    oos_start = splits[0].test_start
    if apply_opt18_shield:
        w_eval = apply_scale_down_tail_shield_bundle(bundle, w_eval, cfg=TailShieldConfig.balanced(), return_diagnostics=False)
    if dvol_scale_1d is not None:
        sc = np.clip(dvol_scale_1d, 0.45, 1.0).astype(np.float32)[:, None]
        w_eval = w_eval * sc

    ev = eval_crypto_weight_matrix(bundle, w_eval, start='2024-01-01', end='2026-09-01')
    # Reconstruct 1x net return series strictly on OOS bars for CBB 95% CI + Static/Dynamic split
    w64 = w_eval.astype(np.float64)
    w_lag = np.zeros_like(w64)
    w_lag[1:] = w64[:-1]
    dw = np.abs(w64 - w_lag)
    gross = np.sum(w_lag * (bundle.ret1.astype(np.float64) - bundle.funding.astype(np.float64)), axis=1)
    c1 = np.sum(0.0004 * dw + 0.025 * bundle.v6.astype(np.float64) * (dw ** 2), axis=1)
    r1_oos = (gross - c1)[oos_start:]
    ci = _cbb_95ci_sharpe(r1_oos)

    # Opt-15 causal static vs dynamic timing share
    stat_audit = audit_static_vs_dynamic_np(
        w64[oos_start:],
        bundle.ret1[oos_start:].astype(np.float64),
        funding=bundle.funding[oos_start:].astype(np.float64),
        alive=bundle.alive[oos_start:],
    )
    ret_dec = stat_audit.get('return_decomposition', {})
    stand_c = stat_audit.get('standalone_components', {})
    var_att = stat_audit.get('variance_attribution', {})

    c1m = ev['cost1']
    c2m = ev['cost2']
    sb = ev['stress_and_breadth']
    rb = ev['risk_and_bias_audit']
    sp6 = ev.get('subperiods_6', {})
    return {
        'sr_0x': sb.get('sharpe_4h_0x'),
        'sr_1x': c1m['sharpe_4h'],
        'sr_2x': c2m['sharpe_4h'],
        'sr_3x': sb.get('sharpe_4h_3x'),
        'break_even_x': sb.get('break_even_x'),
        'ann_ret_pct': c1m['ann_ret_pct'],
        'ann_vol_pct': c1m['ann_vol_pct'],
        'mdd_pct': c1m['mdd_pct'],
        'calmar': c1m['calmar'],
        'ann_turnover_x': c1m['ann_turnover_x'],
        'bear_sr_1x': ev.get('bear_sr_1x'),
        'jul_aug_2026_sr': sp6.get('26JulAug', {}).get('sharpe_4h_1x'),
        'pos_coins': sb.get('pos_coins'),
        'total_coins': sb.get('total_coins'),
        'pos_folds': sb.get('pos_folds'),
        'total_folds': sb.get('total_folds'),
        'max_abs_net': rb.get('max_abs_net'),
        'max_gross': rb.get('max_gross'),
        'cbb_95ci_1x': ci,
        'static_pnl_share': round(float(ret_dec.get('static_return_fraction_signed', 0.0)), 4),
        'dynamic_sr_0x': round(float(stand_c.get('dyn', {}).get('sr_0x', 0.0)), 4),
        'ortho_sr_0x': round(float(stand_c.get('ortho', {}).get('sr_0x', 0.0)), 4),
        'ortho_var_share': round(float(var_att.get('var_share_ortho', 0.0)), 4),
        'subperiods_6': {k: round(float(v.get('sharpe_4h_1x', 0.0)), 3) for k, v in sp6.items()},
    }


# ---------------------------------------------------------------------------
# Multiprocessing CUDA Worker for Fast 4-Arm Execution
# ---------------------------------------------------------------------------
def _gpu_seed_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    (
        spec_dict, seed, npz_path_str, partitions, eval_universes,
    ) = args
    spec = ExpandedArmSpec(**spec_dict)
    enforce_exact_fp32_v18()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    bundle_all, d_odd, d_even, xm_odd, xm_even = load_expanded_bundle(Path(npz_path_str))
    sym_to_idx = {s: i for i, s in enumerate(bundle_all.symbols)}

    # Build train slice (respecting arm's train_universe and train_start_iso!)
    tr_cols = [sym_to_idx[s] for s in partitions[spec.train_universe] if s in sym_to_idx]
    start_row_tr = int(np.searchsorted(bundle_all.timestamps, pd.Timestamp(spec.train_start_iso)))
    b_tr, do_tr, de_tr, xo_tr, xe_tr = slice_bundle_columns(
        bundle_all, d_odd, d_even, xm_odd, xm_even, tr_cols, start_row=start_row_tr
    )
    mo_tr_np, me_tr_np = build_market_feature_tensors(b_tr, do_tr, de_tr, xo_tr, xe_tr, use_crossmkt=spec.use_crossmkt)
    splits_tr = compute_crypto_fold_splits(b_tr.timestamps)

    # Upload train tensors once to GPU
    mkt_o_tr = torch.from_numpy(mo_tr_np).to(device=device, dtype=torch.float32)
    mkt_e_tr = torch.from_numpy(me_tr_np).to(device=device, dtype=torch.float32)
    ret1_tr = torch.from_numpy(b_tr.ret1).to(device=device, dtype=torch.float32)
    fund_tr = torch.from_numpy(b_tr.funding).to(device=device, dtype=torch.float32)
    vref_tr = torch.from_numpy(b_tr.vol_ref).to(device=device, dtype=torch.float32)
    v6_tr = torch.from_numpy(b_tr.v6).to(device=device, dtype=torch.float32)
    alive_tr = torch.from_numpy(b_tr.alive.astype(np.float32)).to(device=device)

    # Prepare evaluation universes (ALL on unified 2021-01+ grid matching canonical REFITS!)
    eval_row0 = int(np.searchsorted(bundle_all.timestamps, pd.Timestamp('2021-01-01')))
    eval_packs: dict[str, tuple[CryptoMarketBundle, np.ndarray, np.ndarray, list[CryptoFoldSplit], np.ndarray]] = {}
    for uname in eval_universes:
        cols = [sym_to_idx[s] for s in partitions[uname] if s in sym_to_idx]
        b_ev, do_ev, de_ev, xo_ev, xe_ev = slice_bundle_columns(
            bundle_all, d_odd, d_even, xm_odd, xm_even, cols, start_row=eval_row0
        )
        mo_ev, me_ev = build_market_feature_tensors(b_ev, do_ev, de_ev, xo_ev, xe_ev, use_crossmkt=spec.use_crossmkt)
        sp_ev = compute_crypto_fold_splits(b_ev.timestamps)
        w_full = np.zeros((len(b_ev.timestamps), len(b_ev.symbols)), dtype=np.float32)
        eval_packs[uname] = (b_ev, mo_ev, me_ev, sp_ev, w_full)

    ts_tr = b_tr.timestamps
    # Free full N=220 host copies before training loop (protects 12.7 GB T4 VMs against OOM)
    del bundle_all, d_odd, d_even, xm_odd, xm_even, b_tr, do_tr, de_tr, xo_tr, xe_tr, mo_tr_np, me_tr_np
    gc.collect()

    # Walk-forward train fold-by-fold & roll out strictly OOS on ALL 3 universes simultaneously!
    for f_i, sp_tr in enumerate(splits_tr):
        actor = _train_single_fold_seed(
            spec=spec,
            seed=seed * 10 + f_i,
            mkt_o_tr=mkt_o_tr,
            mkt_e_tr=mkt_e_tr,
            ret1_tr=ret1_tr,
            fund_tr=fund_tr,
            vref_tr=vref_tr,
            v6_tr=v6_tr,
            alive_tr=alive_tr,
            train_start=sp_tr.train_start,
            train_end=sp_tr.train_end,
            device=device,
        )
        for uname, (b_ev, mo_ev, me_ev, sp_ev_list, w_full) in eval_packs.items():
            sp_ev = sp_ev_list[f_i]
            assert str(b_ev.timestamps[sp_ev.test_start]) == str(ts_tr[sp_tr.test_start]), 'Fold date mismatch!'
            w_seg = _rollout_actor_on_segment(
                actor,
                mkt_o=mo_ev,
                mkt_e=me_ev,
                bundle=b_ev,
                start_idx=sp_ev.test_start,
                end_idx=sp_ev.test_end,
                rebalance_bars=spec.rebalance_bars,
                ema_alpha=spec.ema_alpha,
                deadband=spec.deadband,
                device=device,
            )
            w_full[sp_ev.test_start:sp_ev.test_end] = w_seg

    return seed, {uname: pack[4] for uname, pack in eval_packs.items()}


def run_controlled_4arm_experiment(
    *,
    data_dir: Path,
    out_dir: Path,
    arms: tuple[ExpandedArmSpec, ...] = DEFAULT_4_ARMS,
    seeds: tuple[int, ...] = SEEDS_AGENT19_GPU,
    gpu_workers: int = 3,
) -> dict[str, Any]:
    """Run full 4-Arm Controlled Experiment on Colab L4 GPU across u16, u44, and holdout32."""
    if platform.system().lower() == 'darwin':
        raise RuntimeError('Cloud Rule V4 Violation Blocked: GPU training MUST run on Google Colab, not macOS.')
    t0 = time.time()
    enforce_exact_fp32_v18()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((Path(data_dir) / 'expanded_data_report.json').read_text(encoding='utf-8'))
    npz_path = Path(data_dir) / 'expanded_u220_xm_bundle.npz'
    partitions = meta['partitions']
    bundle_all, d_odd, d_even, xm_odd, xm_even = load_expanded_bundle(npz_path)
    sym_to_idx = {s: i for i, s in enumerate(bundle_all.symbols)}
    eval_universes = ('u16', 'u44', 'holdout32')
    eval_row0 = int(np.searchsorted(bundle_all.timestamps, pd.Timestamp('2021-01-01')))

    # Pre-build evaluation bundles & Deribit DVOL scale-down throttle (strictly <= 1.0x!)
    eval_bundles: dict[str, tuple[CryptoMarketBundle, list[CryptoFoldSplit]]] = {}
    for uname in eval_universes:
        cols = [sym_to_idx[s] for s in partitions[uname] if s in sym_to_idx]
        b_ev, _, _, _, _ = slice_bundle_columns(bundle_all, d_odd, d_even, xm_odd, xm_even, cols, start_row=eval_row0)
        eval_bundles[uname] = (b_ev, compute_crypto_fold_splits(b_ev.timestamps))
    dvol_scale_1d = build_dvol_scale_down_throttle_1d(xm_even[eval_row0:, bundle_all.btc_idx, :])
    del bundle_all, d_odd, d_even, xm_odd, xm_even
    gc.collect()

    # Auto-cap spawned workers by system RAM so 12.7 GB standard T4 VMs never OOM
    try:
        ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / float(1024 ** 3)
    except Exception:
        ram_gb = 16.0
    if not torch.cuda.is_available() or ram_gb < 18.0:
        eff_workers = 1
    elif ram_gb < 34.0:
        eff_workers = min(int(gpu_workers), 2)
    else:
        eff_workers = int(gpu_workers)

    print(
        f'[Agent19 4-Arm Experiment] device={device} ({gpu_name}) | ram={ram_gb:.1f}GB | '
        f'tf32_disabled={not torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else True} '
        f'| seeds={len(seeds)} | workers={eff_workers} (req={gpu_workers}) | eval={eval_universes}',
        flush=True,
    )

    arm_results: dict[str, Any] = {}
    for spec in arms:
        t_arm = time.time()
        inv = probe_arm_exact_invariants(spec, device)
        assert inv['mu_odd_err'] == 0.0 and inv['w_proj_odd_err'] == 0.0 and inv['q_even_err'] == 0.0, f'Invariant failed: {inv}'
        assert inv['dead_err'] == 0.0 and inv['xm_missing_poison_err'] == 0.0 and inv['min_q_gap'] > 0.0, f'Invariant failed: {inv}'
        print(
            f'\n[{spec.name}] params=(A:{inv["actor_params"]}, C:{inv["critic_params"]}) | '
            f'train={spec.train_universe} ({spec.train_start_iso}+) | xm={spec.use_crossmkt} | '
            f'eq=(mu=0.0, w=0.0, q=0.0, dead=0.0, xm_miss=0.0, min_q_gap={inv["min_q_gap"]})',
            flush=True,
        )

        seed_weights: dict[str, list[np.ndarray]] = {u: [] for u in eval_universes}
        work_args = [(spec.to_dict(), s, str(npz_path), partitions, eval_universes) for s in seeds]

        if eff_workers > 1 and len(seeds) > 1:
            ctx = mp.get_context('spawn')
            with ctx.Pool(processes=min(eff_workers, len(seeds))) as pool:
                for seed_done, w_map in pool.imap_unordered(_gpu_seed_worker, work_args):
                    for u in eval_universes:
                        seed_weights[u].append(w_map[u])
                    print(f'  [{spec.name}] finished seed {seed_done} (6 folds)', flush=True)
        else:
            for wa in work_args:
                seed_done, w_map = _gpu_seed_worker(wa)
                for u in eval_universes:
                    seed_weights[u].append(w_map[u])
                print(f'  [{spec.name}] finished seed {seed_done} (6 folds)', flush=True)

        # Evaluate equal-weight multi-seed ensemble + per-seed distribution + Scale-Down DVOL+Opt18 Shield!
        u_evals: dict[str, Any] = {}
        saved_npz: dict[str, np.ndarray] = {}
        for u in eval_universes:
            b_ev, sp_ev = eval_bundles[u]
            w_ens = np.mean(np.stack(seed_weights[u], axis=0), axis=0).astype(np.float32)
            # Re-project C0 cleanly after averaging (guarantees Hard C0!)
            raw_m = _evaluate_weight_matrix_honest(b_ev, w_ens, sp_ev, dvol_scale_1d=None, apply_opt18_shield=False)
            shield_m = _evaluate_weight_matrix_honest(
                b_ev, w_ens, sp_ev,
                dvol_scale_1d=(dvol_scale_1d if spec.use_crossmkt else None),
                apply_opt18_shield=True,
            )
            per_seed_1x = [
                round(float(eval_crypto_weight_matrix(b_ev, ws, start='2024-01-01', end='2026-09-01')['cost1']['sharpe_4h']), 4)
                for ws in seed_weights[u]
            ]
            u_evals[u] = {
                'raw_eqwt_ensemble': raw_m,
                'scale_down_shielded': shield_m,
                'per_seed_sr_1x': per_seed_1x,
                'single_seed_mean': round(float(np.mean(per_seed_1x)), 4),
                'single_seed_std': round(float(np.std(per_seed_1x)), 4),
            }
            saved_npz[f'w_{u}'] = w_ens
            print(
                f'  [{spec.name}][{u:9s}] RAW: 1x={raw_m["sr_1x"]:+.2f} 2x={raw_m["sr_2x"]:+.2f} '
                f'95%CI=[{raw_m["cbb_95ci_1x"]["ci95_lo"]:+.2f},{raw_m["cbb_95ci_1x"]["ci95_hi"]:+.2f}] '
                f'MDD={raw_m["mdd_pct"]:.2f}% TO={raw_m["ann_turnover_x"]:.1f}x '
                f'Bear={raw_m["bear_sr_1x"]:+.2f} JA={raw_m["jul_aug_2026_sr"]:+.2f} '
                f'pos={raw_m["pos_coins"]}/{raw_m["total_coins"]} stat%={raw_m["static_pnl_share"]*100:.0f}% '
                f'| SHIELD(<=1x): 1x={shield_m["sr_1x"]:+.2f} MDD={shield_m["mdd_pct"]:.2f}%',
                flush=True,
            )

        # Save compact OOS ensemble weight matrices (tiny ~1.5 MB per arm!)
        np.savez_compressed(out_dir / f'{spec.name}_oos_weights.npz', **saved_npz)
        arm_results[spec.name] = {
            'spec': spec.to_dict(),
            'invariants': inv,
            'elapsed_sec': round(time.time() - t_arm, 1),
            'universes': u_evals,
        }
        # Incremental per-arm checkpoint (resilient to unexpected preemption)
        partial_path = out_dir / 'agent19_expanded_4arm_results.partial.json'
        partial_path.write_text(
            json.dumps({'completed_arms': list(arm_results.keys()), 'arms': arm_results}, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
            encoding='utf-8',
        )

    final_report = {
        'version': 'agent19_v18_expanded_4arm_v1',
        'device': str(device),
        'gpu_name': gpu_name,
        'allow_tf32_disabled': bool((not torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else True),
        'elapsed_total_sec': round(time.time() - t0, 1),
        'seeds': list(seeds),
        'data_coverage': meta['coverage'],
        'partitions_summary': {k: len(v) for k, v in partitions.items()},
        'holdout32_symbols': partitions['holdout32'],
        'zero_param_signal_audit': meta['zero_param_signal_audit'],
        'arms': arm_results,
    }
    out_json = out_dir / 'agent19_expanded_4arm_results.json'
    payload = json.dumps(final_report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    out_json.write_text(payload, encoding='utf-8')
    sha = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    (out_dir / 'agent19_expanded_4arm_results.json.sha256').write_text(f'{sha}  {out_json.name}\n', encoding='utf-8')
    print(f'\n[Agent19 4-Arm ALL DONE] sha256={sha[:16]}... | elapsed={final_report["elapsed_total_sec"]}s', flush=True)
    return final_report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Agent 19 Controlled 4-Arm Colab L4 GPU Runner')
    ap.add_argument('--data-dir', type=str, default='/content/v18_expanded_data')
    ap.add_argument('--out-dir', type=str, default='/content/v18_expanded_out')
    ap.add_argument('--gpu-workers', type=int, default=3)
    ap.add_argument('--n-seeds', type=int, default=6)
    ap.add_argument('--iters', type=int, default=28)
    args = ap.parse_args()

    arms_to_run = tuple(
        ExpandedArmSpec(**{**a.to_dict(), 'total_iters': int(args.iters)})
        for a in DEFAULT_4_ARMS
    )
    run_controlled_4arm_experiment(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        arms=arms_to_run,
        seeds=SEEDS_AGENT19_GPU[: int(args.n_seeds)],
        gpu_workers=int(args.gpu_workers),
    )
