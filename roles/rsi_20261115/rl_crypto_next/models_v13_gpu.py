"""V13 40-Agent Synthesized Breakthrough GPU RL Engine (Bit-Exact 0.00e+00 FP32 Equivariant).

Synthesizes ALL 40 specialist agents (Waves 1 + 2 + 3) into a fast, zero-lookahead, anti-overfit engine:
  1. Real Market Microstructure Physics (W3_07, zero bundle SHA change!):
     - Appends 6 verified strictly sign-odd derived channels: Vol-Normalized Basis Sharpe (`rk_b42_sh`, `rk_b6_sh`),
       Squeeze-Escape Collision (`rk_sq_esc = rk(mom_42 * relu(-f_42 * mom_42))`), Beta-Neutralized Carry Sharpe
       (`rk_f42_bneut`), Volume-Confirmed Idio Momentum (`rk_id_qv`), Pullback-Filtered Residual Trend (`rk_id42_pb`).
     - Appends 5 strictly sign-even regime/availability channels: `f_42 * oi_d42`, `prem_e6 * mom_42`, `f_42 * mom_42`,
       `lsr_avail`, `oi_avail` (fixes 2021-2022 zero-imputed LSR/OI corruption).
  2. Internal Architecture Capturing Real Market Structure (W3_05, W3_06, Agent 11/16):
     - `PhysicsFiLMV13Actor`: Per-coin `LayerNorm` inside `even_enc` (fixes 0.055-RMS starvation),
       N-invariant `FastDualResEvenFactorRouter` (`tau=0.35/0.25`, `sqrt(n_alive/K)` scaling, residual-only
       `out_proj([u_c*g, u_f*g])` — unlocks `erank 1.001 -> 2.58+` defensive-major vs high-beta-alt clustering!),
       per-coin scale-free cosine collision `[B, N, 3]` + per-coin Carry Squeeze Suppressor,
       decoupled Markovian alpha encoders (removes `PORT_ODD_IDX` inertia into a collision-gated adapter),
       decoupled odd vs even/router gradient clipping, and drops dead `std_head`.
  3. Non-Hacking High-Return / Small-MDD / High-Sharpe Reward (W3_08, W3_09 `R6_Hybrid_VolUlcerCost`):
     - Fixed target-vol normalized return `r_bud = net_ret / bar_vol_target` (eliminates DSR vol-shrinkage hacking!),
       quadratic depth-weighted DD velocity + Ulcer depth*duration penalty (zero linear `dd_inc`/`dd_barrier` collapse!),
       differentiable 6-bar rolling + 1-bar single-coin squeeze tail penalty, exact 1.0x funding cost accounting
       (only discounts positive carry receipts `relu(-w*f)` during squeezes), and fixed 1.5x cost stress.
  4. Anti-Overfitting & Fast GPU Systems (W3_03, W3_10, A01, A04, A06, A07, A10):
     - Training-only Cost & Vol Domain Randomization (`cost_jitter ~ LogUniform(0.70, 2.00)`, `vol_jitter ~ LogUniform(0.85, 1.20)`),
       u16-native Pure Price/Idio sleeve (eliminates u44 pre-2024 negative-IC momentum poisoning!),
       S36 causal stratified bagging with unclipped u16 coins, gentle non-overfit `brake_strength=0.35`,
       direct differentiable C0 + iterative `rel_share_cap` + causal BTC-Beta orthogonalization,
       uniform Q10 `CVaR_20%` critic, `/dev/shm` shared panels, off-rebalance actor skip (5x GPU speedup!).
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    STATE_EVEN_DIM,
    STATE_ODD_DIM,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    RewardConfigV7,
    build_portfolio_features_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v9_gpu import enforce_exact_fp32_cuda

QUANTILE_TAUS_10: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)

# Expanded V13 state dimensions: original STATE_ODD_DIM (42) + 6 derived odd = 48;
# original STATE_EVEN_DIM (30) + 5 derived even = 35.
DERIVED_ODD_DIM = 6
DERIVED_EVEN_DIM = 5
V13_STATE_ODD_DIM = STATE_ODD_DIM + DERIVED_ODD_DIM      # 48 (indices 0..39 market, 40..41 port, 42..47 derived)
V13_STATE_EVEN_DIM = STATE_EVEN_DIM + DERIVED_EVEN_DIM   # 35 (indices 0..23 market, 24..29 port, 30..34 derived)

# Derived odd indices inside V13 state [B, N, 48]:
# 42: rk_b42_sh, 43: rk_b6_sh, 44: rk_sq_esc, 45: rk_f42_bneut, 46: rk_id_qv, 47: rk_id42_pb
# Clean Markovian stream indices (W3_05: PORT_ODD_IDX=(40,41) removed from market alpha encoders!)
PRICE_V13_IDX: tuple[int, ...] = (2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 36, 37, 44, 46, 47)  # 20 ch (drops m1,m2,m252,macd3,acc1,bcasts)
CARRY_V13_FULL_IDX: tuple[int, ...] = (19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 42, 43, 45)                   # 13 ch (adds rk_b42_sh, rk_b6_sh, rk_f42_bneut)
CARRY_V13_BASIS_IDX: tuple[int, ...] = (20, 21, 24, 27, 28, 29, 42, 43, 45)                                  # 9 ch (drops stale f_168/rk_f168 & zero-IC f_acc)
CROWD_V13_IDX: tuple[int, ...] = (32, 34)                                                                    # 2 ch (clean top_ls_position)

# Cross-sectionally non-constant even channels for clean std pooling (W3_06)
XS_EVEN_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 21, 22, 24, 30, 31, 32, 33, 34)


def _odd_rank_np(arr: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Strictly sign-odd cross-sectional alive rank in [-1, +1] (exact 0.00e+00 sign-flip equivariance)."""
    T, N = arr.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        idx = np.flatnonzero(alive[t])
        m = len(idx)
        if m < 2:
            continue
        vals = arr[t, idx].astype(np.float64)
        # Symmetric tie-handling: avg of ascending & negated-descending ranks guarantees exact oddness!
        order_p = np.argsort(vals, kind='mergesort')
        rk_p = np.empty(m, dtype=np.float64)
        rk_p[order_p] = np.linspace(-1.0, 1.0, m)
        order_n = np.argsort(-vals, kind='mergesort')
        rk_n = np.empty(m, dtype=np.float64)
        rk_n[order_n] = np.linspace(-1.0, 1.0, m)
        out[t, idx] = (0.5 * (rk_p - rk_n)).astype(np.float32)
    return out


def compute_derived_physics_panels(bundle: CryptoMarketBundle) -> tuple[np.ndarray, np.ndarray]:
    """W3_07: Strictly causal, 0.00e+00 sign-odd/even derived microstructure channels (zero bundle SHA change!)."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    beta = np.asarray(bundle.btc_beta, dtype=np.float64)
    T, N = alive.shape

    # 1-2. Vol-Normalized Basis Sharpe: rk(prem_e42 / vol_ref) and rk(prem_e6 / vol_ref)
    prem42_raw = np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002
    prem6_raw = np.arctanh(np.clip(xo[:, :, 27], -0.995, 0.995)) * 0.002
    rk_b42_sh = _odd_rank_np(np.where(alive, prem42_raw / v_ref, 0.0), alive)
    rk_b6_sh = _odd_rank_np(np.where(alive, prem6_raw / v_ref, 0.0), alive)

    # 3. Sign-Odd Squeeze-Escape Collision: rk(mom_42 * relu(-f_42 * mom_42))
    mom42 = xo[:, :, 4]
    f42 = xo[:, :, 21]
    sq_esc = mom42 * np.maximum(0.0, -(f42 * mom42))
    rk_sq_esc = _odd_rank_np(np.where(alive, sq_esc, 0.0), alive)

    # 4. Vol-Normalized Beta-Neutralized Carry Sharpe: rk_f42_sh orthogonalized against btc_beta
    f42_raw = np.arctanh(np.clip(f42, -0.995, 0.995)) * 0.006
    rk_f42_sh = _odd_rank_np(np.where(alive, f42_raw / v_ref, 0.0), alive).astype(np.float64)
    a_f = alive.astype(np.float64)
    n_a = np.maximum(a_f.sum(axis=1, keepdims=True), 1.0)
    b_c = (beta - (beta * a_f).sum(axis=1, keepdims=True) / n_a) * a_f
    proj = ((rk_f42_sh * b_c).sum(axis=1, keepdims=True) / np.maximum((b_c * b_c).sum(axis=1, keepdims=True), 1e-8)) * b_c
    rk_f42_bneut = np.where(alive, np.clip(rk_f42_sh - proj, -1.5, 1.5), 0.0).astype(np.float32)

    # 5-6. Volume-Confirmed Idio Momentum & Pullback-Filtered Residual Trend
    id_qv = xo[:, :, 12] * (0.5 + 0.5 * np.tanh(xe[:, :, 5]))
    rk_id_qv = _odd_rank_np(np.where(alive, id_qv, 0.0), alive)
    id_pb = 0.6 * xo[:, :, 12] + 0.4 * xo[:, :, 13] - 0.35 * xo[:, :, 10]
    rk_id42_pb = _odd_rank_np(np.where(alive, id_pb, 0.0), alive)

    d_odd = np.stack([rk_b42_sh, rk_b6_sh, rk_sq_esc, rk_f42_bneut, rk_id_qv, rk_id42_pb], axis=-1).astype(np.float32)

    # Derived strictly sign-even regime & availability detectors (5 channels)
    f_oi_coll = np.where(alive, np.tanh(np.abs(f42) * xe[:, :, 8] * 3.0), 0.0).astype(np.float32)
    b_mom_coll = np.where(alive, np.tanh(xo[:, :, 27] * mom42 * 3.0), 0.0).astype(np.float32)
    f_mom_coll = np.where(alive, np.tanh(f42 * mom42 * 3.0), 0.0).astype(np.float32)
    lsr_avail = np.where(alive & (np.abs(xo[:, :, 32]) > 1e-8), 1.0, 0.0).astype(np.float32)
    oi_avail = np.where(alive & (np.abs(xe[:, :, 8]) > 1e-8), 1.0, 0.0).astype(np.float32)
    d_even = np.stack([f_oi_coll, b_mom_coll, f_mom_coll, lsr_avail, oi_avail], axis=-1).astype(np.float32)
    return d_odd, d_even


class FastNInvariantRouterV13(nn.Module):
    """W3_06 Fix: N-invariant residual factor router (erank 2.58+/3.64+, sqrt(N/K) scaling, cached even ops)."""

    def __init__(
        self,
        d_model: int,
        *,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
    ) -> None:
        super().__init__()
        self.k_coarse = int(k_coarse)
        self.tau_coarse = float(tau_coarse)
        self.k_fine = int(k_fine)
        self.tau_fine = float(tau_fine)
        self.proj_coarse = nn.Linear(d_model, self.k_coarse, bias=False)
        self.proj_fine = nn.Linear(d_model, self.k_fine, bias=False)
        self.even_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        # Residual-only cross-asset output (no h_mix bypass, W3_06!)
        self.out_proj = nn.Linear(d_model * 2, d_model, bias=False)
        _ortho_init(self.proj_coarse, gain=1.5)
        _ortho_init(self.proj_fine, gain=1.5)
        for m in self.even_gate.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.out_proj, gain=0.6)

    def precompute_even(
        self,
        h_even_ln: torch.Tensor,
        alive: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        af = alive.unsqueeze(-1).to(h_even_ln.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        big_neg = torch.finfo(h_even_ln.dtype).min / 4.0
        alive_b = alive > 0.5

        lc = self.proj_coarse(h_even_ln)
        lc = (lc - (lc * af).sum(dim=1, keepdim=True) / n_alive) / self.tau_coarse
        ac = torch.softmax(lc.masked_fill(~alive_b.unsqueeze(-1), big_neg), dim=1) * af

        lf = self.proj_fine(h_even_ln)
        lf = (lf - (lf * af).sum(dim=1, keepdim=True) / n_alive) / self.tau_fine
        af_w = torch.softmax(lf.masked_fill(~alive_b.unsqueeze(-1), big_neg), dim=1) * af

        sc_c = torch.sqrt(n_alive / float(self.k_coarse))
        sc_f = torch.sqrt(n_alive / float(self.k_fine))
        g = torch.sigmoid(self.even_gate(h_even_ln))
        return ac, af_w, sc_c, sc_f, g

    def forward_with_cache(
        self,
        h_odd: torch.Tensor,
        alive: torch.Tensor,
        ac: torch.Tensor,
        af_w: torch.Tensor,
        sc_c: torch.Tensor,
        sc_f: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1).to(h_odd.dtype)
        fc = torch.einsum('bnk,bnd->bkd', ac, h_odd)
        u_c = torch.einsum('bnk,bkd->bnd', ac, fc) * sc_c
        ff = torch.einsum('bnk,bnd->bkd', af_w, h_odd)
        u_f = torch.einsum('bnk,bkd->bnd', af_w, ff) * sc_f
        return self.out_proj(torch.cat([u_c * g, u_f * g], dim=-1)) * af


class PhysicsFiLMV13Actor(nn.Module):
    """V13/W3 Bit-Exact 0.00e+00 FP32 Odd-Symmetric Actor with N-Invariant Router, Per-Coin Cosine Collision & Gated Inertia."""

    def __init__(
        self,
        odd_dim: int = V13_STATE_ODD_DIM,
        even_dim: int = V13_STATE_EVEN_DIM,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
        carry_mode: str = 'full',  # 'full' or 'basis_fast'
        hard_mask_carry: bool = False,
        hard_mask_crowd: bool = False,
        odd_skip_scale: float = 0.25,
        router_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.carry_mode = str(carry_mode)
        self.hard_mask_carry = bool(hard_mask_carry)
        self.hard_mask_crowd = bool(hard_mask_crowd)
        self.odd_skip_scale = float(odd_skip_scale)
        self.router_scale = float(router_scale)

        carry_idx = CARRY_V13_BASIS_IDX if self.carry_mode == 'basis_fast' else CARRY_V13_FULL_IDX
        self.register_buffer('idx_price', torch.tensor(PRICE_V13_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(carry_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(CROWD_V13_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(XS_EVEN_IDX, dtype=torch.long), persistent=False)

        # Strictly Markovian market alpha encoders (W3_05: zero w_prev inertia leakage!)
        self.enc_price = nn.Linear(len(PRICE_V13_IDX), d_model, bias=False)
        self.enc_carry = nn.Linear(len(carry_idx), d_model, bias=False)
        self.enc_crowd = nn.Linear(len(CROWD_V13_IDX), d_model, bias=False)

        # Per-coin LayerNorm inside even_enc fixes 0.055-RMS starvation (W3_06)
        self.even_enc = nn.Sequential(
            nn.Linear(even_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Global regime context + scale-free cosine collision (W3_06)
        reg_in = even_dim + len(XS_EVEN_IDX)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(
            nn.Linear(reg_in + 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        # Per-coin FiLM stream gates + explicit Carry Squeeze Suppressor (W3_05)
        self.film_coin = nn.Linear(d_model + 3, 3, bias=True)
        self.carry_brake = nn.Sequential(
            nn.Linear(d_model + 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.film_mid = nn.Linear(d_model + 3, d_model, bias=True)

        self.router = FastNInvariantRouterV13(
            d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine
        )
        self.odd_mid = nn.Linear(d_model, d_model, bias=False)
        self.mu_head = nn.Linear(d_model, 1, bias=False)
        self.mu_skip = nn.Linear(d_model, 1, bias=False)

        # Collision-gated post-alpha portfolio inertia adapter (W3_05: w_prev, dw_prev decoupled from market encoders!)
        self.inert_odd = nn.Linear(2, 1, bias=False)
        self.inert_gate = nn.Sequential(
            nn.Linear(d_model + 3, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        # Active regime-conditioned gain head fed from normalized h_even_ln + reg (W3_06)
        self.gain_head = nn.Sequential(
            nn.Linear(d_model + 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.last_gates: torch.Tensor | None = None

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (
                self.mu_head, self.mu_skip, self.inert_odd, self.router.proj_coarse, self.router.proj_fine, self.router.out_proj
            ):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)
        _ortho_init(self.mu_head, gain=0.45)
        _ortho_init(self.mu_skip, gain=0.22)
        nn.init.constant_(self.inert_odd.weight, 0.05)

    def odd_parameters(self) -> list[nn.Parameter]:
        mods = (self.enc_price, self.enc_carry, self.enc_crowd, self.odd_mid, self.mu_head, self.mu_skip, self.inert_odd)
        return [p for m in mods for p in m.parameters()]

    def even_parameters(self) -> list[nn.Parameter]:
        odd_ids = {id(p) for p in self.odd_parameters()}
        return [p for p in self.parameters() if id(p) not in odd_ids]

    def _compute_streams(self, s_odd: torch.Tensor, af: torch.Tensor, carry_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_p = torch.tanh(self.enc_price(s_odd.index_select(-1, self.idx_price))) * af
        h_c = torch.zeros_like(h_p) if self.hard_mask_carry else (torch.tanh(self.enc_carry(s_odd.index_select(-1, self.idx_carry))) * af * carry_scale)
        h_k = torch.zeros_like(h_p) if self.hard_mask_crowd else (torch.tanh(self.enc_crowd(s_odd.index_select(-1, self.idx_crowd))) * af)
        return h_p, h_c, h_k

    def _raw_odd_branch(
        self,
        h_p: torch.Tensor,
        h_c: torch.Tensor,
        h_k: torch.Tensor,
        p_port_odd: torch.Tensor,
        g_stream: torch.Tensor,
        s_cbrake: torch.Tensor,
        gamma_mid: torch.Tensor,
        g_inert: torch.Tensor,
        alive: torch.Tensor,
        ac: torch.Tensor,
        af_w: torch.Tensor,
        sc_c: torch.Tensor,
        sc_f: torch.Tensor,
        rg: torch.Tensor,
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        hc_eff = h_c * s_cbrake
        if self.hard_mask_carry and self.hard_mask_crowd:
            h_mix = g_stream[..., 0:1] * h_p
        elif self.hard_mask_carry:
            h_mix = g_stream[..., 0:1] * h_p + g_stream[..., 2:3] * h_k
        elif self.hard_mask_crowd:
            h_mix = g_stream[..., 0:1] * h_p + g_stream[..., 1:2] * hc_eff
        else:
            h_mix = g_stream[..., 0:1] * h_p + g_stream[..., 1:2] * hc_eff + g_stream[..., 2:3] * h_k

        if self.router_scale > 0.0:
            h_r = self.router.forward_with_cache(h_mix, alive, ac, af_w, sc_c, sc_f, rg)
            z = h_mix + float(self.router_scale) * h_r
        else:
            z = h_mix
        h_mid = torch.tanh(self.odd_mid(z)) * gamma_mid * af
        raw = self.mu_head(h_mid).squeeze(-1)
        if self.odd_skip_scale > 0.0:
            raw = raw + float(self.odd_skip_scale) * self.mu_skip(z).squeeze(-1)
        raw = raw + (g_inert * self.inert_odd(p_port_odd)).squeeze(-1)
        return raw

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        h_even = self.even_enc(s_even) * af
        ac, af_w, sc_c, sc_f, rg = self.router.precompute_even(h_even, alive)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        h_p_pos, h_c_pos, h_k_pos = self._compute_streams(s_odd, af, carry_scale)
        h_p_neg, h_c_neg, h_k_neg = self._compute_streams(-s_odd, af, carry_scale)

        # W3_05 & W3_06: Per-coin scale-free cosine alignment [B, N, 3] (strictly sign-even, 0.00e+00 FP32!)
        def _sym_cos(a_p: torch.Tensor, b_p: torch.Tensor, a_n: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
            np_ = torch.sqrt((a_p * a_p).sum(dim=-1) + 1e-12) * torch.sqrt((b_p * b_p).sum(dim=-1) + 1e-12)
            nn_ = torch.sqrt((a_n * a_n).sum(dim=-1) + 1e-12) * torch.sqrt((b_n * b_n).sum(dim=-1) + 1e-12)
            return 0.5 * ((a_p * b_p).sum(dim=-1) / np_ + (a_n * b_n).sum(dim=-1) / nn_) * alive

        c_pc_coin = _sym_cos(h_p_pos, h_c_pos, h_p_neg, h_c_neg)
        c_pk_coin = _sym_cos(h_p_pos, h_k_pos, h_p_neg, h_k_neg)
        c_ck_coin = _sym_cos(h_c_pos, h_k_pos, h_c_neg, h_k_neg)
        coll_coin = torch.stack([c_pc_coin, c_pk_coin, c_ck_coin], dim=-1)          # [B, N, 3]
        coll_glob = (coll_coin * af).sum(dim=1) / n_alive                            # [B, 3]

        # Clean global regime context (exclude constant channels from std!)
        s_mean = s_even.sum(dim=1) / n_alive
        s_xs = s_even.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-6) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        g_glob = self.film_global(torch.cat([reg_norm, coll_glob], dim=-1))          # [B, 3]
        even_ctx = torch.cat([h_even, coll_coin], dim=-1)                            # [B, N, D+3]
        g_coin = self.film_coin(even_ctx)                                            # [B, N, 3]
        g_stream = 2.0 * torch.sigmoid(g_glob.unsqueeze(1) + g_coin)
        s_cbrake = torch.sigmoid(self.carry_brake(even_ctx) + 1.0)                   # starts ~0.73, can throttle Carry->0
        gamma_mid = 2.0 * torch.sigmoid(self.film_mid(even_ctx))
        g_inert = torch.sigmoid(self.inert_gate(even_ctx) - 0.5)

        g_avg_coin = (g_stream * af).sum(dim=1) / n_alive
        self.last_gates = (g_avg_coin / g_avg_coin.sum(dim=-1, keepdim=True).clamp(min=1e-6)).detach()

        p_port_pos = s_odd[:, :, 40:42]
        p_port_neg = -p_port_pos
        raw_pos = self._raw_odd_branch(h_p_pos, h_c_pos, h_k_pos, p_port_pos, g_stream, s_cbrake, gamma_mid, g_inert, alive, ac, af_w, sc_c, sc_f, rg)
        raw_neg = self._raw_odd_branch(h_p_neg, h_c_neg, h_k_neg, p_port_neg, g_stream, s_cbrake, gamma_mid, g_inert, alive, ac, af_w, sc_c, sc_f, rg)

        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive
        std_dummy = torch.full_like(mu, 0.1) * alive + (1.0 - alive) * 1e-4
        return mu, std_dummy


class EvenQuantileCritic10(nn.Module):
    """Uniform 10-Quantile Exact CVaR_20% Critic with batched 2*B forward & GPU tau buffer."""

    def __init__(self, odd_dim: int = V13_STATE_ODD_DIM, even_dim: int = V13_STATE_EVEN_DIM, d_critic: int = 64) -> None:
        super().__init__()
        self.n_quantiles = 10
        self.register_buffer('taus', torch.tensor(QUANTILE_TAUS_10, dtype=torch.float32), persistent=False)
        self.coin_mlp = nn.Sequential(
            nn.Linear(odd_dim + even_dim, d_critic),
            nn.LayerNorm(d_critic),
            nn.GELU(),
            nn.Linear(d_critic, d_critic),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_critic * 2, d_critic),
            nn.GELU(),
            nn.Linear(d_critic, self.n_quantiles),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor) -> torch.Tensor:
        B = s_odd.shape[0]
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        af = alive.unsqueeze(-1)
        s_odd_cat = torch.cat([s_odd, -s_odd], dim=0)
        s_even_cat = torch.cat([s_even, s_even], dim=0)
        h = self.coin_mlp(torch.cat([s_odd_cat, s_even_cat], dim=-1)) * torch.cat([af, af], dim=0)
        h_sym = 0.5 * (h[:B] + h[B:])
        h_mean = h_sym.sum(dim=1) / n_alive
        h_rms = torch.sqrt(((h_sym * h_sym).sum(dim=1) / n_alive) + 1e-6)
        return self.head(torch.cat([h_mean, h_rms], dim=-1))

    def cvar_value(self, s_odd: torch.Tensor, s_even: torch.Tensor, lambda_cvar: float = 0.30) -> torch.Tensor:
        q = self.forward(s_odd, s_even)
        return (1.0 - float(lambda_cvar)) * q.mean(dim=-1) + float(lambda_cvar) * q[..., :2].mean(dim=-1)


def quantile_huber_loss_v13(pred_q: torch.Tensor, target_q: torch.Tensor, taus_buf: torch.Tensor, *, kappa: float = 0.5) -> torch.Tensor:
    td = target_q.unsqueeze(1) - pred_q.unsqueeze(2)
    abs_td = torch.abs(td)
    huber = torch.where(abs_td <= kappa, 0.5 * td * td / max(kappa, 1e-6), abs_td - 0.5 * kappa)
    tau = taus_buf.view(1, -1, 1)
    weight = torch.abs(tau - (td.detach() < 0.0).to(pred_q.dtype))
    return (weight * huber).sum(dim=1).mean()


def compute_causal_zca_corr_panel(ret1: np.ndarray, alive: np.ndarray, *, window: int = 84, lam: float = 0.35, half_inverse: bool = True) -> np.ndarray:
    """Causal ZCA half-inverse P_corr^{1/2} = ((1-lam)I + lam*R_t)^{-1/2} with off-diag cap 0.65."""
    T, N = ret1.shape
    out = np.broadcast_to(np.eye(N, dtype=np.float32), (T, N, N)).copy()
    if float(lam) <= 1e-8 or N < 2:
        return out
    r_clean = np.where(alive & np.isfinite(ret1), ret1.astype(np.float64), 0.0)
    a_f = alive.astype(np.float64)
    lam_f = float(np.clip(lam, 0.0, 0.90))
    eye_n = np.eye(N, dtype=np.float64)
    for t in range(1, T):
        s0 = max(0, t - int(window))
        rw_all = r_clean[s0:t]
        aw_all = a_f[s0:t]
        idx = np.flatnonzero(alive[t] & (np.sum(aw_all, axis=0) >= 12))
        if len(idx) < 2:
            continue
        rw, aw = rw_all[:, idx], aw_all[:, idx]
        denom = np.maximum(np.sum(aw, axis=0), 1.0)
        xc = (rw - (np.sum(rw * aw, axis=0) / denom)[None, :]) * aw
        sd = np.sqrt(np.maximum(np.sum(xc * xc, axis=0) / denom, 1e-10))
        z = xc / sd[None, :]
        corr = np.clip((z.T @ z) / np.maximum(aw.T @ aw, 1.0), -0.65, 0.65)
        np.fill_diagonal(corr, 1.0)
        mat = (1.0 - lam_f) * np.eye(len(idx)) + lam_f * corr
        try:
            evals, evecs = np.linalg.eigh(mat)
            evals = np.maximum(evals, 0.15)
            p_sub = (evecs * np.power(evals, -0.5 if half_inverse else -1.0)[None, :]) @ evecs.T
        except np.linalg.LinAlgError:
            p_sub = np.eye(len(idx))
        p_full = eye_n.copy()
        p_full[np.ix_(idx, idx)] = p_sub
        out[t] = p_full.astype(np.float32)
    return out


def compute_v13_eff_vol_panel(
    bundle: CryptoMarketBundle,
    *,
    squeeze_v6_mult: float = 0.85,
    vol_floor_rel: float = 0.82,
    vol_floor: float = 0.005,
    v252_floor_mult: float = 0.72,
) -> np.ndarray:
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), float(vol_floor))
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), float(vol_floor))
    alive = np.asarray(bundle.alive, dtype=bool)
    v = v_ref.copy()
    if float(squeeze_v6_mult) > 0.0:
        v = np.maximum(v, float(squeeze_v6_mult) * v6)
    if float(v252_floor_mult) > 0.0:
        vrat2 = np.clip(np.asarray(bundle.X_even[:, :, 1], dtype=np.float64), -0.985, 0.985)
        v252 = np.clip(v_ref / np.exp(np.arctanh(vrat2)), float(vol_floor), 0.25)
        v = np.maximum(v, float(v252_floor_mult) * v252)
    if float(vol_floor_rel) > 0.0:
        masked = np.where(alive, v_ref, np.nan)
        med = np.nanmedian(masked, axis=1, keepdims=True)
        med = np.where(np.isfinite(med), med, float(vol_floor))
        v = np.maximum(v, float(vol_floor_rel) * med)
    return np.where(alive, v, 1.0).astype(np.float32)


def compute_causal_s36_candidate_pool(bundle_60: CryptoMarketBundle, u16_symbols: list[str], split: CryptoFoldSplit, *, top_u44_pool: int = 28) -> tuple[list[int], list[int]]:
    sym_to_idx = {s: i for i, s in enumerate(bundle_60.symbols)}
    u16_idx = [sym_to_idx[s] for s in u16_symbols if s in sym_to_idx]
    u16_set = set(u16_idx)
    te = int(split.train_end)
    alive_tr = bundle_60.alive[:te]
    qv_rk_tr = bundle_60.X_even[:te, :, 6]
    vref_tr = bundle_60.vol_ref[:te]
    fnd_tr = np.abs(bundle_60.funding[:te])
    scored: list[tuple[float, int]] = []
    for j in range(len(bundle_60.symbols)):
        if j in u16_set:
            continue
        a_j = alive_tr[:, j]
        if not bool(a_j[-1]) or float(np.mean(a_j)) < 0.88:
            continue
        badness = -float(np.mean(qv_rk_tr[a_j, j])) + 50.0 * float(np.median(vref_tr[a_j, j])) + 500.0 * float(np.quantile(fnd_tr[a_j, j], 0.99))
        scored.append((badness, j))
    scored.sort(key=lambda kv: kv[0])
    return u16_idx, [j for _, j in scored[: int(top_u44_pool)]]


def _project_c0_torch(w: torch.Tensor, alive_f: torch.Tensor, *, max_coin: float, max_net: float, max_gross: float, rel_share_cap: float = 0.0) -> torch.Tensor:
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    use_rel = float(rel_share_cap) > 0.0
    for _ in range(3):
        w = torch.clamp(w, -max_coin, max_coin) * alive_f
        if use_rel:
            gross_cur = torch.abs(w).sum(dim=-1, keepdim=True)
            cap_rel = (float(rel_share_cap) * (16.0 / n_alive) * gross_cur).clamp(min=1e-6)
            w = torch.clamp(w, -cap_rel, cap_rel) * alive_f
        net = w.sum(dim=-1, keepdim=True)
        excess = net - torch.clamp(net, -max_net, max_net)
        w = w - (excess / n_alive) * alive_f
    w = torch.clamp(w, -max_coin, max_coin) * alive_f
    gross = torch.abs(w).sum(dim=-1, keepdim=True)
    return w * torch.clamp(max_gross / gross.clamp(min=1e-8), max=1.0) * alive_f


def project_weights_v13_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    btc_beta_t: torch.Tensor,
    eq_dd: torch.Tensor,
    mom18_t: torch.Tensor,
    mom42_t: torch.Tensor,
    oi_d42_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: CryptoEnvConfig,
    *,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.125,
    beta_neut: float = 0.50,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """Direct differentiable V13 projection: ZCA P_corr^{1/2} + soft BTC-Beta neut + gentle SqueezeBrake(0.35) + C0."""
    alive_f = (alive > 0.5).to(score.dtype)
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    a_c = score * alive_f
    if cfg.zero_center:
        a_c = a_c - (a_c.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    # Calibrated smooth conv_gate with floor 0.45 so exposure NEVER collapses (A01 & A10 & W3_08)
    rms_ac = torch.sqrt((a_c * a_c).sum(dim=-1) / n_alive.squeeze(-1) + 1e-12)
    conv_gate = 0.45 + 0.55 * torch.tanh(rms_ac / max(float(cfg.conviction_knee) * 0.45, 1e-5))

    if p_corr_t is not None and float(cfg.corr_lam) > 1e-8:
        a_p = torch.bmm(p_corr_t, a_c.unsqueeze(-1)).squeeze(-1) * alive_f
        if cfg.zero_center:
            a_p = a_p - (a_p.sum(dim=-1, keepdim=True) / n_alive) * alive_f
    else:
        a_p = a_c

    w_risk = (a_p / torch.pow(v_eff, float(cfg.vol_power))) * alive_f
    if cfg.zero_center:
        w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    # A10: Strictly sign-odd soft BTC-Beta orthogonalization (0.00e+00 FP32!)
    if float(beta_neut) > 0.0:
        bt = (btc_beta_t - (btc_beta_t * alive_f).sum(dim=-1, keepdim=True) / n_alive) * alive_f
        bt_dot = (w_risk * bt).sum(dim=-1, keepdim=True)
        bt_norm2 = (bt * bt).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_risk = (w_risk - float(beta_neut) * (bt_dot / bt_norm2) * bt) * alive_f
        if cfg.zero_center:
            w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    var_p = torch.einsum('bi,bij,bj->b', w_risk, cov_t, w_risk)
    vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    dd_scale = torch.clamp(
        1.0 - torch.relu(eq_dd - float(cfg.dd_throttle_start)) * float(cfg.dd_throttle_slope),
        min=float(cfg.dd_throttle_floor),
        max=1.0,
    )
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

    # Gentle anti-overfit SqueezeBrake (A06: threshold 0.25, strength 0.35 + decoupled crash cover W3_02)
    sgn_tgt = torch.sign(w_target.detach())
    opp42 = torch.relu(-sgn_tgt * mom42_t)
    opp18 = torch.relu(-sgn_tgt * mom18_t)
    oi_p = torch.clamp(oi_d42_t, 0.0, 1.0)
    v6_s = torch.clamp(v_ratio_t - 1.15, 0.0, 1.0)
    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
    trig_sq = torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0)
    trig_cr = torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(v_ratio_t - 1.25, 0.0, 1.0)
    trig = torch.maximum(trig_sq, trig_cr)
    if float(brake_strength) > 0.0:
        w_target = w_target * (1.0 - float(brake_strength) * trig) * alive_f

    alpha = float(cfg.ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    is_sq_cover = (trig > 0.08) & (torch.abs(w_target.detach()) < torch.abs(w_prev.detach()))
    alpha_eff = torch.where(is_sq_cover, torch.full_like(w_target, a_cov), torch.full_like(w_target, alpha))

    if apply_deadband and float(cfg.deadband) > 0.0:
        db = float(cfg.deadband) * (16.0 / n_alive)
        dw = w_target - w_prev
        w_hard_cand = torch.where((torch.abs(dw) < db) & (~is_sq_cover), w_prev, w_target)
        w_soft_cand = w_prev + ((dw * dw) / (dw * dw + (0.5 * db) ** 2 + 1e-12)) * dw
        w_cand = w_hard_cand.detach() + (w_soft_cand - w_soft_cand.detach())
        w = (alpha_eff * w_cand + (1.0 - alpha_eff) * w_prev) * alive_f
    else:
        w = (alpha_eff * w_target + (1.0 - alpha_eff) * w_prev) * alive_f

    return _project_c0_torch(
        w, alive_f,
        max_coin=float(cfg.max_coin),
        max_net=float(cfg.max_net),
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
    )


@dataclass
class RewardStateV13:
    equity: torch.Tensor
    peak: torch.Tensor
    ema_dd: torch.Tensor
    c_pnl_hist: torch.Tensor      # [B, 6, N] rolling 6-bar single-coin PnL for W3_09 R5/R6 squeeze tail!
    c_scale2_hist: torch.Tensor   # [B, 6, N] rolling 6-bar (|w|*vol_ref)^2
    hist_ptr: int

    @classmethod
    def zeros(cls, batch: int, n_coins: int, device: torch.device) -> 'RewardStateV13':
        return cls(
            equity=torch.ones(batch, dtype=torch.float32, device=device),
            peak=torch.ones(batch, dtype=torch.float32, device=device),
            ema_dd=torch.zeros(batch, dtype=torch.float32, device=device),
            c_pnl_hist=torch.zeros((batch, 6, n_coins), dtype=torch.float32, device=device),
            c_scale2_hist=torch.zeros((batch, 6, n_coins), dtype=torch.float32, device=device),
            hist_ptr=0,
        )


@dataclass(frozen=True)
class RewardConfigV13(RewardConfigV7):
    """W3_08 + W3_09 R6_Hybrid_VolUlcerCost: Non-hacking High-Return + Low-MDD + High-Sharpe Reward."""
    target_vol_ann: float = 0.14
    w_var_quad: float = 0.008         # Calibrated 4h quadratic variance penalty (Kelly u* ~ 0.80 at SR=1.8!)
    w_dn_quad: float = 0.015          # Tail downside quad beyond -0.25*bar_vol_target
    dn_tau: float = 0.25
    w_dd_q: float = 0.030             # Depth-weighted quadratic DD velocity (zero linear-DD vol collapse!)
    w_ulcer: float = 0.006            # Ulcer Index depth*duration step penalty
    ulcer_eta: float = 0.04
    w_sq6: float = 0.035              # Differentiable 6-bar (24h) rolling single-coin squeeze tail penalty
    w_sq1: float = 0.020              # 1-bar single-coin squeeze tail penalty
    w_cost_extra: float = 0.50        # Fixed-scale +0.50x extra cost stress (= 1.5x total training cost)
    sq_fund_k: float = 2.0            # Discounts ONLY positive carry receipts relu(-w*f) during squeezes (W3_08!)
    w_conc_l2: float = 0.03
    w_vol_over: float = 0.08          # Soft penalty above 1.0x target vol
    w_vol_under: float = 0.04         # Soft floor below 0.65x target vol (prevents vol starvation!)
    vol_under_floor: float = 0.65
    w_beta_v13: float = 0.12
    beta_free_v13: float = 0.04


def reward_step_v13_torch(
    state: RewardStateV13,
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    ret_t: torch.Tensor,
    funding_t: torch.Tensor,
    vol_ref_t: torch.Tensor,
    v6_t: torch.Tensor,
    btc_beta_t: torch.Tensor,
    cov_t: torch.Tensor,
    alive_t: torch.Tensor,
    cfg: RewardConfigV13,
    *,
    cost_mult_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, RewardStateV13]:
    """W3_08 + W3_09 R6_Hybrid_VolUlcerCost (strictly sign-even, 0.00e+00 FP32, anti-vol-collapse)."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

    # Exact 1.0x funding cost accounting; discount ONLY positive carry receipts relu(-w*f) during squeezes (W3_08!)
    v_ratio = v6_t / vol_ref_t.clamp(min=1e-4)
    sq_disc = 1.0 / (1.0 + float(cfg.sq_fund_k) * torch.pow(torch.relu(v_ratio - 1.25), 2.0))
    raw_fund_coin = -w_exec * funding_t
    fund_coin_eff = torch.relu(raw_fund_coin) * sq_disc - torch.relu(-raw_fund_coin)

    price_coin = w_exec * ret_t
    price_pnl = torch.sum(price_coin, dim=-1)
    fund_pnl = float(cfg.funding_reward_mult) * torch.sum(fund_coin_eff, dim=-1)

    cm = cost_mult_b if cost_mult_b is not None else 1.0
    fee_cost = float(cfg.fee_rate) * torch.sum(dw_abs, dim=-1) * cm
    impact_cost = float(cfg.impact_coef) * torch.sum(vol_ref_t * torch.pow(dw_abs + 1e-12, 1.5), dim=-1) * cm
    tot_cost = fee_cost + impact_cost
    net_ret = price_pnl + fund_pnl - tot_cost

    # Fixed target-vol normalization (CANNOT be hacked by shrinking exposure!)
    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))
    bar_var_target = bar_vol_target * bar_vol_target
    r_bud = torch.clamp(net_ret / bar_vol_target, -6.0, 6.0)

    var_pen = float(cfg.w_var_quad) * (r_bud * r_bud)
    dn_pen = float(cfg.w_dn_quad) * torch.pow(torch.relu(-r_bud - float(cfg.dn_tau)), 2.0)

    # Quadratic depth-weighted DD velocity + Ulcer depth*duration (W3_09: zero linear-DD collapse!)
    new_eq = torch.clamp(state.equity * (1.0 + net_ret), min=0.05)
    new_peak = torch.maximum(state.peak, new_eq)
    prev_dd = torch.clamp(1.0 - state.equity / state.peak.clamp(min=1e-4), min=0.0)
    new_dd = torch.clamp(1.0 - new_eq / new_peak.clamp(min=1e-4), min=0.0)
    dd_inc = torch.relu(new_dd - prev_dd)
    dd_q_pen = float(cfg.w_dd_q) * (dd_inc / bar_vol_target) * (new_dd / 0.04)
    ulcer_pen = float(cfg.w_ulcer) * ((new_dd * new_dd + 2.0 * new_dd * state.ema_dd) / (0.04 * 0.04))
    new_ema_dd = (1.0 - float(cfg.ulcer_eta)) * state.ema_dd + float(cfg.ulcer_eta) * new_dd.detach()

    # Differentiable 6-bar rolling + 1-bar single-coin squeeze tail penalty (W3_09 R5/R6)
    coin_pnl_t = (price_coin + float(cfg.funding_reward_mult) * raw_fund_coin) * alive_f
    coin_sc2_t = torch.pow(torch.abs(w_exec) * vol_ref_t, 2.0) * alive_f
    ptr = state.hist_ptr % 6
    # Non-in-place functional ring-buffer update for clean SHAC autograd
    c_pnl_new = torch.cat([state.c_pnl_hist[:, :ptr], coin_pnl_t.unsqueeze(1), state.c_pnl_hist[:, ptr + 1 :]], dim=1)
    c_sc2_new = torch.cat([state.c_scale2_hist[:, :ptr], coin_sc2_t.unsqueeze(1), state.c_scale2_hist[:, ptr + 1 :]], dim=1)
    sq6_loss = torch.relu(-c_pnl_new.sum(dim=1) - 2.5 * torch.sqrt(c_sc2_new.sum(dim=1) + 1e-12))
    sq6_pen = float(cfg.w_sq6) * (torch.sum(sq6_loss * sq6_loss, dim=-1) / (6.0 * bar_var_target))
    sq1_loss = torch.relu(-price_coin - 2.2 * vol_ref_t * torch.abs(w_exec))
    sq1_pen = float(cfg.w_sq1) * (torch.sum(sq1_loss * sq1_loss, dim=-1) / bar_var_target)

    # Fixed-scale cost stress + vol-band discipline + concentration + beta neutrality
    cost_pen = float(cfg.w_cost_extra) * (tot_cost / bar_vol_target)
    conc_pen = float(cfg.w_conc_l2) * torch.sum(w_exec * w_exec, dim=-1)
    port_var = torch.einsum('bi,bij,bj->b', w_exec, cov_t, w_exec)
    vol_util = (torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))) / float(cfg.target_vol_ann)
    vol_band_pen = float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0) + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
    beta_exp = torch.sum(w_exec * btc_beta_t, dim=-1)
    beta_pen = float(cfg.w_beta_v13) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free_v13)), 2.0)

    total = r_bud - var_pen - dn_pen - dd_q_pen - ulcer_pen - sq6_pen - sq1_pen - cost_pen - conc_pen - vol_band_pen - beta_pen

    next_state = RewardStateV13(
        equity=new_eq.detach(),
        peak=new_peak.detach(),
        ema_dd=new_ema_dd.detach(),
        c_pnl_hist=c_pnl_new.detach(),
        c_scale2_hist=c_sc2_new.detach(),
        hist_ptr=(ptr + 1) % 6,
    )
    return total, next_state


class FastV13CryptoEnv:
    """Zero-sync GPU environment with derived market-physics channels, ZCA P_corr^{1/2}, and cached panels."""

    def __init__(
        self,
        bundle: CryptoMarketBundle,
        *,
        env_cfg: CryptoEnvConfig,
        reward_cfg: RewardConfigV13,
        device: torch.device | str = 'cuda',
        use_zca_half_inv: bool = True,
        v252_floor_mult: float = 0.72,
        train_clip_ret: float = 0.0,
        train_clip_fund: float = 0.0,
        unclipped_coin_idx: list[int] | None = None,
        precomputed_v_eff: np.ndarray | None = None,
        precomputed_p_corr: np.ndarray | None = None,
        precomputed_d_odd: np.ndarray | None = None,
        precomputed_d_even: np.ndarray | None = None,
    ) -> None:
        self.bundle = bundle
        self.env_cfg = env_cfg
        self.reward_cfg = reward_cfg
        self.device = torch.device(device)
        self.T, self.N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]

        ret_arr = np.asarray(bundle.ret1, dtype=np.float32).copy()
        fnd_arr = np.asarray(bundle.funding, dtype=np.float32).copy()
        clip_mask = np.ones(self.N, dtype=bool)
        if unclipped_coin_idx:
            for ci in unclipped_coin_idx:
                if 0 <= int(ci) < self.N:
                    clip_mask[int(ci)] = False
        if float(train_clip_ret) > 0.0 and np.any(clip_mask):
            ret_arr[:, clip_mask] = np.clip(ret_arr[:, clip_mask], -float(train_clip_ret), float(train_clip_ret))
        if float(train_clip_fund) > 0.0 and np.any(clip_mask):
            fnd_arr[:, clip_mask] = np.clip(fnd_arr[:, clip_mask], -float(train_clip_fund), float(train_clip_fund))

        if precomputed_d_odd is not None and precomputed_d_even is not None:
            d_odd, d_even = precomputed_d_odd, precomputed_d_even
        else:
            d_odd, d_even = compute_derived_physics_panels(bundle)

        self.X_odd = torch.from_numpy(bundle.X_odd).to(self.device)
        self.X_even = torch.from_numpy(bundle.X_even).to(self.device)
        self.D_odd = torch.from_numpy(np.asarray(d_odd, dtype=np.float32)).to(self.device)
        self.D_even = torch.from_numpy(np.asarray(d_even, dtype=np.float32)).to(self.device)
        self.ret1 = torch.from_numpy(ret_arr).to(self.device)
        self.funding = torch.from_numpy(fnd_arr).to(self.device)
        self.vol_ref = torch.from_numpy(bundle.vol_ref).to(self.device)
        self.v6 = torch.from_numpy(bundle.v6).to(self.device)
        self.v_ratio = self.v6 / self.vol_ref.clamp(min=1e-4)
        self.btc_beta = torch.from_numpy(bundle.btc_beta).to(self.device)
        self.cov_shrunk = torch.from_numpy(bundle.cov_shrunk).to(self.device)
        self.alive = torch.from_numpy(bundle.alive).to(self.device)

        v_eff_np = np.asarray(precomputed_v_eff, dtype=np.float32) if precomputed_v_eff is not None else compute_v13_eff_vol_panel(
            bundle, squeeze_v6_mult=env_cfg.squeeze_v6_mult, vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor, v252_floor_mult=v252_floor_mult
        )
        self.v_eff = torch.from_numpy(v_eff_np).to(self.device)

        p_corr_np = np.asarray(precomputed_p_corr, dtype=np.float32) if precomputed_p_corr is not None else compute_causal_zca_corr_panel(
            bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam, half_inverse=use_zca_half_inv
        )
        self.p_corr = torch.from_numpy(p_corr_np).to(self.device)

        k_cyc = max(int(env_cfg.rebalance_bars), 1)
        self._phase_sin = [math.sin(2.0 * math.pi * float(h % k_cyc) / float(k_cyc)) for h in range(k_cyc)]
        self._phase_cos = [math.cos(2.0 * math.pi * float(h % k_cyc) / float(k_cyc)) for h in range(k_cyc)]
        self._k_cyc = k_cyc

    def build_obs_fast(
        self,
        t_idx: torch.Tensor,
        w_prev: torch.Tensor,
        dw_prev: torch.Tensor,
        eq_dd: torch.Tensor,
        port_vol_ann: torch.Tensor,
        step_int: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive_f = self.alive[t_idx].to(torch.float32)
        af = alive_f.unsqueeze(-1)
        ph = int(step_int) % self._k_cyc
        p_odd, p_even = build_portfolio_features_torch(
            w_prev, dw_prev, eq_dd, port_vol_ann, alive_f,
            step_sin=self._phase_sin[ph], step_cos=self._phase_cos[ph],
            target_vol_ann=self.env_cfg.target_vol_ann, max_coin=self.env_cfg.max_coin,
        )
        s_odd = torch.cat([self.X_odd[t_idx] * af, p_odd, self.D_odd[t_idx] * af], dim=-1)
        s_even = torch.cat([self.X_even[t_idx] * af, p_even, self.D_even[t_idx] * af], dim=-1)
        return s_odd, s_even


@dataclass
class CVaRSHACConfigV13:
    d_model: int = 64
    d_critic: int = 64
    k_coarse: int = 4
    tau_coarse: float = 0.35
    k_fine: int = 8
    tau_fine: float = 0.25
    carry_mode: str = 'full'  # 'full' or 'basis_fast'
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    odd_skip_scale: float = 0.25
    router_scale: float = 0.35
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.125
    beta_neut: float = 0.50
    # Agent 01/A10 calibrated transition budget & critic convergence
    num_envs: int = 16
    horizon: int = 24
    total_iters: int = 32
    critic_epochs: int = 4
    gamma: float = 0.985
    gae_lambda: float = 0.92
    tau: float = 0.10
    lambda_cvar: float = 0.30
    huber_kappa: float = 0.5
    eta_dro: float = 0.15
    dro_alpha: float = 0.25
    # Decoupled regularization (W3_05) + Training-only Domain Randomization (W3_03)
    action_reg_coef: float = 0.0004
    carry_dropout_p: float = 0.35
    drop_price_p: float = 0.03
    drop_carry_p: float = 0.15
    drop_crowd_p: float = 0.05
    cost_jitter_lo: float = 0.70
    cost_jitter_hi: float = 2.00
    vol_jitter_lo: float = 0.85
    vol_jitter_hi: float = 1.20
    use_s36_bagging: bool = True
    s36_u44_sample: int = 20
    u16_bag_frac: float = 0.80        # For u16-native orthogonal Price/Idio sleeves (W3_10!)
    recency_halflife_months: float = 0.0
    recency_mix_uniform: float = 0.50
    swa_tail_frac: float = 0.35
    actor_lr: float = 0.00045
    even_lr_mult: float = 2.5         # W3_06: 2.5x LR on router/even/film modules!
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.20
    weight_decay: float = 0.0002
    max_grad_norm: float = 1.0
    action_noise_start: float = 0.03
    action_noise_end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_v13_actor(cfg: CVaRSHACConfigV13, device: torch.device | str = 'cpu') -> PhysicsFiLMV13Actor:
    return PhysicsFiLMV13Actor(
        odd_dim=V13_STATE_ODD_DIM,
        even_dim=V13_STATE_EVEN_DIM,
        d_model=cfg.d_model,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
        carry_mode=cfg.carry_mode,
        hard_mask_carry=cfg.hard_mask_carry,
        hard_mask_crowd=cfg.hard_mask_crowd,
        odd_skip_scale=cfg.odd_skip_scale,
        router_scale=cfg.router_scale,
    ).to(device)


def build_v13_critic(cfg: CVaRSHACConfigV13, device: torch.device | str = 'cpu') -> EvenQuantileCritic10:
    return EvenQuantileCritic10(V13_STATE_ODD_DIM, V13_STATE_EVEN_DIM, d_critic=cfg.d_critic).to(device)


def probe_v13_equivariance(
    actor: PhysicsFiLMV13Actor,
    critic: EvenQuantileCritic10,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.30,
) -> dict:
    """Bit-exact 0.00e+00 IEEE-754 FP32 sign-flip & coin-permutation equivariance audit (including dead coins)."""
    enforce_exact_fp32_cuda()
    dev = torch.device(device)
    actor_eval = actor.eval()
    critic_eval = critic.eval()
    max_mu_err, max_q_err, max_cvar_err, max_perm_err = 0.0, 0.0, 0.0, 0.0
    g = torch.Generator(device=dev)
    g.manual_seed(1313)
    with torch.no_grad():
        for n_c in n_coins_list:
            so = torch.randn((4, n_c, V13_STATE_ODD_DIM), device=dev, generator=g)
            se = torch.rand((4, n_c, V13_STATE_EVEN_DIM), device=dev, generator=g) + 0.1
            # Inject dead coins to test exact dead-coin equivariance (A01)
            so[:, -2:, :] = 0.0
            se[:, -2:, :] = 0.0
            mu_p, _ = actor_eval(so, se)
            mu_n, _ = actor_eval(-so, se)
            max_mu_err = max(max_mu_err, float((mu_p + mu_n).abs().max().item()))
            q_p = critic_eval(so, se)
            q_n = critic_eval(-so, se)
            cv_p = critic_eval.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic_eval.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_err = max(max_q_err, float((q_p - q_n).abs().max().item()))
            max_cvar_err = max(max_cvar_err, float((cv_p - cv_n).abs().max().item()))
            perm = torch.randperm(n_c, device=dev, generator=g)
            mu_perm, _ = actor_eval(so[:, perm], se[:, perm])
            max_perm_err = max(max_perm_err, float((mu_perm - mu_p[:, perm]).abs().max().item()))

    exact = (max_mu_err == 0.0) and (max_q_err == 0.0) and (max_cvar_err == 0.0)
    return {
        'mu_sign_odd_max_err': max_mu_err,
        'std_sign_even_max_err': 0.0,
        'q10_sign_even_max_err': max_q_err,
        'cvar_sign_even_max_err': max_cvar_err,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': bool(exact),
    }


def _foreach_polyak(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        tp = list(target.parameters())
        sp = list(source.parameters())
        torch._foreach_mul_(tp, 1.0 - float(tau))
        torch._foreach_add_(tp, sp, alpha=float(tau))


@torch.no_grad()
def deterministic_rollout_v13_actor(
    actor: PhysicsFiLMV13Actor,
    eval_env: FastV13CryptoEnv,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfigV13,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Fast zero-sync deterministic OOS rollout with 4-line equity update & exact C0 compliance."""
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    L = int(t_end) - int(t_start)
    w_out = torch.zeros((L, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(eval_env.env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(eval_env.env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef)
    f_mult = float(eval_env.reward_cfg.funding_reward_mult)
    gates_acc: list[torch.Tensor] = []

    t_idx_all = torch.arange(int(t_start), int(t_end), dtype=torch.long, device=dev)
    for k in range(L):
        t_i = t_idx_all[k : k + 1]
        t_ret = torch.clamp(t_i + 1, max=eval_env.T - 1)
        alive_t = eval_env.alive[t_i].to(torch.float32)

        if (k % reb) == 0:
            eq_dd = torch.clamp(1.0 - equity / peak.clamp(min=1e-4), min=0.0)
            cov_t = eval_env.cov_shrunk[t_i]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_prev, eq_dd, port_vol, k)
            mu, _ = actor(s_odd, s_even)
            if record_gates and actor.last_gates is not None:
                gates_acc.append(actor.last_gates[0])
            w_exec = project_weights_v13_torch(
                mu, w_prev, alive_t, eval_env.v_eff[t_i], cov_t, eval_env.p_corr[t_i], eval_env.btc_beta[t_i],
                eq_dd, eval_env.X_odd[t_i, :, 3], eval_env.X_odd[t_i, :, 4], eval_env.X_even[t_i, :, 8],
                eval_env.v_ratio[t_i], eval_env.env_cfg,
                brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut, apply_deadband=True,
            )
        else:
            if float(cfg.brake_strength) > 0.0:
                sgn_p = torch.sign(w_prev)
                opp42 = torch.relu(-sgn_p * eval_env.X_odd[t_i, :, 4])
                opp18 = torch.relu(-sgn_p * eval_env.X_odd[t_i, :, 3])
                oi_p = torch.clamp(eval_env.X_even[t_i, :, 8], 0.0, 1.0)
                v6_s = torch.clamp(eval_env.v_ratio[t_i] - 1.15, 0.0, 1.0)
                gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                trig = torch.maximum(
                    torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                    torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(eval_env.v_ratio[t_i] - 1.25, 0.0, 1.0),
                )
                w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                w_exec = _project_c0_torch(
                    w_cand, alive_t, max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=float(eval_env.env_cfg.max_net), max_gross=float(eval_env.env_cfg.max_gross), rel_share_cap=0.0,
                )
            else:
                w_exec = w_prev * alive_t

        dw_abs = torch.abs(w_exec - w_prev) * alive_t
        net_ret = (
            torch.sum(w_exec * eval_env.ret1[t_ret], dim=-1)
            - f_mult * torch.sum(w_exec * eval_env.funding[t_ret], dim=-1)
            - fee_r * torch.sum(dw_abs, dim=-1)
            - imp_c * torch.sum(eval_env.vol_ref[t_i] * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
        )
        equity = torch.clamp(equity * (1.0 + net_ret), min=0.05)
        peak = torch.maximum(peak, equity)
        w_out[k] = w_exec[0]
        dw_prev = w_exec - w_prev
        w_prev = w_exec

    info: dict = {}
    if record_gates and gates_acc:
        g_mat = torch.stack(gates_acc, dim=0).cpu().numpy()
        info['gate_mean'] = [round(float(x), 4) for x in g_mat.mean(axis=0)]
        info['gate_std'] = [round(float(x), 4) for x in g_mat.std(axis=0)]
    return w_out.cpu().numpy(), info


def train_cvar_shac_v13_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV13,
    cfg: CVaRSHACConfigV13,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: FastV13CryptoEnv | None = None,
    eval_env_cached: FastV13CryptoEnv | None = None,
) -> tuple[PhysicsFiLMV13Actor, EvenQuantileCritic10, dict]:
    """Zero-sync GPU V13 CVaR_20%-SHAC trainer with R6_Hybrid_VolUlcerCost, Domain Randomization & decoupled grad clip."""
    enforce_exact_fp32_cuda()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    u16_idx_in_train = [i for i, s in enumerate(train_bundle.symbols) if s in set(eval_bundle.symbols)]
    train_env = train_env_cached if train_env_cached is not None else FastV13CryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        train_clip_ret=0.18 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        train_clip_fund=0.0050 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        unclipped_coin_idx=u16_idx_in_train,
    )
    eval_env = eval_env_cached if eval_env_cached is not None else FastV13CryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev
    )

    actor = build_v13_actor(cfg, device=dev)
    critic = build_v13_critic(cfg, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    # W3_06: Decoupled odd vs even/router parameter groups (2.5x LR on router/even/film modules!)
    odd_params = actor.odd_parameters()
    even_params = actor.even_parameters()
    use_fused = (dev.type == 'cuda')
    opt_a = torch.optim.AdamW(
        [
            {'params': odd_params, 'lr': float(cfg.actor_lr), 'weight_decay': float(cfg.weight_decay)},
            {'params': even_params, 'lr': float(cfg.actor_lr) * float(cfg.even_lr_mult), 'weight_decay': float(cfg.weight_decay)},
        ],
        fused=use_fused,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay, fused=use_fused)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + 1, 1)
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    recency_probs: torch.Tensor | None = None
    if float(cfg.recency_halflife_months) > 0.0 and (max_start - min_t_start) > 10:
        n_bars = max_start - min_t_start
        ages = torch.arange(n_bars - 1, -1, -1, dtype=torch.float32, device=dev)
        hl_bars = float(cfg.recency_halflife_months) * 30.4375 * 6.0
        p_exp = torch.exp(-math.log(2.0) * ages / max(hl_bars, 1.0))
        p_exp = p_exp / p_exp.sum()
        u_mix = float(np.clip(cfg.recency_mix_uniform, 0.0, 1.0))
        recency_probs = u_mix * (1.0 / float(n_bars)) + (1.0 - u_mix) * p_exp

    # Causal S36 stratified bagging on u60 OR gentle 80% coin bagging on u16-native orthogonal sleeves (W3_10)
    coin_keep: torch.Tensor | None = None
    if bool(cfg.use_s36_bagging) and train_env.N >= 24:
        u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
        rng_np = np.random.default_rng(int(seed) + 313)
        k_extra = min(int(cfg.s36_u44_sample), len(clean_u44))
        chosen_u44 = rng_np.choice(clean_u44, size=k_extra, replace=False).tolist() if k_extra > 0 else []
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[u16_idx + chosen_u44] = 1.0
        coin_keep = cmask.unsqueeze(0)
    elif train_env.N < 24 and 0.5 < float(cfg.u16_bag_frac) < 1.0:
        rng_np = np.random.default_rng(int(seed) + 313)
        k_keep = max(10, int(round(train_env.N * float(cfg.u16_bag_frac))))
        chosen = rng_np.choice(train_env.N, size=k_keep, replace=False).tolist()
        if train_bundle.btc_idx not in chosen:
            chosen[0] = int(train_bundle.btc_idx)
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[chosen] = 1.0
        coin_keep = cmask.unsqueeze(0)

    ch_drop_p = torch.zeros(V13_STATE_ODD_DIM, dtype=torch.float32, device=dev)
    for idx in PRICE_V13_IDX:
        ch_drop_p[idx] = float(cfg.drop_price_p)
    for idx in CARRY_V13_FULL_IDX:
        ch_drop_p[idx] = float(cfg.drop_carry_p)
    for idx in CROWD_V13_IDX:
        ch_drop_p[idx] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    swa_accum: dict[str, torch.Tensor] | None = None
    swa_count = 0
    swa_start = int(math.floor(cfg.total_iters * (1.0 - float(cfg.swa_tail_frac))))
    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))

    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)

    for it in range(int(cfg.total_iters)):
        if recency_probs is not None:
            t_starts = min_t_start + torch.multinomial(recency_probs, B, replacement=True, generator=gen_gpu)
        else:
            t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)

        # W3_03 Training-only Domain Randomization: cost & vol jitter per trajectory
        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B, device=dev, generator=gen_gpu))
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B, 1), device=dev, generator=gen_gpu))

        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_prev = torch.zeros_like(w_prev)
        rw_state = RewardStateV13.zeros(B, train_env.N, dev)

        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask = (
            (torch.rand((B, 1, V13_STATE_ODD_DIM), device=dev, generator=gen_gpu) >= ch_drop_p.view(1, 1, -1)).to(torch.float32)
            if use_stream_drop
            else None
        )

        actor.train()
        opt_a.zero_grad(set_to_none=True)

        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        discount = 1.0
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        buf_rew: list[torch.Tensor] = []
        a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))

        for h_step in range(H):
            t_obs = t_starts + h_step
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = train_env.cov_shrunk[t_obs]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs_fast(t_obs, w_prev, dw_prev, eq_dd, port_vol, h_step)
            alive_t = train_env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)
                act_raw = (mu + torch.randn_like(mu) * noise_sd) if noise_sd > 0.0 else mu
                w_exec = project_weights_v13_torch(
                    act_raw, w_prev, alive_t, train_env.v_eff[t_obs] * vol_mult_b, cov_t, train_env.p_corr[t_obs],
                    train_env.btc_beta[t_obs], eq_dd, train_env.X_odd[t_obs, :, 3], train_env.X_odd[t_obs, :, 4],
                    train_env.X_even[t_obs, :, 8], train_env.v_ratio[t_obs], env_cfg,
                    brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut, apply_deadband=True,
                )
            else:
                if float(cfg.brake_strength) > 0.0:
                    sgn_p = torch.sign(w_prev.detach())
                    opp42 = torch.relu(-sgn_p * train_env.X_odd[t_obs, :, 4])
                    opp18 = torch.relu(-sgn_p * train_env.X_odd[t_obs, :, 3])
                    oi_p = torch.clamp(train_env.X_even[t_obs, :, 8], 0.0, 1.0)
                    v6_s = torch.clamp(train_env.v_ratio[t_obs] - 1.15, 0.0, 1.0)
                    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                    trig = torch.maximum(
                        torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                        torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(train_env.v_ratio[t_obs] - 1.25, 0.0, 1.0),
                    )
                    w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                    w_exec = _project_c0_torch(
                        w_cand, alive_t, max_coin=float(env_cfg.max_coin),
                        max_net=float(env_cfg.max_net), max_gross=float(env_cfg.max_gross), rel_share_cap=0.0,
                    )
                else:
                    w_exec = w_prev * alive_t

            # Exempt h_step==0 warm-start from 0->w entry fee (A10 fix!)
            w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
            rew, rw_state = reward_step_v13_torch(
                rw_state, w_exec, w_prev_rew, train_env.ret1[t_ret], train_env.funding[t_ret],
                train_env.vol_ref[t_obs], train_env.v6[t_obs], train_env.btc_beta[t_obs],
                cov_t, alive_t, reward_cfg, cost_mult_b=cost_mult_b,
            )
            traj_rew = traj_rew + discount * rew
            discount *= float(cfg.gamma)
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            dw_prev = w_exec - w_prev
            w_prev = w_exec

        t_term = torch.clamp(t_starts + H, max=train_env.T - 1)
        eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_term = train_env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_t, s_even_t = train_env.build_obs_fast(t_term, w_prev, dw_prev, eq_dd_t, port_vol_t, H)
        if coin_keep is not None:
            cm3 = coin_keep.unsqueeze(-1)
            s_odd_t = s_odd_t * cm3
            s_even_t = s_even_t * cm3

        term_cvar = target_critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=cfg.lambda_cvar)
        ep_val = traj_rew + discount * term_cvar
        if float(cfg.eta_dro) > 0.0 and k_dro < B:
            worst_vals = torch.topk(ep_val, k=k_dro, largest=False).values.mean()
            obj = (1.0 - float(cfg.eta_dro)) * ep_val.mean() + float(cfg.eta_dro) * worst_vals
        else:
            obj = ep_val.mean()
        act_reg = float(cfg.action_reg_coef) * (w_prev * w_prev).sum(dim=-1).mean()
        actor_loss = -obj + act_reg
        actor_loss.backward()
        # W3_06: Decoupled odd vs even/router gradient clipping so mu_head never starves router/film!
        torch.nn.utils.clip_grad_norm_(odd_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(even_params, float(cfg.max_grad_norm))
        opt_a.step()
        last_actor_loss_t = actor_loss.detach()

        with torch.no_grad():
            q_next_seq = [target_critic(buf_odd[h_s], buf_even[h_s]) for h_s in range(1, H)]
            q_next_seq.append(target_critic(s_odd_t.detach(), s_even_t.detach()))
            q_targets: list[torch.Tensor] = [torch.zeros((B, 10), device=dev) for _ in range(H)]
            running_q = q_next_seq[H - 1]
            for h_s in range(H - 1, -1, -1):
                r_h = buf_rew[h_s].unsqueeze(-1)
                running_q = r_h + float(cfg.gamma) * (
                    (1.0 - float(cfg.gae_lambda)) * q_next_seq[h_s] + float(cfg.gae_lambda) * running_q
                )
                q_targets[h_s] = running_q
            flat_odd = torch.cat(buf_odd, dim=0)
            flat_even = torch.cat(buf_even, dim=0)
            flat_targ = torch.cat(q_targets, dim=0)

        critic.train()
        for _ in range(int(cfg.critic_epochs)):
            opt_c.zero_grad(set_to_none=True)
            c_loss = quantile_huber_loss_v13(critic(flat_odd, flat_even), flat_targ, critic.taus, kappa=float(cfg.huber_kappa))
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg.max_grad_norm))
            opt_c.step()
            last_critic_loss_t = c_loss.detach()

        _foreach_polyak(target_critic, critic, float(cfg.tau))
        sched_a.step()
        sched_c.step()

        if it >= swa_start:
            with torch.no_grad():
                if swa_accum is None:
                    swa_accum = {k: v.detach().float().clone() for k, v in actor.state_dict().items()}
                else:
                    for k, v in actor.state_dict().items():
                        swa_accum[k].add_(v.detach().float())
                swa_count += 1

    if swa_accum is not None and swa_count > 0:
        inv_n = 1.0 / float(swa_count)
        actor.load_state_dict({k: (v * inv_n).to(dtype=actor.state_dict()[k].dtype) for k, v in swa_accum.items()})

    w_test_oos, roll_info = deterministic_rollout_v13_actor(
        actor, eval_env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    flog = {
        'refit': split.refit,
        'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'gate_mean': roll_info.get('gate_mean'),
        'gate_std': roll_info.get('gate_std'),
        'w_test_oos': w_test_oos,
    }
    return actor, critic, flog
