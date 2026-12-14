"""V14 60-Agent Breakthrough GPU RL Engine (Bit-Exact 0.00e+00 FP32 Equivariant).

Synthesizes Wave-4 neon-4-high audits (W4_06, W4_09, W4_13, W4_17, W4_18) on top of V13's
breakthrough PhysicsFiLM + R6 engine (which hit 1x=+1.81, Bear=+2.57, 26JulAug=+3.09):
  1. Structural Stream Disjointness & Leakage Sealing (W4_09 + W4_18):
     - `PRICE_V14_PURE_IDX` drops ch 44 (`rk_sq_esc`, uses `f_42`) when `hard_mask_carry=True`, and zeros
       carry/crowd/collision `s_even` channels `(10,11,12,13,15,30,31,32,33)` when both Carry & Crowd masked.
     - `hard_mask_price=True`, `price_mode='full'|'slow_trend'`, `carry_mode='full'|'basis_fast'|'basis_only'`
       enabling truly orthogonal Price/Idio, Basis-Only Beta-Neut, and 48h/72h Top-Crowd pillars (corr ~0.30).
  2. Autograd & Execution Physics Fixes (W4_09 + W4_17):
     - Fixes `vol_jitter` no-op by scaling BOTH `cov_t * (vol_mult_b^2)` and per-coin `v_eff * vol_mult_coin`.
     - Warm-starts `h_step==0` with `ema_alpha=1.0` (`vol_util 0.50 -> 0.81`) + causal DD prior (`Exp(0.025)`)
       so `dd_q_pen`, `ulcer_pen`, and `dd_throttle` train in real OOS drawdown regimes.
     - Keeps 6-bar rolling `c_pnl_hist` attached for full 6-bar `sq6_pen` backprop; rebalanced R6 penalty scales.
     - 3-group decoupled AdamW + grad clipping (`odd_core`, `even_film`, `router_subheads`), detached `coll_coin`,
       responsive `carry_brake (+0.25)` & `conv_gate (1.25x knee)`, `dw_last_reb` (fixes 95% zero `dw_prev`).
     - Exact active-set dominant-side net scaling C0 projection + 6-pass `rel_share_cap` (0.00% violations).
     - Optional Rebalance-Only Macro Regime Risk-On/Off head (`[0.55, 1.30]`, strictly sign-even).
     - Exact 1.0x realized funding in OOS rollout, sorted Q10 CVaR, deterministic `gen_gpu` noise, strict TF32=False.
  3. Zero-Leakage Double-Purged Validation Gating (W4_06):
     - Uses unused `[split.val_start, split.val_end - 1)` (1094 decision bars on `u16`, EXACT 42-bar purge before `test_start`!).
     - Inner 3-Window Val-Weighted SWA (`early/mid/late` GPU accumulators, smooth softmax parameter avg, <2% overhead).
     - Outer Per-Fold Empirical-Bayes + Conditional Rogue-Guard Seed Gating (`EB_CondRG_Soft`, `N_eff ~ 10.5/12`).
"""
from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v9_gpu import enforce_exact_fp32_cuda
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    CARRY_V13_BASIS_IDX,
    CARRY_V13_FULL_IDX,
    CROWD_V13_IDX,
    PRICE_V13_IDX,
    QUANTILE_TAUS_10,
    V13_STATE_EVEN_DIM,
    V13_STATE_ODD_DIM,
    XS_EVEN_IDX,
    FastNInvariantRouterV13,
    FastV13CryptoEnv,
    RewardConfigV13,
    RewardStateV13,
    _foreach_polyak,
    compute_causal_s36_candidate_pool,
    compute_causal_zca_corr_panel,
    compute_derived_physics_panels,
    compute_v13_eff_vol_panel,
    quantile_huber_loss_v13,
)

# Sealed & disjoint stream channel subsets (W4_09 + W4_18)
PRICE_V14_FULL_IDX: tuple[int, ...] = PRICE_V13_IDX
PRICE_V14_PURE_IDX: tuple[int, ...] = tuple(i for i in PRICE_V13_IDX if i != 44)     # Drops ch 44 (rk_sq_esc uses f_42!)
PRICE_V14_SLOW_IDX: tuple[int, ...] = (4, 5, 6, 9, 12, 13, 16, 17, 18, 46, 47)      # 72h slow trend (no noisy 1d/3d mom)
CARRY_V14_FULL_IDX: tuple[int, ...] = CARRY_V13_FULL_IDX
CARRY_V14_BASIS_FAST_IDX: tuple[int, ...] = CARRY_V13_BASIS_IDX
CARRY_V14_BASIS_ONLY_IDX: tuple[int, ...] = (27, 28, 29, 42, 43)                    # Pure Basis + Vol-Norm Basis Sharpe
CROWD_V14_IDX: tuple[int, ...] = CROWD_V13_IDX

# Sign-even carry/crowd/collision channels zeroed when PurePriceIdio masks carry+crowd (W4_09!)
EVEN_CARRY_CROWD_IDX: tuple[int, ...] = (10, 11, 12, 13, 15, 30, 31, 32, 33)
# Strictly sign-even macro regime channels for Rebalance-Only Risk-On/Off head (W4_18)
REGIME_MACRO_EVEN_IDX: tuple[int, ...] = (22, 31, 8, 4, 16)  # abs_m126, b_mom_coll, oi_d42, vofv, btc_corr


def enforce_exact_fp32_cuda_v14() -> None:
    """W4_17 hardened exact IEEE-754 FP32 deterministic CUDA setup."""
    enforce_exact_fp32_cuda()
    try:
        torch.set_float32_matmul_precision('highest')
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


class PhysicsFiLMV14Actor(nn.Module):
    """V14 Bit-Exact 0.00e+00 FP32 Actor: Sealed Streams + 3-Group Grad Flow + Optional Macro Regime Risk-On/Off."""

    def __init__(
        self,
        odd_dim: int = V13_STATE_ODD_DIM,
        even_dim: int = V13_STATE_EVEN_DIM,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
        price_mode: str = 'full',   # 'full' or 'slow_trend'
        carry_mode: str = 'full',   # 'full', 'basis_fast', or 'basis_only'
        hard_mask_price: bool = False,
        hard_mask_carry: bool = False,
        hard_mask_crowd: bool = False,
        odd_skip_scale: float = 0.25,
        router_scale: float = 0.35,
        use_regime_risk_head: bool = False,
        regime_mult_lo: float = 0.55,
        regime_mult_hi: float = 1.30,
    ) -> None:
        super().__init__()
        self.price_mode = str(price_mode)
        self.carry_mode = str(carry_mode)
        self.hard_mask_price = bool(hard_mask_price)
        self.hard_mask_carry = bool(hard_mask_carry)
        self.hard_mask_crowd = bool(hard_mask_crowd)
        self.odd_skip_scale = float(odd_skip_scale)
        self.router_scale = float(router_scale)
        self.use_regime_risk_head = bool(use_regime_risk_head)
        self.regime_mult_lo = float(regime_mult_lo)
        self.regime_mult_hi = float(regime_mult_hi)

        if self.price_mode == 'slow_trend':
            p_idx = PRICE_V14_SLOW_IDX
        elif self.hard_mask_carry:
            p_idx = PRICE_V14_PURE_IDX  # W4_09: seals ch 44 (rk_sq_esc) carry leakage!
        else:
            p_idx = PRICE_V14_FULL_IDX

        if self.carry_mode == 'basis_only':
            c_idx = CARRY_V14_BASIS_ONLY_IDX
        elif self.carry_mode == 'basis_fast':
            c_idx = CARRY_V14_BASIS_FAST_IDX
        else:
            c_idx = CARRY_V14_FULL_IDX

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(CROWD_V14_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(XS_EVEN_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_reg_macro', torch.tensor(REGIME_MACRO_EVEN_IDX, dtype=torch.long), persistent=False)

        # W4_09: Seal carry/crowd even channels in s_even when purely Price/Idio!
        even_mask = torch.ones(even_dim, dtype=torch.float32)
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in EVEN_CARRY_CROWD_IDX:
                if ch < even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        self.enc_price = nn.Linear(len(p_idx), d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), d_model, bias=False)
        self.enc_crowd = nn.Linear(len(CROWD_V14_IDX), d_model, bias=False)

        self.even_enc = nn.Sequential(
            nn.Linear(even_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        reg_in = even_dim + len(XS_EVEN_IDX)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(
            nn.Linear(reg_in + 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        # W4_09: remove duplicate bias on film_coin!
        self.film_coin = nn.Linear(d_model + 3, 3, bias=False)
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

        self.inert_odd = nn.Linear(2, 1, bias=False)
        self.inert_gate = nn.Sequential(
            nn.Linear(d_model + 3, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        self.gain_head = nn.Sequential(
            nn.Linear(d_model + 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # W4_18: Rebalance-only strictly sign-even Macro Regime Risk-On/Off head
        self.regime_head = nn.Sequential(
            nn.Linear(len(REGIME_MACRO_EVEN_IDX) * 2, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        self.last_gates: torch.Tensor | None = None
        self.last_reg_mult: torch.Tensor | None = None

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (
                self.mu_head, self.mu_skip, self.inert_odd,
                self.router.proj_coarse, self.router.proj_fine, self.router.out_proj,
                self.carry_brake[-1], self.regime_head[-1],
            ):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)
        _ortho_init(self.carry_brake[-1], gain=1.2)
        _ortho_init(self.regime_head[-1], gain=0.6)
        nn.init.zeros_(self.regime_head[-1].bias)
        _ortho_init(self.mu_head, gain=0.45)
        _ortho_init(self.mu_skip, gain=0.22)
        nn.init.constant_(self.inert_odd.weight, 0.05)

    def param_groups_v14(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """W4_09 3-group partition: (odd_core, even_film, router_subheads) so mu_head & even_enc never starve subheads."""
        odd_mods = (self.enc_price, self.enc_carry, self.enc_crowd, self.odd_mid, self.mu_head, self.mu_skip, self.inert_odd)
        sub_mods = (self.router, self.carry_brake, self.inert_gate, self.gain_head, self.regime_head)
        odd_p = [p for m in odd_mods for p in m.parameters()]
        sub_p = [p for m in sub_mods for p in m.parameters()]
        used_ids = {id(p) for p in odd_p} | {id(p) for p in sub_p}
        even_p = [p for p in self.parameters() if id(p) not in used_ids]
        return odd_p, even_p, sub_p

    def _compute_streams(self, s_odd: torch.Tensor, af: torch.Tensor, carry_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = s_odd.shape[0], s_odd.shape[1]
        D = self.enc_price.out_features
        z0 = torch.zeros((B, N, D), dtype=s_odd.dtype, device=s_odd.device)
        h_p = z0 if self.hard_mask_price else (torch.tanh(self.enc_price(s_odd.index_select(-1, self.idx_price))) * af)
        h_c = z0 if self.hard_mask_carry else (torch.tanh(self.enc_carry(s_odd.index_select(-1, self.idx_carry))) * af * carry_scale)
        h_k = z0 if self.hard_mask_crowd else (torch.tanh(self.enc_crowd(s_odd.index_select(-1, self.idx_crowd))) * af)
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
        h_mix = torch.zeros_like(h_p)
        if not self.hard_mask_price:
            h_mix = h_mix + g_stream[..., 0:1] * h_p
        if not self.hard_mask_carry:
            h_mix = h_mix + g_stream[..., 1:2] * hc_eff
        if not self.hard_mask_crowd:
            h_mix = h_mix + g_stream[..., 2:3] * h_k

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

        # W4_09: seal carry/crowd even channels for pure Price/Idio sleeves
        se_clean = (s_even * self.even_stream_mask) * af

        h_even = self.even_enc(se_clean) * af
        ac, af_w, sc_c, sc_f, rg = self.router.precompute_even(h_even, alive)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        h_p_pos, h_c_pos, h_k_pos = self._compute_streams(s_odd, af, carry_scale)
        h_p_neg, h_c_neg, h_k_neg = self._compute_streams(-s_odd, af, carry_scale)

        # W4_09: Detach cosine collision before FiLM/brake/gain (fixes 1.21x spurious enc_crowd grad inflation!)
        def _sym_cos(a_p: torch.Tensor, b_p: torch.Tensor, a_n: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
            np_ = torch.sqrt((a_p * a_p).sum(dim=-1) + 1e-12) * torch.sqrt((b_p * b_p).sum(dim=-1) + 1e-12)
            nn_ = torch.sqrt((a_n * a_n).sum(dim=-1) + 1e-12) * torch.sqrt((b_n * b_n).sum(dim=-1) + 1e-12)
            return (0.5 * ((a_p * b_p).sum(dim=-1) / np_ + (a_n * b_n).sum(dim=-1) / nn_) * alive).detach()

        c_pc_coin = _sym_cos(h_p_pos, h_c_pos, h_p_neg, h_c_neg)
        c_pk_coin = _sym_cos(h_p_pos, h_k_pos, h_p_neg, h_k_neg)
        c_ck_coin = _sym_cos(h_c_pos, h_k_pos, h_c_neg, h_k_neg)
        coll_coin = torch.stack([c_pc_coin, c_pk_coin, c_ck_coin], dim=-1)          # [B, N, 3]
        coll_glob = (coll_coin * af).sum(dim=1) / n_alive                            # [B, 3]

        s_mean = se_clean.sum(dim=1) / n_alive
        s_xs = se_clean.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-6) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        g_glob = self.film_global(torch.cat([reg_norm, coll_glob], dim=-1))          # [B, 3]
        even_ctx = torch.cat([h_even, coll_coin], dim=-1)                            # [B, N, D+3]
        g_coin = self.film_coin(even_ctx)                                            # [B, N, 3]
        g_stream = 2.0 * torch.sigmoid(g_glob.unsqueeze(1) + g_coin)
        # W4_09: +0.25 offset (starts ~0.56) so carry_brake actually fires below 0.5 during squeezes!
        s_cbrake = torch.sigmoid(self.carry_brake(even_ctx) + 0.25)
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

        # Strictly sign-even macro regime risk-on/off multiplier [B] (returned in 2nd slot!)
        if self.use_regime_risk_head:
            rm = se_clean.index_select(-1, self.idx_reg_macro)
            rm_mean = rm.sum(dim=1) / n_alive
            rm_d = (rm - rm_mean.unsqueeze(1)) * af
            rm_std = torch.sqrt((rm_d * rm_d).sum(dim=1) / n_alive + 1e-6) * has_alive
            reg_raw = self.regime_head(torch.cat([rm_mean, rm_std], dim=-1)).squeeze(-1)
            reg_mult = self.regime_mult_lo + (self.regime_mult_hi - self.regime_mult_lo) * torch.sigmoid(reg_raw)
        else:
            reg_mult = torch.ones(s_odd.shape[0], dtype=s_odd.dtype, device=s_odd.device)
        self.last_reg_mult = reg_mult.detach()
        return mu, reg_mult


class EvenQuantileCritic10V14(nn.Module):
    """Uniform 10-Quantile Exact CVaR_20% Critic with sorted quantiles (W4_09: eliminates it=0 crossing!)."""

    def __init__(self, odd_dim: int = V13_STATE_ODD_DIM, even_dim: int = V13_STATE_EVEN_DIM, d_critic: int = 64) -> None:
        super().__init__()
        self.n_quantiles = 10
        self.register_buffer('taus', torch.tensor(QUANTILE_TAUS_10, dtype=torch.float32), persistent=False)
        self.enc_even = nn.Sequential(
            nn.Linear(even_dim, d_critic),
            nn.LayerNorm(d_critic),
            nn.GELU(),
        )
        self.enc_odd = nn.Linear(odd_dim, d_critic, bias=False)
        self.coin_mlp = nn.Sequential(
            nn.Linear(d_critic * 2, d_critic),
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
        _ortho_init(self.head[-1], gain=0.15)

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor) -> torch.Tensor:
        B = s_odd.shape[0]
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        he = self.enc_even(s_even) * af
        ho_pair = torch.tanh(self.enc_odd(torch.cat([s_odd, -s_odd], dim=0)))
        ho_p, ho_n = ho_pair[:B] * af, ho_pair[B:] * af
        he_pair = torch.cat([he, he], dim=0)
        h_pair = self.coin_mlp(torch.cat([he_pair, torch.cat([ho_p, ho_n], dim=0)], dim=-1))
        h = 0.5 * (h_pair[:B] + h_pair[B:]) * af
        h_mean = h.sum(dim=1) / n_alive
        h_rms = torch.sqrt(((h * h) * af).sum(dim=1) / n_alive + 1e-6)
        return self.head(torch.cat([h_mean, h_rms], dim=-1))

    def cvar_value(self, s_odd: torch.Tensor, s_even: torch.Tensor, *, lambda_cvar: float = 0.30) -> torch.Tensor:
        q = self.forward(s_odd, s_even)
        q_sorted = torch.sort(q, dim=-1).values
        mean_q = q_sorted.mean(dim=-1)
        cvar_20 = q_sorted[..., :2].mean(dim=-1)
        return (1.0 - float(lambda_cvar)) * mean_q + float(lambda_cvar) * cvar_20


def _project_c0_v14_torch(
    w: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
    rel_share_cap: float = 0.0,
) -> torch.Tensor:
    """W4_09 + W4_17 Exact C0 projection: 6-pass rel_share_cap + dominant-side net scaling (0.00% violations, 0.00e+00 odd)."""
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    w = w * alive_f
    for _ in range(6):
        w = torch.clamp(w, -max_coin, max_coin) * alive_f
        if float(rel_share_cap) > 0.0:
            gross_cur = torch.abs(w).sum(dim=-1, keepdim=True)
            cap_rel = (float(rel_share_cap) * (16.0 / n_alive) * gross_cur).clamp(min=1e-6)
            w = torch.clamp(w, -cap_rel, cap_rel) * alive_f
        net = w.sum(dim=-1, keepdim=True)
        excess = net - torch.clamp(net, -max_net, max_net)
        w = w - (excess / n_alive) * alive_f
    w = torch.clamp(w, -max_coin, max_coin) * alive_f
    # Provably exact net enforcement via scaling dominant sign side (strictly sign-odd, preserves |w|<=max_coin!)
    pos = torch.relu(w)
    neg = torch.relu(-w)
    sum_p = pos.sum(dim=-1, keepdim=True)
    sum_n = neg.sum(dim=-1, keepdim=True)
    net = sum_p - sum_n
    # If net > max_net, scale pos down to (sum_n + max_net)/sum_p; if net < -max_net, scale neg down symmetrically
    scale_p = torch.where(net > max_net, (sum_n + max_net) / sum_p.clamp(min=1e-8), torch.ones_like(sum_p)).clamp(0.0, 1.0)
    scale_n = torch.where(net < -max_net, (sum_p + max_net) / sum_n.clamp(min=1e-8), torch.ones_like(sum_n)).clamp(0.0, 1.0)
    w = (pos * scale_p - neg * scale_n) * alive_f
    gross = torch.abs(w).sum(dim=-1, keepdim=True)
    return w * torch.clamp(max_gross / gross.clamp(min=1e-8), max=1.0) * alive_f


def project_weights_v14_torch(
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
    reg_mult: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """V14 differentiable C0 projection with responsive conv_gate, optional reg_mult, and h_step=0 warm-start."""
    alive_f = (alive > 0.5).to(score.dtype)
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    a_c = score * alive_f
    if cfg.zero_center:
        a_c = a_c - (a_c.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    # W4_09: responsive conv_gate knee (1.25x = 0.125 -> linear 0.65..0.90 zone instead of saturated 0.986!)
    rms_ac = torch.sqrt((a_c * a_c).sum(dim=-1) / n_alive.squeeze(-1) + 1e-12)
    conv_gate = 0.45 + 0.55 * torch.tanh(rms_ac / max(float(cfg.conviction_knee) * 1.25, 1e-5))

    if p_corr_t is not None and float(cfg.corr_lam) > 1e-8:
        a_p = torch.bmm(p_corr_t, a_c.unsqueeze(-1)).squeeze(-1) * alive_f
        if cfg.zero_center:
            a_p = a_p - (a_p.sum(dim=-1, keepdim=True) / n_alive) * alive_f
    else:
        a_p = a_c

    w_risk = (a_p / torch.pow(v_eff, float(cfg.vol_power))) * alive_f
    if cfg.zero_center:
        w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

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
    if reg_mult is not None:
        target_ann = target_ann * reg_mult
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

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

    alpha = float(ema_alpha_override) if ema_alpha_override is not None else float(cfg.ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    is_sq_cover = (trig > 0.08) & (torch.abs(w_target.detach()) < torch.abs(w_prev.detach()))
    alpha_eff = torch.where(is_sq_cover, torch.full_like(w_target, a_cov), torch.full_like(w_target, alpha))

    if apply_deadband and float(cfg.deadband) > 0.0 and ema_alpha_override is None:
        db = float(cfg.deadband) * (16.0 / n_alive)
        dw = w_target - w_prev
        w_hard_cand = torch.where((torch.abs(dw) < db) & (~is_sq_cover), w_prev, w_target)
        w_soft_cand = w_prev + ((dw * dw) / (dw * dw + (0.5 * db) ** 2 + 1e-12)) * dw
        w_cand = w_hard_cand.detach() + (w_soft_cand - w_soft_cand.detach())
        w = (alpha_eff * w_cand + (1.0 - alpha_eff) * w_prev) * alive_f
    else:
        w = (alpha_eff * w_target + (1.0 - alpha_eff) * w_prev) * alive_f

    return _project_c0_v14_torch(
        w, alive_f,
        max_coin=float(cfg.max_coin),
        max_net=float(cfg.max_net),
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
    )


def reward_step_v14_torch(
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
    """V14 R6_Hybrid_VolUlcerCost with attached 6-bar squeeze ring buffer (W4_09: full 6-bar sq6_pen autograd!)."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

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

    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))
    bar_var_target = bar_vol_target * bar_vol_target
    r_bud = torch.clamp(net_ret / bar_vol_target, -6.0, 6.0)

    var_pen = float(cfg.w_var_quad) * (r_bud * r_bud)
    dn_pen = float(cfg.w_dn_quad) * torch.pow(torch.relu(-r_bud - float(cfg.dn_tau)), 2.0)

    new_eq = torch.clamp(state.equity * (1.0 + net_ret), min=0.05)
    new_peak = torch.maximum(state.peak, new_eq)
    prev_dd = torch.clamp(1.0 - state.equity / state.peak.clamp(min=1e-4), min=0.0)
    new_dd = torch.clamp(1.0 - new_eq / new_peak.clamp(min=1e-4), min=0.0)
    dd_inc = torch.relu(new_dd - prev_dd)
    dd_q_pen = float(cfg.w_dd_q) * (dd_inc / bar_vol_target) * (new_dd / 0.04)
    ulcer_pen = float(cfg.w_ulcer) * ((new_dd * new_dd + 2.0 * new_dd * state.ema_dd) / (0.04 * 0.04))
    new_ema_dd = (1.0 - float(cfg.ulcer_eta)) * state.ema_dd + float(cfg.ulcer_eta) * new_dd.detach()

    # W4_09: Keep c_pnl_hist attached (6-step rolling window!) so sq6_pen differentiates across all 6 bars!
    coin_pnl_t = (price_coin + float(cfg.funding_reward_mult) * raw_fund_coin) * alive_f
    coin_sc2_t = torch.pow(torch.abs(w_exec) * vol_ref_t, 2.0) * alive_f
    ptr = state.hist_ptr % 6
    c_pnl_new = torch.cat([state.c_pnl_hist[:, :ptr], coin_pnl_t.unsqueeze(1), state.c_pnl_hist[:, ptr + 1 :]], dim=1)
    c_sc2_new = torch.cat([state.c_scale2_hist[:, :ptr], coin_sc2_t.unsqueeze(1), state.c_scale2_hist[:, ptr + 1 :]], dim=1)
    sq6_loss = torch.relu(-c_pnl_new.sum(dim=1) - 2.5 * torch.sqrt(c_sc2_new.sum(dim=1) + 1e-12))
    sq6_pen = float(cfg.w_sq6) * (torch.sum(sq6_loss * sq6_loss, dim=-1) / (6.0 * bar_var_target))
    sq1_loss = torch.relu(-price_coin - 2.2 * vol_ref_t * torch.abs(w_exec))
    sq1_pen = float(cfg.w_sq1) * (torch.sum(sq1_loss * sq1_loss, dim=-1) / bar_var_target)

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
        c_pnl_hist=c_pnl_new,       # kept attached (max 6 bars deep!)
        c_scale2_hist=c_sc2_new,    # kept attached (max 6 bars deep!)
        hist_ptr=(ptr + 1) % 6,
    )
    return total, next_state


# ==============================================================================
# W4_06 Zero-Leakage Double-Purged Validation Gating (EB_CondRG_Soft + 3-Window SWA)
# ==============================================================================
def eval_val_r6_metrics_batch(
    w_val_batch: np.ndarray,
    bundle_16: CryptoMarketBundle,
    val_start: int,
    val_end: int,
    *,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    funding_reward_mult: float = 0.85,
    w_cost_extra: float = 0.85,
    target_vol_ann: float = 0.14,
) -> dict:
    """Strictly sign-even double-purged validation evaluator over [val_start, val_end - 1) (exact 42-bar gap!)."""
    S, L, N = w_val_batch.shape
    assert L == (val_end - 1) - val_start, f'Expected L={val_end-1-val_start} for exact 42-bar purge, got {L}'
    idx = np.arange(val_start, val_end - 1)
    t_ret = idx + 1  # strictly <= val_end - 1 == test_start - 43!

    we = w_val_batch.astype(np.float64)
    wp = np.concatenate([np.zeros((S, 1, N), dtype=np.float64), we[:, :-1, :]], axis=1)
    dw = np.abs(we - wp)

    r = bundle_16.ret1[t_ret].astype(np.float64)[None, :, :]
    f = bundle_16.funding[t_ret].astype(np.float64)[None, :, :]
    vr = bundle_16.vol_ref[idx].astype(np.float64)[None, :, :]
    v6_s = bundle_16.v6[idx].astype(np.float64)[None, :, :]

    price_coin = we * r
    raw_fund_coin = -we * f
    price_pnl = np.sum(price_coin, axis=2)
    fund_pnl_raw = np.sum(raw_fund_coin, axis=2)
    cost_1x = float(fee_rate) * np.sum(dw, axis=2) + float(impact_coef) * np.sum(vr * (dw ** 1.5), axis=2)
    nr1 = price_pnl + fund_pnl_raw - cost_1x
    nr2 = price_pnl + fund_pnl_raw - 2.0 * cost_1x

    def _sr(x: np.ndarray) -> np.ndarray:
        sd = np.std(x, axis=1, ddof=1)
        return np.where(sd > 1e-12, np.mean(x, axis=1) / sd * math.sqrt(float(BARS_PER_YEAR)), 0.0)

    sr1, sr2 = _sr(nr1), _sr(nr2)
    years = float(L) / float(BARS_PER_YEAR)
    eq2 = np.cumprod(np.maximum(1.0 + nr2, 1e-6), axis=1)
    pk2 = np.maximum.accumulate(np.maximum(eq2, 1.0), axis=1)
    mdd2 = np.max(np.maximum(0.0, 1.0 - eq2 / np.maximum(pk2, 1e-6)), axis=1)
    calmar2 = ((eq2[:, -1] ** (1.0 / max(years, 1e-4))) - 1.0) / np.maximum(mdd2, 0.02)

    bar_vt = float(target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))
    v_ratio = v6_s / np.maximum(vr, 1e-4)
    sq_disc = 1.0 / (1.0 + 2.0 * np.maximum(v_ratio - 1.25, 0.0) ** 2)
    fund_eff = np.sum(
        float(funding_reward_mult) * np.maximum(raw_fund_coin, 0.0) * sq_disc - np.maximum(-raw_fund_coin, 0.0),
        axis=2,
    )
    nr_r6 = price_pnl + fund_eff - cost_1x
    r_bud = np.clip(nr_r6 / bar_vt, -6.0, 6.0)
    eq_r6 = np.cumprod(np.maximum(1.0 + nr_r6, 0.05), axis=1)
    pk_r6 = np.maximum.accumulate(np.maximum(eq_r6, 1.0), axis=1)
    dd_r6 = np.maximum(0.0, 1.0 - eq_r6 / np.maximum(pk_r6, 1e-4))
    prev_dd = np.concatenate([np.zeros((S, 1)), dd_r6[:, :-1]], axis=1)
    dd_inc = np.maximum(0.0, dd_r6 - prev_dd)
    r6_step = (
        r_bud
        - 0.008 * (r_bud ** 2)
        - 0.015 * (np.maximum(-r_bud - 0.25, 0.0) ** 2)
        - 0.060 * (dd_inc / bar_vt) * (dd_r6 / 0.04)
        - float(w_cost_extra) * (cost_1x / bar_vt)
    )
    r6_sr = _sr(r6_step)
    j_score = (
        0.55 * np.clip(r6_sr, -3.5, 3.5)
        + 0.35 * np.clip(sr2, -3.5, 3.5)
        + 0.10 * np.clip(calmar2, -2.5, 3.5)
    )
    return {
        'sr1': sr1,
        'sr2': sr2,
        'mdd2': mdd2,
        'calmar2': calmar2,
        'r6_sr': r6_sr,
        'J': j_score,
        'nr2': nr2,
    }


def compute_eb_condrg_fold_weights(
    w_val_batch: np.ndarray,
    val_metrics: dict,
    *,
    rebalance_bars: int = 6,
    u_floor: float = 0.08,
    max_mult: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """W4_06 EB_CondRG_Soft: Empirical-Bayes + Conditional Rogue-Guard per-fold seed weighting (0.00e+00 FP32 odd!)."""
    S = int(w_val_batch.shape[0])
    if S <= 1:
        return np.ones(S, dtype=np.float64), {'n_eff': float(S), 'lam_eb': 0.0}

    J = np.asarray(val_metrics['J'], dtype=np.float64)
    nr2 = np.asarray(val_metrics['nr2'], dtype=np.float64)
    L = max(int(nr2.shape[1]), 1)

    # Small-S guard (W4_06: preserves 4-seed diversification, full effect at S>=12)
    s_gate = float(np.clip((S - 4.0) / 8.0, 0.0, 1.0))

    # Empirical-Bayes variance shrinkage using within-window Sharpe SE (~sqrt(1/years))
    years = float(L) / float(BARS_PER_YEAR)
    v_noise = 1.0 / max(years, 0.25)
    v_obs = float(np.var(J, ddof=1)) if S >= 2 else 0.0
    lam_eb = v_obs / max(v_obs + 0.5 * v_noise, 1e-8)

    # Cadence-aware concave upside + linear downside score
    t_eff = 2.2 * math.sqrt(max(float(rebalance_bars), 1.0) / 6.0)
    score_a = -np.maximum(0.25 - J, 0.0) / t_eff + 0.35 * np.tanh(np.maximum(J - 0.25, 0.0) / 1.8)

    # Conditional rogue-inversion guard: leave-one-out cosine vs J-anchored unit centroid (strictly sign-even!)
    flat = w_val_batch.reshape(S, -1).astype(np.float64)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    u_flat = flat / np.maximum(norms, 1e-12)
    anc_logits = (J - np.max(J)) / 2.5
    anc_p = np.exp(anc_logits)
    anc_p = anc_p / np.maximum(np.sum(anc_p), 1e-12)
    w_cos_anc = np.zeros(S, dtype=np.float64)
    for i in range(S):
        p_loo = anc_p.copy()
        p_loo[i] = 0.0
        ps = float(np.sum(p_loo))
        if ps > 1e-12:
            c_loo = np.sum((p_loo / ps)[:, None] * u_flat, axis=0)
            cn = float(np.linalg.norm(c_loo))
            if cn > 1e-12:
                w_cos_anc[i] = float(np.dot(u_flat[i], c_loo / cn))

    sig_neg = 1.0 / (1.0 + np.exp(np.clip(J / 0.5, -20.0, 20.0)))
    rg_pen = s_gate * sig_neg * np.maximum(0.0, -w_cos_anc) / 0.22

    logits = lam_eb * score_a - rg_pen
    logits = logits - np.max(logits)
    p_raw = np.exp(logits)
    p_raw = p_raw / np.maximum(np.sum(p_raw), 1e-12)

    p = (1.0 - float(u_floor)) * p_raw + float(u_floor) / float(S)
    cap = float(max_mult) / float(S)
    for _ in range(6):
        p = np.clip(p, 0.0, cap)
        p = p / np.maximum(np.sum(p), 1e-12)

    n_eff = float(1.0 / np.maximum(np.sum(p * p), 1e-12))
    diag = {
        'n_eff': round(n_eff, 3),
        'lam_eb': round(float(lam_eb), 4),
        'min_w_cos': round(float(np.min(w_cos_anc)), 4),
        'max_rg_pen': round(float(np.max(rg_pen)), 4),
        'j_mean': round(float(np.mean(J)), 4),
        'j_std': round(float(np.std(J, ddof=1)), 4),
    }
    return p, diag


@dataclass
class CVaRSHACConfigV14:
    d_model: int = 64
    d_critic: int = 64
    k_coarse: int = 4
    tau_coarse: float = 0.35
    k_fine: int = 8
    tau_fine: float = 0.25
    price_mode: str = 'full'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    odd_skip_scale: float = 0.25
    router_scale: float = 0.35
    use_regime_risk_head: bool = False
    regime_mult_lo: float = 0.55
    regime_mult_hi: float = 1.30
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.125
    beta_neut: float = 0.50
    # Rollout & optimization
    num_envs: int = 16
    horizon: int = 24
    total_iters: int = 32
    critic_epochs: int = 3
    critic_step_stride: int = 1       # >1 keeps H=36/54 critic cost identical to H=18!
    gamma: float = 0.985
    gae_lambda: float = 0.92
    tau: float = 0.10
    lambda_cvar: float = 0.30
    huber_kappa: float = 0.5
    eta_dro: float = 0.15
    dro_alpha: float = 0.25
    # Regularization & Domain Randomization (W4_09 fixed!)
    action_reg_coef: float = 0.0004
    carry_dropout_p: float = 0.35
    drop_price_p: float = 0.03
    drop_carry_p: float = 0.15
    drop_crowd_p: float = 0.05
    cost_jitter_lo: float = 0.70
    cost_jitter_hi: float = 2.00
    vol_jitter_lo: float = 0.85
    vol_jitter_hi: float = 1.20
    dd_prior_prob: float = 0.65
    dd_prior_mean: float = 0.025
    use_s36_bagging: bool = True
    s36_u44_sample: int = 20
    u16_bag_frac: float = 0.80
    # 3-Window Val-Weighted SWA + Outer Val Gating (W4_06)
    use_val_swa: bool = True
    # 3-Group Optimizer (W4_09)
    actor_lr: float = 0.00045
    even_lr_mult: float = 2.5
    subhead_lr_mult: float = 4.0
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.20
    weight_decay: float = 0.0002
    max_grad_norm: float = 5.0
    action_noise_start: float = 0.03
    action_noise_end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_v14_actor(cfg: CVaRSHACConfigV14, device: torch.device | str = 'cpu') -> PhysicsFiLMV14Actor:
    return PhysicsFiLMV14Actor(
        odd_dim=V13_STATE_ODD_DIM,
        even_dim=V13_STATE_EVEN_DIM,
        d_model=cfg.d_model,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
        price_mode=cfg.price_mode,
        carry_mode=cfg.carry_mode,
        hard_mask_price=cfg.hard_mask_price,
        hard_mask_carry=cfg.hard_mask_carry,
        hard_mask_crowd=cfg.hard_mask_crowd,
        odd_skip_scale=cfg.odd_skip_scale,
        router_scale=cfg.router_scale,
        use_regime_risk_head=cfg.use_regime_risk_head,
        regime_mult_lo=cfg.regime_mult_lo,
        regime_mult_hi=cfg.regime_mult_hi,
    ).to(device)


def build_v14_critic(cfg: CVaRSHACConfigV14, device: torch.device | str = 'cpu') -> EvenQuantileCritic10V14:
    return EvenQuantileCritic10V14(V13_STATE_ODD_DIM, V13_STATE_EVEN_DIM, d_critic=cfg.d_critic).to(device)


def probe_v14_equivariance(
    actor: PhysicsFiLMV14Actor,
    critic: EvenQuantileCritic10V14,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.30,
) -> dict:
    """Bit-exact 0.00e+00 IEEE-754 FP32 sign-flip & coin-permutation equivariance audit (incl. reg_mult & dead coins)."""
    enforce_exact_fp32_cuda_v14()
    dev = torch.device(device)
    actor_eval = actor.eval()
    critic_eval = critic.eval()
    max_mu_err, max_rm_err, max_q_err, max_cvar_err, max_perm_err = 0.0, 0.0, 0.0, 0.0, 0.0
    g = torch.Generator(device=dev)
    g.manual_seed(1414)
    with torch.no_grad():
        for n_c in n_coins_list:
            so = torch.randn((4, n_c, V13_STATE_ODD_DIM), device=dev, generator=g)
            se = torch.rand((4, n_c, V13_STATE_EVEN_DIM), device=dev, generator=g) + 0.1
            so[:, -2:, :] = 0.0
            se[:, -2:, :] = 0.0
            mu_p, rm_p = actor_eval(so, se)
            mu_n, rm_n = actor_eval(-so, se)
            max_mu_err = max(max_mu_err, float((mu_p + mu_n).abs().max().item()))
            max_rm_err = max(max_rm_err, float((rm_p - rm_n).abs().max().item()))
            q_p = critic_eval(so, se)
            q_n = critic_eval(-so, se)
            cv_p = critic_eval.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic_eval.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_err = max(max_q_err, float((q_p - q_n).abs().max().item()))
            max_cvar_err = max(max_cvar_err, float((cv_p - cv_n).abs().max().item()))
            perm = torch.randperm(n_c, device=dev, generator=g)
            mu_perm, _ = actor_eval(so[:, perm], se[:, perm])
            max_perm_err = max(max_perm_err, float((mu_perm - mu_p[:, perm]).abs().max().item()))

    exact = (max_mu_err == 0.0) and (max_rm_err == 0.0) and (max_q_err == 0.0) and (max_cvar_err == 0.0)
    return {
        'mu_sign_odd_max_err': max_mu_err,
        'reg_mult_sign_even_max_err': max_rm_err,
        'q10_sign_even_max_err': max_q_err,
        'cvar_sign_even_max_err': max_cvar_err,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': bool(exact),
    }


@torch.no_grad()
def deterministic_rollout_v14_actor(
    actor: PhysicsFiLMV14Actor,
    eval_env: FastV13CryptoEnv,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfigV14,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Zero-sync deterministic rollout with exact 1.0x funding equity tracking (W4_09) & dw_last_reb."""
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    L = int(t_end) - int(t_start)
    w_out = torch.zeros((L, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_last_reb = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(eval_env.env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(eval_env.env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef)
    gates_acc: list[torch.Tensor] = []
    rm_acc: list[float] = []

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
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_last_reb, eq_dd, port_vol, k)
            mu, reg_mult = actor(s_odd, s_even)
            if record_gates:
                if actor.last_gates is not None:
                    gates_acc.append(actor.last_gates[0])
                if actor.last_reg_mult is not None:
                    rm_acc.append(float(actor.last_reg_mult[0].item()))
            w_exec = project_weights_v14_torch(
                mu, w_prev, alive_t, eval_env.v_eff[t_i], cov_t, eval_env.p_corr[t_i], eval_env.btc_beta[t_i],
                eq_dd, eval_env.X_odd[t_i, :, 3], eval_env.X_odd[t_i, :, 4], eval_env.X_even[t_i, :, 8],
                eval_env.v_ratio[t_i], eval_env.env_cfg,
                brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut, reg_mult=reg_mult, apply_deadband=True,
            )
            dw_last_reb = w_exec - w_prev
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
                w_exec = _project_c0_v14_torch(
                    w_cand, alive_t, max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=float(eval_env.env_cfg.max_net), max_gross=float(eval_env.env_cfg.max_gross), rel_share_cap=0.0,
                )
            else:
                w_exec = w_prev * alive_t

        # W4_09 + W4_17: Exact 1.0x realized funding for live equity/DD tracking!
        dw_abs = torch.abs(w_exec - w_prev) * alive_t
        net_ret = (
            torch.sum(w_exec * eval_env.ret1[t_ret], dim=-1)
            - torch.sum(w_exec * eval_env.funding[t_ret], dim=-1)
            - fee_r * torch.sum(dw_abs, dim=-1)
            - imp_c * torch.sum(eval_env.vol_ref[t_i] * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
        )
        equity = torch.clamp(equity * (1.0 + net_ret), min=0.05)
        peak = torch.maximum(peak, equity)
        w_out[k] = w_exec[0]
        w_prev = w_exec

    info: dict = {}
    if record_gates and gates_acc:
        g_mat = torch.stack(gates_acc, dim=0).cpu().numpy()
        info['gate_mean'] = [round(float(x), 4) for x in g_mat.mean(axis=0)]
        info['gate_std'] = [round(float(x), 4) for x in g_mat.std(axis=0)]
    if record_gates and rm_acc:
        info['reg_mult_mean'] = round(float(np.mean(rm_acc)), 4)
        info['reg_mult_std'] = round(float(np.std(rm_acc)), 4)
    return w_out.cpu().numpy(), info


def train_cvar_shac_v14_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV13,
    cfg: CVaRSHACConfigV14,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: FastV13CryptoEnv | None = None,
    eval_env_cached: FastV13CryptoEnv | None = None,
) -> tuple[PhysicsFiLMV14Actor, EvenQuantileCritic10V14, dict]:
    """V14 GPU CVaR_20%-SHAC with W4_09 physics/autograd fixes & W4_06 3-Window Double-Purged Val-Weighted SWA."""
    enforce_exact_fp32_cuda_v14()
    random.seed(int(seed))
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

    actor = build_v14_actor(cfg, device=dev)
    critic = build_v14_critic(cfg, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    # W4_09: 3-Group Decoupled AdamW & Clipping (odd_core, even_film, router_subheads)
    odd_params, even_params, sub_params = actor.param_groups_v14()
    use_fused = (dev.type == 'cuda')
    opt_a = torch.optim.AdamW(
        [
            {'params': odd_params, 'lr': float(cfg.actor_lr), 'weight_decay': float(cfg.weight_decay)},
            {'params': even_params, 'lr': float(cfg.actor_lr) * float(cfg.even_lr_mult), 'weight_decay': float(cfg.weight_decay)},
            {'params': sub_params, 'lr': float(cfg.actor_lr) * float(cfg.subhead_lr_mult), 'weight_decay': float(cfg.weight_decay)},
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
    if not cfg.hard_mask_price:
        for idx in PRICE_V14_FULL_IDX:
            ch_drop_p[idx] = float(cfg.drop_price_p)
    if not cfg.hard_mask_carry:
        for idx in CARRY_V14_FULL_IDX:
            ch_drop_p[idx] = float(cfg.drop_carry_p)
    if not cfg.hard_mask_crowd:
        for idx in CROWD_V14_IDX:
            ch_drop_p[idx] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    # W4_06: 3 Overlapping GPU SWA Accumulators (early, mid, late)
    n_it = int(cfg.total_iters)
    swa_windows = [
        (int(math.floor(n_it * 0.375)), int(math.floor(n_it * 0.625))),
        (int(math.floor(n_it * 0.5625)), int(math.floor(n_it * 0.8125))),
        (int(math.floor(n_it * 0.75)), n_it),
    ]
    swa_accs: list[dict[str, torch.Tensor] | None] = [None, None, None]
    swa_cnts: list[int] = [0, 0, 0]

    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))

    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)
    c_stride = max(int(cfg.critic_step_stride), 1)

    for it in range(n_it):
        t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)

        # W4_09 FIXED Domain Randomization: cost jitter + REAL cov_t & per-coin v_eff vol jitter!
        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B, device=dev, generator=gen_gpu))
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B, 1), device=dev, generator=gen_gpu))
        vol_mult_coin = torch.exp(-0.10 + 0.20 * torch.rand((B, train_env.N), device=dev, generator=gen_gpu))

        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_last_reb = torch.zeros_like(w_prev)

        # W4_09: Causal DD warm-start prior so dd_q_pen, ulcer_pen, dd_throttle train in realistic OOS regimes!
        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0, 0.08,
        ) * (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)
        rw_state = RewardStateV13(
            equity=1.0 - dd_init,
            peak=torch.ones(B, dtype=torch.float32, device=dev),
            ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev),
            c_scale2_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev),
            hist_ptr=0,
        )

        frac = float(it) / max(float(n_it - 1), 1.0)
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
            cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)  # W4_09 REAL vol jitter!
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step)
            alive_t = train_env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                mu, reg_mult = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)
                if noise_sd > 0.0:
                    eps = torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu)
                    act_raw = mu + eps * noise_sd
                else:
                    act_raw = mu
                w_exec = project_weights_v14_torch(
                    act_raw, w_prev, alive_t, train_env.v_eff[t_obs] * vol_mult_coin, cov_t_jit, train_env.p_corr[t_obs],
                    train_env.btc_beta[t_obs], eq_dd, train_env.X_odd[t_obs, :, 3], train_env.X_odd[t_obs, :, 4],
                    train_env.X_even[t_obs, :, 8], train_env.v_ratio[t_obs], env_cfg,
                    brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut, reg_mult=reg_mult,
                    ema_alpha_override=1.0 if h_step == 0 else None,  # W4_09 warm-start exposure!
                    apply_deadband=(h_step > 0),
                )
                dw_last_reb = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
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
                    w_exec = _project_c0_v14_torch(
                        w_cand, alive_t, max_coin=float(env_cfg.max_coin),
                        max_net=float(env_cfg.max_net), max_gross=float(env_cfg.max_gross), rel_share_cap=0.0,
                    )
                else:
                    w_exec = w_prev * alive_t

            w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
            rew, rw_state = reward_step_v14_torch(
                rw_state, w_exec, w_prev_rew, train_env.ret1[t_ret], train_env.funding[t_ret],
                train_env.vol_ref[t_obs], train_env.v6[t_obs], train_env.btc_beta[t_obs],
                cov_t, alive_t, reward_cfg, cost_mult_b=cost_mult_b,
            )
            traj_rew = traj_rew + discount * rew
            discount *= float(cfg.gamma)
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            w_prev = w_exec

        t_term = torch.clamp(t_starts + H, max=train_env.T - 1)
        eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_term = train_env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_t, s_even_t = train_env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_t, port_vol_t, H)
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
        # W4_09: 3-group independent gradient clipping!
        torch.nn.utils.clip_grad_norm_(odd_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(even_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(sub_params, float(cfg.max_grad_norm))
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
            sel_h = list(range(0, H, c_stride))
            flat_odd = torch.cat([buf_odd[i] for i in sel_h], dim=0)
            flat_even = torch.cat([buf_even[i] for i in sel_h], dim=0)
            flat_targ = torch.cat([q_targets[i] for i in sel_h], dim=0)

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

        with torch.no_grad():
            sd_now = actor.state_dict()
            for wi, (w0, w1) in enumerate(swa_windows):
                if w0 <= it < w1:
                    if swa_accs[wi] is None:
                        swa_accs[wi] = {k: v.detach().float().clone() for k, v in sd_now.items()}
                    else:
                        for k, v in sd_now.items():
                            swa_accs[wi][k].add_(v.detach().float())
                    swa_cnts[wi] += 1

    # W4_06: Inner 3-Window Val-Weighted SWA on exact zero-leakage [split.val_start, split.val_end - 1)!
    val_t0 = int(split.val_start)
    val_t1 = int(split.val_end) - 1  # EXACT 42-bar purge before test_start!
    swa_weights_used = [0.0, 0.0, 1.0]
    valid_wins = [wi for wi in range(3) if swa_accs[wi] is not None and swa_cnts[wi] > 0]
    if bool(cfg.use_val_swa) and len(valid_wins) >= 2 and (val_t1 - val_t0) >= 48:
        cand_sds: list[dict[str, torch.Tensor]] = []
        val_ws: list[np.ndarray] = []
        base_dtypes = {k: v.dtype for k, v in actor.state_dict().items()}
        for wi in valid_wins:
            inv_n = 1.0 / float(swa_cnts[wi])
            sd_w = {k: (v * inv_n).to(dtype=base_dtypes[k]) for k, v in swa_accs[wi].items()}
            cand_sds.append(sd_w)
            actor.load_state_dict(sd_w)
            wv, _ = deterministic_rollout_v14_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
            val_ws.append(wv)
        vm = eval_val_r6_metrics_batch(
            np.stack(val_ws, axis=0), eval_bundle, split.val_start, split.val_end,
            fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        j_w = vm['J']
        p_sm = np.exp((j_w - np.max(j_w)) / 2.0)
        p_sm = p_sm / np.maximum(np.sum(p_sm), 1e-12)
        p_w = 0.85 * p_sm + 0.15 / float(len(valid_wins))
        blended_sd: dict[str, torch.Tensor] = {}
        for k in base_dtypes:
            acc_t = sum(float(p_w[i]) * cand_sds[i][k].float() for i in range(len(valid_wins)))
            blended_sd[k] = acc_t.to(dtype=base_dtypes[k])
        actor.load_state_dict(blended_sd)
        swa_weights_used = [round(float(p_w[valid_wins.index(wi)]), 4) if wi in valid_wins else 0.0 for wi in range(3)]
    elif swa_accs[2] is not None and swa_cnts[2] > 0:
        inv_n = 1.0 / float(swa_cnts[2])
        actor.load_state_dict({k: (v * inv_n).to(dtype=actor.state_dict()[k].dtype) for k, v in swa_accs[2].items()})

    # Final double-purged val rollout (strictly <= val_end - 1) & OOS test rollout
    w_val_oos: np.ndarray | None = None
    val_summary: dict | None = None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_v14_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
        vm_f = eval_val_r6_metrics_batch(
            w_val_oos[None, :, :], eval_bundle, split.val_start, split.val_end,
            fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {
            'sr1': round(float(vm_f['sr1'][0]), 4),
            'sr2': round(float(vm_f['sr2'][0]), 4),
            'r6_sr': round(float(vm_f['r6_sr'][0]), 4),
            'calmar2': round(float(vm_f['calmar2'][0]), 4),
            'J': round(float(vm_f['J'][0]), 4),
        }

    w_test_oos, roll_info = deterministic_rollout_v14_actor(
        actor, eval_env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    flog = {
        'refit': split.refit,
        'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'gate_mean': roll_info.get('gate_mean'),
        'gate_std': roll_info.get('gate_std'),
        'reg_mult_mean': roll_info.get('reg_mult_mean'),
        'reg_mult_std': roll_info.get('reg_mult_std'),
        'swa_weights': swa_weights_used,
        'val_metrics': val_summary,
        'w_val_oos': w_val_oos,
        'w_test_oos': w_test_oos,
    }
    return actor, critic, flog
