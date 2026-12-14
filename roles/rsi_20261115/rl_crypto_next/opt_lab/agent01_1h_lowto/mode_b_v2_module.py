"""Mode B v2: Low-Turnover, Cost-Aware 1-Hour RL Architecture (Colab L4/T4 GPU Ready).

Designed strictly from pre-2024 1h feature autocorrelation physics & Mode B v1 (`H1_Fam1` / `H1_Fam2`) forensics:
  1. Macro-24h Anchor + Bounded 1h Micro Residual Actor (`ModeBV2MacroMicroActor`):
     - Dynamically partitions `odd_names` strictly by syntactic horizon tag (ZERO hardcoded indices, ZERO OOS peeking!):
       * Macro Anchor (`>= 24h` horizon): persistent `macro_price`, `macro_carry`, `macro_crowd` processed via
         exact `0.00e+00` FP32 Stream-RMS-Locked Bipartite N-Invariant Simplex Router.
       * Micro 1h Residual (`< 24h` horizon): amplitude-bounded (`<= micro_residual_cap`, gated by sign-even context)
         1h timing/impulse residual that can refine entry/exit without overriding macro conviction or chasing 1h noise.
     - Outputs a strictly sign-even contextual deadzone multiplier `tau_mult in [0.65, 1.35]`.
  2. Differentiable Active-Set L1 Proximal No-Trade Layer (`differentiable_l1_prox_step_torch`):
     - Exact Davis-Norman / Garleanu-Pedersen L1 soft-thresholding (`dw * relu(|dw| - tau) / (|dw| + 1e-12)`):
       * Bit-exact `0.00e+00` FP32 sign-odd equivariance and exact `0.0` trade inside no-trade band.
       * Hybrid STE gradient (`0.85` exact subgradient + `0.15` smooth sigmoid surrogate) prevents dead neurons.
       * Active-set zero-centering demeans ONLY traded coins (`|dw| > 0`) so frozen coins stay at `0.00` turnover!
       * Lazy C0 guard invokes full `_project_c0_v15_zc_torch` only when C0 bounds / `rel_share_cap` are actually breached.
  3. Emergency-Only Inter-Rebalance SqueezeBrake (`inter_reb_squeeze_thresh=0.55`):
     - Eliminates the `20.9%` non-rebalance turnover leak caused by v1's `0.18` trigger + unconditional re-centering.
  4. Warm-Start Steady-State Training Trajectory (`h_step=0` no-grad warm-start from `t_starts - reb`):
     - Eliminates the v1 `h_step=0` free-entry exploit so every rebalance pays real steady-state fees & L1 deadzone!
  5. Multi-Day Horizon (`H=72h/96h`), Slow Macro Cadence (`reb=12h/24h` or pre-funding `hour%8==6`),
     Stronger Turnover Cost Reward (`w_cost_extra=2.2..2.5` + explicit quadratic TO budget penalty + cost curriculum).
  6. Hard Invariants Enforced Everywhere:
     - `allow_tf32 = False` (matmul & cuDNN), `0.00e+00` FP32 odd actor & even critic, `< 1e-5` perm equivariance,
       `0.00e+00` 168-bar future-poison causal invariance, strict stream sealing, and Hard C0 compliance on every bar.
"""
from __future__ import annotations

import copy
import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    PORT_EVEN_DIM,
    PORT_ODD_DIM,
    CryptoFoldSplit,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    DEFAULT_FEE_RATE_1H,
    DEFAULT_IMPACT_COEF_1H,
    CVaR1HCritic,
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    StreamSpec1H,
    _compute_1h_squeeze_trigger_torch,
    eval_val_r6_metrics_batch_1h,
    resolve_1h_stream_spec,
    simplex_gate_entropy_loss_1h,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    _foreach_polyak,
    quantile_huber_loss_v13,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    BipartiteNInvariantRouterV15,
    _project_c0_v15_zc_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v24_defensive import (
    cap_ex_ante_risk_share_torch,
    compute_vol_cluster_defensive_mult_torch,
)


# ==============================================================================
# 1. Dynamic Macro (>=24h) vs Micro (<24h) Horizon Partitioning (ZERO Hardcoding!)
# ==============================================================================
_FAST_OVERRIDE_TOKENS = ('vel', 'z168h', 'pre_settle', 'ret1h', 'rev3h', 'vwap', 'mom3h', 'mom6h', 'mom12h', 'taker1h', 'taker6h', 'prem1h', 'prem6h')


def _is_macro_channel(name: str) -> bool:
    """Purely syntactic time-scale classification (zero OOS peeking): >=24h persistent state vs <24h impulse."""
    nl = name.lower()
    if nl.startswith('k_'):
        # All 4h-lagged positioning channels are persistent macro crowd state
        return True
    if any(tok in nl for tok in _FAST_OVERRIDE_TOKENS):
        return False
    if nl == 'c_fund_last':
        return True
    horizons = [int(m) for m in re.findall(r'(\d+)h', nl)]
    return bool(horizons) and max(horizons) >= 24


@dataclass(frozen=True)
class StreamSpec1HV2:
    """Dynamic Macro-Anchor vs Micro-1h-Residual channel spec derived purely from channel names."""

    base: StreamSpec1H
    macro_price_idx: tuple[int, ...]
    macro_carry_fund_idx: tuple[int, ...]
    macro_carry_basis_idx: tuple[int, ...]
    macro_carry_full_idx: tuple[int, ...]
    macro_crowd_idx: tuple[int, ...]
    micro_price_idx: tuple[int, ...]
    micro_carry_fund_idx: tuple[int, ...]
    micro_carry_basis_idx: tuple[int, ...]
    micro_carry_full_idx: tuple[int, ...]


def resolve_1h_v2_stream_spec(odd_names: Sequence[str], even_names: Sequence[str]) -> StreamSpec1HV2:
    """Partition 1h odd channels cleanly into Macro (>=24h) anchor streams and Micro (<24h) residual streams."""
    base = resolve_1h_stream_spec(odd_names, even_names)
    onames = [str(x) for x in odd_names]

    macro_p = tuple(i for i in base.price_idx if _is_macro_channel(onames[i]))
    micro_p = tuple(i for i in base.price_idx if i not in macro_p)
    if not macro_p:
        macro_p = base.price_idx

    macro_cf = tuple(i for i in base.carry_fund_idx if _is_macro_channel(onames[i]))
    micro_cf = tuple(i for i in base.carry_fund_idx if i not in macro_cf)

    macro_cb = tuple(i for i in base.carry_basis_idx if _is_macro_channel(onames[i]))
    micro_cb = tuple(i for i in base.carry_basis_idx if i not in macro_cb)

    macro_c = tuple(i for i in base.carry_full_idx if _is_macro_channel(onames[i]))
    micro_c = tuple(i for i in base.carry_full_idx if i not in macro_c)
    if not macro_c:
        macro_c = base.carry_full_idx

    return StreamSpec1HV2(
        base=base,
        macro_price_idx=macro_p,
        macro_carry_fund_idx=macro_cf if macro_cf else base.carry_fund_idx,
        macro_carry_basis_idx=macro_cb if macro_cb else base.carry_basis_idx,
        macro_carry_full_idx=macro_c,
        macro_crowd_idx=base.crowd_idx,
        micro_price_idx=micro_p,
        micro_carry_fund_idx=micro_cf,
        micro_carry_basis_idx=micro_cb,
        micro_carry_full_idx=micro_c,
    )


# ==============================================================================
# 2. Exact 0.00e+00 FP32 Odd-Symmetric Macro-24h Anchor + Bounded 1h Micro Actor
# ==============================================================================
class ModeBV2MacroMicroActor(nn.Module):
    """Bit-Exact 0.00e+00 FP32 Odd-Symmetric Macro-24h Anchor + Bounded 1h Micro Residual Actor.

    Forward returns `(mu, tau_mult)` where:
      - `mu`: `[B, N]` strictly sign-odd zero-centered alpha score (`||mu(-X) + mu(X)||_inf == 0.0`).
      - `tau_mult`: `[B, N]` strictly sign-even contextual no-trade deadzone multiplier in `[0.65, 1.35]`.
    """

    def __init__(
        self,
        odd_names: Sequence[str],
        even_names: Sequence[str],
        *,
        d_model: int = 64,
        d_micro: int = 24,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
        tau_gate: float = 0.50,
        stream_target_rms: float = 0.35,
        carry_mode: str = 'full',          # 'full' | 'basis_only' | 'fund_only'
        hard_mask_price: bool = False,
        hard_mask_carry: bool = False,
        hard_mask_crowd: bool = False,
        hard_mask_micro: bool = False,
        odd_skip_scale: float = 0.25,
        router_scale: float = 0.35,
        micro_residual_cap: float = 0.18,
        learn_deadzone_gate: bool = True,
        min_price_share: float = 0.0,
    ) -> None:
        super().__init__()
        self.v2_spec = resolve_1h_v2_stream_spec(odd_names, even_names)
        self.stream_spec = self.v2_spec.base
        self.odd_dim = self.stream_spec.state_odd_dim
        self.even_dim = self.stream_spec.state_even_dim
        self.carry_mode = str(carry_mode)
        self.hard_mask_price = bool(hard_mask_price)
        self.hard_mask_carry = bool(hard_mask_carry)
        self.hard_mask_crowd = bool(hard_mask_crowd)
        self.hard_mask_micro = bool(hard_mask_micro)
        self.tau_gate = float(tau_gate)
        self.stream_target_rms = float(stream_target_rms)
        self.odd_skip_scale = float(odd_skip_scale)
        self.router_scale = float(router_scale)
        self.micro_residual_cap = float(max(micro_residual_cap, 0.0))
        self.learn_deadzone_gate = bool(learn_deadzone_gate)
        self.min_price_share = float(max(min(min_price_share, 0.70), 0.0))

        # Resolve macro streams respecting carry_mode
        mp_idx = self.v2_spec.macro_price_idx
        if self.carry_mode == 'basis_only':
            mc_idx = self.v2_spec.macro_carry_basis_idx
            mic_c_idx = self.v2_spec.micro_carry_basis_idx
        elif self.carry_mode == 'fund_only':
            mc_idx = self.v2_spec.macro_carry_fund_idx
            mic_c_idx = self.v2_spec.micro_carry_fund_idx
        else:
            mc_idx = self.v2_spec.macro_carry_full_idx
            mic_c_idx = self.v2_spec.micro_carry_full_idx
        mk_idx = self.v2_spec.macro_crowd_idx

        # Micro residual channels strictly respect stream seals!
        micro_list: list[int] = []
        micro_is_carry: list[float] = []
        if not self.hard_mask_price:
            micro_list.extend(self.v2_spec.micro_price_idx)
            micro_is_carry.extend([0.0] * len(self.v2_spec.micro_price_idx))
        if not self.hard_mask_carry:
            micro_list.extend(mic_c_idx)
            micro_is_carry.extend([1.0] * len(mic_c_idx))
        self._has_micro_channels = (len(micro_list) > 0) and (not self.hard_mask_micro) and (self.micro_residual_cap > 0.0)
        if not micro_list:
            # Dummy index placeholder; masked to zero when _has_micro_channels is False
            micro_list = [0]
            micro_is_carry = [0.0]

        # Expose full active stream indices (used for channel dropout in trainer)
        full_p = self.stream_spec.price_idx
        full_c = (
            self.stream_spec.carry_basis_idx
            if self.carry_mode == 'basis_only'
            else (self.stream_spec.carry_fund_idx if self.carry_mode == 'fund_only' else self.stream_spec.carry_full_idx)
        )
        self.register_buffer('idx_price', torch.tensor(full_p, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(full_c, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(mk_idx, dtype=torch.long), persistent=False)

        self.register_buffer('idx_macro_price', torch.tensor(mp_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_macro_carry', torch.tensor(mc_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_macro_crowd', torch.tensor(mk_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_micro', torch.tensor(micro_list, dtype=torch.long), persistent=False)
        self.register_buffer('micro_is_carry_mask', torch.tensor(micro_is_carry, dtype=torch.float32).view(1, 1, -1), persistent=False)
        self.register_buffer('idx_port_odd', torch.tensor(self.stream_spec.port_odd_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(self.stream_spec.even_xs_idx, dtype=torch.long), persistent=False)

        # Strict even-channel sealing matching hard_mask_carry & hard_mask_crowd
        even_mask = torch.ones(self.even_dim, dtype=torch.float32)
        if self.hard_mask_carry:
            for ch in self.stream_spec.even_carry_idx:
                if ch < self.even_dim:
                    even_mask[ch] = 0.0
        if self.hard_mask_crowd:
            for ch in self.stream_spec.even_crowd_idx:
                if ch < self.even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        # Strictly zero-bias linear encoders on all odd paths (Macro Anchor)
        self.enc_macro_price = nn.Linear(len(mp_idx), d_model, bias=False)
        self.enc_macro_carry = nn.Linear(len(mc_idx), d_model, bias=False)
        self.enc_macro_crowd = nn.Linear(len(mk_idx), d_model, bias=False)

        # Bounded Micro 1h Residual Encoder (zero-bias odd path!)
        self.enc_micro = nn.Linear(len(micro_list), d_micro, bias=False)
        self.micro_mid = nn.Linear(d_micro, d_micro, bias=False)
        self.micro_head = nn.Linear(d_micro, 1, bias=False)

        # Even context encoder
        self.even_enc = nn.Sequential(
            nn.Linear(self.even_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.coll_glob_proj = nn.Sequential(nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh())

        reg_in = self.even_dim + len(self.stream_spec.even_xs_idx)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(nn.Linear(reg_in + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        self.film_coin = nn.Linear(d_model + 16, 3, bias=False)
        self.carry_brake = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.film_mid = nn.Linear(d_model + 16, d_model, bias=True)

        self.router = BipartiteNInvariantRouterV15(
            d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine
        )
        self.odd_mid = nn.Linear(d_model, d_model, bias=False)
        self.mu_head = nn.Linear(d_model, 1, bias=False)
        self.mu_skip = nn.Linear(d_model, 1, bias=False)

        self.inert_odd = nn.Linear(PORT_ODD_DIM, 1, bias=False)
        self.inert_gate = nn.Sequential(nn.Linear(d_model + 16, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, 1))
        self.gain_head = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        # Micro residual confidence gate & sign-even contextual deadzone multiplier head
        self.micro_gate = nn.Sequential(nn.Linear(d_model + 16, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, 1))
        self.deadzone_head = nn.Sequential(nn.Linear(d_model + 16, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, 1))

        self.last_gates: torch.Tensor | None = None
        self.last_simplex_w: torch.Tensor | None = None
        self.last_avail_mask: torch.Tensor | None = None
        self.last_micro_mu: torch.Tensor | None = None
        self.last_micro_ratio_t: torch.Tensor | None = None

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (
                self.mu_head, self.mu_skip, self.inert_odd, self.micro_head,
                self.router.proj_coarse, self.router.proj_fine, self.router.out_proj,
                self.carry_brake[-1], self.deadzone_head[-1],
            ):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)
        _ortho_init(self.carry_brake[-1], gain=1.2)
        _ortho_init(self.mu_head, gain=0.45)
        _ortho_init(self.mu_skip, gain=0.22)
        _ortho_init(self.micro_head, gain=0.18)
        # Initialize micro_gate biased conservatively low (~0.27) so macro anchor dominates early!
        nn.init.constant_(self.micro_gate[-1].bias, -1.0)
        nn.init.zeros_(self.deadzone_head[-1].weight)
        nn.init.zeros_(self.deadzone_head[-1].bias)
        nn.init.constant_(self.inert_odd.weight, 0.08)

    def param_groups_1h(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        odd_mods = (
            self.enc_macro_price, self.enc_macro_carry, self.enc_macro_crowd,
            self.enc_micro, self.micro_mid, self.micro_head,
            self.odd_mid, self.mu_head, self.mu_skip, self.inert_odd,
        )
        sub_mods = (
            self.router, self.carry_brake, self.inert_gate, self.gain_head,
            self.micro_gate, self.deadzone_head, self.coll_glob_proj, self.coll_coin_proj,
        )
        odd_p = [p for m in odd_mods for p in m.parameters()]
        sub_p = [p for m in sub_mods for p in m.parameters()]
        used_ids = {id(p) for p in odd_p} | {id(p) for p in sub_p}
        even_p = [p for p in self.parameters() if id(p) not in used_ids]
        return odd_p, even_p, sub_p

    def _sym_rms_lock(self, h_pos: torch.Tensor, h_neg: torch.Tensor, mask_bn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact 0.00e+00 FP32 symmetric cross-sectional Stream-RMS-Lock."""
        m3 = mask_bn.unsqueeze(-1)
        denom = (mask_bn.sum(dim=1, keepdim=True).clamp(min=1.0) * float(h_pos.shape[-1])).unsqueeze(-1)
        e_sym = 0.5 * ((h_pos * h_pos * m3).sum(dim=(1, 2), keepdim=True) + (h_neg * h_neg * m3).sum(dim=(1, 2), keepdim=True)) / denom
        rms = torch.sqrt(e_sym + 1e-12).clamp(min=0.015)
        scale = float(self.stream_target_rms) / rms
        return (h_pos * scale) * m3, (h_neg * scale) * m3

    def _compute_macro_streams_locked(
        self,
        s_odd: torch.Tensor,
        alive: torch.Tensor,
        carry_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = s_odd.shape[0], s_odd.shape[1]
        D = self.enc_macro_price.out_features
        z0 = torch.zeros((B, N, D), dtype=s_odd.dtype, device=s_odd.device)

        if self.hard_mask_price:
            hp_p, hp_n, mp = z0, z0, torch.zeros_like(alive)
        else:
            xp = s_odd.index_select(-1, self.idx_macro_price)
            hp_p, hp_n = self._sym_rms_lock(torch.tanh(self.enc_macro_price(xp)), torch.tanh(self.enc_macro_price(-xp)), alive)
            mp = alive

        if self.hard_mask_carry:
            hc_p, hc_n, mc = z0, z0, torch.zeros_like(alive)
        else:
            xc = s_odd.index_select(-1, self.idx_macro_carry)
            mc = alive * carry_scale.squeeze(-1)
            hc_p, hc_n = self._sym_rms_lock(
                torch.tanh(self.enc_macro_carry(xc)) * carry_scale,
                torch.tanh(self.enc_macro_carry(-xc)) * carry_scale,
                mc,
            )

        if self.hard_mask_crowd:
            hk_p, hk_n, mk = z0, z0, torch.zeros_like(alive)
        else:
            xk = s_odd.index_select(-1, self.idx_macro_crowd)
            k_avail = (xk.abs().sum(dim=-1) > 1e-8).to(s_odd.dtype)
            mk = alive * k_avail
            hk_p, hk_n = self._sym_rms_lock(torch.tanh(self.enc_macro_crowd(xk)), torch.tanh(self.enc_macro_crowd(-xk)), mk)

        avail_3 = torch.stack([mp, mc, mk], dim=-1)
        return hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3

    def _raw_macro_odd_branch(
        self, h_p, h_c, h_k, p_port_odd, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_mix = (w_simp[..., 0:1] * h_p + w_simp[..., 1:2] * h_c + w_simp[..., 2:3] * h_k) * af
        if self.router_scale > 0.0:
            h_r = self.router.forward_with_cache(h_mix, alive, ac_g, ac_s, af_g, af_s, rg)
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
        micro_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        se_masked = s_even * self.even_stream_mask
        alive = (se_masked.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        se_clean = se_masked * af
        h_even = self.even_enc(se_clean) * af
        ac_g, ac_s, af_g, af_s, rg = self.router.precompute_even(h_even, alive)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3 = self._compute_macro_streams_locked(s_odd, alive, carry_scale)

        def _sym_cos(a_p: torch.Tensor, b_p: torch.Tensor, a_n: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
            np_ = torch.sqrt((a_p * a_p).sum(dim=-1) + 1e-12) * torch.sqrt((b_p * b_p).sum(dim=-1) + 1e-12)
            nn_ = torch.sqrt((a_n * a_n).sum(dim=-1) + 1e-12) * torch.sqrt((b_n * b_n).sum(dim=-1) + 1e-12)
            return (0.5 * ((a_p * b_p).sum(dim=-1) / np_ + (a_n * b_n).sum(dim=-1) / nn_) * alive).detach()

        coll_coin = torch.stack([
            _sym_cos(hp_p, hc_p, hp_n, hc_n),
            _sym_cos(hp_p, hk_p, hp_n, hk_n),
            _sym_cos(hc_p, hk_p, hc_n, hk_n),
        ], dim=-1)
        coll_glob = (coll_coin * af).sum(dim=1) / n_alive
        ce_glob = self.coll_glob_proj(coll_glob * 5.0)
        ce_coin = self.coll_coin_proj(coll_coin * 5.0) * af

        s_mean = se_clean.sum(dim=1) / n_alive
        s_xs = se_clean.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-12) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        even_ctx = torch.cat([h_even, ce_coin], dim=-1)
        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))
        l_coin = self.film_coin(even_ctx)
        c_pen = torch.relu(self.carry_brake(even_ctx)) * 1.5
        logits = (l_glob.unsqueeze(1) + l_coin) / self.tau_gate
        logits = logits - torch.cat([torch.zeros_like(c_pen), c_pen, torch.zeros_like(c_pen)], dim=-1)
        any_av = (avail_3.sum(dim=-1, keepdim=True) > 0.5)
        big_neg = torch.finfo(s_odd.dtype).min / 4.0
        masked_logits = logits.masked_fill((avail_3 < 0.5) & any_av, big_neg)
        w_simp = torch.softmax(masked_logits, dim=-1) * avail_3 * af
        # Mode B v2.4 anti-squeeze Price anchor floor: prevents 3-stream actors from hiding 82% in Crowd+Carry!
        if self.min_price_share > 0.0 and not self.hard_mask_price:
            is_multi = (avail_3.sum(dim=-1, keepdim=True) > 1.5) & (avail_3[..., 0:1] > 0.5)
            p_unit = torch.cat(
                [avail_3[..., 0:1], torch.zeros_like(avail_3[..., 1:2]), torch.zeros_like(avail_3[..., 2:3])],
                dim=-1,
            )
            w_floor = ((1.0 - self.min_price_share) * w_simp + self.min_price_share * p_unit) * avail_3 * af
            w_simp = torch.where(is_multi, w_floor, w_simp)

        gamma_mid = 2.0 * torch.sigmoid(self.film_mid(even_ctx))
        g_inert = torch.sigmoid(self.inert_gate(even_ctx) - 0.5)

        self.last_simplex_w = w_simp
        self.last_avail_mask = avail_3
        g_avg_coin = (w_simp * af).sum(dim=1) / n_alive
        self.last_gates = (g_avg_coin / g_avg_coin.sum(dim=-1, keepdim=True).clamp(min=1e-6)).detach()

        p_port_pos = s_odd.index_select(-1, self.idx_port_odd)
        raw_pos = self._raw_macro_odd_branch(hp_p, hc_p, hk_p, p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)
        raw_neg = self._raw_macro_odd_branch(hp_n, hc_n, hk_n, -p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)
        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        mu_macro = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu_macro = (mu_macro - (mu_macro.sum(dim=-1, keepdim=True) / n_alive)) * alive

        # Bounded, bit-exact 0.00e+00 sign-odd 1h Micro Residual Head (supports Macro-Anchor warmup via micro_scale!)
        eff_micro_cap = float(self.micro_residual_cap) * float(max(min(micro_scale, 1.0), 0.0))
        if self._has_micro_channels and eff_micro_cap > 0.0:
            x_mic = s_odd.index_select(-1, self.idx_micro)
            # Precisely mask ONLY micro carry channels when drop_carry_mask is active during training!
            if drop_carry_mask is not None and not self.hard_mask_carry:
                dm3 = drop_carry_mask.to(s_odd.dtype).view(-1, 1, 1)
                x_mic = x_mic * (1.0 - dm3 * self.micro_is_carry_mask)
            hm_p, hm_n = self._sym_rms_lock(
                torch.tanh(self.enc_micro(x_mic)),
                torch.tanh(self.enc_micro(-x_mic)),
                alive,
            )
            rm_p = self.micro_head(torch.tanh(self.micro_mid(hm_p))).squeeze(-1)
            rm_n = self.micro_head(torch.tanh(self.micro_mid(hm_n))).squeeze(-1)
            g_micro = torch.sigmoid(self.micro_gate(even_ctx)).squeeze(-1) * alive
            mu_micro_raw = eff_micro_cap * g_micro * torch.tanh(0.5 * (rm_p - rm_n)) * alive
            mu_micro = (mu_micro_raw - (mu_micro_raw.sum(dim=-1, keepdim=True) / n_alive)) * alive
        else:
            mu_micro = torch.zeros_like(mu_macro)

        self.last_micro_mu = mu_micro
        # Zero-sync device tensor (NO .item() inside GPU hot loop!)
        m_rms_t = torch.sqrt((mu_macro.detach() ** 2).mean() + 1e-12)
        u_rms_t = torch.sqrt((mu_micro.detach() ** 2).mean() + 1e-12)
        self.last_micro_ratio_t = u_rms_t / m_rms_t.clamp(min=1e-6)

        mu = (mu_macro + mu_micro) * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive

        if self.learn_deadzone_gate:
            tau_mult = (0.65 + 0.70 * torch.sigmoid(self.deadzone_head(even_ctx)).squeeze(-1)) * alive + (1.0 - alive)
        else:
            tau_mult = torch.ones_like(mu)
        return mu, tau_mult


# ==============================================================================
# 3. Differentiable Active-Set L1 Proximal No-Trade Layer (0.00e+00 Sign-Odd!)
# ==============================================================================
def differentiable_l1_prox_step_torch(
    w_target: torch.Tensor,
    w_prev: torch.Tensor,
    alive_f: torch.Tensor,
    tau_eff: torch.Tensor,
    *,
    is_sq_cover: torch.Tensor | None = None,
    alpha_eff: torch.Tensor | float = 0.40,
    active_set_zc: bool = True,
    ste_smooth_mix: float = 0.15,
    firm_upper_mult: float | None = None,
) -> torch.Tensor:
    """Bit-Exact 0.00e+00 FP32 Sign-Odd Differentiable Active-Set L1 / Firm Proximal Trade-Throttling Layer.

    Forward value:
      - Standard L1 (`firm_upper_mult=None`): `dw * relu(|dw| - tau) / (|dw| + 1e-12)`
      - Unbiased Firm/SCAD (`firm_upper_mult > 1`): `0.0` for `|dw| <= tau`, linear ramp on `(tau, g*tau)`,
        and exact unbiased `1.0 * dw` for `|dw| >= g*tau` — eliminates gross-crushing shrinkage & regime exit lag!
      Active-set zero-centering demeans ONLY active traded coins (`|dw_prox| > 0`) when >=2 coins trade,
      so frozen coins inside the no-trade zone incur EXACT 0.00 turnover!
    """
    dw = (w_target - w_prev) * alive_f
    abs_dw = torch.abs(dw)
    tau_safe = torch.clamp(tau_eff, min=0.0) * alive_f

    if is_sq_cover is not None:
        tau_use = torch.where(is_sq_cover, torch.zeros_like(tau_safe), tau_safe)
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
        # Exact L1 proximal soft-thresholding: (-dw) * shrink(|-dw|) == -(dw * shrink(|dw|)) bit-exact in FP32!
        shrink_exact = torch.relu(abs_dw - tau_use) / (abs_dw + 1e-12)
    dw_hard = dw * shrink_exact * alive_f

    if float(ste_smooth_mix) > 0.0 and torch.is_grad_enabled():
        sharp = 0.25 * tau_use + 1e-5
        shrink_soft = torch.sigmoid((abs_dw - tau_use) / sharp)
        dw_soft = dw * shrink_soft * alive_f
        dw_grad = (1.0 - float(ste_smooth_mix)) * dw_hard + float(ste_smooth_mix) * dw_soft
        dw_prox = dw_hard.detach() + (dw_grad - dw_grad.detach())
    else:
        dw_prox = dw_hard

    # Active-set zero-centering: only demean coins with nonzero trade so frozen coins have 0.00 churn!
    if active_set_zc:
        act = ((torch.abs(dw_hard.detach()) > 1e-12) & (alive_f > 0.5)).to(dw.dtype)
        n_act = act.sum(dim=-1, keepdim=True)
        has_pair = (n_act >= 2.0).to(dw.dtype)
        mean_act = (dw_prox * act).sum(dim=-1, keepdim=True) / n_act.clamp(min=1.0)
        dw_exec = (dw_prox - mean_act * act) * act * has_pair
    else:
        dw_exec = dw_prox

    return (w_prev + alpha_eff * dw_exec) * alive_f


def _compute_1h_extreme_tail_trigger_torch(
    w_ref: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    *,
    vr_thresh: float = 2.40,
    opp24_thresh: float = 0.70,
    opp6_thresh: float = 0.80,
) -> torch.Tensor:
    """Strictly sign-even EXTREME-TAIL off-rebalance squeeze trigger (<2.5% of 1h bars vs v1's 43.75%!).

    Requires BOTH severe adverse price move AND extreme 6h/168h volatility burst (`v_ratio > 2.4`).
    """
    sgn = torch.sign(w_ref.detach())
    opp24 = torch.relu(-sgn * mom24_t)
    opp6 = torch.relu(-sgn * mom6_t)
    oi_p = torch.clamp(oi_d24_t, 0.0, 1.0)
    t_sq = (
        torch.clamp((opp24 - float(opp24_thresh)) / 0.25, 0.0, 1.0)
        * torch.clamp((v_ratio_t - float(vr_thresh)) / 0.60, 0.0, 1.0)
        * torch.clamp(0.5 + oi_p, 0.0, 1.0)
    )
    t_cr = (
        torch.clamp((opp6 - float(opp6_thresh)) / 0.20, 0.0, 1.0)
        * torch.clamp((v_ratio_t - (float(vr_thresh) + 0.30)) / 0.60, 0.0, 1.0)
    )
    return torch.maximum(t_sq, t_cr)


def project_weights_1h_v2_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    vol_ref: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    mkt_beta_t: torch.Tensor,
    eq_dd: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: 'EnvConfig1HV2',
    *,
    tau_mult: torch.Tensor | None = None,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.80,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
    deadband_scale_curric: float = 1.0,
) -> torch.Tensor:
    """Mode B v2 Differentiable C0 Projection with Active-Set L1 Proximal No-Trade Layer & Lazy C0 Guard."""
    alive_f = (alive > 0.5).to(score.dtype)
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    a_c = score * alive_f
    if cfg.zero_center:
        a_c = a_c - (a_c.sum(dim=-1, keepdim=True) / n_alive) * alive_f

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
        bt = (mkt_beta_t - (mkt_beta_t * alive_f).sum(dim=-1, keepdim=True) / n_alive) * alive_f
        bt_dot = (w_risk * bt).sum(dim=-1, keepdim=True)
        bt_norm2 = (bt * bt).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_risk = (w_risk - float(beta_neut) * (bt_dot / bt_norm2) * bt) * alive_f
        if cfg.zero_center:
            w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    var_p = torch.einsum('bi,bij,bj->b', w_risk, cov_t, w_risk)
    vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
    dd_scale = torch.clamp(
        1.0 - torch.relu(eq_dd - float(cfg.dd_throttle_start)) * float(cfg.dd_throttle_slope),
        min=float(cfg.dd_throttle_floor),
        max=1.0,
    )
    mkt_s = m_mkt_t if m_mkt_t is not None else torch.ones_like(dd_scale)
    if bool(cfg.cap_mkt_mult_at_one):
        mkt_s = torch.clamp(mkt_s, max=1.0)
    if float(cfg.vol_cluster_cap_th) > 0.0:
        vc_mult = compute_vol_cluster_defensive_mult_torch(
            v_ratio_t,
            alive_f,
            th=float(cfg.vol_cluster_cap_th),
            convex_k=float(cfg.vol_cluster_cap_k),
            floor=float(cfg.vol_cluster_floor),
        )
        mkt_s = mkt_s * vc_mult
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate * mkt_s
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

    if float(cfg.max_risk_share_cap) > 0.0:
        w_target = cap_ex_ante_risk_share_torch(
            w_target,
            alive_f,
            vol_ref,
            vol_ref * v_ratio_t.clamp(min=0.1),
            max_risk_share=float(cfg.max_risk_share_cap),
            n_iters=3,
            zero_center=bool(cfg.zero_center),
        )

    trig = _compute_1h_squeeze_trigger_torch(w_target, mom6_t, mom24_t, oi_d24_t, v_ratio_t)
    if float(brake_strength) > 0.0:
        w_target = w_target * (1.0 - float(brake_strength) * trig) * alive_f
        if cfg.zero_center:
            w_target = (w_target - (w_target.sum(dim=-1, keepdim=True) / n_alive)) * alive_f

    alpha = float(ema_alpha_override) if ema_alpha_override is not None else float(cfg.ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    is_sq_cover = (trig > 0.25) & (torch.abs(w_target.detach()) < torch.abs(w_prev.detach()))
    alpha_eff = torch.where(is_sq_cover, torch.full_like(w_target, a_cov), torch.full_like(w_target, alpha))

    if apply_deadband and (float(cfg.deadband) > 0.0 or float(cfg.vol_db_mult) > 0.0 or float(cfg.rel_gross_db) > 0.0) and ema_alpha_override is None:
        # Strictly sign-even scale-invariant L1 deadband: fixed floor + vol-adaptive + gross-proportional!
        gross_ref = torch.maximum(
            torch.abs(w_prev.detach()).sum(dim=-1, keepdim=True),
            torch.abs(w_target.detach()).sum(dim=-1, keepdim=True),
        )
        tau_base = (
            float(cfg.deadband) * (16.0 / n_alive)
            + float(cfg.vol_db_mult) * torch.clamp(vol_ref, min=0.002)
            + float(cfg.rel_gross_db) * (gross_ref / n_alive)
        )
        if tau_mult is not None:
            tau_eff = tau_base * tau_mult * float(deadband_scale_curric)
        else:
            tau_eff = tau_base * float(deadband_scale_curric)
        w = differentiable_l1_prox_step_torch(
            w_target,
            w_prev,
            alive_f,
            tau_eff,
            is_sq_cover=is_sq_cover,
            alpha_eff=alpha_eff,
            active_set_zc=bool(cfg.active_set_zc),
            ste_smooth_mix=float(cfg.ste_smooth_mix),
            firm_upper_mult=cfg.firm_upper_mult,
        )
    else:
        w = (alpha_eff * w_target + (1.0 - alpha_eff) * w_prev) * alive_f

    # Lazy Hard-C0 Guard: preserves exact 0.00 turnover on no-trade coins if already C0-feasible!
    eff_net = float(cfg.max_net) if cfg.zero_center else 0.50
    w_proj = _project_c0_v15_zc_torch(
        w,
        alive_f,
        max_coin=float(cfg.max_coin),
        max_net=eff_net,
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
        zero_center=bool(cfg.zero_center),
    )
    if apply_deadband and bool(cfg.lazy_c0_guard):
        gross_cur = torch.abs(w).sum(dim=-1, keepdim=True)
        net_cur = torch.abs(w.sum(dim=-1, keepdim=True))
        max_c_cur = torch.abs(w).max(dim=-1, keepdim=True).values
        rel_ok = torch.ones_like(gross_cur, dtype=torch.bool)
        if float(rel_share_cap) > 0.0:
            cap_rel = (float(rel_share_cap) * (16.0 / n_alive) * gross_cur).clamp(min=1e-6)
            rel_ok = (torch.abs(w) <= cap_rel + 1e-6).all(dim=-1, keepdim=True)
        c0_already_ok = (
            (net_cur <= eff_net - 1e-6)
            & (max_c_cur <= float(cfg.max_coin) - 1e-6)
            & (gross_cur <= float(cfg.max_gross) - 1e-6)
            & rel_ok
        )
        return torch.where(c0_already_ok, w * alive_f, w_proj)
    return w_proj


# ==============================================================================
# 4. Mode B v2 Configs, Cost-Aware Reward & Colab-Ready Low-TO Family Specs
# ==============================================================================
@dataclass(frozen=True)
class EnvConfig1HV2(EnvConfig1H):
    """Mode B v2 Native 1h Execution Config with Scale-Invariant L1 Proximal No-Trade & Extreme-Tail Brake."""

    rebalance_bars: int = 12             # 12h or 24h macro-aligned cadence (vs v1's 4h/6h!)
    deadband: float = 0.014              # L1 proximal no-trade floor (Davis-Norman soft-threshold)
    vol_db_mult: float = 0.50            # Vol-adaptive L1 deadband term: db_i += vol_db_mult * vol_ref_i
    rel_gross_db: float = 0.48           # Scale-invariant gross-relative L1 band: db_i += rel_gross_db * gross/N
    ema_alpha: float = 0.30              # Smooth anti-fee-death EMA paired with L1 proximal no-trade band
    active_set_zc: bool = True           # Zero-center ONLY traded coins -> 0.00 turnover on frozen coins!
    lazy_c0_guard: bool = True           # Skip global C0 re-center if already feasible
    ste_smooth_mix: float = 0.15         # Smooth gradient flow across L1 proximal boundary
    inter_reb_squeeze_thresh: float = 0.25  # Applied to extreme-tail trigger (<2% bars vs v1's 43.75%!)
    inter_reb_vr_thresh: float = 2.40    # Extreme 6h/168h vol-burst threshold for off-rebalance brake
    inter_reb_cooldown_bars: int = 6     # Per-coin hysteresis cooldown after an off-reb brake trim
    funding_window_only: bool = False    # Optional: align trade bars strictly to pre-funding hour % 8 == 6
    firm_upper_mult: float | None = None # Opt-in v2.3 Firm/SCAD upper threshold (e.g. 2.5 -> zero large-move bias!)
    # Opt-in v2.4 strictly defensive sizing (`max_mult <= 1.0`, zero pro-cyclical leverage!) & breadth cap
    cap_mkt_mult_at_one: bool = False
    vol_cluster_cap_th: float = 0.0
    vol_cluster_cap_k: float = 1.60
    vol_cluster_floor: float = 0.35
    max_risk_share_cap: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.firm_upper_mult is None:
            d.pop('firm_upper_mult', None)
        if (
            not bool(self.cap_mkt_mult_at_one)
            and float(self.vol_cluster_cap_th) == 0.0
            and float(self.max_risk_share_cap) == 0.0
        ):
            for k in (
                'cap_mkt_mult_at_one',
                'vol_cluster_cap_th',
                'vol_cluster_cap_k',
                'vol_cluster_floor',
                'max_risk_share_cap',
            ):
                d.pop(k, None)
        return d


@dataclass(frozen=True)
class RewardConfig1HV2(RewardConfig1H):
    """Mode B v2.2 Cost-Aware R6.3 Reward (Calibrated Gradient Ratios: DD ~15%, Cost+TO ~30-55%, Live HHI)."""

    w_cost_extra: float = 2.50           # Strong linear cost multiplier
    w_dw_quad: float = 0.120             # Per-coin convex quadratic whipsaw penalty (penalizes sign-flips!)
    w_to_budget_traj: float = 0.65       # Trajectory-level annualized TO budget barrier (0.0 once <= budget!)
    to_budget_ann: float = 22.0          # Target annualized turnover budget (matching V16's 24.2x/yr!)
    w_attached_ulcer: float = 3.50       # Attached trajectory log-equity Ulcer (~12-18% of r_bud grad!)
    w_attached_maxdd: float = 5.00       # Attached SoftMax Max-DD quadratic penalty
    w_multicost_stress: float = 0.90     # Deterministic 1x/2x/3x trajectory stress penalty (~10-15% of r_bud!)
    hhi_free_frac: float = 0.72          # Fixes dead conc_pen: hhi_free=0.0868 < rel_share_cap=0.105!
    rebalance_bars_for_budget: int = 12
    to_sq_exempt: float = 0.0            # Opt-05 squeeze-exempt fraction for artificial dw_quad ONLY when de-risking on v_ratio>1.25
    use_risk_share_hhi: bool = False     # Opt-05 ex-ante risk-share HHI: |w_i| * max(vol_ref_i, v6_i)
    w_idio_tail4: float = 0.0            # Opt-05 single-coin 4th-moment left-tail crash guard (bit-exact sign-even)
    idio_tail4_tau: float = 1.40
    # Opt-in v2.4 anti-concentration regularizers (LOO single-coin dominance + top-day temporal gain Herfindahl + Smooth Trajectory Sortino)
    w_loo_dom: float = 0.0
    loo_risk_cap: float = 0.115
    w_topday_conc: float = 0.0
    w_traj_sortino: float = 0.0
    sortino_s0: float = 0.70

    def to_dict(self) -> dict:
        d = asdict(self)
        if float(self.to_sq_exempt) == 0.0 and not bool(self.use_risk_share_hhi) and float(self.w_idio_tail4) == 0.0:
            for k in ('to_sq_exempt', 'use_risk_share_hhi', 'w_idio_tail4', 'idio_tail4_tau'):
                d.pop(k, None)
        if float(self.w_loo_dom) == 0.0 and float(self.w_topday_conc) == 0.0:
            for k in ('w_loo_dom', 'loo_risk_cap', 'w_topday_conc'):
                d.pop(k, None)
        if float(self.w_traj_sortino) == 0.0:
            for k in ('w_traj_sortino', 'sortino_s0'):
                d.pop(k, None)
        return d


def compute_smooth_trajectory_sortino_1h_v2(
    nr_1x: torch.Tensor,
    bar_vt: float,
    *,
    s0: float = 0.70,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Risk-monotone Smooth Trajectory-Sortino objective (`[B]`) & downside allocation weights (`[B, H]`).

    MSortino_b = relu(mu_b) / s_tilde_b - relu(-mu_b) * (1 + s_tilde_b) / 2,
    where s_tilde_b = sqrt(s0^2 + mean(relu(-r_h)^2)) / s0 >= 1.
    Guarantees:
      1. Strictly negative downside-vol gradient for BOTH mu > 0 AND mu < 0 (eliminates naive-Sortino drawdown-gambling).
      2. Zero upside suppression (d s_tilde / d r_h == 0 whenever r_h > 0).
      3. Bit-exact 0.00e+00 FP32 sign-even invariance.
    """
    r_norm = nr_1x / max(float(bar_vt), 1e-8)
    mu = r_norm.mean(dim=1)
    dn_sq = torch.relu(-r_norm).pow(2.0)
    dn_ms = dn_sq.mean(dim=1)
    s0_f = max(float(s0), 1e-3)
    s_tilde = torch.sqrt(s0_f * s0_f + dn_ms) / s0_f
    msortino = torch.relu(mu) / s_tilde - torch.relu(-mu) * (0.5 * (1.0 + s_tilde))
    alloc_w = dn_sq.detach() + 0.05
    return msortino, alloc_w


def compute_attached_trajectory_penalties_1h_v2(
    gross_rets: torch.Tensor,
    cost_1x: torch.Tensor,
    dw_l1_seq: torch.Tensor,
    cfg: RewardConfig1HV2,
    *,
    dd_init: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable, bit-exact 0.00e+00 FP32 sign-even trajectory-level DD, TO-Budget, and 1x/2x/3x Stress terms.

    Inputs have shape `[B, H]` (with gradient graph attached through `gross_rets`, `cost_1x`, `dw_l1_seq`!).
    """
    B, H = gross_rets.shape
    bar_vt = float(cfg.target_vol_ann) / math.sqrt(float(cfg.bars_per_year))
    init_log_dd = torch.log(torch.clamp(1.0 - (dd_init if dd_init is not None else torch.zeros(B, device=gross_rets.device)), min=0.10))

    def _dd_pen_for_mult(mult: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nr = gross_rets - float(mult) * cost_1x
        # Smooth safe log-return: exact log(1+r) for r > -0.4, smooth linear floor below (zero NaN at -95%!)
        log_r = torch.where(
            nr > -0.40,
            torch.log(torch.clamp(1.0 + nr, min=0.60)),
            math.log(0.60) + (nr + 0.40) / 0.60,
        )
        log_eq = init_log_dd.unsqueeze(1) + torch.cumsum(log_r, dim=1)
        log_pk = torch.maximum(torch.zeros_like(log_eq), torch.cummax(log_eq, dim=1).values)
        dd = 1.0 - torch.exp(torch.clamp(log_eq - log_pk, max=0.0))  # [B, H] in [0, 1), fully attached!
        dd_norm = dd / 0.04
        ulcer = (dd_norm * dd_norm).mean(dim=1)
        beta = 12.0
        sm_dd = (torch.logsumexp(beta * dd_norm, dim=1) - math.log(float(max(H, 1)))) / beta
        maxdd_q = torch.relu(sm_dd) ** 2
        # Un-shrunk cumulative bar_vt-normalized trajectory return (same scale as traj_rew!)
        cum_r_norm = nr.sum(dim=1) / bar_vt
        return float(cfg.w_attached_ulcer) * ulcer + float(cfg.w_attached_maxdd) * maxdd_q, cum_r_norm, dd

    dd_pen_1x, r_1x, dd_1x_seq = _dd_pen_for_mult(1.0)
    dd_pen_2x, r_2x, _ = _dd_pen_for_mult(2.0)
    dd_pen_3x, r_3x, _ = _dd_pen_for_mult(3.0)

    # Deterministic 1x/2x/3x stress penalty: penalizes excess degradation at 2x & 3x cost without extra actor passes!
    dd_stress = 0.50 * dd_pen_1x + 0.35 * dd_pen_2x + 0.15 * dd_pen_3x
    stress_gap = torch.relu(r_1x - (0.65 * r_2x + 0.35 * r_3x))
    stress_pen = float(cfg.w_multicost_stress) * stress_gap

    # Trajectory annualized turnover budget barrier (0.0 once annualized TO <= to_budget_ann!)
    to_ann = dw_l1_seq.sum(dim=1) * (float(cfg.bars_per_year) / float(max(H, 1)))
    to_over = torch.relu(to_ann - float(cfg.to_budget_ann)) / max(float(cfg.to_budget_ann), 1.0)
    to_budget_pen = float(cfg.w_to_budget_traj) * (to_over * to_over)

    # Mode B v2.4 Temporal Gain-Concentration Penalty (penalizes lottery-ticket top-bar spikes; 0.00e+00 sign-even!)
    if float(cfg.w_topday_conc) > 0.0:
        nr_1x = gross_rets - cost_1x
        pos_r = torch.relu(nr_1x)
        sum_pos = pos_r.sum(dim=1, keepdim=True)
        p_h = pos_r / (sum_pos + 1e-6)
        h_time = (p_h * p_h).sum(dim=1)
        h_free = min(0.50, 2.5 / float(max(H, 4)))
        act_gate = sum_pos.squeeze(1) / (sum_pos.squeeze(1) + 0.005)
        topday_pen = float(cfg.w_topday_conc) * act_gate * torch.pow(torch.relu(h_time - h_free), 2.0) * (float(H) / 24.0)
    else:
        topday_pen = torch.zeros_like(to_budget_pen)

    # Mode B v2.4 Risk-Monotone Smooth Trajectory-Sortino Coupling (negative penalty = bonus; 0.00e+00 sign-even!)
    if float(cfg.w_traj_sortino) > 0.0:
        nr_1x_s = gross_rets - cost_1x
        msortino, sortino_alloc_w = compute_smooth_trajectory_sortino_1h_v2(
            nr_1x_s,
            bar_vt,
            s0=float(cfg.sortino_s0),
        )
        sortino_pen = -float(cfg.w_traj_sortino) * float(H) * msortino
    else:
        sortino_pen = torch.zeros_like(to_budget_pen)
        sortino_alloc_w = torch.ones_like(dd_1x_seq)

    total_traj_pen = dd_stress + stress_pen + to_budget_pen + topday_pen + sortino_pen
    return {
        'total_traj_pen': total_traj_pen,
        'dd_stress': dd_stress,
        'stress_pen': stress_pen,
        'to_budget_pen': to_budget_pen,
        'topday_pen': topday_pen,
        'sortino_pen': sortino_pen,
        'sortino_alloc_w': sortino_alloc_w,
        'dd_1x_seq': dd_1x_seq,
        'final_dd_1x': dd_1x_seq[:, -1],
        'to_ann_mean': to_ann.mean().detach(),
    }


def compute_bellman_step_credit_1h_v2(
    traj_pens: dict[str, torch.Tensor],
    cost_1x_seq: torch.Tensor,
    dw_l1_seq: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Exact discounted step-credit allocation `[B, H]` so `sum_h gamma^h * credit[:, h] == total_traj_pen` (<1e-6)."""
    dd_seq = traj_pens['dd_1x_seq'].detach()
    B, H = dd_seq.shape
    dev, dt = dd_seq.device, dd_seq.dtype
    disc = torch.pow(torch.full((H,), float(gamma), device=dev, dtype=dt), torch.arange(H, device=dev, dtype=dt)).unsqueeze(0)

    def _alloc(pen_b: torch.Tensor, weight_bh: torch.Tensor) -> torch.Tensor:
        w = torch.clamp(weight_bh.detach(), min=0.0) + 1e-6
        denom = (w * disc).sum(dim=1, keepdim=True).clamp(min=1e-12)
        return pen_b.detach().unsqueeze(1) * (w / denom)

    c_dd = _alloc(traj_pens['dd_stress'], dd_seq * dd_seq)
    c_stress = _alloc(traj_pens['stress_pen'], cost_1x_seq.detach())
    c_to = _alloc(traj_pens['to_budget_pen'], dw_l1_seq.detach())
    out = c_dd + c_stress + c_to
    if 'topday_pen' in traj_pens:
        out = out + _alloc(traj_pens['topday_pen'], torch.ones_like(dd_seq))
    if 'sortino_pen' in traj_pens:
        out = out + _alloc(traj_pens['sortino_pen'], traj_pens.get('sortino_alloc_w', torch.ones_like(dd_seq)))
    return out


def compute_cross_coin_vrex_penalty_1h_v2(
    coin_net_cum: torch.Tensor,
    alive_mask: torch.Tensor,
    *,
    w_vrex_coin: float,
    w_vrex_worst: float,
    k_groups: int = 4,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Opt-04 Cross-Coin V-REx Group Invariance Penalty (0.00e+00 FP32 sign-even, 0 extra forwards).

    Randomly partitions alive coins per env into `K` balanced disjoint subsets `[B, K]` and penalizes
    cross-group return variance + worst-group downside, discouraging single-coin concentration (e.g. TRX/ETH).
    """
    B, N = coin_net_cum.shape
    K = max(2, min(int(k_groups), max(N // 2, 2)))
    dev, dt = coin_net_cum.device, coin_net_cum.dtype
    af = (alive_mask > 0.5).to(dt)
    # Random balanced coin assignment per env (pure GPU, zero host sync!)
    rand_keys = torch.rand((B, N), device=dev, dtype=dt, generator=gen)
    # Push dead coins to the back so alive coins distribute evenly mod K
    sort_keys = rand_keys + (1.0 - af) * 10.0
    ranks = torch.argsort(torch.argsort(sort_keys, dim=-1), dim=-1)
    grp_id = ranks % K  # [B, N] in 0..K-1

    g_sums = torch.zeros((B, K), device=dev, dtype=dt)
    g_cnts = torch.zeros((B, K), device=dev, dtype=dt)
    g_sums.scatter_add_(1, grp_id, coin_net_cum * af)
    g_cnts.scatter_add_(1, grp_id, af)
    valid_g = (g_cnts > 0.5).to(dt)
    n_valid_g = valid_g.sum(dim=-1, keepdim=True).clamp(min=1.0)
    g_mean = g_sums / g_cnts.clamp(min=1.0)
    overall_mean = (g_mean * valid_g).sum(dim=-1, keepdim=True) / n_valid_g
    vrex_var = (((g_mean - overall_mean) ** 2) * valid_g).sum(dim=-1) / n_valid_g.squeeze(-1)

    big_pos = torch.full_like(g_mean, 1e6)
    g_min = torch.where(valid_g > 0.5, g_mean, big_pos).min(dim=-1).values
    g_min = torch.where(n_valid_g.squeeze(-1) > 0.5, g_min, torch.zeros_like(g_min))
    vrex_worst = torch.relu(-g_min)
    return float(w_vrex_coin) * vrex_var + float(w_vrex_worst) * vrex_worst


def reward_step_1h_v2_torch(
    state: RewardState1H,
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    ret_t: torch.Tensor,
    funding_t: torch.Tensor,
    vol_ref_t: torch.Tensor,
    v6_t: torch.Tensor,
    mkt_beta_t: torch.Tensor,
    cov_t: torch.Tensor,
    alive_t: torch.Tensor,
    cfg: RewardConfig1HV2,
    *,
    cost_mult_b: torch.Tensor | None = None,
    m_mkt_t: torch.Tensor | None = None,
    is_rebalance_bar: bool = True,
    return_components: bool = False,
) -> tuple[torch.Tensor, RewardState1H] | tuple[torch.Tensor, RewardState1H, dict[str, torch.Tensor]]:
    """Mode B v2.1 R6.3 Cost-Aware Reward Step (bit-exact 0.00e+00 FP32 sign-even, live HHI, convex whipsaw)."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f
    dw_l1 = torch.sum(dw_abs, dim=-1)

    v_ratio = v6_t / vol_ref_t.clamp(min=1e-4)
    sq_disc = 1.0 / (1.0 + float(cfg.sq_fund_k) * torch.pow(torch.relu(v_ratio - 1.25), 2.0))
    raw_fund_coin = -w_exec * funding_t
    fund_coin_eff = float(cfg.funding_reward_mult) * torch.relu(raw_fund_coin) * sq_disc - torch.relu(-raw_fund_coin)

    price_coin = w_exec * ret_t
    price_pnl = torch.sum(price_coin, dim=-1)
    fund_pnl = torch.sum(fund_coin_eff, dim=-1)
    gross_ret = price_pnl + fund_pnl

    cm = cost_mult_b if cost_mult_b is not None else 1.0
    coin_cost_1x = (
        float(cfg.fee_rate) * dw_abs
        + float(cfg.impact_coef_1h) * vol_ref_t * torch.pow(dw_abs + 1e-12, 1.5)
    ) * alive_f
    cost_1x = torch.sum(coin_cost_1x, dim=-1)
    tot_cost = cost_1x * cm
    net_ret = gross_ret - tot_cost

    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(cfg.bars_per_year))
    bar_var_target = bar_vol_target * bar_vol_target
    r_raw = net_ret / bar_vol_target
    r_bud = torch.where(r_raw > 6.0, 6.0 + 2.0 * torch.tanh((r_raw - 6.0) / 2.0), r_raw.clamp(min=-25.0))
    # Smooth pseudo-Huber bounded risk return (avoids -12 sigma gradient death on extreme crashes!)
    r_risk = 12.0 * torch.tanh(r_raw / 12.0)

    var_pen = float(cfg.w_var_quad) * (r_risk * r_risk)
    dn_pen = float(cfg.w_dn_quad) * torch.pow(torch.relu(-r_risk - float(cfg.dn_tau)), 2.0)

    # Keep step-level equity/DD attached ONLY in dd_q/ulcer if needed, plus full attached trajectory DD in trainer!
    new_eq = torch.clamp(state.equity * (1.0 + net_ret), min=0.05)
    new_peak = torch.maximum(state.peak, new_eq)
    prev_dd = torch.clamp(1.0 - state.equity / state.peak.clamp(min=1e-4), min=0.0)
    new_dd = torch.clamp(1.0 - new_eq / new_peak.clamp(min=1e-4), min=0.0)
    dd_inc = torch.relu(new_dd - prev_dd)
    dd_q_pen = float(cfg.w_dd_q) * (dd_inc / bar_vol_target) * (new_dd / 0.04)
    ulcer_pen = float(cfg.w_ulcer) * ((new_dd * new_dd + 2.0 * new_dd * state.ema_dd) / (0.04 * 0.04))
    new_ema_dd = (1.0 - float(cfg.ulcer_eta)) * state.ema_dd + float(cfg.ulcer_eta) * new_dd.detach()

    w_len = state.sq_window
    coin_pnl_t = (price_coin + fund_coin_eff) * alive_f
    coin_sc2_t = torch.pow(torch.abs(w_exec) * vol_ref_t, 2.0) * alive_f
    ptr = state.hist_ptr % w_len
    c_pnl_new = torch.cat([state.c_pnl_hist[:, :ptr], coin_pnl_t.unsqueeze(1), state.c_pnl_hist[:, ptr + 1 :]], dim=1)
    c_sc2_new = torch.cat([state.c_scale2_hist[:, :ptr], coin_sc2_t.unsqueeze(1), state.c_scale2_hist[:, ptr + 1 :]], dim=1)
    sq_roll_loss = torch.relu(-c_pnl_new.sum(dim=1) - float(cfg.sq_roll_z) * torch.sqrt(c_sc2_new.sum(dim=1) + 1e-12))
    sq_roll_pen = float(cfg.w_sq_roll) * (torch.sum(sq_roll_loss * sq_roll_loss, dim=-1) / (float(w_len) * bar_var_target))
    sq1_loss = torch.relu(-price_coin - float(cfg.sq1_z) * vol_ref_t * torch.abs(w_exec))
    sq1_pen = float(cfg.w_sq1) * (torch.sum(sq1_loss * sq1_loss, dim=-1) / bar_var_target)

    # Stronger linear cost penalty + per-coin convex quadratic whipsaw penalty (optional squeeze-exempt de-risk!)
    cost_pen = float(cfg.w_cost_extra) * (tot_cost / bar_vol_target)
    if float(cfg.w_dw_quad) > 0.0:
        # Scale-free per-coin trade-vol ratio: (|dw_i| * vol_ref_i / bar_vol_target)^2
        dw_risk = (dw_abs * torch.clamp(vol_ref_t, min=0.002)) / bar_vol_target
        if float(cfg.to_sq_exempt) > 0.0:
            is_derisk = (torch.abs(w_exec.detach()) < torch.abs(w_prev.detach())).to(w_exec.dtype)
            sq_gate = torch.clamp((v_ratio - 1.25) / 0.50, 0.0, 1.0)
            exempt_w = 1.0 - float(cfg.to_sq_exempt) * is_derisk * sq_gate
            dw_quad_pen = float(cfg.w_dw_quad) * torch.sum((dw_risk * dw_risk) * exempt_w, dim=-1)
        else:
            dw_quad_pen = float(cfg.w_dw_quad) * torch.sum(dw_risk * dw_risk, dim=-1)
    else:
        dw_quad_pen = torch.zeros_like(cost_pen)

    if float(cfg.w_idio_tail4) > 0.0:
        coin_loss_z = torch.relu(-(coin_pnl_t / bar_vol_target) - float(cfg.idio_tail4_tau))
        idio_tail4_pen = float(cfg.w_idio_tail4) * torch.sum(torch.pow(torch.clamp(coin_loss_z, max=4.5), 4.0) * alive_f, dim=-1)
    else:
        idio_tail4_pen = torch.zeros_like(cost_pen)

    if bool(cfg.use_risk_share_hhi):
        w_abs = torch.abs(w_exec) * torch.maximum(vol_ref_t, v6_t).clamp(min=1e-4) * alive_f
    else:
        w_abs = torch.abs(w_exec) * alive_f
    w_sum = w_abs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    shares = w_abs / w_sum
    hhi = (shares * shares).sum(dim=-1)
    hhi_free = 1.0 / (float(cfg.hhi_free_frac) * n_alive).clamp(min=1.0)
    conc_pen = float(cfg.w_conc_hhi) * torch.relu(hhi - hhi_free)
    if float(cfg.w_loo_dom) > 0.0:
        eff_loo_cap = torch.maximum(torch.full_like(n_alive, float(cfg.loo_risk_cap)), 1.25 / n_alive)
        top1_share = shares.max(dim=-1).values
        loo_dom_pen = float(cfg.w_loo_dom) * torch.pow(torch.relu(top1_share - eff_loo_cap), 2.0) * 100.0
    else:
        loo_dom_pen = torch.zeros_like(conc_pen)

    port_var = torch.einsum('bi,bij,bj->b', w_exec, cov_t, w_exec)
    mkt_s = m_mkt_t if m_mkt_t is not None else 1.0
    vol_util = (torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(cfg.bars_per_year))) / (float(cfg.target_vol_ann) * mkt_s)
    vol_band_pen = (
        float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0)
        + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
    )
    beta_exp = torch.sum(w_exec * mkt_beta_t, dim=-1)
    beta_pen = float(cfg.w_beta) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free)), 2.0)
    net_exp = torch.sum(w_exec, dim=-1)
    net_pen = float(cfg.w_net) * torch.pow(torch.relu(torch.abs(net_exp) - float(cfg.net_free)), 2.0)

    total = r_bud - var_pen - dn_pen - dd_q_pen - ulcer_pen - sq_roll_pen - sq1_pen - cost_pen - dw_quad_pen - idio_tail4_pen - conc_pen - loo_dom_pen - vol_band_pen - beta_pen - net_pen
    next_state = RewardState1H(
        equity=new_eq.detach(),
        peak=new_peak.detach(),
        ema_dd=new_ema_dd.detach(),
        c_pnl_hist=c_pnl_new,
        c_scale2_hist=c_sc2_new,
        hist_ptr=(ptr + 1) % w_len,
        sq_window=w_len,
    )
    if return_components:
        cm_coin = cm.unsqueeze(-1) if isinstance(cm, torch.Tensor) else cm
        coin_net_norm = ((coin_pnl_t - coin_cost_1x * cm_coin) / bar_vol_target) * alive_f
        return total, next_state, {
            'gross_ret': gross_ret,
            'cost_1x': cost_1x,
            'dw_l1': dw_l1,
            'r_bud': r_bud,
            'cost_pen': cost_pen + dw_quad_pen,
            'conc_pen': conc_pen,
            'loo_dom_pen': loo_dom_pen,
            'idio_tail4_pen': idio_tail4_pen,
            'coin_net_norm': coin_net_norm,
        }
    return total, next_state


@dataclass
class CVaRSHACConfig1HV2:
    """Colab L4/T4 Training Config for Mode B v2 (Multi-Day Horizon + Cost Curriculum + Warm-Start)."""

    d_model: int = 64
    d_critic: int = 64
    d_micro: int = 24
    k_coarse: int = 4
    tau_coarse: float = 0.35
    k_fine: int = 8
    tau_fine: float = 0.25
    tau_gate: float = 0.50
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    hard_mask_micro: bool = False
    odd_skip_scale: float = 0.25
    router_scale: float = 0.35
    micro_residual_cap: float = 0.18
    learn_deadzone_gate: bool = True
    use_prem168_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.80
    num_envs: int = 24
    horizon: int = 72                    # 3 full days (vs v1's 1 day!)
    total_iters: int = 32                # Fits cleanly inside 8-11 min Colab L4 per family!
    critic_epochs: int = 3
    critic_step_stride: int = 3          # 72 / 3 = 24 critic steps -> fast L4 runtime!
    gamma: float = 0.996                 # 0.996^72 = 0.749 -> matches V16's 4-day discount!
    gae_lambda: float = 0.94
    tau: float = 0.10
    lambda_cvar: float = 0.32
    huber_kappa: float = 0.5
    eta_dro: float = 0.15
    dro_alpha: float = 0.25
    action_reg_coef: float = 0.0004
    micro_l2_coef: float = 0.015         # Regularize 1h micro residual so it only fires on genuine net edge!
    micro_warmup_frac: float = 0.30      # First 30% of training = pure Macro-24h anchor (boosts cross-seed coherence!)
    micro_ramp_end_frac: float = 0.65    # Smoothly opens bounded 1h micro head from 30% -> 65%
    gate_reg_coef: float = 1.0
    carry_dropout_p: float = 0.35
    drop_price_p: float = 0.03
    drop_carry_p: float = 0.15
    drop_crowd_p: float = 0.05
    cost_jitter_lo: float = 0.85
    cost_jitter_hi: float = 2.40
    cost_curric_start_mult: float = 0.85 # Cost curriculum: 0.85x -> 1.35x across training!
    cost_curric_end_mult: float = 1.35
    deadband_curric_start: float = 0.60  # Deadzone curriculum: 0.6x -> 1.0x prevents early lock-in!
    deadband_curric_end: float = 1.00
    warm_start_steady_state: bool = False  # Ablated on Fold-0 val: False boosts val 1x +0.60 & seed_cos +0.23!
    vol_jitter_lo: float = 0.85
    vol_jitter_hi: float = 1.20
    dd_prior_prob: float = 0.65
    dd_prior_mean: float = 0.025
    u16_bag_frac: float = 0.85
    swa_start_frac: float = 0.65
    actor_lr: float = 0.00040
    even_lr_mult: float = 2.2
    subhead_lr_mult: float = 3.5
    critic_lr: float = 0.00075
    lr_min_ratio: float = 0.20
    weight_decay: float = 0.0003
    max_grad_norm: float = 5.0
    action_noise_start: float = 0.025
    action_noise_end: float = 0.0
    # Round 4 scientific ablation hooks (default OFF for 100% v2.2 parity until proven across 2022H2+2023H2!)
    use_bellman_step_credit: bool = False
    attach_terminal_dd: bool = False
    use_antithetic_envs: bool = False
    w_vrex_coin: float = 0.0
    w_vrex_worst: float = 0.0
    vrex_k_groups: int = 4
    min_price_share: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if (
            not bool(self.use_bellman_step_credit)
            and not bool(self.attach_terminal_dd)
            and not bool(self.use_antithetic_envs)
            and float(self.w_vrex_coin) == 0.0
            and float(self.w_vrex_worst) == 0.0
        ):
            for k in (
                'use_bellman_step_credit',
                'attach_terminal_dd',
                'use_antithetic_envs',
                'w_vrex_coin',
                'w_vrex_worst',
                'vrex_k_groups',
            ):
                d.pop(k, None)
        if float(self.min_price_share) == 0.0:
            d.pop('min_price_share', None)
        return d


@dataclass(frozen=True)
class ModeB_V2_LowTO_Spec:
    """Complete Colab-GPU-Ready Family Specification for Mode B v2 Low-Turnover 1h RL."""

    name: str
    d_model: int
    d_micro: int
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_db_mult: float
    rel_gross_db: float
    horizon: int
    total_iters: int
    num_envs: int
    critic_step_stride: int
    lambda_cvar: float
    corr_lam: float
    vol_floor_rel: float
    vol_power: float
    squeeze_v6_mult: float
    funding_reward_mult: float
    carry_dropout_p: float
    micro_residual_cap: float
    w_cost_extra: float
    w_dw_quad: float
    w_to_budget_traj: float
    to_budget_ann: float
    inter_reb_squeeze_thresh: float = 0.25
    inter_reb_vr_thresh: float = 2.40
    inter_reb_cooldown_bars: int = 6
    funding_window_only: bool = False
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    hard_mask_micro: bool = False
    use_derived_physics: bool = False
    use_prem168_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.80
    eta_dro: float = 0.15
    u16_bag_frac: float = 0.85
    primary_tag: str = 'MODE_B_V2'
    # Opt-in Mode B v2.3 upgrades (all default OFF -> bit-exact v2.2 signature compatibility!)
    firm_upper_mult: float | None = None
    w_multicost_stress: float = 0.90
    to_sq_exempt: float = 0.0
    use_risk_share_hhi: bool = False
    w_idio_tail4: float = 0.0
    idio_tail4_tau: float = 1.40
    use_bellman_step_credit: bool = False
    attach_terminal_dd: bool = False
    use_antithetic_envs: bool = False
    w_vrex_coin: float = 0.0
    w_vrex_worst: float = 0.0
    vrex_k_groups: int = 4
    # Opt-in Mode B v2.4 upgrades (all default OFF -> bit-exact v2.2 & v2.3 signature compatibility!)
    min_price_share: float = 0.0
    cap_mkt_mult_at_one: bool = False
    vol_cluster_cap_th: float = 0.0
    vol_cluster_cap_k: float = 1.60
    vol_cluster_floor: float = 0.35
    max_risk_share_cap: float = 0.0
    hhi_free_frac: float = 0.72
    w_loo_dom: float = 0.0
    loo_risk_cap: float = 0.115
    w_topday_conc: float = 0.0
    w_traj_sortino: float = 0.0
    sortino_s0: float = 0.70

    def build_env_cfg(self) -> EnvConfig1HV2:
        return EnvConfig1HV2(
            rebalance_bars=self.rebalance_bars,
            ema_alpha=self.ema_alpha,
            deadband=self.deadband,
            vol_db_mult=self.vol_db_mult,
            rel_gross_db=self.rel_gross_db,
            vol_floor_rel=self.vol_floor_rel,
            vol_power=self.vol_power,
            squeeze_v6_mult=self.squeeze_v6_mult,
            corr_lam=self.corr_lam,
            corr_window=336,
            beta_window=504,
            dd_throttle_start=0.018,
            dd_throttle_slope=8.0,
            active_set_zc=True,
            lazy_c0_guard=True,
            inter_reb_squeeze_thresh=self.inter_reb_squeeze_thresh,
            inter_reb_vr_thresh=self.inter_reb_vr_thresh,
            inter_reb_cooldown_bars=self.inter_reb_cooldown_bars,
            funding_window_only=self.funding_window_only,
            firm_upper_mult=self.firm_upper_mult,
            cap_mkt_mult_at_one=self.cap_mkt_mult_at_one,
            vol_cluster_cap_th=self.vol_cluster_cap_th,
            vol_cluster_cap_k=self.vol_cluster_cap_k,
            vol_cluster_floor=self.vol_cluster_floor,
            max_risk_share_cap=self.max_risk_share_cap,
        )

    def build_reward_cfg(self) -> RewardConfig1HV2:
        return RewardConfig1HV2(
            fee_rate=DEFAULT_FEE_RATE_1H,
            impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            funding_reward_mult=self.funding_reward_mult,
            w_cost_extra=self.w_cost_extra,
            w_dw_quad=self.w_dw_quad,
            w_to_budget_traj=self.w_to_budget_traj,
            to_budget_ann=self.to_budget_ann,
            w_multicost_stress=self.w_multicost_stress,
            hhi_free_frac=self.hhi_free_frac,
            rebalance_bars_for_budget=self.rebalance_bars,
            to_sq_exempt=self.to_sq_exempt,
            use_risk_share_hhi=self.use_risk_share_hhi,
            w_idio_tail4=self.w_idio_tail4,
            idio_tail4_tau=self.idio_tail4_tau,
            w_loo_dom=self.w_loo_dom,
            loo_risk_cap=self.loo_risk_cap,
            w_topday_conc=self.w_topday_conc,
            w_traj_sortino=self.w_traj_sortino,
            sortino_s0=self.sortino_s0,
        )

    def build_shac_cfg(self, base: CVaRSHACConfig1HV2 | None = None) -> CVaRSHACConfig1HV2:
        b = base if base is not None else CVaRSHACConfig1HV2()
        d = b.to_dict()
        eff_h = min(self.horizon, int(b.horizon)) if int(b.horizon) <= 24 else self.horizon
        eff_it = min(self.total_iters, int(b.total_iters)) if int(b.total_iters) <= 4 else self.total_iters
        eff_d = min(self.d_model, int(b.d_model))
        eff_dm = min(self.d_micro, int(b.d_micro))
        eff_envs = min(self.num_envs, int(b.num_envs)) if int(b.num_envs) <= 8 else self.num_envs
        d.update(
            d_model=eff_d,
            d_critic=eff_d,
            d_micro=eff_dm,
            num_envs=eff_envs,
            horizon=eff_h,
            total_iters=eff_it,
            critic_step_stride=min(self.critic_step_stride, max(1, eff_h // 4)),
            lambda_cvar=self.lambda_cvar,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            hard_mask_micro=self.hard_mask_micro,
            micro_residual_cap=self.micro_residual_cap,
            use_prem168_mkt_vol=self.use_prem168_mkt_vol,
            carry_dropout_p=self.carry_dropout_p,
            brake_strength=self.brake_strength,
            ema_cover=self.ema_cover,
            rel_share_cap=self.rel_share_cap,
            beta_neut=self.beta_neut,
            eta_dro=self.eta_dro,
            u16_bag_frac=self.u16_bag_frac,
            use_bellman_step_credit=self.use_bellman_step_credit or bool(b.use_bellman_step_credit),
            attach_terminal_dd=self.attach_terminal_dd or bool(b.attach_terminal_dd),
            use_antithetic_envs=self.use_antithetic_envs or bool(b.use_antithetic_envs),
            w_vrex_coin=max(float(self.w_vrex_coin), float(b.w_vrex_coin)),
            w_vrex_worst=max(float(self.w_vrex_worst), float(b.w_vrex_worst)),
            vrex_k_groups=int(self.vrex_k_groups),
            min_price_share=max(float(self.min_price_share), float(b.min_price_share)),
        )
        return CVaRSHACConfig1HV2(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        if (
            self.firm_upper_mult is None
            and abs(float(self.w_multicost_stress) - 0.90) < 1e-12
            and float(self.to_sq_exempt) == 0.0
            and not bool(self.use_risk_share_hhi)
            and float(self.w_idio_tail4) == 0.0
            and not bool(self.use_bellman_step_credit)
            and not bool(self.attach_terminal_dd)
            and not bool(self.use_antithetic_envs)
            and float(self.w_vrex_coin) == 0.0
            and float(self.w_vrex_worst) == 0.0
        ):
            for k in (
                'firm_upper_mult',
                'w_multicost_stress',
                'to_sq_exempt',
                'use_risk_share_hhi',
                'w_idio_tail4',
                'idio_tail4_tau',
                'use_bellman_step_credit',
                'attach_terminal_dd',
                'use_antithetic_envs',
                'w_vrex_coin',
                'w_vrex_worst',
                'vrex_k_groups',
            ):
                d.pop(k, None)
        if (
            float(self.min_price_share) == 0.0
            and not bool(self.cap_mkt_mult_at_one)
            and float(self.vol_cluster_cap_th) == 0.0
            and float(self.max_risk_share_cap) == 0.0
            and abs(float(self.hhi_free_frac) - 0.72) < 1e-12
            and float(self.w_loo_dom) == 0.0
            and float(self.w_topday_conc) == 0.0
            and float(self.w_traj_sortino) == 0.0
        ):
            for k in (
                'min_price_share',
                'cap_mkt_mult_at_one',
                'vol_cluster_cap_th',
                'vol_cluster_cap_k',
                'vol_cluster_floor',
                'max_risk_share_cap',
                'hhi_free_frac',
                'w_loo_dom',
                'loo_risk_cap',
                'w_topday_conc',
                'w_traj_sortino',
                'sortino_s0',
            ):
                d.pop(k, None)
        return d


def with_v23_upgrades(spec: ModeB_V2_LowTO_Spec) -> ModeB_V2_LowTO_Spec:
    """Return a Mode B v2.3 spec activating Round 4-5 pre-2024-verified upgrades.

    Upgrades over v2.2 (100% opt-in; default v2.2 signatures remain bit-identical):
      1. Unbiased Differentiable Firm/SCAD No-Trade Band (`firm_upper_mult=2.5`) + De-Freezing Balanced
         Damping (cures L1 -40% gross shrinkage & 94-day molasses exit lag while keeping train_2022 initTO < 20x/yr!).
      2. Balanced Cost Weights (`w_cost_extra ~1.50-1.65`, `w_dw_quad ~0.070-0.080`, `w_multicost_stress=0.55`)
         so 3-stream actors stop hiding 82% in ultra-slow Crowd+Carry and restore Price alpha while keeping BE > 7-10x.
      3. Opt-05 CrashGuard (`to_sq_exempt=0.75`, `use_risk_share_hhi=True`, `w_idio_tail4=0.020, tau=1.40`).
      4. Antithetic Paired Envs (`+eps/-eps` + pair-mean DRO) + Exact Bellman Step-Credit + Attached Terminal DD.
      5. Selective Cross-Coin V-REx Group Invariance (`K=4` on Fam1/Fam2/Fam4; 0.0 on tiny-gross PureBasis Fam3).
    """
    is_pure_basis = bool(spec.hard_mask_price and spec.hard_mask_crowd)
    is_12h = int(spec.rebalance_bars) <= 12
    d = asdict(spec)
    d.update(
        ema_alpha=0.32 if is_12h else (0.38 if is_pure_basis else 0.40),
        deadband=0.0125 if is_12h else 0.012,
        vol_db_mult=0.40,
        rel_gross_db=0.38 if is_12h else 0.34,
        firm_upper_mult=2.5,
        w_cost_extra=1.55 if is_12h else (1.50 if is_pure_basis else 1.60),
        w_dw_quad=0.070 if is_12h else 0.075,
        w_multicost_stress=0.55,
        to_sq_exempt=0.75,
        use_risk_share_hhi=True,
        w_idio_tail4=0.020,
        idio_tail4_tau=1.40,
        use_bellman_step_credit=True,
        attach_terminal_dd=True,
        use_antithetic_envs=True,
        w_vrex_coin=0.0 if is_pure_basis else 0.015,
        w_vrex_worst=0.0 if is_pure_basis else 0.010,
        vrex_k_groups=4,
        primary_tag=f'{spec.primary_tag}_V23',
    )
    return ModeB_V2_LowTO_Spec(**d)


def with_v24_upgrades(spec: ModeB_V2_LowTO_Spec) -> ModeB_V2_LowTO_Spec:
    """Return a Mode B v2.4 spec layering strictly defensive sizing (`max_mult<=1.0`), anti-squeeze Price floor,
    single-coin (`ETH`/`TRX`) risk-share & LOO dominance caps, and top-day gain-concentration control onto v2.3.
    """
    base23 = with_v23_upgrades(spec)
    is_pure_basis = bool(spec.hard_mask_price and spec.hard_mask_crowd)
    d = asdict(base23)
    d.update(
        min_price_share=0.0 if is_pure_basis else 0.28,
        cap_mkt_mult_at_one=True,
        vol_cluster_cap_th=1.50,
        vol_cluster_cap_k=1.60,
        vol_cluster_floor=0.35,
        max_risk_share_cap=0.120,
        hhi_free_frac=0.78,
        w_loo_dom=1.50,
        loo_risk_cap=0.115,
        w_topday_conc=2.00,
        w_traj_sortino=0.08,
        sortino_s0=0.70,
        primary_tag=f'{spec.primary_tag}_V24',
    )
    return ModeB_V2_LowTO_Spec(**d)


MODE_B_V2_FAMILIES: tuple[ModeB_V2_LowTO_Spec, ...] = (
    ModeB_V2_LowTO_Spec(
        name='H1V2_Fam1_Macro24h_ProxL1_12hReb',
        d_model=64,
        d_micro=24,
        rebalance_bars=12,
        ema_alpha=0.28,
        deadband=0.014,
        vol_db_mult=0.50,
        rel_gross_db=0.48,
        horizon=72,
        total_iters=32,
        num_envs=24,
        critic_step_stride=3,
        lambda_cvar=0.32,
        corr_lam=0.35,
        vol_floor_rel=0.82,
        vol_power=0.80,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        micro_residual_cap=0.14,
        w_cost_extra=2.50,
        w_dw_quad=0.120,
        w_to_budget_traj=0.65,
        to_budget_ann=22.0,
        inter_reb_squeeze_thresh=0.25,
        inter_reb_vr_thresh=2.40,
        inter_reb_cooldown_bars=6,
        funding_window_only=False,
        carry_mode='full',
        hard_mask_micro=False,
        use_derived_physics=True,
        beta_neut=0.80,
        primary_tag='MODE_B_V2_1_MACRO_PROX12H',
    ),
    ModeB_V2_LowTO_Spec(
        name='H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO',
        d_model=64,
        d_micro=24,
        rebalance_bars=24,
        ema_alpha=0.32,
        deadband=0.015,
        vol_db_mult=0.55,
        rel_gross_db=0.52,
        horizon=96,
        total_iters=32,
        num_envs=24,
        critic_step_stride=4,
        lambda_cvar=0.34,
        corr_lam=0.35,
        vol_floor_rel=0.84,
        vol_power=0.80,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.80,
        carry_dropout_p=0.40,
        micro_residual_cap=0.12,
        w_cost_extra=2.75,
        w_dw_quad=0.140,
        w_to_budget_traj=0.80,
        to_budget_ann=16.0,
        inter_reb_squeeze_thresh=0.25,
        inter_reb_vr_thresh=2.50,
        inter_reb_cooldown_bars=6,
        funding_window_only=False,
        carry_mode='full',
        hard_mask_micro=True,
        use_derived_physics=True,
        beta_neut=0.88,
        primary_tag='MODE_B_V2_2_SLOW24H_ULTRALOWTO',
    ),
    ModeB_V2_LowTO_Spec(
        name='H1V2_Fam3_PureBasis_FundWin24h_ProxL1',
        d_model=64,
        d_micro=24,
        rebalance_bars=24,
        ema_alpha=0.30,
        deadband=0.014,
        vol_db_mult=0.50,
        rel_gross_db=0.48,
        horizon=96,
        total_iters=32,
        num_envs=24,
        critic_step_stride=4,
        lambda_cvar=0.32,
        corr_lam=0.35,
        vol_floor_rel=0.84,
        vol_power=0.78,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.50,
        carry_dropout_p=0.0,
        micro_residual_cap=0.14,
        w_cost_extra=2.50,
        w_dw_quad=0.125,
        w_to_budget_traj=0.70,
        to_budget_ann=16.0,
        inter_reb_squeeze_thresh=0.25,
        inter_reb_vr_thresh=2.40,
        inter_reb_cooldown_bars=6,
        funding_window_only=True,
        carry_mode='basis_only',
        hard_mask_price=True,
        hard_mask_crowd=True,
        hard_mask_micro=True,
        use_derived_physics=False,
        beta_neut=0.90,
        primary_tag='MODE_B_V2_3_PUREBASIS_FUNDWIN24H',
    ),
    ModeB_V2_LowTO_Spec(
        name='H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1',
        d_model=64,
        d_micro=24,
        rebalance_bars=24,
        ema_alpha=0.34,
        deadband=0.015,
        vol_db_mult=0.55,
        rel_gross_db=0.50,
        horizon=96,
        total_iters=32,
        num_envs=24,
        critic_step_stride=4,
        lambda_cvar=0.30,
        corr_lam=0.35,
        vol_floor_rel=0.82,
        vol_power=0.80,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.0,
        carry_dropout_p=0.0,
        micro_residual_cap=0.16,
        w_cost_extra=2.40,
        w_dw_quad=0.125,
        w_to_budget_traj=0.75,
        to_budget_ann=18.0,
        inter_reb_squeeze_thresh=0.25,
        inter_reb_vr_thresh=2.50,
        inter_reb_cooldown_bars=6,
        funding_window_only=False,
        carry_mode='full',
        hard_mask_carry=True,
        hard_mask_crowd=True,
        hard_mask_micro=True,
        use_derived_physics=False,
        beta_neut=0.82,
        primary_tag='MODE_B_V2_4_PRICETAKER_24H',
    ),
)

# 5th Orthogonal Mode B v2.4 Anti-Squeeze Specialist (Zero Crowd OI/LSR, Price+Basis only, 12h Agile FirmBand):
# Specifically engineered to eliminate `26JulAug` crowded-short squeeze vulnerability AND deliver 100% no-OI robustness!
MODE_B_V24_SQUEEZE_DEFENSE_FAM5: ModeB_V2_LowTO_Spec = ModeB_V2_LowTO_Spec(
    name='H1V24_Fam5_SqueezeDefense_NoCrowd_12h',
    d_model=64,
    d_micro=24,
    rebalance_bars=12,
    ema_alpha=0.34,
    deadband=0.0125,
    vol_db_mult=0.40,
    rel_gross_db=0.36,
    horizon=72,
    total_iters=32,
    num_envs=24,
    critic_step_stride=3,
    lambda_cvar=0.34,
    corr_lam=0.35,
    vol_floor_rel=0.84,
    vol_power=0.80,
    squeeze_v6_mult=0.90,
    funding_reward_mult=0.35,
    carry_dropout_p=0.25,
    micro_residual_cap=0.0,
    w_cost_extra=1.50,
    w_dw_quad=0.070,
    w_to_budget_traj=0.70,
    to_budget_ann=22.0,
    inter_reb_squeeze_thresh=0.25,
    inter_reb_vr_thresh=2.40,
    inter_reb_cooldown_bars=6,
    funding_window_only=False,
    carry_mode='basis_only',
    hard_mask_price=False,
    hard_mask_carry=False,
    hard_mask_crowd=True,
    hard_mask_micro=True,
    use_derived_physics=True,
    beta_neut=0.88,
    primary_tag='MODE_B_V24_5_SQUEEZEDEFENSE_NOCROWD12H',
    firm_upper_mult=2.5,
    w_multicost_stress=0.55,
    to_sq_exempt=0.75,
    use_risk_share_hhi=True,
    w_idio_tail4=0.022,
    idio_tail4_tau=1.40,
    use_bellman_step_credit=True,
    attach_terminal_dd=True,
    use_antithetic_envs=True,
    w_vrex_coin=0.018,
    w_vrex_worst=0.012,
    vrex_k_groups=4,
    min_price_share=0.55,
    cap_mkt_mult_at_one=True,
    vol_cluster_cap_th=1.45,
    vol_cluster_cap_k=1.60,
    vol_cluster_floor=0.35,
    max_risk_share_cap=0.115,
    hhi_free_frac=0.80,
    w_loo_dom=1.80,
    loo_risk_cap=0.110,
    w_topday_conc=2.00,
    w_traj_sortino=0.08,
    sortino_s0=0.70,
)

MODE_B_V24_EXTENDED_FAMILIES: tuple[ModeB_V2_LowTO_Spec, ...] = (
    *tuple(with_v24_upgrades(f) for f in MODE_B_V2_FAMILIES),
    MODE_B_V24_SQUEEZE_DEFENSE_FAM5,
)


# ==============================================================================
# 5. Builders, Exact FP32 Equivariance Probe, Causal Rollout & Trainer
# ==============================================================================
def build_1h_v2_actor(
    cfg: CVaRSHACConfig1HV2,
    odd_names: Sequence[str],
    even_names: Sequence[str],
    device: torch.device | str = 'cpu',
) -> ModeBV2MacroMicroActor:
    return ModeBV2MacroMicroActor(
        odd_names,
        even_names,
        d_model=cfg.d_model,
        d_micro=cfg.d_micro,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
        tau_gate=cfg.tau_gate,
        carry_mode=cfg.carry_mode,
        hard_mask_price=cfg.hard_mask_price,
        hard_mask_carry=cfg.hard_mask_carry,
        hard_mask_crowd=cfg.hard_mask_crowd,
        hard_mask_micro=cfg.hard_mask_micro,
        odd_skip_scale=cfg.odd_skip_scale,
        router_scale=cfg.router_scale,
        micro_residual_cap=cfg.micro_residual_cap,
        learn_deadzone_gate=cfg.learn_deadzone_gate,
        min_price_share=cfg.min_price_share,
    ).to(device)


def build_1h_v2_critic(
    cfg: CVaRSHACConfig1HV2,
    odd_names: Sequence[str],
    even_names: Sequence[str],
    device: torch.device | str = 'cpu',
) -> CVaR1HCritic:
    spec = resolve_1h_stream_spec(odd_names, even_names)
    return CVaR1HCritic(spec.state_odd_dim, spec.state_even_dim, d_critic=cfg.d_critic).to(device)


def probe_1h_v2_equivariance(
    actor: ModeBV2MacroMicroActor,
    critic: CVaR1HCritic,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (16,),
    lambda_cvar: float = 0.32,
) -> dict:
    """Bit-Exact 0.00e+00 FP32 sign-odd actor (`mu`), sign-even `tau_mult` & critic, and `<1e-5` perm audit."""
    enforce_exact_fp32_cuda_v14()
    dev = torch.device(device)
    actor_eval, critic_eval = actor.eval(), critic.eval()
    odd_dim, even_dim = int(actor.odd_dim), int(actor.even_dim)
    max_mu_err, max_tau_err, max_q_err, max_cvar_err, max_perm_err = 0.0, 0.0, 0.0, 0.0, 0.0
    g = torch.Generator(device=dev)
    g.manual_seed(20261)
    with torch.no_grad():
        for n_c in n_coins_list:
            so = torch.randn((4, n_c, odd_dim), device=dev, generator=g)
            se = torch.rand((4, n_c, even_dim), device=dev, generator=g) + 0.1
            so[:, -2:, :] = 0.0
            se[:, -2:, :] = 0.0
            mu_p, tau_p = actor_eval(so, se)
            mu_n, tau_n = actor_eval(-so, se)
            max_mu_err = max(max_mu_err, float((mu_p + mu_n).abs().max().item()))
            max_tau_err = max(max_tau_err, float((tau_p - tau_n).abs().max().item()))

            q_p = critic_eval(so, se)
            q_n = critic_eval(-so, se)
            cv_p = critic_eval.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic_eval.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_err = max(max_q_err, float((q_p - q_n).abs().max().item()))
            max_cvar_err = max(max_cvar_err, float((cv_p - cv_n).abs().max().item()))

            perm = torch.randperm(n_c, device=dev, generator=g)
            mu_perm, tau_perm = actor_eval(so[:, perm], se[:, perm])
            max_perm_err = max(
                max_perm_err,
                float((mu_perm - mu_p[:, perm]).abs().max().item()),
                float((tau_perm - tau_p[:, perm]).abs().max().item()),
            )
    exact = (max_mu_err == 0.0) and (max_tau_err == 0.0) and (max_q_err == 0.0) and (max_cvar_err == 0.0)
    return {
        'mu_sign_odd_max_err': max_mu_err,
        'tau_mult_sign_even_max_err': max_tau_err,
        'q10_sign_even_max_err': max_q_err,
        'cvar_sign_even_max_err': max_cvar_err,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': bool(exact),
    }


def _inter_rebalance_emergency_brake_torch(
    w_prev: torch.Tensor,
    alive_t: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    env_cfg: EnvConfig1HV2,
    *,
    brake_strength: float,
    a_cov: float,
    cooldown: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extreme-tail-only inter-rebalance SqueezeBrake with per-coin hysteresis cooldown (<2.5% bars!).

    Strictly sign-odd in `w_prev` (and `cooldown` is strictly sign-even!).
    Returns `(w_exec, next_cooldown)`.
    """
    w_held = w_prev * alive_t
    eff_net = float(env_cfg.max_net) if env_cfg.zero_center else 0.50
    thresh = float(env_cfg.inter_reb_squeeze_thresh)
    cd_cur = cooldown if cooldown is not None else torch.zeros_like(w_held)
    cd_dec = torch.clamp(cd_cur - 1.0, min=0.0)

    if float(brake_strength) > 0.0:
        trig = _compute_1h_extreme_tail_trigger_torch(
            w_held,
            mom6_t,
            mom24_t,
            oi_d24_t,
            v_ratio_t,
            vr_thresh=float(env_cfg.inter_reb_vr_thresh),
        )
        # Only trim coins exceeding extreme tail threshold AND not currently on hysteresis cooldown!
        hit = (trig > thresh) & (cd_dec <= 0.5) & (alive_t > 0.5) & (torch.abs(w_held.detach()) > 1e-6)
        w_cov = w_held * (1.0 - float(brake_strength) * trig)
        w_cand = torch.where(hit, a_cov * w_cov + (1.0 - a_cov) * w_held, w_held) * alive_t
        cd_next = torch.where(hit, torch.full_like(cd_dec, float(env_cfg.inter_reb_cooldown_bars)), cd_dec)
    else:
        w_cand = w_held
        cd_next = cd_dec

    # Zero-sync lazy C0 guard: pure tensor torch.where (NO .item() CUDA stream sync inside hot loop!)
    net_cur = torch.abs(w_cand.sum(dim=-1, keepdim=True))
    max_c_cur = torch.abs(w_cand).max(dim=-1, keepdim=True).values
    gross_cur = torch.abs(w_cand).sum(dim=-1, keepdim=True)
    ok = (
        (net_cur <= eff_net - 1e-6)
        & (max_c_cur <= float(env_cfg.max_coin) - 1e-6)
        & (gross_cur <= float(env_cfg.max_gross) - 1e-6)
    )
    w_proj = _project_c0_v15_zc_torch(
        w_cand,
        alive_t,
        max_coin=float(env_cfg.max_coin),
        max_net=eff_net,
        max_gross=float(env_cfg.max_gross),
        rel_share_cap=0.0,
        zero_center=bool(env_cfg.zero_center),
    )
    return torch.where(ok, w_cand, w_proj), cd_next


@torch.no_grad()
def deterministic_rollout_1h_v2_actor(
    actor: ModeBV2MacroMicroActor,
    eval_env: Fast1HCryptoEnv,
    env_cfg: EnvConfig1HV2,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfig1HV2,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Strictly causal 1h Mode B v2 deterministic rollout with L1 Proximal No-Trade & Emergency SqueezeBrake."""
    enforce_exact_fp32_cuda_v14()
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    L = max(int(t_end) - int(t_start), 0)
    if L == 0:
        return np.zeros((0, N), dtype=np.float32), {}

    w_out = torch.zeros((L, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_last_reb = torch.zeros((1, N), dtype=torch.float32, device=dev)
    brake_cd = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef_1h)
    gates_acc: list[torch.Tensor] = []
    micro_ratios_t: list[torch.Tensor] = []
    n_offreb_bars = 0
    n_offreb_fired_t = torch.zeros((), dtype=torch.int32, device=dev)

    hrs_mod8 = eval_env.bundle.timestamps.hour.to_numpy(np.int64) % 8
    t_idx_all = torch.arange(int(t_start), int(t_end), dtype=torch.long, device=dev)
    last_trade_k = -reb

    for k in range(L):
        t_abs = int(t_start) + k
        t_i = t_idx_all[k : k + 1]
        t_ret = torch.clamp(t_i + 1, max=eval_env.T - 1)
        alive_t = eval_env.alive[t_i].to(torch.float32)

        if bool(env_cfg.funding_window_only):
            # Trade on pre-funding window `hour % 8 == 6` spaced by >= reb hours (or k==0 initial entry)
            is_reb = (k == 0) or (int(hrs_mod8[t_abs]) == 6 and (k - last_trade_k) >= reb)
        else:
            is_reb = (k % reb) == 0

        if is_reb:
            eq_dd = torch.clamp(1.0 - equity / peak.clamp(min=1e-4), min=0.0)
            cov_t = eval_env.cov_shrunk[t_i]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_last_reb, eq_dd, port_vol, k)
            mu, tau_mult = actor(s_odd, s_even)
            if record_gates and actor.last_gates is not None:
                gates_acc.append(actor.last_gates[0])
                if actor.last_micro_ratio_t is not None:
                    micro_ratios_t.append(actor.last_micro_ratio_t)
            w_exec = project_weights_1h_v2_torch(
                mu,
                w_prev,
                alive_t,
                eval_env.v_eff[t_i],
                eval_env.vol_ref[t_i],
                cov_t,
                eval_env.p_corr[t_i],
                eval_env.mkt_beta[t_i],
                eq_dd,
                eval_env.mom6[t_i],
                eval_env.mom24[t_i],
                eval_env.oi_d24[t_i],
                eval_env.v_ratio[t_i],
                env_cfg,
                tau_mult=tau_mult,
                brake_strength=cfg.brake_strength,
                ema_cover=cfg.ema_cover,
                rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut,
                m_mkt_t=eval_env.m_mkt[t_i],
                apply_deadband=(k > 0),
                deadband_scale_curric=1.0,
            )
            dw_last_reb = w_exec - w_prev
            brake_cd = torch.clamp(brake_cd - 1.0, min=0.0)
            last_trade_k = k
        else:
            n_offreb_bars += 1
            w_exec, brake_cd = _inter_rebalance_emergency_brake_torch(
                w_prev,
                alive_t,
                eval_env.mom6[t_i],
                eval_env.mom24[t_i],
                eval_env.oi_d24[t_i],
                eval_env.v_ratio[t_i],
                env_cfg,
                brake_strength=cfg.brake_strength,
                a_cov=a_cov,
                cooldown=brake_cd,
            )
            n_offreb_fired_t = n_offreb_fired_t + (torch.abs(w_exec - w_prev).max() > 1e-6).to(torch.int32)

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

    info: dict = {
        'off_reb_brake_bar_frac': round(float(n_offreb_fired_t.item()) / float(max(n_offreb_bars, 1)), 5),
    }
    if record_gates and gates_acc:
        g_mat = torch.stack(gates_acc, dim=0).cpu().numpy()
        info['gate_mean'] = [round(float(x), 4) for x in g_mat.mean(axis=0)]
        info['gate_std'] = [round(float(x), 4) for x in g_mat.std(axis=0)]
        if micro_ratios_t:
            info['micro_to_macro_rms_mean'] = round(float(torch.stack(micro_ratios_t).mean().item()), 4)
    return w_out.cpu().numpy(), info


def train_cvar_shac_1h_v2_fold_seed(
    bundle: HourlyMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: EnvConfig1HV2,
    reward_cfg: RewardConfig1HV2,
    cfg: CVaRSHACConfig1HV2,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    env_cached: Fast1HCryptoEnv | None = None,
) -> tuple[ModeBV2MacroMicroActor, CVaR1HCritic, dict]:
    """Mode B v2 CVaR_20%-SHAC Trainer: Warm-Start Steady-State + Cost/Deadzone Curriculum + Multi-Day Horizon."""
    enforce_exact_fp32_cuda_v14()
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    env = env_cached if env_cached is not None else Fast1HCryptoEnv(
        bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        use_prem168_mkt_vol=cfg.use_prem168_mkt_vol,
    )

    actor = build_1h_v2_actor(cfg, bundle.odd_names, bundle.even_names, device=dev)
    critic = build_1h_v2_critic(cfg, bundle.odd_names, bundle.even_names, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_params, even_params, sub_params = actor.param_groups_1h()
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

    n_it = max(int(cfg.total_iters), 1)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(n_it - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    # Reserve `reb` bars at start of training slice for causal warm-start `t_starts - reb`!
    warm_pad = reb if bool(cfg.warm_start_steady_state) else 0
    min_t_start = max(int(split.train_start) + warm_pad + 1, warm_pad + 1)
    max_start = max(min_t_start + 1, min(int(split.train_end), env.T - 1) - H - 2)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    coin_keep: torch.Tensor | None = None
    if 0.5 < float(cfg.u16_bag_frac) < 1.0 and env.N >= 8:
        rng_np = np.random.default_rng(int(seed) + 313)
        k_keep = max(min(10, env.N - 1), int(round(env.N * float(cfg.u16_bag_frac))))
        k_keep = min(k_keep, env.N)
        chosen = rng_np.choice(env.N, size=k_keep, replace=False).tolist()
        if int(bundle.btc_idx) not in chosen and 0 <= int(bundle.btc_idx) < env.N:
            chosen[0] = int(bundle.btc_idx)
        cmask = torch.zeros(env.N, dtype=torch.float32, device=dev)
        cmask[chosen] = 1.0
        coin_keep = cmask.unsqueeze(0)

    ch_drop_p = torch.zeros(actor.odd_dim, dtype=torch.float32, device=dev)
    if not cfg.hard_mask_price:
        ch_drop_p[actor.idx_price] = float(cfg.drop_price_p)
    if not cfg.hard_mask_carry:
        ch_drop_p[actor.idx_carry] = float(cfg.drop_carry_p)
    if not cfg.hard_mask_crowd:
        ch_drop_p[actor.idx_crowd] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    swa_start = min(n_it - 1, int(math.floor(n_it * float(cfg.swa_start_frac))))
    swa_acc: dict[str, torch.Tensor] | None = None
    swa_cnt = 0

    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))

    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)
    c_stride = max(int(cfg.critic_step_stride), 1)
    a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))
    hrs_mod8_np = bundle.timestamps.hour.to_numpy(np.int64) % 8
    fw_cand_np = np.flatnonzero(
        (np.arange(len(hrs_mod8_np)) >= min_t_start)
        & (np.arange(len(hrs_mod8_np)) < max_start)
        & (hrs_mod8_np == 6)
    )
    fw_cand_t = torch.from_numpy(fw_cand_np.astype(np.int64)).to(dev) if len(fw_cand_np) > 0 else None

    for it in range(n_it):
        frac = float(it) / max(float(n_it - 1), 1.0)
        # Cost, L1 deadzone, and Macro-Anchor warmup curriculum!
        cost_curric = float(cfg.cost_curric_start_mult) + (float(cfg.cost_curric_end_mult) - float(cfg.cost_curric_start_mult)) * frac
        db_curric = float(cfg.deadband_curric_start) + (float(cfg.deadband_curric_end) - float(cfg.deadband_curric_start)) * frac
        if n_it <= 4:
            # Tiny smoke runs keep micro active so gradients flow to micro head during 2-iter unit tests
            micro_scale_now = 1.0
        elif frac < float(cfg.micro_warmup_frac):
            micro_scale_now = 0.0
        else:
            ramp_span = max(float(cfg.micro_ramp_end_frac) - float(cfg.micro_warmup_frac), 1e-4)
            micro_scale_now = min(1.0, (frac - float(cfg.micro_warmup_frac)) / ramp_span)

        use_anti = bool(cfg.use_antithetic_envs) and (B >= 2) and ((B % 2) == 0)
        B_s = (B // 2) if use_anti else B

        if bool(env_cfg.funding_window_only) and fw_cand_t is not None and len(fw_cand_t) > 0:
            # Exact train/eval alignment: anchor trajectories strictly on pre-funding `hour % 8 == 6`!
            pick = torch.randint(0, len(fw_cand_t), (B_s,), dtype=torch.long, device=dev, generator=gen_gpu)
            t_starts = fw_cand_t[pick]
        else:
            t_starts = torch.randint(min_t_start, max_start, (B_s,), dtype=torch.long, device=dev, generator=gen_gpu)
        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B_s, device=dev, generator=gen_gpu)) * cost_curric
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B_s, 1), device=dev, generator=gen_gpu))
        vol_mult_coin = torch.exp(-0.10 + 0.20 * torch.rand((B_s, env.N), device=dev, generator=gen_gpu))

        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B_s, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0,
            0.08,
        ) * (torch.rand(B_s, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)

        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = (
            (torch.rand(B_s, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask = (
            (torch.rand((B_s, 1, actor.odd_dim), device=dev, generator=gen_gpu) >= ch_drop_p.view(1, 1, -1)).to(torch.float32)
            if use_stream_drop
            else None
        )
        if use_anti:
            t_starts = torch.cat([t_starts, t_starts], dim=0)
            cost_mult_b = torch.cat([cost_mult_b, cost_mult_b], dim=0)
            vol_mult_b = torch.cat([vol_mult_b, vol_mult_b], dim=0)
            vol_mult_coin = torch.cat([vol_mult_coin, vol_mult_coin], dim=0)
            dd_init = torch.cat([dd_init, dd_init], dim=0)
            if drop_mask is not None:
                drop_mask = torch.cat([drop_mask, drop_mask], dim=0)
            if odd_ch_mask is not None:
                odd_ch_mask = torch.cat([odd_ch_mask, odd_ch_mask], dim=0)

        # Differentiable steady-state warm-start `w_prev` from `t_starts - reb`:
        # Keeps gradients ATTACHED through `w_prev` so slow Carry/Crowd streams (ac24~0.99) held inside the L1
        # proximal deadband still receive 100% holding-portfolio return & risk gradients (zero deadband starvation!),
        # while h_step=0 still pays full steady-state turnover cost & experiences the real L1 deadband!
        actor.train()
        opt_a.zero_grad(set_to_none=True)
        if bool(cfg.warm_start_steady_state):
            t_pre = torch.clamp(t_starts - reb, min=1)
            w0_zero = torch.zeros((B, env.N), dtype=torch.float32, device=dev)
            dw0_zero = torch.zeros_like(w0_zero)
            cov_pre = env.cov_shrunk[t_pre]
            cov_pre_jit = cov_pre * (vol_mult_b.unsqueeze(-1) ** 2)
            s_o_pre, s_e_pre = env.build_obs_fast(t_pre, w0_zero, dw0_zero, dd_init, torch.zeros(B, device=dev), 0)
            al_pre = env.alive[t_pre].to(torch.float32)
            if coin_keep is not None:
                al_pre = al_pre * coin_keep
                s_o_pre = s_o_pre * coin_keep.unsqueeze(-1)
                s_e_pre = s_e_pre * coin_keep.unsqueeze(-1)
            s_o_pre_in = (s_o_pre * odd_ch_mask) if odd_ch_mask is not None else s_o_pre
            mu_pre, tau_pre = actor(s_o_pre_in, s_e_pre, drop_carry_mask=drop_mask, micro_scale=micro_scale_now)
            w_prev = project_weights_1h_v2_torch(
                mu_pre,
                w0_zero,
                al_pre,
                env.v_eff[t_pre] * vol_mult_coin,
                env.vol_ref[t_pre],
                cov_pre_jit,
                env.p_corr[t_pre],
                env.mkt_beta[t_pre],
                dd_init,
                env.mom6[t_pre],
                env.mom24[t_pre],
                env.oi_d24[t_pre],
                env.v_ratio[t_pre],
                env_cfg,
                tau_mult=tau_pre,
                brake_strength=cfg.brake_strength,
                ema_cover=cfg.ema_cover,
                rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut,
                m_mkt_t=env.m_mkt[t_pre],
                ema_alpha_override=1.0,
                apply_deadband=False,
            )
            dw_last_reb = torch.zeros_like(w_prev)
        else:
            w_prev = torch.zeros((B, env.N), dtype=torch.float32, device=dev)
            dw_last_reb = torch.zeros_like(w_prev)

        rw_state = RewardState1H(
            equity=1.0 - dd_init,
            peak=torch.ones(B, dtype=torch.float32, device=dev),
            ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, int(reward_cfg.sq_window_bars), env.N), dtype=torch.float32, device=dev),
            c_scale2_hist=torch.zeros((B, int(reward_cfg.sq_window_bars), env.N), dtype=torch.float32, device=dev),
            hist_ptr=0,
            sq_window=int(reward_cfg.sq_window_bars),
        )

        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        coin_net_cum = torch.zeros((B, env.N), dtype=torch.float32, device=dev)
        gate_reg_acc = torch.tensor(0.0, device=dev)
        micro_reg_acc = torch.tensor(0.0, device=dev)
        n_reb_steps = 0
        discount = 1.0
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        buf_rew: list[torch.Tensor] = []
        gross_ret_seq: list[torch.Tensor] = []
        cost_1x_seq: list[torch.Tensor] = []
        dw_l1_seq: list[torch.Tensor] = []
        brake_cd = torch.zeros((B, env.N), dtype=torch.float32, device=dev)
        use_vrex = (float(cfg.w_vrex_coin) > 0.0) or (float(cfg.w_vrex_worst) > 0.0)

        # Funding-window alignment offset: if funding_window_only, shift phase cleanly using batch mod 8
        for h_step in range(H):
            t_obs = torch.clamp(t_starts + h_step, max=env.T - 1)
            t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = env.cov_shrunk[t_obs]
            cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
            s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step)
            alive_t = env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3

            is_reb = (h_step % reb) == 0
            if is_reb:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                mu, tau_mult = actor(s_odd_in, s_even, drop_carry_mask=drop_mask, micro_scale=micro_scale_now)
                if float(cfg.gate_reg_coef) > 0.0 and actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                    gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_1h(actor.last_simplex_w, actor.last_avail_mask)
                if float(cfg.micro_l2_coef) > 0.0 and actor.last_micro_mu is not None:
                    micro_reg_acc = micro_reg_acc + (actor.last_micro_mu * actor.last_micro_mu).mean()
                n_reb_steps += 1
                if noise_sd > 0.0:
                    if use_anti:
                        eps_h = torch.randn((B_s, env.N), dtype=mu.dtype, device=dev, generator=gen_gpu)
                        eps = torch.cat([eps_h, -eps_h], dim=0)
                    else:
                        eps = torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu)
                    act_raw = mu + eps * noise_sd
                else:
                    act_raw = mu
                use_free_init = (h_step == 0) and (not bool(cfg.warm_start_steady_state))
                w_exec = project_weights_1h_v2_torch(
                    act_raw,
                    w_prev,
                    alive_t,
                    env.v_eff[t_obs] * vol_mult_coin,
                    env.vol_ref[t_obs],
                    cov_t_jit,
                    env.p_corr[t_obs],
                    env.mkt_beta[t_obs],
                    eq_dd,
                    env.mom6[t_obs],
                    env.mom24[t_obs],
                    env.oi_d24[t_obs],
                    env.v_ratio[t_obs],
                    env_cfg,
                    tau_mult=tau_mult,
                    brake_strength=cfg.brake_strength,
                    ema_cover=cfg.ema_cover,
                    rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut,
                    m_mkt_t=env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if use_free_init else None,
                    apply_deadband=(not use_free_init),
                    deadband_scale_curric=db_curric,
                )
                dw_last_reb = (w_exec - w_prev).detach() if use_free_init else (w_exec - w_prev)
                brake_cd = torch.clamp(brake_cd - 1.0, min=0.0)
            else:
                w_exec, brake_cd = _inter_rebalance_emergency_brake_torch(
                    w_prev,
                    alive_t,
                    env.mom6[t_obs],
                    env.mom24[t_obs],
                    env.oi_d24[t_obs],
                    env.v_ratio[t_obs],
                    env_cfg,
                    brake_strength=cfg.brake_strength,
                    a_cov=a_cov,
                    cooldown=brake_cd,
                )

            w_prev_rew = w_exec.detach() if (h_step == 0 and not bool(cfg.warm_start_steady_state)) else w_prev
            rew, rw_state, r_comp = reward_step_1h_v2_torch(
                rw_state,
                w_exec,
                w_prev_rew,
                env.ret1[t_ret],
                env.funding[t_ret],
                env.vol_ref[t_obs],
                env.v6[t_obs],
                env.mkt_beta[t_obs],
                cov_t,
                alive_t,
                reward_cfg,
                cost_mult_b=cost_mult_b,
                m_mkt_t=env.m_mkt[t_obs],
                is_rebalance_bar=is_reb,
                return_components=True,
            )
            gross_ret_seq.append(r_comp['gross_ret'])
            cost_1x_seq.append(r_comp['cost_1x'])
            dw_l1_seq.append(r_comp['dw_l1'])
            if use_vrex:
                coin_net_cum = coin_net_cum + discount * r_comp['coin_net_norm']
            traj_rew = traj_rew + discount * rew
            discount *= float(cfg.gamma)
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            w_prev = w_exec

        # Attached trajectory DD + Deterministic 1x/2x/3x Stress + Annualized TO Budget Barrier!
        cost_1x_stack = torch.stack(cost_1x_seq, dim=1)
        dw_l1_stack = torch.stack(dw_l1_seq, dim=1)
        traj_pens = compute_attached_trajectory_penalties_1h_v2(
            torch.stack(gross_ret_seq, dim=1),
            cost_1x_stack,
            dw_l1_stack,
            reward_cfg,
            dd_init=dd_init,
        )

        t_term = torch.clamp(t_starts + H, max=env.T - 1)
        if bool(cfg.attach_terminal_dd):
            eq_dd_t = traj_pens['final_dd_1x']
        else:
            eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_term = env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
        s_odd_t, s_even_t = env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_t, port_vol_t, H)
        if coin_keep is not None:
            cm3 = coin_keep.unsqueeze(-1)
            s_odd_t = s_odd_t * cm3
            s_even_t = s_even_t * cm3

        term_cvar = target_critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=cfg.lambda_cvar)
        ep_val = traj_rew - traj_pens['total_traj_pen'] + discount * term_cvar
        if use_vrex:
            al_end = env.alive[t_term].to(torch.float32) * (coin_keep if coin_keep is not None else 1.0)
            vrex_pen = compute_cross_coin_vrex_penalty_1h_v2(
                coin_net_cum,
                al_end,
                w_vrex_coin=float(cfg.w_vrex_coin),
                w_vrex_worst=float(cfg.w_vrex_worst),
                k_groups=int(cfg.vrex_k_groups),
                gen=gen_gpu,
            )
            ep_val = ep_val - vrex_pen
        if float(cfg.eta_dro) > 0.0 and k_dro < B:
            if use_anti:
                pair_val = 0.5 * (ep_val[:B_s] + ep_val[B_s:])
                k_dro_p = max(1, int(math.ceil(B_s * float(cfg.dro_alpha))))
                worst_vals = torch.topk(pair_val, k=min(k_dro_p, B_s), largest=False).values.mean()
                obj = (1.0 - float(cfg.eta_dro)) * pair_val.mean() + float(cfg.eta_dro) * worst_vals
            else:
                worst_vals = torch.topk(ep_val, k=k_dro, largest=False).values.mean()
                obj = (1.0 - float(cfg.eta_dro)) * ep_val.mean() + float(cfg.eta_dro) * worst_vals
        else:
            obj = ep_val.mean()
        act_reg = float(cfg.action_reg_coef) * (w_prev * w_prev).sum(dim=-1).mean()
        gate_reg = (float(cfg.gate_reg_coef) * gate_reg_acc / float(max(n_reb_steps, 1))) if n_reb_steps > 0 else 0.0
        mic_reg = (float(cfg.micro_l2_coef) * micro_reg_acc / float(max(n_reb_steps, 1))) if n_reb_steps > 0 else 0.0
        actor_loss = -obj + act_reg + gate_reg + mic_reg
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(odd_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(even_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(sub_params, float(cfg.max_grad_norm))
        opt_a.step()
        last_actor_loss_t = actor_loss.detach()

        with torch.no_grad():
            step_credit = (
                compute_bellman_step_credit_1h_v2(traj_pens, cost_1x_stack, dw_l1_stack, float(cfg.gamma))
                if bool(cfg.use_bellman_step_credit)
                else None
            )
            q_next_seq = [target_critic(buf_odd[h_s], buf_even[h_s]) for h_s in range(1, H)]
            q_next_seq.append(target_critic(s_odd_t.detach(), s_even_t.detach()))
            q_targets: list[torch.Tensor] = [torch.zeros((B, 10), device=dev) for _ in range(H)]
            running_q = q_next_seq[H - 1]
            for h_s in range(H - 1, -1, -1):
                r_raw_h = (buf_rew[h_s] - step_credit[:, h_s]) if step_credit is not None else buf_rew[h_s]
                r_h = r_raw_h.unsqueeze(-1)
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

        if it >= swa_start:
            with torch.no_grad():
                sd_now = actor.state_dict()
                if swa_acc is None:
                    swa_acc = {k: v.detach().float().clone() for k, v in sd_now.items()}
                else:
                    for k, v in sd_now.items():
                        swa_acc[k].add_(v.detach().float())
                swa_cnt += 1

    if swa_acc is not None and swa_cnt > 0:
        inv_n = 1.0 / float(swa_cnt)
        base_dtypes = {k: v.dtype for k, v in actor.state_dict().items()}
        actor.load_state_dict({k: (v * inv_n).to(dtype=base_dtypes[k]) for k, v in swa_acc.items()})

    val_t0, val_t1 = int(split.val_start), int(split.val_end) - 1
    w_val_oos, val_summary = None, None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_1h_v2_actor(
            actor, env, env_cfg, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False
        )
        vm_f = eval_val_r6_metrics_batch_1h(
            w_val_oos[None, :, :],
            bundle,
            split.val_start,
            split.val_end,
            fee_rate=reward_cfg.fee_rate,
            impact_coef_1h=reward_cfg.impact_coef_1h,
            funding_reward_mult=reward_cfg.funding_reward_mult,
            w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {k: round(float(vm_f[k][0]), 4) for k in ('sr1', 'sr2', 'r6_sr', 'calmar2', 'J')}

    w_test_oos, roll_info = deterministic_rollout_1h_v2_actor(
        actor, env, env_cfg, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    flog = {
        'refit': split.refit,
        'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'gate_mean': roll_info.get('gate_mean'),
        'gate_std': roll_info.get('gate_std'),
        'micro_to_macro_rms_mean': roll_info.get('micro_to_macro_rms_mean'),
        'off_reb_brake_bar_frac': roll_info.get('off_reb_brake_bar_frac'),
        'swa_count': int(swa_cnt),
        'val_metrics': val_summary,
        'w_val_oos': w_val_oos,
        'w_test_oos': w_test_oos,
    }
    return actor, critic, flog


def export_colab_v2_spec_dict() -> dict:
    """Export complete Colab-L4-ready Mode B v2.2 training specification (tf32=False, 6 seeds x 6 folds x 4 families)."""
    base_cfg = CVaRSHACConfig1HV2()
    return {
        'version': 'rl_crypto_1h_mode_b_v2_2_lowto',
        'allow_tf32_disabled': True,
        'seeds_gpu': [21101, 21202, 21303, 21404, 21505, 21606],
        'purge_bars_1h': 168,
        'fee_rate': DEFAULT_FEE_RATE_1H,
        'impact_coef_1h': DEFAULT_IMPACT_COEF_1H,
        'families': [
            {
                'spec': fam.to_dict(),
                'env_cfg': fam.build_env_cfg().to_dict(),
                'reward_cfg': fam.build_reward_cfg().to_dict(),
                'shac_cfg': fam.build_shac_cfg(base_cfg).to_dict(),
            }
            for fam in MODE_B_V2_FAMILIES
        ],
    }
