"""V17 Native 1-Hour Dynamic-Prefix Equivariant Actor & Critic Adapter.

Strictly isolated inside `opt_lab/agent06_architecture/`.
Zero hardcoded column indices — resolves all odd/even streams dynamically from
`odd_names` / `even_names` via `resolve_1h_stream_spec` (`hourly_1h/models_1h_gpu.py`).

Brings all 3 V17 breakthroughs cleanly to Mode B 1h RL:
  1. Vectorized `MultiScaleCausalTemporalEncoderV17` (12h-24h intraday causal trajectory shape + O(1) rolling buffer).
  2. `EvenGatedPairDiffAttentionV17` (pure cross-sectional contrast + SSMax N-invariance).
  3. `TurnoverAwareInertialHeadV17` (smooth quartic deadzone directly combating 1h fee-bleed!).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from roles.rsi_20261115.rl_crypto_next.core_env import PORT_EVEN_DIM, PORT_ODD_DIM
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    StreamSpec1H,
    _compute_1h_squeeze_trigger_torch,
    resolve_1h_stream_spec,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import _project_c0_v15_zc_torch
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    EvenGatedPairDiffAttentionV17,
    EvenQuantileCritic10V17,
    MultiScaleCausalTemporalEncoderV17,
    RollingTemporalBufferV17,
    TurnoverAwareInertialHeadV17,
    _inv_bounded_sigmoid,
    enforce_exact_fp32_v17,
)


@dataclass
class V17Config1H:
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 16
    temp_max_len: int = 24
    temp_scale: float = 0.35
    use_temporal: bool = True
    n_heads: int = 4
    d_qk: int = 6
    attn_scale: float = 0.45
    use_layerscale: bool = True
    use_regime_layerscale: bool = False
    layerscale_beta: float = 3.0
    alpha_attn_init: float = 0.12
    alpha_temp_init: float = 0.18
    alpha_max: float = 0.75
    tau_gate: float = 0.50
    stream_target_rms: float = 0.35
    odd_skip_scale: float = 0.25
    carry_mode: str = 'full'  # 'full' | 'basis_only' | 'fund_only'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_inertial_head: bool = True
    inertial_mode: str = 'weight_space'  # 'weight_space' (recommended) | 'score_space' | 'none'
    # Tighter anti-fee-death inertia bounds calibrated for native 1h trading
    inertia_g_min: float = 0.04
    inertia_g_max: float = 0.50
    deadzone_min: float = 0.025
    deadzone_max: float = 0.32
    raw_score_scale: float = 0.25

    def to_dict(self) -> dict:
        return asdict(self)


class EquivariantV17Actor1H(nn.Module):
    """Drop-in replacement for `StreamNorm1HActor` with V17 Temporal + PairDiff + 1h Anti-Fee-Death Inertial Head."""

    def __init__(
        self,
        odd_names: Sequence[str],
        even_names: Sequence[str],
        cfg: V17Config1H | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V17Config1H()
        c = self.cfg
        self.stream_spec: StreamSpec1H = resolve_1h_stream_spec(odd_names, even_names)
        self.odd_dim = self.stream_spec.state_odd_dim
        self.even_dim = self.stream_spec.state_even_dim
        self.d_model = int(c.d_model)
        self.carry_mode = str(c.carry_mode)
        self.hard_mask_price = bool(c.hard_mask_price)
        self.hard_mask_carry = bool(c.hard_mask_carry)
        self.hard_mask_crowd = bool(c.hard_mask_crowd)
        self.tau_gate = float(c.tau_gate)
        self.stream_target_rms = float(c.stream_target_rms)
        self.odd_skip_scale = float(c.odd_skip_scale)
        self.attn_scale = float(c.attn_scale)
        self.temp_scale = float(c.temp_scale)
        self.use_layerscale = bool(c.use_layerscale)
        self.use_regime_layerscale = bool(c.use_regime_layerscale) and self.use_layerscale
        self.layerscale_beta = max(float(c.layerscale_beta), 0.25)
        self.alpha_max = float(c.alpha_max)
        self.use_temporal = bool(c.use_temporal)
        self.use_inertial_head = bool(c.use_inertial_head)
        self.inertial_mode = str(c.inertial_mode) if self.use_inertial_head else 'none'
        self.raw_score_scale = float(c.raw_score_scale)
        self.port_w_prev_idx = int(self.stream_spec.port_odd_idx[0])

        p_idx = self.stream_spec.price_idx
        if self.carry_mode == 'basis_only':
            c_idx = self.stream_spec.carry_basis_idx or self.stream_spec.carry_full_idx
        elif self.carry_mode == 'fund_only':
            c_idx = self.stream_spec.carry_fund_idx or self.stream_spec.carry_full_idx
        else:
            c_idx = self.stream_spec.carry_full_idx
        k_idx = self.stream_spec.crowd_idx

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(k_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(self.stream_spec.even_xs_idx, dtype=torch.long), persistent=False)

        # Strict exogenous odd & even stream sealing (excludes portfolio channels from temporal encoder!)
        odd_mask = torch.zeros(self.odd_dim, dtype=torch.float32)
        if not self.hard_mask_price:
            for ch in p_idx:
                odd_mask[ch] = 1.0
        if not self.hard_mask_carry:
            for ch in c_idx:
                odd_mask[ch] = 1.0
        if not self.hard_mask_crowd:
            for ch in k_idx:
                odd_mask[ch] = 1.0
        self.register_buffer('odd_stream_mask', odd_mask.view(1, 1, -1), persistent=False)

        carry_ch_mask = torch.zeros(self.odd_dim, dtype=torch.float32)
        for ch in c_idx:
            carry_ch_mask[ch] = 1.0
        self.register_buffer('carry_odd_mask', carry_ch_mask.view(1, 1, -1), persistent=False)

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

        temp_even_mask = even_mask.clone()
        for ch in range(self.stream_spec.market_even_dim, self.even_dim):
            temp_even_mask[ch] = 0.0
        self.register_buffer('temp_even_mask', temp_even_mask.view(1, 1, -1), persistent=False)

        self.enc_price = nn.Linear(len(p_idx), self.d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), self.d_model, bias=False)
        self.enc_crowd = nn.Linear(len(k_idx), self.d_model, bias=False)

        self.even_enc = nn.Sequential(
            nn.Linear(self.even_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.d_coll = 12
        self.coll_glob_proj = nn.Sequential(nn.Linear(3, self.d_coll), nn.LayerNorm(self.d_coll), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(3, self.d_model), nn.LayerNorm(self.d_model), nn.Tanh())

        self.temporal_enc: MultiScaleCausalTemporalEncoderV17 | None = (
            MultiScaleCausalTemporalEncoderV17(
                odd_in_dim=self.odd_dim,
                even_in_dim=self.even_dim,
                d_model=self.d_model,
                d_temp=int(c.d_temp),
            )
            if self.use_temporal
            else None
        )
        self.even_ctx_ln = nn.LayerNorm(self.d_model)

        reg_in = self.even_dim + len(self.stream_spec.even_xs_idx)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(
            nn.Linear(reg_in + self.d_coll, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 3),
        )
        self.film_coin = nn.Linear(self.d_model, 3, bias=False)
        self.carry_brake = nn.Linear(self.d_model, 1)

        self.pair_attn = EvenGatedPairDiffAttentionV17(
            d_model=self.d_model,
            n_heads=int(c.n_heads),
            d_qk=int(c.d_qk),
        )
        self.film_mid = nn.Linear(self.d_model, self.d_model)
        self.odd_mid = nn.Linear(self.d_model, self.d_model, bias=False)
        self.mu_head = nn.Linear(self.d_model, 1, bias=False)
        self.mu_skip = nn.Linear(self.d_model, 1, bias=False)
        self.gain_head = nn.Linear(self.d_model, 1)

        self.inertial_head: TurnoverAwareInertialHeadV17 | None = (
            TurnoverAwareInertialHeadV17(
                even_ctx_dim=self.d_model,
                g_min=float(c.inertia_g_min),
                g_max=float(c.inertia_g_max),
                dz_min=float(c.deadzone_min),
                dz_max=float(c.deadzone_max),
                hidden_dim=max(16, self.d_model // 2),
            )
            if self.use_inertial_head
            else None
        )

        # Round 7/8: Learnable bounded sign-even LayerScale + Regime-Conditioned Dynamic Residual Gates
        if self.use_layerscale and self.attn_scale > 0.0:
            self.alpha_attn_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(_inv_bounded_sigmoid(c.alpha_attn_init, self.alpha_max) / self.layerscale_beta, dtype=torch.float32)
            )
            if self.use_regime_layerscale:
                self.res_gate_reg_attn: nn.Linear | None = nn.Linear(reg_in, 1, bias=False)
                self.res_gate_coin_attn: nn.Linear | None = nn.Linear(self.d_model, 1, bias=False)
            else:
                self.res_gate_reg_attn = None
                self.res_gate_coin_attn = None
        else:
            self.register_parameter('alpha_attn_raw', None)
            self.res_gate_reg_attn = None
            self.res_gate_coin_attn = None

        if self.use_layerscale and self.temporal_enc is not None and self.temp_scale > 0.0:
            init_t_raw = _inv_bounded_sigmoid(c.alpha_temp_init, self.alpha_max) / self.layerscale_beta
            self.alpha_temp_odd_raw: nn.Parameter | None = nn.Parameter(torch.tensor(init_t_raw, dtype=torch.float32))
            self.alpha_temp_even_raw: nn.Parameter | None = nn.Parameter(torch.tensor(init_t_raw, dtype=torch.float32))
            self.res_gate_reg_temp: nn.Linear | None = nn.Linear(reg_in, 2, bias=False) if self.use_regime_layerscale else None
        else:
            self.register_parameter('alpha_temp_odd_raw', None)
            self.register_parameter('alpha_temp_even_raw', None)
            self.res_gate_reg_temp = None

        self.last_gates: torch.Tensor | None = None
        self.last_simplex_w: torch.Tensor | None = None
        self.last_avail_mask: torch.Tensor | None = None
        self.last_even_ctx: torch.Tensor | None = None
        self.last_alpha_attn: float = float(c.alpha_attn_init) if (self.use_layerscale and self.attn_scale > 0.0) else float(self.attn_scale)
        self.last_alpha_attn_std: float = 0.0
        self.last_alpha_temp_odd: float = (
            float(c.alpha_temp_init) if (self.use_layerscale and self.temporal_enc is not None and self.temp_scale > 0.0)
            else (float(self.temp_scale) if self.temporal_enc is not None else 0.0)
        )
        self.last_alpha_temp_even: float = self.last_alpha_temp_odd

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (
                self.mu_head, self.mu_skip, self.carry_brake, self.gain_head,
            ):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)
        _ortho_init(self.carry_brake, gain=0.8)
        with torch.no_grad():
            self.carry_brake.bias.fill_(-1.0)
            self.gain_head.bias.zero_()
        if self.res_gate_reg_attn is not None:
            _ortho_init(self.res_gate_reg_attn, gain=0.12)
        if self.res_gate_coin_attn is not None:
            _ortho_init(self.res_gate_coin_attn, gain=0.10)
        if self.res_gate_reg_temp is not None:
            _ortho_init(self.res_gate_reg_temp, gain=0.12)
        _ortho_init(self.mu_head, gain=0.50)
        _ortho_init(self.mu_skip, gain=0.25)

    def apply_weight_space_inertia(
        self,
        w_target: torch.Tensor,
        w_prev: torch.Tensor,
        alive: torch.Tensor,
        *,
        max_coin: float = 0.18,
        is_sq_cover: torch.Tensor | None = None,
        a_cov: float = 0.68,
    ) -> torch.Tensor:
        assert self.inertial_head is not None and self.last_even_ctx is not None
        return self.inertial_head.forward_weight_space(
            w_target, w_prev, self.last_even_ctx, alive, max_coin=max_coin, is_sq_cover=is_sq_cover, a_cov=a_cov
        )

    def get_alpha_attn(self) -> torch.Tensor | float:
        if self.attn_scale <= 0.0:
            return 0.0
        if self.alpha_attn_raw is not None:
            return self.alpha_max * torch.sigmoid(self.layerscale_beta * self.alpha_attn_raw)
        return self.attn_scale

    def get_alpha_temp_odd(self) -> torch.Tensor | float:
        if self.temporal_enc is None or self.temp_scale <= 0.0:
            return 0.0
        if self.alpha_temp_odd_raw is not None:
            return self.alpha_max * torch.sigmoid(self.layerscale_beta * self.alpha_temp_odd_raw)
        return self.temp_scale

    def get_alpha_temp_even(self) -> torch.Tensor | float:
        if self.temporal_enc is None or self.temp_scale <= 0.0:
            return 0.0
        if self.alpha_temp_even_raw is not None:
            return self.alpha_max * torch.sigmoid(self.layerscale_beta * self.alpha_temp_even_raw)
        return self.temp_scale

    def param_groups_1h(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        odd_mods: list[nn.Module] = [self.enc_price, self.enc_carry, self.enc_crowd, self.odd_mid, self.mu_head, self.mu_skip]
        sub_mods: list[nn.Module] = [self.pair_attn, self.carry_brake, self.gain_head, self.coll_glob_proj, self.coll_coin_proj]
        if self.temporal_enc is not None:
            sub_mods.append(self.temporal_enc)
        for m_ls in (self.res_gate_reg_attn, self.res_gate_coin_attn, self.res_gate_reg_temp):
            if m_ls is not None:
                sub_mods.append(m_ls)
        odd_p = [p for m in odd_mods for p in m.parameters()]
        sub_p = [p for m in sub_mods for p in m.parameters()]
        for p_ls in (self.alpha_attn_raw, self.alpha_temp_odd_raw, self.alpha_temp_even_raw):
            if p_ls is not None:
                sub_p.append(p_ls)
        used = {id(p) for p in odd_p} | {id(p) for p in sub_p}
        even_p = [p for p in self.parameters() if id(p) not in used]
        return odd_p, even_p, sub_p

    def init_rolling_buffer(
        self,
        batch_size: int,
        n_coins: int,
        *,
        max_len: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> RollingTemporalBufferV17 | None:
        if self.temporal_enc is None:
            return None
        dev = device if device is not None else self.enc_price.weight.device
        ml = int(max_len) if max_len is not None else int(self.cfg.temp_max_len)
        return RollingTemporalBufferV17(
            batch_size=batch_size,
            max_len=ml,
            n_coins=n_coins,
            d_temp=self.temporal_enc.d_temp,
            d_even_t=self.temporal_enc.d_even_t,
            dtype=dtype,
            device=dev,
        )

    def _sym_rms_lock(self, h_pos: torch.Tensor, h_neg: torch.Tensor, mask_bn: torch.Tensor, *, min_rms: float = 0.015) -> tuple[torch.Tensor, torch.Tensor]:
        m3 = mask_bn.unsqueeze(-1)
        denom = (mask_bn.sum(dim=1, keepdim=True).clamp(min=1.0) * float(h_pos.shape[-1])).unsqueeze(-1)
        e_sym = 0.5 * ((h_pos * h_pos * m3).sum(dim=(1, 2), keepdim=True) + (h_neg * h_neg * m3).sum(dim=(1, 2), keepdim=True)) / denom
        rms = torch.sqrt(e_sym + 1e-12).clamp(min=float(min_rms))
        scale = float(self.stream_target_rms) / rms
        return (h_pos * scale) * m3, (h_neg * scale) * m3

    def _compute_streams_locked(self, s_odd: torch.Tensor, alive: torch.Tensor, carry_scale: torch.Tensor):
        B, N = s_odd.shape[0], s_odd.shape[1]
        z0 = torch.zeros((B, N, self.d_model), dtype=s_odd.dtype, device=s_odd.device)

        if self.hard_mask_price:
            hp_p, hp_n, mp = z0, z0, torch.zeros_like(alive)
        else:
            xp = s_odd.index_select(-1, self.idx_price)
            hp_p, hp_n = self._sym_rms_lock(torch.tanh(self.enc_price(xp)), torch.tanh(self.enc_price(-xp)), alive)
            mp = alive

        if self.hard_mask_carry:
            hc_p, hc_n, mc = z0, z0, torch.zeros_like(alive)
        else:
            xc = s_odd.index_select(-1, self.idx_carry)
            mc = alive * carry_scale.squeeze(-1)
            hc_p, hc_n = self._sym_rms_lock(
                torch.tanh(self.enc_carry(xc)) * carry_scale,
                torch.tanh(self.enc_carry(-xc)) * carry_scale,
                mc,
            )

        if self.hard_mask_crowd:
            hk_p, hk_n, mk = z0, z0, torch.zeros_like(alive)
        else:
            xk = s_odd.index_select(-1, self.idx_crowd)
            k_avail = (xk.abs().sum(dim=-1) > 1e-8).to(s_odd.dtype)
            mk = alive * k_avail
            hk_p, hk_n = self._sym_rms_lock(torch.tanh(self.enc_crowd(xk)), torch.tanh(self.enc_crowd(-xk)), mk)

        avail_3 = torch.stack([mp, mc, mk], dim=-1)
        return hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        seq_odd: torch.Tensor | None = None,
        seq_even: torch.Tensor | None = None,
        rolling_buffer: RollingTemporalBufferV17 | None = None,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        se_masked = s_even * self.even_stream_mask
        alive = (se_masked.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        se_clean = se_masked * af
        h_even = self.even_enc(se_clean) * af

        s_mean = se_clean.sum(dim=1) / n_alive
        s_xs = se_clean.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-12) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        if self.res_gate_reg_temp is not None and self.alpha_temp_odd_raw is not None and self.alpha_temp_even_raw is not None:
            d_temp = torch.tanh(self.res_gate_reg_temp(reg_norm))
            a_temp_odd = (self.alpha_max * torch.sigmoid(self.layerscale_beta * (self.alpha_temp_odd_raw + d_temp[:, 0:1]))).unsqueeze(-1)
            a_temp_even = (self.alpha_max * torch.sigmoid(self.layerscale_beta * (self.alpha_temp_even_raw + d_temp[:, 1:2]))).unsqueeze(-1)
        else:
            a_temp_even = self.get_alpha_temp_even()
            a_temp_odd = self.get_alpha_temp_odd()
        h_temp_p: torch.Tensor | None = None
        h_temp_n: torch.Tensor | None = None
        if self.temporal_enc is not None and rolling_buffer is not None:
            so_m = s_odd * self.odd_stream_mask
            if not self.hard_mask_carry and drop_carry_mask is not None:
                so_m = so_m * (1.0 - (1.0 - carry_scale) * self.carry_odd_mask)
            u_p_t, u_n_t, e_u_t = self.temporal_enc.project_bar(so_m, s_even * self.temp_even_mask, alive)
            u_p_w, u_n_w, e_u_w, al_w = rolling_buffer.push(u_p_t, u_n_t, e_u_t, alive)
            if u_p_w.shape[1] >= 2:
                ht_p, ht_n, he_t = self.temporal_enc.forward_from_projected(u_p_w, u_n_w, e_u_w, al_w)
                h_temp_p, h_temp_n = self._sym_rms_lock(ht_p, ht_n, alive)
                h_even = (h_even + a_temp_even * he_t) * af
        elif self.temporal_enc is not None and seq_odd is not None and seq_even is not None and seq_odd.shape[1] >= 2:
            seq_se_alive = seq_even * self.even_stream_mask.unsqueeze(1)
            alive_seq = (seq_se_alive.abs().sum(dim=-1) > 0).to(s_odd.dtype)
            seq_se_m = seq_even * self.temp_even_mask.unsqueeze(1)
            seq_so_m = seq_odd * self.odd_stream_mask.unsqueeze(1)
            if not self.hard_mask_carry and drop_carry_mask is not None:
                seq_so_m = seq_so_m * (1.0 - (1.0 - carry_scale.unsqueeze(1)) * self.carry_odd_mask.unsqueeze(1))
            alive_seq_eff = alive_seq.clone()
            alive_seq_eff[:, -1] = alive
            ht_p, ht_n, he_t = self.temporal_enc.forward_step(seq_so_m, seq_se_m, alive_seq_eff)
            h_temp_p, h_temp_n = self._sym_rms_lock(ht_p, ht_n, alive)
            h_even = (h_even + a_temp_even * he_t) * af

        hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3 = self._compute_streams_locked(s_odd, alive, carry_scale)

        def _sym_cos(a_p, b_p, a_n, b_n):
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
        even_ctx = self.even_ctx_ln(h_even + 0.5 * ce_coin) * af
        self.last_even_ctx = even_ctx

        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))
        l_coin = self.film_coin(even_ctx)
        c_pen = F.softplus(self.carry_brake(even_ctx), beta=2.0) * 1.2
        logits = (l_glob.unsqueeze(1) + l_coin) / self.tau_gate
        logits = logits - torch.cat([torch.zeros_like(c_pen), c_pen, torch.zeros_like(c_pen)], dim=-1)
        any_av = (avail_3.sum(dim=-1, keepdim=True) > 0.5)
        big_neg = torch.finfo(s_odd.dtype).min / 4.0
        masked_logits = logits.masked_fill((avail_3 < 0.5) & any_av, big_neg)
        w_simp = torch.softmax(masked_logits, dim=-1) * avail_3 * af

        self.last_simplex_w = w_simp
        self.last_avail_mask = avail_3
        g_avg_coin = (w_simp * af).sum(dim=1) / n_alive
        self.last_gates = (g_avg_coin / g_avg_coin.sum(dim=-1, keepdim=True).clamp(min=1e-6)).detach()

        h_mix_p = (w_simp[..., 0:1] * hp_p + w_simp[..., 1:2] * hc_p + w_simp[..., 2:3] * hk_p) * af
        h_mix_n = (w_simp[..., 0:1] * hp_n + w_simp[..., 1:2] * hc_n + w_simp[..., 2:3] * hk_n) * af
        if h_temp_p is not None and h_temp_n is not None:
            h_mix_p = (h_mix_p + a_temp_odd * h_temp_p) * af
            h_mix_n = (h_mix_n + a_temp_odd * h_temp_n) * af

        w_pair, v_pos, v_neg = self.pair_attn.precompute_even_weights(h_mix_p, h_mix_n, even_ctx, alive)
        gamma_mid = 2.0 * torch.sigmoid(self.film_mid(even_ctx)) * af

        if self.attn_scale > 0.0:
            if self.res_gate_reg_attn is not None and self.res_gate_coin_attn is not None and self.alpha_attn_raw is not None:
                d_attn = torch.tanh(self.res_gate_reg_attn(reg_norm).unsqueeze(1) + self.res_gate_coin_attn(even_ctx))
                a_attn = self.alpha_max * torch.sigmoid(self.layerscale_beta * (self.alpha_attn_raw + d_attn)) * af
            else:
                a_attn = self.get_alpha_attn()
            z_p = (h_mix_p + a_attn * self.pair_attn.forward_with_values(v_pos, alive, w_pair)) * af
            z_n = (h_mix_n + a_attn * self.pair_attn.forward_with_values(v_neg, alive, w_pair)) * af
        else:
            a_attn = 0.0
            z_p, z_n = h_mix_p * af, h_mix_n * af
        with torch.no_grad():
            if isinstance(a_attn, torch.Tensor) and a_attn.ndim >= 2:
                al_b = alive > 0.5
                if al_b.any():
                    av = a_attn.squeeze(-1)[al_b]
                    self.last_alpha_attn = float(av.mean().item())
                    self.last_alpha_attn_std = float(av.std(unbiased=False).item()) if av.numel() > 1 else 0.0
                else:
                    self.last_alpha_attn = 0.0
                    self.last_alpha_attn_std = 0.0
            else:
                self.last_alpha_attn = float(a_attn.item()) if isinstance(a_attn, torch.Tensor) else float(a_attn)
                self.last_alpha_attn_std = 0.0
            self.last_alpha_temp_odd = float(a_temp_odd.mean().item()) if isinstance(a_temp_odd, torch.Tensor) else float(a_temp_odd)
            self.last_alpha_temp_even = float(a_temp_even.mean().item()) if isinstance(a_temp_even, torch.Tensor) else float(a_temp_even)
        z_p, z_n = self._sym_rms_lock(z_p, z_n, alive, min_rms=0.05)

        h_mid_p = torch.tanh(self.odd_mid(z_p)) * gamma_mid * af
        h_mid_n = torch.tanh(self.odd_mid(z_n)) * gamma_mid * af
        raw_pos = self.mu_head(h_mid_p).squeeze(-1) + (self.odd_skip_scale * self.mu_skip(z_p).squeeze(-1) if self.odd_skip_scale > 0.0 else 0.0)
        raw_neg = self.mu_head(h_mid_n).squeeze(-1) + (self.odd_skip_scale * self.mu_skip(z_n).squeeze(-1) if self.odd_skip_scale > 0.0 else 0.0)
        raw_pos = raw_pos * alive
        raw_neg = raw_neg * alive

        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        w_raw = 0.5 * (raw_pos - raw_neg) * gain * alive
        w_raw = (w_raw - (w_raw.sum(dim=-1, keepdim=True) / n_alive)) * alive

        if self.inertial_head is not None and self.inertial_mode == 'score_space':
            w_prev_norm = s_odd[:, :, self.port_w_prev_idx] * alive
            w_prop = self.raw_score_scale * torch.tanh(w_raw / max(self.raw_score_scale, 1e-4)) * alive
            w_prop = (w_prop - (w_prop.sum(dim=-1, keepdim=True) / n_alive)) * alive
            mu = self.inertial_head(w_prop, w_prev_norm * self.raw_score_scale, even_ctx, alive)
        else:
            mu = w_raw

        reg_mult = torch.ones(s_odd.shape[0], dtype=s_odd.dtype, device=s_odd.device)
        return mu, reg_mult


def build_v17_1h_pair(
    odd_names: Sequence[str],
    even_names: Sequence[str],
    cfg: V17Config1H | None = None,
    *,
    device: torch.device | str = 'cpu',
) -> tuple[EquivariantV17Actor1H, EvenQuantileCritic10V17]:
    enforce_exact_fp32_v17()
    c = cfg if cfg is not None else V17Config1H()
    actor = EquivariantV17Actor1H(odd_names, even_names, cfg=c).to(device)
    sp = actor.stream_spec
    # Dynamically resolve key 1h alignment odd channels (ZERO hardcoded column indices!)
    align_cands: list[int] = [sp.mom6_idx, sp.mom24_idx, sp.port_odd_idx[1]]
    if sp.carry_fund_idx:
        align_cands.append(sp.carry_fund_idx[0])
    if sp.carry_basis_idx:
        align_cands.append(sp.carry_basis_idx[0])
    if sp.crowd_idx:
        align_cands.append(sp.crowd_idx[0])
    align_unique = tuple(dict.fromkeys(align_cands))
    critic = EvenQuantileCritic10V17(
        odd_dim=actor.odd_dim,
        even_dim=actor.even_dim,
        d_critic=c.d_critic,
        d_odd_sub=max(16, c.d_critic // 2),
        port_w_idx=sp.port_odd_idx[0],
        align_odd_indices=align_unique,
    ).to(device)
    return actor, critic


def project_weights_v17_1h_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    mkt_beta_t: torch.Tensor,
    eq_dd: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: EnvConfig1H,
    *,
    actor: EquivariantV17Actor1H | None = None,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.75,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """Native 1h V17 differentiable C0 projection with weight-space anti-fee-death inertial head (0.00e+00 FP32 odd!)."""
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
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate * mkt_s
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

    trig = _compute_1h_squeeze_trigger_torch(w_target, mom6_t, mom24_t, oi_d24_t, v_ratio_t)
    if float(brake_strength) > 0.0:
        w_target = w_target * (1.0 - float(brake_strength) * trig) * alive_f
        if cfg.zero_center:
            w_target = (w_target - (w_target.sum(dim=-1, keepdim=True) / n_alive)) * alive_f

    alpha = float(ema_alpha_override) if ema_alpha_override is not None else float(cfg.ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    is_sq_cover = (trig > 0.08) & (torch.abs(w_target.detach()) < torch.abs(w_prev.detach()))

    use_learned_inertia = (
        actor is not None
        and actor.inertial_head is not None
        and actor.inertial_mode == 'weight_space'
        and actor.last_even_ctx is not None
        and ema_alpha_override is None
        and apply_deadband
    )
    if use_learned_inertia:
        w = actor.apply_weight_space_inertia(
            w_target, w_prev, alive_f,
            max_coin=float(cfg.max_coin),
            is_sq_cover=is_sq_cover,
            a_cov=a_cov,
        )
    else:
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

    return _project_c0_v15_zc_torch(
        w,
        alive_f,
        max_coin=float(cfg.max_coin),
        max_net=float(cfg.max_net) if cfg.zero_center else 0.50,
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
        zero_center=bool(cfg.zero_center),
    )


class FastV17CryptoEnv1H(Fast1HCryptoEnv):
    """Read-only subclass of `Fast1HCryptoEnv` adding O(1) strictly causal exogenous 1h sequence windows."""

    def __init__(
        self,
        bundle: HourlyMarketBundle,
        *,
        env_cfg: EnvConfig1H,
        reward_cfg: RewardConfig1H,
        device: torch.device | str = 'cuda',
        use_prem168_mkt_vol: bool = True,
        precomputed_v_eff: np.ndarray | None = None,
        precomputed_p_corr: np.ndarray | None = None,
        precomputed_mkt_beta: np.ndarray | None = None,
        precomputed_m_mkt: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            bundle,
            env_cfg=env_cfg,
            reward_cfg=reward_cfg,
            device=device,
            use_prem168_mkt_vol=use_prem168_mkt_vol,
            precomputed_v_eff=precomputed_v_eff,
            precomputed_p_corr=precomputed_p_corr,
            precomputed_mkt_beta=precomputed_mkt_beta,
            precomputed_m_mkt=precomputed_m_mkt,
        )
        af_all = self.alive.to(torch.float32).unsqueeze(-1)
        z_po = torch.zeros((self.T, self.N, PORT_ODD_DIM), dtype=torch.float32, device=self.device)
        z_pe = torch.zeros((self.T, self.N, PORT_EVEN_DIM), dtype=torch.float32, device=self.device)
        self.S_odd_exog = torch.cat([self.X_odd * af_all, z_po], dim=-1)
        self.S_even_exog = torch.cat([self.X_even * af_all, z_pe], dim=-1)

    def build_exogenous_window_fast(
        self,
        t_idx: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal `[B, L, N, C]` exogenous 1h window ending at `t_idx` (`<= t_idx`, zero future leak!)."""
        L = max(int(seq_len), 1)
        offsets = torch.arange(-(L - 1), 1, device=self.device, dtype=torch.long)
        win_idx = (t_idx.unsqueeze(1) + offsets.unsqueeze(0)).clamp(min=0)
        return self.S_odd_exog[win_idx], self.S_even_exog[win_idx]
