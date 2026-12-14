"""V17 Parameter-Efficient Bit-Exact Equivariant Neural Policy Architecture.

Strictly isolated inside `opt_lab/agent06_architecture/`.
Drop-in compatible with V15/V16 CVaR-SHAC training & rollout loops (`actor(s_odd, s_even)`
and `actor(s_odd, s_even, seq_odd=..., seq_even=...)`).

Core Round 1 Architectural Upgrades over V15/V16 (`StreamNormSimplexV15Actor`, 41.8k actor / 23.2k critic):
  1. `MultiScaleCausalTemporalEncoderV17`:
     - Strictly causal depthwise-separable dilated temporal conv + multi-scale exponential-EMA
       state-space filter over recent `(L=12..24)` 4h bars with exact odd/even separation.
     - Extracts trajectory velocity (`u_t - ema_fast`), trend slope (`ema_fast - ema_med`),
       2nd-order curvature (`accelerating squeeze vs decelerating mean-reversion`), and
       strictly sign-even trajectory alignment (`u_t * ema_slow`) & impulse energy.
     - Supports both full-sequence causal mode (`forward_sequence`, verified `0.00e+00` prefix
       invariance under future corruption) and fast endpoint mode (`forward_step`) + `L=1` bypass.
  2. `EvenGatedPairDiffAttentionV17`:
     - Replaces V15's 13.2k-param mean-leaking bipartite gather/scatter router (where ~50% of RMS
       energy was wasted common-mode shift!) with compact multi-head Even-Gated Bilinear
       Cross-Sectional Pair-Difference Attention:
         `m_i^{(h)} = sum_j A_{ij}^{(h)} * G_{ij}^{(h)} * (V_i^{(h)} - V_j^{(h)})`
       implemented algebraically as `(sum_j W_{ij}) V_i - sum_j W_{ij} V_j` in O(B*H*N^2) memory.
     - Combines sign-even structural QK similarity, symmetrized sign-even odd-signal cosine
       alignment, bilinear edge gating `G_{ij}`, and N-invariant Scalable-Softmax (`SSMax`)
       temperature scaling for crisp transfer across `N = 8, 16, 60`.
     - Zero common-mode leakage (constant signals map identically to `0.00e+00`), bit-exact
       `0.00e+00` FP32 sign-odd equivariance, and `0.00e+00` dead-coin leakage.
  3. `TurnoverAwareInertialHeadV17`:
     - Replaces V15's 2-parameter additive inertia bias with a differentiable, regime-adaptive
       inertial policy head with a smooth C-infinity quartic soft-threshold deadzone:
         `delta_t = w_raw_t - w_{t-1}`
         `s_dz = delta_t^4 / (delta_t^4 + dz_even(s_t)^4 + eps)`
         `g_eff = g_even(s_t) * s_dz`
         `w_t = (1 - g_eff) * w_{t-1} + g_eff * w_raw_t` (zero-centered on alive coins)
     - Naturally learns HOLD vs TRADE depending on regime vol, signal conviction, trade size,
       and position reversal sign (`w_raw * w_prev`, strictly sign-even!), with clean cold-start
       passthrough when `w_{t-1} == 0`.
  4. `EvenQuantileCritic10V17`:
     - Compact (~45% fewer params than V14/V16 critic) bit-exact `0.00e+00` sign-even 10-quantile
       CVaR critic with direct sign-even odd-energy features (`|z_odd|`, `z_odd^2`) fixing V16's
       17x starved `enc_odd` gradient flow, plus N-invariant smooth tail pooling (`mean + rms + lse`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import QUANTILE_TAUS_10
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_BASIS_FAST_IDX,
    CARRY_V15_BASIS_ONLY_IDX,
    CARRY_V15_FULL_IDX,
    CROWD_V15_IDX,
    EVEN_CARRY_CROWD_V15_IDX,
    PRICE_V15_FULL_IDX,
    PRICE_V15_PURE_IDX,
    PRICE_V15_SLOW_IDX,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    XS_EVEN_V15_IDX,
    _project_c0_v15_zc_torch,
)


def enforce_exact_fp32_v17() -> None:
    """Enforce IEEE-754 exact FP32 (disable TF32) on CUDA matmul & cuDNN."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _inv_bounded_sigmoid(val: float, max_val: float) -> float:
    """Invert `max_val * sigmoid(raw) == val` safely inside `(0, max_val)`."""
    p = min(max(float(val) / max(float(max_val), 1e-6), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


@dataclass
class V17ArchConfig:
    """Compact parameter-efficient architectural hyperparameters for V17."""

    odd_dim: int = V15_STATE_ODD_DIM
    even_dim: int = V15_STATE_EVEN_DIM
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 16
    temp_max_len: int = 24
    temp_scale: float = 0.35
    use_temporal: bool = True
    n_heads: int = 4
    d_qk: int = 6
    attn_scale: float = 0.45
    # Round 7/8: Frozen default LayerScale; Round 8 regime-conditioned gate strictly opt-in (`False` default for live V17 API freeze!)
    use_layerscale: bool = True
    use_regime_layerscale: bool = False
    layerscale_beta: float = 3.0
    alpha_attn_init: float = 0.12
    alpha_temp_init: float = 0.18
    alpha_max: float = 0.75
    tau_gate: float = 0.50
    stream_target_rms: float = 0.35
    odd_skip_scale: float = 0.25
    price_mode: str = 'full'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_inertial_head: bool = True
    inertial_mode: str = 'weight_space'  # 'weight_space' (recommended, zero double-ZCA/EMA) | 'score_space' | 'none'
    inertia_g_min: float = 0.05
    inertia_g_max: float = 0.55          # Normal rebalance cap (emergency squeeze cover overrides to a_cov=0.68!)
    deadzone_min: float = 0.025
    deadzone_max: float = 0.30
    raw_score_scale: float = 0.25
    port_w_prev_idx: int = 40

    def to_dict(self) -> dict:
        return asdict(self)


# ==============================================================================
# 1. Multi-Scale Causal Depthwise-Separable Conv + Exponential-EMA SSM Encoder
# ==============================================================================
class MultiScaleCausalTemporalEncoderV17(nn.Module):
    """Strictly causal odd/even temporal trajectory encoder over recent L=12..24 bars.

    Guarantees:
      - Bit-exact 0.00e+00 causal prefix invariance (`corrupting >= t0` has 0.00e+00 effect on `< t0`).
      - Bit-exact 0.00e+00 sign-odd trajectory representation & sign-even regime/alignment energy.
      - Bit-exact 0.00e+00 dead-coin masking across every timestep.
      - Ultra-compact parameter footprint (~2.5k-4k params via depthwise-separable + shared EMA bank).
    """

    def __init__(
        self,
        odd_in_dim: int,
        even_in_dim: int,
        d_model: int = 48,
        d_temp: int = 24,
        k_short: int = 4,
        k_dilated: int = 4,
        dilation: int = 3,
    ) -> None:
        super().__init__()
        self.odd_in_dim = int(odd_in_dim)
        self.even_in_dim = int(even_in_dim)
        self.d_model = int(d_model)
        self.d_temp = int(d_temp)
        self.k_short = int(k_short)
        self.k_dilated = int(k_dilated)
        self.dilation = int(dilation)

        # Zero-bias odd bottleneck projection (preserves exact sign-oddness)
        self.odd_in = nn.Linear(self.odd_in_dim, self.d_temp, bias=False)
        # Learnable multi-scale EMA decay logits: fast (~2 bars), med (~6 bars), slow (~16 bars)
        init_decays = torch.tensor([0.65, 0.85, 0.94], dtype=torch.float32)
        init_logits = torch.log(init_decays / (1.0 - init_decays))
        self.ema_logits_odd = nn.Parameter(init_logits.view(3, 1).expand(3, self.d_temp).clone())

        # Strictly causal depthwise temporal conv weights (zero bias, explicit lag taps: [K, D_t])
        # Explicit lag-tap accumulation guarantees 0.00e+00 causal prefix invariance on EVERY CPU/GPU
        # (immune to Winograd/FFT cross-time rounding) with zero permute/reshape overhead!
        self.dw_short_w = nn.Parameter(torch.zeros(self.k_short, self.d_temp))
        self.dw_dilated_w = nn.Parameter(torch.zeros(self.k_dilated, self.d_temp))
        # Initialize as finite-difference / shape detectors (lag=0 positive, older lags contrasting)
        with torch.no_grad():
            short_pat = torch.linspace(0.55, -0.25, self.k_short)
            dil_pat = torch.linspace(0.45, -0.20, self.k_dilated)
            self.dw_short_w.copy_(short_pat.view(-1, 1).expand(-1, self.d_temp))
            self.dw_dilated_w.copy_(dil_pat.view(-1, 1).expand(-1, self.d_temp))

        # Depthwise temporal basis mixer across 5 odd features [vel_fast, vel_med, curv, dw_short, dw_dilated]
        # + zero-bias pointwise mixer (true depthwise-separable factorization: ~850 params vs 5,760 dense!)
        self.odd_basis_mix = nn.Parameter(torch.full((5, self.d_temp), 0.35))
        self.odd_out = nn.Linear(self.d_temp, self.d_model, bias=False)

        # Even temporal branch: bottleneck + 2-scale EMA velocity + sign-even odd trajectory invariants
        self.d_even_t = max(12, (self.d_temp * 3) // 4)
        self.even_in = nn.Linear(self.even_in_dim, self.d_even_t)
        init_e_decays = torch.tensor([0.70, 0.90], dtype=torch.float32)
        init_e_logits = torch.log(init_e_decays / (1.0 - init_e_decays))
        self.ema_logits_even = nn.Parameter(init_e_logits.view(2, 1).expand(2, self.d_even_t).clone())
        # Depthwise mixers for even velocity (2 scales) & odd-derived even energy (3 invariants)
        self.even_vel_mix = nn.Parameter(torch.full((2, self.d_even_t), 0.5))
        self.odd_even_inv_mix = nn.Parameter(torch.full((3, self.d_temp), 0.35))
        fused_even_t = self.d_even_t + self.d_temp
        self.even_out = nn.Sequential(
            nn.Linear(fused_even_t, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        # Compact bottleneck even gate modulating odd temporal bottleneck before odd_out
        self.temp_even_gate = nn.Linear(fused_even_t, self.d_temp)

        _ortho_init(self.odd_in, gain=0.8)
        _ortho_init(self.odd_out, gain=0.55)
        _ortho_init(self.even_in, gain=0.8)
        _ortho_init(self.even_out[0], gain=0.8)
        _ortho_init(self.temp_even_gate, gain=0.6)

    @staticmethod
    def _causal_masked_ema_seq_multi(
        u: torch.Tensor,
        alive_seq: torch.Tensor,
        decays: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized strictly causal multi-scale normalized EMA over dim=1 (0.00e+00 causal prefix!).

        Args:
            u: [B, L, N, D] (already zeroed on dead bars)
            alive_seq: [B, L, N, 1] in {0, 1}
            decays: [M, D] in (0, 1)
        Returns:
            emas: [M, B, L, N, D] strictly lower-triangular causal EMA, exact 0 on dead bars.
        """
        L = u.shape[1]
        M, D = decays.shape
        t_idx = torch.arange(L, device=u.device).view(L, 1)
        s_idx = torch.arange(L, device=u.device).view(1, L)
        diff = (t_idx - s_idx).clamp(min=0).to(u.dtype)
        causal_mask = (t_idx >= s_idx).to(u.dtype)  # strictly 0.0 for s > t!
        log_dec = torch.log(decays)  # [M, D]
        # Exact closed-form lower-triangular Toeplitz decay kernel: [M, L, L, D]
        t_mat = (
            (1.0 - decays).view(M, 1, 1, D)
            * torch.exp(diff.view(1, L, L, 1) * log_dec.view(M, 1, 1, D))
            * causal_mask.view(1, L, L, 1)
        )
        num = torch.einsum('bsnd,mtsd->mbtnd', u, t_mat)
        den = torch.einsum('bsn,mtsd->mbtnd', alive_seq.squeeze(-1), t_mat).clamp(min=1e-6)
        return (num / den) * alive_seq.unsqueeze(0)

    @staticmethod
    def _causal_masked_ema_last_multi(
        u: torch.Tensor,
        alive_seq: torch.Tensor,
        decays: torch.Tensor,
    ) -> torch.Tensor:
        """O(1)-launch vectorized closed-form multi-scale causal EMA at endpoint t = L - 1.

        Replaces M * L sequential Python loop ops with 2 fused contractions across all M scales!
        Returns: [M, B, N, D].
        """
        L = u.shape[1]
        lags = torch.arange(L - 1, -1, -1, dtype=u.dtype, device=u.device)  # [L]
        log_dec = torch.log(decays)  # [M, D]
        # Exact closed-form exponential weights: [M, L, D]
        weights = (1.0 - decays).unsqueeze(1) * torch.exp(lags.view(1, L, 1) * log_dec.unsqueeze(1))
        num = torch.einsum('blnd,mld->mbnd', u, weights)
        den = torch.einsum('bln,mld->mbnd', alive_seq.squeeze(-1), weights).clamp(min=1e-6)
        return (num / den) * alive_seq[:, -1].unsqueeze(0)

    def _causal_dw_conv_seq(self, u: torch.Tensor, alive_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal explicit lag-tap depthwise conv along dim=1 (0.00e+00 prefix-exact!)."""
        B, L, N, D = u.shape
        x = u * alive_seq
        y_s = x * self.dw_short_w[0].view(1, 1, 1, D)
        for j in range(1, self.k_short):
            if j < L:
                pad_z = torch.zeros((B, j, N, D), dtype=x.dtype, device=x.device)
                shifted = torch.cat([pad_z, x[:, : L - j]], dim=1)
                y_s = y_s + shifted * self.dw_short_w[j].view(1, 1, 1, D)

        y_d = x * self.dw_dilated_w[0].view(1, 1, 1, D)
        for j in range(1, self.k_dilated):
            lag = j * self.dilation
            if lag < L:
                pad_z = torch.zeros((B, lag, N, D), dtype=x.dtype, device=x.device)
                shifted = torch.cat([pad_z, x[:, : L - lag]], dim=1)
                y_d = y_d + shifted * self.dw_dilated_w[j].view(1, 1, 1, D)

        return y_s * alive_seq, y_d * alive_seq

    def _causal_dw_conv_last(self, u: torch.Tensor, alive_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized O(1)-launch endpoint t = L - 1 causal depthwise conv (zero Python loop!)."""
        L = u.shape[1]
        D = u.shape[-1]
        a_last = alive_seq[:, -1]
        x = u * alive_seq

        k_s = min(self.k_short, L)
        w_s = self.dw_short_w[:k_s].flip(0).view(1, k_s, 1, D)
        y_s = (x[:, L - k_s : L] * w_s).sum(dim=1)

        idx_d = [L - 1 - j * self.dilation for j in range(self.k_dilated) if j * self.dilation < L]
        w_d = self.dw_dilated_w[: len(idx_d)].view(1, len(idx_d), 1, D)
        y_d = (x[:, idx_d] * w_d).sum(dim=1)
        return y_s * a_last, y_d * a_last

    def _odd_features_seq(
        self,
        seq_odd: torch.Tensor,
        alive_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly odd projected sequence & multi-scale causal trajectory features."""
        u = self.odd_in(seq_odd) * alive_seq  # [B, L, N, D_t]
        decays = torch.sigmoid(self.ema_logits_odd).clamp(0.05, 0.995)  # [3, D_t]
        emas = self._causal_masked_ema_seq_multi(u, alive_seq, decays)  # [3, B, L, N, D_t]
        ema_fast, ema_med, ema_slow = emas[0], emas[1], emas[2]

        vel_fast = (u - ema_fast) * alive_seq
        vel_med = (ema_fast - ema_med) * alive_seq
        curv = ((u - ema_fast) - (ema_fast - ema_slow)) * alive_seq
        dw_s, dw_d = self._causal_dw_conv_seq(u, alive_seq)
        bm = self.odd_basis_mix  # [5, D_t]
        odd_fused = (
            vel_fast * bm[0].view(1, 1, 1, -1)
            + vel_med * bm[1].view(1, 1, 1, -1)
            + curv * bm[2].view(1, 1, 1, -1)
            + dw_s * bm[3].view(1, 1, 1, -1)
            + dw_d * bm[4].view(1, 1, 1, -1)
        ) * alive_seq
        return torch.tanh(odd_fused) * alive_seq, u, ema_fast, ema_slow

    def forward_sequence(
        self,
        seq_odd: torch.Tensor,
        seq_even: torch.Tensor,
        alive_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full causal sequence forward returning paired `(h_odd_pos, h_odd_neg, h_even_temp)` of shape [B, L, N, D]."""
        af = alive_seq.unsqueeze(-1).to(seq_odd.dtype)  # [B, L, N, 1]
        z_odd_p, u_p, ef_p, es_p = self._odd_features_seq(seq_odd * af, af)
        z_odd_n, u_n, ef_n, es_n = self._odd_features_seq((-seq_odd) * af, af)

        # Bit-exact 0.00e+00 sign-even odd-trajectory summaries via symmetric pairing!
        align_fs = 0.5 * (torch.tanh(u_p * es_p) + torch.tanh(u_n * es_n)) * af
        imp_sq = 0.5 * (torch.tanh((u_p - ef_p).pow(2)) + torch.tanh((u_n - ef_n).pow(2))) * af
        tr_en = 0.5 * (torch.tanh(es_p.pow(2)) + torch.tanh(es_n.pow(2))) * af
        im = self.odd_even_inv_mix
        inv_fused = (
            align_fs * im[0].view(1, 1, 1, -1)
            + imp_sq * im[1].view(1, 1, 1, -1)
            + tr_en * im[2].view(1, 1, 1, -1)
        ) * af

        # Even temporal velocity (rising vs cooling vol / OI / dispersion)
        e_u = self.even_in(seq_even * af) * af
        e_dec = torch.sigmoid(self.ema_logits_even).clamp(0.05, 0.995)
        e_emas = self._causal_masked_ema_seq_multi(e_u, af, e_dec)
        e_fast, e_slow = e_emas[0], e_emas[1]
        em = self.even_vel_mix
        e_vel_fused = (
            (e_u - e_fast) * em[0].view(1, 1, 1, -1)
            + (e_fast - e_slow) * em[1].view(1, 1, 1, -1)
        ) * af

        even_cat = torch.cat([e_vel_fused, inv_fused], dim=-1)
        h_even_temp = self.even_out(even_cat) * af
        gate = 2.0 * torch.sigmoid(self.temp_even_gate(even_cat)) * af
        h_odd_p = torch.tanh(self.odd_out(z_odd_p * gate)) * af
        h_odd_n = torch.tanh(self.odd_out(z_odd_n * gate)) * af
        return h_odd_p, h_odd_n, h_even_temp

    def project_bar(
        self,
        s_odd_t: torch.Tensor,
        s_even_t: torch.Tensor,
        alive_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project a SINGLE bar `[B, N, C]` for O(1) streaming rollout ring-buffer updates."""
        af = alive_t.unsqueeze(-1).to(s_odd_t.dtype)
        u_p = self.odd_in(s_odd_t * af) * af
        u_n = self.odd_in((-s_odd_t) * af) * af
        e_u = self.even_in(s_even_t * af) * af
        return u_p, u_n, e_u

    def _odd_from_projected_last(
        self,
        u: torch.Tensor,
        alive_seq: torch.Tensor,
        decays: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emas = self._causal_masked_ema_last_multi(u, alive_seq, decays)  # [3, B, N, D_t]
        ema_fast, ema_med, ema_slow = emas[0], emas[1], emas[2]
        a_last = alive_seq[:, -1]
        u_last = u[:, -1] * a_last
        vel_fast = (u_last - ema_fast) * a_last
        vel_med = (ema_fast - ema_med) * a_last
        curv = ((u_last - ema_fast) - (ema_fast - ema_slow)) * a_last
        dw_s, dw_d = self._causal_dw_conv_last(u, alive_seq)
        bm = self.odd_basis_mix
        odd_fused = (
            vel_fast * bm[0].view(1, 1, -1)
            + vel_med * bm[1].view(1, 1, -1)
            + curv * bm[2].view(1, 1, -1)
            + dw_s * bm[3].view(1, 1, -1)
            + dw_d * bm[4].view(1, 1, -1)
        ) * a_last
        return torch.tanh(odd_fused) * a_last, u_last, ema_fast, ema_slow

    def forward_from_projected(
        self,
        u_p_seq: torch.Tensor,
        u_n_seq: torch.Tensor,
        e_u_seq: torch.Tensor,
        alive_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast O(1)-launch endpoint step from pre-projected `[B, L, N, D_t/D_et]` sequences."""
        af = alive_seq.unsqueeze(-1).to(u_p_seq.dtype) if alive_seq.ndim == 3 else alive_seq
        a_last = af[:, -1]
        decays = torch.sigmoid(self.ema_logits_odd).clamp(0.05, 0.995)
        z_odd_p, u_p, ef_p, es_p = self._odd_from_projected_last(u_p_seq * af, af, decays)
        z_odd_n, u_n, ef_n, es_n = self._odd_from_projected_last(u_n_seq * af, af, decays)

        align_fs = 0.5 * (torch.tanh(u_p * es_p) + torch.tanh(u_n * es_n)) * a_last
        imp_sq = 0.5 * (torch.tanh((u_p - ef_p).pow(2)) + torch.tanh((u_n - ef_n).pow(2))) * a_last
        tr_en = 0.5 * (torch.tanh(es_p.pow(2)) + torch.tanh(es_n.pow(2))) * a_last
        im = self.odd_even_inv_mix
        inv_fused = (
            align_fs * im[0].view(1, 1, -1)
            + imp_sq * im[1].view(1, 1, -1)
            + tr_en * im[2].view(1, 1, -1)
        ) * a_last

        e_dec = torch.sigmoid(self.ema_logits_even).clamp(0.05, 0.995)
        e_emas = self._causal_masked_ema_last_multi(e_u_seq * af, af, e_dec)
        e_fast, e_slow = e_emas[0], e_emas[1]
        em = self.even_vel_mix
        e_vel_fused = (
            (e_u_seq[:, -1] - e_fast) * em[0].view(1, 1, -1)
            + (e_fast - e_slow) * em[1].view(1, 1, -1)
        ) * a_last

        even_cat = torch.cat([e_vel_fused, inv_fused], dim=-1)
        h_even_temp = self.even_out(even_cat) * a_last
        gate = 2.0 * torch.sigmoid(self.temp_even_gate(even_cat)) * a_last
        h_odd_p = torch.tanh(self.odd_out(z_odd_p * gate)) * a_last
        h_odd_n = torch.tanh(self.odd_out(z_odd_n * gate)) * a_last
        return h_odd_p, h_odd_n, h_even_temp

    def forward_step(
        self,
        seq_odd: torch.Tensor,
        seq_even: torch.Tensor,
        alive_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast O(1)-launch exact causal endpoint step returning `(h_odd_pos, h_odd_neg, h_even_temp)` [B, N, D]."""
        af = alive_seq.unsqueeze(-1).to(seq_odd.dtype)
        u_p = self.odd_in(seq_odd * af) * af
        u_n = self.odd_in((-seq_odd) * af) * af
        e_u = self.even_in(seq_even * af) * af
        return self.forward_from_projected(u_p, u_n, e_u, af)


class RollingTemporalBufferV17:
    """Zero-copy double-length shadow ring buffer for O(1)-per-bar deterministic rollout.

    Stores projected embeddings `(u_p, u_n, e_u, alive)` in a `2 * max_len` buffer, writing each
    new bar to slots `ptr` and `ptr + max_len`. Every chronological window is a single contiguous
    zero-copy slice (`buf[:, ptr+1 : ptr+max_len+1]`) with ZERO `.clone()`, ZERO `.copy_()`,
    and bit-exact `0.00e+00` equivalence to full-window `forward_step`!
    """

    def __init__(
        self,
        batch_size: int,
        max_len: int,
        n_coins: int,
        d_temp: int,
        d_even_t: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = 'cpu',
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_len = int(max_len)
        self.n_coins = int(n_coins)
        self.d_temp = int(d_temp)
        self.d_even_t = int(d_even_t)
        self.dtype = dtype
        self.device = torch.device(device)
        cap = 2 * self.max_len
        self.u_p = torch.zeros((batch_size, cap, n_coins, d_temp), dtype=dtype, device=self.device)
        self.u_n = torch.zeros((batch_size, cap, n_coins, d_temp), dtype=dtype, device=self.device)
        self.e_u = torch.zeros((batch_size, cap, n_coins, d_even_t), dtype=dtype, device=self.device)
        self.alive = torch.zeros((batch_size, cap, n_coins), dtype=dtype, device=self.device)
        self.ptr = 0
        self.count = 0

    def push(
        self,
        u_p_t: torch.Tensor,
        u_n_t: torch.Tensor,
        e_u_t: torch.Tensor,
        alive_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Push one newly projected bar and return zero-copy contiguous window `[B, cur_L, N, D]`."""
        p = self.ptr
        p2 = p + self.max_len
        self.u_p[:, p] = u_p_t
        self.u_p[:, p2] = u_p_t
        self.u_n[:, p] = u_n_t
        self.u_n[:, p2] = u_n_t
        self.e_u[:, p] = e_u_t
        self.e_u[:, p2] = e_u_t
        self.alive[:, p] = alive_t
        self.alive[:, p2] = alive_t

        self.ptr = (p + 1) % self.max_len
        if self.count < self.max_len:
            self.count += 1
            c = self.count
            return self.u_p[:, :c], self.u_n[:, :c], self.e_u[:, :c], self.alive[:, :c]

        st = p + 1
        en = st + self.max_len
        return self.u_p[:, st:en], self.u_n[:, st:en], self.e_u[:, st:en], self.alive[:, st:en]


# ==============================================================================
# 2. Even-Gated Bilinear Cross-Sectional Pair-Difference Attention
# ==============================================================================
class EvenGatedPairDiffAttentionV17(nn.Module):
    """Multi-head sign-odd Pair-Difference Attention with sign-even bilinear similarity & edge gating.

    Computes for each head h and alive coin i:
        m_i^{(h)} = sum_{j in alive} (A_{ij}^{(h)} * G_{ij}^{(h)}) * (V_i^{(h)} - V_j^{(h)})
                  = (sum_j W_{ij}^{(h)}) * V_i^{(h)} - sum_j W_{ij}^{(h)} * V_j^{(h)}

    Mathematical Invariants:
      - Zero common-mode leakage: any constant vector V_i = c maps identically to 0.00e+00.
      - Bit-exact 0.00e+00 FP32 sign-oddness (`m(-h_odd, h_even) == -m(h_odd, h_even)`).
      - Bit-exact 0.00e+00 dead-coin masking & zero leakage from arbitrary dead-coin values.
      - N-invariant Scalable-Softmax (`SSMax`) scaling across variable universe sizes N = 8, 16, 60.
    """

    def __init__(
        self,
        d_model: int = 48,
        *,
        n_heads: int = 4,
        d_qk: int = 6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f'd_model ({d_model}) must be divisible by n_heads ({n_heads})')
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.d_qk = int(d_qk)

        # Sign-even structural Q/K projections
        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_qk, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_heads * self.d_qk, bias=False)
        self.q_norm = nn.LayerNorm(self.d_qk)
        self.k_norm = nn.LayerNorm(self.d_qk)

        # Multi-scale per-head inverse temperatures (sharp local peers -> broad sector clusters!)
        # Initialized to tau ~ [0.25, 0.40, 0.65, 1.00] via softplus(raw) + 0.5
        base_inv_taus = [4.0, 2.5, 1.54, 1.0]
        init_inv_tau = torch.tensor(
            [base_inv_taus[i % len(base_inv_taus)] for i in range(self.n_heads)],
            dtype=torch.float32,
        )
        # Invert softplus(x) + 0.5 = y => x = log(exp(y - 0.5) - 1)
        init_tau_raw = torch.log(torch.expm1((init_inv_tau - 0.5).clamp(min=0.1)))
        self.inv_tau_raw = nn.Parameter(init_tau_raw)

        # Learnable per-head weight on value-space odd-signal cosine similarity (in attention & edge gate)
        self.beta_sim_attn = nn.Parameter(torch.tensor([0.8, 0.4, -0.4, 0.0][: self.n_heads] + [0.0] * max(0, self.n_heads - 4)))
        self.gamma_sim_edge = nn.Parameter(torch.zeros(self.n_heads))
        # Scalable-Softmax (SSMax) log-N temperature adaptation (initialized gently ~0.18)
        self.log_n_scale_raw = nn.Parameter(torch.full((self.n_heads,), -1.5))

        # Sign-even bilinear edge gate G_{h, i, j} = 2 * sigmoid(u_i + v_j + gamma * sim_ij)
        self.edge_u = nn.Linear(self.d_model, self.n_heads)
        self.edge_v = nn.Linear(self.d_model, self.n_heads, bias=False)

        # Zero-bias odd value & output projections (v_proj reused for exact value-space cosine similarity!)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # Telemetry
        self.last_attn_norm_H: float = 0.0
        self.last_head_norm_H: list[float] = []
        self.last_attn_eff_peers: float = 0.0

        for m in (self.q_proj, self.k_proj, self.v_proj):
            _ortho_init(m, gain=1.0)
        _ortho_init(self.edge_u, gain=0.6)
        _ortho_init(self.edge_v, gain=0.6)
        _ortho_init(self.out_proj, gain=0.8)

    def precompute_even_weights(
        self,
        h_odd_pos: torch.Tensor,
        h_odd_neg: torch.Tensor,
        h_even: torch.Tensor,
        alive: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly sign-even pair weights W = A * G [B, H, N, N] and cached (V_pos, V_neg)."""
        B, N, _ = h_even.shape
        H = self.n_heads
        af = alive.unsqueeze(-1).to(h_even.dtype)
        alive_b = alive > 0.5
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)  # [B, 1]

        he = h_even * af
        q = self.q_norm(self.q_proj(he).view(B, N, H, self.d_qk)).permute(0, 2, 1, 3)  # [B, H, N, d_qk]
        k = self.k_norm(self.k_proj(he).view(B, N, H, self.d_qk)).permute(0, 2, 1, 3)
        logits_even = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_qk))  # [B, H, N, N]

        # Single shared zero-bias value projection reused for BOTH cosine similarity & pair-diff aggregation!
        v_pos = self.v_proj(h_odd_pos * af).view(B, N, H, self.d_h).permute(0, 2, 1, 3)
        v_neg = self.v_proj(h_odd_neg * af).view(B, N, H, self.d_h).permute(0, 2, 1, 3)
        np_ = torch.sqrt((v_pos * v_pos).sum(dim=-1, keepdim=True) + 1e-12)
        nn_ = torch.sqrt((v_neg * v_neg).sum(dim=-1, keepdim=True) + 1e-12)
        vp_u, vn_u = v_pos / np_, v_neg / nn_
        sim_odd = 0.5 * (torch.matmul(vp_u, vp_u.transpose(-1, -2)) + torch.matmul(vn_u, vn_u.transpose(-1, -2)))

        # Multi-scale per-head temperature + N-invariant Scalable-Softmax scaling
        inv_tau = (0.5 + F.softplus(self.inv_tau_raw)).clamp(min=0.5, max=6.0).view(1, H, 1, 1)
        log_n_ratio = torch.log(n_alive.clamp(min=2.0) / 16.0).view(B, 1, 1, 1)
        ss_scale = (1.0 + F.softplus(self.log_n_scale_raw).view(1, H, 1, 1) * log_n_ratio).clamp(min=0.5, max=2.5)
        beta = 1.5 * torch.tanh(self.beta_sim_attn).view(1, H, 1, 1)
        logits = (logits_even + beta * sim_odd) * (inv_tau * ss_scale)

        # Hard dead-coin key masking + safe diagonal self-exclusion when n_alive >= 2!
        # Self-exclusion eliminates wasted softmax mass on V_i - V_i = 0 (strictly sign-even & perm-equivariant!)
        big_neg = torch.finfo(h_even.dtype).min / 4.0
        key_dead = (~alive_b).view(B, 1, 1, N)
        any_alive = (alive.sum(dim=-1) > 0.5).view(B, 1, 1, 1)
        has_peer = (alive.sum(dim=-1) >= 1.5).view(B, 1, 1, 1)
        diag_mask = torch.eye(N, dtype=torch.bool, device=h_even.device).view(1, 1, N, N)
        logits_masked = logits.masked_fill((key_dead & any_alive) | (diag_mask & has_peer), big_neg)
        attn = torch.softmax(logits_masked, dim=-1)  # [B, H, N, N]

        pair_alive = alive.view(B, 1, N, 1) * alive.view(B, 1, 1, N)
        # Ensure exact 0.0 on self-loops whenever peers exist (zero floating-point residual!)
        non_self = (~(diag_mask & has_peer)).to(h_even.dtype)
        attn = attn * pair_alive * non_self

        # Diagnostics (detached, zero graph cost)
        with torch.no_grad():
            n_m = float(n_alive.mean().item())
            if n_m >= 2.0 and alive_b.any():
                denom_h = math.log(max(n_m - 1.0, 2.0)) if n_m >= 3.0 else math.log(2.0)
                h_ent = -(attn * torch.log(attn.clamp(min=1e-12))).sum(dim=-1)  # [B, H, N]
                mask_hn = alive_b.unsqueeze(1).expand(B, H, N)
                h_vals = h_ent[mask_hn]
                mean_h = float(h_vals.mean().item())
                self.last_attn_norm_H = mean_h / denom_h
                self.last_head_norm_H = [
                    round(float(h_ent[:, hi, :][alive_b].mean().item()) / denom_h, 4) for hi in range(H)
                ]
                self.last_attn_eff_peers = math.exp(mean_h)

        # Bilinear sign-even edge gate G_{h, i, j}
        gu = self.edge_u(he).transpose(1, 2).unsqueeze(-1)  # [B, H, N, 1]
        gv = self.edge_v(he).transpose(1, 2).unsqueeze(-2)  # [B, H, 1, N]
        gamma = 1.0 * torch.tanh(self.gamma_sim_edge).view(1, H, 1, 1)
        edge_gate = 2.0 * torch.sigmoid(gu + gv + gamma * sim_odd) * pair_alive
        return attn * edge_gate, v_pos, v_neg

    def forward_with_values(
        self,
        v: torch.Tensor,
        alive: torch.Tensor,
        w_pair: torch.Tensor,
    ) -> torch.Tensor:
        """Apply exact pair-difference aggregation using cached V [B, H, N, d_h] & sign-even W [B, H, N, N]."""
        B, _, N, _ = v.shape
        af = alive.unsqueeze(-1).to(v.dtype)
        # Algebraic identity: sum_j W_{ij} (V_i - V_j) == (sum_j W_{ij}) V_i - sum_j W_{ij} V_j
        w_row_sum = w_pair.sum(dim=-1, keepdim=True)  # [B, H, N, 1]
        diff_agg = w_row_sum * v - torch.matmul(w_pair, v)  # [B, H, N, d_h]
        out = diff_agg.permute(0, 2, 1, 3).reshape(B, N, self.d_model)
        return self.out_proj(out) * af

    def forward_with_weights(
        self,
        h_odd: torch.Tensor,
        alive: torch.Tensor,
        w_pair: torch.Tensor,
    ) -> torch.Tensor:
        """Convenience wrapper projecting h_odd -> V and applying pair-difference aggregation."""
        B, N, _ = h_odd.shape
        af = alive.unsqueeze(-1).to(h_odd.dtype)
        v = self.v_proj(h_odd * af).view(B, N, self.n_heads, self.d_h).permute(0, 2, 1, 3)
        return self.forward_with_values(v, alive, w_pair)


# ==============================================================================
# 3. Differentiable Turnover-Aware Inertial Policy Head (Smooth Quartic Deadzone)
# ==============================================================================
class TurnoverAwareInertialHeadV17(nn.Module):
    """Differentiable HOLD vs TRADE inertial head with C-infinity smooth soft-threshold deadzone.

    Formula:
        delta_t   = w_raw_t - w_{t-1}                               (strictly sign-odd)
        s_dz      = delta_t^4 / (delta_t^4 + dz_even(s_t)^4 + eps)  (strictly sign-even in [0, 1))
        g_eff     = g_even(s_t) * s_dz                              (strictly sign-even in [0, 1])
        w_t^{pre} = (1 - g_eff) * w_{t-1} + g_eff * w_raw_t         (strictly sign-odd convex blend)
        w_t       = (w_t^{pre} - mean_alive(w_t^{pre})) * alive     (zero-centered, dead-masked)
    """

    def __init__(
        self,
        even_ctx_dim: int,
        *,
        g_min: float = 0.05,
        g_max: float = 0.95,
        dz_min: float = 0.015,
        dz_max: float = 0.35,
        hidden_dim: int = 24,
    ) -> None:
        super().__init__()
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.dz_min = float(dz_min)
        self.dz_max = float(dz_max)

        # Ingests [even_ctx, |w_raw|, |w_prev|, |delta|, w_raw*w_prev] — ALL strictly sign-even!
        self.gate_net = nn.Sequential(
            nn.Linear(int(even_ctx_dim) + 4, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 2),
        )
        _ortho_init(self.gate_net[0], gain=0.8)
        _ortho_init(self.gate_net[2], gain=0.5)
        # Initialize bias so default g_even ~ 0.24 (below V16 ema_alpha=0.28) and dz ~ 0.082 (~0.015 weight at N=16)
        with torch.no_grad():
            self.gate_net[2].bias[0] = -0.50
            self.gate_net[2].bias[1] = -1.35

        self.last_g_even: torch.Tensor | None = None
        self.last_g_eff: torch.Tensor | None = None
        self.last_dz_width: torch.Tensor | None = None
        self.last_hold_frac: float = 0.0
        self.last_to_reduction: float = 0.0

    def _compute_blend(
        self,
        w_target_n: torch.Tensor,
        w_prev_n: torch.Tensor,
        even_ctx: torch.Tensor,
        alive: torch.Tensor,
        *,
        is_sq_cover: torch.Tensor | None = None,
        a_cov: float = 0.68,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute N-invariant smooth quartic deadzone gate `g_eff` in normalized weight coordinates."""
        af = alive.unsqueeze(-1).to(w_target_n.dtype)
        wr = w_target_n * alive
        wp = w_prev_n * alive
        delta = (wr - wp) * alive

        # Bit-exact 0.00e+00 sign-even smooth trade diagnostics (uses x^2 & x*y only!)
        eps = 1e-8
        wr_abs = torch.sqrt(wr * wr + eps) - math.sqrt(eps)
        wp_abs = torch.sqrt(wp * wp + eps) - math.sqrt(eps)
        dl_abs = torch.sqrt(delta * delta + eps) - math.sqrt(eps)
        align = torch.tanh(wr * wp)  # + when same direction, - when reversing position!
        trade_even = torch.stack([wr_abs, wp_abs, dl_abs, align], dim=-1) * af

        raw_logits = self.gate_net(torch.cat([even_ctx * af, trade_even], dim=-1))  # [B, N, 2]
        g_even = self.g_min + (self.g_max - self.g_min) * torch.sigmoid(raw_logits[..., 0])
        dz_even = self.dz_min + (self.dz_max - self.dz_min) * torch.sigmoid(raw_logits[..., 1])

        # Smooth C-infinity quartic deadzone: s_dz = delta^4 / (delta^4 + dz^4 + 1e-12)
        d2 = delta * delta
        d4 = d2 * d2
        dz2 = dz_even * dz_even
        dz4 = dz2 * dz2
        s_dz = d4 / (d4 + dz4 + 1e-12)

        # Strictly sign-even cold-start detector: if portfolio starts completely flat, pass w_target through!
        has_prev = ((wp * wp).sum(dim=-1, keepdim=True) > 1e-10).to(w_target_n.dtype)
        g_eff = torch.where(has_prev > 0.5, g_even * s_dz, torch.ones_like(g_even))
        # Preserve emergency squeeze-cover speed (strictly sign-even!)
        if is_sq_cover is not None:
            g_cov = torch.full_like(g_eff, float(a_cov))
            g_eff = torch.where(is_sq_cover, torch.maximum(g_eff, g_cov), g_eff)
        g_eff = g_eff * alive
        return g_eff, g_even, dz_even, delta

    def forward(
        self,
        w_raw: torch.Tensor,
        w_prev_norm: torch.Tensor,
        even_ctx: torch.Tensor,
        alive: torch.Tensor,
    ) -> torch.Tensor:
        """Score-space inertial blend (bit-exact 0.00e+00 sign-odd, zero-centered)."""
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        g_eff, g_even, dz_even, delta = self._compute_blend(w_raw, w_prev_norm, even_ctx, alive)
        w_pre = ((1.0 - g_eff) * w_prev_norm + g_eff * w_raw) * alive
        w_out = (w_pre - (w_pre.sum(dim=-1, keepdim=True) / n_alive)) * alive
        self._record_telemetry(g_even, g_eff, dz_even, delta, w_out - w_prev_norm, alive)
        return w_out

    def forward_weight_space(
        self,
        w_target: torch.Tensor,
        w_prev: torch.Tensor,
        even_ctx: torch.Tensor,
        alive: torch.Tensor,
        *,
        max_coin: float = 0.18,
        is_sq_cover: torch.Tensor | None = None,
        a_cov: float = 0.68,
    ) -> torch.Tensor:
        """True weight-space N-invariant inertial blend (ZERO double-ZCA / double-inv-vol / double-EMA!)."""
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        # N-invariant weight scale: scales coin weights by n_alive/16 so N=8,16,60 share identical deadzone physics!
        w_scale = max(float(max_coin), 1e-4) * (16.0 / n_alive)
        wt_n = (w_target / w_scale) * alive
        wp_n = (w_prev / w_scale) * alive
        g_eff, g_even, dz_even, delta_n = self._compute_blend(
            wt_n, wp_n, even_ctx, alive, is_sq_cover=is_sq_cover, a_cov=a_cov
        )
        w_blend = ((1.0 - g_eff) * w_prev + g_eff * w_target) * alive
        self._record_telemetry(g_even, g_eff, dz_even, delta_n * w_scale, w_blend - w_prev, alive)
        return w_blend

    @torch.no_grad()
    def _record_telemetry(
        self,
        g_even: torch.Tensor,
        g_eff: torch.Tensor,
        dz_even: torch.Tensor,
        raw_delta: torch.Tensor,
        act_delta: torch.Tensor,
        alive: torch.Tensor,
    ) -> None:
        self.last_g_even = (g_even * alive).detach()
        self.last_g_eff = g_eff.detach()
        self.last_dz_width = (dz_even * alive).detach()
        alive_b = alive > 0.5
        if alive_b.any():
            self.last_hold_frac = float((g_eff[alive_b] < 0.15).float().mean().item())
            raw_to = float(raw_delta.abs()[alive_b].mean().item())
            act_to = float(act_delta.abs()[alive_b].mean().item())
            self.last_to_reduction = 1.0 - act_to / max(raw_to, 1e-8)


# ==============================================================================
# 4. V17 Parameter-Efficient Bit-Exact Equivariant Actor
# ==============================================================================
class EquivariantV17Actor(nn.Module):
    """V17 Parameter-Efficient Equivariant Actor (~26k params vs V16's 41.8k = -38% params!).

    Drop-in compatible with V15/V16:
      - `mu, reg_mult = actor(s_odd, s_even, drop_carry_mask=None)`
      - Or with causal trajectory window:
        `mu, reg_mult = actor(s_odd, s_even, seq_odd=seq_odd, seq_even=seq_even, drop_carry_mask=None)`
    """

    def __init__(self, cfg: V17ArchConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V17ArchConfig()
        c = self.cfg
        self.odd_dim = int(c.odd_dim)
        self.even_dim = int(c.even_dim)
        self.d_model = int(c.d_model)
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
        self.port_w_prev_idx = int(c.port_w_prev_idx)

        if c.price_mode == 'slow_trend':
            p_idx = PRICE_V15_SLOW_IDX
        elif self.hard_mask_carry:
            p_idx = PRICE_V15_PURE_IDX
        else:
            p_idx = PRICE_V15_FULL_IDX

        if c.carry_mode == 'basis_only':
            c_idx = CARRY_V15_BASIS_ONLY_IDX
        elif c.carry_mode == 'basis_fast':
            c_idx = CARRY_V15_BASIS_FAST_IDX
        else:
            c_idx = CARRY_V15_FULL_IDX
        k_idx = CROWD_V15_IDX

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(k_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(XS_EVEN_V15_IDX, dtype=torch.long), persistent=False)

        # Strict odd-channel sealing mask (excludes portfolio ch 40..41 from exogenous temporal encoder!)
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

        # Carry-only odd channel mask for temporal carry dropout
        carry_ch_mask = torch.zeros(self.odd_dim, dtype=torch.float32)
        for ch in c_idx:
            carry_ch_mask[ch] = 1.0
        self.register_buffer('carry_odd_mask', carry_ch_mask.view(1, 1, -1), persistent=False)

        # Strict even-channel sealing matching hard_mask_carry & hard_mask_crowd
        even_mask = torch.ones(self.even_dim, dtype=torch.float32)
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in EVEN_CARRY_CROWD_V15_IDX:
                if ch < self.even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        # Pure exogenous market even mask for temporal encoder (excludes portfolio ch 24..29 -> zero step-spike!)
        temp_even_mask = even_mask.clone()
        for ch in range(24, min(30, self.even_dim)):
            temp_even_mask[ch] = 0.0
        self.register_buffer('temp_even_mask', temp_even_mask.view(1, 1, -1), persistent=False)

        # Zero-bias semantic stream encoders (Price / Carry / Crowd)
        self.enc_price = nn.Linear(len(p_idx), self.d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), self.d_model, bias=False)
        self.enc_crowd = nn.Linear(len(k_idx), self.d_model, bias=False)

        # Compact shared even context trunk (replaces 6 bloated V16 MLPs!)
        self.even_enc = nn.Sequential(
            nn.Linear(self.even_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        # Scale-matched collision embeddings (direct residual into h_even eliminates redundant even_fuse!)
        self.d_coll = 12
        self.coll_glob_proj = nn.Sequential(nn.Linear(3, self.d_coll), nn.LayerNorm(self.d_coll), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(3, self.d_model), nn.LayerNorm(self.d_model), nn.Tanh())

        # Optional Upgrade #1: Multi-Scale Causal Temporal Conv + EMA State-Space Encoder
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

        # Shared even context norm (fuses h_even + temporal even + collision embedding cleanly!)
        self.even_ctx_ln = nn.LayerNorm(self.d_model)

        # Global + coin competitive Simplex Gate with smooth softplus carry brake (no dead ReLU!)
        reg_in = self.even_dim + len(XS_EVEN_V15_IDX)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(
            nn.Linear(reg_in + self.d_coll, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 3),
        )
        self.film_coin = nn.Linear(self.d_model, 3, bias=False)
        self.carry_brake = nn.Linear(self.d_model, 1)  # Smooth softplus brake -> zero dead ReLU grads!

        # Upgrade #2: Even-Gated Bilinear Cross-Sectional Pair-Difference Attention
        self.pair_attn = EvenGatedPairDiffAttentionV17(
            d_model=self.d_model,
            n_heads=int(c.n_heads),
            d_qk=int(c.d_qk),
        )

        # Compact odd readout + FiLM modulation + gain head
        self.film_mid = nn.Linear(self.d_model, self.d_model)
        self.odd_mid = nn.Linear(self.d_model, self.d_model, bias=False)
        self.mu_head = nn.Linear(self.d_model, 1, bias=False)
        self.mu_skip = nn.Linear(self.d_model, 1, bias=False)
        self.gain_head = nn.Linear(self.d_model, 1)

        # Upgrade #3: Differentiable Turnover-Aware Inertial Policy Head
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
        # `beta`-steepened sigmoid (`beta=3.0`) + zero-bias sign-even regime/coin modulation enables rapid
        # 20-step SHAC opening in high-dispersion & squeeze regimes while starting gentle at Step 0!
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

        # Telemetry & differentiable weight-space inertia context
        self.last_gates: torch.Tensor | None = None
        self.last_simplex_w: torch.Tensor | None = None
        self.last_avail_mask: torch.Tensor | None = None
        self.last_even_ctx: torch.Tensor | None = None
        self.last_temp_rms: float = 0.0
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
        # Gentle Step-0 regime residual gate init (overwriting loop's 0.8 -> clean Step-0 warmup!)
        if self.res_gate_reg_attn is not None:
            _ortho_init(self.res_gate_reg_attn, gain=0.12)
        if self.res_gate_coin_attn is not None:
            _ortho_init(self.res_gate_coin_attn, gain=0.10)
        if self.res_gate_reg_temp is not None:
            _ortho_init(self.res_gate_reg_temp, gain=0.12)
        # With z-stage RMS lock (0.35), gain 0.50/0.25 calibrates mu_rms ~ 0.09-0.13 (responsive conv_gate 0.78..0.85!)
        _ortho_init(self.mu_head, gain=0.50)
        _ortho_init(self.mu_skip, gain=0.25)

    def get_alpha_attn(self) -> torch.Tensor | float:
        """Base bounded strictly sign-even LayerScale scalar for pair-difference attention residual."""
        if self.attn_scale <= 0.0:
            return 0.0
        if self.alpha_attn_raw is not None:
            return self.alpha_max * torch.sigmoid(self.layerscale_beta * self.alpha_attn_raw)
        return self.attn_scale

    def get_alpha_temp_odd(self) -> torch.Tensor | float:
        """Base bounded strictly sign-even LayerScale scalar for odd temporal trajectory residual."""
        if self.temporal_enc is None or self.temp_scale <= 0.0:
            return 0.0
        if self.alpha_temp_odd_raw is not None:
            return self.alpha_max * torch.sigmoid(self.layerscale_beta * self.alpha_temp_odd_raw)
        return self.temp_scale

    def get_alpha_temp_even(self) -> torch.Tensor | float:
        """Base bounded strictly sign-even LayerScale scalar for even temporal context residual."""
        if self.temporal_enc is None or self.temp_scale <= 0.0:
            return 0.0
        if self.alpha_temp_even_raw is not None:
            return self.alpha_max * torch.sigmoid(self.layerscale_beta * self.alpha_temp_even_raw)
        return self.temp_scale

    def param_groups_v17(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Drop-in compatible 3-group parameter split (odd, even, subhead) for AdamW.

        Note: `inertial_head` stays in `even_p` (2.5x LR, not 4.0x subhead LR) for smooth turnover learning;
        LayerScale scalars & regime residual gates sit in `sub_p` (4x LR) to open/close swiftly during warmup!
        """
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

    # Alias for seamless drop-in compatibility with V15/V16 trainers
    param_groups_v15 = param_groups_v17

    def _sym_rms_lock(
        self,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor,
        mask_bn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact 0.00e+00 FP32 symmetric cross-sectional Stream-RMS-Lock."""
        return self._sym_rms_lock_floor(h_pos, h_neg, mask_bn, min_rms=0.015)

    def _sym_rms_lock_floor(
        self,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor,
        mask_bn: torch.Tensor,
        *,
        min_rms: float = 0.015,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact 0.00e+00 FP32 symmetric cross-sectional RMS lock with configurable quiet-signal floor."""
        m3 = mask_bn.unsqueeze(-1)
        denom = (mask_bn.sum(dim=1, keepdim=True).clamp(min=1.0) * float(h_pos.shape[-1])).unsqueeze(-1)
        e_sym = 0.5 * ((h_pos * h_pos * m3).sum(dim=(1, 2), keepdim=True) + (h_neg * h_neg * m3).sum(dim=(1, 2), keepdim=True)) / denom
        rms = torch.sqrt(e_sym + 1e-12).clamp(min=float(min_rms))
        scale = float(self.stream_target_rms) / rms
        return (h_pos * scale) * m3, (h_neg * scale) * m3

    def _compute_streams_locked(
        self,
        s_odd: torch.Tensor,
        alive: torch.Tensor,
        carry_scale: torch.Tensor,
        lsr_avail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            mk = alive * (lsr_avail > 0.5).to(s_odd.dtype)
            hk_p, hk_n = self._sym_rms_lock(torch.tanh(self.enc_crowd(xk)), torch.tanh(self.enc_crowd(-xk)), mk)

        avail_3 = torch.stack([mp, mc, mk], dim=-1)
        return hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3

    def _raw_odd_readout(
        self,
        z: torch.Tensor,
        gamma_mid: torch.Tensor,
        alive: torch.Tensor,
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_mid = torch.tanh(self.odd_mid(z)) * gamma_mid * af
        raw = self.mu_head(h_mid).squeeze(-1)
        if self.odd_skip_scale > 0.0:
            raw = raw + self.odd_skip_scale * self.mu_skip(z).squeeze(-1)
        return raw * alive

    def init_rolling_buffer(
        self,
        batch_size: int,
        n_coins: int,
        *,
        max_len: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> RollingTemporalBufferV17 | None:
        """Allocate an O(1)-per-bar causal ring buffer matching this actor's temporal encoder."""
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

    def push_rolling_bar(
        self,
        rolling_buffer: RollingTemporalBufferV17,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project a single bar (exogenous market channels only, respecting stream sealing) into `rolling_buffer`."""
        assert self.temporal_enc is not None
        se_masked = s_even * self.even_stream_mask
        alive = (se_masked.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        se_temp = s_even * self.temp_even_mask
        so_masked = s_odd * self.odd_stream_mask
        if not self.hard_mask_carry and drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
            so_masked = so_masked * (1.0 - (1.0 - carry_scale) * self.carry_odd_mask)
        u_p, u_n, e_u = self.temporal_enc.project_bar(so_masked, se_temp, alive)
        return rolling_buffer.push(u_p, u_n, e_u, alive)

    @torch.no_grad()
    def preproject_market_panel(
        self,
        s_odd_panel: torch.Tensor,
        s_even_panel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One-shot strictly causal per-bar projection of `[T, N, C]` exogenous market panel for ultra-fast rollout!

        Because `odd_in` and `even_in` are strictly pointwise per bar `t`, projecting all `T` bars
        in one batched GEMM has 0.00e+00 cross-time leakage and eliminates 99% of rollout GEMM overhead.
        """
        assert self.temporal_enc is not None
        se_m = s_even_panel * self.even_stream_mask.squeeze(0)  # [T, N, C_e]
        alive_all = (se_m.abs().sum(dim=-1) > 0).to(s_odd_panel.dtype)  # [T, N]
        af = alive_all.unsqueeze(-1)
        so_t = (s_odd_panel * self.odd_stream_mask.squeeze(0)) * af
        se_t = (s_even_panel * self.temp_even_mask.squeeze(0)) * af
        u_p = self.temporal_enc.odd_in(so_t) * af
        u_n = self.temporal_enc.odd_in(-so_t) * af
        e_u = self.temporal_enc.even_in(se_t) * af
        return u_p, u_n, e_u, alive_all

    @torch.no_grad()
    def precompute_full_temporal_features(
        self,
        s_odd_panel: torch.Tensor,
        s_even_panel: torch.Tensor,
        *,
        seq_len: int = 16,
        chunk_size: int = 512,
        eval_indices: torch.Tensor | list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One-shot strictly causal batched temporal precomputation for O(1) rollout lookup!

        Supports BOTH dense `[T, N, D]` (`eval_indices=None`) AND sparse rebalance-only `[K, N, D]`
        (`eval_indices=[t_0, t_1, ...]`, cutting temporal precompute 6x at 24h cadence!).
        Guarantees bit-exact `0.00e+00` causal prefix invariance & `< 1e-6` match to sliding window.
        """
        assert self.temporal_enc is not None
        T, N, _ = s_odd_panel.shape
        L = max(int(seq_len), 2)
        dev = s_odd_panel.device
        dtype = s_odd_panel.dtype
        u_p, u_n, e_u, alive_all = self.preproject_market_panel(s_odd_panel, s_even_panel)

        pad = L - 1
        u_p_pad = F.pad(u_p, (0, 0, 0, 0, pad, 0))
        u_n_pad = F.pad(u_n, (0, 0, 0, 0, pad, 0))
        e_u_pad = F.pad(e_u, (0, 0, 0, 0, pad, 0))
        al_pad = F.pad(alive_all, (0, 0, pad, 0))

        if eval_indices is not None:
            idx_t = (
                eval_indices.to(device=dev, dtype=torch.long)
                if isinstance(eval_indices, torch.Tensor)
                else torch.tensor(eval_indices, dtype=torch.long, device=dev)
            )
            K = int(idx_t.numel())
            hp_out = torch.zeros((K, N, self.d_model), dtype=dtype, device=dev)
            hn_out = torch.zeros((K, N, self.d_model), dtype=dtype, device=dev)
            he_out = torch.zeros((K, N, self.d_model), dtype=dtype, device=dev)
            if K == 0:
                return hp_out, hn_out, he_out
            lags = torch.arange(0, L, dtype=torch.long, device=dev).unsqueeze(0)  # [1, L]
            for c0 in range(0, K, int(chunk_size)):
                c1 = min(K, c0 + int(chunk_size))
                sub_t = idx_t[c0:c1]  # [C]
                # Bar t=0 has <2 bars -> leave exact 0.0 (matching sliding window rule!)
                nz_mask = (sub_t >= 1).to(dtype).view(-1, 1, 1)
                # Window for original bar `t` in padded tensor is `[t .. t + L - 1]`
                w_idx = sub_t.unsqueeze(1) + lags  # [C, L]
                up_w = u_p_pad[w_idx]
                un_w = u_n_pad[w_idx]
                eu_w = e_u_pad[w_idx]
                al_w = al_pad[w_idx]
                ht_p, ht_n, he_t = self.temporal_enc.forward_from_projected(up_w, un_w, eu_w, al_w)
                ht_p_l, ht_n_l = self._sym_rms_lock(ht_p, ht_n, alive_all[sub_t])
                hp_out[c0:c1] = ht_p_l * nz_mask
                hn_out[c0:c1] = ht_n_l * nz_mask
                he_out[c0:c1] = he_t * nz_mask
            return hp_out, hn_out, he_out

        hp_out = torch.zeros((T, N, self.d_model), dtype=dtype, device=dev)
        hn_out = torch.zeros((T, N, self.d_model), dtype=dtype, device=dev)
        he_out = torch.zeros((T, N, self.d_model), dtype=dtype, device=dev)

        # Start at t = 1 (t = 0 has < 2 bars so temporal residual is exact 0.0, matching forward!)
        for c0 in range(1, T, int(chunk_size)):
            c1 = min(T, c0 + int(chunk_size))
            up_w = u_p_pad[c0 : c1 + pad].unfold(0, L, 1).permute(0, 3, 1, 2)
            un_w = u_n_pad[c0 : c1 + pad].unfold(0, L, 1).permute(0, 3, 1, 2)
            eu_w = e_u_pad[c0 : c1 + pad].unfold(0, L, 1).permute(0, 3, 1, 2)
            al_w = al_pad[c0 : c1 + pad].unfold(0, L, 1).permute(0, 2, 1)
            ht_p, ht_n, he_t = self.temporal_enc.forward_from_projected(up_w, un_w, eu_w, al_w)
            ht_p_l, ht_n_l = self._sym_rms_lock(ht_p, ht_n, alive_all[c0:c1])
            hp_out[c0:c1] = ht_p_l
            hn_out[c0:c1] = ht_n_l
            he_out[c0:c1] = he_t

        return hp_out, hn_out, he_out

    def apply_weight_space_inertia(
        self,
        w_target: torch.Tensor,
        w_prev: torch.Tensor,
        alive: torch.Tensor,
        *,
        even_ctx: torch.Tensor | None = None,
        max_coin: float = 0.18,
        is_sq_cover: torch.Tensor | None = None,
        a_cov: float = 0.68,
    ) -> torch.Tensor:
        """Apply differentiable weight-space inertial deadzone directly on `(w_target, w_prev)`."""
        assert self.inertial_head is not None
        ctx = even_ctx if even_ctx is not None else self.last_even_ctx
        if ctx is None:
            raise RuntimeError('last_even_ctx is None: call actor(...) before apply_weight_space_inertia(...)')
        return self.inertial_head.forward_weight_space(
            w_target, w_prev, ctx, alive, max_coin=max_coin, is_sq_cover=is_sq_cover, a_cov=a_cov
        )

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        seq_odd: torch.Tensor | None = None,
        seq_even: torch.Tensor | None = None,
        rolling_buffer: RollingTemporalBufferV17 | None = None,
        preprojected_window: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        precomputed_temp: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        w_prev_override: torch.Tensor | None = None,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass supporting snapshot, window, `rolling_buffer`, `preprojected_window`, or O(1) `precomputed_temp`."""
        se_masked = s_even * self.even_stream_mask
        alive = (se_masked.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        lsr_avail = s_even[:, :, 33] if self.even_dim > 33 else torch.ones_like(alive)

        se_clean = se_masked * af
        h_even = self.even_enc(se_clean) * af

        # Strictly sign-even, permutation-invariant global regime vector (available BEFORE temporal & attn gates!)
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

        # Optional Upgrade #1: Pure Exogenous Causal Temporal Trajectory Context (regime-gated LayerScale!)
        if self.res_gate_reg_temp is not None and self.alpha_temp_odd_raw is not None and self.alpha_temp_even_raw is not None:
            d_temp = torch.tanh(self.res_gate_reg_temp(reg_norm))  # [B, 2]
            a_temp_odd = (self.alpha_max * torch.sigmoid(self.layerscale_beta * (self.alpha_temp_odd_raw + d_temp[:, 0:1]))).unsqueeze(-1)
            a_temp_even = (self.alpha_max * torch.sigmoid(self.layerscale_beta * (self.alpha_temp_even_raw + d_temp[:, 1:2]))).unsqueeze(-1)
        else:
            a_temp_even = self.get_alpha_temp_even()
            a_temp_odd = self.get_alpha_temp_odd()
        h_temp_p: torch.Tensor | None = None
        h_temp_n: torch.Tensor | None = None
        if self.temporal_enc is not None and precomputed_temp is not None:
            ht_p_l, ht_n_l, he_t = precomputed_temp
            h_temp_p = ht_p_l * af
            h_temp_n = ht_n_l * af
            h_even = (h_even + a_temp_even * he_t) * af
            with torch.no_grad():
                self.last_temp_rms = float(torch.sqrt((h_temp_p.pow(2).sum() / (alive.sum() * self.d_model + 1e-12))).item())
        elif self.temporal_enc is not None and preprojected_window is not None:
            u_p_w, u_n_w, e_u_w, al_w = preprojected_window
            if u_p_w.shape[1] >= 2:
                ht_p, ht_n, he_t = self.temporal_enc.forward_from_projected(u_p_w, u_n_w, e_u_w, al_w)
                h_temp_p, h_temp_n = self._sym_rms_lock(ht_p, ht_n, alive)
                h_even = (h_even + a_temp_even * he_t) * af
                with torch.no_grad():
                    self.last_temp_rms = float(torch.sqrt((h_temp_p.pow(2).sum() / (alive.sum() * self.d_model + 1e-12))).item())
            else:
                self.last_temp_rms = 0.0
        elif self.temporal_enc is not None and rolling_buffer is not None:
            u_p_w, u_n_w, e_u_w, al_w = self.push_rolling_bar(
                rolling_buffer, s_odd, s_even, drop_carry_mask=drop_carry_mask
            )
            if u_p_w.shape[1] >= 2:
                ht_p, ht_n, he_t = self.temporal_enc.forward_from_projected(u_p_w, u_n_w, e_u_w, al_w)
                h_temp_p, h_temp_n = self._sym_rms_lock(ht_p, ht_n, alive)
                h_even = (h_even + a_temp_even * he_t) * af
                with torch.no_grad():
                    self.last_temp_rms = float(torch.sqrt((h_temp_p.pow(2).sum() / (alive.sum() * self.d_model + 1e-12))).item())
            else:
                self.last_temp_rms = 0.0
        elif self.temporal_enc is not None and seq_odd is not None and seq_even is not None and seq_odd.shape[1] >= 2:
            seq_se_alive = seq_even * self.even_stream_mask.unsqueeze(1)
            alive_seq = (seq_se_alive.abs().sum(dim=-1) > 0).to(s_odd.dtype)  # [B, L, N]
            # Pure exogenous market channels (portfolio ch 40..41 odd & 24..29 even masked -> zero step-spike!)
            seq_se_m = seq_even * self.temp_even_mask.unsqueeze(1)
            seq_so_m = seq_odd * self.odd_stream_mask.unsqueeze(1)
            if not self.hard_mask_carry and drop_carry_mask is not None:
                c_keep = 1.0 - (1.0 - carry_scale.unsqueeze(1)) * self.carry_odd_mask.unsqueeze(1)
                seq_so_m = seq_so_m * c_keep
            alive_seq_eff = alive_seq.clone()
            alive_seq_eff[:, -1] = alive
            ht_p, ht_n, he_t = self.temporal_enc.forward_step(seq_so_m, seq_se_m, alive_seq_eff)
            h_temp_p, h_temp_n = self._sym_rms_lock(ht_p, ht_n, alive)
            h_even = (h_even + a_temp_even * he_t) * af
            with torch.no_grad():
                self.last_temp_rms = float(torch.sqrt((h_temp_p.pow(2).sum() / (alive.sum() * self.d_model + 1e-12))).item())
        else:
            self.last_temp_rms = 0.0

        # Stream-RMS-Locked semantic encoders
        hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3 = self._compute_streams_locked(s_odd, alive, carry_scale, lsr_avail)

        # Bit-exact 0.00e+00 sign-even inter-stream cosine collision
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

        # Fuse shared coin-level even context cleanly via residual LayerNorm & cache for weight-space inertia!
        even_ctx = self.even_ctx_ln(h_even + 0.5 * ce_coin) * af  # [B, N, D]
        self.last_even_ctx = even_ctx

        # Global + coin competitive availability-masked Simplex Gate with smooth Softplus Carry Brake
        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))
        l_coin = self.film_coin(even_ctx)
        # Smooth softplus carry brake (zero dead-ReLU starvation!)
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

        # Blend locked streams + causal temporal trajectory residual (both paired for bit-exact parity!)
        h_mix_p = (w_simp[..., 0:1] * hp_p + w_simp[..., 1:2] * hc_p + w_simp[..., 2:3] * hk_p) * af
        h_mix_n = (w_simp[..., 0:1] * hp_n + w_simp[..., 1:2] * hc_n + w_simp[..., 2:3] * hk_n) * af
        if h_temp_p is not None and h_temp_n is not None:
            h_mix_p = (h_mix_p + a_temp_odd * h_temp_p) * af
            h_mix_n = (h_mix_n + a_temp_odd * h_temp_n) * af

        # Upgrade #2: Precompute strictly sign-even pair-difference attention weights W [B, H, N, N] & cached V
        w_pair, v_pos, v_neg = self.pair_attn.precompute_even_weights(h_mix_p, h_mix_n, even_ctx, alive)
        gamma_mid = 2.0 * torch.sigmoid(self.film_mid(even_ctx)) * af

        if self.attn_scale > 0.0:
            if self.res_gate_reg_attn is not None and self.res_gate_coin_attn is not None and self.alpha_attn_raw is not None:
                d_attn = torch.tanh(self.res_gate_reg_attn(reg_norm).unsqueeze(1) + self.res_gate_coin_attn(even_ctx))
                a_attn = self.alpha_max * torch.sigmoid(self.layerscale_beta * (self.alpha_attn_raw + d_attn)) * af
            else:
                a_attn = self.get_alpha_attn()
            z_pos = (h_mix_p + a_attn * self.pair_attn.forward_with_values(v_pos, alive, w_pair)) * af
            z_neg = (h_mix_n + a_attn * self.pair_attn.forward_with_values(v_neg, alive, w_pair)) * af
        else:
            a_attn = 0.0
            z_pos = h_mix_p * af
            z_neg = h_mix_n * af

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
        # Round 5: Bit-exact 0.00e+00 z-stage symmetric RMS stabilizer (floor=0.05 preserves quiet-bar damping!)
        # Guarantees identical calibrated mu_rms (~0.10-0.13) & responsive conv_gate across Full/Snap/Compact/BasisOnly!
        z_pos_l, z_neg_l = self._sym_rms_lock_floor(z_pos, z_neg, alive, min_rms=0.05)

        raw_pos = self._raw_odd_readout(z_pos_l, gamma_mid, alive)
        raw_neg = self._raw_odd_readout(z_neg_l, gamma_mid, alive)

        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        w_raw = 0.5 * (raw_pos - raw_neg) * gain * alive
        w_raw = (w_raw - (w_raw.sum(dim=-1, keepdim=True) / n_alive)) * alive

        # Upgrade #3: Differentiable Turnover-Aware Inertial Policy Head
        # In default `weight_space` mode, `w_raw` (calibrated RMS ~0.10-0.13) is returned cleanly to
        # `project_weights_v17_torch`, which applies `apply_weight_space_inertia(w_target, w_prev)`
        # AFTER ZCA / inv-vol / beta-neut / target-vol (ZERO double-ZCA, ZERO double-inv-vol, ZERO double-EMA!).
        if self.inertial_head is not None and self.inertial_mode == 'score_space':
            w_prev_norm = (
                w_prev_override * alive
                if w_prev_override is not None
                else s_odd[:, :, self.port_w_prev_idx] * alive
            )
            w_prop = self.raw_score_scale * torch.tanh(w_raw / max(self.raw_score_scale, 1e-4)) * alive
            w_prop = (w_prop - (w_prop.sum(dim=-1, keepdim=True) / n_alive)) * alive
            mu = self.inertial_head(w_prop, w_prev_norm * self.raw_score_scale, even_ctx, alive)
        else:
            mu = w_raw

        reg_mult = torch.ones(s_odd.shape[0], dtype=s_odd.dtype, device=s_odd.device)
        return mu, reg_mult


def project_weights_v17_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    mkt_beta_t: torch.Tensor,
    eq_dd: torch.Tensor,
    mom18_t: torch.Tensor,
    mom42_t: torch.Tensor,
    oi_d42_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: CryptoEnvConfig,
    *,
    actor: EquivariantV17Actor | None = None,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.75,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """V17 Differentiable Risk + Weight-Space Inertial C0 Projection (0.00e+00 FP32 sign-odd!).

    Eliminates Round 2's double-ZCA / double-inv-vol / double-EMA trap by applying
    `actor.apply_weight_space_inertia(w_target, w_prev)` directly in risk-scaled weight space
    (replacing rigid external `ema_alpha` & `deadband`) followed by exact C0 zero-centered projection!
    """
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
    vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    dd_scale = torch.clamp(
        1.0 - torch.relu(eq_dd - float(cfg.dd_throttle_start)) * float(cfg.dd_throttle_slope),
        min=float(cfg.dd_throttle_floor),
        max=1.0,
    )
    mkt_s = m_mkt_t if m_mkt_t is not None else torch.ones_like(dd_scale)
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate * mkt_s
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
        w, alive_f,
        max_coin=float(cfg.max_coin),
        max_net=0.05 if cfg.zero_center else float(cfg.max_net),
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
        zero_center=bool(cfg.zero_center),
    )


# ==============================================================================
# 5. V17 Compact Bit-Exact Sign-Even Tail-Aware 10-Quantile CVaR Critic
# ==============================================================================
class EvenQuantileCritic10V17(nn.Module):
    """Compact (~13k params vs V16's 23.2k = -44%) Bit-Exact 0.00e+00 Sign-Even CVaR Critic.

    Fixes two V16 critic bottlenecks:
      1. Eliminates 17x `enc_odd` gradient starvation by projecting `s_odd` into a compact zero-bias
         subspace `z = W_odd s_odd` and feeding exact sign-even `(|z|, tanh(z^2))` directly into
         the coin encoder (first-order gradients + exact 0.00e+00 parity without bloated raw concat).
      2. Adds N-invariant smooth tail pooling (`soft_max_lse` alongside `mean` and `rms`) so CVaR_20%
         directly detects single-coin squeeze tail risk across variable universe sizes N = 8, 16, 60.
    """

    def __init__(
        self,
        odd_dim: int = V15_STATE_ODD_DIM,
        even_dim: int = V15_STATE_EVEN_DIM,
        d_critic: int = 48,
        d_odd_sub: int = 24,
        lse_temp: float = 3.0,
        port_w_idx: int = 40,
        align_odd_indices: tuple[int, ...] = (2, 3, 4, 12, 21, 27, 41),
    ) -> None:
        super().__init__()
        self.odd_dim = int(odd_dim)
        self.even_dim = int(even_dim)
        self.d_critic = int(d_critic)
        self.d_odd_sub = int(d_odd_sub)
        self.lse_temp = float(lse_temp)
        self.n_quantiles = 10
        self.register_buffer('taus', torch.tensor(QUANTILE_TAUS_10, dtype=torch.float32), persistent=False)

        # Explicit bit-exact 0.00e+00 sign-even portfolio-vs-market alignment channels: w_prev * market_odd!
        valid_align = tuple(i for i in align_odd_indices if 0 <= int(i) < self.odd_dim)
        self.use_port_align = (0 <= int(port_w_idx) < self.odd_dim) and len(valid_align) > 0
        self.port_w_idx = int(port_w_idx)
        self.n_align = len(valid_align) if self.use_port_align else 0
        if self.use_port_align:
            self.register_buffer('idx_align_odd', torch.tensor(valid_align, dtype=torch.long), persistent=False)

        self.enc_odd = nn.Linear(self.odd_dim, self.d_odd_sub, bias=False)
        self.enc_even = nn.Sequential(
            nn.Linear(self.even_dim + 2 * self.d_odd_sub + self.n_align, self.d_critic),
            nn.LayerNorm(self.d_critic),
            nn.GELU(),
        )
        self.coin_mlp = nn.Sequential(
            nn.Linear(self.d_critic, self.d_critic),
            nn.GELU(),
        )
        # 3 N-invariant pools: [mean, rms, smooth_tail_lse] -> compact bottleneck
        h_mid = max(24, (self.d_critic * 2) // 3)
        self.head = nn.Sequential(
            nn.Linear(self.d_critic * 3, h_mid),
            nn.GELU(),
            nn.Linear(h_mid, self.n_quantiles),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.head[-1], gain=0.15)

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor) -> torch.Tensor:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        alive_b = alive > 0.5
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # Symmetrized zero-bias odd energy projection -> bit-exact 0.00e+00 sign-even!
        zp = self.enc_odd(s_odd * af) * af
        zn = self.enc_odd((-s_odd) * af) * af
        z_sq = 0.5 * (zp * zp + zn * zn)
        z_abs = torch.sqrt(z_sq + 1e-8) - 1e-4
        z_sq_t = torch.tanh(z_sq)

        parts = [s_even * af, z_abs * af, z_sq_t * af]
        if self.use_port_align:
            # Explicit sign-even portfolio-vs-market alignment: (-w)*(-m) == +w*m (bit-exact 0.00e+00!)
            wp = s_odd[:, :, self.port_w_idx : self.port_w_idx + 1] * af
            mp = s_odd.index_select(-1, self.idx_align_odd) * af
            align_even = 0.5 * (torch.tanh(wp * mp * 2.0) + torch.tanh((-wp) * (-mp) * 2.0)) * af
            parts.append(align_even)

        h = self.enc_even(torch.cat(parts, dim=-1)) * af
        h = (h + self.coin_mlp(h)) * af

        # 3 N-invariant permutation-invariant pools (exact zero dead-coin leakage!)
        h_mean = h.sum(dim=1) / n_alive
        h_rms = torch.sqrt(((h * h) * af).sum(dim=1) / n_alive + 1e-12) * has_alive

        # N-invariant smooth tail max: (1/tau) * log( (1/n_alive) * sum_{i alive} exp(tau * h_i) )
        tau = self.lse_temp
        scaled = (tau * h).clamp(min=-20.0, max=20.0)
        big_neg = torch.finfo(s_odd.dtype).min / 4.0
        any_av = (alive.sum(dim=-1) > 0.5).view(-1, 1, 1)
        scaled_m = scaled.masked_fill((~alive_b).unsqueeze(-1) & any_av, big_neg)
        lse_max = torch.logsumexp(scaled_m, dim=1) - torch.log(n_alive)
        h_tail = (lse_max / tau) * has_alive

        return self.head(torch.cat([h_mean, h_rms, h_tail], dim=-1))

    def cvar_value(self, s_odd: torch.Tensor, s_even: torch.Tensor, *, lambda_cvar: float = 0.30) -> torch.Tensor:
        q = self.forward(s_odd, s_even)
        q_sorted = torch.sort(q, dim=-1).values
        mean_q = q_sorted.mean(dim=-1)
        cvar_20 = q_sorted[..., :2].mean(dim=-1)
        return (1.0 - float(lambda_cvar)) * mean_q + float(lambda_cvar) * cvar_20


def build_v17_actor(cfg: V17ArchConfig | None = None, device: torch.device | str = 'cpu') -> EquivariantV17Actor:
    return EquivariantV17Actor(cfg=cfg).to(device)


def build_v17_critic(cfg: V17ArchConfig | None = None, device: torch.device | str = 'cpu') -> EvenQuantileCritic10V17:
    c = cfg if cfg is not None else V17ArchConfig()
    d_odd_sub = max(16, c.d_critic // 2)
    return EvenQuantileCritic10V17(
        odd_dim=c.odd_dim, even_dim=c.even_dim, d_critic=c.d_critic, d_odd_sub=d_odd_sub, port_w_idx=c.port_w_prev_idx
    ).to(device)


# Pre-registered V17 architectural ablation & deployment presets (ready for Colab L4/T4 GPU runs)
V17_PRESETS: dict[str, V17ArchConfig] = {
    'V17_Full_d48': V17ArchConfig(d_model=48, d_critic=48, d_temp=16, n_heads=4, d_qk=6, use_temporal=True, use_inertial_head=True),
    'V17_Compact_d32': V17ArchConfig(d_model=32, d_critic=32, d_temp=12, n_heads=4, d_qk=6, use_temporal=True, use_inertial_head=True),
    'V17_Snap_PairInert_d48': V17ArchConfig(d_model=48, d_critic=48, d_temp=16, n_heads=4, d_qk=6, use_temporal=False, use_inertial_head=True),
    'V17_BasisOnly_Compact_d32': V17ArchConfig(
        d_model=32, d_critic=32, d_temp=12, n_heads=4, d_qk=6,
        carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True,
        use_temporal=True, use_inertial_head=True,
    ),
    'V17_PriceBasis_d48': V17ArchConfig(
        d_model=48, d_critic=48, d_temp=16, n_heads=4, d_qk=6,
        carry_mode='basis_only', hard_mask_crowd=True,
        use_temporal=True, use_inertial_head=True,
    ),
}


def build_v17_preset(
    name: str,
    *,
    device: torch.device | str = 'cpu',
) -> tuple[EquivariantV17Actor, EvenQuantileCritic10V17, V17ArchConfig]:
    if name not in V17_PRESETS:
        raise KeyError(f'Unknown V17 preset {name!r}; available: {sorted(V17_PRESETS)}')
    cfg = V17_PRESETS[name]
    return build_v17_actor(cfg, device=device), build_v17_critic(cfg, device=device), cfg


def probe_v17_invariants(
    actor: EquivariantV17Actor,
    critic: EvenQuantileCritic10V17,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (8, 16, 60),
    seq_len: int = 16,
    lambda_cvar: float = 0.30,
) -> dict:
    """Comprehensive invariance probe across variable N=(8, 16, 60), temporal L, & dead-coin corruption."""
    enforce_exact_fp32_v17()
    dev = torch.device(device)
    actor_eval, critic_eval = actor.eval(), critic.eval()
    g = torch.Generator(device=dev)
    g.manual_seed(1717)

    max_mu_odd_snap = 0.0
    max_mu_odd_seq = 0.0
    max_q_even = 0.0
    max_cvar_even = 0.0
    max_perm_snap = 0.0
    max_perm_seq = 0.0
    max_dead_leak_actor = 0.0
    max_dead_leak_critic = 0.0
    max_causal_prefix_err = 0.0

    with torch.no_grad():
        for n_c in n_coins_list:
            B = 4
            L = int(seq_len)
            seq_o = torch.randn((B, L, n_c, actor.odd_dim), device=dev, generator=g)
            seq_e = torch.rand((B, L, n_c, actor.even_dim), device=dev, generator=g) + 0.1
            seq_e[:, :, :, 33] = 1.0
            # Mask 2 coins as dead (at least 1 coin dead even for N=8)
            n_dead = 2
            seq_o[:, :, -n_dead:, :] = 0.0
            seq_e[:, :, -n_dead:, :] = 0.0
            # Also make one alive coin dead in early history (dynamic listing test!)
            seq_o[:, : L // 2, 0, :] = 0.0
            seq_e[:, : L // 2, 0, :] = 0.0

            so = seq_o[:, -1]
            se = seq_e[:, -1]

            # 1. Snapshot sign-oddness & critic sign-evenness
            mu_p, _ = actor_eval(so, se)
            mu_n, _ = actor_eval(-so, se)
            max_mu_odd_snap = max(max_mu_odd_snap, float((mu_p + mu_n).abs().max().item()))

            q_p, q_n = critic_eval(so, se), critic_eval(-so, se)
            cv_p = critic_eval.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic_eval.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_even = max(max_q_even, float((q_p - q_n).abs().max().item()))
            max_cvar_even = max(max_cvar_even, float((cv_p - cv_n).abs().max().item()))

            # 2. Temporal sequence sign-oddness
            mu_sp, _ = actor_eval(so, se, seq_odd=seq_o, seq_even=seq_e)
            mu_sn, _ = actor_eval(-so, se, seq_odd=-seq_o, seq_even=seq_e)
            max_mu_odd_seq = max(max_mu_odd_seq, float((mu_sp + mu_sn).abs().max().item()))

            # 3. Coin-permutation equivariance (snapshot & sequence)
            perm = torch.randperm(n_c, device=dev, generator=g)
            mu_perm_snap, _ = actor_eval(so[:, perm], se[:, perm])
            max_perm_snap = max(max_perm_snap, float((mu_perm_snap - mu_p[:, perm]).abs().max().item()))

            mu_perm_seq, _ = actor_eval(so[:, perm], se[:, perm], seq_odd=seq_o[:, :, perm], seq_even=seq_e[:, :, perm])
            max_perm_seq = max(max_perm_seq, float((mu_perm_seq - mu_sp[:, perm]).abs().max().item()))

            # 4. Dead-coin zero-leakage test: inject huge noise into dead coins' ODD channels (while even==0 => dead)
            seq_o_corrupt = seq_o.clone()
            seq_o_corrupt[:, :, -n_dead:, :] = 1e5 * torch.randn((B, L, n_dead, actor.odd_dim), device=dev, generator=g)
            so_corrupt = seq_o_corrupt[:, -1]
            mu_dead, _ = actor_eval(so_corrupt, se, seq_odd=seq_o_corrupt, seq_even=seq_e)
            max_dead_leak_actor = max(
                max_dead_leak_actor,
                float((mu_dead - mu_sp).abs().max().item()),
                float(mu_dead[:, -n_dead:].abs().max().item()),
            )
            q_dead = critic_eval(so_corrupt, se)
            max_dead_leak_critic = max(max_dead_leak_critic, float((q_dead - q_p).abs().max().item()))

            # 5. Strict causal prefix invariance inside temporal encoder (corrupt >= t0 -> 0.00e+00 change on < t0)
            if actor_eval.temporal_enc is not None:
                alive_seq = (seq_e.abs().sum(dim=-1) > 0).to(seq_o.dtype)
                t0 = L // 2
                hp1, hn1, he1 = actor_eval.temporal_enc.forward_sequence(seq_o, seq_e, alive_seq)
                seq_o_fut = seq_o.clone()
                seq_e_fut = seq_e.clone()
                seq_o_fut[:, t0:] = 1e3 * torch.randn_like(seq_o_fut[:, t0:])
                seq_e_fut[:, t0:] = 1e3 * torch.rand_like(seq_e_fut[:, t0:]) + 1.0
                alive_fut = (seq_e_fut.abs().sum(dim=-1) > 0).to(seq_o.dtype)
                hp2, hn2, he2 = actor_eval.temporal_enc.forward_sequence(seq_o_fut, seq_e_fut, alive_fut)
                max_causal_prefix_err = max(
                    max_causal_prefix_err,
                    float((hp1[:, :t0] - hp2[:, :t0]).abs().max().item()),
                    float((hn1[:, :t0] - hn2[:, :t0]).abs().max().item()),
                    float((he1[:, :t0] - he2[:, :t0]).abs().max().item()),
                )

    exact_zero = (
        max_mu_odd_snap == 0.0
        and max_mu_odd_seq == 0.0
        and max_q_even == 0.0
        and max_cvar_even == 0.0
        and max_dead_leak_actor == 0.0
        and max_dead_leak_critic == 0.0
        and max_causal_prefix_err == 0.0
    )
    return {
        'mu_sign_odd_snap_max_err': max_mu_odd_snap,
        'mu_sign_odd_seq_max_err': max_mu_odd_seq,
        'q10_sign_even_max_err': max_q_even,
        'cvar_sign_even_max_err': max_cvar_even,
        'perm_snap_max_err': max_perm_snap,
        'perm_seq_max_err': max_perm_seq,
        'dead_coin_leak_actor_max_err': max_dead_leak_actor,
        'dead_coin_leak_critic_max_err': max_dead_leak_critic,
        'causal_prefix_max_err': max_causal_prefix_err,
        'exact_fp32_zero': bool(exact_zero),
    }
