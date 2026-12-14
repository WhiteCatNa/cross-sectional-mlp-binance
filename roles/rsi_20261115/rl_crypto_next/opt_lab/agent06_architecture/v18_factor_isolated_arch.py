"""V18 Factor-Stream-Isolated Equivariant Architecture + Dynamic Missing-OI Gate + Monotone Quantile CVaR Critic.

Strictly isolated standalone module inside `opt_lab/agent06_architecture/`.
Zero edits to frozen `v17_arch.py` (which runs live on Colab L4!).

Core V18 Architectural Breakthroughs:
  1. `DynamicMissingOIGateV18`:
     - Detects per-coin OI/LSR availability strictly from sign-even availability & energy flags (0.00e+00 parity).
     - Applies availability-masked cross-sectional zero-centering & symmetrized RMS standardization strictly
       over valid-OI coins (`n_oi >= 2`), cleanly collapsing Crowd stream to exact 0.0 when `n_oi < 2`.
     - Guarantees bit-exact `0.00e+00` leakage & ZERO cross-sectional rank poisoning from arbitrary (`±1e5`)
       corrupt values on missing-OI coins across both Actor and Critic.
  2. `FactorIsolatedV18Actor`:
     - Eliminates Momentum stream domination over Basis/Carry, Orthogonal Non-Basis Physics, and Crowd/OI via:
       (a) 4 pairwise-disjoint sealed factor streams (`mom`, `carry_basis`, `non_basis`, `crowd_oi`), each with
           its OWN isolated zero-bias odd encoder, isolated 2-head self-excluded PairDiff attention, isolated
           odd readout, and symmetric per-stream RMS calibration (Momentum gradients CANNOT overwrite Basis/NonBasis!).
       (b) Bit-exact `0.00e+00` FP32 sign-odd cross-sectional Gram-Schmidt orthogonalization of non-momentum
           factor alphas against Momentum (`a_k_orth = a_k - lambda_k * beta_{k->0} * a_mom`).
       (c) Differentiable 4-step exact water-filling `CappedAvailabilitySimplexRouterV18` strictly enforcing
           `w_mom <= cap_mom` (default 0.45) and optional non-momentum exploration floors whenever >= 2 streams
           are live, while strictly zeroing unavailable or hard-masked streams.
       (d) Optional strictly causal exogenous multi-scale EMA temporal trajectory context + smooth C-infinity
           quartic deadzone `TurnoverAwareInertialHeadV18` (`weight_space` & `score_space`).
  3. `MonotoneQuantileCriticV18`:
     - Median-anchored bidirectional cumsum softplus quantile parameterization:
         `q_{4-k} = q_c - sum_{j=0}^k (softplus(d_lo_j) + eps)`
         `q_{5+k} = q_c + sum_{j=0}^k (softplus(d_hi_j) + eps)`
     - Mathematically guarantees STRICT zero-crossing monotonicity (`q_0 < q_1 < ... < q_9`) on 100% of inputs
       with ZERO `torch.sort` permutation discontinuities and decoupled left-tail CVaR vs right-tail gradients.
     - Bit-exact `0.00e+00` FP32 sign-evenness, coin-permutation invariance, and `0.00e+00` dead-coin &
       missing-OI leakage.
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


def enforce_exact_fp32_v18() -> None:
    """Enforce IEEE-754 exact FP32 (disable TF32) on CUDA matmul & cuDNN."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ==============================================================================
# 0. Disjoint 4-Stream Schema Layout (Supports BOTH V15 54/37 AND V17 67/42!)
# ==============================================================================
@dataclass(frozen=True)
class V18StreamLayout:
    """Pairwise-disjoint 4-stream channel routing + OI availability metadata."""

    odd_dim: int
    even_dim: int
    idx_mom: tuple[int, ...]
    idx_carry: tuple[int, ...]
    idx_nonbasis: tuple[int, ...]
    idx_crowd: tuple[int, ...]
    idx_xs_even: tuple[int, ...]
    idx_even_oi: tuple[int, ...]
    idx_even_carry: tuple[int, ...]
    lsr_avail_even_idx: int | None
    port_w_prev_idx: int
    port_dw_prev_idx: int
    port_even_start: int
    port_even_end: int
    align_odd_indices: tuple[int, ...]

    def validate_disjoint(self) -> None:
        sets = [set(self.idx_mom), set(self.idx_carry), set(self.idx_nonbasis), set(self.idx_crowd)]
        names = ('mom', 'carry', 'nonbasis', 'crowd')
        for i in range(4):
            for j in range(i + 1, 4):
                inter = sets[i] & sets[j]
                if inter:
                    raise ValueError(f'V18 streams {names[i]} and {names[j]} overlap on channels {sorted(inter)}')
        for nm, s in zip(names, sets):
            for ch in s:
                if not (0 <= ch < self.odd_dim):
                    raise ValueError(f'Stream {nm} channel {ch} out of range [0, {self.odd_dim})')


def build_v18_stream_layout(
    *,
    odd_dim: int = 67,
    even_dim: int = 42,
    price_mode: str = 'clean',      # 'clean' (drops toxic ch 2, 14) | 'full' | 'slow'
    carry_mode: str = 'full',       # 'full' | 'basis_only'
    include_basis_breakout_in_nonbasis: bool = False,
) -> V18StreamLayout:
    """Build strictly disjoint 4-stream routing for V17 (67/42) or V15/V16 (54/37) schemas."""
    is_v17_phys = odd_dim >= 67 and even_dim >= 42

    # 1. Stream 0 (Momentum / Price) & Stream 2 (Orthogonal Non-Basis Physics)
    if is_v17_phys:
        if price_mode == 'slow':
            raw_mom = PRICE_V15_SLOW_IDX
        elif price_mode == 'full':
            raw_mom = PRICE_V15_FULL_IDX
        else:
            raw_mom = tuple(i for i in PRICE_V15_FULL_IDX if i not in (2, 14))
        nb_base = (59, 60, 61, 63, 64, 65, 66)
        raw_nb = nb_base + ((62,) if include_basis_breakout_in_nonbasis else ())
    else:
        # On 54-dim V15 schema, carve out pure idiosyncratic/derived non-momentum channels strictly inside PRICE_V15!
        v15_nonbasis_carve = (11, 12, 13, 46, 47, 48, 49, 50, 51, 53)
        base_p = PRICE_V15_SLOW_IDX if price_mode == 'slow' else (
            PRICE_V15_FULL_IDX if price_mode == 'full' else tuple(i for i in PRICE_V15_FULL_IDX if i not in (2, 14))
        )
        raw_mom = tuple(i for i in base_p if i not in v15_nonbasis_carve)
        raw_nb = tuple(i for i in v15_nonbasis_carve if i < odd_dim)

    # 2. Stream 1 (Basis / Funding Carry — strictly ZERO OI-dependent channels!)
    if carry_mode == 'basis_only':
        raw_carry = CARRY_V15_BASIS_ONLY_IDX + ((54, 55, 56) if is_v17_phys else ())
    else:
        raw_carry = CARRY_V15_FULL_IDX + ((54, 55, 56) if is_v17_phys else ())

    # 3. Stream 3 (Crowd / OI — consolidates ALL OI/LSR-dependent odd channels under DynamicMissingOIGateV18!)
    raw_crowd = CROWD_V15_IDX + ((57, 58) if is_v17_phys else ())

    idx_mom = tuple(i for i in raw_mom if 0 <= i < odd_dim)
    idx_carry = tuple(i for i in raw_carry if 0 <= i < odd_dim)
    idx_nb = tuple(i for i in raw_nb if 0 <= i < odd_dim)
    idx_crowd = tuple(i for i in raw_crowd if 0 <= i < odd_dim)

    xs_even = tuple(i for i in (XS_EVEN_V15_IDX + ((38, 39, 40, 41) if is_v17_phys else ())) if i < even_dim)
    # OI-dependent even channels: oi_d42(8), oi_z(9), lsr_conv(13), lsr_avail(33), v17_e_oi_liq_stress(38)
    idx_even_oi = tuple(i for i in (8, 9, 13, 33, 38) if i < even_dim)
    idx_even_carry = tuple(i for i in EVEN_CARRY_CROWD_V15_IDX + ((40,) if is_v17_phys else ()) if i < even_dim and i != 10)
    align_cands = [i for i in (3, 4, 12, 21, 27, 41, 55, 66) if i < odd_dim]

    layout = V18StreamLayout(
        odd_dim=int(odd_dim),
        even_dim=int(even_dim),
        idx_mom=idx_mom,
        idx_carry=idx_carry,
        idx_nonbasis=idx_nb,
        idx_crowd=idx_crowd,
        idx_xs_even=xs_even,
        idx_even_oi=idx_even_oi,
        idx_even_carry=idx_even_carry,
        lsr_avail_even_idx=33 if even_dim > 33 else None,
        port_w_prev_idx=40 if odd_dim > 40 else odd_dim - 2,
        port_dw_prev_idx=41 if odd_dim > 41 else odd_dim - 1,
        port_even_start=24,
        port_even_end=min(30, even_dim),
        align_odd_indices=tuple(align_cands),
    )
    layout.validate_disjoint()
    return layout


@dataclass
class V18ArchConfig:
    """Compact parameter-efficient configuration for V18 Factor-Stream-Isolated Architecture."""

    odd_dim: int = 67
    even_dim: int = 42
    price_mode: str = 'clean'
    carry_mode: str = 'full'
    include_basis_breakout_in_nonbasis: bool = False
    # Stream isolation dimensions
    d_stream: int = 16              # Per-stream isolated odd width (4 streams x 16 = 64 isolated width!)
    d_even: int = 40                # Shared sign-even context width
    d_critic: int = 48              # Monotone CVaR critic hidden width
    n_stream_heads: int = 2         # Per-stream PairDiff attention heads
    d_qk_stream: int = 4            # Per-stream Q/K dim
    stream_attn_init: float = 0.16  # Gentle LayerScale init per stream
    stream_target_rms: float = 0.35
    alpha_target_rms: float = 0.25
    odd_skip_scale: float = 0.25
    # Anti-momentum-domination controls
    cap_mom: float = 0.45           # Hard max simplex weight on Momentum when >= 2 streams are live!
    cap_carry: float = 0.65
    cap_nonbasis: float = 0.65
    cap_crowd: float = 0.50
    min_stream_floor: float = 0.05  # Guaranteed minimum budget floor on each available stream when feasible
    tau_gate: float = 0.55
    use_gram_schmidt_orth: bool = True
    orth_init: float = 0.50         # Initial orthogonalization strength of Carry/NonBasis/Crowd vs Momentum
    # Hard stream sealing switches
    hard_mask_mom: bool = False
    hard_mask_carry: bool = False
    hard_mask_nonbasis: bool = False
    hard_mask_crowd: bool = False
    # Optional causal temporal EMA context (exogenous only, OI-gate-aware!)
    use_temporal: bool = True
    d_temp: int = 12
    temp_max_len: int = 16
    temp_scale_init: float = 0.16
    # Differentiable turnover-aware inertial head
    use_inertial_head: bool = True
    inertial_mode: str = 'weight_space'  # 'weight_space' | 'score_space' | 'none'
    inertia_g_min: float = 0.05
    inertia_g_max: float = 0.55
    deadzone_min: float = 0.025
    deadzone_max: float = 0.30
    raw_score_scale: float = 0.25
    # Monotone quantile critic settings
    n_quantiles: int = 10
    mono_eps: float = 1e-4

    def to_dict(self) -> dict:
        return asdict(self)


def _inv_sigmoid(p: float) -> float:
    p_c = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p_c / (1.0 - p_c))


# ==============================================================================
# 1. Dynamic Missing-OI Availability Gate (Zero Rank Poisoning!)
# ==============================================================================
class DynamicMissingOIGateV18(nn.Module):
    """Availability-aware Missing-OI detector & rank-safe masked cross-sectional standardizer.

    Guarantees:
      - Bit-exact `0.00e+00` FP32 sign-even availability detection (`oi_eff_mask`).
      - Bit-exact `0.00e+00` leakage from missing-OI coins' arbitrary (`±1e5`) odd/even OI features
        into valid-OI coins' standardized scores, means, RMS denominators, and attention/critic pools.
      - Clean degenerate collapse: when fewer than 2 coins have valid OI on a bar (`n_oi < 2`),
        `oi_eff_mask` collapses to exact `0.0` (eliminating 1-coin division-by-zero / rank artifacts).
    """

    def __init__(
        self,
        even_dim: int,
        idx_even_oi: tuple[int, ...],
        lsr_avail_even_idx: int | None,
        *,
        min_valid_coins: int = 2,
    ) -> None:
        super().__init__()
        self.even_dim = int(even_dim)
        self.lsr_avail_even_idx = lsr_avail_even_idx
        self.min_valid_coins = max(int(min_valid_coins), 1)
        # OI-dependent even channels EXCLUDING the availability indicator itself (for safe masking!)
        oi_feat_even = tuple(i for i in idx_even_oi if i != lsr_avail_even_idx and 0 <= i < even_dim)
        self.register_buffer(
            'idx_even_oi_feat',
            torch.tensor(oi_feat_even, dtype=torch.long) if oi_feat_even else torch.zeros(0, dtype=torch.long),
            persistent=False,
        )
        # Binary mask with 1.0 on OI-feature even channels, 0.0 on non-OI channels
        oi_even_mask = torch.zeros(self.even_dim, dtype=torch.float32)
        for ch in oi_feat_even:
            oi_even_mask[ch] = 1.0
        self.register_buffer('oi_even_ch_mask', oi_even_mask.view(1, 1, -1), persistent=False)

    def detect_oi_mask(
        self,
        s_even: torch.Tensor,
        alive: torch.Tensor,
        *,
        oi_avail_override: torch.Tensor | None = None,
        hard_mask_crowd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(oi_coin_avail, oi_eff_mask)` both `[B, N]` strictly sign-even in `{0.0, 1.0}`."""
        if hard_mask_crowd:
            z = torch.zeros_like(alive)
            return z, z

        if oi_avail_override is not None:
            raw_avail = (oi_avail_override > 0.5).to(s_even.dtype)
        elif self.lsr_avail_even_idx is not None and self.lsr_avail_even_idx < s_even.shape[-1]:
            raw_avail = (s_even[:, :, self.lsr_avail_even_idx] > 0.5).to(s_even.dtype)
        elif self.idx_even_oi_feat.numel() > 0:
            oi_e = s_even.index_select(-1, self.idx_even_oi_feat)
            raw_avail = (oi_e.abs().sum(dim=-1) > 1e-8).to(s_even.dtype)
        else:
            raw_avail = torch.ones_like(alive)

        oi_coin_avail = alive * raw_avail
        n_oi = oi_coin_avail.sum(dim=-1, keepdim=True)
        bar_valid = (n_oi >= float(self.min_valid_coins) - 0.5).to(s_even.dtype)
        oi_eff_mask = oi_coin_avail * bar_valid
        return oi_coin_avail, oi_eff_mask

    def sanitize_even(self, s_even: torch.Tensor, oi_eff_mask: torch.Tensor) -> torch.Tensor:
        """Strictly zero OI-dependent even channels on coins where OI is missing/degenerate (0.00e+00 leak!)."""
        if self.idx_even_oi_feat.numel() == 0:
            return s_even
        # keep_mask = 1.0 on non-OI channels, oi_eff_mask on OI-feature channels
        keep = 1.0 - self.oi_even_ch_mask * (1.0 - oi_eff_mask.unsqueeze(-1))
        return s_even * keep

    def masked_even_mean_std(
        self,
        se_clean: torch.Tensor,
        alive: torch.Tensor,
        oi_eff_mask: torch.Tensor,
        idx_xs_even: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Availability-aware global mean & cross-sectional std (OI even channels normalize strictly by `n_oi`!).

        Prevents partial OI outages (e.g. 50% missing OI coins) from diluting global OI regime mean/dispersion
        while guaranteeing bit-exact 0.00e+00 leakage from missing-OI coins.
        """
        af = alive.unsqueeze(-1)
        if self.idx_even_oi_feat.numel() > 0:
            # Per-channel coin availability: `alive` on non-OI channels, `oi_eff_mask` on OI-feature channels!
            ch_avail = af * (1.0 - self.oi_even_ch_mask) + oi_eff_mask.unsqueeze(-1) * self.oi_even_ch_mask
        else:
            ch_avail = af.expand_as(se_clean)

        n_ch = ch_avail.sum(dim=1).clamp(min=1.0)
        has_ch = (ch_avail.sum(dim=1) > 0.5).to(se_clean.dtype)
        s_mean = ((se_clean * ch_avail).sum(dim=1) / n_ch) * has_ch

        s_xs = se_clean.index_select(-1, idx_xs_even)
        xs_av = ch_avail.index_select(-1, idx_xs_even)
        n_xs = xs_av.sum(dim=1).clamp(min=1.0)
        has_xs = (xs_av.sum(dim=1) > 0.5).to(se_clean.dtype)
        xs_m = ((s_xs * xs_av).sum(dim=1) / n_xs) * has_xs
        xs_d = (s_xs - xs_m.unsqueeze(1)) * xs_av
        s_xs_std = torch.sqrt((xs_d * xs_d).sum(dim=1) / n_xs + 1e-12) * has_xs
        return s_mean, s_xs_std

    @staticmethod
    def standardize_crowd_odd_pair(
        x_crowd_pos: torch.Tensor,
        x_crowd_neg: torch.Tensor,
        oi_eff_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank-safe, availability-masked, bit-exact `0.00e+00` sign-odd cross-sectional standardization.

        Missing-OI coins (`oi_eff_mask == 0`) are zeroed BEFORE mean/RMS computation, so arbitrary corrupt
        values on missing-OI coins have exact `0.00e+00` effect on valid-OI coins' statistics!
        """
        m3 = oi_eff_mask.unsqueeze(-1)  # [B, N, 1]
        n_oi = oi_eff_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)  # [B, 1, 1]

        xp = x_crowd_pos * m3
        xn = x_crowd_neg * m3
        # Masked cross-sectional zero-centering strictly over valid-OI coins (preserves exact sign-oddness!)
        mu_p = xp.sum(dim=1, keepdim=True) / n_oi
        mu_n = xn.sum(dim=1, keepdim=True) / n_oi
        cp = (xp - mu_p) * m3
        cn = (xn - mu_n) * m3

        # Symmetrized sign-even per-channel RMS strictly over valid-OI coins
        var_sym = 0.5 * ((cp * cp).sum(dim=1, keepdim=True) + (cn * cn).sum(dim=1, keepdim=True)) / n_oi
        rms = torch.sqrt(var_sym + 1e-6).clamp(min=0.05)

        out_p = torch.tanh(0.75 * (cp / rms)) * m3
        out_n = torch.tanh(0.75 * (cn / rms)) * m3
        return out_p, out_n


# ==============================================================================
# 2. Isolated Factor Stream Tower (Dedicated Encoder + PairDiff + Odd Readout)
# ==============================================================================
class IsolatedPairDiffAttnV18(nn.Module):
    """Lightweight 2-head self-excluded sign-odd Pair-Difference Attention strictly scoped to one factor stream."""

    def __init__(self, d_stream: int = 16, d_even: int = 40, *, n_heads: int = 2, d_qk: int = 4) -> None:
        super().__init__()
        if d_stream % n_heads != 0:
            raise ValueError(f'd_stream ({d_stream}) must be divisible by n_heads ({n_heads})')
        self.d_stream = int(d_stream)
        self.n_heads = int(n_heads)
        self.d_h = self.d_stream // self.n_heads
        self.d_qk = int(d_qk)

        self.q_proj = nn.Linear(d_even, self.n_heads * self.d_qk, bias=False)
        self.k_proj = nn.Linear(d_even, self.n_heads * self.d_qk, bias=False)
        self.q_norm = nn.LayerNorm(self.d_qk)
        self.k_norm = nn.LayerNorm(self.d_qk)

        # Multi-scale per-head inverse temperatures: Head 0 sharp local peers (tau~0.33), Head 1 broader cluster (tau~0.83)
        base_inv = [3.0, 1.2]
        init_inv = torch.tensor([base_inv[i % len(base_inv)] for i in range(self.n_heads)], dtype=torch.float32)
        self.inv_tau_raw = nn.Parameter(torch.log(torch.expm1((init_inv - 0.5).clamp(min=0.1))))
        self.beta_sim = nn.Parameter(torch.tensor([0.6, -0.2][: self.n_heads] + [0.0] * max(0, self.n_heads - 2)))
        self.log_n_scale_raw = nn.Parameter(torch.full((self.n_heads,), -1.5))

        self.edge_u = nn.Linear(d_even, self.n_heads)
        self.edge_v = nn.Linear(d_even, self.n_heads, bias=False)
        self.v_proj = nn.Linear(self.d_stream, self.d_stream, bias=False)
        self.out_proj = nn.Linear(self.d_stream, self.d_stream, bias=False)

        for m in (self.q_proj, self.k_proj, self.v_proj):
            _ortho_init(m, gain=1.0)
        _ortho_init(self.edge_u, gain=0.6)
        _ortho_init(self.edge_v, gain=0.6)
        _ortho_init(self.out_proj, gain=0.8)

    def forward_pair(
        self,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor,
        even_ctx: torch.Tensor,
        avail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bit-exact `0.00e+00` sign-odd pair-diff refinement strictly over `avail` coins."""
        B, N, _ = even_ctx.shape
        H = self.n_heads
        af = avail.unsqueeze(-1).to(even_ctx.dtype)
        avail_b = avail > 0.5
        n_av = avail.sum(dim=-1, keepdim=True).clamp(min=1.0)

        he = even_ctx * af
        q = self.q_norm(self.q_proj(he).view(B, N, H, self.d_qk)).permute(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(he).view(B, N, H, self.d_qk)).permute(0, 2, 1, 3)
        logits_e = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_qk))

        vp = self.v_proj(h_pos * af).view(B, N, H, self.d_h).permute(0, 2, 1, 3)
        vn = self.v_proj(h_neg * af).view(B, N, H, self.d_h).permute(0, 2, 1, 3)
        np_ = torch.sqrt((vp * vp).sum(dim=-1, keepdim=True) + 1e-12)
        nn_ = torch.sqrt((vn * vn).sum(dim=-1, keepdim=True) + 1e-12)
        sim_odd = 0.5 * (
            torch.matmul(vp / np_, (vp / np_).transpose(-1, -2))
            + torch.matmul(vn / nn_, (vn / nn_).transpose(-1, -2))
        )

        inv_tau = (0.5 + F.softplus(self.inv_tau_raw)).clamp(min=0.5, max=6.0).view(1, H, 1, 1)
        log_n_ratio = torch.log(n_av.clamp(min=2.0) / 16.0).view(B, 1, 1, 1)
        ss_scale = (1.0 + F.softplus(self.log_n_scale_raw).view(1, H, 1, 1) * log_n_ratio).clamp(min=0.5, max=2.5)
        beta = 1.5 * torch.tanh(self.beta_sim).view(1, H, 1, 1)
        logits = (logits_e + beta * sim_odd) * (inv_tau * ss_scale)

        big_neg = torch.finfo(even_ctx.dtype).min / 4.0
        key_dead = (~avail_b).view(B, 1, 1, N)
        any_av = (avail.sum(dim=-1) > 0.5).view(B, 1, 1, 1)
        has_peer = (avail.sum(dim=-1) >= 1.5).view(B, 1, 1, 1)
        diag_mask = torch.eye(N, dtype=torch.bool, device=even_ctx.device).view(1, 1, N, N)
        logits_m = logits.masked_fill((key_dead & any_av) | (diag_mask & has_peer), big_neg)
        attn = torch.softmax(logits_m, dim=-1)

        pair_av = avail.view(B, 1, N, 1) * avail.view(B, 1, 1, N)
        non_self = (~(diag_mask & has_peer)).to(even_ctx.dtype)
        attn = attn * pair_av * non_self

        gu = self.edge_u(he).transpose(1, 2).unsqueeze(-1)
        gv = self.edge_v(he).transpose(1, 2).unsqueeze(-2)
        w_pair = attn * (2.0 * torch.sigmoid(gu + gv)) * pair_av
        w_sum = w_pair.sum(dim=-1, keepdim=True)

        dp = (w_sum * vp - torch.matmul(w_pair, vp)).permute(0, 2, 1, 3).reshape(B, N, self.d_stream)
        dn = (w_sum * vn - torch.matmul(w_pair, vn)).permute(0, 2, 1, 3).reshape(B, N, self.d_stream)
        return self.out_proj(dp) * af, self.out_proj(dn) * af


class IsolatedFactorStreamTowerV18(nn.Module):
    """Self-contained isolated odd factor tower: `enc -> Stream-RMS-Lock -> PairDiff -> FiLM -> isolated alpha`.

    Momentum gradients CANNOT overwrite Basis/Carry, Non-Basis, or Crowd weights because every stream owns
    strictly separate odd parameters all the way to its calibrated cross-sectional alpha score `a_k [B, N]`.
    """

    def __init__(
        self,
        in_dim: int,
        d_stream: int = 16,
        d_even: int = 40,
        *,
        n_heads: int = 2,
        d_qk: int = 4,
        stream_attn_init: float = 0.16,
        stream_target_rms: float = 0.35,
        alpha_target_rms: float = 0.25,
        odd_skip_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_stream = int(d_stream)
        self.stream_target_rms = float(stream_target_rms)
        self.alpha_target_rms = float(alpha_target_rms)
        self.odd_skip_scale = float(odd_skip_scale)
        self.alpha_attn_max = 0.75

        self.enc = nn.Linear(self.in_dim, self.d_stream, bias=False)
        self.pair_attn = IsolatedPairDiffAttnV18(
            d_stream=self.d_stream, d_even=d_even, n_heads=n_heads, d_qk=d_qk
        )
        self.alpha_attn_raw = nn.Parameter(
            torch.tensor(_inv_sigmoid(stream_attn_init / self.alpha_attn_max), dtype=torch.float32)
        )
        self.film_mid = nn.Linear(d_even, self.d_stream)
        self.odd_mid = nn.Linear(self.d_stream, self.d_stream, bias=False)
        self.mu_head = nn.Linear(self.d_stream, 1, bias=False)
        self.mu_skip = nn.Linear(self.d_stream, 1, bias=False)

        _ortho_init(self.enc, gain=0.8)
        _ortho_init(self.film_mid, gain=0.8)
        _ortho_init(self.odd_mid, gain=0.8)
        _ortho_init(self.mu_head, gain=0.50)
        _ortho_init(self.mu_skip, gain=0.25)

    @staticmethod
    def _sym_rms_lock_3d(
        hp: torch.Tensor,
        hn: torch.Tensor,
        mask_bn: torch.Tensor,
        *,
        target_rms: float,
        min_rms: float = 0.015,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m3 = mask_bn.unsqueeze(-1)
        denom = (mask_bn.sum(dim=1, keepdim=True).clamp(min=1.0) * float(hp.shape[-1])).unsqueeze(-1)
        e_sym = 0.5 * ((hp * hp * m3).sum(dim=(1, 2), keepdim=True) + (hn * hn * m3).sum(dim=(1, 2), keepdim=True)) / denom
        scale = float(target_rms) / torch.sqrt(e_sym + 1e-12).clamp(min=float(min_rms))
        return (hp * scale) * m3, (hn * scale) * m3

    @staticmethod
    def _sym_zc_rms_lock_2d(
        ap: torch.Tensor,
        an: torch.Tensor,
        mask_bn: torch.Tensor,
        *,
        target_rms: float,
        min_rms: float = 0.04,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_av = mask_bn.sum(dim=-1, keepdim=True).clamp(min=1.0)
        ap_c = (ap - (ap * mask_bn).sum(dim=-1, keepdim=True) / n_av) * mask_bn
        an_c = (an - (an * mask_bn).sum(dim=-1, keepdim=True) / n_av) * mask_bn
        e_sym = 0.5 * ((ap_c * ap_c).sum(dim=-1, keepdim=True) + (an_c * an_c).sum(dim=-1, keepdim=True)) / n_av
        scale = float(target_rms) / torch.sqrt(e_sym + 1e-12).clamp(min=float(min_rms))
        return (ap_c * scale) * mask_bn, (an_c * scale) * mask_bn

    def forward_pair(
        self,
        x_pos: torch.Tensor,
        x_neg: torch.Tensor,
        even_ctx: torch.Tensor,
        avail: torch.Tensor,
        *,
        temp_odd_pos: torch.Tensor | None = None,
        temp_odd_neg: torch.Tensor | None = None,
        alpha_temp: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return calibrated isolated stream alpha `(a_pos, a_neg)` `[B, N]` and latent `(h_pos, h_neg)` `[B, N, d_s]`."""
        m3 = avail.unsqueeze(-1)
        hp = torch.tanh(self.enc(x_pos * m3)) * m3
        hn = torch.tanh(self.enc(x_neg * m3)) * m3
        hp, hn = self._sym_rms_lock_3d(hp, hn, avail, target_rms=self.stream_target_rms, min_rms=0.015)

        if temp_odd_pos is not None and temp_odd_neg is not None:
            hp = (hp + alpha_temp * temp_odd_pos) * m3
            hn = (hn + alpha_temp * temp_odd_neg) * m3

        dp, dn = self.pair_attn.forward_pair(hp, hn, even_ctx, avail)
        a_attn = self.alpha_attn_max * torch.sigmoid(self.alpha_attn_raw)
        zp, zn = self._sym_rms_lock_3d(
            (hp + a_attn * dp) * m3,
            (hn + a_attn * dn) * m3,
            avail,
            target_rms=self.stream_target_rms,
            min_rms=0.04,
        )

        gamma = 2.0 * torch.sigmoid(self.film_mid(even_ctx)) * m3
        mp = torch.tanh(self.odd_mid(zp)) * gamma * m3
        mn = torch.tanh(self.odd_mid(zn)) * gamma * m3

        rp = self.mu_head(mp).squeeze(-1) + self.odd_skip_scale * self.mu_skip(zp).squeeze(-1)
        rn = self.mu_head(mn).squeeze(-1) + self.odd_skip_scale * self.mu_skip(zn).squeeze(-1)
        ap, an = self._sym_zc_rms_lock_2d(rp * avail, rn * avail, avail, target_rms=self.alpha_target_rms, min_rms=0.04)
        return ap, an, hp, hn


# ==============================================================================
# 3. Capped Availability Simplex Router (Mathematically Prevents Mom Domination!)
# ==============================================================================
class CappedAvailabilitySimplexRouterV18(nn.Module):
    """Differentiable capped availability simplex over K=4 factor streams (`mom`, `carry`, `nonbasis`, `crowd`).

    Guarantees on every coin with >= 2 live streams:
      - `sum_k w_k == 1.0` (exact convex budget)
      - `w_k == 0.0` whenever `avail_k == 0`
      - `w_k <= max(cap_k, 1 / n_avail)` (e.g., `w_mom <= 0.45` strictly enforced!)
      - `w_k >= min_floor_eff` for every available stream when feasible (prevents Basis/NonBasis starvation!)
      - Exact 4-step differentiable water-filling (exact for K=4!).
    """

    def __init__(
        self,
        reg_in: int,
        d_even: int,
        *,
        n_streams: int = 4,
        caps: tuple[float, ...] = (0.45, 0.65, 0.65, 0.50),
        min_floor: float = 0.05,
        tau_gate: float = 0.55,
    ) -> None:
        super().__init__()
        self.n_streams = int(n_streams)
        self.min_floor = float(min_floor)
        self.tau_gate = float(tau_gate)
        self.register_buffer('caps', torch.tensor(caps, dtype=torch.float32).view(1, 1, self.n_streams), persistent=False)

        n_pairs = (self.n_streams * (self.n_streams - 1)) // 2  # 6 pairwise inter-stream cosines
        self.router_sig_dim = n_pairs + 2 * self.n_streams      # + 8 per-stream temporal align/impulse energies
        self.d_coll = 12
        self.coll_glob_proj = nn.Sequential(nn.Linear(self.router_sig_dim, self.d_coll), nn.LayerNorm(self.d_coll), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(self.router_sig_dim, d_even), nn.LayerNorm(d_even), nn.Tanh())

        self.film_global = nn.Sequential(
            nn.Linear(reg_in + self.d_coll, max(20, d_even // 2)),
            nn.GELU(),
            nn.Linear(max(20, d_even // 2), self.n_streams),
        )
        self.film_coin = nn.Linear(d_even, self.n_streams, bias=False)
        self.carry_brake = nn.Linear(d_even, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=0.9)
        with torch.no_grad():
            self.carry_brake.bias.fill_(-1.0)

    def project_capped_simplex(
        self,
        w_raw: torch.Tensor,
        avail_k: torch.Tensor,
        alive: torch.Tensor,
    ) -> torch.Tensor:
        """Exact 4-iteration differentiable projection onto bounded availability simplex `[B, N, K]`."""
        af = alive.unsqueeze(-1)
        av = (avail_k > 0.5).to(w_raw.dtype) * af
        n_av = av.sum(dim=-1, keepdim=True)  # [B, N, 1]
        has_av = (n_av > 0.5).to(w_raw.dtype)

        # Feasibility-safe per-stream upper cap: guarantees sum(c_eff) >= 1.0 whenever n_av >= 1!
        # Also handle the subtle case where 2 streams have caps summing < 1 (e.g., mom=0.45 + crowd=0.50 = 0.95)
        c_base = torch.maximum(self.caps, 1.0 / n_av.clamp(min=1.0)) * av
        c_sum = c_base.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        # Scale up gently ONLY if sum of caps across active streams < 1.0 (zero effect when sum >= 1.0!)
        c_eff = torch.where(c_sum < 1.0, c_base / c_sum, c_base).clamp(max=1.0) * av

        # Feasibility-safe lower floor: f_eff <= min(min_floor, 0.5 / n_av, c_eff)
        f_base = torch.minimum(
            torch.full_like(c_eff, self.min_floor),
            torch.minimum(0.5 / n_av.clamp(min=1.0), c_eff),
        ) * av

        # Shift into residual budget [0, c_eff - f_eff] with exact sum = 1 - sum(f_eff)
        f_sum = f_base.sum(dim=-1, keepdim=True)
        rem_budget = (1.0 - f_sum).clamp(min=0.0) * has_av
        cap_rem = (c_eff - f_base).clamp(min=0.0) * av

        # Normalize raw proposal into remaining budget
        w_prop = w_raw * av
        w_prop = w_prop / w_prop.sum(dim=-1, keepdim=True).clamp(min=1e-8) * rem_budget

        # 4 exact differentiable water-filling steps (exact convergence for K=4!)
        w_rem = w_prop
        for _ in range(self.n_streams):
            excess = torch.relu(w_rem - cap_rem).sum(dim=-1, keepdim=True)
            w_rem = torch.minimum(w_rem, cap_rem)
            room = torch.relu(cap_rem - w_rem) * av
            room_sum = room.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            w_rem = w_rem + excess * (room / room_sum)

        return (f_base + w_rem) * av * has_av

    def forward(
        self,
        reg_norm: torch.Tensor,
        even_ctx: torch.Tensor,
        coll_coin: torch.Tensor,
        avail_k: torch.Tensor,
        alive: torch.Tensor,
        *,
        temp_energy_coin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(w_capped [B, N, 4], ce_coin [B, N, d_even])`."""
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if temp_energy_coin is None:
            temp_energy_coin = torch.zeros(
                (coll_coin.shape[0], coll_coin.shape[1], 2 * self.n_streams),
                dtype=coll_coin.dtype,
                device=coll_coin.device,
            )
        router_sig = torch.cat([coll_coin * 5.0, temp_energy_coin * 2.0], dim=-1) * af
        sig_glob = router_sig.sum(dim=1) / n_alive
        ce_glob = self.coll_glob_proj(sig_glob)
        ce_coin = self.coll_coin_proj(router_sig) * af

        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))
        l_coin = self.film_coin(even_ctx)
        c_pen = F.softplus(self.carry_brake(even_ctx), beta=2.0) * 1.1
        logits = (l_glob.unsqueeze(1) + l_coin) / self.tau_gate
        # Apply smooth softplus carry brake exclusively to Stream 1 (carry_basis)
        pen_vec = torch.cat(
            [torch.zeros_like(c_pen), c_pen, torch.zeros_like(c_pen), torch.zeros_like(c_pen)], dim=-1
        )
        logits = logits - pen_vec

        any_av = (avail_k.sum(dim=-1, keepdim=True) > 0.5)
        big_neg = torch.finfo(even_ctx.dtype).min / 4.0
        masked_logits = logits.masked_fill((avail_k < 0.5) & any_av, big_neg)
        w_soft = torch.softmax(masked_logits, dim=-1) * avail_k * af
        w_capped = self.project_capped_simplex(w_soft, avail_k, alive)
        return w_capped, ce_coin


# ==============================================================================
# 4. Block-Isolated Per-Stream OI-Safe Causal Multi-Scale Temporal EMA Encoder
# ==============================================================================
class BlockIsolatedCausalTemporalEncoderV18(nn.Module):
    """4 strictly block-isolated per-stream causal 3-scale EMA encoders (ZERO cross-stream temporal leak!).

    Guarantees:
      - Each stream k in {mom, carry, nonbasis, crowd} owns strictly disjoint temporal odd parameters
        (`stream_odd_in[k]`, `ema_logits_odd[k]`, `odd_basis_mix[k]`, `stream_odd_out[k]`).
      - Corrupting Momentum (`idx_mom`) with `±1e5` across ALL `L` bars produces bit-exact `0.00e+00`
        change in Carry, Non-Basis, and Crowd temporal outputs AND pre-orth isolated alphas!
      - Stream 3 (`crowd_oi`) uses per-bar `oi_seq_eff` mask + rank-safe standardization -> `0.00e+00`
        missing-OI leakage across time.
      - Pure sign-even `he_t` (depends ONLY on `seq_even`) feeds `even_base`, while per-stream sign-even
        trajectory alignment/impulse energies (`temp_energy [B, N, 8]`) feed ONLY into the Capped Router!
    """

    def __init__(
        self,
        stream_dims: tuple[int, int, int, int],
        even_dim: int,
        d_temp: int = 12,
        d_even: int = 40,
        d_stream: int = 16,
    ) -> None:
        super().__init__()
        self.d_ts = max(6, int(d_temp) // 2)
        self.d_even_t = max(8, (int(d_temp) * 3) // 4)
        self.d_stream = int(d_stream)

        # 4 completely independent per-stream odd temporal filters
        self.stream_odd_in = nn.ModuleList([nn.Linear(max(int(dk), 1), self.d_ts, bias=False) for dk in stream_dims])
        self.stream_odd_out = nn.ModuleList([nn.Linear(self.d_ts, self.d_stream, bias=False) for _ in range(4)])
        # Stream-specific initial EMA horizons (Mom faster, Basis/Carry slower, NonBasis balanced, Crowd fast-burst)
        init_dec = torch.tensor(
            [
                [0.60, 0.82, 0.92],  # mom
                [0.72, 0.88, 0.95],  # carry_basis (slower carry persistence!)
                [0.65, 0.85, 0.94],  # non_basis
                [0.58, 0.80, 0.91],  # crowd_oi (fast squeeze bursts!)
            ],
            dtype=torch.float32,
        )
        self.ema_logits_odd = nn.Parameter(
            torch.log(init_dec / (1.0 - init_dec)).unsqueeze(-1).expand(4, 3, self.d_ts).clone()
        )
        self.odd_basis_mix = nn.Parameter(torch.full((4, 3, self.d_ts), 0.40))

        # Pure sign-even temporal branch (ZERO odd mixing into even_base -> exact cross-stream isolation!)
        self.even_in = nn.Linear(even_dim, self.d_even_t)
        init_ed = torch.tensor([0.72, 0.91], dtype=torch.float32)
        self.ema_logits_even = nn.Parameter(torch.log(init_ed / (1.0 - init_ed)).view(2, 1).expand(2, self.d_even_t).clone())
        self.even_vel_mix = nn.Parameter(torch.full((2, self.d_even_t), 0.50))
        self.even_out = nn.Linear(self.d_even_t, d_even)

        for proj in self.stream_odd_in:
            _ortho_init(proj, gain=0.8)
        for proj in self.stream_odd_out:
            _ortho_init(proj, gain=0.6)
        _ortho_init(self.even_in, gain=0.8)
        _ortho_init(self.even_out, gain=0.6)

    @staticmethod
    def _causal_masked_ema_last_multi(
        u: torch.Tensor,
        alive_seq: torch.Tensor,
        decays: torch.Tensor,
    ) -> torch.Tensor:
        """Exact closed-form vectorized masked causal EMA at endpoint `L-1`: `[M, B, N, D]`."""
        B, L, N, D = u.shape
        M = decays.shape[0]
        al = alive_seq.unsqueeze(-1)
        u_m = u * al
        lags = torch.arange(L - 1, -1, -1, dtype=u.dtype, device=u.device)
        log_d = torch.log(decays.clamp(min=1e-5, max=1.0 - 1e-5))
        pow_d = torch.exp(lags.view(1, L, 1) * log_d.unsqueeze(1))
        one_m_d = (1.0 - decays).view(M, 1, 1, D)
        num = torch.einsum('blnd,mld->mbnd', u_m, pow_d) * one_m_d
        den = torch.einsum('bln,mld->mbnd', alive_seq, pow_d) * one_m_d
        return (num / den.clamp(min=1e-6)) * alive_seq[:, -1].view(1, B, N, 1)

    def forward_stream_from_projected(
        self,
        k: int,
        up: torch.Tensor,
        un: torch.Tensor,
        avail_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute stream-`k` causal odd trajectory directly from pre-projected `[B, L, N, d_ts]` tensors."""
        al_last = avail_seq[:, -1].unsqueeze(-1)
        dec = 0.50 + 0.47 * torch.sigmoid(self.ema_logits_odd[k])  # [3, d_ts]
        ep = self._causal_masked_ema_last_multi(up, avail_seq, dec)
        en = self._causal_masked_ema_last_multi(un, avail_seq, dec)

        vp = torch.stack([up[:, -1] - ep[0], ep[0] - ep[1], (up[:, -1] - ep[0]) - (ep[0] - ep[2])], dim=0)
        vn = torch.stack([un[:, -1] - en[0], en[0] - en[1], (un[:, -1] - en[0]) - (en[0] - en[2])], dim=0)
        w_ob = self.odd_basis_mix[k].view(3, 1, 1, self.d_ts)
        z_tp = torch.tanh((vp * w_ob).sum(dim=0)) * al_last
        z_tn = torch.tanh((vn * w_ob).sum(dim=0)) * al_last
        tp_k = self.stream_odd_out[k](z_tp) * al_last
        tn_k = self.stream_odd_out[k](z_tn) * al_last

        align_k = 0.5 * (torch.tanh(up[:, -1] * ep[2]) + torch.tanh(un[:, -1] * en[2])).mean(dim=-1, keepdim=True) * al_last
        imp_k = (torch.sqrt(0.5 * (vp[0] * vp[0] + vn[0] * vn[0]) + 1e-8) - 1e-4).mean(dim=-1, keepdim=True) * al_last
        energy_k = torch.cat([align_k, imp_k], dim=-1)  # [B, N, 2]
        return tp_k, tn_k, energy_k

    def forward_stream_odd(
        self,
        k: int,
        x_seq_pos: torch.Tensor,
        x_seq_neg: torch.Tensor,
        avail_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly isolated causal odd trajectory for stream `k` -> `(tp_k, tn_k, energy_k [B, N, 2])`."""
        al4 = avail_seq.unsqueeze(-1)
        up = self.stream_odd_in[k](x_seq_pos * al4) * al4
        un = self.stream_odd_in[k](x_seq_neg * al4) * al4
        return self.forward_stream_from_projected(k, up, un, avail_seq)

    def forward_even_from_projected(self, eu: torch.Tensor, alive_seq: torch.Tensor) -> torch.Tensor:
        """Compute sign-even regime velocity directly from pre-projected `[B, L, N, d_even_t]` tensor."""
        al_last = alive_seq[:, -1].unsqueeze(-1)
        d_ev = 0.50 + 0.47 * torch.sigmoid(self.ema_logits_even)
        ee = self._causal_masked_ema_last_multi(eu, alive_seq, d_ev)
        ev_vel = (
            torch.stack([eu[:, -1] - ee[0], ee[0] - ee[1]], dim=0) * self.even_vel_mix.view(2, 1, 1, self.d_even_t)
        ).sum(dim=0)
        return torch.tanh(self.even_out(ev_vel)) * al_last

    def forward_even_only(self, seq_even: torch.Tensor, alive_seq: torch.Tensor) -> torch.Tensor:
        """Strictly causal sign-even market regime velocity (ZERO odd cross-stream leakage!)."""
        al4 = alive_seq.unsqueeze(-1)
        eu = self.even_in(seq_even * al4) * al4
        return self.forward_even_from_projected(eu, alive_seq)


# Backward-compatible alias
OISafeCausalTemporalEncoderV18 = BlockIsolatedCausalTemporalEncoderV18


class RollingTemporalBufferV18:
    """Zero-copy double-length (`2 * max_len`) streaming ring buffer for all 4 isolated V18 temporal streams + OI mask."""

    def __init__(
        self,
        batch_size: int,
        max_len: int,
        n_coins: int,
        d_ts: int,
        d_even_t: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = 'cpu',
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_len = int(max_len)
        self.n_coins = int(n_coins)
        self.d_ts = int(d_ts)
        self.d_even_t = int(d_even_t)
        self.dtype = dtype
        self.device = torch.device(device)
        cap = 2 * self.max_len
        self.up = torch.zeros((batch_size, cap, 4, n_coins, d_ts), dtype=dtype, device=self.device)
        self.un = torch.zeros((batch_size, cap, 4, n_coins, d_ts), dtype=dtype, device=self.device)
        self.eu = torch.zeros((batch_size, cap, n_coins, d_even_t), dtype=dtype, device=self.device)
        self.al = torch.zeros((batch_size, cap, n_coins), dtype=dtype, device=self.device)
        self.oi = torch.zeros((batch_size, cap, n_coins), dtype=dtype, device=self.device)
        self.ptr = 0
        self.count = 0

    def push(
        self,
        up_t: torch.Tensor,
        un_t: torch.Tensor,
        eu_t: torch.Tensor,
        al_t: torch.Tensor,
        oi_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Push one newly projected bar and return zero-copy contiguous `[B, cur_L, ...]` views."""
        p = self.ptr
        p2 = p + self.max_len
        self.up[:, p] = up_t
        self.up[:, p2] = up_t
        self.un[:, p] = un_t
        self.un[:, p2] = un_t
        self.eu[:, p] = eu_t
        self.eu[:, p2] = eu_t
        self.al[:, p] = al_t
        self.al[:, p2] = al_t
        self.oi[:, p] = oi_t
        self.oi[:, p2] = oi_t

        self.ptr = (p + 1) % self.max_len
        if self.count < self.max_len:
            self.count += 1
            c = self.count
            return self.up[:, :c], self.un[:, :c], self.eu[:, :c], self.al[:, :c], self.oi[:, :c]

        st = p + 1
        en = st + self.max_len
        return self.up[:, st:en], self.un[:, st:en], self.eu[:, st:en], self.al[:, st:en], self.oi[:, st:en]


# ==============================================================================
# 5. Smooth Quartic Deadzone Turnover-Aware Inertial Head
# ==============================================================================
class TurnoverAwareInertialHeadV18(nn.Module):
    """Differentiable HOLD vs TRADE inertial head with C-infinity smooth quartic deadzone (0.00e+00 parity)."""

    def __init__(
        self,
        even_ctx_dim: int,
        *,
        g_min: float = 0.05,
        g_max: float = 0.55,
        dz_min: float = 0.025,
        dz_max: float = 0.30,
        hidden_dim: int = 20,
    ) -> None:
        super().__init__()
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.dz_min = float(dz_min)
        self.dz_max = float(dz_max)

        self.gate_net = nn.Sequential(
            nn.Linear(int(even_ctx_dim) + 4, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 2),
        )
        _ortho_init(self.gate_net[0], gain=0.8)
        _ortho_init(self.gate_net[2], gain=0.5)
        with torch.no_grad():
            self.gate_net[2].bias[0] = -0.50
            self.gate_net[2].bias[1] = -1.35

        self.last_hold_frac: float = 0.0

    def _compute_blend(
        self,
        w_target_n: torch.Tensor,
        w_prev_n: torch.Tensor,
        even_ctx: torch.Tensor,
        alive: torch.Tensor,
        *,
        is_sq_cover: torch.Tensor | None = None,
        a_cov: float = 0.68,
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1).to(w_target_n.dtype)
        wr, wp = w_target_n * alive, w_prev_n * alive
        delta = (wr - wp) * alive
        eps = 1e-8
        wr_abs = torch.sqrt(wr * wr + eps) - math.sqrt(eps)
        wp_abs = torch.sqrt(wp * wp + eps) - math.sqrt(eps)
        dl_abs = torch.sqrt(delta * delta + eps) - math.sqrt(eps)
        align = torch.tanh(wr * wp)
        trade_even = torch.stack([wr_abs, wp_abs, dl_abs, align], dim=-1) * af

        raw = self.gate_net(torch.cat([even_ctx * af, trade_even], dim=-1))
        g_even = self.g_min + (self.g_max - self.g_min) * torch.sigmoid(raw[..., 0])
        dz_even = self.dz_min + (self.dz_max - self.dz_min) * torch.sigmoid(raw[..., 1])

        d4 = (delta * delta).pow(2)
        dz4 = (dz_even * dz_even).pow(2)
        s_dz = d4 / (d4 + dz4 + 1e-12)
        has_prev = ((wp * wp).sum(dim=-1, keepdim=True) > 1e-10).to(w_target_n.dtype)
        g_eff = torch.where(has_prev > 0.5, g_even * s_dz, torch.ones_like(g_even))
        if is_sq_cover is not None:
            g_eff = torch.where(is_sq_cover, torch.maximum(g_eff, torch.full_like(g_eff, float(a_cov))), g_eff)
        g_eff = g_eff * alive
        with torch.no_grad():
            al_b = alive > 0.5
            if al_b.any():
                self.last_hold_frac = float((g_eff[al_b] < 0.15).float().mean().item())
        return g_eff

    def forward(self, w_raw: torch.Tensor, w_prev_n: torch.Tensor, even_ctx: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        g_eff = self._compute_blend(w_raw, w_prev_n, even_ctx, alive)
        w_pre = ((1.0 - g_eff) * w_prev_n + g_eff * w_raw) * alive
        return (w_pre - (w_pre.sum(dim=-1, keepdim=True) / n_alive)) * alive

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
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        w_scale = max(float(max_coin), 1e-4) * (16.0 / n_alive)
        g_eff = self._compute_blend(
            (w_target / w_scale) * alive, (w_prev / w_scale) * alive, even_ctx, alive, is_sq_cover=is_sq_cover, a_cov=a_cov
        )
        return ((1.0 - g_eff) * w_prev + g_eff * w_target) * alive


# ==============================================================================
# 6. V18 Factor-Stream-Isolated Equivariant Actor
# ==============================================================================
class FactorIsolatedV18Actor(nn.Module):
    """V18 Factor-Stream-Isolated Equivariant Actor (Zero Momentum Domination + Zero OI Rank Poisoning!)."""

    def __init__(self, cfg: V18ArchConfig | None = None, layout: V18StreamLayout | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V18ArchConfig()
        c = self.cfg
        self.layout = (
            layout
            if layout is not None
            else build_v18_stream_layout(
                odd_dim=c.odd_dim,
                even_dim=c.even_dim,
                price_mode=c.price_mode,
                carry_mode=c.carry_mode,
                include_basis_breakout_in_nonbasis=c.include_basis_breakout_in_nonbasis,
            )
        )
        self.layout.validate_disjoint()
        self.odd_dim = self.layout.odd_dim
        self.even_dim = self.layout.even_dim
        self.d_stream = int(c.d_stream)
        self.d_even = int(c.d_even)
        self.hard_mask_mom = bool(c.hard_mask_mom)
        self.hard_mask_carry = bool(c.hard_mask_carry)
        self.hard_mask_nonbasis = bool(c.hard_mask_nonbasis)
        self.hard_mask_crowd = bool(c.hard_mask_crowd)
        self.use_gram_schmidt_orth = bool(c.use_gram_schmidt_orth)
        self.use_temporal = bool(c.use_temporal)
        self.use_inertial_head = bool(c.use_inertial_head)
        self.inertial_mode = str(c.inertial_mode) if self.use_inertial_head else 'none'
        self.raw_score_scale = float(c.raw_score_scale)
        self.port_w_prev_idx = self.layout.port_w_prev_idx

        # Index buffers
        self.register_buffer('idx_mom', torch.tensor(self.layout.idx_mom, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(self.layout.idx_carry, dtype=torch.long), persistent=False)
        self.register_buffer('idx_nonbasis', torch.tensor(self.layout.idx_nonbasis, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(self.layout.idx_crowd, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(self.layout.idx_xs_even, dtype=torch.long), persistent=False)

        # Exogenous channel masks (exclude portfolio channels + hard-masked streams)
        odd_exog_non_crowd = torch.zeros(self.odd_dim, dtype=torch.float32)
        if not self.hard_mask_mom:
            for ch in self.layout.idx_mom:
                odd_exog_non_crowd[ch] = 1.0
        if not self.hard_mask_carry:
            for ch in self.layout.idx_carry:
                odd_exog_non_crowd[ch] = 1.0
        if not self.hard_mask_nonbasis:
            for ch in self.layout.idx_nonbasis:
                odd_exog_non_crowd[ch] = 1.0
        self.register_buffer('odd_exog_non_crowd_mask', odd_exog_non_crowd.view(1, 1, -1), persistent=False)

        odd_crowd_m = torch.zeros(self.odd_dim, dtype=torch.float32)
        if not self.hard_mask_crowd:
            for ch in self.layout.idx_crowd:
                odd_crowd_m[ch] = 1.0
        self.register_buffer('odd_crowd_mask', odd_crowd_m.view(1, 1, -1), persistent=False)

        odd_carry_m = torch.zeros(self.odd_dim, dtype=torch.float32)
        for ch in self.layout.idx_carry:
            odd_carry_m[ch] = 1.0
        self.register_buffer('odd_carry_mask', odd_carry_m.view(1, 1, -1), persistent=False)

        even_mask = torch.ones(self.even_dim, dtype=torch.float32)
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in self.layout.idx_even_carry:
                even_mask[ch] = 0.0
        if self.hard_mask_crowd:
            for ch in self.layout.idx_even_oi:
                if ch != self.layout.lsr_avail_even_idx:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        temp_even_mask = even_mask.clone()
        for ch in range(self.layout.port_even_start, self.layout.port_even_end):
            temp_even_mask[ch] = 0.0
        self.register_buffer('temp_even_mask', temp_even_mask.view(1, 1, -1), persistent=False)

        # Component 1: Dynamic Missing-OI Availability Gate (Zero Rank Poisoning!)
        self.oi_gate = DynamicMissingOIGateV18(
            even_dim=self.even_dim,
            idx_even_oi=self.layout.idx_even_oi,
            lsr_avail_even_idx=self.layout.lsr_avail_even_idx,
            min_valid_coins=2,
        )

        # Shared sign-even regime & coin context trunk
        self.even_enc = nn.Sequential(
            nn.Linear(self.even_dim, self.d_even),
            nn.LayerNorm(self.d_even),
            nn.GELU(),
            nn.Linear(self.d_even, self.d_even),
            nn.LayerNorm(self.d_even),
            nn.GELU(),
        )
        self.even_ctx_ln = nn.LayerNorm(self.d_even)
        reg_in = self.even_dim + len(self.layout.idx_xs_even)
        self.reg_ln = nn.LayerNorm(reg_in)

        # Component 2: 4 Completely Isolated Factor Stream Towers (mom, carry, nonbasis, crowd)
        stream_dims = (len(self.layout.idx_mom), len(self.layout.idx_carry), len(self.layout.idx_nonbasis), len(self.layout.idx_crowd))
        self.stream_towers = nn.ModuleList([
            IsolatedFactorStreamTowerV18(
                in_dim=max(dim_k, 1),
                d_stream=self.d_stream,
                d_even=self.d_even,
                n_heads=int(c.n_stream_heads),
                d_qk=int(c.d_qk_stream),
                stream_attn_init=float(c.stream_attn_init),
                stream_target_rms=float(c.stream_target_rms),
                alpha_target_rms=float(c.alpha_target_rms),
                odd_skip_scale=float(c.odd_skip_scale),
            )
            for dim_k in stream_dims
        ])

        # Learnable Gram-Schmidt orthogonalization strengths for [carry, nonbasis, crowd] vs Momentum
        if self.use_gram_schmidt_orth:
            self.orth_logits = nn.Parameter(torch.full((3,), _inv_sigmoid(c.orth_init), dtype=torch.float32))
        else:
            self.register_parameter('orth_logits', None)

        # Component 3: Differentiable Capped Availability Simplex Router (prevents Momentum domination!)
        self.router = CappedAvailabilitySimplexRouterV18(
            reg_in=reg_in,
            d_even=self.d_even,
            n_streams=4,
            caps=(float(c.cap_mom), float(c.cap_carry), float(c.cap_nonbasis), float(c.cap_crowd)),
            min_floor=float(c.min_stream_floor),
            tau_gate=float(c.tau_gate),
        )

        # Optional Block-Isolated OI-Safe Causal Temporal Encoder + LayerScale gates
        self.temporal_enc: BlockIsolatedCausalTemporalEncoderV18 | None = (
            BlockIsolatedCausalTemporalEncoderV18(
                stream_dims=stream_dims, even_dim=self.even_dim, d_temp=int(c.d_temp), d_even=self.d_even, d_stream=self.d_stream
            )
            if self.use_temporal
            else None
        )
        if self.temporal_enc is not None:
            init_t = _inv_sigmoid(float(c.temp_scale_init) / 0.75)
            self.alpha_temp_odd_raw: nn.Parameter | None = nn.Parameter(torch.tensor(init_t, dtype=torch.float32))
            self.alpha_temp_even_raw: nn.Parameter | None = nn.Parameter(torch.tensor(init_t, dtype=torch.float32))
        else:
            self.register_parameter('alpha_temp_odd_raw', None)
            self.register_parameter('alpha_temp_even_raw', None)

        # Sign-even coin conviction gain + optional inertial head
        self.gain_head = nn.Linear(self.d_even, 1)
        self.inertial_head: TurnoverAwareInertialHeadV18 | None = (
            TurnoverAwareInertialHeadV18(
                even_ctx_dim=self.d_even,
                g_min=float(c.inertia_g_min),
                g_max=float(c.inertia_g_max),
                dz_min=float(c.deadzone_min),
                dz_max=float(c.deadzone_max),
                hidden_dim=max(16, self.d_even // 2),
            )
            if self.use_inertial_head
            else None
        )

        # Init shared trunk & gain head
        for m in self.even_enc.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.gain_head, gain=0.8)
        with torch.no_grad():
            self.gain_head.bias.zero_()

        # Telemetry
        self.last_simplex_w: torch.Tensor | None = None
        self.last_avail_mask: torch.Tensor | None = None
        self.last_gates: torch.Tensor | None = None
        self.last_even_ctx: torch.Tensor | None = None
        self.last_oi_eff_mask: torch.Tensor | None = None
        self.last_pre_orth_stream_alphas: torch.Tensor | None = None
        self.last_stream_alphas: torch.Tensor | None = None
        self.last_stream_alphas_live: torch.Tensor | None = None

    def param_groups_v18(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """3-group AdamW parameter split `(odd_p, even_p, sub_p)` with 100% coverage & zero overlap."""
        odd_p: list[nn.Parameter] = []
        sub_p: list[nn.Parameter] = []
        for tw in self.stream_towers:
            for m in (tw.enc, tw.odd_mid, tw.mu_head, tw.mu_skip):
                odd_p.extend(m.parameters())
            sub_p.extend(tw.pair_attn.parameters())
            sub_p.append(tw.alpha_attn_raw)
        sub_p.extend(self.gain_head.parameters())
        sub_p.extend(self.router.carry_brake.parameters())
        sub_p.extend(self.router.coll_glob_proj.parameters())
        sub_p.extend(self.router.coll_coin_proj.parameters())
        if self.orth_logits is not None:
            sub_p.append(self.orth_logits)
        if self.temporal_enc is not None:
            sub_p.extend(self.temporal_enc.parameters())
        for p_ls in (self.alpha_temp_odd_raw, self.alpha_temp_even_raw):
            if p_ls is not None:
                sub_p.append(p_ls)
        used = {id(p) for p in odd_p} | {id(p) for p in sub_p}
        even_p = [p for p in self.parameters() if id(p) not in used]
        return odd_p, even_p, sub_p

    param_groups_v15 = param_groups_v18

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
        assert self.inertial_head is not None
        ctx = even_ctx if even_ctx is not None else self.last_even_ctx
        if ctx is None:
            raise RuntimeError('last_even_ctx is None: call actor(...) first!')
        return self.inertial_head.forward_weight_space(
            w_target, w_prev, ctx, alive, max_coin=max_coin, is_sq_cover=is_sq_cover, a_cov=a_cov
        )

    @staticmethod
    def _sym_cos_vec(ap: torch.Tensor, bp: torch.Tensor, an: torch.Tensor, bn: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        np_ = torch.sqrt((ap * ap).sum(dim=-1) + 1e-12) * torch.sqrt((bp * bp).sum(dim=-1) + 1e-12)
        nn_ = torch.sqrt((an * an).sum(dim=-1) + 1e-12) * torch.sqrt((bn * bn).sum(dim=-1) + 1e-12)
        return (0.5 * ((ap * bp).sum(dim=-1) / np_ + (an * bn).sum(dim=-1) / nn_) * mask).detach()

    def _gram_schmidt_orth_pair(
        self,
        ak_p: torch.Tensor,
        ak_n: torch.Tensor,
        a0_p: torch.Tensor,
        a0_n: torch.Tensor,
        avail_k: torch.Tensor,
        avail_0: torch.Tensor,
        lam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact `0.00e+00` FP32 sign-odd cross-sectional Gram-Schmidt orthogonalization against Momentum."""
        sh = avail_k * avail_0
        dot_sym = 0.5 * ((ak_p * a0_p * sh).sum(dim=-1, keepdim=True) + (ak_n * a0_n * sh).sum(dim=-1, keepdim=True))
        n0_sym = 0.5 * ((a0_p * a0_p * sh).sum(dim=-1, keepdim=True) + (a0_n * a0_n * sh).sum(dim=-1, keepdim=True))
        beta = (dot_sym / (n0_sym + 1e-6)).clamp(min=-1.5, max=1.5)
        op = (ak_p - lam * beta * a0_p) * avail_k
        on = (ak_n - lam * beta * a0_n) * avail_k
        return IsolatedFactorStreamTowerV18._sym_zc_rms_lock_2d(
            op, on, avail_k, target_rms=self.cfg.alpha_target_rms, min_rms=0.04
        )

    @torch.no_grad()
    def precompute_block_isolated_temporal_features(
        self,
        s_odd_panel: torch.Tensor,
        s_even_panel: torch.Tensor,
        *,
        seq_len: int = 16,
        chunk_size: int = 512,
        eval_indices: torch.Tensor | list[int] | None = None,
        oi_avail_panel: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1)-lookup strictly causal dense or sparse rebalance-only precompute for all 4 isolated temporal streams.

        Returns `(st_p_out [K, 4, N, d_s], st_n_out [K, 4, N, d_s], he_t_out [K, N, d_even], te_out [K, N, 8])`.
        Guarantees bit-exact `0.00e+00` causal prefix invariance, `0.00e+00` cross-stream leakage,
        `0.00e+00` missing-OI poison immunity, and `< 1e-6` exact match to sliding-window forward!
        """
        assert self.temporal_enc is not None
        T, N, _ = s_odd_panel.shape
        L = max(int(seq_len), 2)
        dev, dtype = s_odd_panel.device, s_odd_panel.dtype
        pad = L - 1

        # 1. Strictly pointwise per-bar alive & Missing-OI detection/sanitization (ZERO cross-time leakage!)
        se_m = s_even_panel * self.even_stream_mask.squeeze(0)  # [T, N, C_e]
        al_all = (se_m.abs().sum(dim=-1) > 0).to(dtype)         # [T, N]
        _, oi_all = self.oi_gate.detect_oi_mask(
            s_even_panel, al_all, oi_avail_override=oi_avail_panel, hard_mask_crowd=self.hard_mask_crowd
        )
        se_t_clean = self.oi_gate.sanitize_even(s_even_panel * self.temp_even_mask.squeeze(0), oi_all) * al_all.unsqueeze(-1)
        eu_all = self.temporal_enc.even_in(se_t_clean) * al_all.unsqueeze(-1)

        # Per-bar block-isolated odd projections for all 4 streams
        stream_specs = (
            (0, self.idx_mom, self.hard_mask_mom, al_all, False),
            (1, self.idx_carry, self.hard_mask_carry, al_all, False),
            (2, self.idx_nonbasis, self.hard_mask_nonbasis, al_all, False),
            (3, self.idx_crowd, self.hard_mask_crowd, oi_all, True),
        )
        up_pads: list[torch.Tensor | None] = [None, None, None, None]
        un_pads: list[torch.Tensor | None] = [None, None, None, None]
        av_pads: list[torch.Tensor | None] = [None, None, None, None]
        for k, idx_k, is_masked, av_k, is_crowd in stream_specs:
            if is_masked or idx_k.numel() == 0:
                continue
            xk = s_odd_panel.index_select(-1, idx_k)
            if is_crowd:
                xk_p, xk_n = self.oi_gate.standardize_crowd_odd_pair(xk, -xk, av_k)
            else:
                m3 = av_k.unsqueeze(-1)
                xk_p, xk_n = xk * m3, (-xk) * m3
            up_k = self.temporal_enc.stream_odd_in[k](xk_p) * av_k.unsqueeze(-1)
            un_k = self.temporal_enc.stream_odd_in[k](xk_n) * av_k.unsqueeze(-1)
            up_pads[k] = F.pad(up_k, (0, 0, 0, 0, pad, 0))
            un_pads[k] = F.pad(un_k, (0, 0, 0, 0, pad, 0))
            av_pads[k] = F.pad(av_k, (0, 0, pad, 0))

        eu_pad = F.pad(eu_all, (0, 0, 0, 0, pad, 0))
        al_pad = F.pad(al_all, (0, 0, pad, 0))

        idx_t = (
            torch.arange(T, dtype=torch.long, device=dev)
            if eval_indices is None
            else (
                eval_indices.to(device=dev, dtype=torch.long)
                if isinstance(eval_indices, torch.Tensor)
                else torch.tensor(eval_indices, dtype=torch.long, device=dev)
            )
        )
        K = int(idx_t.numel())
        st_p_out = torch.zeros((K, 4, N, self.d_stream), dtype=dtype, device=dev)
        st_n_out = torch.zeros((K, 4, N, self.d_stream), dtype=dtype, device=dev)
        he_t_out = torch.zeros((K, N, self.d_even), dtype=dtype, device=dev)
        te_out = torch.zeros((K, N, 8), dtype=dtype, device=dev)
        if K == 0:
            return st_p_out, st_n_out, he_t_out, te_out

        lags = torch.arange(0, L, dtype=torch.long, device=dev).unsqueeze(0)
        for c0 in range(0, K, int(chunk_size)):
            c1 = min(K, c0 + int(chunk_size))
            sub_t = idx_t[c0:c1]
            nz_3 = (sub_t >= 1).to(dtype).view(-1, 1, 1)
            w_idx = sub_t.unsqueeze(1) + lags  # [C, L]
            he_t_out[c0:c1] = self.temporal_enc.forward_even_from_projected(eu_pad[w_idx], al_pad[w_idx]) * nz_3
            for k in range(4):
                if up_pads[k] is None:
                    continue
                tp_k, tn_k, ek = self.temporal_enc.forward_stream_from_projected(
                    k, up_pads[k][w_idx], un_pads[k][w_idx], av_pads[k][w_idx]
                )
                st_p_out[c0:c1, k] = tp_k * nz_3
                st_n_out[c0:c1, k] = tn_k * nz_3
                te_out[c0:c1, :, 2 * k : 2 * k + 2] = ek * nz_3
        return st_p_out, st_n_out, he_t_out, te_out

    def init_rolling_buffer(
        self,
        batch_size: int,
        n_coins: int,
        *,
        max_len: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> RollingTemporalBufferV18 | None:
        """Allocate O(1)-per-bar double-length zero-copy streaming ring buffer matching this actor's 4 streams."""
        if self.temporal_enc is None:
            return None
        dev = device if device is not None else self.even_enc[0].weight.device
        ml = int(max_len) if max_len is not None else int(self.cfg.temp_max_len)
        return RollingTemporalBufferV18(
            batch_size=batch_size,
            max_len=ml,
            n_coins=n_coins,
            d_ts=self.temporal_enc.d_ts,
            d_even_t=self.temporal_enc.d_even_t,
            dtype=dtype,
            device=dev,
        )

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        seq_odd: torch.Tensor | None = None,
        seq_even: torch.Tensor | None = None,
        rolling_buffer: RollingTemporalBufferV18 | None = None,
        precomputed_temp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        oi_avail_override: torch.Tensor | None = None,
        seq_oi_avail_override: torch.Tensor | None = None,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass guaranteeing 0.00e+00 sign-oddness, <1e-6 perm, 0.00e+00 dead/OI-leakage, & anti-mom-domination."""
        se_masked = s_even * self.even_stream_mask
        alive = (se_masked.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # 1. Dynamic Missing-OI Availability Gate (ZERO rank poisoning!)
        _, oi_eff = self.oi_gate.detect_oi_mask(
            s_even, alive, oi_avail_override=oi_avail_override, hard_mask_crowd=self.hard_mask_crowd
        )
        self.last_oi_eff_mask = oi_eff.detach()
        se_clean = self.oi_gate.sanitize_even(se_masked, oi_eff) * af
        h_even = self.even_enc(se_clean) * af

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        # 2. Optional Strictly Block-Isolated OI-Safe Exogenous Causal Temporal Context
        B, N = s_odd.shape[0], s_odd.shape[1]
        stream_tp: list[torch.Tensor | None] = [None, None, None, None]
        stream_tn: list[torch.Tensor | None] = [None, None, None, None]
        temp_energy_coin: torch.Tensor | None = None
        a_temp_odd: torch.Tensor | float = 0.0
        if self.temporal_enc is not None and precomputed_temp is not None:
            st_p_b, st_n_b, he_t_b, te_b = precomputed_temp
            a_temp_odd = 0.75 * torch.sigmoid(self.alpha_temp_odd_raw)
            a_temp_even = 0.75 * torch.sigmoid(self.alpha_temp_even_raw)
            h_even = (h_even + a_temp_even * he_t_b) * af
            for k in range(4):
                stream_tp[k] = st_p_b[:, k] * af
                stream_tn[k] = st_n_b[:, k] * af
            temp_energy_coin = te_b * af
        elif self.temporal_enc is not None and rolling_buffer is not None:
            # O(1)-per-bar live streaming projection -> zero-copy ring buffer -> exact match to sliding window!
            se_t_bar = self.oi_gate.sanitize_even(s_even * self.temp_even_mask, oi_eff) * af
            eu_bar = self.temporal_enc.even_in(se_t_bar) * af
            up_bar = torch.zeros((B, 4, N, self.temporal_enc.d_ts), dtype=s_odd.dtype, device=s_odd.device)
            un_bar = torch.zeros((B, 4, N, self.temporal_enc.d_ts), dtype=s_odd.dtype, device=s_odd.device)
            if not self.hard_mask_mom and self.idx_mom.numel() > 0:
                xm_b = s_odd.index_select(-1, self.idx_mom) * af
                up_bar[:, 0] = self.temporal_enc.stream_odd_in[0](xm_b) * af
                un_bar[:, 0] = self.temporal_enc.stream_odd_in[0](-xm_b) * af
            if not self.hard_mask_carry and self.idx_carry.numel() > 0:
                av_c_b = alive * carry_scale.squeeze(-1)
                xc_b = s_odd.index_select(-1, self.idx_carry) * av_c_b.unsqueeze(-1)
                up_bar[:, 1] = self.temporal_enc.stream_odd_in[1](xc_b) * av_c_b.unsqueeze(-1)
                un_bar[:, 1] = self.temporal_enc.stream_odd_in[1](-xc_b) * av_c_b.unsqueeze(-1)
            if not self.hard_mask_nonbasis and self.idx_nonbasis.numel() > 0:
                xnb_b = s_odd.index_select(-1, self.idx_nonbasis) * af
                up_bar[:, 2] = self.temporal_enc.stream_odd_in[2](xnb_b) * af
                un_bar[:, 2] = self.temporal_enc.stream_odd_in[2](-xnb_b) * af
            if not self.hard_mask_crowd and self.idx_crowd.numel() > 0:
                xk_b = s_odd.index_select(-1, self.idx_crowd)
                xkp_b, xkn_b = self.oi_gate.standardize_crowd_odd_pair(xk_b, -xk_b, oi_eff)
                up_bar[:, 3] = self.temporal_enc.stream_odd_in[3](xkp_b) * oi_eff.unsqueeze(-1)
                un_bar[:, 3] = self.temporal_enc.stream_odd_in[3](xkn_b) * oi_eff.unsqueeze(-1)

            up_w, un_w, eu_w, al_w, oi_w = rolling_buffer.push(up_bar, un_bar, eu_bar, alive, oi_eff)
            if up_w.shape[1] >= 2:
                he_t = self.temporal_enc.forward_even_from_projected(eu_w, al_w)
                a_temp_odd = 0.75 * torch.sigmoid(self.alpha_temp_odd_raw)
                a_temp_even = 0.75 * torch.sigmoid(self.alpha_temp_even_raw)
                h_even = (h_even + a_temp_even * he_t) * af
                z_te = torch.zeros((B, N, 2), dtype=s_odd.dtype, device=s_odd.device)
                te_list_r: list[torch.Tensor] = [z_te, z_te, z_te, z_te]
                for k, is_m, idx_k, av_w_k in (
                    (0, self.hard_mask_mom, self.idx_mom, al_w),
                    (1, self.hard_mask_carry, self.idx_carry, al_w),
                    (2, self.hard_mask_nonbasis, self.idx_nonbasis, al_w),
                    (3, self.hard_mask_crowd, self.idx_crowd, oi_w),
                ):
                    if not is_m and idx_k.numel() > 0:
                        stream_tp[k], stream_tn[k], te_list_r[k] = self.temporal_enc.forward_stream_from_projected(
                            k, up_w[:, :, k], un_w[:, :, k], av_w_k
                        )
                temp_energy_coin = torch.cat(te_list_r, dim=-1)
        elif self.temporal_enc is not None and seq_odd is not None and seq_even is not None and seq_odd.shape[1] >= 2:
            L = seq_odd.shape[1]
            seq_se_m = seq_even * self.even_stream_mask.unsqueeze(1)
            al_seq = (seq_se_m.abs().sum(dim=-1) > 0).to(s_odd.dtype)
            al_seq_eff = al_seq.clone()
            al_seq_eff[:, -1] = alive

            # Sanitize missing-OI features strictly per historical bar t (0.00e+00 temporal OI leak!)
            flat_se = seq_even.reshape(B * L, N, self.even_dim)
            flat_al = al_seq_eff.reshape(B * L, N)
            flat_ov = seq_oi_avail_override.reshape(B * L, N) if seq_oi_avail_override is not None else None
            _, flat_oi = self.oi_gate.detect_oi_mask(
                flat_se, flat_al, oi_avail_override=flat_ov, hard_mask_crowd=self.hard_mask_crowd
            )
            oi_seq = flat_oi.view(B, L, N)
            oi_seq_eff = oi_seq.clone()
            oi_seq_eff[:, -1] = oi_eff

            flat_se_clean = self.oi_gate.sanitize_even(
                (seq_even * self.temp_even_mask.unsqueeze(1)).reshape(B * L, N, self.even_dim),
                oi_seq_eff.reshape(B * L, N),
            ).view(B, L, N, self.even_dim)

            # Pure sign-even regime velocity into even_base (ZERO odd cross-stream leakage!)
            he_t = self.temporal_enc.forward_even_only(flat_se_clean, al_seq_eff)
            a_temp_odd = 0.75 * torch.sigmoid(self.alpha_temp_odd_raw)
            a_temp_even = 0.75 * torch.sigmoid(self.alpha_temp_even_raw)
            h_even = (h_even + a_temp_even * he_t) * af

            # 4 strictly block-isolated per-stream odd temporal encoders!
            z_te = torch.zeros((B, N, 2), dtype=s_odd.dtype, device=s_odd.device)
            te_list: list[torch.Tensor] = [z_te, z_te, z_te, z_te]
            if not self.hard_mask_mom and self.idx_mom.numel() > 0:
                xm_s = seq_odd.index_select(-1, self.idx_mom)
                stream_tp[0], stream_tn[0], te_list[0] = self.temporal_enc.forward_stream_odd(0, xm_s, -xm_s, al_seq_eff)
            if not self.hard_mask_carry and self.idx_carry.numel() > 0:
                c_sc_s = carry_scale.unsqueeze(1)
                xc_s = seq_odd.index_select(-1, self.idx_carry) * c_sc_s
                stream_tp[1], stream_tn[1], te_list[1] = self.temporal_enc.forward_stream_odd(
                    1, xc_s, -xc_s, al_seq_eff * c_sc_s.squeeze(-1)
                )
            if not self.hard_mask_nonbasis and self.idx_nonbasis.numel() > 0:
                xnb_s = seq_odd.index_select(-1, self.idx_nonbasis)
                stream_tp[2], stream_tn[2], te_list[2] = self.temporal_enc.forward_stream_odd(2, xnb_s, -xnb_s, al_seq_eff)
            if not self.hard_mask_crowd and self.idx_crowd.numel() > 0:
                # Per-bar rank-safe OI standardization strictly over oi_seq_eff (0.00e+00 missing-OI leak!)
                xk_raw_s = seq_odd.index_select(-1, self.idx_crowd).reshape(B * L, N, -1)
                xk_p_s, xk_n_s = self.oi_gate.standardize_crowd_odd_pair(xk_raw_s, -xk_raw_s, oi_seq_eff.reshape(B * L, N))
                stream_tp[3], stream_tn[3], te_list[3] = self.temporal_enc.forward_stream_odd(
                    3, xk_p_s.view(B, L, N, -1), xk_n_s.view(B, L, N, -1), oi_seq_eff
                )
            temp_energy_coin = torch.cat(te_list, dim=-1)  # [B, N, 8] strictly sign-even!

        even_base = self.even_ctx_ln(h_even) * af

        # 3. Run 4 Completely Isolated Factor Stream Towers (`mom`, `carry`, `nonbasis`, `crowd`)
        z_a = torch.zeros((B, N), dtype=s_odd.dtype, device=s_odd.device)
        z_h = torch.zeros((B, N, self.d_stream), dtype=s_odd.dtype, device=s_odd.device)

        # Stream 0: Momentum
        if self.hard_mask_mom or self.idx_mom.numel() == 0:
            av0, a0_p, a0_n, h0_p, h0_n = z_a, z_a, z_a, z_h, z_h
        else:
            av0 = alive
            xm = s_odd.index_select(-1, self.idx_mom)
            a0_p, a0_n, h0_p, h0_n = self.stream_towers[0].forward_pair(
                xm, -xm, even_base, av0, temp_odd_pos=stream_tp[0], temp_odd_neg=stream_tn[0], alpha_temp=a_temp_odd
            )

        # Stream 1: Basis / Funding Carry
        if self.hard_mask_carry or self.idx_carry.numel() == 0:
            av1, a1_p, a1_n, h1_p, h1_n = z_a, z_a, z_a, z_h, z_h
        else:
            av1 = alive * carry_scale.squeeze(-1)
            xc = s_odd.index_select(-1, self.idx_carry) * carry_scale
            a1_p, a1_n, h1_p, h1_n = self.stream_towers[1].forward_pair(
                xc, -xc, even_base, av1, temp_odd_pos=stream_tp[1], temp_odd_neg=stream_tn[1], alpha_temp=a_temp_odd
            )

        # Stream 2: Orthogonal Non-Basis Physics
        if self.hard_mask_nonbasis or self.idx_nonbasis.numel() == 0:
            av2, a2_p, a2_n, h2_p, h2_n = z_a, z_a, z_a, z_h, z_h
        else:
            av2 = alive
            xnb = s_odd.index_select(-1, self.idx_nonbasis)
            a2_p, a2_n, h2_p, h2_n = self.stream_towers[2].forward_pair(
                xnb, -xnb, even_base, av2, temp_odd_pos=stream_tp[2], temp_odd_neg=stream_tn[2], alpha_temp=a_temp_odd
            )

        # Stream 3: Crowd / OI (STRICTLY gated & standardized via DynamicMissingOIGateV18!)
        if self.hard_mask_crowd or self.idx_crowd.numel() == 0:
            av3, a3_p, a3_n, h3_p, h3_n = z_a, z_a, z_a, z_h, z_h
        else:
            av3 = oi_eff
            xk_raw = s_odd.index_select(-1, self.idx_crowd)
            xk_p, xk_n = self.oi_gate.standardize_crowd_odd_pair(xk_raw, -xk_raw, av3)
            a3_p, a3_n, h3_p, h3_n = self.stream_towers[3].forward_pair(
                xk_p, xk_n, even_base, av3, temp_odd_pos=stream_tp[3], temp_odd_neg=stream_tn[3], alpha_temp=a_temp_odd
            )

        # Record strictly pre-orthogonalized isolated stream alphas (0.00e+00 cross-stream leakage proof!)
        self.last_pre_orth_stream_alphas = (
            0.5 * (torch.stack([a0_p, a1_p, a2_p, a3_p], dim=-1) - torch.stack([a0_n, a1_n, a2_n, a3_n], dim=-1))
        ).detach()

        # 4. Bit-Exact Sign-Odd Gram-Schmidt Orthogonalization of Non-Mom Alphas vs Momentum!
        if self.use_gram_schmidt_orth and self.orth_logits is not None and not self.hard_mask_mom:
            lams = torch.sigmoid(self.orth_logits)
            a1_p, a1_n = self._gram_schmidt_orth_pair(a1_p, a1_n, a0_p, a0_n, av1, av0, lams[0])
            a2_p, a2_n = self._gram_schmidt_orth_pair(a2_p, a2_n, a0_p, a0_n, av2, av0, lams[1])
            a3_p, a3_n = self._gram_schmidt_orth_pair(a3_p, a3_n, a0_p, a0_n, av3, av0, lams[2])

        # 5. Pairwise Inter-Stream Cosine Collisions (6 sign-even pairs) + Availability-Masked Global OI Stats!
        hs_p = (h0_p, h1_p, h2_p, h3_p)
        hs_n = (h0_n, h1_n, h2_n, h3_n)
        avs = (av0, av1, av2, av3)
        coll_list = []
        for i in range(4):
            for j in range(i + 1, 4):
                coll_list.append(self._sym_cos_vec(hs_p[i], hs_p[j], hs_n[i], hs_n[j], avs[i] * avs[j]))
        coll_coin = torch.stack(coll_list, dim=-1)  # [B, N, 6]

        # Round 10 (10B): Availability-masked global mean/std (OI even channels normalize strictly by n_oi!)
        s_mean, s_xs_std = self.oi_gate.masked_even_mean_std(se_clean, alive, oi_eff, self.idx_xs_even)
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        avail_4 = torch.stack([av0, av1, av2, av3], dim=-1)  # [B, N, 4]
        w_capped, ce_coin = self.router(reg_norm, even_base, coll_coin, avail_4, alive, temp_energy_coin=temp_energy_coin)
        even_ctx = self.even_ctx_ln(h_even + 0.5 * ce_coin) * af
        self.last_even_ctx = even_ctx

        self.last_simplex_w = w_capped
        self.last_avail_mask = avail_4
        g_avg = (w_capped * af).sum(dim=1) / n_alive
        self.last_gates = (g_avg / g_avg.sum(dim=-1, keepdim=True).clamp(min=1e-6)).detach()

        # 6. Combine Isolated Calibrated Stream Alphas Under Capped Factor Budget (Bit-Exact 0.00e+00 Sign-Odd!)
        a_stack_p = torch.stack([a0_p, a1_p, a2_p, a3_p], dim=-1)  # [B, N, 4]
        a_stack_n = torch.stack([a0_n, a1_n, a2_n, a3_n], dim=-1)
        a_stream_odd = 0.5 * (a_stack_p - a_stack_n)
        self.last_stream_alphas_live = a_stream_odd
        self.last_stream_alphas = a_stream_odd.detach()

        raw_pos = (w_capped * a_stack_p).sum(dim=-1) * alive
        raw_neg = (w_capped * a_stack_n).sum(dim=-1) * alive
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

        reg_mult = torch.ones(B, dtype=s_odd.dtype, device=s_odd.device)
        return mu, reg_mult


# ==============================================================================
# 7. Monotone Non-Crossing Zero-Sort Sign-Even Quantile CVaR Critic
# ==============================================================================
class MonotoneQuantileCriticV18(nn.Module):
    """Median-anchored strictly non-crossing 10-quantile CVaR critic (0.00e+00 parity, 0.00e+00 OI/dead leak!).

    Parameterization (M=10):
      - `q_c`: central location anchor (`[B, 1]`)
      - `d_lo`: 5 strictly positive downward spacings `softplus(raw_lo) + eps` (`q_4, q_3, q_2, q_1, q_0`)
      - `d_hi`: 5 strictly positive upward spacings `softplus(raw_hi) + eps` (`q_5, q_6, q_7, q_8, q_9`)
      -> `q_0 < q_1 < ... < q_9` STRICTLY GUARANTEED on 100% of inputs (ZERO crossings, ZERO `torch.sort`!).
      -> Upside tail spikes train `d_hi` WITHOUT corrupting left-tail CVaR gradients (`d_lo`)!
    """

    def __init__(
        self,
        layout: V18StreamLayout,
        *,
        d_critic: int = 48,
        d_odd_sub: int = 24,
        n_quantiles: int = 10,
        lse_temp: float = 3.0,
        mono_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.odd_dim = layout.odd_dim
        self.even_dim = layout.even_dim
        self.d_critic = int(d_critic)
        self.d_odd_sub = int(d_odd_sub)
        self.n_quantiles = int(n_quantiles)
        self.n_lo = self.n_quantiles // 2
        self.n_hi = self.n_quantiles - self.n_lo
        self.lse_temp = float(lse_temp)
        self.mono_eps = float(mono_eps)

        taus = QUANTILE_TAUS_10 if self.n_quantiles == 10 else [
            (i + 0.5) / float(self.n_quantiles) for i in range(self.n_quantiles)
        ]
        self.register_buffer('taus', torch.tensor(taus, dtype=torch.float32), persistent=False)

        # Missing-OI sanitization matching Actor (0.00e+00 missing-OI leakage in Critic!)
        self.oi_gate = DynamicMissingOIGateV18(
            even_dim=self.even_dim,
            idx_even_oi=layout.idx_even_oi,
            lsr_avail_even_idx=layout.lsr_avail_even_idx,
            min_valid_coins=2,
        )
        odd_crowd_m = torch.zeros(self.odd_dim, dtype=torch.float32)
        for ch in layout.idx_crowd:
            odd_crowd_m[ch] = 1.0
        self.register_buffer('odd_crowd_ch_mask', odd_crowd_m.view(1, 1, -1), persistent=False)

        self.port_w_idx = layout.port_w_prev_idx
        self.register_buffer('idx_align_odd', torch.tensor(layout.align_odd_indices, dtype=torch.long), persistent=False)
        self.n_align = len(layout.align_odd_indices)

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
        h_mid = max(24, (self.d_critic * 2) // 3)
        # 3 marginal pools [mean, rms, tail_lse] + exact O(N*d) pairwise portfolio factor-crowding pool [u_bar, crowd_energy]!
        self.trunk = nn.Sequential(
            nn.Linear(self.d_critic * 3 + self.d_odd_sub + 1, h_mid),
            nn.GELU(),
        )
        # Decoupled median anchor + lower-tail (CVaR) spacings + upper-tail spacings
        self.head_center = nn.Linear(h_mid, 1)
        self.head_lo_delta = nn.Linear(h_mid, self.n_lo)
        self.head_hi_delta = nn.Linear(h_mid, self.n_hi)
        self.last_crowd_energy: float = 0.0

        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.head_center, gain=0.15)
        _ortho_init(self.head_lo_delta, gain=0.15)
        _ortho_init(self.head_hi_delta, gain=0.15)
        # Initialize spacings gently (~0.18 per quantile step) so quantiles start cleanly spread & non-crossing
        with torch.no_grad():
            self.head_lo_delta.bias.fill_(-1.6)
            self.head_hi_delta.bias.fill_(-1.6)

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        oi_avail_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return strictly monotone quantiles `q [B, M]` satisfying `q[:, m+1] - q[:, m] >= mono_eps > 0`."""
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        alive_b = alive > 0.5
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # Sanitize missing-OI odd & even channels BEFORE any projection!
        _, oi_eff = self.oi_gate.detect_oi_mask(s_even, alive, oi_avail_override=oi_avail_override)
        se_clean = self.oi_gate.sanitize_even(s_even, oi_eff) * af
        keep_odd = 1.0 - self.odd_crowd_ch_mask * (1.0 - oi_eff.unsqueeze(-1))
        so_clean = (s_odd * keep_odd) * af

        zp = self.enc_odd(so_clean) * af
        zn = self.enc_odd(-so_clean) * af
        z_sq = 0.5 * (zp * zp + zn * zn)
        z_abs = torch.sqrt(z_sq + 1e-8) - 1e-4
        z_sq_t = torch.tanh(z_sq)

        wp = so_clean[:, :, self.port_w_idx : self.port_w_idx + 1]
        parts = [se_clean, z_abs * af, z_sq_t * af]
        if self.n_align > 0:
            mp = so_clean.index_select(-1, self.idx_align_odd)
            align_even = 0.5 * (torch.tanh(wp * mp * 2.0) + torch.tanh((-wp) * (-mp) * 2.0)) * af
            parts.append(align_even)

        # Round 13 (V18.5): Exact O(N*d) Sign-Even Pairwise Portfolio Factor-Crowding Pool!
        # Subtracts port_w column from enc_odd output with ZERO extra GEMMs -> pure exogenous market factor z_mkt!
        # ||u_bar||^2 proportional to sum_{i,j} w_i w_j <z_mkt_i, z_mkt_j>: 0.0 on hedged pair book, ~1.0 on crowded squeeze!
        w_col = self.enc_odd.weight[:, self.port_w_idx].view(1, 1, self.d_odd_sub)
        zm_p = (zp - wp * w_col) * af
        zm_n = (zn + wp * w_col) * af
        zm_r = torch.sqrt(0.5 * ((zm_p * zm_p).sum(dim=-1, keepdim=True) + (zm_n * zm_n).sum(dim=-1, keepdim=True)) + 1e-6)
        zh_p, zh_n = (zm_p / zm_r) * af, (zm_n / zm_r) * af
        u_coin = 0.5 * (wp * zh_p + (-wp) * zh_n) * af  # [B, N, d_odd_sub] bit-exact 0.00e+00 sign-even!
        g_coin = (torch.sqrt(wp * wp + 1e-8) - 1e-4) * af
        g_tot = g_coin.sum(dim=1)  # [B, 1] strictly >= 0, bit-exact sign-even!
        u_bar = (torch.tanh(g_tot) * (u_coin.sum(dim=1) / (g_tot + 1e-4))) * has_alive  # [B, d_odd_sub]
        crowd_energy = (u_bar * u_bar).sum(dim=-1, keepdim=True) * has_alive  # [B, 1] in [0, 1]
        with torch.no_grad():
            self.last_crowd_energy = float(crowd_energy.mean().item())

        h = self.enc_even(torch.cat(parts, dim=-1)) * af
        h = (h + self.coin_mlp(h)) * af

        h_mean = h.sum(dim=1) / n_alive
        h_rms = torch.sqrt(((h * h) * af).sum(dim=1) / n_alive + 1e-12) * has_alive
        tau = self.lse_temp
        scaled = (tau * h).clamp(min=-20.0, max=20.0)
        big_neg = torch.finfo(s_odd.dtype).min / 4.0
        any_av = (alive.sum(dim=-1) > 0.5).view(-1, 1, 1)
        scaled_m = scaled.masked_fill((~alive_b).unsqueeze(-1) & any_av, big_neg)
        h_tail = ((torch.logsumexp(scaled_m, dim=1) - torch.log(n_alive)) / tau) * has_alive

        feat = self.trunk(torch.cat([h_mean, h_rms, h_tail, u_bar, crowd_energy], dim=-1))
        q_c = self.head_center(feat)  # [B, 1]
        d_lo = F.softplus(self.head_lo_delta(feat)) + self.mono_eps  # [B, n_lo] strictly > 0
        d_hi = F.softplus(self.head_hi_delta(feat)) + self.mono_eps  # [B, n_hi] strictly > 0

        # Lower tail: cumsum away from center, then reverse so index 0 is lowest quantile (tau=0.05)!
        q_lo = torch.flip(q_c - torch.cumsum(d_lo, dim=-1), dims=(-1,))
        # Upper tail: cumsum upward from center (tau=0.55 .. 0.95)
        q_hi = q_c + torch.cumsum(d_hi, dim=-1)
        return torch.cat([q_lo, q_hi], dim=-1)

    def cvar_value(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        lambda_cvar: float = 0.30,
        oi_avail_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """C-infinity smooth CVaR_20% value — ZERO `torch.sort` needed (guaranteed strictly monotone!)."""
        q = self.forward(s_odd, s_even, oi_avail_override=oi_avail_override)
        mean_q = q.mean(dim=-1)
        k_tail = max(1, self.n_quantiles // 5)  # 2 quantiles for M=10 -> exact CVaR_20%!
        cvar_20 = q[..., :k_tail].mean(dim=-1)
        return (1.0 - float(lambda_cvar)) * mean_q + float(lambda_cvar) * cvar_20


# ==============================================================================
# 8. Presets & Builders
# ==============================================================================
V18_PRESETS: dict[str, V18ArchConfig] = {
    'V18_Grand4Stream_d16': V18ArchConfig(
        odd_dim=67, even_dim=42, d_stream=16, d_even=40, d_critic=48, cap_mom=0.45, use_temporal=True
    ),
    'V18_Compact4Stream_d12': V18ArchConfig(
        odd_dim=67, even_dim=42, d_stream=12, d_even=32, d_critic=32, d_temp=8, cap_mom=0.45, use_temporal=True
    ),
    'V18_BasisNonBasis_SealedMom_d16': V18ArchConfig(
        odd_dim=67, even_dim=42, d_stream=16, d_even=40, d_critic=48, hard_mask_mom=True, carry_mode='basis_only', use_temporal=True
    ),
    'V18_V15Compat_4Stream_d16': V18ArchConfig(
        odd_dim=V15_STATE_ODD_DIM, even_dim=V15_STATE_EVEN_DIM, d_stream=16, d_even=40, d_critic=48, cap_mom=0.45, use_temporal=True
    ),
}


def build_v18_actor(cfg: V18ArchConfig | None = None, device: torch.device | str = 'cpu') -> FactorIsolatedV18Actor:
    return FactorIsolatedV18Actor(cfg=cfg).to(device)


def build_v18_critic(cfg: V18ArchConfig | None = None, device: torch.device | str = 'cpu') -> MonotoneQuantileCriticV18:
    c = cfg if cfg is not None else V18ArchConfig()
    layout = build_v18_stream_layout(
        odd_dim=c.odd_dim,
        even_dim=c.even_dim,
        price_mode=c.price_mode,
        carry_mode=c.carry_mode,
        include_basis_breakout_in_nonbasis=c.include_basis_breakout_in_nonbasis,
    )
    return MonotoneQuantileCriticV18(
        layout=layout,
        d_critic=c.d_critic,
        d_odd_sub=max(16, c.d_critic // 2),
        n_quantiles=c.n_quantiles,
        mono_eps=c.mono_eps,
    ).to(device)


def build_v18_preset(
    name: str,
    *,
    device: torch.device | str = 'cpu',
) -> tuple[FactorIsolatedV18Actor, MonotoneQuantileCriticV18, V18ArchConfig]:
    if name not in V18_PRESETS:
        raise KeyError(f'Unknown V18 preset {name!r}; available: {sorted(V18_PRESETS)}')
    cfg = V18_PRESETS[name]
    return build_v18_actor(cfg, device=device), build_v18_critic(cfg, device=device), cfg


# ==============================================================================
# 9. Differentiable V18 Auxiliary Regularization & Monotone Quantile CVaR Losses
# ==============================================================================
def v18_factor_diversity_and_orth_loss(
    actor: FactorIsolatedV18Actor,
    *,
    w_ent: float = 0.015,
    w_orth: float = 0.020,
    target_norm_ent: float = 0.85,
) -> torch.Tensor:
    """Strictly sign-even availability-aware factor-budget entropy + cross-stream alpha decorrelation loss."""
    assert actor.last_simplex_w is not None and actor.last_avail_mask is not None
    w_s = actor.last_simplex_w    # [B, N, 4]
    av = actor.last_avail_mask    # [B, N, 4]
    n_st = av.sum(dim=-1)         # [B, N]
    multi = (n_st >= 1.5).to(w_s.dtype)
    cnt = multi.sum().clamp(min=1.0)

    # 1. Availability-aware normalized simplex entropy target (prevents factor collapse across variable n_st)
    h = -(w_s * torch.log(w_s.clamp(min=1e-6))).sum(dim=-1)
    h_norm = h / torch.log(n_st.clamp(min=2.0))
    ent_pen = (torch.pow(h_norm - float(target_norm_ent), 2.0) * multi).sum() / cnt

    # 2. Strictly sign-even squared cross-sectional cosine correlation among live factor stream alphas
    orth_pen = torch.zeros((), dtype=w_s.dtype, device=w_s.device)
    if actor.last_stream_alphas_live is not None and float(w_orth) > 0.0:
        a = actor.last_stream_alphas_live  # [B, N, 4]
        pair_sum = torch.zeros((), dtype=w_s.dtype, device=w_s.device)
        n_pairs = 0
        for i in range(4):
            for j in range(i + 1, 4):
                sh = av[:, :, i] * av[:, :, j]  # [B, N]
                valid_b = (sh.sum(dim=-1) >= 1.5).to(w_s.dtype)
                ai, aj = a[:, :, i] * sh, a[:, :, j] * sh
                num = (ai * aj).sum(dim=-1)
                den = torch.sqrt((ai * ai).sum(dim=-1) + 1e-8) * torch.sqrt((aj * aj).sum(dim=-1) + 1e-8)
                cos2 = (num / den).pow(2)
                pair_sum = pair_sum + (cos2 * valid_b).sum() / valid_b.sum().clamp(min=1.0)
                n_pairs += 1
        orth_pen = pair_sum / max(n_pairs, 1)

    return float(w_ent) * ent_pen + float(w_orth) * orth_pen


def v18_monotone_quantile_huber_loss(
    q_pred: torch.Tensor,
    target: torch.Tensor,
    taus: torch.Tensor,
    *,
    kappa: float = 0.5,
    tail_weight: float = 1.35,
    tail_tau_cut: float = 0.25,
) -> torch.Tensor:
    """Asymmetric quantile Huber loss with smooth left-tail CVaR emphasis (strictly sign-even!)."""
    tgt = target.unsqueeze(-1) if target.ndim == q_pred.ndim - 1 else target
    u = tgt - q_pred
    abs_u = torch.abs(u)
    huber = torch.where(abs_u <= float(kappa), 0.5 * u * u, float(kappa) * (abs_u - 0.5 * float(kappa)))
    tau_v = taus.view(*([1] * (q_pred.ndim - 1)), -1).to(q_pred.dtype)
    pinball_w = torch.abs(tau_v - (u < 0).to(q_pred.dtype))
    tail_w = torch.where(tau_v <= float(tail_tau_cut), torch.full_like(tau_v, float(tail_weight)), torch.ones_like(tau_v))
    return (pinball_w * tail_w * huber / max(float(kappa), 1e-6)).mean()


# ==============================================================================
# 10. Turnkey V18 Differentiable Risk + Weight-Space Inertial C0 Projection
# ==============================================================================
def project_weights_v18_torch(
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
    actor: FactorIsolatedV18Actor | None = None,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.75,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """Standalone V18 differentiable C0 projection with weight-space inertia & 0.00e+00 FP32 sign-oddness."""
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
