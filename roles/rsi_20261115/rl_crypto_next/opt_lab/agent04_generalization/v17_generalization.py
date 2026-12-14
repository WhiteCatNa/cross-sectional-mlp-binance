"""V17 Anti-Overfit & Cross-Universe Domain Generalization Training Modules (Opt-04).

Designed as exact, bit-exact 0.00e+00 FP32 equivariant, strictly causal drop-in modules for
V17 GPU CVaR-SHAC training (`FastV15CryptoEnv` / `StreamNormSimplexV15Actor` / `EvenQuantileCritic10V14`),
eliminating fixed-universe (`N=16`) memorization, TRX/XRP anchor dependence, stale `u60->u16` ranks,
OI/LSR missingness fragility, and sharp local-optimum overfitting.

Core Components:
  1. `SubUniverseCoinDropout`: Per-rollout random coin subsetting (`p_drop=0.20..0.35`, zero hardcoded
     anchor coins) with exact 0.00e+00 FP32 pairwise cross-sectional rank, broadcast, ZCA, and cov
     recomputation strictly over the surviving sub-universe.
  2. `StructuredModalityDropout`: Coherent episode-level & coin-level OI/LSR crowd-block dropout
     across BOTH `s_odd` (`30,31,32,33,34,52`) and `s_even` (`7,8,9,13,30,33,34` incl. `lsr_avail`/`oi_avail`)
     plus multiplicative sign-preserving crowd jitter.
  3. `EquivariantAugmenter` & `RegimeBalancedSampler`:
     - Antithetic sign-flip pairing (cancels exploration-noise sign bias to 0.00e+00) + coherent
       global & per-coin volatility-rescaling augmentation across obs, returns, funding, vol, and cov.
     - Strictly causal, sign-even regime-balanced window sampler oversampling extreme crash/melt-up
       stress and high-vol / funding-reversal squeeze episodes strictly inside `[train_start, train_end)`.
  4. `WeightSpaceGeneralizer` (`EMACheckpointAverager`, `spectral_norm_penalty_torch`,
     `compute_weight_spectral_stats`, `compute_loss_landscape_sharpness`):
     - Weight-space EMA / cosine-tail SWA checkpoint averaging (preserving 0.00e+00 FP32 equivariance),
       differentiable power-iteration spectral-norm hinge decay, and filter-normalized validation
       loss-landscape sharpness diagnostic.
  5. `build_subuniverse_bundle`: Strictly causal sub-universe bundle builder for legal cross-universe
     leave-universe-out diagnostics on disjoint coin pools inside frozen `<= 2026-09-01` bundles
     (e.g., `u60 \\ u16`).
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoFoldSplit,
    CryptoMarketBundle,
    _bundle_sha256,
    _rolling_shrunk_cov,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    StreamNormSimplexV15Actor,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    deterministic_rollout_v15_actor,
)

# ---------------------------------------------------------------------------
# Exact Channel Maps for V15/V17 State Tensors ([B, N, 54] odd, [B, N, 37] even)
# ---------------------------------------------------------------------------

# (target_rank_channel, source_unranked_channel) inside s_odd [..., 54]
ODD_RANK_RECOMPUTE_PAIRS: tuple[tuple[int, int], ...] = (
    (14, 2),   # rk_m6      <- moms[6]
    (15, 3),   # rk_m18     <- moms[18]
    (16, 4),   # rk_m42     <- moms[42]
    (17, 5),   # rk_m126    <- moms[126]
    (18, 12),  # rk_id42    <- idios[42]
    (24, 21),  # rk_f42     <- f_42_odd
    (25, 22),  # rk_f168    <- f_168_odd
    (29, 27),  # rk_prem6   <- prem_e6
    (33, 30),  # rk_ls_taker <- ls_taker
    (34, 32),  # rk_ls_top   <- ls_top_pos
)

# Derived V13 + V15 W4_10 rank channels inside s_odd [..., 42..53]
# Ch 45 (rk_f42_bneut) is handled separately with beta orthogonalization;
# all others are cross-sectional ranks strictly monotone in their pre-ranks.
DERIVED_ODD_RERANK_IDX: tuple[int, ...] = (42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53)

# Portfolio odd indices inside s_odd [..., 54] (derived from live rollout w_prev, dw_prev — NOT unflipped market!)
PORT_ODD_SLICE = slice(40, 42)
# Complete OI / LSR Crowd Modality Block across BOTH s_odd and s_even
CROWD_ODD_BLOCK_IDX: tuple[int, ...] = (30, 31, 32, 33, 34, 52)
CROWD_ODD_RANK_PAIRS: tuple[tuple[int, int], ...] = (
    (33, 30),  # rk_ls_taker <- ls_taker
    (34, 32),  # rk_ls_top   <- ls_top_pos
)
# s_even: 7=oi_d6, 8=oi_d42, 9=oi_rk, 13=lsr_conv, 30=f_oi_coll, 33=lsr_avail, 34=oi_avail
OI_LSR_EVEN_BLOCK_IDX: tuple[int, ...] = (7, 8, 9, 13, 30, 33, 34)
# Odd funding/basis channels with fixed tanh scale (for optional coherent vol scaling)
FIXED_SCALE_FUND_ODD_IDX: tuple[int, ...] = (19, 20, 21, 22, 23, 26, 27, 28)


# ---------------------------------------------------------------------------
# 1. Random Sub-Universe Coin Dropout + Causal Cross-Sectional Recomputation
# ---------------------------------------------------------------------------

def sym_odd_rank_torch(
    x: torch.Tensor,
    alive: torch.Tensor,
    *,
    scale_mode: str = 'unit_span',  # 'unit_span' -> /(n-1) in [-1,+1]; 'core_env' -> /n matching core_env._odd_rank_2d
) -> torch.Tensor:
    """Bit-exact 0.00e+00 FP32 sign-odd & permutation-equivariant cross-sectional rank.

    Uses exact skew-symmetric integer pairwise comparisons:
        diff_i = sum_{j in alive} 1[x_i > x_j] - sum_{j in alive} 1[x_i < x_j]
        rank_i = diff_i / max(n_alive - 1, 1)   ['unit_span', matches models_v15_gpu._odd_rank_vec]
        rank_i = diff_i / max(n_alive, 1)       ['core_env', matches core_env._odd_rank_2d bit-for-bit!]
    Properties:
      - Exact 0.00e+00 FP32 sign-oddness: sym_odd_rank_torch(-x, alive) == -sym_odd_rank_torch(x, alive)
      - Exact 0.00e+00 FP32 coin-permutation equivariance (sums of exact 0/1 ints <= 60!)
      - Exact mid-rank averaging under ties & exact zero cross-sectional mean across alive coins
      - Zero host sync, O(B * N^2) vectorized on GPU/CPU (negligible for N <= 60).
    """
    alive_b = alive > 0.5
    alive_f = alive_b.to(x.dtype)
    pair_alive = alive_b.unsqueeze(-1) & alive_b.unsqueeze(-2)  # [B, N, N]
    xi = x.unsqueeze(-1)  # [B, N, 1]
    xj = x.unsqueeze(-2)  # [B, 1, N]
    gt = ((xi > xj) & pair_alive).to(torch.int32).sum(dim=-1)
    lt = ((xi < xj) & pair_alive).to(torch.int32).sum(dim=-1)
    diff = (gt - lt).to(x.dtype)
    n_alive = alive_f.sum(dim=-1, keepdim=True)
    if scale_mode == 'core_env':
        denom = n_alive.clamp(min=1.0)
    else:
        denom = (n_alive - 1.0).clamp(min=1.0)
    valid_cnt = (n_alive >= 1.5).to(x.dtype)
    return (diff / denom) * alive_f * valid_cnt


def sym_even_rank_torch(x: torch.Tensor, alive: torch.Tensor, *, scale_mode: str = 'core_env') -> torch.Tensor:
    """Bit-exact 0.00e+00 FP32 permutation-equivariant sign-even cross-sectional rank."""
    return sym_odd_rank_torch(x, alive, scale_mode=scale_mode)


@dataclass(frozen=True)
class SubUniverseDropoutConfig:
    """Config for per-rollout Random Sub-Universe Coin Dropout (V17)."""

    enabled: bool = True
    p_drop_lo: float = 0.20
    p_drop_hi: float = 0.35
    min_active_coins: int = 8
    max_active_coins: int = 0          # 0 = no cap; >0 (e.g. 28 on u60) randomly caps sub-universe size
    recompute_ranks: bool = True
    recompute_broadcasts: bool = True
    recompute_zca_mask: bool = True
    recompute_veff_floor: bool = True
    vol_floor_rel: float = 0.82
    vol_floor: float = 0.005

    @classmethod
    def for_universe_size(cls, n_coins: int) -> 'SubUniverseDropoutConfig':
        """Universe-size-aware preset: gentle on u16 (keeps SNR high), rich sub-universe sampling on u60!"""
        if int(n_coins) <= 20:
            return cls(enabled=True, p_drop_lo=0.12, p_drop_hi=0.25, min_active_coins=11, max_active_coins=0)
        return cls(enabled=True, p_drop_lo=0.25, p_drop_hi=0.45, min_active_coins=14, max_active_coins=28)

    def to_dict(self) -> dict:
        return asdict(self)


class SubUniverseCoinDropout:
    """Per-rollout random sub-universe coin masker with exact causal cross-sectional recomputation.

    Unlike static per-seed S36 bagging (which locks in all 16 `u16` coins and leaves stale 60-coin
    ranks), this module samples a fresh random coin subset for EVERY training rollout & env, never
    locks in any anchor coin (zero TRX/XRP/BTC special casing), and causally recomputes all rank,
    dispersion, breadth, frac_alive, ZCA, and covariance tensors strictly over the surviving subset.
    """

    def __init__(self, cfg: SubUniverseDropoutConfig | None = None) -> None:
        self.cfg = cfg or SubUniverseDropoutConfig()

    def sample_coin_keep_mask(
        self,
        alive_ref: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        base_pool_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample a binary survival mask [B, N] (float32, strictly sign-even) per rollout env.

        Args:
            alive_ref: [B, N] alive indicator at rollout start (or intersection over horizon).
            generator: deterministic torch.Generator on alive_ref.device.
            base_pool_mask: optional [1, N] or [B, N] candidate pool mask (e.g. causal clean pool).
        Returns:
            keep_mask: [B, N] float32 in {0.0, 1.0}, with >= min_active_coins alive where possible.
        """
        B, N = alive_ref.shape
        dev = alive_ref.device
        pool = (alive_ref > 0.5)
        if base_pool_mask is not None:
            pool = pool & (base_pool_mask > 0.5)
        if not self.cfg.enabled:
            return pool.to(torch.float32)

        p_lo = float(np.clip(self.cfg.p_drop_lo, 0.0, 0.85))
        p_hi = float(np.clip(max(self.cfg.p_drop_hi, p_lo), p_lo, 0.85))
        u_p = torch.rand((B, 1), device=dev, generator=generator)
        p_drop_b = p_lo + (p_hi - p_lo) * u_p  # [B, 1]

        # Random priority scores per coin inside pool so we can guarantee exact min/max bounds cleanly
        # without any coin-index bias (strictly permutation-equivariant in distribution!).
        scores = torch.rand((B, N), device=dev, generator=generator)
        keep_b = (scores >= p_drop_b) & pool

        # Enforce min_active_coins and optional max_active_coins using randomized scores (zero anchor bias!)
        min_k = max(2, int(self.cfg.min_active_coins))
        max_k = int(self.cfg.max_active_coins)
        pool_cnt = pool.sum(dim=-1)  # [B]
        # Score rank within pool (highest scores kept first)
        masked_scores = torch.where(pool, scores, torch.full_like(scores, -1.0))
        order = torch.argsort(masked_scores, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        ar = torch.arange(N, device=dev).unsqueeze(0).expand(B, N)
        ranks.scatter_(1, order, ar)

        cur_cnt = keep_b.sum(dim=-1)
        topup_k = torch.minimum(pool_cnt, torch.full_like(pool_cnt, min_k))
        need_topup = cur_cnt < topup_k
        keep_min = (ranks < topup_k.unsqueeze(-1)) & pool
        keep_b = torch.where(need_topup.unsqueeze(-1), keep_min, keep_b)

        if max_k > 0:
            # Sample variable target cap in [min_k, max_k] per env (100% branchless, zero CUDA host sync!)
            eff_max = max(min_k, max_k)
            cap_b = torch.randint(min_k, eff_max + 1, (B, 1), device=dev, generator=generator)
            over_cap = keep_b.sum(dim=-1, keepdim=True) > cap_b
            keep_cap = (ranks < cap_b) & pool
            keep_b = torch.where(over_cap, keep_cap, keep_b)

        return keep_b.to(torch.float32)

    def recompute_subuniverse_obs(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        alive_orig: torch.Tensor,
        keep_mask: torch.Tensor,
        *,
        vol_ref: torch.Tensor | None = None,
        mkt_beta: torch.Tensor | None = None,
        ret1_hist_abs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask to surviving sub-universe AND causally recompute ranks & cross-sectional stats.

        Strictly preserves 0.00e+00 FP32 sign-odd (`s_odd`) and sign-even (`s_even`) equivariance
        as well as coin-permutation equivariance.
        """
        alive_sub = ((alive_orig > 0.5) & (keep_mask > 0.5)).to(s_odd.dtype)
        af = alive_sub.unsqueeze(-1)
        so = s_odd * af
        se = s_even * af

        if not self.cfg.enabled:
            return so, se, alive_sub

        if self.cfg.recompute_ranks:
            so = so.clone()
            se = se.clone()
            # 1. Exact recomputation of all 10 base market rank channels matching core_env._odd_rank_2d scale (/N)!
            for tgt_ch, src_ch in ODD_RANK_RECOMPUTE_PAIRS:
                so[:, :, tgt_ch] = sym_odd_rank_torch(so[:, :, src_ch], alive_sub, scale_mode='core_env')

            # 2. Recompute V13/V15 derived rank channels matching models_v15_gpu._odd_rank_vec scale (/(N-1))!
            if so.shape[-1] >= V15_STATE_ODD_DIM:
                if vol_ref is not None:
                    v_safe = vol_ref.clamp(min=0.005)
                    prem42_raw = torch.atanh(so[:, :, 28].clamp(-0.995, 0.995)) * 0.002
                    prem6_raw = torch.atanh(so[:, :, 27].clamp(-0.995, 0.995)) * 0.002
                    so[:, :, 42] = sym_odd_rank_torch(prem42_raw / v_safe, alive_sub, scale_mode='unit_span')
                    so[:, :, 43] = sym_odd_rank_torch(prem6_raw / v_safe, alive_sub, scale_mode='unit_span')
                    mom42 = so[:, :, 4]
                    f42 = so[:, :, 21]
                    sq_esc = mom42 * torch.relu(-(f42 * mom42))
                    so[:, :, 44] = sym_odd_rank_torch(sq_esc, alive_sub, scale_mode='unit_span')
                    f42_raw = torch.atanh(f42.clamp(-0.995, 0.995)) * 0.006
                    rk_f42_sh = sym_odd_rank_torch(f42_raw / v_safe, alive_sub, scale_mode='unit_span')
                    if mkt_beta is not None:
                        n_a = alive_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        b_c = (mkt_beta - (mkt_beta * alive_sub).sum(dim=-1, keepdim=True) / n_a) * alive_sub
                        b_norm2 = (b_c * b_c).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                        proj = ((rk_f42_sh * b_c).sum(dim=-1, keepdim=True) / b_norm2) * b_c
                        so[:, :, 45] = torch.clamp(rk_f42_sh - proj, -1.5, 1.5) * alive_sub
                    else:
                        so[:, :, 45] = rk_f42_sh
                    id_qv = so[:, :, 12] * (0.5 + 0.5 * torch.tanh(se[:, :, 5]))
                    so[:, :, 46] = sym_odd_rank_torch(id_qv, alive_sub, scale_mode='unit_span')
                    id_pb = 0.6 * so[:, :, 12] + 0.4 * so[:, :, 13] - 0.35 * so[:, :, 10]
                    so[:, :, 47] = sym_odd_rank_torch(id_pb, alive_sub, scale_mode='unit_span')
                    for ch in (48, 49, 50, 51, 52, 53):
                        so[:, :, ch] = sym_odd_rank_torch(so[:, :, ch], alive_sub, scale_mode='unit_span')
                else:
                    for ch in DERIVED_ODD_RERANK_IDX:
                        if ch < so.shape[-1]:
                            so[:, :, ch] = sym_odd_rank_torch(so[:, :, ch], alive_sub, scale_mode='unit_span')
                    if 45 < so.shape[-1]:
                        so[:, :, 45] = sym_odd_rank_torch(so[:, :, 45], alive_sub, scale_mode='unit_span')

            # 3. Recompute sign-even rank channels (v_rk=3, qv_rk=6, oi_rk=9) matching core_env scale (/N)!
            if vol_ref is not None:
                se[:, :, 3] = sym_even_rank_torch(vol_ref, alive_sub, scale_mode='core_env')
            else:
                se[:, :, 3] = sym_even_rank_torch(se[:, :, 3], alive_sub, scale_mode='core_env')
            se[:, :, 6] = sym_even_rank_torch(se[:, :, 6], alive_sub, scale_mode='core_env')
            se[:, :, 9] = sym_even_rank_torch(se[:, :, 8], alive_sub, scale_mode='core_env')

        if self.cfg.recompute_broadcasts:
            if not self.cfg.recompute_ranks:
                so = so.clone()
                se = se.clone()
            n_a = alive_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)
            # ch38 (s_odd): cross-sectional breadth = mean_alive(sign(mom_42)) (strictly sign-odd!)
            breadth = (torch.sign(so[:, :, 4]) * alive_sub).sum(dim=-1, keepdim=True) / n_a
            so[:, :, 38] = breadth.expand_as(alive_sub) * alive_sub

            # ch14 (s_even): disp_m42 = tanh((std_alive(mom_42) - 0.30) * 2.0) (strictly sign-even!)
            def _xs_disp_torch(arr: torch.Tensor) -> torch.Tensor:
                m = (arr * alive_sub).sum(dim=-1, keepdim=True) / n_a
                d = (arr - m) * alive_sub
                sd = torch.sqrt(((d * d).sum(dim=-1, keepdim=True) / n_a).clamp(min=0.0) + 1e-12)
                return torch.tanh((sd - 0.30) * 2.0).expand_as(alive_sub) * alive_sub

            se[:, :, 14] = _xs_disp_torch(so[:, :, 4])
            se[:, :, 15] = _xs_disp_torch(so[:, :, 21])

            # ch20 (s_even): mkt_turb if ret1_hist_abs is provided
            if ret1_hist_abs is not None:
                r_abs_m = (ret1_hist_abs * alive_sub).sum(dim=-1, keepdim=True) / n_a
                se[:, :, 20] = torch.tanh((r_abs_m / 0.012) - 1.0).expand_as(alive_sub) * alive_sub

            # ch23 (s_even): frac_alive relative to sub-universe pool size (keep_mask.sum)
            pool_n = (keep_mask > 0.5).to(s_odd.dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            frac_a = (alive_sub.sum(dim=-1, keepdim=True) / pool_n).clamp(0.0, 1.0)
            se[:, :, 23] = frac_a.expand_as(alive_sub) * alive_sub

        return so * af, se * af, alive_sub

    def mask_risk_matrices(
        self,
        p_corr_t: torch.Tensor,
        cov_t: torch.Tensor,
        v_eff_t: torch.Tensor,
        vol_ref_t: torch.Tensor,
        alive_sub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causally isolate surviving sub-universe inside ZCA `p_corr`, `cov_t`, and `v_eff` floor."""
        if not self.cfg.enabled:
            return p_corr_t, cov_t, v_eff_t

        alive_f = (alive_sub > 0.5).to(cov_t.dtype)
        B, N = alive_f.shape
        pair_m = alive_f.unsqueeze(-1) * alive_f.unsqueeze(-2)  # [B, N, N]
        eye = torch.eye(N, dtype=cov_t.dtype, device=cov_t.device).unsqueeze(0)
        dead_diag = (1.0 - alive_f).unsqueeze(-1) * eye

        if self.cfg.recompute_zca_mask:
            p_sub = p_corr_t * pair_m + dead_diag
            row_n = torch.sqrt((p_sub * p_sub).sum(dim=-1, keepdim=True).clamp(min=1e-8))
            p_sub = p_sub / row_n
        else:
            p_sub = p_corr_t

        cov_sub = cov_t * pair_m + (1e-4 * dead_diag)

        if self.cfg.recompute_veff_floor and float(self.cfg.vol_floor_rel) > 0.0:
            v_cl = vol_ref_t.clamp(min=float(self.cfg.vol_floor))
            masked = torch.where(alive_sub > 0.5, v_cl, torch.full_like(v_cl, float('nan')))
            med = torch.nanmedian(masked, dim=-1, keepdim=True).values
            med = torch.nan_to_num(med, nan=float(self.cfg.vol_floor))
            v_eff_sub = torch.maximum(v_eff_t, float(self.cfg.vol_floor_rel) * med)
            v_eff_sub = torch.where(alive_sub > 0.5, v_eff_sub, torch.ones_like(v_eff_t))
        else:
            v_eff_sub = v_eff_t

        return p_sub, cov_sub, v_eff_sub


# ---------------------------------------------------------------------------
# 2. Structured Feature-Group Dropout (Coherent OI/LSR Crowd Modality Drop)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructuredModalityDropoutConfig:
    """Coherent Availability-Aware OI/LSR crowd-block modality dropout & sign-preserving jitter config.

    When `availability_aware=True`, inspects the live batch native `lsr_avail` fraction and scales
    effective dropout so Crowd availability never falls below `target_avail_floor` (fixing Crowd
    starvation on naturally sparse pre-2024 `u60` bars while retaining full `p=0.25` dropout on
    dense `u16` / 2024+ bars!).
    """

    enabled: bool = True
    p_crowd_episode_drop: float = 0.25      # Max episode drop prob when native LSR is dense
    p_crowd_coin_partial_prob: float = 0.20 # Max partial coin-level drop prob
    partial_coin_drop_frac: float = 0.40    # Fraction of coins missing OI/LSR in partial-drop envs
    p_crowd_scale_jitter: float = 0.15      # Positive multiplicative jitter (exact 0.00e+00 sign-odd!)
    crowd_jitter_lo: float = 0.55
    crowd_jitter_hi: float = 1.45
    availability_aware: bool = True         # Prevents over-dropping already-sparse pre-2024 u60 bars!
    target_avail_floor: float = 0.45        # Target minimum batch Crowd availability after dropout
    mask_brake_oi: bool = False             # Keep execution SqueezeBrake oi_d42 calibrated unless explicitly masked

    def to_dict(self) -> dict:
        return asdict(self)


class StructuredModalityDropout:
    """Drops the entire OI/LSR crowd modality coherently across BOTH `s_odd` and `s_even`.

    When dropped for a coin `(b, i)`:
      - `s_odd[b, i, ch] = 0` for all `ch in (30, 31, 32, 33, 34, 52)`
      - `s_even[b, i, ch] = 0` for all `ch in (7, 8, 9, 13, 30, 33, 34)` (sets `lsr_avail=0, oi_avail=0`!)
      - `oi_d42` fed to SqueezeBrake is masked only when `cfg.mask_brake_oi=True` (default False to
        preserve Carry SqueezeBrake calibration across sparse-OI universes).
    Preserves exact 0.00e+00 FP32 sign-odd / sign-even equivariance because masks & scales depend
    strictly on RNG and sign-even `native_lsr_avail`.
    """

    def __init__(self, cfg: StructuredModalityDropoutConfig | None = None) -> None:
        self.cfg = cfg or StructuredModalityDropoutConfig()

    def sample_modality_state(
        self,
        batch_size: int,
        n_coins: int,
        device: torch.device,
        *,
        generator: torch.Generator | None = None,
        native_lsr_avail: torch.Tensor | None = None,
        alive_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample per-rollout [B, N] keep mask (1=available, 0=dropped) and positive scale jitter."""
        if not self.cfg.enabled:
            ones = torch.ones((batch_size, n_coins), dtype=torch.float32, device=device)
            return {'crowd_keep_bn': ones, 'crowd_scale_bn': ones}

        p_ep = float(self.cfg.p_crowd_episode_drop)
        p_part = float(self.cfg.p_crowd_coin_partial_prob)

        # Availability-aware scaling: purely tensor-based (zero host sync!) & strictly sign-even!
        if bool(self.cfg.availability_aware) and native_lsr_avail is not None:
            al_f = (alive_mask > 0.5).to(torch.float32) if alive_mask is not None else torch.ones_like(native_lsr_avail)
            # Per-env native LSR availability fraction [B, 1]
            a_env = ((native_lsr_avail > 0.5).to(torch.float32) * al_f).sum(dim=-1, keepdim=True) / al_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            floor = float(np.clip(self.cfg.target_avail_floor, 0.05, 0.90))
            p_headroom = torch.relu(a_env - floor) / a_env.clamp(min=1e-4)  # [B, 1] in [0, 1]
            p_ep_b = torch.minimum(torch.full_like(p_headroom, p_ep), p_headroom)
            p_part_b = torch.minimum(torch.full_like(p_headroom, p_part), p_headroom)
        else:
            p_ep_b = torch.full((batch_size, 1), p_ep, dtype=torch.float32, device=device)
            p_part_b = torch.full((batch_size, 1), p_part, dtype=torch.float32, device=device)

        ep_drop = torch.rand((batch_size, 1), device=device, generator=generator) < p_ep_b
        part_env = (~ep_drop) & (
            torch.rand((batch_size, 1), device=device, generator=generator) < p_part_b
        )
        coin_drop = part_env & (
            torch.rand((batch_size, n_coins), device=device, generator=generator) < float(self.cfg.partial_coin_drop_frac)
        )
        dropped = ep_drop | coin_drop
        crowd_keep_bn = (~dropped).to(torch.float32)

        jit_env = (torch.rand((batch_size, 1), device=device, generator=generator) < float(self.cfg.p_crowd_scale_jitter))
        lo, hi = float(self.cfg.crowd_jitter_lo), float(self.cfg.crowd_jitter_hi)
        # Per-episode coherent scalar jitter [B, 1] preserves cross-sectional ordering across coins!
        raw_sc = (lo + (hi - lo) * torch.rand((batch_size, 1), device=device, generator=generator)).expand(batch_size, n_coins)
        crowd_scale_bn = torch.where(jit_env, raw_sc, torch.ones_like(raw_sc)) * crowd_keep_bn
        return {'crowd_keep_bn': crowd_keep_bn, 'crowd_scale_bn': crowd_scale_bn}

    def apply(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        mod_state: dict[str, torch.Tensor],
        *,
        alive_t: torch.Tensor | None = None,
        oi_d42_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply coherent OI/LSR modality mask & positive scale jitter to (s_odd, s_even, oi_d42).

        Preserves exact 0.00e+00 identity on fully-kept unjittered episodes (`keep == 1, scale == 1`).
        Only re-ranks `(33, 34, 52)` and `se[:, :, 9]` on partial coin-drop episodes (`any_drop & any_keep`),
        strictly conditioned on native `lsr_avail` (`se[:, :, 33]`) / `oi_avail` (`se[:, :, 34]`) so
        sparse-LSR coins never pollute the rank denominator!
        """
        if not self.cfg.enabled:
            return s_odd, s_even, oi_d42_t
        keep = mod_state['crowd_keep_bn'].to(s_odd.dtype)
        scale = mod_state['crowd_scale_bn'].to(s_odd.dtype)
        so = s_odd.clone()
        se = s_even.clone()

        # Capture native availability BEFORE masking so partial re-ranking excludes natively missing coins!
        lsr_native = (s_even[:, :, 33] > 0.5) if 33 < se.shape[-1] else torch.ones_like(keep, dtype=torch.bool)
        oi_native = (s_even[:, :, 34] > 0.5) if 34 < se.shape[-1] else torch.ones_like(keep, dtype=torch.bool)

        # Apply coherent scalar magnitude jitter ONLY to raw non-rank Crowd channels (30, 31, 32);
        # pure rank channels (33, 34, 52) are masked by `keep` without rank-clipping distortion.
        for ch in CROWD_ODD_BLOCK_IDX:
            if ch < so.shape[-1]:
                if ch in (30, 31, 32):
                    scaled = torch.where(scale == 1.0, so[:, :, ch], torch.clamp(so[:, :, ch] * scale, -1.0, 1.0))
                    so[:, :, ch] = scaled * keep
                else:
                    so[:, :, ch] = so[:, :, ch] * keep
        for ch in OI_LSR_EVEN_BLOCK_IDX:
            if ch < se.shape[-1]:
                se[:, :, ch] = se[:, :, ch] * keep

        # Branchless zero-sync partial-drop re-ranking (only touches episodes with BOTH dropped & kept coins!)
        alive_b = (keep > 0.5) if alive_t is None else (alive_t > 0.5)
        any_drop_b = (alive_b & (keep < 0.5)).any(dim=-1, keepdim=True)
        any_keep_b = (alive_b & (keep > 0.5)).any(dim=-1, keepdim=True)
        partial_b = any_drop_b & any_keep_b  # [B, 1]

        lsr_alive_f = (alive_b & (keep > 0.5) & lsr_native).to(s_odd.dtype)
        oi_alive_f = (alive_b & (keep > 0.5) & oi_native).to(s_odd.dtype)
        for tgt_ch, src_ch in CROWD_ODD_RANK_PAIRS:
            if tgt_ch < so.shape[-1] and src_ch < so.shape[-1]:
                rr = sym_odd_rank_torch(so[:, :, src_ch], lsr_alive_f, scale_mode='core_env')
                so[:, :, tgt_ch] = torch.where(partial_b, rr, so[:, :, tgt_ch])
        if 52 < so.shape[-1]:
            rr52 = sym_odd_rank_torch(so[:, :, 52], lsr_alive_f, scale_mode='unit_span')
            so[:, :, 52] = torch.where(partial_b, rr52, so[:, :, 52])
        if 9 < se.shape[-1] and 8 < se.shape[-1]:
            rr9 = sym_even_rank_torch(se[:, :, 8], oi_alive_f, scale_mode='core_env')
            se[:, :, 9] = torch.where(partial_b, rr9, se[:, :, 9])

        if oi_d42_t is None:
            oi_out = None
        elif bool(self.cfg.mask_brake_oi):
            oi_out = oi_d42_t * keep
        else:
            oi_out = oi_d42_t
        return so, se, oi_out


# ---------------------------------------------------------------------------
# 3A. Sign-Flip & Volatility-Rescaling Equivariant Data Augmentation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EquivariantAugConfig:
    """Config for Sign-Flip & Coherent Volatility-Rescaling Equivariant Augmentation.

    `sign_flip_mode`:
      - `'antithetic_noise'` (recommended): Pairs `[:B//2]` (`+X, +eps`) with `[B//2:]` (`-X, +eps`).
        On a bit-exact 0.00e+00 odd-symmetric actor, `mu(-X) + eps = -(mu(X) - eps)`, so the pair
        evaluates BOTH `mu(X) + eps` AND `mu(X) - eps` — cancelling first-order exploration noise
        variance `g^T eps` to exact 0.00e+00 while injecting implicit Hessian-trace flatness smoothing!
      - `'independent'`: Keeps all `B` unique market windows with independent random `sign_b in {-1,+1}`
        and independent exploration noise (maximizes unique trajectory count for DRO worst-k!).
      - `'antithetic_mirror'`: Exact mirrored twin `(-X, -eps)` (useful as an invariance/verification mode).
    """

    enabled: bool = True
    antithetic_sign_flip: bool = True
    sign_flip_mode: str = 'antithetic_noise'  # 'antithetic_noise' | 'independent' | 'antithetic_mirror'
    global_vol_scale_lo: float = 0.65         # LogUniform global volatility regime scaling
    global_vol_scale_hi: float = 1.60
    coin_vol_scale_lo: float = 0.80           # LogUniform per-coin idiosyncratic vol rescaling
    coin_vol_scale_hi: float = 1.25
    funding_vol_exp: float = 0.50             # Funding scales as s^funding_vol_exp
    ret_clip: float = 0.35                    # Symmetric clip preserving exact 0.00e+00 sign-oddness

    def to_dict(self) -> dict:
        return asdict(self)


class EquivariantAugmenter:
    """Coherent sign-flip & volatility-rescaling augmentation preserving 0.00e+00 FP32 equivariance."""

    def __init__(self, cfg: EquivariantAugConfig | None = None) -> None:
        self.cfg = cfg or EquivariantAugConfig()

    def _use_antithetic_pairing(self, batch_size: int) -> bool:
        return (
            bool(self.cfg.enabled)
            and bool(self.cfg.antithetic_sign_flip)
            and str(self.cfg.sign_flip_mode) in ('antithetic_noise', 'antithetic_mirror')
            and batch_size >= 2
            and (batch_size % 2 == 0)
        )

    def sample_episode_aug(
        self,
        batch_size: int,
        n_coins: int,
        device: torch.device,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample per-episode `sign_b` in {-1, +1} and strictly positive `vol_scale_bn` [B, N]."""
        if not self.cfg.enabled:
            return {
                'sign_b': torch.ones(batch_size, dtype=torch.float32, device=device),
                'vol_scale_bn': torch.ones((batch_size, n_coins), dtype=torch.float32, device=device),
                'antithetic': torch.tensor(False),
            }

        use_anti = self._use_antithetic_pairing(batch_size)
        half = batch_size // 2 if use_anti else batch_size

        lg_lo = math.log(max(float(self.cfg.global_vol_scale_lo), 0.1))
        lg_hi = math.log(max(float(self.cfg.global_vol_scale_hi), 0.1))
        lc_lo = math.log(max(float(self.cfg.coin_vol_scale_lo), 0.1))
        lc_hi = math.log(max(float(self.cfg.coin_vol_scale_hi), 0.1))

        g_sc = torch.exp(lg_lo + (lg_hi - lg_lo) * torch.rand((half, 1), device=device, generator=generator))
        c_sc = torch.exp(lc_lo + (lc_hi - lc_lo) * torch.rand((half, n_coins), device=device, generator=generator))
        v_sc = g_sc * c_sc

        if use_anti:
            sign_b = torch.cat([
                torch.ones(half, dtype=torch.float32, device=device),
                -torch.ones(half, dtype=torch.float32, device=device),
            ], dim=0)
            vol_scale_bn = torch.cat([v_sc, v_sc], dim=0)
        else:
            sign_b = torch.where(
                torch.rand(batch_size, device=device, generator=generator) < 0.5,
                torch.ones(batch_size, dtype=torch.float32, device=device),
                -torch.ones(batch_size, dtype=torch.float32, device=device),
            )
            vol_scale_bn = v_sc

        return {'sign_b': sign_b, 'vol_scale_bn': vol_scale_bn, 'antithetic': torch.tensor(use_anti)}

    def pair_antithetic_tensor(self, x: torch.Tensor, *, negate_second_half: bool = False) -> torch.Tensor:
        """Duplicate the first B//2 elements onto the second B//2 (optionally negated)."""
        B = x.shape[0]
        if not self._use_antithetic_pairing(B):
            return x
        half = B // 2
        second = -x[:half] if negate_second_half else x[:half]
        return torch.cat([x[:half], second], dim=0)

    def sample_exploration_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample exploration noise respecting `sign_flip_mode`:
        - `'antithetic_noise'`: SAME `+eps` on both halves -> `mu(+X)+eps` vs `mu(-X)+eps = -(mu(X)-eps)`
          (true Rao-Blackwellized antithetic exploration cancelling first-order noise variance!).
        - `'antithetic_mirror'`: NEGATED `-eps` on second half -> exact mirrored twin `-(mu(X)+eps)`.
        - `'independent'` / disabled: standard independent Gaussian noise across all B envs.
        """
        B = int(shape[0])
        if not self._use_antithetic_pairing(B):
            return torch.randn(shape, dtype=dtype, device=device, generator=generator)
        half_shape = (B // 2,) + tuple(shape[1:])
        eps_half = torch.randn(half_shape, dtype=dtype, device=device, generator=generator)
        if str(self.cfg.sign_flip_mode) == 'antithetic_mirror':
            return torch.cat([eps_half, -eps_half], dim=0)
        return torch.cat([eps_half, eps_half], dim=0)

    def apply_to_step(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        ret1_t: torch.Tensor,
        funding_t: torch.Tensor,
        vol_ref_t: torch.Tensor,
        v6_t: torch.Tensor,
        v_eff_t: torch.Tensor,
        cov_t: torch.Tensor,
        alive_t: torch.Tensor,
        aug_state: dict[str, torch.Tensor],
        *,
        mom18_t: torch.Tensor | None = None,
        mom42_t: torch.Tensor | None = None,
        ret1_obs_abs_t: torch.Tensor | None = None,
        preserve_portfolio_odd_sign: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Apply exact equivariant sign-flip & coherent volatility rescaling to a single rollout step.

        Note on `preserve_portfolio_odd_sign=True`:
          During multi-step rollouts, portfolio odd channels `s_odd[:, :, 40:42]` (`w_prev, dw_prev`)
          are built from the agent's live rollout state, which ALREADY has flipped sign on `sign_b=-1`
          envs! Preserving their sign avoids double-negation and guarantees bit-exact `0.00e+00`
          antithetic trajectory equivariance across all horizon steps `h_step = 0..H-1`.
        """
        if not self.cfg.enabled:
            out = {
                's_odd': s_odd, 's_even': s_even, 'ret1': ret1_t, 'funding': funding_t,
                'vol_ref': vol_ref_t, 'v6': v6_t, 'v_eff': v_eff_t, 'cov': cov_t,
            }
            if mom18_t is not None:
                out['mom18'] = mom18_t
            if mom42_t is not None:
                out['mom42'] = mom42_t
            return out

        sign_b = aug_state['sign_b'].to(s_odd.dtype)         # [B]
        s_bn = aug_state['vol_scale_bn'].to(s_odd.dtype)     # [B, N] strictly > 0
        alive_f = (alive_t > 0.5).to(s_odd.dtype)
        af = alive_f.unsqueeze(-1)
        s_fnd = torch.pow(s_bn, float(self.cfg.funding_vol_exp))

        # Sign-odd transforms (strictly linear/odd in sign_b -> exact 0.00e+00!)
        sb_bn = sign_b.unsqueeze(-1)
        sb_bn1 = sb_bn.unsqueeze(-1)
        so = (s_odd * sb_bn1) * af
        if preserve_portfolio_odd_sign and so.shape[-1] >= 42:
            so = so.clone()
            so[:, :, PORT_ODD_SLICE] = s_odd[:, :, PORT_ODD_SLICE] * af
        ret_aug = torch.clamp(ret1_t * s_bn * sb_bn, -float(self.cfg.ret_clip), float(self.cfg.ret_clip)) * alive_f
        fnd_aug = (funding_t * s_fnd * sb_bn) * alive_f

        # Positive volatility rescaling (strictly sign-even!)
        vref_aug = torch.where(alive_t > 0.5, (vol_ref_t * s_bn).clamp(0.005, 0.50), vol_ref_t)
        v6_aug = torch.where(alive_t > 0.5, (v6_t * s_bn).clamp(0.005, 0.60), v6_t)
        veff_aug = torch.where(alive_t > 0.5, (v_eff_t * s_bn).clamp(0.005, 0.60), v_eff_t)
        # Congruence scaling D * Cov * D preserves exact PSD symmetry
        s_eff = torch.where(alive_t > 0.5, s_bn, torch.ones_like(s_bn))
        cov_aug = cov_t * s_eff.unsqueeze(-1) * s_eff.unsqueeze(-2)

        # Coherently update vol-level sign-even features in s_even (ch2=v_abs, ch3=v_rk, ch20=mkt_turb)
        se = s_even.clone()
        se[:, :, 2] = torch.tanh(torch.log(vref_aug * math.sqrt(float(BARS_PER_YEAR)) / 0.80)) * alive_f
        se[:, :, 3] = sym_even_rank_torch(vref_aug, alive_f)
        n_a = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if ret1_obs_abs_t is not None:
            r_abs_aug = (ret1_obs_abs_t * s_bn * alive_f).sum(dim=-1, keepdim=True) / n_a
            se[:, :, 20] = torch.tanh((r_abs_aug / 0.012) - 1.0).expand_as(alive_f) * alive_f
        else:
            mean_s = (s_bn * alive_f).sum(dim=-1, keepdim=True) / n_a
            turb_base = torch.atanh(se[:, :, 20].clamp(-0.995, 0.995)) + 1.0
            se[:, :, 20] = torch.tanh(turb_base * mean_s - 1.0) * alive_f
        se = se * af

        out = {
            's_odd': so, 's_even': se, 'ret1': ret_aug, 'funding': fnd_aug,
            'vol_ref': vref_aug, 'v6': v6_aug, 'v_eff': veff_aug, 'cov': cov_aug,
        }
        if mom18_t is not None:
            out['mom18'] = (mom18_t * sb_bn) * alive_f
        if mom42_t is not None:
            out['mom42'] = (mom42_t * sb_bn) * alive_f
        return out


# ---------------------------------------------------------------------------
# 3B. Strictly Causal Sign-Even Regime-Balanced Window Sampler
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegimeSamplerConfig:
    """Strictly causal, sign-even regime-balanced rollout-window sampler config."""

    enabled: bool = True
    w_uniform: float = 0.45           # Base uniform coverage across full train fold
    w_stress_trend: float = 0.25      # Extreme bear crashes & violent melt-ups (sign-even |r_ew_42|!)
    w_squeeze_vol: float = 0.30       # High-vol spikes + funding/momentum collision squeezes (sign-even!)
    top_quantile: float = 0.20        # Top 20% bars per stress regime strictly inside train fold
    max_prob_mult: float = 4.0        # Cap p[t] <= max_prob_mult / L_train to avoid regime overfitting

    def to_dict(self) -> dict:
        return asdict(self)


class RegimeBalancedSampler:
    """Computes strictly causal, strictly sign-even start-index sampling weights inside `[train_start, max_start)`.

    Zero validation/test lookahead:
      - Uses ONLY observations at indices `<= t` strictly within `[split.train_start, max_start)`.
      - Verified 0.00e+00 invariant to arbitrary corruption of all data at `>= split.train_end`.
    Zero directional sign bias:
      - Stress score uses `|ew_ret_42|` (symmetric across bear crashes and violent bull melt-ups)
        and `v_ratio_spike + relu(-f42 * mom42)` (strictly sign-even under `X_odd -> -X_odd, ret1 -> -ret1`).
    """

    def __init__(self, cfg: RegimeSamplerConfig | None = None) -> None:
        self.cfg = cfg or RegimeSamplerConfig()

    def build_sampling_probs(
        self,
        bundle: CryptoMarketBundle,
        split: CryptoFoldSplit,
        horizon: int,
    ) -> tuple[np.ndarray, dict]:
        """Return `(probs, diag)` over `t in [min_t_start, max_start)` (exact length `max_start - min_t_start`)."""
        min_t = max(int(split.train_start) + 1, 1)
        max_t = max(min_t + 1, int(split.train_end) - int(horizon) - 2)
        L = max_t - min_t
        if (not self.cfg.enabled) or L <= 16:
            p = np.full(L, 1.0 / float(L), dtype=np.float64)
            return p, {'enabled': False, 'length': L, 'effective_sample_frac': 1.0}

        # Strictly slice <= max_t - 1 (which is strictly < split.train_end!)
        sl = slice(0, max_t)
        alive = np.asarray(bundle.alive[sl], dtype=bool)
        af = alive.astype(np.float64)
        n_a = np.maximum(af.sum(axis=1), 1.0)
        r = np.where(alive, np.nan_to_num(np.asarray(bundle.ret1[sl], dtype=np.float64), nan=0.0), 0.0)
        r_ew = (r * af).sum(axis=1) / n_a  # [max_t]

        # Causal 42-bar trailing |EW cumulative return| / (EW vol * sqrt(42)) — strictly sign-even!
        cs_r = np.concatenate([[0.0], np.cumsum(r_ew)])
        cs_r2 = np.concatenate([[0.0], np.cumsum(r_ew * r_ew)])
        idx = np.arange(max_t)
        w42 = 42
        st = np.maximum(0, idx - w42 + 1)
        cnt = np.maximum((idx - st + 1).astype(np.float64), 1.0)
        sum42 = cs_r[idx + 1] - cs_r[st]
        mean42 = sum42 / cnt
        var42 = np.maximum((cs_r2[idx + 1] - cs_r2[st]) / cnt - mean42 * mean42, 1e-8)
        stress_trend = np.abs(sum42) / (np.sqrt(var42) * np.sqrt(cnt) + 1e-6)  # strictly sign-even!

        # Causal High-Vol + Carry-Momentum Collision Squeeze indicator — strictly sign-even!
        vref = np.maximum(np.asarray(bundle.vol_ref[sl], dtype=np.float64), 0.005)
        v6 = np.maximum(np.asarray(bundle.v6[sl], dtype=np.float64), 0.005)
        vr_xs = (np.maximum(v6 / vref - 1.0, 0.0) * af).sum(axis=1) / n_a
        mom42 = np.asarray(bundle.X_odd[sl, :, 4], dtype=np.float64)
        f42 = np.asarray(bundle.X_odd[sl, :, 21], dtype=np.float64)
        # Funding-momentum collision: (-f42 * mom42) > 0 signals carry-reversal squeeze!
        # Under (-f42, -mom42), product is IDENTICAL -> 0.00e+00 sign-even!
        coll_xs = (np.maximum(-(f42 * mom42), 0.0) * af).sum(axis=1) / n_a
        mkt_turb = (np.asarray(bundle.X_even[sl, :, 20], dtype=np.float64) * af).sum(axis=1) / n_a

        # Restrict scores strictly to [min_t, max_t)
        s_tr = stress_trend[min_t:max_t]
        s_vr = vr_xs[min_t:max_t]
        s_cl = coll_xs[min_t:max_t]
        s_tb = mkt_turb[min_t:max_t]

        def _robust_z(v: np.ndarray) -> np.ndarray:
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med))) + 1e-6
            return (v - med) / (1.4826 * mad)

        squeeze_vol_score = 0.45 * _robust_z(s_vr) + 0.35 * _robust_z(s_cl) + 0.20 * _robust_z(s_tb)

        q = float(np.clip(1.0 - self.cfg.top_quantile, 0.50, 0.95))
        m_stress = s_tr >= float(np.quantile(s_tr, q))
        m_squeeze = squeeze_vol_score >= float(np.quantile(squeeze_vol_score, q))

        p_u = np.full(L, 1.0 / float(L), dtype=np.float64)
        p_st = m_stress.astype(np.float64) / max(float(m_stress.sum()), 1.0)
        p_sq = m_squeeze.astype(np.float64) / max(float(m_squeeze.sum()), 1.0)

        w_u = max(float(self.cfg.w_uniform), 0.0)
        w_st = max(float(self.cfg.w_stress_trend), 0.0)
        w_sq = max(float(self.cfg.w_squeeze_vol), 0.0)
        w_tot = max(w_u + w_st + w_sq, 1e-8)
        p = (w_u * p_u + w_st * p_st + w_sq * p_sq) / w_tot

        # Probability cap + exact simplex renormalization
        cap = float(self.cfg.max_prob_mult) / float(L)
        for _ in range(8):
            p = np.clip(p, 0.0, cap)
            p = p / max(float(p.sum()), 1e-12)

        eff_n = float(1.0 / max(float(np.sum(p * p)), 1e-12))
        diag = {
            'enabled': True,
            'length': L,
            'min_t_start': min_t,
            'max_start': max_t,
            'stress_bar_frac': round(float(m_stress.mean()), 4),
            'squeeze_bar_frac': round(float(m_squeeze.mean()), 4),
            'overlap_bar_frac': round(float((m_stress & m_squeeze).mean()), 4),
            'effective_sample_frac': round(eff_n / float(L), 4),
            'max_prob_ratio': round(float(p.max() * L), 4),
            'stress_prob_mass': round(float(p[m_stress].sum()), 4),
            'squeeze_prob_mass': round(float(p[m_squeeze].sum()), 4),
        }
        return p, diag

    def sample_starts_torch(
        self,
        probs_t: torch.Tensor,
        min_t_start: int,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw `batch_size` rollout start indices on GPU/CPU with zero host sync."""
        offsets = torch.multinomial(probs_t, num_samples=int(batch_size), replacement=True, generator=generator)
        return offsets + int(min_t_start)


# ---------------------------------------------------------------------------
# 4. Weight-Space Generalization Regularizers (EMA/SWA, Spectral Decay, Sharpness)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WeightSpaceRegConfig:
    """Config for weight-space generalization: EMA/SWA averaging + active spectral & ortho decay + L2."""

    ema_decay: float = 0.88
    ema_start_frac: float = 0.55          # Start EMA accumulation after 55% of iters (avoids early init drag!)
    swa_tail_frac: float = 0.35           # Final 35% iters for uniform SWA tail
    blend_ema_weight: float = 0.50        # Final checkpoint = blend_ema * EMA + (1 - blend_ema) * SWA
    spectral_penalty_coef: float = 0.0080 # Active hinge penalty on top singular value sigma_1(W)
    spectral_target_odd: float = 1.05     # Tight Lipschitz cap right above 0.80 ortho init on odd core!
    spectral_target_even: float = 1.25    # Smooth FiLM / even encoder cap
    spectral_target_router: float = 1.55  # Tight cap right above 1.50 router ortho init!
    spectral_power_iters: int = 2
    ortho_decorr_coef: float = 0.0025     # Soft column/row cosine decorrelation on odd encoders (anti rank-1 collapse!)
    l2_init_anchor_coef: float = 0.0002   # Gentle proximal L2 anchor toward ortho init (anti-drift)
    spectral_relative_to_init: bool = False  # If True, cap = max(target, init_sigma1 * spectral_init_margin)
    spectral_init_margin: float = 1.08    # Allows natural learning while capping spectral blowup!

    def to_dict(self) -> dict:
        return asdict(self)


class EMACheckpointAverager:
    """Dual EMA + Late-Tail SWA weight-space averager preserving 0.00e+00 FP32 equivariance."""

    def __init__(self, total_iters: int, cfg: WeightSpaceRegConfig | None = None) -> None:
        self.total_iters = max(int(total_iters), 1)
        self.cfg = cfg or WeightSpaceRegConfig()
        self.ema_start_it = int(math.floor(self.total_iters * float(self.cfg.ema_start_frac)))
        self.swa_start_it = int(math.floor(self.total_iters * (1.0 - float(self.cfg.swa_tail_frac))))
        self._ema_sd: dict[str, torch.Tensor] | None = None
        self._swa_acc: dict[str, torch.Tensor] | None = None
        self.ema_steps: int = 0
        self.swa_steps: int = 0

    @torch.no_grad()
    def update(self, model: nn.Module, iteration: int) -> None:
        sd = model.state_dict()
        it = int(iteration)
        if it >= self.ema_start_it:
            d = float(self.cfg.ema_decay)
            if self._ema_sd is None:
                self._ema_sd = {k: v.detach().float().clone() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    self._ema_sd[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            self.ema_steps += 1
        if it >= self.swa_start_it:
            if self._swa_acc is None:
                self._swa_acc = {k: v.detach().float().clone() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    self._swa_acc[k].add_(v.detach().float())
            self.swa_steps += 1

    @torch.no_grad()
    def get_averaged_state_dict(
        self,
        model: nn.Module,
        *,
        mode: str = 'blend',  # 'blend', 'ema', or 'swa'
    ) -> dict[str, torch.Tensor]:
        base = model.state_dict()
        dtypes = {k: v.dtype for k, v in base.items()}
        ema_ok = self._ema_sd is not None and self.ema_steps > 0
        swa_ok = self._swa_acc is not None and self.swa_steps > 0
        if mode == 'ema' and ema_ok:
            return {k: self._ema_sd[k].to(dtype=dtypes[k]) for k in base}
        if mode == 'swa' and swa_ok:
            inv_n = 1.0 / float(self.swa_steps)
            return {k: (self._swa_acc[k] * inv_n).to(dtype=dtypes[k]) for k in base}
        if ema_ok and swa_ok:
            w_e = float(np.clip(self.cfg.blend_ema_weight, 0.0, 1.0))
            inv_n = 1.0 / float(self.swa_steps)
            return {
                k: (w_e * self._ema_sd[k] + (1.0 - w_e) * (self._swa_acc[k] * inv_n)).to(dtype=dtypes[k])
                for k in base
            }
        if swa_ok:
            inv_n = 1.0 / float(self.swa_steps)
            return {k: (self._swa_acc[k] * inv_n).to(dtype=dtypes[k]) for k in base}
        if ema_ok:
            return {k: self._ema_sd[k].to(dtype=dtypes[k]) for k in base}
        return {k: v.detach().clone() for k, v in base.items()}

    @torch.no_grad()
    def apply_to(self, model: nn.Module, *, mode: str = 'blend') -> dict[str, float | int | str]:
        sd = self.get_averaged_state_dict(model, mode=mode)
        model.load_state_dict(sd)
        return {
            'mode': mode,
            'ema_steps': self.ema_steps,
            'swa_steps': self.swa_steps,
            'blend_ema_weight': float(self.cfg.blend_ema_weight),
        }


def _top_singular_value_power_iter(
    weight: torch.Tensor,
    *,
    n_iters: int = 2,
    u_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable top singular value estimate via deterministic power iteration (no grad through u,v)."""
    m, n = weight.shape
    with torch.no_grad():
        if u_init is not None and u_init.shape == (m,) and u_init.device == weight.device:
            u = u_init / u_init.norm().clamp(min=1e-12)
        else:
            # Deterministic canonical init (1/sqrt(m), ...) avoids RNG drift across ranks/seeds!
            u = torch.linspace(0.5, 1.5, m, dtype=weight.dtype, device=weight.device)
            u = u / u.norm().clamp(min=1e-12)
        for _ in range(max(int(n_iters), 1)):
            v = torch.mv(weight.t(), u)
            v = v / v.norm().clamp(min=1e-12)
            u = torch.mv(weight, v)
            u = u / u.norm().clamp(min=1e-12)
    # Differentiable Rayleigh quotient sigma_1 = u^T W v
    sigma = torch.dot(u, torch.mv(weight, v))
    return sigma, u.detach()


class SpectralWeightDecayRegularizer:
    """Stateful differentiable spectral-norm hinge decay + optional L2-to-init proximal anchor."""

    def __init__(self, model: nn.Module, cfg: WeightSpaceRegConfig | None = None) -> None:
        self.cfg = cfg or WeightSpaceRegConfig()
        self._u_cache: dict[str, torch.Tensor] = {}
        self._init_params: dict[str, torch.Tensor] = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self._init_sigma1: dict[str, float] = {}
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, nn.Linear) and mod.weight.ndim == 2:
                    w = mod.weight.detach()
                    if min(w.shape) < 2:
                        s0 = float(torch.sqrt((w * w).sum() + 1e-12).item())
                    else:
                        s_t, _ = _top_singular_value_power_iter(w, n_iters=max(int(self.cfg.spectral_power_iters), 4))
                        s0 = float(s_t.item())
                    self._init_sigma1[name] = s0

    def _target_for_name(self, name: str) -> float:
        if any(tok in name for tok in ('router.',)):
            base = float(self.cfg.spectral_target_router)
        elif any(tok in name for tok in ('enc_price', 'enc_carry', 'enc_crowd', 'odd_mid', 'mu_head', 'mu_skip', 'inert_odd')):
            base = float(self.cfg.spectral_target_odd)
        else:
            base = float(self.cfg.spectral_target_even)
        if bool(self.cfg.spectral_relative_to_init) and name in self._init_sigma1:
            return max(base, float(self._init_sigma1[name]) * float(self.cfg.spectral_init_margin))
        return base

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Compute differentiable `L_spec + L_l2_init` scalar penalty."""
        dev = next(model.parameters()).device
        spec_acc = torch.tensor(0.0, device=dev)
        n_mat = 0
        if float(self.cfg.spectral_penalty_coef) > 0.0:
            for name, mod in model.named_modules():
                if isinstance(mod, nn.Linear) and mod.weight.ndim == 2:
                    w = mod.weight
                    if min(w.shape) < 2:
                        # 1xD vector (e.g. mu_head): exact L2 norm == singular value!
                        sig = torch.sqrt((w * w).sum() + 1e-12)
                    else:
                        sig, u_new = _top_singular_value_power_iter(
                            w, n_iters=self.cfg.spectral_power_iters, u_init=self._u_cache.get(name)
                        )
                        self._u_cache[name] = u_new
                    cap = self._target_for_name(name)
                    excess = torch.relu(sig - cap)
                    spec_acc = spec_acc + excess * excess
                    n_mat += 1
            if n_mat > 0:
                spec_acc = float(self.cfg.spectral_penalty_coef) * (spec_acc / float(n_mat))

        l2_acc = torch.tensor(0.0, device=dev)
        if float(self.cfg.l2_init_anchor_coef) > 0.0:
            n_el = 0
            for name, p in model.named_parameters():
                if p.requires_grad and name in self._init_params:
                    d = p - self._init_params[name].to(device=p.device, dtype=p.dtype)
                    l2_acc = l2_acc + (d * d).sum()
                    n_el += p.numel()
            if n_el > 0:
                l2_acc = float(self.cfg.l2_init_anchor_coef) * (l2_acc / float(n_el))

        # Soft cosine orthogonality penalty on odd alpha encoders (prevents rank-1 coin/factor collapse!)
        ortho_acc = torch.tensor(0.0, device=dev)
        if float(self.cfg.ortho_decorr_coef) > 0.0:
            n_o = 0
            for name, mod in model.named_modules():
                if isinstance(mod, nn.Linear) and mod.weight.ndim == 2 and any(
                    tok in name for tok in ('enc_price', 'enc_carry', 'enc_crowd', 'odd_mid')
                ):
                    w = mod.weight
                    m_r, n_c = w.shape
                    if min(m_r, n_c) >= 2:
                        # Normalize along the longer dimension so Gram matrix is [k, k] with k = min(m_r, n_c)
                        mat = w if m_r <= n_c else w.t()  # [k, d]
                        k = mat.shape[0]
                        u = mat / mat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        gram = u @ u.t()
                        eye = torch.eye(k, dtype=w.dtype, device=dev)
                        off = (gram - eye) * (1.0 - eye)
                        ortho_acc = ortho_acc + (off * off).sum() / float(k * (k - 1))
                        n_o += 1
            if n_o > 0:
                ortho_acc = float(self.cfg.ortho_decorr_coef) * (ortho_acc / float(n_o))

        return spec_acc + l2_acc + ortho_acc


@torch.no_grad()
def compute_weight_spectral_stats(model: nn.Module) -> dict:
    """Audit exact SVD top singular value, stable rank (||W||_F^2 / sigma_1^2), and L2 norm."""
    sigmas, sranks, norms = [], [], []
    per_layer = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.ndim == 2:
            w = mod.weight.detach().float()
            sv = torch.linalg.svdvals(w)
            s1 = float(sv[0].item()) if sv.numel() > 0 else 0.0
            frob2 = float((w * w).sum().item())
            srank = frob2 / max(s1 * s1, 1e-12)
            sigmas.append(s1)
            sranks.append(srank)
            norms.append(math.sqrt(frob2))
            per_layer[name] = {'sigma1': round(s1, 4), 'stable_rank': round(srank, 3), 'frob': round(math.sqrt(frob2), 4)}
    return {
        'n_linear_layers': len(sigmas),
        'max_sigma1': round(max(sigmas), 4) if sigmas else 0.0,
        'mean_sigma1': round(float(np.mean(sigmas)), 4) if sigmas else 0.0,
        'min_stable_rank': round(min(sranks), 3) if sranks else 0.0,
        'mean_stable_rank': round(float(np.mean(sranks)), 3) if sranks else 0.0,
        'total_l2_norm': round(math.sqrt(sum(n * n for n in norms)), 4) if norms else 0.0,
        'per_layer': per_layer,
    }


@torch.no_grad()
def compute_loss_landscape_sharpness(
    actor: StreamNormSimplexV15Actor,
    eval_env: FastV15CryptoEnv,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    shac_cfg: CVaRSHACConfigV15,
    reward_cfg: RewardConfigV15,
    *,
    rhos: tuple[float, ...] = (0.01, 0.025, 0.05),
    n_directions: int = 4,
    seed: int = 404,
    max_val_bars: int = 360,
) -> dict:
    """Filter-normalized PAC-Bayes / SAM validation loss-landscape sharpness diagnostic.

    Evaluates strictly inside double-purged `[val_start, val_end - 1)` (ZERO test leakage!).
    Measures how smoothly validation objective `J`, `sr2`, and portfolio weights `w` behave under
    relative weight perturbations `||d_l||_F = rho * ||W_l||_F`.
    """
    enforce_exact_fp32_cuda_v14()
    actor.eval()
    val_t0 = int(split.val_start)
    val_t1 = int(split.val_end) - 1
    if max_val_bars > 0 and (val_t1 - val_t0) > int(max_val_bars):
        # Take the most recent strictly purged sub-window ending at val_end - 1
        val_t0 = val_t1 - int(max_val_bars)
    val_end_eff = val_t1 + 1

    w_base, _ = deterministic_rollout_v15_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=shac_cfg)
    vm_base = eval_val_r6_metrics_batch(
        w_base[None, :, :], eval_bundle, val_t0, val_end_eff,
        fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
        funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
        target_vol_ann=reward_cfg.target_vol_ann,
    )
    j_base = float(vm_base['J'][0])
    sr2_base = float(vm_base['sr2'][0])
    w_base_l1 = max(float(np.abs(w_base).mean()), 1e-8)

    orig_sd = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    dev = next(actor.parameters()).device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    # Pre-sample unit filter-normalized directions so rhos share exact ray geometry
    unit_dirs: list[dict[str, torch.Tensor]] = []
    for _ in range(max(int(n_directions), 1)):
        d_map: dict[str, torch.Tensor] = {}
        for name, p in actor.named_parameters():
            if not p.requires_grad:
                continue
            noise = torch.randn(p.shape, dtype=p.dtype, device=dev, generator=gen)
            if p.ndim >= 2:
                # Filter-wise (row-wise) normalization preserves per-neuron scale!
                p_n = p.detach().norm(dim=tuple(range(1, p.ndim)), keepdim=True).clamp(min=1e-8)
                n_n = noise.norm(dim=tuple(range(1, p.ndim)), keepdim=True).clamp(min=1e-8)
                d_map[name] = noise * (p_n / n_n)
            else:
                p_n = p.detach().norm().clamp(min=1e-8)
                n_n = noise.norm().clamp(min=1e-8)
                d_map[name] = noise * (p_n / n_n)
        unit_dirs.append(d_map)

    by_rho: dict[str, dict] = {}
    try:
        for rho in rhos:
            r_f = float(rho)
            j_drops, sr2_drops, w_drifts = [], [], []
            for d_map in unit_dirs:
                pert_sd = {
                    k: (orig_sd[k] + r_f * d_map[k]) if k in d_map else orig_sd[k]
                    for k in orig_sd
                }
                actor.load_state_dict(pert_sd)
                wp, _ = deterministic_rollout_v15_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=shac_cfg)
                vmp = eval_val_r6_metrics_batch(
                    wp[None, :, :], eval_bundle, val_t0, val_end_eff,
                    fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
                    funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
                    target_vol_ann=reward_cfg.target_vol_ann,
                )
                j_drops.append(j_base - float(vmp['J'][0]))
                sr2_drops.append(sr2_base - float(vmp['sr2'][0]))
                w_drifts.append(float(np.abs(wp - w_base).mean()) / w_base_l1)
            by_rho[f'rho_{r_f:.3f}'] = {
                'j_sharpness_mean': round(float(np.mean(j_drops)), 5),
                'j_sharpness_worst': round(float(np.max(j_drops)), 5),
                'sr2_sharpness_mean': round(float(np.mean(sr2_drops)), 5),
                'sr2_sharpness_worst': round(float(np.max(sr2_drops)), 5),
                'weight_rel_l1_drift_mean': round(float(np.mean(w_drifts)), 5),
            }
    finally:
        actor.load_state_dict(orig_sd)

    return {
        'val_t0': val_t0,
        'val_t1': val_t1,
        'val_bars': val_t1 - val_t0,
        'base_J': round(j_base, 5),
        'base_sr2': round(sr2_base, 5),
        'n_directions': len(unit_dirs),
        'by_rho': by_rho,
    }


# ---------------------------------------------------------------------------
# 4B. Cross-Universe V-REx Sub-Universe Invariant Risk Regularizer (Opt-04 R4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrossUniverseVRExConfig:
    """Differentiable V-REx penalty across K random disjoint coin groups inside every rollout.

    Penalizes excess PnL variance across K random disjoint coin partitions `G_{b,1..K}`, forcing
    the policy to earn consistent risk-adjusted alpha across ALL coin subsets rather than relying
    on 1-2 lucky anchor coins (e.g., TRX/XRP/ETH). Zero extra forward passes; 0.00e+00 sign-even!
    """

    enabled: bool = True
    n_groups: int = 4                 # Split surviving coins into K=4 balanced disjoint random groups
    beta_vrex_coin: float = 0.035     # Penalty weight on cross-group return variance (scaled by target vol)
    beta_worst_group: float = 0.025   # Soft downside penalty on worst coin-group cumulative return

    def to_dict(self) -> dict:
        return asdict(self)


class CrossUniverseVRExRegularizer:
    """Computes differentiable, bit-exact 0.00e+00 sign-even coin-group V-REx risk disparity."""

    def __init__(self, cfg: CrossUniverseVRExConfig | None = None) -> None:
        self.cfg = cfg or CrossUniverseVRExConfig()

    def sample_group_masks(
        self,
        alive_ref: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Partition surviving coins of each env into `K` balanced disjoint random groups `[B, K, N]`."""
        B, N = alive_ref.shape
        K = max(int(self.cfg.n_groups), 2)
        dev = alive_ref.device
        if not self.cfg.enabled:
            return torch.zeros((B, K, N), dtype=torch.float32, device=dev)
        alive_b = alive_ref > 0.5
        # Uniform random permutation of coins (zero coin-index bias, exact permutation invariance!)
        scores = torch.where(alive_b, torch.rand((B, N), device=dev, generator=generator), torch.full((B, N), -1.0, device=dev))
        order = torch.argsort(scores, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        ar = torch.arange(N, device=dev).unsqueeze(0).expand(B, N)
        ranks.scatter_(1, order, ar)
        group_ids = ranks % K  # Balanced round-robin partition across surviving coins!
        k_ar = torch.arange(K, device=dev).view(1, K, 1)
        masks = ((group_ids.unsqueeze(1) == k_ar) & alive_b.unsqueeze(1)).to(torch.float32)  # [B, K, N]
        return masks

    def step_coin_net_pnl(
        self,
        w_exec: torch.Tensor,
        w_prev: torch.Tensor,
        ret1_t: torch.Tensor,
        funding_t: torch.Tensor,
        vol_ref_t: torch.Tensor,
        alive_t: torch.Tensor,
        *,
        fee_rate: float = 0.0004,
        impact_coef: float = 0.025,
        funding_reward_mult: float = 0.85,
        cost_mult_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable per-coin net return `[B, N]` (strictly 0.00e+00 sign-even in (-w, -r, -f))."""
        alive_f = (alive_t > 0.5).to(w_exec.dtype)
        dw = torch.abs(w_exec - w_prev) * alive_f
        raw_f = -w_exec * funding_t
        f_eff = float(funding_reward_mult) * torch.relu(raw_f) - torch.relu(-raw_f)
        cm = cost_mult_b.unsqueeze(-1) if cost_mult_b is not None else 1.0
        c_coin = (float(fee_rate) * dw + float(impact_coef) * vol_ref_t * torch.pow(dw + 1e-12, 1.5)) * cm
        return (w_exec * ret1_t + f_eff - c_coin) * alive_f

    def episode_penalty(
        self,
        cum_coin_pnl: torch.Tensor,
        group_masks: torch.Tensor,
        *,
        target_vol_ann: float = 0.14,
        horizon: int = 24,
    ) -> torch.Tensor:
        """Compute scalar differentiable V-REx coin-group variance + worst-group downside penalty.

        Args:
            cum_coin_pnl: `[B, N]` discounted cumulative per-coin net PnL across the rollout.
            group_masks: `[B, K, N]` disjoint coin-group masks.
        """
        if not self.cfg.enabled:
            return cum_coin_pnl.sum() * 0.0
        K = int(group_masks.shape[1])
        # Group PnL scaled up by K so each group is on portfolio-equivalent scale, normalized by horizon vol
        h_vol = (float(target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))) * math.sqrt(max(float(horizon), 1.0))
        grp_cnt = group_masks.sum(dim=-1)  # [B, K]
        valid_g = (grp_cnt >= 1.0).to(cum_coin_pnl.dtype)
        n_valid = valid_g.sum(dim=-1, keepdim=True).clamp(min=1.0)
        grp_pnl = (torch.einsum('bkn,bn->bk', group_masks, cum_coin_pnl) * float(K)) / max(h_vol, 1e-6)
        grp_pnl = grp_pnl * valid_g

        g_mean = grp_pnl.sum(dim=-1, keepdim=True) / n_valid
        diff = (grp_pnl - g_mean) * valid_g
        g_var = (diff * diff).sum(dim=-1) / n_valid.squeeze(-1)  # [B]
        # Smooth Huber-like saturation on extreme variance so single outliers never explode gradients
        var_pen = float(self.cfg.beta_vrex_coin) * torch.mean(g_var / (1.0 + 0.10 * g_var.detach()))

        worst_g = torch.min(torch.where(valid_g > 0.5, grp_pnl, torch.full_like(grp_pnl, 1e6)), dim=-1).values
        worst_pen = float(self.cfg.beta_worst_group) * torch.mean(torch.relu(-worst_g))
        return var_pen + worst_pen


# ---------------------------------------------------------------------------
# 5. Legal Cross-Universe Sub-Universe Bundle Builder (e.g., u60 \ u16!)
# ---------------------------------------------------------------------------

def _odd_rank_np_exact(arr: np.ndarray, alive: np.ndarray, *, scale_mode: str = 'core_env') -> np.ndarray:
    """Bit-exact 0.00e+00 sign-odd & permutation-equivariant pairwise cross-sectional rank [T, N]."""
    T, N = arr.shape
    a = np.asarray(arr, dtype=np.float64)
    al = np.asarray(alive, dtype=bool)
    out = np.zeros((T, N), dtype=np.float32)
    chunk = 1024
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        ac = a[s:e]
        alc = al[s:e]
        pair = alc[:, :, None] & alc[:, None, :]
        gt = ((ac[:, :, None] > ac[:, None, :]) & pair).sum(axis=-1, dtype=np.int32)
        lt = ((ac[:, :, None] < ac[:, None, :]) & pair).sum(axis=-1, dtype=np.int32)
        cnt = alc.sum(axis=1, keepdims=True).astype(np.float64)
        valid = alc & (cnt >= 2.0)
        denom = np.maximum(cnt, 1.0) if scale_mode == 'core_env' else np.maximum(cnt - 1.0, 1.0)
        out[s:e] = np.where(valid, (gt - lt).astype(np.float64) / denom, 0.0).astype(np.float32)
    return out


def build_subuniverse_bundle(
    source_bundle: CryptoMarketBundle,
    coin_indices: Iterable[int],
    *,
    recompute_cov: bool = True,
) -> CryptoMarketBundle:
    """Build a strictly causal, self-contained `CryptoMarketBundle` for any coin subset of `source_bundle`.

    Recomputes ALL cross-sectional ranks (10 `X_odd` + 3 `X_even`), cross-sectional broadcasts
    (`breadth`, `disp_m42`, `disp_f42`, `mkt_turb`, `frac_alive`), and `cov_shrunk` strictly within
    the selected coin subset — eliminating all rank staleness and enabling 100% legal
    Leave-Universe-Out generalization tests on `u60 \\ u16` strictly within `<= 2026-09-01`!

    If `BTCUSDT` is not inside `coin_indices`, `btc_idx` defaults to `0` (index 0 of the subset)
    while `X_odd[:,:,10..13]` and `btc_beta` retain the causal source values (and V15/V17's EW
    market beta `compute_causal_ew_mkt_beta_panel` is 100% independent of `btc_idx`).
    """
    idx = [int(i) for i in coin_indices]
    if len(idx) < 2:
        raise ValueError('Sub-universe must contain at least 2 coins')
    syms = [source_bundle.symbols[i] for i in idx]
    btc_idx = syms.index('BTCUSDT') if 'BTCUSDT' in syms else 0

    alive = np.asarray(source_bundle.alive[:, idx], dtype=bool).copy()
    ret1 = np.asarray(source_bundle.ret1[:, idx], dtype=np.float32).copy()
    funding = np.asarray(source_bundle.funding[:, idx], dtype=np.float32).copy()
    vol_ref = np.asarray(source_bundle.vol_ref[:, idx], dtype=np.float32).copy()
    v6 = np.asarray(source_bundle.v6[:, idx], dtype=np.float32).copy()
    btc_beta = np.asarray(source_bundle.btc_beta[:, idx], dtype=np.float32).copy()
    X_odd = np.asarray(source_bundle.X_odd[:, idx, :], dtype=np.float32).copy()
    X_even = np.asarray(source_bundle.X_even[:, idx, :], dtype=np.float32).copy()
    T, N = alive.shape

    # If BTCUSDT is absent, recompute causal 126-bar rolling beta & 42-bar corr vs anchor coin btc_idx=0
    # so downstream compute_derived_physics_v15_panels is 100% physically self-consistent & causal!
    if 'BTCUSDT' not in syms:
        r64 = np.where(alive, np.nan_to_num(ret1.astype(np.float64), nan=0.0), 0.0)
        af_b = alive.astype(np.float64)
        ra = r64[:, btc_idx : btc_idx + 1]
        aa = af_b[:, btc_idx : btc_idx + 1]
        both = af_b * aa
        cs_n = np.vstack([np.zeros((1, N)), np.cumsum(both, axis=0)])
        cs_r = np.vstack([np.zeros((1, N)), np.cumsum(r64 * both, axis=0)])
        cs_a = np.vstack([np.zeros((1, N)), np.cumsum(ra * both, axis=0)])
        cs_ra = np.vstack([np.zeros((1, N)), np.cumsum(r64 * ra * both, axis=0)])
        cs_a2 = np.vstack([np.zeros((1, N)), np.cumsum((ra * ra) * both, axis=0)])
        cs_r2 = np.vstack([np.zeros((1, N)), np.cumsum((r64 * r64) * both, axis=0)])
        t_ar = np.arange(T)
        # 126-bar beta
        st126 = np.maximum(0, t_ar - 126 + 1)
        cnt126 = np.maximum(cs_n[t_ar + 1] - cs_n[st126], 1.0)
        mr126 = (cs_r[t_ar + 1] - cs_r[st126]) / cnt126
        ma126 = (cs_a[t_ar + 1] - cs_a[st126]) / cnt126
        cov126 = (cs_ra[t_ar + 1] - cs_ra[st126]) / cnt126 - mr126 * ma126
        var_a126 = np.maximum((cs_a2[t_ar + 1] - cs_a2[st126]) / cnt126 - ma126 * ma126, 1e-6)
        beta_new = np.clip(cov126 / var_a126, -2.0, 4.0)
        beta_new = np.where(alive & (cnt126 >= 24.0), beta_new, np.where(alive, 1.0, 1.0))
        beta_new[:, btc_idx] = 1.0
        btc_beta = beta_new.astype(np.float32)
        X_even[:, :, 17] = np.where(alive, np.tanh((beta_new - 1.0) / 1.0), 0.0).astype(np.float32)
        # 42-bar corr vs anchor
        st42 = np.maximum(0, t_ar - 42 + 1)
        cnt42 = np.maximum(cs_n[t_ar + 1] - cs_n[st42], 1.0)
        mr42 = (cs_r[t_ar + 1] - cs_r[st42]) / cnt42
        ma42 = (cs_a[t_ar + 1] - cs_a[st42]) / cnt42
        cov42 = (cs_ra[t_ar + 1] - cs_ra[st42]) / cnt42 - mr42 * ma42
        vr42 = np.maximum((cs_r2[t_ar + 1] - cs_r2[st42]) / cnt42 - mr42 * mr42, 1e-10)
        va42 = np.maximum((cs_a2[t_ar + 1] - cs_a2[st42]) / cnt42 - ma42 * ma42, 1e-10)
        corr42 = np.clip(cov42 / np.sqrt(vr42 * va42), -1.0, 1.0)
        X_even[:, :, 16] = np.where(alive & (cnt42 >= 18.0), corr42, np.where(alive, 0.5, 0.0)).astype(np.float32)
        # ch39: anchor trend broadcast (strictly sign-odd!)
        X_odd[:, :, 39] = np.where(alive, np.repeat(X_odd[:, btc_idx : btc_idx + 1, 4], N, axis=1), 0.0).astype(np.float32)

    # Recompute all 10 sign-odd cross-sectional rank channels strictly within the sub-universe
    for tgt_ch, src_ch in ODD_RANK_RECOMPUTE_PAIRS:
        X_odd[:, :, tgt_ch] = _odd_rank_np_exact(X_odd[:, :, src_ch], alive)

    # Recompute ch38 (breadth) strictly within sub-universe (sign-odd)
    af = alive.astype(np.float64)
    n_a = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    breadth = (np.sign(X_odd[:, :, 4].astype(np.float64)) * af).sum(axis=1, keepdims=True) / n_a
    X_odd[:, :, 38] = np.where(alive, np.repeat(breadth, N, axis=1), 0.0).astype(np.float32)

    # Recompute sign-even rank channels (v_rk=3, qv_rk=6, oi_rk=9)
    X_even[:, :, 3] = _odd_rank_np_exact(vol_ref, alive)
    X_even[:, :, 6] = _odd_rank_np_exact(X_even[:, :, 6], alive)
    X_even[:, :, 9] = _odd_rank_np_exact(X_even[:, :, 8], alive)

    # Recompute sign-even cross-sectional dispersion & market turbulence & frac_alive
    def _xs_disp_np(arr: np.ndarray) -> np.ndarray:
        a64 = arr.astype(np.float64)
        m = (a64 * af).sum(axis=1, keepdims=True) / n_a
        d = (a64 - m) * af
        sd = np.sqrt(np.maximum((d * d).sum(axis=1, keepdims=True) / n_a, 0.0))
        return np.where(alive, np.repeat(np.tanh((sd - 0.30) * 2.0), N, axis=1), 0.0).astype(np.float32)

    X_even[:, :, 14] = _xs_disp_np(X_odd[:, :, 4])
    X_even[:, :, 15] = _xs_disp_np(X_odd[:, :, 21])
    r_abs_m = (np.abs(ret1.astype(np.float64)) * af).sum(axis=1, keepdims=True) / n_a
    X_even[:, :, 20] = np.where(alive, np.repeat(np.tanh((r_abs_m / 0.012) - 1.0), N, axis=1), 0.0).astype(np.float32)
    X_even[:, :, 23] = np.where(alive, np.repeat(af.sum(axis=1, keepdims=True) / float(N), N, axis=1), 0.0).astype(np.float32)

    # Zero dead coins explicitly
    X_odd = np.where(alive[:, :, None], X_odd, 0.0).astype(np.float32)
    X_even = np.where(alive[:, :, None], X_even, 0.0).astype(np.float32)

    if recompute_cov:
        cov_shrunk = _rolling_shrunk_cov(np.where(alive, ret1.astype(np.float64), np.nan), window=42, shrink=0.35, var_floor=0.005 ** 2)
    else:
        cov_shrunk = np.asarray(source_bundle.cov_shrunk[:, idx, :][:, :, idx], dtype=np.float32).copy()

    sha = _bundle_sha256(source_bundle.timestamps, syms, ret1, funding, X_odd, X_even)
    return CryptoMarketBundle(
        timestamps=source_bundle.timestamps,
        symbols=syms,
        btc_idx=btc_idx,
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        btc_beta=btc_beta,
        cov_shrunk=cov_shrunk,
        X_odd=X_odd,
        X_even=X_even,
        data_sha256=sha,
    )


def build_oi_lsr_ablated_bundle(source_bundle: CryptoMarketBundle) -> CryptoMarketBundle:
    """Create a strictly causal OI/LSR-ablated copy of `source_bundle` to test graceful modality degradation.

    Zeroes all market OI & LSR channels (`X_odd[:, :, 30..34]` and `X_even[:, :, 7..9, 13]`) so that
    downstream `compute_derived_physics_v15_panels` naturally emits `rk_ls_glob_e42=0`, `f_oi_coll=0`,
    `lsr_avail=0`, `oi_avail=0`, matching real-world newly-listed coins lacking OI/LSR history!
    """
    xo = np.asarray(source_bundle.X_odd, dtype=np.float32).copy()
    xe = np.asarray(source_bundle.X_even, dtype=np.float32).copy()
    xo[:, :, [30, 31, 32, 33, 34]] = 0.0
    xe[:, :, [7, 8, 9, 13]] = 0.0
    sha = _bundle_sha256(source_bundle.timestamps, source_bundle.symbols, source_bundle.ret1, source_bundle.funding, xo, xe)
    return CryptoMarketBundle(
        timestamps=source_bundle.timestamps,
        symbols=list(source_bundle.symbols),
        btc_idx=int(source_bundle.btc_idx),
        alive=source_bundle.alive.copy(),
        ret1=source_bundle.ret1.copy(),
        funding=source_bundle.funding.copy(),
        vol_ref=source_bundle.vol_ref.copy(),
        v6=source_bundle.v6.copy(),
        btc_beta=source_bundle.btc_beta.copy(),
        cov_shrunk=source_bundle.cov_shrunk.copy(),
        X_odd=xo,
        X_even=xe,
        data_sha256=sha,
    )


# ---------------------------------------------------------------------------
# 6. Unified V17 Generalization Config & Training Step Coordinator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V17GeneralizationConfig:
    """Unified drop-in generalization recipe for V17 CVaR-SHAC training."""

    sub_universe: SubUniverseDropoutConfig = SubUniverseDropoutConfig()
    modality_drop: StructuredModalityDropoutConfig = StructuredModalityDropoutConfig()
    equivariant_aug: EquivariantAugConfig = EquivariantAugConfig()
    regime_sampler: RegimeSamplerConfig = RegimeSamplerConfig()
    weight_reg: WeightSpaceRegConfig = WeightSpaceRegConfig()
    vrex_coin: CrossUniverseVRExConfig = CrossUniverseVRExConfig()

    def to_dict(self) -> dict:
        return {
            'sub_universe': self.sub_universe.to_dict(),
            'modality_drop': self.modality_drop.to_dict(),
            'equivariant_aug': self.equivariant_aug.to_dict(),
            'regime_sampler': self.regime_sampler.to_dict(),
            'weight_reg': self.weight_reg.to_dict(),
            'vrex_coin': self.vrex_coin.to_dict(),
        }


class V17GeneralizationPipeline:
    """Drop-in coordinator combining all 5 anti-overfit / cross-universe modules cleanly per rollout."""

    def __init__(self, actor: nn.Module, total_iters: int, cfg: V17GeneralizationConfig | None = None) -> None:
        self.cfg = cfg or V17GeneralizationConfig()
        self.sub_drop = SubUniverseCoinDropout(self.cfg.sub_universe)
        self.mod_drop = StructuredModalityDropout(self.cfg.modality_drop)
        self.aug = EquivariantAugmenter(self.cfg.equivariant_aug)
        self.sampler = RegimeBalancedSampler(self.cfg.regime_sampler)
        self.ema_swa = EMACheckpointAverager(total_iters=total_iters, cfg=self.cfg.weight_reg)
        self.spec_reg = SpectralWeightDecayRegularizer(actor, cfg=self.cfg.weight_reg)
        self.vrex = CrossUniverseVRExRegularizer(self.cfg.vrex_coin)

    def prepare_fold_sampler(
        self,
        train_bundle: CryptoMarketBundle,
        split: CryptoFoldSplit,
        horizon: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int, dict]:
        probs_np, diag = self.sampler.build_sampling_probs(train_bundle, split, horizon)
        probs_t = torch.from_numpy(probs_np.astype(np.float32)).to(device)
        min_t = max(int(split.train_start) + 1, 1)
        return probs_t, min_t, diag

    def begin_episode(
        self,
        train_env: FastV15CryptoEnv,
        probs_t: torch.Tensor,
        min_t_start: int,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
        base_pool_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample rollout starts, sub-universe mask, availability-aware OI/LSR mask, V-REx groups, and aug."""
        dev = train_env.device
        t_starts = self.sampler.sample_starts_torch(probs_t, min_t_start, batch_size, generator=generator)
        t_starts = self.aug.pair_antithetic_tensor(t_starts, negate_second_half=False)

        alive_start = train_env.alive[t_starts].to(torch.float32)
        keep_mask = self.sub_drop.sample_coin_keep_mask(alive_start, generator=generator, base_pool_mask=base_pool_mask)
        keep_mask = self.aug.pair_antithetic_tensor(keep_mask, negate_second_half=False)

        # Pass native lsr_avail (D_even[:, :, 3]) for availability-aware modality dropout!
        native_lsr = train_env.D_even[t_starts, :, 3] if train_env.D_even.shape[-1] > 3 else None
        mod_state = self.mod_drop.sample_modality_state(
            batch_size, train_env.N, dev, generator=generator,
            native_lsr_avail=native_lsr, alive_mask=(alive_start * keep_mask),
        )
        mod_state = {
            k: self.aug.pair_antithetic_tensor(v, negate_second_half=False)
            for k, v in mod_state.items()
        }
        aug_state = self.aug.sample_episode_aug(batch_size, train_env.N, dev, generator=generator)
        vrex_groups = self.vrex.sample_group_masks(alive_start * keep_mask, generator=generator)
        vrex_groups = self.aug.pair_antithetic_tensor(vrex_groups, negate_second_half=False)
        return {
            't_starts': t_starts,
            'keep_mask': keep_mask,
            'crowd_keep_bn': mod_state['crowd_keep_bn'],
            'crowd_scale_bn': mod_state['crowd_scale_bn'],
            'sign_b': aug_state['sign_b'],
            'vol_scale_bn': aug_state['vol_scale_bn'],
            'vrex_groups': vrex_groups,
        }

    def transform_step(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        train_env: FastV15CryptoEnv,
        t_obs: torch.Tensor,
        t_ret: torch.Tensor,
        ep_state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Apply sub-universe rank/mask recomputation -> OI/LSR modality drop -> equivariant aug."""
        alive_orig = train_env.alive[t_obs].to(torch.float32)
        vol_ref_t = train_env.vol_ref[t_obs]
        v6_t = train_env.v6[t_obs]
        v_eff_t = train_env.v_eff[t_obs]
        cov_t = train_env.cov_shrunk[t_obs]
        p_corr_t = train_env.p_corr[t_obs]
        mkt_beta_t = train_env.mkt_beta[t_obs]
        ret1_t = train_env.ret1[t_ret]
        funding_t = train_env.funding[t_ret]
        oi_d42_t = train_env.X_even[t_obs, :, 8]
        mom18_t = train_env.X_odd[t_obs, :, 3]
        mom42_t = train_env.X_odd[t_obs, :, 4]

        # 1. Sub-universe coin dropout + exact causal cross-sectional rank/broadcast/ZCA recomputation
        so, se, alive_sub = self.sub_drop.recompute_subuniverse_obs(
            s_odd, s_even, alive_orig, ep_state['keep_mask'],
            vol_ref=vol_ref_t, mkt_beta=mkt_beta_t,
            ret1_hist_abs=train_env.ret1[t_obs].abs(),
        )
        p_corr_sub, cov_sub, v_eff_sub = self.sub_drop.mask_risk_matrices(
            p_corr_t, cov_t, v_eff_t, vol_ref_t, alive_sub,
        )

        # 2. Structured OI/LSR Crowd Modality Dropout (coherent across s_odd + s_even + oi_d42)
        mod_state = {'crowd_keep_bn': ep_state['crowd_keep_bn'], 'crowd_scale_bn': ep_state['crowd_scale_bn']}
        so, se, oi_d42_mod = self.mod_drop.apply(so, se, mod_state, alive_t=alive_sub, oi_d42_t=oi_d42_t)

        # 3. Equivariant Sign-Flip + Coherent Volatility-Rescaling Augmentation
        aug_state = {'sign_b': ep_state['sign_b'], 'vol_scale_bn': ep_state['vol_scale_bn']}
        step_aug = self.aug.apply_to_step(
            so, se, ret1_t, funding_t, vol_ref_t, v6_t, v_eff_sub, cov_sub, alive_sub, aug_state,
            mom18_t=mom18_t, mom42_t=mom42_t,
            ret1_obs_abs_t=train_env.ret1[t_obs].abs(),
            preserve_portfolio_odd_sign=True,
        )
        step_aug['alive'] = alive_sub
        step_aug['p_corr'] = p_corr_sub
        step_aug['mkt_beta'] = mkt_beta_t * alive_sub
        step_aug['oi_d42'] = oi_d42_mod * alive_sub
        step_aug['v_ratio'] = step_aug['v6'] / step_aug['vol_ref'].clamp(min=1e-4)
        return step_aug

    def transform_terminal_obs(
        self,
        s_odd_t: torch.Tensor,
        s_even_t: torch.Tensor,
        train_env: FastV15CryptoEnv,
        t_term: torch.Tensor,
        ep_state: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply identical sub-universe, modality-drop, and equivariant aug to terminal critic obs."""
        alive_orig = train_env.alive[t_term].to(torch.float32)
        vol_ref_t = train_env.vol_ref[t_term]
        mkt_beta_t = train_env.mkt_beta[t_term]
        so, se, alive_sub = self.sub_drop.recompute_subuniverse_obs(
            s_odd_t, s_even_t, alive_orig, ep_state['keep_mask'],
            vol_ref=vol_ref_t, mkt_beta=mkt_beta_t,
            ret1_hist_abs=train_env.ret1[t_term].abs(),
        )
        mod_state = {'crowd_keep_bn': ep_state['crowd_keep_bn'], 'crowd_scale_bn': ep_state['crowd_scale_bn']}
        so, se, _ = self.mod_drop.apply(so, se, mod_state, alive_t=alive_sub, oi_d42_t=None)
        if not self.aug.cfg.enabled:
            return so, se
        # Apply sign-flip (preserving live portfolio odd 40:42) + vol-level s_even updates
        zero_dummy = torch.zeros_like(vol_ref_t)
        eye_dummy = torch.eye(train_env.N, dtype=s_odd_t.dtype, device=s_odd_t.device).unsqueeze(0).expand(s_odd_t.shape[0], -1, -1)
        aug_state = {'sign_b': ep_state['sign_b'], 'vol_scale_bn': ep_state['vol_scale_bn']}
        out = self.aug.apply_to_step(
            so, se, zero_dummy, zero_dummy, vol_ref_t, train_env.v6[t_term], train_env.v_eff[t_term],
            eye_dummy, alive_sub, aug_state, ret1_obs_abs_t=train_env.ret1[t_term].abs(),
            preserve_portfolio_odd_sign=True,
        )
        return out['s_odd'], out['s_even']

    def weight_penalty(self, actor: nn.Module) -> torch.Tensor:
        return self.spec_reg.penalty(actor)

    def step_end(self, actor: nn.Module, iteration: int) -> None:
        self.ema_swa.update(actor, iteration)
