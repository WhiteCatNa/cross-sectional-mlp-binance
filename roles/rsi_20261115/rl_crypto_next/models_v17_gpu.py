"""RL Crypto V17 Grand Synthesis GPU Engine (Bit-Exact 0.00e+00 FP32 Equivariant).

Integrates ALL Supervisor-approved, 150/150-test-verified breakthroughs from `opt_lab/`:
  1. Features (`opt_lab/agent03_v17_features/v17_physics_features.py` + `Opt-09` R7/R8):
     - Reuses `compute_derived_physics_v17_panels` (aliased `compute_v17_physics_panels`):
       dynamically reads `V17_STATE_ODD_DIM` (67 in v4: 13 pre-2024 train-locked orthogonal
       physics laws including `v17_jensen_concave_168` at ch66) and `V17_STATE_EVEN_DIM` (42:
       5 sign-even regime gates), supporting `u16`, `u60`, AND BTC-absent bundles via
       `getattr(bundle, 'btc_ref_ret1', None)`.
     - Configurable `domain_shift_mask_idx` (`Micro4 = (0, 1, 2, 14)` default per Opt-09 R8 +
       Supervisor 1 R22, or `7Ch = (0, 1, 2, 14, 22, 30, 33)`) inside `FastV17CryptoEnv` with
       `0.00e+00` FP32 parity while preserving freshly-recomputed `rk_f168` (ch25) and NEVER
       pruning `qv_rk`, `v_abs`, `f_abs`, `disp_m42` from `X_even` (Opt-09 R9).
  2. Equivariant Architecture (`opt_lab/agent06_architecture/v17_arch.py`):
     - Reuses `EquivariantV17Actor` (adapted dynamically to V17 67-odd/42-even routing via
       `EquivariantV17GrandActor`), `EvenQuantileCritic10V17`, `project_weights_v17_torch`,
       and sparse one-shot `precompute_full_temporal_features` (`allow_tf32=False`, exact
       `0.00e+00` FP32 sign-odd/even/temporal-causal/dead-coin across variable `N`,
       calibrated weight-space inertia `g_max=0.45..0.55`, 33%..67% fewer params vs V16).
  3. Calibrated Generalization & Anti-Overfit (`opt_lab/agent04_generalization/` + Sup1 R22):
     - Integrates `SubUniverseCoinDropout` (exact live fresh-rank recomputation incl. V17 ch54..66,
       `u16_equal_treatment=True`), Availability-Aware `StructuredModalityDropout` (`mask_brake_oi=False`),
       Rao-Blackwellized Antithetic Exploration (`(+X,+eps)` paired with `(-X,+eps)` + mild vol jitter),
       moderate `CrossUniverseVRExRegularizer` (`K=4, beta_vrex=0.020, beta_worst=0.015`),
       gentle `RegimeBalancedSampler` (`0.70/0.15/0.15`), and `EMACheckpointAverager` (`ema_start=0.55`).
  4. Differentiable Tail-Convexity & Multi-Cost Reward (`opt_lab/agent05_reward_cvar/`):
     - Integrates `V17RewardConfig.for_4h()` (`V17.4`: attached trajectory Max-DD SoftMax +
       Duration-Weighted Ulcer, deterministic `0.50*1x + 0.35*2x + 0.15*3x` multi-cost curriculum,
       Ex-Ante Risk-Share HHI, strong single-coin `idio_tail4`, Squeeze-Exempt Convex Turnover Guard,
       Smooth Entropic-CVaR DRO, and exact Bellman step-credit alignment via `v17_cvar_shac_actor_critic_update`).
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    PORT_EVEN_DIM,
    PORT_ODD_DIM,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import compute_causal_market_state_vol_panel
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    compute_causal_s36_candidate_pool,
    compute_v13_eff_vol_panel,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_BASIS_FAST_IDX,
    FastV15CryptoEnv,
    RewardConfigV15,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    _project_c0_v15_zc_torch,
    compute_causal_ew_mkt_beta_panel,
    compute_causal_row_norm_zca_panel,
    simplex_gate_entropy_loss_v15,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    CARRY_V17_BASIS_ONLY_IDX,
    CARRY_V17_FULL_IDX,
    CROWD_V17_IDX,
    EVEN_CARRY_CROWD_V17_IDX,
    ORTHO_PHYSICS_V17_NONBASIS_IDX,
    PRICE_V17_CLEAN_IDX,
    PRICE_V17_FULL_IDX,
    PRICE_V17_PURE_IDX,
    PRICE_V17_SLOW_IDX,
    V17_NEW_EVEN_DIM,
    V17_NEW_EVEN_NAMES,
    V17_NEW_ODD_DIM,
    V17_NEW_ODD_NAMES,
    V17_STATE_EVEN_DIM,
    V17_STATE_ODD_DIM,
    XS_EVEN_V17_IDX,
    compute_derived_physics_v17_panels,
    resolve_btc_or_mkt_ret,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    CROWD_ODD_BLOCK_IDX,
    OI_LSR_EVEN_BLOCK_IDX,
    CrossUniverseVRExConfig,
    EquivariantAugConfig,
    RegimeSamplerConfig,
    StructuredModalityDropoutConfig,
    SubUniverseDropoutConfig,
    V17GeneralizationConfig,
    V17GeneralizationPipeline,
    WeightSpaceRegConfig,
    compute_weight_spectral_stats,
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    v17_cvar_shac_actor_critic_update,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v17_arch import (
    EquivariantV17Actor,
    EvenQuantileCritic10V17,
    V17ArchConfig,
    probe_v17_invariants,
    project_weights_v17_torch,
)

# Public alias for Opt-03 physics panel builder (dynamically produces 67-odd/42-even in v4)
compute_v17_physics_panels = compute_derived_physics_v17_panels

# Opt-09 Round 7 & Round 8 / Supervisor 1 Round 22 Domain-Shift Masks
# Micro4: mom_1, mom_2, mom_6, rk_m6 — safe & positive across all horizons (default for u60 -> u16)
DOMAIN_SHIFT_MASK_MICRO4_IDX: tuple[int, ...] = (0, 1, 2, 14)
# 7Ch: adds f_168_odd (keeps ranked rk_f168 ch25!), ls_taker, rk_ls_taker
DOMAIN_SHIFT_MASK_7_IDX: tuple[int, ...] = (0, 1, 2, 14, 22, 30, 33)

# Basis + Opt-03 Slow Basis & Dislocation channels for sealed BasisDisloc pillar (Fam2)
CARRY_V17_BASIS_DISLOC_IDX: tuple[int, ...] = CARRY_V17_BASIS_ONLY_IDX + (56,)
# Complete V17 OI/Crowd channel sets (V15 blocks + V17 ch57, ch58 odd & ch38 even)
V17_CROWD_OI_ODD_BLOCK_IDX: tuple[int, ...] = CROWD_ODD_BLOCK_IDX + (57, 58)
V17_CROWD_OI_EVEN_BLOCK_IDX: tuple[int, ...] = OI_LSR_EVEN_BLOCK_IDX + (38,)


def enforce_exact_fp32_v17() -> bool:
    """Enforce strict IEEE-754 FP32 (allow_tf32=False on CUDA matmul & cuDNN) per Charter Rule 4."""
    enforce_exact_fp32_cuda_v14()
    if torch.cuda.is_available():
        return (not bool(torch.backends.cuda.matmul.allow_tf32)) and (not bool(torch.backends.cudnn.allow_tf32))
    return True


def build_v17_calibrated_gen_config(
    *,
    use_60_transfer: bool,
    hard_mask_crowd: bool = False,
    enable_sub_universe: bool = True,
    enable_modality_drop: bool = True,
    enable_vrex: bool = True,
    enable_equiv_aug: bool = False,
    enable_regime_sampler: bool = False,
) -> V17GeneralizationConfig:
    """Supervisor 1 Round 22 + Opt-04 R5 calibrated moderate joint regularization budget.

    Avoids L7 over-regularization while preserving live fresh-rank SubUniverseCoinDropout,
    availability-aware StructuredModalityDropout (`mask_brake_oi=False`), moderate V-REx (`K=4`),
    Rao-Blackwellized antithetic exploration with mild vol jitter (`0.85..1.18x`), gentle
    RegimeBalancedSampler (`0.70/0.15/0.15`), and EMA+SWA checkpoint averaging (`ema_start=0.55`).
    """
    if use_60_transfer:
        sub_cfg = SubUniverseDropoutConfig(
            enabled=bool(enable_sub_universe),
            p_drop_lo=0.20,
            p_drop_hi=0.35,
            min_active_coins=16,
            max_active_coins=36,
            recompute_ranks=True,
            recompute_broadcasts=True,
            recompute_zca_mask=True,
            recompute_veff_floor=True,
        )
    else:
        sub_cfg = SubUniverseDropoutConfig(
            enabled=bool(enable_sub_universe),
            p_drop_lo=0.08,
            p_drop_hi=0.15,
            min_active_coins=12,
            max_active_coins=0,
            recompute_ranks=True,
            recompute_broadcasts=True,
            recompute_zca_mask=True,
            recompute_veff_floor=True,
        )

    mod_cfg = StructuredModalityDropoutConfig(
        enabled=bool(enable_modality_drop and not hard_mask_crowd),
        p_crowd_episode_drop=0.20,
        p_crowd_coin_partial_prob=0.15,
        partial_coin_drop_frac=0.35,
        p_crowd_scale_jitter=0.12,
        crowd_jitter_lo=0.65,
        crowd_jitter_hi=1.35,
        availability_aware=True,
        target_avail_floor=0.45,
        mask_brake_oi=False,
    )
    aug_cfg = EquivariantAugConfig(
        enabled=bool(enable_equiv_aug),
        antithetic_sign_flip=True,
        sign_flip_mode='antithetic_noise',
        global_vol_scale_lo=0.85,
        global_vol_scale_hi=1.18,
        coin_vol_scale_lo=0.90,
        coin_vol_scale_hi=1.12,
        funding_vol_exp=0.50,
        ret_clip=0.35,
    )
    reg_cfg = RegimeSamplerConfig(
        enabled=bool(enable_regime_sampler),
        w_uniform=0.70,
        w_stress_trend=0.15,
        w_squeeze_vol=0.15,
        top_quantile=0.20,
        max_prob_mult=3.0,
    )
    w_cfg = WeightSpaceRegConfig(
        ema_decay=0.80,
        ema_start_frac=0.65,
        swa_tail_frac=0.35,
        blend_ema_weight=0.50,
        spectral_penalty_coef=0.0020,
        spectral_target_odd=1.15,
        spectral_target_even=1.35,
        spectral_target_router=1.60,
        spectral_relative_to_init=True,
        spectral_power_iters=2,
        ortho_decorr_coef=0.0010,
        l2_init_anchor_coef=0.0001,
    )
    vrex_cfg = CrossUniverseVRExConfig(
        enabled=bool(enable_vrex),
        n_groups=4,
        beta_vrex_coin=0.020,
        beta_worst_group=0.015,
    )
    return V17GeneralizationConfig(
        sub_universe=sub_cfg,
        modality_drop=mod_cfg,
        equivariant_aug=aug_cfg,
        regime_sampler=reg_cfg,
        weight_reg=w_cfg,
        vrex_coin=vrex_cfg,
    )


# ==============================================================================
# 1. Dynamic 67-Odd / 42-Even Equivariant V17 Grand Synthesis Actor & Critic
# ==============================================================================
class EquivariantV17GrandActor(EquivariantV17Actor):
    """V17 Grand Synthesis Equivariant Actor extending `EquivariantV17Actor` with dynamic V17 channels.

    Inherits 100% of `Opt-06`'s bit-exact 0.00e+00 FP32 `MultiScaleCausalTemporalEncoderV17`,
    `EvenGatedPairDiffAttentionV17`, `TurnoverAwareInertialHeadV17`, sparse one-shot
    `precompute_full_temporal_features`, and weight-space inertia while upgrading semantic stream
    routing dynamically to `Opt-03`'s `V17_STATE_ODD_DIM` (67 in v4 / 66 in v3) and
    `V17_STATE_EVEN_DIM` (42), NEVER pruning `qv_rk`, `v_abs`, `f_abs`, `disp_m42` from `X_even`.
    """

    def __init__(self, cfg: V17ArchConfig | None = None) -> None:
        if cfg is None:
            cfg = V17ArchConfig(odd_dim=V17_STATE_ODD_DIM, even_dim=V17_STATE_EVEN_DIM)
        super().__init__(cfg)

        odd_dim = self.odd_dim
        even_dim = self.even_dim

        # Dynamic V17 semantic stream channel routing filtered strictly to `< odd_dim`
        if cfg.price_mode == 'slow_trend':
            raw_p = PRICE_V17_SLOW_IDX
        elif self.hard_mask_carry:
            # Pure non-basis price (seals ch2, ch14, ch44 rk_sq_esc, AND ch62 v17_basis_sq_breakout_e24!)
            raw_p = PRICE_V17_PURE_IDX
        elif cfg.price_mode == 'clean':
            raw_p = PRICE_V17_CLEAN_IDX
        else:
            raw_p = PRICE_V17_FULL_IDX

        if cfg.carry_mode == 'basis_only':
            # Pure Basis + Opt-03 Slow Basis FIP, Calm Basis, & Slow Basis-Funding Dislocation (54, 55, 56)
            raw_c = CARRY_V17_BASIS_DISLOC_IDX
        elif cfg.carry_mode == 'basis_fast':
            raw_c = CARRY_V15_BASIS_FAST_IDX + (54, 55, 56)
        else:
            raw_c = CARRY_V17_FULL_IDX

        raw_k = CROWD_V17_IDX

        p_idx = tuple(i for i in raw_p if 0 <= i < odd_dim)
        c_idx = tuple(i for i in raw_c if 0 <= i < odd_dim)
        k_idx = tuple(i for i in raw_k if 0 <= i < odd_dim)
        xs_e_idx = tuple(i for i in XS_EVEN_V17_IDX if 0 <= i < even_dim)

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(k_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(xs_e_idx, dtype=torch.long), persistent=False)

        # Strict odd-channel sealing mask (excludes portfolio ch 40..41 AND hard-masked streams)
        odd_mask = torch.zeros(odd_dim, dtype=torch.float32)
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

        carry_ch_mask = torch.zeros(odd_dim, dtype=torch.float32)
        for ch in c_idx:
            carry_ch_mask[ch] = 1.0
        self.register_buffer('carry_odd_mask', carry_ch_mask.view(1, 1, -1), persistent=False)

        # Even stream sealing: preserves qv_rk(6), v_abs(2), f_abs(10), disp_m42(14) per Opt-09 R9!
        # Only masks EVEN_CARRY_CROWD_V17_IDX (excluding f_abs=10) when BOTH carry & crowd are masked.
        even_mask = torch.ones(even_dim, dtype=torch.float32)
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in EVEN_CARRY_CROWD_V17_IDX:
                if ch != 10 and ch < even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        temp_even_mask = even_mask.clone()
        for ch in range(24, min(30, even_dim)):
            temp_even_mask[ch] = 0.0
        self.register_buffer('temp_even_mask', temp_even_mask.view(1, 1, -1), persistent=False)

        # Re-bind dimension-dependent zero-bias semantic encoders & global FiLM norm/MLP
        self.enc_price = nn.Linear(len(p_idx), self.d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), self.d_model, bias=False)
        self.enc_crowd = nn.Linear(len(k_idx), self.d_model, bias=False)

        reg_in = even_dim + len(xs_e_idx)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(
            nn.Linear(reg_in + self.d_coll, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 3),
        )
        for m in (self.enc_price, self.enc_carry, self.enc_crowd, self.film_global[0]):
            _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)

        # Sync Opt-06 Round 7/8 regime-conditioned LayerScale residual gates dynamically to `reg_in`
        if getattr(self, 'res_gate_reg_attn', None) is not None:
            self.res_gate_reg_attn = nn.Linear(reg_in, 1, bias=False)
            _ortho_init(self.res_gate_reg_attn, gain=0.12)
        if getattr(self, 'res_gate_reg_temp', None) is not None:
            self.res_gate_reg_temp = nn.Linear(reg_in, 2, bias=False)
            _ortho_init(self.res_gate_reg_temp, gain=0.12)
        if getattr(self, 'res_gate_reg_attn', None) is not None:
            self.res_gate_reg_attn = nn.Linear(reg_in, 1, bias=False)
            _ortho_init(self.res_gate_reg_attn, gain=0.12)
        if getattr(self, 'res_gate_reg_temp', None) is not None:
            self.res_gate_reg_temp = nn.Linear(reg_in, 2, bias=False)
            _ortho_init(self.res_gate_reg_temp, gain=0.12)


# ==============================================================================
# 2. V17 Grand Synthesis Environment (67-Odd / 42-Even + BTC-Absent + Domain Mask)
# ==============================================================================
class FastV17CryptoEnv(FastV15CryptoEnv):
    """Zero-sync V17 GPU environment: Opt-03 physics panels + domain-shift mask + causal temporal windows.

    Features:
      - Dynamically sizes `odd_dim` & `even_dim` directly from `compute_v17_physics_panels(bundle)`
        (seamlessly supporting v4's 67-odd/42-even, v3's 66-odd/42-even, and BTC-absent bundles!).
      - Optional `domain_shift_mask_idx` applied strictly with `0.00e+00` FP32 parity on both
        instantaneous observations (`build_obs_fast`) and causal temporal windows (`S_odd_exog`),
        while keeping raw `self.X_odd` intact for `SubUniverseCoinDropout` fresh rank recomputation.
    """

    def __init__(
        self,
        bundle: CryptoMarketBundle,
        *,
        env_cfg: CryptoEnvConfig,
        reward_cfg: RewardConfigV15 | V17RewardConfig,
        device: torch.device | str = 'cuda',
        use_prem42_mkt_vol: bool = True,
        domain_shift_mask_idx: tuple[int, ...] = (),
        train_clip_ret: float = 0.0,
        train_clip_fund: float = 0.0,
        unclipped_coin_idx: list[int] | None = None,
        precomputed_v_eff: np.ndarray | None = None,
        precomputed_p_corr: np.ndarray | None = None,
        precomputed_d_odd: np.ndarray | None = None,
        precomputed_d_even: np.ndarray | None = None,
        precomputed_mkt_beta: np.ndarray | None = None,
        precomputed_m_mkt: np.ndarray | None = None,
    ) -> None:
        if precomputed_d_odd is None or precomputed_d_even is None:
            d_odd_v17, d_even_v17 = compute_v17_physics_panels(bundle)
        else:
            d_odd_v17, d_even_v17 = precomputed_d_odd, precomputed_d_even

        # FastV15CryptoEnv expects a RewardConfig-like object; both V17RewardConfig and RewardConfigV15 expose fee/impact
        super().__init__(
            bundle,
            env_cfg=env_cfg,
            reward_cfg=reward_cfg,  # type: ignore[arg-type]
            device=device,
            use_prem42_mkt_vol=use_prem42_mkt_vol,
            train_clip_ret=train_clip_ret,
            train_clip_fund=train_clip_fund,
            unclipped_coin_idx=unclipped_coin_idx,
            precomputed_v_eff=precomputed_v_eff,
            precomputed_p_corr=precomputed_p_corr,
            precomputed_d_odd=d_odd_v17,
            precomputed_d_even=d_even_v17,
            precomputed_mkt_beta=precomputed_mkt_beta,
            precomputed_m_mkt=precomputed_m_mkt,
        )

        self.odd_dim = int(self.X_odd.shape[-1] + PORT_ODD_DIM + self.D_odd.shape[-1])
        self.even_dim = int(self.X_even.shape[-1] + PORT_EVEN_DIM + self.D_even.shape[-1])
        self.domain_shift_mask_idx: tuple[int, ...] = tuple(
            sorted({int(c) for c in domain_shift_mask_idx if 0 <= int(c) < self.odd_dim})
        )
        odd_mask = torch.ones(self.odd_dim, dtype=torch.float32, device=self.device)
        for ch in self.domain_shift_mask_idx:
            odd_mask[ch] = 0.0
        self.odd_channel_mask = odd_mask.view(1, 1, -1)  # [1, 1, odd_dim]
        self.has_domain_mask = bool(len(self.domain_shift_mask_idx) > 0)

        # Static OI/Crowd indicator masks for O(1) vectorized exogenous temporal window modality dropout
        co_mask = torch.zeros(self.odd_dim, dtype=torch.float32, device=self.device)
        for ch in V17_CROWD_OI_ODD_BLOCK_IDX:
            if ch < self.odd_dim:
                co_mask[ch] = 1.0
        ce_mask = torch.zeros(self.even_dim, dtype=torch.float32, device=self.device)
        for ch in V17_CROWD_OI_EVEN_BLOCK_IDX:
            if ch < self.even_dim:
                ce_mask[ch] = 1.0
        self._crowd_odd_exog_mask = co_mask.view(1, 1, 1, -1)
        self._crowd_even_exog_mask = ce_mask.view(1, 1, 1, -1)

        # Pre-assemble strictly causal exogenous market panels [T, N, odd_dim] & [T, N, even_dim]
        # (portfolio slots zeroed, dead bars zeroed, domain_shift_mask_idx zeroed!)
        af = self.alive.to(torch.float32).unsqueeze(-1)
        z_po = torch.zeros((self.T, self.N, PORT_ODD_DIM), dtype=torch.float32, device=self.device)
        z_pe = torch.zeros((self.T, self.N, PORT_EVEN_DIM), dtype=torch.float32, device=self.device)
        s_odd_exog = torch.cat([self.X_odd * af, z_po, self.D_odd * af], dim=-1)
        if self.has_domain_mask:
            s_odd_exog = s_odd_exog * self.odd_channel_mask
        self.S_odd_exog = s_odd_exog
        self.S_even_exog = torch.cat([self.X_even * af, z_pe, self.D_even * af], dim=-1)

    def build_obs_fast(
        self,
        t_idx,
        w_prev,
        dw_prev,
        eq_dd,
        port_vol_ann,
        step_int: int,
        *,
        apply_domain_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_odd, s_even = super().build_obs_fast(t_idx, w_prev, dw_prev, eq_dd, port_vol_ann, step_int)
        if apply_domain_mask and self.has_domain_mask:
            s_odd = s_odd * self.odd_channel_mask
        return s_odd, s_even

    def build_exogenous_window_fast(
        self,
        t_obs: torch.Tensor,
        seq_len: int,
        *,
        coin_keep: torch.Tensor | None = None,
        crowd_keep: torch.Tensor | None = None,
        sign_b: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather strictly causal `[B, L, N, odd_dim/even_dim]` exogenous history ending at `t_obs`.

        Supports per-env `coin_keep` (`[B, N]` or `[1, N]`), coherent `crowd_keep` (`[B, N]`),
        and antithetic `sign_b` (`[B]` in `{-1, +1}`) with `0.00e+00` FP32 equivariance & zero host sync.
        """
        L = int(seq_len)
        lags = torch.arange(-(L - 1), 1, dtype=torch.long, device=self.device).unsqueeze(0)  # [1, L]
        t_raw = t_obs.unsqueeze(1) + lags  # [B, L]
        valid = (t_raw >= 0).to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [B, L, 1, 1]
        t_idx = t_raw.clamp(min=0, max=self.T - 1)
        seq_o = self.S_odd_exog[t_idx] * valid
        seq_e = self.S_even_exog[t_idx] * valid
        if coin_keep is not None:
            cm4 = coin_keep.unsqueeze(1).unsqueeze(-1)  # [B or 1, 1, N, 1]
            seq_o = seq_o * cm4
            seq_e = seq_e * cm4
        if crowd_keep is not None:
            ck4 = crowd_keep.unsqueeze(1).unsqueeze(-1)  # [B, 1, N, 1]
            seq_o = seq_o * (1.0 - (1.0 - ck4) * self._crowd_odd_exog_mask)
            seq_e = seq_e * (1.0 - (1.0 - ck4) * self._crowd_even_exog_mask)
        if sign_b is not None:
            seq_o = seq_o * sign_b.to(seq_o.dtype).view(-1, 1, 1, 1)
        return seq_o, seq_e


# ==============================================================================
# 3. Unified V17 Grand Synthesis Config & Builders
# ==============================================================================
@dataclass
class CVaRSHACConfigV17:
    """Complete V17 Grand Synthesis Architecture + Generalization + CVaR-SHAC Configuration."""

    # Dynamic state dimensions (resolved from Opt-03 physics panels: 67-odd/42-even in v4)
    odd_dim: int = V17_STATE_ODD_DIM
    even_dim: int = V17_STATE_EVEN_DIM

    # Opt-06 Equivariant Architecture hyperparameters
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 16
    seq_len: int = 16
    temp_scale: float = 0.35
    use_temporal: bool = True
    n_heads: int = 4
    d_qk: int = 6
    attn_scale: float = 0.45
    tau_gate: float = 0.50
    odd_skip_scale: float = 0.25
    price_mode: str = 'clean'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_inertial_head: bool = True
    inertial_mode: str = 'weight_space'
    inertia_g_min: float = 0.05
    inertia_g_max: float = 0.55
    deadzone_min: float = 0.025
    deadzone_max: float = 0.30

    # Opt-09 R8 / Sup1 R22 configurable domain-shift mask
    domain_shift_mask_idx: tuple[int, ...] = DOMAIN_SHIFT_MASK_MICRO4_IDX

    # Risk & execution parameters
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75

    # CVaR-SHAC optimization parameters
    num_envs: int = 16
    horizon: int = 24
    total_iters: int = 32
    critic_epochs: int = 3
    critic_step_stride: int = 1
    gamma: float = 0.985
    gae_lambda: float = 0.92
    tau: float = 0.10
    lambda_cvar: float = 0.32
    huber_kappa: float = 0.5
    action_reg_coef: float = 0.0004
    gate_reg_coef: float = 1.0
    carry_dropout_p: float = 0.35
    drop_price_p: float = 0.03
    drop_carry_p: float = 0.15
    drop_crowd_p: float = 0.05
    dd_prior_prob: float = 0.65
    dd_prior_mean: float = 0.025
    use_s36_bagging: bool = True
    s36_u44_sample: int = 20
    u16_bag_frac: float = 0.80
    actor_lr: float = 0.00045
    even_lr_mult: float = 2.5
    subhead_lr_mult: float = 4.0
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.20
    weight_decay: float = 0.0002
    max_grad_norm: float = 5.0
    action_noise_start: float = 0.025
    action_noise_end: float = 0.0

    # Opt-04 Calibrated Domain Generalization & Anti-Overfit controls
    use_v17_generalization: bool = True
    u16_equal_treatment: bool = True
    use_ema_swa_blend: bool = True
    gen_cfg: V17GeneralizationConfig = field(
        default_factory=lambda: build_v17_calibrated_gen_config(use_60_transfer=True, hard_mask_crowd=False)
    )

    def to_arch_cfg(self, *, odd_dim: int | None = None, even_dim: int | None = None) -> V17ArchConfig:
        return V17ArchConfig(
            odd_dim=int(odd_dim) if odd_dim is not None else int(self.odd_dim),
            even_dim=int(even_dim) if even_dim is not None else int(self.even_dim),
            d_model=self.d_model,
            d_critic=self.d_critic,
            d_temp=self.d_temp,
            temp_max_len=self.seq_len,
            temp_scale=self.temp_scale,
            use_temporal=self.use_temporal,
            n_heads=self.n_heads,
            d_qk=self.d_qk,
            attn_scale=self.attn_scale,
            tau_gate=self.tau_gate,
            odd_skip_scale=self.odd_skip_scale,
            price_mode=self.price_mode,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            use_inertial_head=self.use_inertial_head,
            inertial_mode=self.inertial_mode,
            inertia_g_min=self.inertia_g_min,
            inertia_g_max=self.inertia_g_max,
            deadzone_min=self.deadzone_min,
            deadzone_max=self.deadzone_max,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['domain_shift_mask_idx'] = list(self.domain_shift_mask_idx)
        d['gen_cfg'] = self.gen_cfg.to_dict()
        return d


def build_v17_actor(
    cfg: CVaRSHACConfigV17 | V17ArchConfig,
    *,
    device: torch.device | str = 'cpu',
    odd_dim: int | None = None,
    even_dim: int | None = None,
) -> EquivariantV17GrandActor:
    arch = cfg.to_arch_cfg(odd_dim=odd_dim, even_dim=even_dim) if isinstance(cfg, CVaRSHACConfigV17) else copy.deepcopy(cfg)
    if odd_dim is not None:
        arch.odd_dim = int(odd_dim)
    if even_dim is not None:
        arch.even_dim = int(even_dim)
    return EquivariantV17GrandActor(cfg=arch).to(device)


def build_v17_critic(
    cfg: CVaRSHACConfigV17 | V17ArchConfig,
    *,
    device: torch.device | str = 'cpu',
    odd_dim: int | None = None,
    even_dim: int | None = None,
) -> EvenQuantileCritic10V17:
    arch = cfg.to_arch_cfg(odd_dim=odd_dim, even_dim=even_dim) if isinstance(cfg, CVaRSHACConfigV17) else cfg
    od = int(odd_dim) if odd_dim is not None else int(arch.odd_dim)
    ed = int(even_dim) if even_dim is not None else int(arch.even_dim)
    d_odd_sub = max(16, int(arch.d_critic) // 2)
    return EvenQuantileCritic10V17(odd_dim=od, even_dim=ed, d_critic=int(arch.d_critic), d_odd_sub=d_odd_sub).to(device)


def probe_v17_grand_invariants(
    actor: EquivariantV17GrandActor,
    critic: EvenQuantileCritic10V17,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (8, 16, 60),
    seq_len: int = 16,
    lambda_cvar: float = 0.32,
) -> dict[str, Any]:
    """Comprehensive invariance probe returning both Opt-06 & V16-compatible audit keys."""
    tf32_off = enforce_exact_fp32_v17()
    res = probe_v17_invariants(
        actor,
        critic,
        device=device,
        n_coins_list=n_coins_list,
        seq_len=seq_len,
        lambda_cvar=lambda_cvar,
    )
    mu_odd_max = max(float(res['mu_sign_odd_snap_max_err']), float(res['mu_sign_odd_seq_max_err']))
    perm_max = max(float(res['perm_snap_max_err']), float(res['perm_seq_max_err']))
    res['mu_sign_odd_max_err'] = mu_odd_max
    res['perm_max_err'] = perm_max
    res['allow_tf32_disabled'] = bool(tf32_off)
    res['odd_dim'] = int(actor.odd_dim)
    res['even_dim'] = int(actor.even_dim)
    res['exact_fp32_zero'] = bool(
        res['exact_fp32_zero']
        and mu_odd_max == 0.0
        and perm_max < 1e-5
    )
    return res


# ==============================================================================
# 4. Deterministic Rollout & Unified V17 Grand Synthesis Trainer
# ==============================================================================
def _apply_v17_extra_gen_transforms(
    s_odd: torch.Tensor,
    s_even: torch.Tensor,
    alive_sub: torch.Tensor,
    ep_state: dict[str, torch.Tensor] | None,
    *,
    recompute_v17_ranks: bool,
    mod_drop_enabled: bool,
    odd_channel_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extend Opt-04 transforms to V17 channels `54..odd_dim-1` & even `38`, then apply domain mask LAST.

    Applying `odd_channel_mask` LAST ensures `SubUniverseCoinDropout` uses raw `ch22 (f_168_odd)`
    to freshly recompute `ch25 (rk_f168)` before masking `(0, 1, 2, 14, ...)` to exact `0.00e+00`.
    """
    so = s_odd
    se = s_even
    need_clone_o = False
    need_clone_e = False

    if recompute_v17_ranks and so.shape[-1] > V15_STATE_ODD_DIM:
        so = so.clone()
        need_clone_o = True
        for ch in range(V15_STATE_ODD_DIM, so.shape[-1]):
            so[:, :, ch] = sym_odd_rank_torch(so[:, :, ch], alive_sub, scale_mode='unit_span')

    if mod_drop_enabled and ep_state is not None:
        keep = ep_state['crowd_keep_bn'].to(so.dtype)
        scale = ep_state['crowd_scale_bn'].to(so.dtype)
        crowd_alive = ((alive_sub > 0.5) & (keep > 0.5)).to(so.dtype)
        if so.shape[-1] > 57:
            if not need_clone_o:
                so = so.clone()
                need_clone_o = True
            so[:, :, 57] = so[:, :, 57] * keep
        if so.shape[-1] > 58:
            if not need_clone_o:
                so = so.clone()
                need_clone_o = True
            so[:, :, 58] = torch.clamp(so[:, :, 58] * scale, -1.0, 1.0) * keep
            so[:, :, 58] = sym_odd_rank_torch(so[:, :, 58], crowd_alive, scale_mode='unit_span')
        if se.shape[-1] > 38:
            if not need_clone_e:
                se = se.clone()
                need_clone_e = True
            se[:, :, 38] = se[:, :, 38] * keep

    if odd_channel_mask is not None:
        so = so * odd_channel_mask

    return so, se


@torch.no_grad()
def deterministic_rollout_v17_actor(
    actor: EquivariantV17GrandActor,
    eval_env: FastV17CryptoEnv,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfigV17,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero-sync V17 deterministic rollout with sparse one-shot temporal precompute & weight-space inertia."""
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    t0_i, t1_i = int(t_start), int(t_end)
    L_out = t1_i - t0_i
    w_out = torch.zeros((L_out, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_last_reb = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(eval_env.env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(eval_env.env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef)
    gates_acc: list[torch.Tensor] = []
    hold_acc: list[float] = []
    tored_acc: list[float] = []

    pre_hp = pre_hn = pre_he = None
    reb_step_to_pos: dict[int, int] = {}
    if actor.temporal_enc is not None and cfg.use_temporal and cfg.seq_len >= 2:
        pre_offset = max(0, t0_i - int(cfg.seq_len) + 1)
        reb_k_list = list(range(0, L_out, reb))
        eval_rel_idx = [(t0_i + k) - pre_offset for k in reb_k_list]
        reb_step_to_pos = {k: pos for pos, k in enumerate(reb_k_list)}
        pre_hp, pre_hn, pre_he = actor.precompute_full_temporal_features(
            eval_env.S_odd_exog[pre_offset:t1_i],
            eval_env.S_even_exog[pre_offset:t1_i],
            seq_len=int(cfg.seq_len),
            eval_indices=eval_rel_idx,
        )

    t_idx_all = torch.arange(t0_i, t1_i, dtype=torch.long, device=dev)
    for k in range(L_out):
        t_i = t_idx_all[k : k + 1]
        t_ret = torch.clamp(t_i + 1, max=eval_env.T - 1)
        alive_t = eval_env.alive[t_i].to(torch.float32)

        if (k % reb) == 0:
            eq_dd = torch.clamp(1.0 - equity / peak.clamp(min=1e-4), min=0.0)
            cov_t = eval_env.cov_shrunk[t_i]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_last_reb, eq_dd, port_vol, k, apply_domain_mask=True)

            if pre_hp is not None and pre_hn is not None and pre_he is not None:
                pos = reb_step_to_pos[k]
                pre_t = (pre_hp[pos : pos + 1], pre_hn[pos : pos + 1], pre_he[pos : pos + 1])
                mu, _ = actor(s_odd, s_even, precomputed_temp=pre_t)
            else:
                mu, _ = actor(s_odd, s_even)

            if record_gates and actor.last_gates is not None:
                gates_acc.append(actor.last_gates[0])

            w_exec = project_weights_v17_torch(
                mu, w_prev, alive_t, eval_env.v_eff[t_i], cov_t, eval_env.p_corr[t_i], eval_env.mkt_beta[t_i],
                eq_dd, eval_env.X_odd[t_i, :, 3], eval_env.X_odd[t_i, :, 4], eval_env.X_even[t_i, :, 8],
                eval_env.v_ratio[t_i], eval_env.env_cfg, actor=actor,
                brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut, m_mkt_t=eval_env.m_mkt[t_i],
                ema_alpha_override=1.0 if k == 0 else None, apply_deadband=(k > 0),
            )
            if record_gates and k > 0 and actor.inertial_head is not None:
                hold_acc.append(float(actor.inertial_head.last_hold_frac))
                tored_acc.append(float(actor.inertial_head.last_to_reduction))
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
                w_exec = _project_c0_v15_zc_torch(
                    w_cand, alive_t, max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=0.05, max_gross=float(eval_env.env_cfg.max_gross), rel_share_cap=0.0,
                    zero_center=bool(eval_env.env_cfg.zero_center),
                )
            else:
                w_exec = w_prev * alive_t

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

    info: dict[str, Any] = {}
    if record_gates and gates_acc:
        g_mat = torch.stack(gates_acc, dim=0).cpu().numpy()
        info['gate_mean'] = [round(float(x), 4) for x in g_mat.mean(axis=0)]
        info['gate_std'] = [round(float(x), 4) for x in g_mat.std(axis=0)]
    if hold_acc:
        info['mean_hold_frac'] = round(float(np.mean(hold_acc)), 4)
        info['mean_to_reduction'] = round(float(np.mean(tored_acc)), 4)
    return w_out.cpu().numpy(), info


def train_cvar_shac_v17_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: V17RewardConfig,
    cfg: CVaRSHACConfigV17,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: FastV17CryptoEnv | None = None,
    eval_env_cached: FastV17CryptoEnv | None = None,
) -> tuple[EquivariantV17GrandActor, EvenQuantileCritic10V17, dict[str, Any]]:
    """Turnkey V17 Grand Synthesis GPU CVaR_20%-SHAC fold-seed trainer (exact allow_tf32=False FP32).

    Unifies:
      - Opt-03 dynamic 67-odd/42-even physics panels + Opt-09 configurable domain-shift mask
      - Opt-06 EquivariantV17GrandActor (Temporal + PairDiff + Weight-Space Inertia) & EvenQuantileCritic10V17
      - Opt-04 Calibrated Generalization Pipeline (SubUniverseCoinDropout, AvailModDrop, AntitheticRB, V-REx, RegimeSampler, EMA+SWA)
      - Opt-05 V17.4 Differentiable Trajectory Loss (Attached Max-DD SoftMax + Ulcer-Duration + Multi-Cost 1x/2x/3x + Bellman GAE)
    """
    enforce_exact_fp32_v17()
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    u16_idx_in_train = [i for i, s in enumerate(train_bundle.symbols) if s in set(eval_bundle.symbols)]
    unclipped_idx = [] if (cfg.use_v17_generalization and cfg.u16_equal_treatment) else u16_idx_in_train

    train_env = train_env_cached if train_env_cached is not None else FastV17CryptoEnv(
        train_bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        domain_shift_mask_idx=cfg.domain_shift_mask_idx,
        train_clip_ret=0.20 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        train_clip_fund=0.0055 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        unclipped_coin_idx=unclipped_idx,
    )
    eval_env = eval_env_cached if eval_env_cached is not None else FastV17CryptoEnv(
        eval_bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        domain_shift_mask_idx=cfg.domain_shift_mask_idx,
    )

    odd_dim = int(train_env.odd_dim)
    even_dim = int(train_env.even_dim)
    assert odd_dim == eval_env.odd_dim and even_dim == eval_env.even_dim, (
        f'State dim mismatch: train=({odd_dim},{even_dim}) vs eval=({eval_env.odd_dim},{eval_env.even_dim})'
    )

    actor = build_v17_actor(cfg, device=dev, odd_dim=odd_dim, even_dim=even_dim)
    critic = build_v17_critic(cfg, device=dev, odd_dim=odd_dim, even_dim=even_dim)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_params, even_params, sub_params = actor.param_groups_v17()
    use_fused = (dev.type == 'cuda')
    opt_a = torch.optim.AdamW(
        [
            {'params': odd_params, 'lr': float(cfg.actor_lr), 'weight_decay': float(cfg.weight_decay)},
            {'params': even_params, 'lr': float(cfg.actor_lr) * float(cfg.even_lr_mult), 'weight_decay': float(cfg.weight_decay)},
            {'params': sub_params, 'lr': float(cfg.actor_lr) * float(cfg.subhead_lr_mult), 'weight_decay': float(cfg.weight_decay)},
        ],
        fused=use_fused,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=float(cfg.critic_lr), weight_decay=float(cfg.weight_decay), fused=use_fused)

    n_it = int(cfg.total_iters)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(n_it - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(int(split.train_start) + 1, 1)
    max_start = max(min_t_start + 1, int(split.train_end) - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    # Setup Opt-04 Calibrated V17 Generalization Pipeline
    pipe: V17GeneralizationPipeline | None = None
    probs_t: torch.Tensor | None = None
    sampler_diag: dict[str, Any] | None = None
    base_pool_mask: torch.Tensor | None = None
    static_coin_keep: torch.Tensor | None = None

    if bool(cfg.use_v17_generalization):
        pipe = V17GeneralizationPipeline(actor, total_iters=n_it, cfg=cfg.gen_cfg)
        probs_t, min_t_start, sampler_diag = pipe.prepare_fold_sampler(train_bundle, split, H, dev)
        if bool(cfg.use_s36_bagging) and train_env.N >= 24:
            u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
            pmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            pmask[u16_idx + clean_u44] = 1.0
            base_pool_mask = pmask.unsqueeze(0)
        elif not cfg.gen_cfg.sub_universe.enabled and train_env.N < 24 and 0.5 < float(cfg.u16_bag_frac) < 1.0:
            rng_np = np.random.default_rng(int(seed) + 313)
            k_keep = max(10, int(round(train_env.N * float(cfg.u16_bag_frac))))
            chosen = rng_np.choice(train_env.N, size=k_keep, replace=False).tolist()
            cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            cmask[chosen] = 1.0
            static_coin_keep = cmask.unsqueeze(0)
    else:
        if bool(cfg.use_s36_bagging) and train_env.N >= 24:
            u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
            rng_np = np.random.default_rng(int(seed) + 313)
            k_extra = min(int(cfg.s36_u44_sample), len(clean_u44))
            chosen_u44 = rng_np.choice(clean_u44, size=k_extra, replace=False).tolist() if k_extra > 0 else []
            cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
            cmask[u16_idx + chosen_u44] = 1.0
            static_coin_keep = cmask.unsqueeze(0)

    # Dynamic per-channel stream dropout vector sized to `odd_dim`
    ch_drop_p = torch.zeros(odd_dim, dtype=torch.float32, device=dev)
    if not cfg.hard_mask_price:
        for idx in PRICE_V17_FULL_IDX:
            if idx < odd_dim:
                ch_drop_p[idx] = float(cfg.drop_price_p)
    if not cfg.hard_mask_carry:
        for idx in CARRY_V17_FULL_IDX:
            if idx < odd_dim:
                ch_drop_p[idx] = float(cfg.drop_carry_p)
    if not cfg.hard_mask_crowd:
        for idx in CROWD_V17_IDX:
            if idx < odd_dim:
                ch_drop_p[idx] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    # Fallback late-tail SWA accumulator when EMA+SWA is disabled
    swa_start = int(math.floor(n_it * 0.65))
    swa_acc: dict[str, torch.Tensor] | None = None
    swa_cnt = 0

    a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))
    fee_r = float(reward_cfg.fee_rate)
    imp_c = float(reward_cfg.impact_coef)
    dom_mask_t = train_env.odd_channel_mask if train_env.has_domain_mask else None
    recomp_v17_rk = bool(pipe is not None and pipe.sub_drop.cfg.enabled and pipe.sub_drop.cfg.recompute_ranks)
    mod_drop_on = bool(pipe is not None and pipe.mod_drop.cfg.enabled)

    last_upd: dict[str, float] = {'actor_loss': 0.0, 'critic_loss': 0.0, 'ann_to_est_mean': 0.0, 'final_eq_dd_mean': 0.0}
    last_spec_pen_t = torch.tensor(0.0, device=dev)
    last_vrex_pen_t = torch.tensor(0.0, device=dev)

    for it in range(n_it):
        progress = float(it) / max(float(n_it - 1), 1.0)
        if pipe is not None and probs_t is not None:
            ep_state = pipe.begin_episode(
                train_env, probs_t, min_t_start, B,
                generator=gen_gpu,
                base_pool_mask=base_pool_mask if base_pool_mask is not None else static_coin_keep,
            )
            t_starts = ep_state['t_starts']
        else:
            ep_state = None
            t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)

        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0, 0.08,
        ) * (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)

        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask = (
            (torch.rand((B, 1, odd_dim), device=dev, generator=gen_gpu) >= ch_drop_p.view(1, 1, -1)).to(torch.float32)
            if use_stream_drop
            else None
        )

        if pipe is not None:
            dd_init = pipe.aug.pair_antithetic_tensor(dd_init, negate_second_half=False)
            if drop_mask is not None:
                drop_mask = pipe.aug.pair_antithetic_tensor(drop_mask, negate_second_half=False)
            if odd_ch_mask is not None:
                odd_ch_mask = pipe.aug.pair_antithetic_tensor(odd_ch_mask, negate_second_half=False)

        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_last_reb = torch.zeros_like(w_prev)
        eq_track = (1.0 - dd_init).clone()
        pk_track = torch.ones(B, dtype=torch.float32, device=dev)

        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * progress

        actor.train()
        opt_a.zero_grad(set_to_none=True)
        cum_coin_pnl = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        gate_reg_acc = torch.tensor(0.0, device=dev)
        n_reb_steps = 0
        discount = 1.0

        w_exec_list: list[torch.Tensor] = []
        w_prev_list: list[torch.Tensor] = []
        ret_list: list[torch.Tensor] = []
        fund_list: list[torch.Tensor] = []
        vref_list: list[torch.Tensor] = []
        v6_list: list[torch.Tensor] = []
        mbeta_list: list[torch.Tensor] = []
        cov_list: list[torch.Tensor] = []
        alive_list: list[torch.Tensor] = []
        mmkt_list: list[torch.Tensor] = []
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []

        for h_step in range(H):
            t_obs = t_starts + h_step
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - eq_track / pk_track.clamp(min=1e-4), min=0.0)
            cov_raw = train_env.cov_shrunk[t_obs]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_raw, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            # Apply domain mask AFTER SubUniverseCoinDropout so rk_f168 (ch25) is freshly recomputed from raw ch22!
            s_odd, s_even = train_env.build_obs_fast(
                t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step, apply_domain_mask=False
            )

            if pipe is not None and ep_state is not None:
                st = pipe.transform_step(s_odd, s_even, train_env, t_obs, t_ret, ep_state)
                alive_t = st['alive']
                s_odd, s_even = _apply_v17_extra_gen_transforms(
                    st['s_odd'], st['s_even'], alive_t, ep_state,
                    recompute_v17_ranks=recomp_v17_rk,
                    mod_drop_enabled=mod_drop_on,
                    odd_channel_mask=dom_mask_t,
                )
                cov_t = st['cov']
                p_corr_t = st['p_corr']
                mkt_beta_t = st['mkt_beta']
                v_eff_t = st['v_eff']
                vol_ref_t = st['vol_ref']
                v6_t = st['v6']
                v_ratio_t = st['v_ratio']
                mom18_t = st['mom18']
                mom42_t = st['mom42']
                oi_d42_t = st['oi_d42']
                ret1_t = st['ret1']
                funding_t = st['funding']
                coin_keep_win = ep_state['keep_mask']
                crowd_keep_win = ep_state['crowd_keep_bn'] if mod_drop_on else None
                sign_b_win = ep_state['sign_b'] if pipe.aug.cfg.enabled else None
            else:
                alive_t = train_env.alive[t_obs].to(torch.float32)
                if static_coin_keep is not None:
                    alive_t = alive_t * static_coin_keep
                    cm3 = static_coin_keep.unsqueeze(-1)
                    s_odd = s_odd * cm3
                    s_even = s_even * cm3
                if dom_mask_t is not None:
                    s_odd = s_odd * dom_mask_t
                cov_t = cov_raw
                p_corr_t = train_env.p_corr[t_obs]
                mkt_beta_t = train_env.mkt_beta[t_obs]
                v_eff_t = train_env.v_eff[t_obs]
                vol_ref_t = train_env.vol_ref[t_obs]
                v6_t = train_env.v6[t_obs]
                v_ratio_t = train_env.v_ratio[t_obs]
                mom18_t = train_env.X_odd[t_obs, :, 3]
                mom42_t = train_env.X_odd[t_obs, :, 4]
                oi_d42_t = train_env.X_even[t_obs, :, 8]
                ret1_t = train_env.ret1[t_ret]
                funding_t = train_env.funding[t_ret]
                coin_keep_win = static_coin_keep
                crowd_keep_win = None
                sign_b_win = None

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                if cfg.use_temporal and cfg.seq_len >= 2:
                    seq_o, seq_e = train_env.build_exogenous_window_fast(
                        t_obs, cfg.seq_len,
                        coin_keep=coin_keep_win,
                        crowd_keep=crowd_keep_win,
                        sign_b=sign_b_win,
                    )
                    if odd_ch_mask is not None:
                        seq_o = seq_o * odd_ch_mask.unsqueeze(1)
                    mu, _ = actor(s_odd_in, s_even, seq_odd=seq_o, seq_even=seq_e, drop_carry_mask=drop_mask)
                else:
                    mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)

                if float(cfg.gate_reg_coef) > 0.0 and actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                    gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                    n_reb_steps += 1

                if noise_sd > 0.0:
                    if pipe is not None:
                        eps = pipe.aug.sample_exploration_noise(mu.shape, mu.dtype, dev, generator=gen_gpu)
                    else:
                        eps = torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu)
                    act_raw = mu + eps * noise_sd
                else:
                    act_raw = mu

                w_exec = project_weights_v17_torch(
                    act_raw, w_prev, alive_t, v_eff_t, cov_t, p_corr_t,
                    mkt_beta_t, eq_dd, mom18_t, mom42_t, oi_d42_t, v_ratio_t, env_cfg, actor=actor,
                    brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut, m_mkt_t=train_env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if h_step == 0 else None, apply_deadband=(h_step > 0),
                )
                dw_last_reb = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
            else:
                if float(cfg.brake_strength) > 0.0:
                    sgn_p = torch.sign(w_prev.detach())
                    opp42 = torch.relu(-sgn_p * mom42_t)
                    opp18 = torch.relu(-sgn_p * mom18_t)
                    oi_p = torch.clamp(oi_d42_t, 0.0, 1.0)
                    v6_s = torch.clamp(v_ratio_t - 1.15, 0.0, 1.0)
                    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                    trig = torch.maximum(
                        torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                        torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(v_ratio_t - 1.25, 0.0, 1.0),
                    )
                    w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                    w_exec = _project_c0_v15_zc_torch(
                        w_cand, alive_t, max_coin=float(env_cfg.max_coin),
                        max_net=0.05, max_gross=float(env_cfg.max_gross), rel_share_cap=0.0,
                        zero_center=bool(env_cfg.zero_center),
                    )
                else:
                    w_exec = w_prev * alive_t

            w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
            w_exec_list.append(w_exec)
            w_prev_list.append(w_prev_rew)
            ret_list.append(ret1_t)
            fund_list.append(funding_t)
            vref_list.append(vol_ref_t)
            v6_list.append(v6_t)
            mbeta_list.append(mkt_beta_t)
            cov_list.append(cov_t)
            alive_list.append(alive_t)
            mmkt_list.append(train_env.m_mkt[t_obs])
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())

            # Detached running equity tracker purely for intermediate step obs `eq_dd`
            with torch.no_grad():
                dw_tr = torch.abs(w_exec.detach() - w_prev_rew.detach()) * alive_t
                nr_1x = (
                    torch.sum(w_exec.detach() * ret1_t, dim=-1)
                    - torch.sum(w_exec.detach() * funding_t, dim=-1)
                    - fee_r * torch.sum(dw_tr, dim=-1)
                    - imp_c * torch.sum(vol_ref_t * torch.pow(dw_tr + 1e-12, 1.5), dim=-1)
                )
                eq_track = torch.clamp(eq_track * (1.0 + nr_1x), min=0.05)
                pk_track = torch.maximum(pk_track, eq_track)

            if pipe is not None and pipe.vrex.cfg.enabled:
                c_pnl_step = pipe.vrex.step_coin_net_pnl(
                    w_exec, w_prev_rew, ret1_t, funding_t, vol_ref_t, alive_t,
                    fee_rate=reward_cfg.fee_rate,
                    impact_coef=reward_cfg.impact_coef,
                    funding_reward_mult=reward_cfg.funding_reward_mult,
                    cost_mult_b=None,
                )
                cum_coin_pnl = cum_coin_pnl + discount * c_pnl_step

            discount *= float(cfg.gamma)
            w_prev = w_exec

        # Attached terminal obs callback connecting V17.4 attached `final_eq_dd` directly to target critic!
        t_term = torch.clamp(t_starts + H, max=train_env.T - 1)
        cov_term = train_env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))

        def _build_term_obs(final_eq_dd_attached: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            so_t, se_t = train_env.build_obs_fast(
                t_term, w_prev, dw_last_reb, final_eq_dd_attached, port_vol_t, H, apply_domain_mask=False
            )
            if pipe is not None and ep_state is not None:
                so_t, se_t = pipe.transform_terminal_obs(so_t, se_t, train_env, t_term, ep_state)
                al_term = ((train_env.alive[t_term] > 0.5) & (ep_state['keep_mask'] > 0.5)).to(so_t.dtype)
                so_t, se_t = _apply_v17_extra_gen_transforms(
                    so_t, se_t, al_term, ep_state,
                    recompute_v17_ranks=recomp_v17_rk,
                    mod_drop_enabled=mod_drop_on,
                    odd_channel_mask=dom_mask_t,
                )
            else:
                if static_coin_keep is not None:
                    cm3 = static_coin_keep.unsqueeze(-1)
                    so_t, se_t = so_t * cm3, se_t * cm3
                if dom_mask_t is not None:
                    so_t = so_t * dom_mask_t
            return so_t, se_t

        gate_reg = (
            float(cfg.gate_reg_coef) * gate_reg_acc / float(max(n_reb_steps, 1))
            if n_reb_steps > 0
            else torch.tensor(0.0, device=dev)
        )
        spec_pen = pipe.weight_penalty(actor) if pipe is not None else torch.tensor(0.0, device=dev)
        vrex_pen = (
            pipe.vrex.episode_penalty(
                cum_coin_pnl, ep_state['vrex_groups'], target_vol_ann=reward_cfg.target_vol_ann, horizon=H
            )
            if (pipe is not None and ep_state is not None and pipe.vrex.cfg.enabled)
            else torch.tensor(0.0, device=dev)
        )
        last_spec_pen_t = spec_pen.detach()
        last_vrex_pen_t = vrex_pen.detach()

        last_upd = v17_cvar_shac_actor_critic_update(
            actor=actor,
            critic=critic,
            target_critic=target_critic,
            opt_a=opt_a,
            opt_c=opt_c,
            param_groups_clip=(odd_params, even_params, sub_params),
            w_exec_seq=torch.stack(w_exec_list, dim=1),
            w_prev_seq=torch.stack(w_prev_list, dim=1),
            ret_seq=torch.stack(ret_list, dim=1),
            funding_seq=torch.stack(fund_list, dim=1),
            vol_ref_seq=torch.stack(vref_list, dim=1),
            v6_seq=torch.stack(v6_list, dim=1),
            mkt_beta_seq=torch.stack(mbeta_list, dim=1),
            cov_seq=torch.stack(cov_list, dim=1),
            alive_seq=torch.stack(alive_list, dim=1),
            dd_init=dd_init,
            buf_odd=buf_odd,
            buf_even=buf_even,
            build_term_obs_fn=_build_term_obs,
            v17_cfg=reward_cfg,
            gamma=float(cfg.gamma),
            gae_lambda=float(cfg.gae_lambda),
            lambda_cvar=float(cfg.lambda_cvar),
            huber_kappa=float(cfg.huber_kappa),
            critic_epochs=int(cfg.critic_epochs),
            critic_step_stride=int(cfg.critic_step_stride),
            polyak_tau=float(cfg.tau),
            max_grad_norm=float(cfg.max_grad_norm),
            m_mkt_seq=torch.stack(mmkt_list, dim=1),
            gate_reg=gate_reg + spec_pen + vrex_pen,
            action_reg_coef=float(cfg.action_reg_coef),
            progress=progress,
        )

        sched_a.step()
        sched_c.step()

        if pipe is not None:
            pipe.step_end(actor, it)
        if it >= swa_start:
            with torch.no_grad():
                sd_now = actor.state_dict()
                if swa_acc is None:
                    swa_acc = {k: v.detach().float().clone() for k, v in sd_now.items()}
                else:
                    for k, v in sd_now.items():
                        swa_acc[k].add_(v.detach().float())
                swa_cnt += 1

    # Weight-space averaging finalization (EMA+SWA blend when enabled)
    ema_swa_info: dict[str, Any] | None = None
    if pipe is not None and bool(cfg.use_ema_swa_blend):
        ema_swa_info = pipe.ema_swa.apply_to(actor, mode='blend')
    elif swa_acc is not None and swa_cnt > 0:
        inv_n = 1.0 / float(swa_cnt)
        actor.load_state_dict({k: (v * inv_n).to(dtype=actor.state_dict()[k].dtype) for k, v in swa_acc.items()})

    # Strictly double-purged validation rollout `[split.val_start, split.val_end - 1)`
    val_t0, val_t1 = int(split.val_start), int(split.val_end) - 1
    w_val_oos, val_summary = None, None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_v17_actor(
            actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False
        )
        vm_f = eval_val_r6_metrics_batch(
            w_val_oos[None, :, :],
            eval_bundle,
            split.val_start,
            split.val_end,
            fee_rate=reward_cfg.fee_rate,
            impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult,
            w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {k: round(float(vm_f[k][0]), 4) for k in ('sr1', 'sr2', 'r6_sr', 'calmar2', 'J')}

    w_test_oos, roll_info = deterministic_rollout_v17_actor(
        actor, eval_env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    spec_stats = compute_weight_spectral_stats(actor)
    flog: dict[str, Any] = {
        'refit': split.refit,
        'seed': int(seed),
        'odd_dim': odd_dim,
        'even_dim': even_dim,
        'actor_loss_end': round(float(last_upd['actor_loss']), 5),
        'critic_loss_end': round(float(last_upd['critic_loss']), 5),
        'ann_to_est_end': round(float(last_upd['ann_to_est_mean']), 2),
        'final_eq_dd_end': round(float(last_upd['final_eq_dd_mean']), 5),
        'spectral_pen_end': round(float(last_spec_pen_t.item()), 6),
        'vrex_pen_end': round(float(last_vrex_pen_t.item()), 6),
        'gate_mean': roll_info.get('gate_mean'),
        'gate_std': roll_info.get('gate_std'),
        'mean_hold_frac': roll_info.get('mean_hold_frac'),
        'mean_to_reduction': roll_info.get('mean_to_reduction'),
        'ema_swa_info': ema_swa_info,
        'regime_sampler_diag': sampler_diag,
        'spectral_stats': {k: v for k, v in spec_stats.items() if k != 'per_layer'},
        'val_metrics': val_summary,
        'w_val_oos': w_val_oos,
        'w_test_oos': w_test_oos,
    }
    return actor, critic, flog


__all__ = [
    'CARRY_V17_BASIS_DISLOC_IDX',
    'CARRY_V17_BASIS_ONLY_IDX',
    'CARRY_V17_FULL_IDX',
    'CROWD_V17_IDX',
    'CVaRSHACConfigV17',
    'DOMAIN_SHIFT_MASK_7_IDX',
    'DOMAIN_SHIFT_MASK_MICRO4_IDX',
    'EVEN_CARRY_CROWD_V17_IDX',
    'EquivariantV17GrandActor',
    'EvenQuantileCritic10V17',
    'FastV17CryptoEnv',
    'ORTHO_PHYSICS_V17_NONBASIS_IDX',
    'PRICE_V17_CLEAN_IDX',
    'PRICE_V17_FULL_IDX',
    'PRICE_V17_PURE_IDX',
    'PRICE_V17_SLOW_IDX',
    'V17ArchConfig',
    'V17RewardConfig',
    'V17_NEW_EVEN_DIM',
    'V17_NEW_EVEN_NAMES',
    'V17_NEW_ODD_DIM',
    'V17_NEW_ODD_NAMES',
    'V17_STATE_EVEN_DIM',
    'V17_STATE_ODD_DIM',
    'XS_EVEN_V17_IDX',
    'build_v17_actor',
    'build_v17_calibrated_gen_config',
    'build_v17_critic',
    'compute_causal_ew_mkt_beta_panel',
    'compute_causal_market_state_vol_panel',
    'compute_causal_row_norm_zca_panel',
    'compute_derived_physics_v17_panels',
    'compute_v13_eff_vol_panel',
    'compute_v17_physics_panels',
    'compute_v17_trajectory_loss',
    'deterministic_rollout_v17_actor',
    'enforce_exact_fp32_v17',
    'probe_v17_grand_invariants',
    'project_weights_v17_torch',
    'resolve_btc_or_mkt_ret',
    'train_cvar_shac_v17_fold_seed',
]
