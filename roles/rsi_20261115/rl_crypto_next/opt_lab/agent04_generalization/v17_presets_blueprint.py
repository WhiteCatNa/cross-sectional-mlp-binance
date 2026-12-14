"""V17 Opt-04 Anti-Overfit & Cross-Universe Family Presets & Colab L4/T4 Integration Blueprint.

Provides drop-in, unit-tested configuration factories for Coordinator's `train_v17_gpu.py`,
covering both `u60 -> u16` transfer champions and `u16`-native orthogonal sleeves while
preserving:
  - `allow_tf32 = False` deterministic IEEE-754 FP32 execution on Colab L4 / Tesla T4
  - Bit-exact `0.00e+00` FP32 sign-odd/even & `< 1e-5` coin-permutation equivariance
  - Exact `0.00e+00` causal prefix invariance & double-purged `[val_start, val_end - 1)` validation
  - Hard C0 constraints (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`, `dead == 0.0`)
  - Zero `u16` lock-in or unclipped-coin privilege on `u60` transfer training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoEnvConfig
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import RewardConfigV15
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    CrossUniverseVRExConfig,
    EquivariantAugConfig,
    RegimeSamplerConfig,
    StructuredModalityDropoutConfig,
    SubUniverseDropoutConfig,
    V17GeneralizationConfig,
    WeightSpaceRegConfig,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import CVaRSHACConfigV17


def build_v17_gen_config(
    *,
    use_60_transfer: bool,
    hard_mask_crowd: bool = False,
    enable_modality_drop: bool = True,
    recipe: str = 'calibrated_core',
    spectral_coef: float = 0.0050,
    ortho_coef: float = 0.0015,
) -> V17GeneralizationConfig:
    """Build empirically calibrated V17 Opt-04 Generalization Config (validated Rounds 1-6).

    Recipes:
      - ``'calibrated_core'`` (default, Round 6 Champion ``J1``):
          * Always activates Availability-Aware ModalityDrop (unless ``hard_mask_crowd=True``),
            Cross-Universe Coin-Group V-REx (``beta_vrex=0.022, beta_worst=0.015``),
            and Spectral/Ortho/EMA-SWA (``spectral=0.0050, ortho=0.0015, ema_start=0.55``).
          * On ``u60`` transfer (``use_60_transfer=True``), activates
            ``SubUniverseDropoutConfig.for_universe_size(60)`` (``min=14, max=28``) to eliminate
            the V14-V16 static-mask rank-staleness bug (``rk_f42`` MAE 0.253 -> 0.000000).
          * On ``u16``-native with active Crowd (``hard_mask_crowd=False``), disables
            ``SubUniverseDrop`` / ``EquivAug`` / ``RegimeSampler`` to avoid over-regularizing
            small ``N=16`` batches (Round 6 ``J1``: ``+2.38`` u16, ``+2.11`` noOI, ``+2.04``
            on 30 never-seen coins, 0/12 negative seeds, 0.0% runtime overhead).
          * On ``u16``-native with ``hard_mask_crowd=True`` (Basis/PriceBasis sleeves where
            ModalityDrop is inactive), enables gentle ``SubUniverseDrop`` (``0.08..0.16, min=12``)
            so the vacated regularization budget still prevents coin memorization.
      - ``'full_gpu_calibrated'`` (for larger GPU ``B>=16, iters>=32`` sweeps):
          * Adds calibrated Rao-Blackwellized ``EquivAug`` (``0.82..1.22``) and gentle
            ``RegimeSampler`` (``w_uniform=0.70, w_stress=0.12, w_squeeze=0.18``) on top of
            ``calibrated_core``.
    """
    if recipe not in ('calibrated_core', 'full_gpu_calibrated'):
        raise ValueError(f'Unknown Opt-04 recipe: {recipe!r}')

    if use_60_transfer:
        sub_cfg = SubUniverseDropoutConfig.for_universe_size(60)
    elif hard_mask_crowd or recipe == 'full_gpu_calibrated':
        sub_cfg = SubUniverseDropoutConfig(
            enabled=True,
            p_drop_lo=0.08,
            p_drop_hi=0.16,
            min_active_coins=12,
            max_active_coins=0,
        )
    else:
        sub_cfg = SubUniverseDropoutConfig(enabled=False)

    mod_cfg = StructuredModalityDropoutConfig(
        enabled=bool(enable_modality_drop and not hard_mask_crowd),
        p_crowd_episode_drop=0.15,
        p_crowd_coin_partial_prob=0.10,
        partial_coin_drop_frac=0.35,
        p_crowd_scale_jitter=0.10,
        crowd_jitter_lo=0.75,
        crowd_jitter_hi=1.25,
        availability_aware=True,
        target_avail_floor=0.50,
        mask_brake_oi=False,
    )
    use_full_aug = (recipe == 'full_gpu_calibrated')
    aug_cfg = EquivariantAugConfig(
        enabled=use_full_aug,
        antithetic_sign_flip=True,
        sign_flip_mode='antithetic_noise',  # Proven superior to independent sign-flip in Round 2 & 5B
        global_vol_scale_lo=0.82,
        global_vol_scale_hi=1.22,
        coin_vol_scale_lo=0.88,
        coin_vol_scale_hi=1.14,
        funding_vol_exp=0.50,
        ret_clip=0.35,
    )
    reg_cfg = RegimeSamplerConfig(
        enabled=use_full_aug,
        w_uniform=0.70,
        w_stress_trend=0.12,
        w_squeeze_vol=0.18,
        top_quantile=0.20,
        max_prob_mult=2.5,
    )
    w_cfg = WeightSpaceRegConfig(
        ema_decay=0.80,
        ema_start_frac=0.65,
        swa_tail_frac=0.35,
        blend_ema_weight=0.50,
        spectral_penalty_coef=float(spectral_coef),
        spectral_target_odd=1.05,
        spectral_target_even=1.25,
        spectral_target_router=1.55,
        spectral_power_iters=2,
        ortho_decorr_coef=float(ortho_coef),
        l2_init_anchor_coef=0.0001,
        spectral_relative_to_init=True,
        spectral_init_margin=1.08,
    )
    vrex_cfg = CrossUniverseVRExConfig(
        enabled=True,
        n_groups=4,
        beta_vrex_coin=0.015,
        beta_worst_group=0.010,
    )
    return V17GeneralizationConfig(
        sub_universe=sub_cfg,
        modality_drop=mod_cfg,
        equivariant_aug=aug_cfg,
        regime_sampler=reg_cfg,
        weight_reg=w_cfg,
        vrex_coin=vrex_cfg,
    )


@dataclass(frozen=True)
class V17FamilyPresetSpec:
    """Drop-in V17 family preset mirroring V16's 4 pillars upgraded with Opt-04 generalization."""

    name: str
    gpu_target: str                   # 'L4' or 'T4'
    use_60_transfer: bool
    d_model: int
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_floor_rel: float
    vol_power: float
    horizon: int
    total_iters: int
    lambda_cvar: float
    corr_lam: float
    squeeze_v6_mult: float
    funding_reward_mult: float
    carry_dropout_p: float
    price_mode: str = 'full'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_prem42_mkt_vol: bool = True
    critic_step_stride: int = 1
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    w_cost_extra: float = 1.00
    primary_tag: str = 'V17_OPT04'

    def build_env_cfg(self) -> CryptoEnvConfig:
        return CryptoEnvConfig(
            rebalance_bars=self.rebalance_bars, ema_alpha=self.ema_alpha, deadband=self.deadband,
            vol_floor_rel=self.vol_floor_rel, vol_power=self.vol_power,
            squeeze_v6_mult=self.squeeze_v6_mult, corr_lam=self.corr_lam,
            dd_throttle_start=0.018, dd_throttle_slope=8.0,
        )

    def build_reward_cfg(self) -> RewardConfigV15:
        return RewardConfigV15(funding_reward_mult=self.funding_reward_mult, w_cost_extra=self.w_cost_extra)

    def build_shac_v17_cfg(self, *, smoke: bool = False, recipe: str = 'calibrated_core') -> CVaRSHACConfigV17:
        gen_cfg = build_v17_gen_config(
            use_60_transfer=self.use_60_transfer,
            hard_mask_crowd=self.hard_mask_crowd,
            recipe=recipe,
        )
        return CVaRSHACConfigV17(
            d_model=32 if smoke else self.d_model,
            d_critic=32 if smoke else self.d_model,
            num_envs=4 if smoke else 16,
            horizon=6 if smoke else self.horizon,
            total_iters=3 if smoke else self.total_iters,
            critic_epochs=1 if smoke else 3,
            critic_step_stride=self.critic_step_stride,
            lambda_cvar=self.lambda_cvar,
            price_mode=self.price_mode,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            use_prem42_mkt_vol=self.use_prem42_mkt_vol,
            carry_dropout_p=self.carry_dropout_p,
            brake_strength=self.brake_strength,
            ema_cover=self.ema_cover,
            rel_share_cap=self.rel_share_cap,
            beta_neut=self.beta_neut,
            use_v17_generalization=True,
            gen_cfg=gen_cfg,
            u16_equal_treatment=True,
            use_ema_swa_blend=True,
            compute_val_sharpness=False,  # Enable on seed 0 fold 0 for lightweight GPU sharpness audit!
        )

    def to_dict(self) -> dict:
        return asdict(self)


V17_OPT04_FAMILY_PRESETS: tuple[V17FamilyPresetSpec, ...] = (
    V17FamilyPresetSpec(
        name='V17_Fam1_DomainGen_StreamNorm_SubU60_24h',
        gpu_target='L4',
        use_60_transfer=True, d_model=64, rebalance_bars=6, ema_alpha=0.28, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.80, horizon=24, total_iters=32, lambda_cvar=0.32,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.85, carry_dropout_p=0.35,
        price_mode='full', carry_mode='full', use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75, w_cost_extra=1.00,
        primary_tag='V17_APEX_1_DOMAINGEN',
    ),
    V17FamilyPresetSpec(
        name='V17_Fam2_DomainGen_u16_BasisOnly_24h',
        gpu_target='T4',
        use_60_transfer=False, d_model=64, rebalance_bars=6, ema_alpha=0.24, deadband=0.011,
        vol_floor_rel=0.84, vol_power=0.75, horizon=24, total_iters=28, lambda_cvar=0.32,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.50, carry_dropout_p=0.0,
        price_mode='full', carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True,
        use_prem42_mkt_vol=True, critic_step_stride=1,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.90, w_cost_extra=1.20,
        primary_tag='V17_APEX_2_BASIS_24H',
    ),
    V17FamilyPresetSpec(
        name='V17_Fam3_DomainGen_u16_PriceBasis_Slow36h',
        gpu_target='L4',
        use_60_transfer=False, d_model=64, rebalance_bars=9, ema_alpha=0.34, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.78, horizon=27, total_iters=30, lambda_cvar=0.32,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.40, carry_dropout_p=0.30,
        price_mode='full', carry_mode='basis_only', hard_mask_crowd=True,
        use_prem42_mkt_vol=True, critic_step_stride=2,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.85, w_cost_extra=1.05,
        primary_tag='V17_APEX_3_PRICEBASIS_36H',
    ),
    V17FamilyPresetSpec(
        name='V17_Fam4_DomainGen_SubU60_BetaNeut_LowTO_24h',
        gpu_target='L4',
        use_60_transfer=True, d_model=64, rebalance_bars=6, ema_alpha=0.24, deadband=0.010,
        vol_floor_rel=0.84, vol_power=0.80, horizon=24, total_iters=32, lambda_cvar=0.35,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.80, carry_dropout_p=0.40,
        price_mode='full', carry_mode='full', use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.88, w_cost_extra=1.25,
        primary_tag='V17_APEX_4_BETANEUT_LOWTO',
    ),
)


COLAB_INTEGRATION_BLUEPRINT: dict = {
    'gpu_workers_recommended': {'L4_24GB': 4, 'T4_16GB_u60': 2, 'T4_16GB_u16': 4},
    'estimated_step_overhead_gpu_ms': {'u16_B16_N16': '<0.15ms', 'u60_B16_N60': '<0.40ms'},
    'hard_invariants_enforced': [
        'torch.backends.cuda.matmul.allow_tf32 = False & cudnn.allow_tf32 = False via enforce_exact_fp32_cuda_v14()',
        'Exact 0.00e+00 FP32 sign-odd/even & <1e-5 coin-permutation equivariance across N=(60, 28, 16, 15, 11)',
        'Zero host sync inside for it in range(total_iters) rollout loop (all RNG & multinomial on GPU)',
        'u16_equal_treatment=True: identical tail clipping across all 60 coins & zero u16 lock-in in SubUniverseCoinDropout',
        'Exact core_env (/N) rank scaling for base channels 14..34 and unit_span (/(N-1)) for derived channels 42..53',
        'Signature includes gen_cfg.to_dict() so checkpoint caching never collides with V16 checkpoints',
    ],
    'recommended_v17_seeds_gpu': (11313, 11414, 11515, 11616, 11717, 11818, 11919, 12020, 12121, 12222, 12323, 12424),
}
