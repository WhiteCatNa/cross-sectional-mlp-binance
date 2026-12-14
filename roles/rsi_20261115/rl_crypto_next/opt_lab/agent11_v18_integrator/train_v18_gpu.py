"""V18 Grand Synthesis 4h Multi-Family GPU Trainer & Strictly Charter-C0 Cross-Gen Assembler.

Cleanly housed inside `opt_lab/agent11_v18_integrator/` (ZERO edits to frozen live V1-V17 files!).

Round 2 Full Native Integration (ALL 13 Landed V18 Sibling Modules Wired):
  1. Features (`Opt-03`): `v18_universal_physics` (`68o/43e`: 10 OI-free/BTC-free/Basis-free universal
     physics laws + 4 universal carry/basis laws + 6 universal even gates; plus `v17_v4` `67o/42e`
     fallback & explicit external `btc_ref_ret1` cache-safe threading for BTC-absent pools!).
  2. Architecture (`Opt-06`): `FactorIsolatedV18Actor` (4 isolated towers Mom/Carry/NonBasis/Crowd,
     `DynamicMissingOIGateV18`, `CappedAvailabilitySimplexRouterV18`, Gram-Schmidt orth,
     `BlockIsolatedCausalTemporalEncoderV18`) + `MonotoneQuantileCriticV18` (structurally non-crossing!).
  3. Generalization (`Opt-04`): `V18DomainGenCoordinator` + `compute_causal_dg_seed_weights` (R9
     Leave-Top-1-Coin-Out + Breadth + HHI + Clone-Diversity) + `Shrink50 = 0.5*EqWt + 0.5*DGValGated`.
  4. Reward & Telemetry (`Opt-05`): `V18RewardConfig` (Universe-N & Horizon-H invariant) +
     `v18_cvar_shac_actor_critic_update` + `RewardHealthMonitor`.
  5. Specialist, Meta, Shield, Execution & MTF (`Opt-07 / 08 / 09 / 12 / 13 / 14 / 15 / 17 / 18`):
     - `Opt-14`: Deterministic zero-price-leakage `V18_Pillar_Opt14_CarryBasisSpec_4h` pillar!
     - `Opt-07`: `build_v18_prereg_strongdd_softrp_meta` + `apply_smooth_soft_rp_pre_deadband` +
                 `apply_v18_scale_down_anti_whipsaw_shield`!
     - `Opt-08`: `apply_v18_for_opt11` (zero-CSV bundle-reconstructed quote vol + delisting winddown)!
     - `Opt-09`: `apply_causal_4law_budget_guard`!
     - `Opt-12`: `apply_momentum_crash_pillar_rotation_v18` + `apply_momentum_crash_shield_causal`!
     - `Opt-15`: `apply_static_bias_neutralizer_causal` (`coin_aligned_cap`, zero pre-OOS dilution)!
     - `Opt-17`: Turnkey `fuse_v18_4h_with_1h_mtf(...)` strict `+3h` zero-lookahead 4h+1h fusion!
     - `Opt-18`: `apply_scale_down_only_tail_control` (`TailShieldConfig.balanced()`, strictly `<= 1.0x`)!
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_hierarchical_cluster_invcorr_dd_blend,
    apply_causal_invcorr_dd_blend,
    compute_causal_market_state_vol_panel,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import compute_v13_eff_vol_panel
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import eval_val_r6_metrics_batch
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    compute_causal_ew_mkt_beta_panel,
    compute_causal_row_norm_zca_panel,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    compute_causal_dg_seed_weights,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    project_c0_heavy_side_np,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.v18_anti_whipsaw_meta import (
    apply_smooth_soft_rp_pre_deadband,
    apply_v18_scale_down_anti_whipsaw_shield,
    build_v18_prereg_strongdd_softrp_meta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
    apply_v18_for_opt11,
    resolve_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.v18_factor_crash_diagnostics import (
    apply_causal_4law_budget_guard,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent11_v18_integrator.models_v18_gpu import (
    CVaRSHACConfigV18,
    DOMAIN_SHIFT_MASK_MICRO4_IDX,
    FastV18CryptoEnv,
    V18RewardConfig,
    apply_momentum_crash_pillar_rotation_v18,
    apply_momentum_crash_shield_causal,
    apply_scale_down_only_tail_control,
    apply_static_bias_neutralizer_causal,
    build_opt14_carry_basis_specialist_pillar,
    build_v18_calibrated_gen_config,
    compute_v18_physics_panels,
    discover_v18_sibling_modules,
    enforce_exact_fp32_v18,
    probe_v18_grand_invariants,
    resolve_v18_state_dims,
    train_cvar_shac_v18_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent17_multi_timeframe_fusion.mtf_orthogonal_fusion import (
    MTFOrthogonalFusionConfig,
    fuse_mtf_orthogonal,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import DEFAULT_V7_CKPT_DIR, V7_FAMILIES, _compute_dsr, _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR, V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import DEFAULT_V11_CKPT_DIR, V11_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import DEFAULT_V12_CKPT_DIR, V12_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import DEFAULT_V13_CKPT_DIR, V13_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import DEFAULT_V14_CKPT_DIR, V14_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import DEFAULT_V15_CKPT_DIR, V15_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import DEFAULT_V16_CKPT_DIR, V16_FAMILIES


AGENT11_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE_DIR = BUNDLE_CACHE_DIR
DEFAULT_CKPT_DIR = NEXT_CKPT_ROOT / 'v18'
DEFAULT_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v18_results.json'
DEFAULT_PANEL_CACHE_DIR = NEXT_RUNS_DIR / 'v18_panel_cache'
DEFAULT_V17_CKPT_DIR = NEXT_CKPT_ROOT / 'v17'
DEFAULT_CKPT_DIRS_BY_GEN = {
    7: DEFAULT_V7_CKPT_DIR, 8: DEFAULT_V8_CKPT_DIR, 9: DEFAULT_V9_CKPT_DIR,
    10: DEFAULT_V10_CKPT_DIR, 11: DEFAULT_V11_CKPT_DIR, 12: DEFAULT_V12_CKPT_DIR,
    13: DEFAULT_V13_CKPT_DIR, 14: DEFAULT_V14_CKPT_DIR, 15: DEFAULT_V15_CKPT_DIR,
    16: DEFAULT_V16_CKPT_DIR, 17: DEFAULT_V17_CKPT_DIR,
}

# Fresh disjoint GPU seeds for V18 (strictly disjoint from V7..V17!)
SEEDS_V18_GPU: tuple[int, ...] = (
    13131, 13232, 13333, 13434, 13535, 13636,
    13737, 13838, 13939, 14040, 14141, 14242,
)
SEEDS_V18_CPU: tuple[int, ...] = (13131, 13232)


@dataclass(frozen=True)
class V18FamilySpec:
    name: str
    feature_mode: str = 'v18_universal'
    arch_mode: str = 'factor_isolated_v18'
    use_60_transfer: bool = True
    d_stream: int = 16
    d_even: int = 40
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 12
    seq_len: int = 16
    use_temporal: bool = True
    n_heads: int = 4
    d_qk: int = 16
    use_inertial_head: bool = True
    inertia_g_max: float = 0.55
    rebalance_bars: int = 6
    ema_alpha: float = 0.28
    deadband: float = 0.008
    vol_floor_rel: float = 0.82
    vol_power: float = 0.80
    corr_lam: float = 0.35
    squeeze_v6_mult: float = 0.85
    horizon: int = 24
    total_iters: int = 32
    critic_step_stride: int = 1
    critic_w_mono: float = 0.50
    lambda_cvar: float = 0.32
    funding_reward_mult: float = 0.85
    carry_dropout_p: float = 0.35
    missing_oi_stress_prob: float = 0.15
    w_static_bias_reg: float = 0.0025
    price_mode: str = 'clean'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_nonbasis: bool = False
    hard_mask_crowd: bool = False
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    reward_preset: str = 'soft_to'  # 'soft_to' | 'base' | 'high_be'
    w_cost_extra: float = 0.55
    to_budget_ann: float = 32.0
    domain_shift_mask_idx: tuple[int, ...] = ()
    enable_sub_universe_drop: bool = True
    enable_modality_drop: bool = True
    enable_vrex: bool = True
    pillar_role: str = 'momentum'  # Exact Opt-12 role ('momentum'|'carry'|'basis'|'nonbasis'|'auto')
    primary_tag: str = 'V18_GRANDSYNTH'

    def build_env_cfg(self) -> CryptoEnvConfig:
        return CryptoEnvConfig(
            rebalance_bars=self.rebalance_bars,
            ema_alpha=self.ema_alpha,
            deadband=self.deadband,
            vol_floor_rel=self.vol_floor_rel,
            vol_power=self.vol_power,
            corr_lam=self.corr_lam,
            squeeze_v6_mult=self.squeeze_v6_mult,
            dd_throttle_start=0.018,
            dd_throttle_slope=8.0,
            zero_center=True,
        )

    def build_reward_cfg(self) -> V18RewardConfig:
        if self.reward_preset == 'high_be':
            return dataclasses.replace(
                V18RewardConfig.for_4h_high_be_v18(),
                funding_reward_mult=self.funding_reward_mult,
                w_cost_extra=self.w_cost_extra,
                to_budget_ann=self.to_budget_ann,
            )
        if self.reward_preset == 'soft_to':
            return dataclasses.replace(
                V18RewardConfig.for_4h_soft_to_v18(),
                funding_reward_mult=self.funding_reward_mult,
                w_cost_extra=self.w_cost_extra,
                to_budget_ann=self.to_budget_ann,
            )
        return dataclasses.replace(
            V18RewardConfig.for_4h_v18(),
            funding_reward_mult=self.funding_reward_mult,
            w_cost_extra=self.w_cost_extra,
            to_budget_ann=self.to_budget_ann,
        )

    def build_shac_cfg(
        self,
        base: CVaRSHACConfigV18,
        *,
        odd_dim: int,
        even_dim: int,
    ) -> CVaRSHACConfigV18:
        smoke_like = (int(base.total_iters) <= 4) or (int(base.horizon) < 8)
        eff_h = min(self.horizon, int(base.horizon)) if smoke_like else self.horizon
        eff_it = min(self.total_iters, int(base.total_iters)) if smoke_like else self.total_iters
        eff_ds = min(self.d_stream, int(base.d_stream)) if smoke_like else self.d_stream
        eff_de = min(self.d_even, int(base.d_even)) if smoke_like else self.d_even
        eff_d = min(self.d_model, int(base.d_model)) if smoke_like else self.d_model
        eff_dc = min(self.d_critic, int(base.d_critic)) if smoke_like else self.d_critic
        eff_dt = min(self.d_temp, int(base.d_temp)) if smoke_like else self.d_temp
        eff_seq = min(self.seq_len, int(base.seq_len)) if smoke_like else self.seq_len

        gen_cfg = build_v18_calibrated_gen_config(
            use_60_transfer=self.use_60_transfer,
            hard_mask_crowd=self.hard_mask_crowd,
            enable_sub_universe=self.enable_sub_universe_drop,
            enable_modality_drop=self.enable_modality_drop,
            enable_vrex=self.enable_vrex,
            enable_equiv_aug=True,
            enable_regime_sampler=True,
            enable_ema_swa=True,
        )
        return CVaRSHACConfigV18(
            feature_mode=self.feature_mode,
            arch_mode=self.arch_mode,
            odd_dim=int(odd_dim),
            even_dim=int(even_dim),
            d_stream=eff_ds,
            d_even=eff_de,
            d_model=eff_d,
            d_critic=eff_dc,
            d_temp=eff_dt,
            seq_len=eff_seq,
            use_temporal=self.use_temporal,
            n_heads=self.n_heads,
            d_qk=self.d_qk,
            price_mode=self.price_mode,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_nonbasis=self.hard_mask_nonbasis,
            hard_mask_crowd=self.hard_mask_crowd,
            use_inertial_head=self.use_inertial_head,
            inertial_mode='weight_space',
            inertia_g_max=self.inertia_g_max,
            domain_shift_mask_idx=self.domain_shift_mask_idx,
            use_prem42_mkt_vol=self.use_prem42_mkt_vol,
            brake_strength=self.brake_strength,
            ema_cover=self.ema_cover,
            rel_share_cap=self.rel_share_cap,
            beta_neut=self.beta_neut,
            num_envs=int(base.num_envs),
            horizon=eff_h,
            total_iters=eff_it,
            critic_epochs=int(base.critic_epochs),
            critic_step_stride=self.critic_step_stride,
            critic_w_mono=self.critic_w_mono,
            lambda_cvar=self.lambda_cvar,
            carry_dropout_p=self.carry_dropout_p,
            missing_oi_stress_prob=self.missing_oi_stress_prob,
            w_static_bias_reg=self.w_static_bias_reg,
            use_v18_generalization=True,
            use_v18_domain_gen_v2=True,
            u16_equal_treatment=True,
            use_ema_swa_blend=True,
            gen_cfg=gen_cfg,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['domain_shift_mask_idx'] = list(self.domain_shift_mask_idx)
        return d


# 5 Genuinely Orthogonal Pre-Registered V18 Grand Synthesis Families (Opt-03 68o/43e + Opt-06 FactorIsolatedV18)
V18_FAMILIES: tuple[V18FamilySpec, ...] = (
    V18FamilySpec(
        name='V18_Fam1_FactorIso_u60_Micro4_24h',
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        use_60_transfer=True,
        d_stream=16, d_even=40, d_model=48, d_critic=48, d_temp=12, seq_len=16,
        inertia_g_max=0.55, rebalance_bars=6, ema_alpha=0.28, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.80, horizon=24, total_iters=32, critic_step_stride=1,
        critic_w_mono=0.50, lambda_cvar=0.32, funding_reward_mult=0.85,
        carry_dropout_p=0.35, missing_oi_stress_prob=0.18, w_static_bias_reg=0.0025,
        price_mode='clean', carry_mode='full',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_nonbasis=False, hard_mask_crowd=False,
        use_prem42_mkt_vol=True, brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
        reward_preset='soft_to', w_cost_extra=0.55, to_budget_ann=32.0,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=True, enable_vrex=True,
        pillar_role='momentum', primary_tag='V18_1_FACTOR_ISO_4TOWER',
    ),
    V18FamilySpec(
        name='V18_Fam2_u16_BasisCarrySpec_24h',
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        use_60_transfer=False,
        d_stream=12, d_even=32, d_model=32, d_critic=32, d_temp=10, seq_len=16,
        inertia_g_max=0.50, rebalance_bars=6, ema_alpha=0.25, deadband=0.010,
        vol_floor_rel=0.84, vol_power=0.75, horizon=24, total_iters=32, critic_step_stride=1,
        critic_w_mono=0.50, lambda_cvar=0.35, funding_reward_mult=0.90,
        carry_dropout_p=0.0, missing_oi_stress_prob=0.0, w_static_bias_reg=0.0020,
        price_mode='pure', carry_mode='basis_only',
        hard_mask_price=True, hard_mask_carry=False, hard_mask_nonbasis=True, hard_mask_crowd=True,
        use_prem42_mkt_vol=True, brake_strength=0.38, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.78,
        reward_preset='soft_to', w_cost_extra=0.55, to_budget_ann=28.0,
        domain_shift_mask_idx=(),
        enable_sub_universe_drop=False, enable_modality_drop=False, enable_vrex=False,
        pillar_role='basis', primary_tag='V18_2_BASIS_CARRY_SPEC',
    ),
    V18FamilySpec(
        name='V18_Fam3_u60_PureNonBasis_Univ10_24h',
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        use_60_transfer=True,
        d_stream=12, d_even=32, d_model=32, d_critic=32, d_temp=10, seq_len=16,
        inertia_g_max=0.50, rebalance_bars=6, ema_alpha=0.26, deadband=0.009,
        vol_floor_rel=0.82, vol_power=0.80, horizon=24, total_iters=32, critic_step_stride=1,
        critic_w_mono=0.50, lambda_cvar=0.32, funding_reward_mult=0.0,
        carry_dropout_p=0.0, missing_oi_stress_prob=0.15, w_static_bias_reg=0.0025,
        price_mode='ortho_nonbasis', carry_mode='full',
        hard_mask_price=True, hard_mask_carry=True, hard_mask_nonbasis=False, hard_mask_crowd=True,
        use_prem42_mkt_vol=False, brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
        reward_preset='soft_to', w_cost_extra=0.55, to_budget_ann=32.0,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=False, enable_vrex=True,
        pillar_role='nonbasis', primary_tag='V18_3_PURE_NONBASIS_UNIV10',
    ),
    V18FamilySpec(
        name='V18_Fam4_u16_PriceBasis_Slow36h_LowTO',
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        use_60_transfer=False,
        d_stream=16, d_even=40, d_model=48, d_critic=48, d_temp=12, seq_len=16,
        inertia_g_max=0.45, rebalance_bars=9, ema_alpha=0.22, deadband=0.012,
        vol_floor_rel=0.84, vol_power=0.75, horizon=36, total_iters=30, critic_step_stride=2,
        critic_w_mono=0.50, lambda_cvar=0.35, funding_reward_mult=0.85,
        carry_dropout_p=0.25, missing_oi_stress_prob=0.0, w_static_bias_reg=0.0020,
        price_mode='slow', carry_mode='basis_only',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_nonbasis=False, hard_mask_crowd=True,
        use_prem42_mkt_vol=True, brake_strength=0.38, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.78,
        reward_preset='high_be', w_cost_extra=0.62, to_budget_ann=26.5,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=False, enable_vrex=True,
        pillar_role='auto', primary_tag='V18_4_SLOW36H_LOWTO',
    ),
    V18FamilySpec(
        name='V18_Fam5_u60_NoOI_Universal_24h',
        feature_mode='v18_universal', arch_mode='factor_isolated_v18',
        use_60_transfer=True,
        d_stream=12, d_even=32, d_model=32, d_critic=32, d_temp=10, seq_len=16,
        inertia_g_max=0.50, rebalance_bars=6, ema_alpha=0.28, deadband=0.009,
        vol_floor_rel=0.82, vol_power=0.80, horizon=24, total_iters=32, critic_step_stride=1,
        critic_w_mono=0.50, lambda_cvar=0.32, funding_reward_mult=0.85,
        carry_dropout_p=0.30, missing_oi_stress_prob=0.0, w_static_bias_reg=0.0025,
        price_mode='clean', carry_mode='full',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_nonbasis=False, hard_mask_crowd=True,
        use_prem42_mkt_vol=True, brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
        reward_preset='soft_to', w_cost_extra=0.55, to_budget_ann=32.0,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=False, enable_vrex=True,
        pillar_role='nonbasis', primary_tag='V18_5_NO_OI_UNIVERSAL',
    ),
)


def _atomic_npy_save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}.npy')
    np.save(tmp, np.asarray(arr, dtype=np.float32))
    tmp.replace(path)


def _v18_signature(
    spec: V18FamilySpec,
    base_cfg: CVaRSHACConfigV18,
    splits: list[CryptoFoldSplit],
    seeds: tuple[int, ...],
    sha60: str,
    sha16: str,
    *,
    odd_dim: int,
    even_dim: int,
) -> str:
    payload = {
        'v': 'v18_grand_synthesis_r2',
        'spec': spec.to_dict(),
        'base': {
            'num_envs': base_cfg.num_envs, 'horizon': base_cfg.horizon, 'total_iters': base_cfg.total_iters,
            'd_stream': base_cfg.d_stream, 'd_even': base_cfg.d_even,
            'd_model': base_cfg.d_model, 'd_critic': base_cfg.d_critic, 'd_temp': base_cfg.d_temp,
            'seq_len': base_cfg.seq_len, 'critic_epochs': base_cfg.critic_epochs,
            'critic_w_mono': base_cfg.critic_w_mono,
        },
        'dims': [int(odd_dim), int(even_dim)],
        'splits': [sp.refit for sp in splits],
        'seeds': list(seeds),
        'sha60': sha60 if spec.use_60_transfer else '',
        'sha16': sha16,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:20]


def _ensure_v18_shared_panels(
    bundle: CryptoMarketBundle,
    spec: V18FamilySpec,
    env_cfg: CryptoEnvConfig,
    tag: str,
    *,
    odd_dim: int,
    even_dim: int,
    btc_ref_ret1: np.ndarray | None = None,
    cache_dir: Path = DEFAULT_PANEL_CACHE_DIR,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    """Compute & atomically cache V18 env panels once per bundle/config (shared across workers & families).

    Threads optional external `btc_ref_ret1` (or `getattr(bundle, 'btc_ref_ret1', None)`) into
    `compute_v18_physics_panels` AND folds its digest + `feature_mode` into `dkey` so BTC-absent
    transfer universes (`u44` or external pools without BTCUSDT) never collide in cache!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_arr = btc_ref_ret1 if btc_ref_ret1 is not None else getattr(bundle, 'btc_ref_ret1', None)
    ref_tag = (
        'btcref_' + hashlib.sha256(np.ascontiguousarray(np.asarray(ref_arr, dtype=np.float32)).tobytes()).hexdigest()[:10]
        if ref_arr is not None
        else 'nobtcref'
    )
    key = (
        f'{tag}_{bundle.data_sha256[:12]}_sq{int(round(env_cfg.squeeze_v6_mult * 100))}'
        f'_vf{int(round(env_cfg.vol_floor_rel * 100))}_cl{int(round(env_cfg.corr_lam * 100))}'
    )
    dkey = f'{tag}_{bundle.data_sha256[:12]}_{spec.feature_mode}_{ref_tag}_o{odd_dim}_e{even_dim}'
    mkey = f'{tag}_{bundle.data_sha256[:12]}_prem42_r{max(int(env_cfg.rebalance_bars), 6)}_m{int(spec.use_prem42_mkt_vol)}'
    p_veff = cache_dir / f'{key}_veff.npy'
    p_pcorr = cache_dir / f'{key}_pcorr_rn.npy'
    p_dodd = cache_dir / f'{dkey}_dodd.npy'
    p_deven = cache_dir / f'{dkey}_deven.npy'
    p_mbeta = cache_dir / f'{dkey}_ewbeta.npy'
    p_mmkt = cache_dir / f'{mkey}_mmkt.npy'

    if not p_veff.is_file():
        _atomic_npy_save(
            p_veff,
            compute_v13_eff_vol_panel(
                bundle, squeeze_v6_mult=env_cfg.squeeze_v6_mult,
                vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor,
            ),
        )
    if not p_pcorr.is_file():
        _atomic_npy_save(
            p_pcorr,
            compute_causal_row_norm_zca_panel(bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam),
        )
    if not (p_dodd.is_file() and p_deven.is_file()):
        do, de = compute_v18_physics_panels(bundle, feature_mode=spec.feature_mode, btc_ref_ret1=ref_arr)
        _atomic_npy_save(p_dodd, do)
        _atomic_npy_save(p_deven, de)
    if not p_mbeta.is_file():
        _atomic_npy_save(p_mbeta, compute_causal_ew_mkt_beta_panel(bundle, window=126))
    if not p_mmkt.is_file():
        mm = (
            compute_causal_market_state_vol_panel(
                bundle, mode='prem42_z', strength=0.36, tau=1.50, rebalance_bars=max(int(env_cfg.rebalance_bars), 6)
            )
            if spec.use_prem42_mkt_vol
            else np.ones(bundle.X_odd.shape[0], dtype=np.float32)
        )
        _atomic_npy_save(p_mmkt, mm)
    return p_veff, p_pcorr, p_dodd, p_deven, p_mbeta, p_mmkt


def _v18_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V18FamilySpec,
    shac_cfg: CVaRSHACConfigV18,
    splits_use: list[CryptoFoldSplit],
    bundle_dir: Path,
    dev_str: str,
    t_paths: tuple[Path, Path, Path, Path, Path, Path],
    e_paths: tuple[Path, Path, Path, Path, Path, Path],
):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    tf32_off = enforce_exact_fp32_v18()
    assert tf32_off, 'Worker TF32 must be disabled!'
    dev = torch.device(dev_str)
    if spec.use_60_transfer:
        bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=bundle_dir, end_exclusive='2026-09-01')
        t_bundle = bundle_60
    else:
        bundle_16 = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
        t_bundle = bundle_16

    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(bundle_16.symbols)]
    unclipped_idx = [] if (shac_cfg.use_v18_generalization and shac_cfg.u16_equal_treatment) else u16_idx_in_train

    t_env = FastV18CryptoEnv(
        t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        feature_mode=spec.feature_mode, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        domain_shift_mask_idx=spec.domain_shift_mask_idx,
        train_clip_ret=0.20 if spec.use_60_transfer else 0.0,
        train_clip_fund=0.0055 if spec.use_60_transfer else 0.0,
        unclipped_coin_idx=unclipped_idx,
        precomputed_v_eff=np.load(t_paths[0]), precomputed_p_corr=np.load(t_paths[1]),
        precomputed_d_odd=np.load(t_paths[2]), precomputed_d_even=np.load(t_paths[3]),
        precomputed_mkt_beta=np.load(t_paths[4]), precomputed_m_mkt=np.load(t_paths[5]),
    )
    e_env = FastV18CryptoEnv(
        bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        feature_mode=spec.feature_mode, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        domain_shift_mask_idx=spec.domain_shift_mask_idx,
        precomputed_v_eff=np.load(e_paths[0]), precomputed_p_corr=np.load(e_paths[1]),
        precomputed_d_odd=np.load(e_paths[2]), precomputed_d_even=np.load(e_paths[3]),
        precomputed_mkt_beta=np.load(e_paths[4]), precomputed_m_mkt=np.load(e_paths[5]),
    )
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    out = []
    for si, sd in seed_pairs:
        w_seed = np.zeros((T, N), dtype=np.float32)
        w_vals, flogs = [], []
        eq_p = None
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, critic, flog = train_cvar_shac_v18_fold_seed(
                t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start:sp.test_end] = flog.pop('w_test_oos')
            w_vals.append(flog.pop('w_val_oos'))
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_v18_grand_invariants(
                    actor, critic, device=dev, n_coins_list=(60, 16),
                    seq_len=shac_cfg.seq_len, lambda_cvar=shac_cfg.lambda_cvar,
                    feature_mode=spec.feature_mode,
                )
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, w_vals, flogs, eq_p))
    return tf32_off, out


def _compute_dg_val_gated_weights_v18(
    seed_weights: np.ndarray,
    val_weights_per_fold: list[list[np.ndarray | None]],
    bundle_16: CryptoMarketBundle,
    splits_use: list[CryptoFoldSplit],
    spec: V18FamilySpec,
) -> tuple[np.ndarray, list[list[float]], list[dict[str, Any]]]:
    S, T, N = seed_weights.shape
    w_gated = np.zeros((T, N), dtype=np.float32)
    alphas_all: list[list[float]] = []
    diags_all: list[dict[str, Any]] = []
    rcfg = spec.build_reward_cfg()
    dg_cfg = CausalDGSeedGateConfig(rebalance_bars=spec.rebalance_bars)
    for fi, sp in enumerate(splits_use):
        wv_list = val_weights_per_fold[fi]
        if all(x is not None for x in wv_list) and (sp.val_end - 1 - sp.val_start) >= 24:
            wv_batch = np.stack([x for x in wv_list if x is not None], axis=0)
            vm = eval_val_r6_metrics_batch(
                wv_batch, bundle_16, sp.val_start, sp.val_end,
                fee_rate=rcfg.fee_rate, impact_coef=rcfg.impact_coef,
                funding_reward_mult=rcfg.funding_reward_mult, w_cost_extra=rcfg.w_cost_extra,
                target_vol_ann=rcfg.target_vol_ann,
            )
            alpha, diag = compute_causal_dg_seed_weights(
                wv_batch, vm, bundle_16, sp.val_start, sp.val_end,
                cfg=dg_cfg, fee_rate=rcfg.fee_rate, impact_coef=rcfg.impact_coef,
                funding_reward_mult=rcfg.funding_reward_mult,
            )
            diag['refit'] = sp.refit
        else:
            alpha = np.full(S, 1.0 / float(S), dtype=np.float64)
            diag = {'refit': sp.refit, 'n_eff': float(S), 'lam_eb': 0.0}
        w_gated[sp.test_start:sp.test_end] = np.tensordot(
            alpha.astype(np.float32), seed_weights[:, sp.test_start:sp.test_end, :], axes=([0], [0])
        )
        alphas_all.append([round(float(x), 5) for x in alpha.tolist()])
        diags_all.append(diag)
    return w_gated, alphas_all, diags_all


def apply_heavy_side_c0_panel(
    weights_4h: np.ndarray,
    alive: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    w = np.asarray(weights_4h, dtype=np.float64)
    al = np.asarray(alive, dtype=bool)
    out = np.zeros_like(w, dtype=np.float32)
    for t in range(w.shape[0]):
        if np.any(al[t]) and float(np.sum(np.abs(w[t]))) > 1e-12:
            out[t] = project_c0_heavy_side_np(
                w[t], al[t], max_coin=max_coin, max_net=max_net, max_gross=max_gross
            ).astype(np.float32)
    return out


def _apply_opt08_v18_exec(
    bundle_16: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    quote_vol_4h: np.ndarray | None = None,
    target_aum_usd: float = 25e6,
) -> tuple[np.ndarray, str]:
    """Native Opt-08 V18 adaptive execution layer (auto-reconstructs causal quote vol from X_even on Colab!)."""
    return apply_v18_for_opt11(
        bundle_16, weights_4h, quote_vol_4h=quote_vol_4h,
        target_aum_usd=float(target_aum_usd), use_delisting_winddown=True,
    )


def _try_resolve_quote_vol(bundle_16: CryptoMarketBundle) -> tuple[np.ndarray, str]:
    data_d = (ROOT / 'data') if (ROOT / 'data').is_dir() else None
    return resolve_causal_4h_quote_vol(bundle_16, data_dir=data_d, end_exclusive='2026-09-01')


def _load_shrink50_or_vg_map(
    ckpt_dir: Path,
    fam_names: list[str] | tuple[Any, ...],
    bundle_16: CryptoMarketBundle,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for item in fam_names:
        fname = item if isinstance(item, str) else getattr(item, 'name', str(item))
        p = Path(ckpt_dir) / f'{fname}_oos.npz'
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            if meta.get('data_sha256') != bundle_16.data_sha256:
                continue
            if 'shrink50_weights' in z:
                w = np.asarray(z['shrink50_weights'], dtype=np.float32)
            elif 'seed_weights' in z and 'val_gated_weights' in z:
                w = (0.5 * np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
                     + 0.5 * np.asarray(z['val_gated_weights'], dtype=np.float32)).astype(np.float32)
            elif 'val_gated_weights' in z:
                w = np.asarray(z['val_gated_weights'], dtype=np.float32)
            else:
                w = np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0).astype(np.float32)
        out[fname] = apply_heavy_side_c0_panel(w, bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
    return out


def _host_ram_gb() -> float:
    try:
        return float(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
    except Exception:
        return 64.0


def fuse_v18_4h_with_1h_mtf(
    bundle_1h: CryptoMarketBundle,
    w_4h: np.ndarray,
    ts_4h: pd.DatetimeIndex,
    w_1h: np.ndarray,
    *,
    cfg: MTFOrthogonalFusionConfig | None = None,
):
    """Turnkey Opt-17 strict `+3h` zero-lookahead 4h + 1h orthogonal multi-timeframe fusion hook."""
    return fuse_mtf_orthogonal(bundle_1h, w_4h, w_1h, ts_4h=ts_4h, cfg=cfg)


def build_v18_pure_and_crossgen_ensembles(
    bundle_16: CryptoMarketBundle,
    v18_s50_map: dict[str, np.ndarray],
    *,
    legacy_maps: dict[str, dict[str, np.ndarray]] | None = None,
    quote_vol_4h: np.ndarray | None = None,
    n_seeds: int = 12,
    include_opt14_specialist: bool = True,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, Any]]:
    """Assemble strictly Charter-C0 Pure-V18 & Cross-Gen V7..V18 ensembles uniting Opt-07/08/09/12/14/15/18."""
    n18 = len(v18_s50_map) * int(n_seeds)
    ens_specs: list[tuple[str, np.ndarray]] = []
    meta_diags: dict[str, Any] = {}

    if quote_vol_4h is None:
        quote_vol_4h, qv_src = _try_resolve_quote_vol(bundle_16)
    else:
        qv_src = 'provided'
    meta_diags['opt08_qvol_source'] = qv_src

    # 0. Opt-14 Zero-Price-Leakage Carry/Basis Specialist Pillar (strictly C0, zero-momentum)
    pillars_for_rot = dict(v18_s50_map)
    role_map = {f.name: f.pillar_role for f in V18_FAMILIES}
    if include_opt14_specialist:
        w_opt14, diag14 = build_opt14_carry_basis_specialist_pillar(bundle_16)
        w_opt14_c0 = apply_heavy_side_c0_panel(w_opt14, bundle_16.alive)
        ens_specs.append(('V18_Pillar_Opt14_CarryBasisSpec_4h', w_opt14_c0))
        pillars_for_rot['V18_Pillar_Opt14_CarryBasisSpec_4h'] = w_opt14_c0
        role_map['V18_Pillar_Opt14_CarryBasisSpec_4h'] = 'carry'
        meta_diags['opt14_carry_basis_diag'] = diag14

    # 1. Pure-V18 Baseline & InvCorrDD Blends
    w_raw = apply_heavy_side_c0_panel(
        np.mean(np.stack(list(v18_s50_map.values()), axis=0), axis=0), bundle_16.alive
    )
    w_icdd = apply_heavy_side_c0_panel(
        apply_causal_invcorr_dd_blend(
            bundle_16, v18_s50_map,
            vol_window=84, corr_window=168, dd_k=30.0,
            rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False,
        ),
        bundle_16.alive,
    )

    # 2. Opt-07 V18 Anti-Whipsaw Scale-Down Shield + Smooth Soft-RP + Opt-08 V18 Adaptive Exec
    w_rp = apply_smooth_soft_rp_pre_deadband(bundle_16, w_icdd, max_net=0.05)
    w_aw = apply_v18_scale_down_anti_whipsaw_shield(bundle_16, w_rp, max_mult=1.0, max_net=0.05)
    w_aw_exec, _ = _apply_opt08_v18_exec(bundle_16, w_aw, quote_vol_4h=quote_vol_4h)

    # 3. Full V18 Defense-in-Depth Pillar Stack:
    #    Opt-12 Pillar Rotation -> Opt-15 Static-Bias Neutralizer -> Opt-18 Scale-Down Tail Shield -> Opt-08 Exec
    if len(pillars_for_rot) >= 2:
        w_rot, rot_diag = apply_momentum_crash_pillar_rotation_v18(
            bundle_16, pillars_for_rot, pillar_roles={k: role_map.get(k, 'auto') for k in pillars_for_rot}
        )
        meta_diags['opt12_pillar_rot_keys'] = list(pillars_for_rot.keys())
    else:
        w_rot = apply_momentum_crash_shield_causal(bundle_16, w_icdd)
    w_debias = apply_static_bias_neutralizer_causal(w_rot, bundle_16.alive, window=168, strength=0.25)
    w_tail = apply_scale_down_only_tail_control(bundle_16, w_debias)
    w_def_exec, _ = _apply_opt08_v18_exec(bundle_16, w_tail, quote_vol_4h=quote_vol_4h)

    ens_specs.extend([
        (f'V18_WtEns_{n18}S_Shrink50_Raw', w_raw),
        (f'V18_WtEns_{n18}S_Shrink50_InvCorrDD', w_icdd),
        (f'V18_WtEns_{n18}S_Opt07AntiWhipsaw_Opt08Exec_C0', w_aw_exec),
        (f'V18_WtEns_{n18}S_GrandDefense_Opt12_14_15_18_08_C0', w_def_exec),
    ])

    # 4. Cross-Gen V7..V18 Ensembles (Opt-07 V18 StrongDD SoftRP Meta + Anti-Whipsaw + Opt-15/18/08!)
    if legacy_maps:
        all_inc: dict[str, np.ndarray] = {}
        for _, m in legacy_maps.items():
            all_inc.update(m)
        all_inc.update(v18_s50_map)
        if len(all_inc) >= 6:
            w_pr_meta, _ = build_v18_prereg_strongdd_softrp_meta(
                bundle_16, all_inc, n_clusters=3, lag=2, max_net=0.05
            )
            w_pr_aw = apply_v18_scale_down_anti_whipsaw_shield(bundle_16, w_pr_meta, max_mult=1.0, max_net=0.05)
            w_pr_sb = apply_static_bias_neutralizer_causal(w_pr_aw, bundle_16.alive, window=168, strength=0.25)
            w_pr_ts = apply_scale_down_only_tail_control(bundle_16, w_pr_sb)
            w_pr_ex, _ = _apply_opt08_v18_exec(bundle_16, w_pr_ts, quote_vol_4h=quote_vol_4h)
            ens_specs.extend([
                (f'V7toV18_PreReg_AllInclusive_{len(all_inc)}F_SoftRP_C0', w_pr_meta),
                (f'V7toV18_PreReg_AllInclusive_{len(all_inc)}F_GrandDefense_C0', w_pr_ex),
            ])

        legacy_c1 = {
            k: v for gen in ('v7', 'v9', 'v11', 'v12')
            for k, v in legacy_maps.get(gen, {}).items()
            if ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
        }
        physics_prom = {
            k: v for gen in ('v13', 'v14', 'v15', 'v16', 'v17')
            for k, v in legacy_maps.get(gen, {}).items()
            if ('TopCrowd_48h' not in k and 'V16_Fam4' not in k)
        }
        physics_prom.update(v18_s50_map)
        if legacy_c1 and physics_prom:
            w_h_raw = apply_causal_hierarchical_cluster_invcorr_dd_blend(
                bundle_16, legacy_c1, physics_prom, max_net=0.50
            )
            w_h_c0 = apply_heavy_side_c0_panel(w_h_raw, bundle_16.alive)
            w_h_guard = apply_causal_4law_budget_guard(
                w_h_c0, bundle_16.X_odd, bundle_16.X_even, bundle_16.ret1,
                bundle_16.funding, bundle_16.vol_ref,
            )
            if isinstance(w_h_guard, tuple):
                w_h_guard = w_h_guard[0]
            w_h_sd = apply_scale_down_only_tail_control(
                bundle_16,
                apply_momentum_crash_shield_causal(
                    bundle_16, apply_static_bias_neutralizer_causal(w_h_guard, bundle_16.alive)
                ),
            )
            w_h_ex, _ = _apply_opt08_v18_exec(bundle_16, w_h_sd, quote_vol_4h=quote_vol_4h)
            ens_specs.extend([
                ('V7toV18_GrandApex_Hier2L_Unscaled_C0', w_h_c0),
                ('V7toV18_GrandApex_4LawGuard_ScaleDown_Exec_C0', w_h_ex),
            ])

    return ens_specs, meta_diags


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description='RL Crypto V18 Grand Synthesis GPU Runner (Round 2 Full Native Integration)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--bundle-dir', default=str(DEFAULT_BUNDLE_DIR))
    p.add_argument('--ckpt-dir', default=str(DEFAULT_CKPT_DIR))
    p.add_argument('--out-json', default=str(DEFAULT_OUT_JSON))
    p.add_argument('--panel-cache-dir', default=str(DEFAULT_PANEL_CACHE_DIR))
    p.add_argument('--only-family', type=int, default=None, help='Run single V18 family index 0..4')
    p.add_argument('--gpu-workers', type=int, default=4, help='Parallel CUDA worker processes (RAM-guarded)')
    p.add_argument('--assemble-from-ckpts', action='store_true')
    p.add_argument('--skip-cross-gen', action='store_true')
    for g in range(7, 18):
        p.add_argument(f'--v{g}-ckpt-dir', default=str(DEFAULT_CKPT_DIRS_BY_GEN[g]))
    args = p.parse_args(argv)

    tf32_disabled = enforce_exact_fp32_v18()
    dev = torch.device(args.device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        dev = torch.device('cpu')

    bundle_dir = Path(args.bundle_dir)
    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)
    odd_dim, even_dim = resolve_v18_state_dims(bundle_16, feature_mode='v18_universal')
    sib_status = {k: {'available': v['available'], 'module_name': v['module_name']}
                  for k, v in discover_v18_sibling_modules().items()}

    if args.smoke:
        base_cfg = CVaRSHACConfigV18(
            feature_mode='v18_universal', arch_mode='factor_isolated_v18',
            odd_dim=odd_dim, even_dim=even_dim,
            d_stream=8, d_even=16, d_model=24, d_critic=24, d_temp=8, seq_len=8,
            num_envs=4, horizon=4, total_iters=2, critic_epochs=1,
        )
        fams, seeds, splits_use = V18_FAMILIES[:2], SEEDS_V18_CPU, splits[:1]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfigV18(
            feature_mode='v18_universal', arch_mode='factor_isolated_v18',
            odd_dim=odd_dim, even_dim=even_dim,
            d_stream=16, d_even=40, d_model=48, d_critic=48, d_temp=12, seq_len=16,
            num_envs=24, horizon=24, total_iters=32, critic_epochs=3,
        )
        fams, seeds, splits_use = V18_FAMILIES, SEEDS_V18_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV18(
            feature_mode='v18_universal', arch_mode='factor_isolated_v18',
            odd_dim=odd_dim, even_dim=even_dim,
            d_stream=16, d_even=40, d_model=48, d_critic=48, d_temp=12, seq_len=16,
            num_envs=16, horizon=24, total_iters=32, critic_epochs=3,
        )
        fams, seeds, splits_use = V18_FAMILIES, SEEDS_V18_CPU, splits

    if args.only_family is not None:
        fams = (V18_FAMILIES[int(args.only_family)],)

    ram_gb = _host_ram_gb()
    print(
        f'[V18 Grand Synthesis R2] dev={dev} | tf32_disabled={tf32_disabled} | '
        f'dims=({odd_dim}o/{even_dim}e) | siblings={sum(v["available"] for v in sib_status.values())}/{len(sib_status)} | '
        f'ram={ram_gb:.1f}GB | seeds={len(seeds)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    families_out: dict[str, Any] = {}
    v18_eq_map: dict[str, np.ndarray] = {}
    v18_vg_map: dict[str, np.ndarray] = {}
    v18_s50_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    ckpt_tf32_flags: list[bool] = []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    panel_cache_dir = Path(args.panel_cache_dir)

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v18_signature(
            spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256,
            odd_dim=odd_dim, even_dim=even_dim,
        )
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                w_eq_c = np.asarray(z['equal_weight'], dtype=np.float32) if 'equal_weight' in z else np.mean(sw, axis=0).astype(np.float32)
                w_vg_c = np.asarray(z['dg_val_gated_weights'], dtype=np.float32) if 'dg_val_gated_weights' in z else w_eq_c
                w_s50_c = np.asarray(z['shrink50_weights'], dtype=np.float32) if 'shrink50_weights' in z else (0.5 * w_eq_c + 0.5 * w_vg_c).astype(np.float32)
                if meta.get('signature') == sig and meta.get('data_sha256') == bundle_16.data_sha256 and sw.shape == (len(seeds), T, N):
                    loaded = (sw, w_eq_c, w_vg_c, w_s50_c, meta)

        if loaded is not None:
            seed_weights, w_eq, w_val_gated, w_shrink50, meta = loaded
            fold_logs, eq_probe, elapsed = meta['fold_logs'], meta['equivariance_probe'], float(meta['elapsed_sec'])
            fold_seed_alphas, val_gate_diags = meta.get('fold_seed_alphas'), meta.get('val_gate_diags')
            if meta.get('gpu_name'):
                gpu_names_seen.append(str(meta['gpu_name']))
            ckpt_tf32_flags.append(bool(meta.get('allow_tf32_disabled', False)))
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path}', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing V18 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            val_weights_per_fold: list[list[np.ndarray | None]] = [[None] * len(seeds) for _ in range(len(splits_use))]
            fold_logs: list[dict[str, Any]] = []
            eq_probe = None

            shac_cfg = spec.build_shac_cfg(base_cfg, odd_dim=odd_dim, even_dim=even_dim)
            env_cfg, reward_cfg = spec.build_env_cfg(), spec.build_reward_cfg()
            t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
            t_paths = _ensure_v18_shared_panels(
                t_bundle, spec, env_cfg, 'u60' if spec.use_60_transfer else 'u16',
                odd_dim=odd_dim, even_dim=even_dim, cache_dir=panel_cache_dir,
            )
            e_paths = _ensure_v18_shared_panels(
                bundle_16, spec, env_cfg, 'u16',
                odd_dim=odd_dim, even_dim=even_dim, cache_dir=panel_cache_dir,
            )

            max_w_ram = 4 if ram_gb >= 24.0 else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_w_ram, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1

            if n_workers > 1:
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _v18_gpu_worker,
                        [
                            (wi, bkt, spec, shac_cfg, splits_use, bundle_dir, str(dev), t_paths, e_paths)
                            for wi, bkt in enumerate(buckets) if bkt
                        ],
                    )
                per_seed_logs: dict[int, list[dict[str, Any]]] = {}
                for w_tf32_off, chunk in worker_results:
                    tf32_disabled = tf32_disabled and bool(w_tf32_off)
                    for si, w_seed, w_vals, flogs, eq_p in chunk:
                        seed_weights[si] = w_seed
                        for fi, wv in enumerate(w_vals):
                            val_weights_per_fold[fi][si] = wv
                        per_seed_logs[si] = flogs
                        if eq_p is not None:
                            eq_probe = eq_p
                for si in range(len(seeds)):
                    fold_logs.extend(per_seed_logs[si])
            else:
                u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(bundle_16.symbols)]
                unclipped_idx = [] if (shac_cfg.use_v18_generalization and shac_cfg.u16_equal_treatment) else u16_idx_in_train
                t_env = FastV18CryptoEnv(
                    t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
                    feature_mode=spec.feature_mode, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
                    domain_shift_mask_idx=spec.domain_shift_mask_idx,
                    train_clip_ret=0.20 if spec.use_60_transfer else 0.0,
                    train_clip_fund=0.0055 if spec.use_60_transfer else 0.0,
                    unclipped_coin_idx=unclipped_idx,
                    precomputed_v_eff=np.load(t_paths[0]), precomputed_p_corr=np.load(t_paths[1]),
                    precomputed_d_odd=np.load(t_paths[2]), precomputed_d_even=np.load(t_paths[3]),
                    precomputed_mkt_beta=np.load(t_paths[4]), precomputed_m_mkt=np.load(t_paths[5]),
                )
                e_env = FastV18CryptoEnv(
                    bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
                    feature_mode=spec.feature_mode, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
                    domain_shift_mask_idx=spec.domain_shift_mask_idx,
                    precomputed_v_eff=np.load(e_paths[0]), precomputed_p_corr=np.load(e_paths[1]),
                    precomputed_d_odd=np.load(e_paths[2]), precomputed_d_even=np.load(e_paths[3]),
                    precomputed_mkt_beta=np.load(e_paths[4]), precomputed_m_mkt=np.load(e_paths[5]),
                )
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_v18_fold_seed(
                            t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                            seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                        val_weights_per_fold[fi][si] = flog.pop('w_val_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_v18_grand_invariants(
                                actor, critic, device=dev, n_coins_list=(60, 16),
                                seq_len=shac_cfg.seq_len, lambda_cvar=shac_cfg.lambda_cvar,
                                feature_mode=spec.feature_mode,
                            )

            w_eq = np.mean(seed_weights, axis=0).astype(np.float32)
            w_val_gated, fold_seed_alphas, val_gate_diags = _compute_dg_val_gated_weights_v18(
                seed_weights, val_weights_per_fold, bundle_16, splits_use, spec
            )
            w_shrink50 = (0.5 * w_eq + 0.5 * w_val_gated).astype(np.float32)
            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            ckpt_tf32_flags.append(bool(tf32_disabled))
            meta = {
                'signature': sig, 'data_sha256': bundle_16.data_sha256,
                'odd_dim': odd_dim, 'even_dim': even_dim, 'gpu_name': gname,
                'allow_tf32_disabled': bool(tf32_disabled), 'sibling_modules': sib_status,
                'fold_logs': fold_logs, 'fold_seed_alphas': fold_seed_alphas,
                'val_gate_diags': val_gate_diags, 'equivariance_probe': eq_probe,
                'elapsed_sec': elapsed,
            }
            _save_npz_atomic(
                ckpt_path,
                seed_weights=seed_weights, equal_weight=w_eq,
                val_gated_weights=w_val_gated, dg_val_gated_weights=w_val_gated,
                shrink50_weights=w_shrink50, meta=np.array(json.dumps(meta)),
            )

        v18_eq_map[spec.name] = w_eq
        v18_vg_map[spec.name] = w_val_gated
        v18_s50_map[spec.name] = w_shrink50

        families_out[spec.name] = {
            'spec': spec.to_dict(), 'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed, 'equivariance_probe': eq_probe,
            'metrics': eval_crypto_weight_matrix(bundle_16, w_shrink50),
            'metrics_dg_val_gated': eval_crypto_weight_matrix(bundle_16, w_val_gated),
            'metrics_equal_weight': eval_crypto_weight_matrix(bundle_16, w_eq),
            'val_gate_diags': val_gate_diags, 'fold_seed_alphas': fold_seed_alphas,
        }

    ens_specs: list[tuple[str, np.ndarray]] = []
    meta_diags: dict[str, Any] = {}
    if args.only_family is None:
        quote_vol_4h, _ = _try_resolve_quote_vol(bundle_16)
        legacy_maps: dict[str, dict[str, np.ndarray]] | None = None
        if not args.skip_cross_gen:
            def _load_leg(cdir: Path, flist) -> dict[str, np.ndarray]:
                rm, _ = _load_frozen_gen_map(cdir, flist, bundle_16.data_sha256)
                return {k: apply_heavy_side_c0_panel(v, bundle_16.alive) for k, v in rm.items()}

            v17_fams = (
                'V17_Fam1_GrandSynth_u60_Micro4_d48_24h',
                'V17_Fam2_u16_BasisDisloc_Compact32_24h',
                'V17_Fam3_u60_PureNonBasis_Ortho7_Compact32_24h',
                'V17_Fam4_u16_PriceBasis_Slow36h_LowTO',
            )
            legacy_maps = {
                'v7': _load_leg(Path(args.v7_ckpt_dir), V7_FAMILIES),
                'v8': _load_leg(Path(args.v8_ckpt_dir), V8_FAMILIES),
                'v9': _load_leg(Path(args.v9_ckpt_dir), V9_FAMILIES),
                'v10': _load_leg(Path(args.v10_ckpt_dir), V10_FAMILIES),
                'v11': _load_leg(Path(args.v11_ckpt_dir), V11_FAMILIES),
                'v12': _load_leg(Path(args.v12_ckpt_dir), V12_FAMILIES),
                'v13': _load_leg(Path(args.v13_ckpt_dir), V13_FAMILIES),
                'v14': _load_shrink50_or_vg_map(Path(args.v14_ckpt_dir), V14_FAMILIES, bundle_16),
                'v15': _load_shrink50_or_vg_map(Path(args.v15_ckpt_dir), V15_FAMILIES, bundle_16),
                'v16': _load_shrink50_or_vg_map(Path(args.v16_ckpt_dir), V16_FAMILIES, bundle_16),
                'v17': _load_shrink50_or_vg_map(Path(args.v17_ckpt_dir), v17_fams, bundle_16),
            }
        ens_specs, meta_diags = build_v18_pure_and_crossgen_ensembles(
            bundle_16, v18_s50_map, legacy_maps=legacy_maps, quote_vol_4h=quote_vol_4h, n_seeds=len(seeds),
        )

    ensembles_out: dict[str, Any] = {}
    for ename, wm in ens_specs:
        wm_c0 = apply_heavy_side_c0_panel(wm, bundle_16.alive)
        _save_npz_atomic(
            Path(args.ckpt_dir) / f'{ename}_oos.npz',
            weights_4h=wm_c0, data_sha256=np.array(bundle_16.data_sha256),
        )
        ev = eval_crypto_weight_matrix(bundle_16, wm_c0)
        aud = ev['risk_and_bias_audit']
        assert aud['max_coin_abs'] <= 0.1801, (ename, aud)
        assert aud['max_gross'] <= 2.0005, (ename, aud)
        assert aud['max_abs_net'] <= 0.0501, (ename, aud)
        assert aud['dead_coin_max_abs_w'] == 0.0, (ename, aud)
        assert aud['pre_oos_max_abs_w'] == 0.0, (ename, aud)
        ensembles_out[ename] = {'metrics': ev}

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    all_srs = (
        [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out]
        + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    )
    dsr_summary = {
        k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h'])
        for k in ensembles_out
    }

    report = {
        'version': 'rl_crypto_v18_grand_synthesis_r2',
        'device': str(dev),
        'allow_tf32_disabled': bool(all(ckpt_tf32_flags)) if ckpt_tf32_flags else bool(tf32_disabled),
        'odd_dim': odd_dim,
        'even_dim': even_dim,
        'sibling_modules': sib_status,
        'meta_diagnostics': meta_diags,
        'seeds': list(seeds),
        'families': families_out,
        'ensembles': ensembles_out,
        'dsr_summary': dsr_summary,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(report, indent=2).encode('utf-8')
    out_p.write_bytes(raw_bytes)
    sha_hex = hashlib.sha256(raw_bytes).hexdigest()
    out_p.with_suffix('.json.sha256').write_text(f'{sha_hex}  {out_p.name}\n', encoding='utf-8')
    print(f'[V18 Grand Synthesis R2] Saved report -> {out_p} (sha256={sha_hex[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()
