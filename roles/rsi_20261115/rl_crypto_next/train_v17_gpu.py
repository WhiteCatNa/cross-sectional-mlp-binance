"""RL Crypto V17 Grand Synthesis Multi-GPU Runner (Opt-03..Opt-09 Culmination).

48 Disjoint Fresh Seeds (11313..12424) x 4 Genuinely Orthogonal V17 Families = 288 Fold-Seeds:
  - [0] V17_Fam1_GrandSynth_u60_Micro4_d48_24h [L4, u60->u16]:
      Full Opt-03 67-odd/42-even physics laws + Opt-09 R8/Sup1 R22 Micro4 domain-shift mask
      (0, 1, 2, 14) + calibrated Opt-04 generalization (SubUniverseCoinDropout, AvailModDrop
      mask_brake_oi=False, AntitheticRB + mild vol jitter, moderate V-REx K=4, gentle RegimeSampler,
      EMA+SWA) + Opt-05 V17.4 reward + Opt-06 d48 Temporal/PairDiff/Inertial actor (reb=6, H=24).
  - [1] V17_Fam2_u16_BasisDisloc_Compact32_24h [L4/T4, u16-native]:
      Sealed Pure Basis + Opt-03 Slow Basis/Dislocation channels (hard_mask_price=True,
      hard_mask_crowd=True, carry_mode='basis_only'), Compact32 (d=32), u16-native (reb=6, H=24).
  - [2] V17_Fam3_u60_PureNonBasis_Ortho7_Compact32_24h [L4, u60->u16]:
      Sealed Pure Non-Basis Orthogonal Pillar (hard_mask_carry=True, clean price + Opt-03's
      non-basis physics laws ch58..66 sealing ch44 & ch62, ZERO directional basis/funding),
      u60->u16 with Micro4 domain mask + V-REx + Compact32 (reb=6, H=24).
  - [3] V17_Fam4_u16_PriceBasis_Slow36h_LowTO [L4/T4, u16-native]:
      Crowd-sealed Price + Basis slow 36h cadence (reb=9, H=36) with g_max=0.45 ultra-low-TO
      inertial head + V17.4 high-breakeven reward, u16-native.

Saves `seed_weights`, `val_gated_weights`, `equal_weight`, AND `shrink50_weights` (0.5*EqWt + 0.5*ValGated)
per family, then builds strictly Charter-C0 (`max_abs_net <= 0.0500`) Pure-V17 and Cross-Gen V7..V17
ensembles combining Opt-07 GARCH Low-Kurtosis overlay + Opt-08 LOCKED_UNIFORM_R3_CFG Heavy-Side C0!
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    PURGE_BARS,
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
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    compute_eb_condrg_fold_weights,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    compute_causal_ew_mkt_beta_panel,
    compute_causal_row_norm_zca_panel,
)
from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import (
    CVaRSHACConfigV17,
    DOMAIN_SHIFT_MASK_7_IDX,
    DOMAIN_SHIFT_MASK_MICRO4_IDX,
    FastV17CryptoEnv,
    V17RewardConfig,
    V17_STATE_EVEN_DIM,
    V17_STATE_ODD_DIM,
    build_v17_actor,
    build_v17_calibrated_gen_config,
    build_v17_critic,
    compute_v17_physics_panels,
    enforce_exact_fp32_v17,
    probe_v17_grand_invariants,
    train_cvar_shac_v17_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt import (
    apply_causal_garch_dvol_tailcap_overlay,
    build_prereg_40f_strongdd_autohier,
    project_c0_heavy_side_np,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    apply_causal_trade_throttle,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import DEFAULT_V7_CKPT_DIR, V7_FAMILIES, _compute_dsr, _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR, V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import DEFAULT_V11_CKPT_DIR, V11_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import DEFAULT_V12_CKPT_DIR, V12_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import DEFAULT_V13_CKPT_DIR, V13_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import DEFAULT_V14_CKPT_DIR, V14_FAMILIES, _atomic_npy_save
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import DEFAULT_V15_CKPT_DIR, V15_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import DEFAULT_V16_CKPT_DIR, V16_FAMILIES

DEFAULT_V17_CKPT_DIR = NEXT_CKPT_ROOT / 'v17'
DEFAULT_V17_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v17_results.json'

# Fresh disjoint V17 seeds strictly disjoint from V7..V16 (V16 used 10101..11212)
SEEDS_V17_GPU: tuple[int, ...] = (
    11313, 11414, 11515, 11616, 11717, 11818,
    11919, 12020, 12121, 12222, 12323, 12424,
)
SEEDS_V17_CPU: tuple[int, ...] = (11313, 11414)


@dataclass(frozen=True)
class V17FamilySpec:
    """Turnkey V17 Grand Synthesis family specification."""

    name: str
    use_60_transfer: bool
    d_model: int = 48
    d_critic: int = 48
    d_temp: int = 16
    seq_len: int = 16
    n_heads: int = 4
    d_qk: int = 6
    use_temporal: bool = True
    use_inertial_head: bool = True
    inertia_g_max: float = 0.55
    rebalance_bars: int = 6
    ema_alpha: float = 0.28
    deadband: float = 0.008
    vol_floor_rel: float = 0.82
    vol_power: float = 0.80
    horizon: int = 24
    total_iters: int = 32
    critic_step_stride: int = 1
    lambda_cvar: float = 0.32
    corr_lam: float = 0.35
    squeeze_v6_mult: float = 0.85
    funding_reward_mult: float = 0.85
    carry_dropout_p: float = 0.35
    price_mode: str = 'clean'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    w_cost_extra: float = 0.55
    to_budget_ann: float = 24.0
    use_high_be_reward: bool = False
    domain_shift_mask_idx: tuple[int, ...] = ()
    enable_sub_universe_drop: bool = True
    enable_modality_drop: bool = True
    enable_vrex: bool = True
    primary_tag: str = 'V17_GRANDSYNTH'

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

    def build_reward_cfg(self) -> V17RewardConfig:
        if self.use_high_be_reward:
            return dataclasses.replace(
                V17RewardConfig.for_4h_high_be(),
                funding_reward_mult=self.funding_reward_mult,
                w_cost_extra=self.w_cost_extra,
                to_budget_ann=self.to_budget_ann,
            )
        return dataclasses.replace(
            V17RewardConfig.for_4h(),
            funding_reward_mult=self.funding_reward_mult,
            w_cost_extra=self.w_cost_extra,
            to_budget_ann=self.to_budget_ann,
        )

    def build_shac_cfg(
        self,
        base: CVaRSHACConfigV17,
        *,
        odd_dim: int = V17_STATE_ODD_DIM,
        even_dim: int = V17_STATE_EVEN_DIM,
    ) -> CVaRSHACConfigV17:
        smoke_like = (int(base.total_iters) <= 4) or (int(base.horizon) < 8)
        eff_h = min(self.horizon, int(base.horizon)) if smoke_like else self.horizon
        eff_it = min(self.total_iters, int(base.total_iters)) if smoke_like else self.total_iters
        eff_d = min(self.d_model, int(base.d_model)) if smoke_like else self.d_model
        eff_dc = min(self.d_critic, int(base.d_critic)) if smoke_like else self.d_critic
        eff_dt = min(self.d_temp, int(base.d_temp)) if smoke_like else self.d_temp
        eff_seq = min(self.seq_len, int(base.seq_len)) if smoke_like else self.seq_len

        gen_cfg = build_v17_calibrated_gen_config(
            use_60_transfer=self.use_60_transfer,
            hard_mask_crowd=self.hard_mask_crowd,
            enable_sub_universe=self.enable_sub_universe_drop,
            enable_modality_drop=self.enable_modality_drop,
            enable_vrex=self.enable_vrex,
            enable_equiv_aug=True,
            enable_regime_sampler=True,
        )
        return CVaRSHACConfigV17(
            odd_dim=int(odd_dim),
            even_dim=int(even_dim),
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
            lambda_cvar=self.lambda_cvar,
            carry_dropout_p=self.carry_dropout_p,
            use_v17_generalization=True,
            u16_equal_treatment=True,
            use_ema_swa_blend=True,
            gen_cfg=gen_cfg,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['domain_shift_mask_idx'] = list(self.domain_shift_mask_idx)
        return d


# 4 Genuinely Orthogonal Pre-Registered V17 Grand Synthesis Families
V17_FAMILIES: tuple[V17FamilySpec, ...] = (
    V17FamilySpec(
        name='V17_Fam1_GrandSynth_u60_Micro4_d48_24h',
        use_60_transfer=True,
        d_model=48, d_critic=48, d_temp=16, seq_len=16,
        inertia_g_max=0.55,
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.80,
        horizon=24, total_iters=32, critic_step_stride=1,
        lambda_cvar=0.32, funding_reward_mult=0.85, carry_dropout_p=0.35,
        price_mode='clean', carry_mode='full',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_crowd=False,
        use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
        w_cost_extra=0.55, to_budget_ann=24.0,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=True, enable_vrex=True,
        primary_tag='V17_1_GRANDSYNTH_D48',
    ),
    V17FamilySpec(
        name='V17_Fam2_u16_BasisDisloc_Compact32_24h',
        use_60_transfer=False,
        d_model=32, d_critic=32, d_temp=12, seq_len=16,
        inertia_g_max=0.50,
        rebalance_bars=6, ema_alpha=0.25, deadband=0.010,
        vol_floor_rel=0.84, vol_power=0.75,
        horizon=24, total_iters=28, critic_step_stride=1,
        lambda_cvar=0.32, funding_reward_mult=0.50, carry_dropout_p=0.0,
        price_mode='clean', carry_mode='basis_only',
        hard_mask_price=True, hard_mask_carry=False, hard_mask_crowd=True,
        use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.90,
        w_cost_extra=0.65, to_budget_ann=22.0,
        domain_shift_mask_idx=(),
        enable_sub_universe_drop=True, enable_modality_drop=False, enable_vrex=True,
        primary_tag='V17_2_BASISDISLOC_D32',
    ),
    V17FamilySpec(
        name='V17_Fam3_u60_PureNonBasis_Ortho7_Compact32_24h',
        use_60_transfer=True,
        d_model=32, d_critic=32, d_temp=12, seq_len=16,
        inertia_g_max=0.50,
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.80,
        horizon=24, total_iters=30, critic_step_stride=1,
        lambda_cvar=0.32, funding_reward_mult=0.0, carry_dropout_p=0.0,
        price_mode='clean', carry_mode='full',
        hard_mask_price=False, hard_mask_carry=True, hard_mask_crowd=False,
        use_prem42_mkt_vol=False,
        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.80,
        w_cost_extra=0.55, to_budget_ann=24.0,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=True, enable_vrex=True,
        primary_tag='V17_3_PURENONBASIS_ORTHO7',
    ),
    V17FamilySpec(
        name='V17_Fam4_u16_PriceBasis_Slow36h_LowTO',
        use_60_transfer=False,
        d_model=48, d_critic=48, d_temp=16, seq_len=18,
        inertia_g_max=0.45,
        rebalance_bars=9, ema_alpha=0.32, deadband=0.009,
        vol_floor_rel=0.82, vol_power=0.78,
        horizon=36, total_iters=30, critic_step_stride=2,
        lambda_cvar=0.34, funding_reward_mult=0.40, carry_dropout_p=0.30,
        price_mode='clean', carry_mode='basis_only',
        hard_mask_price=False, hard_mask_carry=False, hard_mask_crowd=True,
        use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.85,
        w_cost_extra=0.65, to_budget_ann=18.0, use_high_be_reward=True,
        domain_shift_mask_idx=DOMAIN_SHIFT_MASK_MICRO4_IDX,
        enable_sub_universe_drop=True, enable_modality_drop=False, enable_vrex=True,
        primary_tag='V17_4_PRICEBASIS_36H_LOWTO',
    ),
)


def _v17_signature(
    spec: V17FamilySpec,
    base_cfg: CVaRSHACConfigV17,
    splits: list[CryptoFoldSplit],
    seeds: tuple[int, ...],
    b60_sha: str,
    b16_sha: str,
    *,
    odd_dim: int,
    even_dim: int,
) -> dict[str, Any]:
    return {
        'version': 'rl_crypto_v17',
        'odd_dim': int(odd_dim),
        'even_dim': int(even_dim),
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg, odd_dim=odd_dim, even_dim=even_dim).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _ensure_v17_shared_panels(
    bundle: CryptoMarketBundle,
    spec: V17FamilySpec,
    env_cfg: CryptoEnvConfig,
    tag: str,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    shm_root = Path('/dev/shm') if Path('/dev/shm').is_dir() else Path(tempfile.gettempdir())
    cdir = shm_root / 'rl_crypto_v17_cache'
    cdir.mkdir(parents=True, exist_ok=True)
    key = (
        f'{tag}_{bundle.data_sha256[:12]}_w{env_cfg.corr_window}_l{int(round(env_cfg.corr_lam * 1000))}'
        f'_v{int(round(env_cfg.vol_floor_rel * 1000))}_s{int(round(env_cfg.squeeze_v6_mult * 1000))}_rn1'
    )
    dkey = f'{tag}_{bundle.data_sha256[:12]}_v17phys_o{V17_STATE_ODD_DIM}_e{V17_STATE_EVEN_DIM}'
    mkey = f'{tag}_{bundle.data_sha256[:12]}_prem42_r{max(int(env_cfg.rebalance_bars), 6)}_m{int(spec.use_prem42_mkt_vol)}'
    p_veff = cdir / f'{key}_veff.npy'
    p_pcorr = cdir / f'{key}_pcorr_rn.npy'
    p_dodd = cdir / f'{dkey}_dodd.npy'
    p_deven = cdir / f'{dkey}_deven.npy'
    p_mbeta = cdir / f'{dkey}_ewbeta.npy'
    p_mmkt = cdir / f'{mkey}_mmkt.npy'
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
        do, de = compute_v17_physics_panels(bundle)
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


def _v17_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V17FamilySpec,
    shac_cfg: CVaRSHACConfigV17,
    splits_use: list[CryptoFoldSplit],
    bundle_dir: Path,
    dev_str: str,
    t_paths: tuple[Path, Path, Path, Path, Path, Path],
    e_paths: tuple[Path, Path, Path, Path, Path, Path],
):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    tf32_off = enforce_exact_fp32_v17()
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
    unclipped_idx = [] if (shac_cfg.use_v17_generalization and shac_cfg.u16_equal_treatment) else u16_idx_in_train

    t_env = FastV17CryptoEnv(
        t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        domain_shift_mask_idx=spec.domain_shift_mask_idx,
        train_clip_ret=0.20 if spec.use_60_transfer else 0.0,
        train_clip_fund=0.0055 if spec.use_60_transfer else 0.0,
        unclipped_coin_idx=unclipped_idx,
        precomputed_v_eff=np.load(t_paths[0]), precomputed_p_corr=np.load(t_paths[1]),
        precomputed_d_odd=np.load(t_paths[2]), precomputed_d_even=np.load(t_paths[3]),
        precomputed_mkt_beta=np.load(t_paths[4]), precomputed_m_mkt=np.load(t_paths[5]),
    )
    e_env = FastV17CryptoEnv(
        bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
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
            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start:sp.test_end] = flog.pop('w_test_oos')
            w_vals.append(flog.pop('w_val_oos'))
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_v17_grand_invariants(
                    actor, critic, device=dev, n_coins_list=(60, 16), seq_len=shac_cfg.seq_len, lambda_cvar=shac_cfg.lambda_cvar
                )
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, w_vals, flogs, eq_p))
    return tf32_off, out


def _compute_val_gated_weights_v17(
    seed_weights: np.ndarray,
    val_weights_per_fold: list[list[np.ndarray | None]],
    bundle_16: CryptoMarketBundle,
    splits_use: list[CryptoFoldSplit],
    spec: V17FamilySpec,
) -> tuple[np.ndarray, list[list[float]], list[dict[str, Any]]]:
    S, T, N = seed_weights.shape
    w_gated = np.zeros((T, N), dtype=np.float32)
    alphas_all: list[list[float]] = []
    diags_all: list[dict[str, Any]] = []
    rcfg = spec.build_reward_cfg()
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
            alpha, diag = compute_eb_condrg_fold_weights(wv_batch, vm, rebalance_bars=spec.rebalance_bars)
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
    """Strictly sign-odd, permutation-equivariant row-wise Heavy-Side Hard C0 projection (`max_abs_net <= 0.05`)."""
    w = np.asarray(weights_4h, dtype=np.float64)
    al = np.asarray(alive, dtype=bool)
    out = np.zeros_like(w, dtype=np.float32)
    for t in range(w.shape[0]):
        if np.any(al[t]) and float(np.sum(np.abs(w[t]))) > 1e-12:
            out[t] = project_c0_heavy_side_np(
                w[t], al[t], max_coin=max_coin, max_net=max_net, max_gross=max_gross
            ).astype(np.float32)
    return out


def _load_shrink50_or_vg_map(
    ckpt_dir: Path,
    fams,
    bundle_16: CryptoMarketBundle,
    *,
    apply_c0_hs: bool = True,
) -> dict[str, np.ndarray]:
    """Load `shrink50_weights` (0.5*EqWt + 0.5*ValGated) when available (V14..V17), enforcing Heavy-Side C0."""
    out: dict[str, np.ndarray] = {}
    for spec in fams:
        p = Path(ckpt_dir) / f'{spec.name}_oos.npz'
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            if meta.get('data_sha256') != bundle_16.data_sha256:
                continue
            if 'shrink50_weights' in z:
                w = np.asarray(z['shrink50_weights'], dtype=np.float32)
            elif 'seed_weights' in z and 'val_gated_weights' in z:
                w_eq = np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
                w_vg = np.asarray(z['val_gated_weights'], dtype=np.float32)
                w = (0.5 * w_eq + 0.5 * w_vg).astype(np.float32)
            elif 'val_gated_weights' in z:
                w = np.asarray(z['val_gated_weights'], dtype=np.float32)
            else:
                w = np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0).astype(np.float32)
        if apply_c0_hs:
            w = apply_heavy_side_c0_panel(w, bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
        out[spec.name] = w
    return out


def _apply_opt08_uniform_r3(
    bundle_16: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    quote_vol_4h: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Apply Opt-08 LOCKED_UNIFORM_R3_CFG (gracefully disabling AUM part-cap if raw data/ absent on Colab)."""
    if quote_vol_4h is not None:
        cfg_use = LOCKED_UNIFORM_R3_CFG
        w_out = apply_causal_trade_throttle(bundle_16, weights_4h, cfg_use, quote_vol_4h=quote_vol_4h)
        return w_out, True
    cfg_no_part = dataclasses.replace(LOCKED_UNIFORM_R3_CFG, part_cap_aum=0.0)
    w_out = apply_causal_trade_throttle(bundle_16, weights_4h, cfg_no_part, quote_vol_4h=None)
    return w_out, False


def _try_load_quote_vol(bundle_16: CryptoMarketBundle) -> np.ndarray | None:
    try:
        if (ROOT / 'data').is_dir():
            return load_causal_4h_quote_vol(bundle_16, data_dir=ROOT / 'data', end_exclusive='2026-09-01')
    except Exception:
        return None
    return None


def _host_ram_gb() -> float:
    try:
        return float(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
    except Exception:
        return 64.0


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='RL Crypto V17 Grand Synthesis Multi-GPU Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V17_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--v8-ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v9-ckpt-dir', type=Path, default=DEFAULT_V9_CKPT_DIR)
    parser.add_argument('--v10-ckpt-dir', type=Path, default=DEFAULT_V10_CKPT_DIR)
    parser.add_argument('--v11-ckpt-dir', type=Path, default=DEFAULT_V11_CKPT_DIR)
    parser.add_argument('--v12-ckpt-dir', type=Path, default=DEFAULT_V12_CKPT_DIR)
    parser.add_argument('--v13-ckpt-dir', type=Path, default=DEFAULT_V13_CKPT_DIR)
    parser.add_argument('--v14-ckpt-dir', type=Path, default=DEFAULT_V14_CKPT_DIR)
    parser.add_argument('--v15-ckpt-dir', type=Path, default=DEFAULT_V15_CKPT_DIR)
    parser.add_argument('--v16-ckpt-dir', type=Path, default=DEFAULT_V16_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V17_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None)
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--assemble-from-ckpts', action='store_true')
    parser.add_argument('--skip-cross-gen', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    tf32_disabled = enforce_exact_fp32_v17()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    t_all = time.perf_counter()

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    # Dynamically confirm state dimensions directly from Opt-03 physics panels (67-odd/42-even in v4)
    d_o_probe, d_e_probe = compute_v17_physics_panels(bundle_16)
    odd_dim = int(bundle_16.X_odd.shape[-1] + 2 + d_o_probe.shape[-1])
    even_dim = int(bundle_16.X_even.shape[-1] + 6 + d_e_probe.shape[-1])

    if args.smoke:
        base_cfg = CVaRSHACConfigV17(
            odd_dim=odd_dim, even_dim=even_dim,
            d_model=24, d_critic=24, d_temp=8, seq_len=8,
            num_envs=4, horizon=4, total_iters=2, critic_epochs=1,
        )
        fams, seeds, splits_use = V17_FAMILIES[:2], SEEDS_V17_CPU, splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfigV17(
            odd_dim=odd_dim, even_dim=even_dim,
            d_model=48, d_critic=48, d_temp=16, seq_len=16,
            num_envs=16, horizon=24, total_iters=32, critic_epochs=3,
        )
        fams, seeds, splits_use = V17_FAMILIES, SEEDS_V17_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV17(
            odd_dim=odd_dim, even_dim=even_dim,
            d_model=48, d_critic=48, d_temp=16, seq_len=16,
            num_envs=16, horizon=24, total_iters=32, critic_epochs=3,
        )
        fams, seeds, splits_use = V17_FAMILIES, SEEDS_V17_CPU, splits

    if args.only_family is not None:
        fams = (V17_FAMILIES[int(args.only_family)],)

    ram_gb = _host_ram_gb()
    print(
        f'[V17 Grand Synthesis Runner] dev={dev} | tf32_disabled={tf32_disabled} | '
        f'dims=({odd_dim}o/{even_dim}e) | ram={ram_gb:.1f}GB | seeds={len(seeds)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    families_out: dict[str, Any] = {}
    v17_eq_map: dict[str, np.ndarray] = {}
    v17_vg_map: dict[str, np.ndarray] = {}
    v17_s50_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    ckpt_tf32_flags: list[bool] = []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v17_signature(
            spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256,
            odd_dim=odd_dim, even_dim=even_dim,
        )
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                w_eq_c = np.asarray(z['equal_weight'], dtype=np.float32) if 'equal_weight' in z else np.mean(sw, axis=0).astype(np.float32)
                w_vg_c = np.asarray(z['val_gated_weights'], dtype=np.float32) if 'val_gated_weights' in z else w_eq_c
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
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path} (gpu={meta.get("gpu_name", "unknown")})', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing V17 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            val_weights_per_fold: list[list[np.ndarray | None]] = [[None] * len(seeds) for _ in range(len(splits_use))]
            fold_logs: list[dict[str, Any]] = []
            eq_probe = None

            shac_cfg = spec.build_shac_cfg(base_cfg, odd_dim=odd_dim, even_dim=even_dim)
            a_init = build_v17_actor(shac_cfg, device=dev, odd_dim=odd_dim, even_dim=even_dim)
            c_init = build_v17_critic(shac_cfg, device=dev, odd_dim=odd_dim, even_dim=even_dim)
            n_a_params = sum(p.numel() for p in a_init.parameters())
            n_c_params = sum(p.numel() for p in c_init.parameters())
            p_probe = probe_v17_grand_invariants(
                a_init, c_init, device=dev, n_coins_list=(60, 16), seq_len=shac_cfg.seq_len, lambda_cvar=shac_cfg.lambda_cvar
            )
            del a_init, c_init
            print(
                f'  [{spec.name}] params=(A:{n_a_params},C:{n_c_params}) | reb={spec.rebalance_bars * 4}h | H={shac_cfg.horizon} '
                f'| iters={shac_cfg.total_iters} | u60={spec.use_60_transfer} | dmask={list(spec.domain_shift_mask_idx)} '
                f'| mask=(P:{spec.hard_mask_price},C:{spec.hard_mask_carry},K:{spec.hard_mask_crowd}) '
                f'| eq=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, Q10={p_probe["q10_sign_even_max_err"]:.2e}, '
                f'perm={p_probe["perm_max_err"]:.2e}, caus={p_probe["causal_prefix_max_err"]:.2e})',
                flush=True,
            )

            # Host-RAM guard (matches Colab L4 53GB -> 4 workers, T4 12.7GB -> 2 workers)
            max_w_ram = 4 if ram_gb >= 24.0 else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_w_ram, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1

            if n_workers > 1:
                env_cfg = spec.build_env_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                t_paths = _ensure_v17_shared_panels(t_bundle, spec, env_cfg, 'u60' if spec.use_60_transfer else 'u16')
                e_paths = _ensure_v17_shared_panels(bundle_16, spec, env_cfg, 'u16')
                print(
                    f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds '
                    f'(ram={ram_gb:.1f}GB, max_w_ram={max_w_ram})...',
                    flush=True,
                )
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _v17_gpu_worker,
                        [
                            (wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_dir), str(dev), t_paths, e_paths)
                            for wi, bkt in enumerate(buckets)
                            if bkt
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
                print(
                    f'    [{spec.name}] completed all {len(seeds) * len(splits_use)} fold-seeds '
                    f'in {time.perf_counter() - t0:.1f}s ({n_workers}x GPU workers)',
                    flush=True,
                )
            else:
                env_cfg, reward_cfg = spec.build_env_cfg(), spec.build_reward_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(bundle_16.symbols)]
                unclipped_idx = [] if (shac_cfg.use_v17_generalization and shac_cfg.u16_equal_treatment) else u16_idx_in_train
                t_env = FastV17CryptoEnv(
                    t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
                    use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
                    domain_shift_mask_idx=spec.domain_shift_mask_idx,
                    train_clip_ret=0.20 if spec.use_60_transfer else 0.0,
                    train_clip_fund=0.0055 if spec.use_60_transfer else 0.0,
                    unclipped_coin_idx=unclipped_idx,
                )
                e_env = FastV17CryptoEnv(
                    bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
                    use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
                    domain_shift_mask_idx=spec.domain_shift_mask_idx,
                    precomputed_d_odd=d_o_probe, precomputed_d_even=d_e_probe,
                )
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_v17_fold_seed(
                            t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                            seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                        val_weights_per_fold[fi][si] = flog.pop('w_val_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_v17_grand_invariants(
                                actor, critic, device=dev, n_coins_list=(60, 16),
                                seq_len=shac_cfg.seq_len, lambda_cvar=shac_cfg.lambda_cvar,
                            )

            w_eq = np.mean(seed_weights, axis=0).astype(np.float32)
            w_val_gated, fold_seed_alphas, val_gate_diags = _compute_val_gated_weights_v17(
                seed_weights, val_weights_per_fold, bundle_16, splits_use, spec
            )
            # Hybrid Seed-Bagging per Opt-09 Rounds 3-6: Shrink50 = 0.5*EqWt + 0.5*ValGated!
            w_shrink50 = (0.5 * w_eq + 0.5 * w_val_gated).astype(np.float32)
            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            ckpt_tf32_flags.append(bool(tf32_disabled))
            meta = {
                'signature': sig,
                'data_sha256': bundle_16.data_sha256,
                'odd_dim': odd_dim,
                'even_dim': even_dim,
                'gpu_name': gname,
                'allow_tf32_disabled': bool(tf32_disabled),
                'torch_version': torch.__version__,
                'cuda_version': torch.version.cuda,
                'fold_logs': fold_logs,
                'fold_seed_alphas': fold_seed_alphas,
                'val_gate_diags': val_gate_diags,
                'equivariance_probe': eq_probe,
                'elapsed_sec': elapsed,
            }
            _save_npz_atomic(
                ckpt_path,
                seed_weights=seed_weights,
                equal_weight=w_eq,
                val_gated_weights=w_val_gated,
                shrink50_weights=w_shrink50,
                meta=np.array(json.dumps(meta)),
            )

        v17_eq_map[spec.name] = w_eq
        v17_vg_map[spec.name] = w_val_gated
        v17_s50_map[spec.name] = w_shrink50

        per_seed = []
        for si, sd in enumerate(seeds):
            sm = eval_crypto_weight_matrix(bundle_16, seed_weights[si])
            per_seed.append({
                'seed': int(sd),
                'sharpe_4h_1x': sm['cost1']['sharpe_4h'],
                'sharpe_4h_2x': sm['cost2']['sharpe_4h'],
                'ex_btc_alpha_sr_1x': sm['cost1']['ex_btc_alpha_sharpe_1d'],
                'ex_trx_1x_sr': sm['stress_and_breadth']['ex_trx_1x_sr'],
                'xrp_net_pnl_pct': sm['stress_and_breadth']['xrp_net_pnl_pct'],
                'mdd_pct_1x': sm['cost1']['mdd_pct'],
                'calmar_1x': sm['cost1']['calmar'],
                'ann_turnover_x': sm['cost1']['ann_turnover_x'],
            })
        ss_srs = [x['sharpe_4h_1x'] for x in per_seed]
        g_means = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
        g_stds = [fl['gate_std'] for fl in fold_logs if fl.get('gate_std') is not None]
        hold_fracs = [fl['mean_hold_frac'] for fl in fold_logs if fl.get('mean_hold_frac') is not None]
        families_out[spec.name] = {
            'spec': spec.to_dict(),
            'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'metrics': eval_crypto_weight_matrix(bundle_16, w_shrink50),
            'metrics_val_gated': eval_crypto_weight_matrix(bundle_16, w_val_gated),
            'metrics_equal_weight': eval_crypto_weight_matrix(bundle_16, w_eq),
            'val_gate_diags': val_gate_diags,
            'fold_seed_alphas': fold_seed_alphas,
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
            'mean_inertial_hold_frac': round(float(np.mean(hold_fracs)), 4) if hold_fracs else None,
        }

    # ==========================================================================
    # Pure-V17 & Full Cross-Gen V7..V17 Strictly Charter-C0 Ensembles
    # ==========================================================================
    n17 = len(fams) * len(seeds)
    ens_specs: list[tuple[str, np.ndarray]] = []
    opt08_part_cap_active = False
    if args.only_family is None:
        quote_vol_4h = _try_load_quote_vol(bundle_16)

        # 1. Pure-V17 Ensembles (Shrink50 hybrid seed-bagging + Opt-07 GARCH + Opt-08 Locked Uniform R3)
        w_v17_raw = apply_heavy_side_c0_panel(
            np.mean(np.stack(list(v17_s50_map.values()), axis=0), axis=0),
            bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0,
        )
        w_v17_icdd = apply_heavy_side_c0_panel(
            apply_causal_invcorr_dd_blend(
                bundle_16, v17_s50_map,
                vol_window=84, corr_window=168, dd_k=30.0,
                rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False,
            ),
            bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0,
        )
        w_v17_garch = apply_causal_garch_dvol_tailcap_overlay(
            bundle_16, w_v17_icdd,
            stagger_bars=2, target_vol_ann=0.095, max_mult=3.0,
            garch_hl=4.0, garch_L=18, garch_mult=1.20, use_corr24=True,
            dvol_win=42, dvol_ceil_ratio=0.82, dd_throttle_k=1.5, dd_z0=0.20,
            cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
            w_db=0.006, derisk_drop=0.16, max_net=0.05, post_heavy_side=True,
        )
        w_v17_garch_u, opt08_part_cap_active = _apply_opt08_uniform_r3(
            bundle_16, w_v17_garch, quote_vol_4h=quote_vol_4h
        )
        ens_specs.extend([
            (f'V17_WtEns_{n17}S_Shrink50_Raw', w_v17_raw),
            (f'V17_WtEns_{n17}S_Shrink50_InvCorrDD', w_v17_icdd),
            (f'V17_WtEns_{n17}S_Opt07GARCH_Opt08Uniform_C0', w_v17_garch_u),
        ])

        # 2. Cross-Gen V7..V17 Ensembles (resuming existing V7..V16 checkpoints seamlessly when present!)
        if not args.skip_cross_gen:
            def _load_legacy_c0(cdir: Path, flist) -> dict[str, np.ndarray]:
                raw_m, _ = _load_frozen_gen_map(cdir, flist, bundle_16.data_sha256)
                return {
                    k: apply_heavy_side_c0_panel(v, bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
                    for k, v in raw_m.items()
                }

            v7_map = _load_legacy_c0(Path(args.v7_ckpt_dir), V7_FAMILIES)
            v8_map = _load_legacy_c0(Path(args.v8_ckpt_dir), V8_FAMILIES)
            v9_map = _load_legacy_c0(Path(args.v9_ckpt_dir), V9_FAMILIES)
            v10_map = _load_legacy_c0(Path(args.v10_ckpt_dir), V10_FAMILIES)
            v11_map = _load_legacy_c0(Path(args.v11_ckpt_dir), V11_FAMILIES)
            v12_map = _load_legacy_c0(Path(args.v12_ckpt_dir), V12_FAMILIES)
            v13_map = _load_legacy_c0(Path(args.v13_ckpt_dir), V13_FAMILIES)
            v14_map = _load_shrink50_or_vg_map(Path(args.v14_ckpt_dir), V14_FAMILIES, bundle_16, apply_c0_hs=True)
            v15_map = _load_shrink50_or_vg_map(Path(args.v15_ckpt_dir), V15_FAMILIES, bundle_16, apply_c0_hs=True)
            v16_map = _load_shrink50_or_vg_map(Path(args.v16_ckpt_dir), V16_FAMILIES, bundle_16, apply_c0_hs=True)

            # 2a. Zero-Cherry-Pick All-Inclusive PreReg 44F Benchmark (Opt-07 StrongDD AutoHier + HeavySide C0)
            all_inc = {
                **v7_map, **v8_map, **v9_map, **v10_map, **v11_map, **v12_map,
                **v13_map, **v14_map, **v15_map, **v16_map, **v17_s50_map,
            }
            if len(all_inc) >= 6:
                w_pr_unsc, _ = build_prereg_40f_strongdd_autohier(
                    bundle_16, all_inc,
                    n_clusters=3, sr_beta_in=0.50, dd_k_raw=50.0, mdd_k_raw=25.0,
                    dd_k_out_raw=40.0, cov_window=336, lag=2, max_net=0.05,
                )
                w_pr_garch = apply_causal_garch_dvol_tailcap_overlay(
                    bundle_16, w_pr_unsc,
                    stagger_bars=2, target_vol_ann=0.092, max_mult=3.0,
                    garch_hl=5.0, garch_L=18, garch_mult=1.20, use_corr24=True,
                    dvol_win=42, dvol_ceil_ratio=0.78, dd_throttle_k=2.0, dd_z0=0.12,
                    cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.18, w_db=0.007, max_net=0.05, post_heavy_side=True,
                )
                w_pr_garch_u, _ = _apply_opt08_uniform_r3(bundle_16, w_pr_garch, quote_vol_4h=quote_vol_4h)
                ens_specs.extend([
                    (f'V7toV17_PreReg_AllInclusive_{len(all_inc)}F_C0', w_pr_unsc),
                    (f'V7toV17_PreReg_AllInclusive_{len(all_inc)}F_GARCH_Uniform_C0', w_pr_garch_u),
                ])

            # 2b. Full Cross-Gen Grand Apex (Hier2L NoClone + V17 + Opt-07 GARCH + Opt-08 Locked Uniform R3 C0)
            legacy_c1 = {
                k: v for k, v in {**v7_map, **v9_map, **v11_map, **v12_map}.items()
                if ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
            }
            physics_prom = {
                k: v for k, v in {**v13_map, **v14_map, **v15_map, **v16_map, **v17_s50_map}.items()
                if ('TopCrowd_48h' not in k and 'V16_Fam4' not in k)
            }
            if legacy_c1 and physics_prom:
                w_h_un_raw = apply_causal_hierarchical_cluster_invcorr_dd_blend(
                    bundle_16, legacy_c1, physics_prom, max_net=0.50
                )
                w_h_un = apply_heavy_side_c0_panel(w_h_un_raw, bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
                w_h_garch = apply_causal_garch_dvol_tailcap_overlay(
                    bundle_16, w_h_un,
                    stagger_bars=2, target_vol_ann=0.095, max_mult=3.0,
                    garch_hl=4.0, garch_L=18, garch_mult=1.20, use_corr24=True,
                    dvol_win=42, dvol_ceil_ratio=0.82, dd_throttle_k=1.5, dd_z0=0.20,
                    cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
                    w_db=0.006, derisk_drop=0.16, max_net=0.05, post_heavy_side=True,
                )
                w_h_bal_u, _ = _apply_opt08_uniform_r3(bundle_16, w_h_garch, quote_vol_4h=quote_vol_4h)
                ens_specs.extend([
                    ('V7toV17_GrandApex_Hier2L_Unscaled_C0', w_h_un),
                    ('V7toV17_GrandApex_GARCH_Uniform_Bal_C0', w_h_bal_u),
                ])

    ensembles_out: dict[str, Any] = {}
    for ename, wm in ens_specs:
        wm_c0 = apply_heavy_side_c0_panel(wm, bundle_16.alive, max_coin=0.18, max_net=0.05, max_gross=2.0)
        _save_npz_atomic(
            Path(args.ckpt_dir) / f'{ename}_oos.npz',
            weights_4h=wm_c0,
            data_sha256=np.array(bundle_16.data_sha256),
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
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [
        np.sum(v17_s50_map[fn][prev_ix] * bundle_16.ret1[oix] - v17_s50_map[fn][prev_ix] * bundle_16.funding[oix], axis=1)
        for fn in fam_names
    ]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = (
        [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out]
        + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    )
    dsr_summary = {
        k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h'])
        for k in ensembles_out
    }

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    all_tf32_off = bool(all(ckpt_tf32_flags)) if ckpt_tf32_flags else bool(tf32_disabled)

    report = {
        'version': 'rl_crypto_v17',
        'device': 'cuda' if uniq_gpus else str(dev),
        'gpu_name': gpu_label,
        'allow_tf32_disabled': all_tf32_off,
        'odd_dim': odd_dim,
        'even_dim': even_dim,
        'opt08_part_cap_active': opt08_part_cap_active,
        'elapsed_sec': (
            round(sum(float(families_out[k]['elapsed_sec']) for k in families_out), 2)
            if args.assemble_from_ckpts
            else round(time.perf_counter() - t_all, 2)
        ),
        'data_sha256': bundle_16.data_sha256,
        'train_60_data_sha256': bundle_60.data_sha256,
        'symbols_16': bundle_16.symbols,
        'symbols_60_count': len(bundle_60.symbols),
        'purge_bars': PURGE_BARS,
        'seeds': list(seeds),
        'base_cvar_shac_cfg': base_cfg.to_dict(),
        'splits': [s.to_dict() for s in splits_use],
        'inter_family_return_corr': {
            'families': fam_names,
            'matrix': [[round(float(x), 4) for x in row] for row in corr_mat.tolist()],
            'mean_offdiag_corr': round(float(np.mean(offdiag)), 4),
        },
        'dsr_sensitivity_v17': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V17 Grand Synthesis Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb, au = m['cost1'], m['cost2'], m['stress_and_breadth'], m['risk_and_bias_audit']
        sp = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
        print(
            f'{k:52s} 1x={c1["sharpe_4h"]:+.2f} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x Ret={c1["ann_ret_pct"]:+.1f}% MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} '
            f'TO={c1["ann_turnover_x"]:.1f}x exTRX={sb["ex_trx_1x_sr"]:+.2f} XRP={sb["xrp_net_pnl_pct"]:+.1f}% '
            f'pos={sb["pos_coins"]}/16 Bear={m["bear_sr_1x"]:+.2f} JA={sp:+.2f} MaxN={au["max_abs_net"]:.4f}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()
