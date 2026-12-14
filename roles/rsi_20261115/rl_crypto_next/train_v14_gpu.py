"""RL Crypto V14 60-Agent Synthesized Structural-Orthogonality + Val-Gated Multi-GPU Runner.

48 Disjoint Seeds (7777..8888) x 4 Structurally Orthogonal Families = 288 Fold-Seeds:
  - V14_Fam1_ValGated_PhysicsFiLM_R6_S36_24h [L4]:
      Full 3-stream PhysicsFiLM + W4_09 fixed vol_jitter / h_step=0 warm-start / DD prior / 3-group grad clip /
      attached 6-bar sq6_pen / higher cost discipline (`w_cost_extra=1.05`) + W4_06 3-Window Val-SWA & EB_CondRG_Soft.
  - V14_Fam2_u16Native_PurePriceIdio_24h [T4]:
      u16-native + 80% bagging, 100% SEALED Pure Price/Idio (drops odd ch44 & carry/crowd/collision s_even!),
      funding_reward_mult=0.0, beta_neut=0.80, Val-SWA & EB_CondRG_Soft.
  - V14_Fam3_u16Native_BasisOnly_BetaNeut_24h [T4]:
      u16-native + 80% bagging, hard_mask_price=True & hard_mask_crowd=True, carry_mode='basis_only'
      (rk_b42_sh, rk_b6_sh, prem_e6, prem_e42, rk_prem6), beta_neut=0.90, ema_alpha=0.28, Val-SWA & EB_CondRG_Soft.
  - V14_Fam4_RegimeROO_TopCrowd_48h [L4]:
      S36 u60 transfer, hard_mask_price=True & hard_mask_carry=True (pure Top-Crowd ls_top_pos/rk_ls_top) +
      Rebalance-Only Macro Regime Risk-On/Off head [0.55, 1.30], reb=12 (48h), H=36 (3 full rebalances!), Val-SWA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    PURGE_BARS,
    CryptoEnvConfig,
    CryptoFoldSplit,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_invcorr_dd_blend,
    apply_causal_risk_parity_blend,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    FastV13CryptoEnv,
    RewardConfigV13,
    compute_causal_zca_corr_panel,
    compute_derived_physics_panels,
    compute_v13_eff_vol_panel,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    CVaRSHACConfigV14,
    build_v14_actor,
    build_v14_critic,
    compute_eb_condrg_fold_weights,
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
    probe_v14_equivariance,
    train_cvar_shac_v14_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import (
    DEFAULT_V7_CKPT_DIR,
    V7_FAMILIES,
    _compute_dsr,
    _save_npz_atomic,
)
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, _load_frozen_gen_map
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import DEFAULT_V11_CKPT_DIR, V11_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import DEFAULT_V12_CKPT_DIR, V12_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import DEFAULT_V13_CKPT_DIR, V13_FAMILIES

DEFAULT_V14_CKPT_DIR = NEXT_CKPT_ROOT / 'v14'
DEFAULT_V14_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v14_results.json'
SEEDS_V14_GPU: tuple[int, ...] = (7777, 7878, 7979, 8080, 8181, 8282, 8383, 8484, 8585, 8686, 8787, 8888)
SEEDS_V14_CPU: tuple[int, ...] = (7777, 7878)


@dataclass(frozen=True)
class V14FamilySpec:
    name: str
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
    use_regime_risk_head: bool = False
    critic_step_stride: int = 1
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.125
    beta_neut: float = 0.50
    eta_dro: float = 0.15
    w_cost_extra: float = 1.00
    w_dd_q: float = 0.08
    w_ulcer: float = 0.015
    w_sq6: float = 0.14
    w_sq1: float = 0.05
    u16_bag_frac: float = 0.80
    primary_tag: str | None = None

    def build_env_cfg(self) -> CryptoEnvConfig:
        return CryptoEnvConfig(
            rebalance_bars=self.rebalance_bars,
            ema_alpha=self.ema_alpha,
            deadband=self.deadband,
            vol_floor_rel=self.vol_floor_rel,
            vol_power=self.vol_power,
            squeeze_v6_mult=self.squeeze_v6_mult,
            corr_lam=self.corr_lam,
            dd_throttle_start=0.018,
            dd_throttle_slope=8.0,
        )

    def build_reward_cfg(self) -> RewardConfigV13:
        return RewardConfigV13(
            funding_reward_mult=self.funding_reward_mult,
            w_cost_extra=self.w_cost_extra,
            w_dd_q=self.w_dd_q,
            w_ulcer=self.w_ulcer,
            w_sq6=self.w_sq6,
            w_sq1=self.w_sq1,
        )

    def build_shac_cfg(self, base: CVaRSHACConfigV14) -> CVaRSHACConfigV14:
        d = base.to_dict()
        eff_horizon = min(self.horizon, int(base.horizon)) if int(base.horizon) < 8 else self.horizon
        eff_iters = min(self.total_iters, int(base.total_iters)) if int(base.total_iters) <= 4 else self.total_iters
        eff_d = min(self.d_model, int(base.d_model))
        d.update(
            d_model=eff_d,
            d_critic=eff_d,
            horizon=eff_horizon,
            total_iters=eff_iters,
            lambda_cvar=self.lambda_cvar,
            price_mode=self.price_mode,
            carry_mode=self.carry_mode,
            hard_mask_price=self.hard_mask_price,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            use_regime_risk_head=self.use_regime_risk_head,
            critic_step_stride=self.critic_step_stride,
            carry_dropout_p=self.carry_dropout_p,
            brake_strength=self.brake_strength,
            ema_cover=self.ema_cover,
            rel_share_cap=self.rel_share_cap,
            beta_neut=self.beta_neut,
            eta_dro=self.eta_dro,
            u16_bag_frac=self.u16_bag_frac,
        )
        return CVaRSHACConfigV14(**d)

    def to_dict(self) -> dict:
        return asdict(self)


V14_FAMILIES: tuple[V14FamilySpec, ...] = (
    V14FamilySpec(
        name='V14_Fam1_ValGated_PhysicsFiLM_R6_S36_24h',
        use_60_transfer=True,
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.30,
        deadband=0.008,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=24,
        total_iters=32,
        lambda_cvar=0.30,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        price_mode='full',
        carry_mode='full',
        brake_strength=0.35,
        ema_cover=0.68,
        rel_share_cap=0.125,
        beta_neut=0.50,
        eta_dro=0.15,
        w_cost_extra=1.05,
        w_dd_q=0.08,
        w_ulcer=0.015,
        w_sq6=0.14,
        w_sq1=0.05,
        primary_tag='PRIMARY_1',
    ),
    V14FamilySpec(
        name='V14_Fam2_u16Native_PurePriceIdio_24h',
        use_60_transfer=False,
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.32,
        deadband=0.007,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=24,
        total_iters=32,
        lambda_cvar=0.28,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.0,
        carry_dropout_p=0.0,
        price_mode='full',
        carry_mode='full',
        hard_mask_carry=True,
        hard_mask_crowd=True,  # 100% SEALED Pure Price/Idio (drops ch44 & carry/crowd s_even!)
        brake_strength=0.30,
        ema_cover=0.65,
        rel_share_cap=0.125,
        beta_neut=0.80,
        eta_dro=0.15,
        w_cost_extra=0.95,
        w_dd_q=0.07,
        w_ulcer=0.012,
        w_sq6=0.12,
        w_sq1=0.04,
        u16_bag_frac=0.80,
        primary_tag='PRIMARY_ORTHO',
    ),
    V14FamilySpec(
        name='V14_Fam3_u16Native_BasisOnly_BetaNeut_24h',
        use_60_transfer=False,
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.28,
        deadband=0.007,
        vol_floor_rel=0.84,
        vol_power=0.75,
        horizon=24,
        total_iters=32,
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.50,
        carry_dropout_p=0.0,
        price_mode='full',
        carry_mode='basis_only',  # W4_18: Pure Basis + Vol-Norm Basis Sharpe (drops raw funding!)
        hard_mask_price=True,
        hard_mask_crowd=True,
        brake_strength=0.35,
        ema_cover=0.70,
        rel_share_cap=0.120,
        beta_neut=0.90,
        eta_dro=0.15,
        w_cost_extra=1.00,
        w_dd_q=0.08,
        w_ulcer=0.015,
        w_sq6=0.14,
        w_sq1=0.05,
        u16_bag_frac=0.80,
        primary_tag='PRIMARY_BASIS',
    ),
    V14FamilySpec(
        name='V14_Fam4_RegimeROO_TopCrowd_48h',
        use_60_transfer=True,
        d_model=64,
        rebalance_bars=12,     # 48h low-TO cadence with H=36 => 3 full rebalances!
        ema_alpha=0.38,
        deadband=0.007,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=36,
        total_iters=28,
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.60,
        carry_dropout_p=0.0,
        price_mode='full',
        carry_mode='full',
        hard_mask_price=True,
        hard_mask_carry=True,  # W4_18: Pure Top-Crowd (ls_top_pos, rk_ls_top) + Macro Regime Risk-On/Off!
        use_regime_risk_head=True,
        critic_step_stride=2,
        brake_strength=0.35,
        ema_cover=0.70,
        rel_share_cap=0.125,
        beta_neut=0.75,
        eta_dro=0.15,
        w_cost_extra=0.90,
        w_dd_q=0.08,
        w_ulcer=0.015,
        w_sq6=0.12,
        w_sq1=0.04,
        primary_tag='PRIMARY_CROWD',
    ),
)


def resolve_device(req: str = 'auto') -> torch.device:
    if req == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(req)


def _v14_signature(spec: V14FamilySpec, base_cfg: CVaRSHACConfigV14, splits: list[CryptoFoldSplit], seeds: tuple[int, ...], b60_sha: str, b16_sha: str) -> dict:
    return {
        'version': 'rl_crypto_v14',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _atomic_npy_save(path: Path, arr: np.ndarray) -> None:
    """W4_09 + W4_17 atomic temp-file + os.replace write into /dev/shm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.stem}_', suffix='.tmp.npy', dir=str(path.parent))
    os.close(fd)
    try:
        np.save(tmp_name, arr)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _v14_shm_cache_paths(spec: V14FamilySpec, env_cfg: CryptoEnvConfig, b_sha: str, tag: str) -> tuple[Path, Path, Path, Path]:
    shm_root = Path('/dev/shm') if Path('/dev/shm').is_dir() else Path(tempfile.gettempdir())
    cdir = shm_root / 'rl_crypto_v14_cache'
    cdir.mkdir(parents=True, exist_ok=True)
    key = (
        f'{tag}_{b_sha[:12]}_w{env_cfg.corr_window}_l{int(round(env_cfg.corr_lam*1000))}'
        f'_v{int(round(env_cfg.vol_floor_rel*1000))}_vf{int(round(env_cfg.vol_floor*10000))}'
        f'_s{int(round(env_cfg.squeeze_v6_mult*1000))}_v252m720_zca1'
    )
    dkey = f'{tag}_{b_sha[:12]}_phys_v14'
    return cdir / f'{key}_veff.npy', cdir / f'{key}_pcorr.npy', cdir / f'{dkey}_dodd.npy', cdir / f'{dkey}_deven.npy'


def _ensure_v14_shared_panels(bundle, spec: V14FamilySpec, env_cfg: CryptoEnvConfig, tag: str) -> tuple[Path, Path, Path, Path]:
    p_veff, p_pcorr, p_dodd, p_deven = _v14_shm_cache_paths(spec, env_cfg, bundle.data_sha256, tag)
    if not p_veff.is_file():
        v_eff = compute_v13_eff_vol_panel(
            bundle, squeeze_v6_mult=env_cfg.squeeze_v6_mult, vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor
        )
        _atomic_npy_save(p_veff, v_eff)
    if not p_pcorr.is_file():
        p_corr = compute_causal_zca_corr_panel(
            bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam, half_inverse=True
        )
        _atomic_npy_save(p_pcorr, p_corr)
    if not (p_dodd.is_file() and p_deven.is_file()):
        d_odd, d_even = compute_derived_physics_panels(bundle)
        _atomic_npy_save(p_dodd, d_odd)
        _atomic_npy_save(p_deven, d_even)
    return p_veff, p_pcorr, p_dodd, p_deven


def _v14_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V14FamilySpec,
    shac_cfg: CVaRSHACConfigV14,
    splits_use: list[CryptoFoldSplit],
    bundle_dir: Path,
    dev_str: str,
    t_paths: tuple[Path, Path, Path, Path],
    e_paths: tuple[Path, Path, Path, Path],
) -> tuple[bool, list[tuple[int, np.ndarray, list[np.ndarray | None], list[dict], dict | None]]]:
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda_v14()
    tf32_off = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    assert tf32_off, 'Worker TF32 must be disabled!'
    dev = torch.device(dev_str)
    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=bundle_dir, end_exclusive='2026-09-01')
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
    u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(bundle_16.symbols)]
    t_veff_p, t_pcorr_p, t_dodd_p, t_deven_p = t_paths
    e_veff_p, e_pcorr_p, e_dodd_p, e_deven_p = e_paths
    t_env = FastV13CryptoEnv(
        t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        train_clip_ret=0.18 if spec.use_60_transfer else 0.0,
        train_clip_fund=0.0050 if spec.use_60_transfer else 0.0,
        unclipped_coin_idx=u16_idx_in_train,
        precomputed_v_eff=np.load(t_veff_p),
        precomputed_p_corr=np.load(t_pcorr_p),
        precomputed_d_odd=np.load(t_dodd_p),
        precomputed_d_even=np.load(t_deven_p),
    )
    e_env = FastV13CryptoEnv(
        bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        precomputed_v_eff=np.load(e_veff_p),
        precomputed_p_corr=np.load(e_pcorr_p),
        precomputed_d_odd=np.load(e_dodd_p),
        precomputed_d_even=np.load(e_deven_p),
    )
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    out: list[tuple[int, np.ndarray, list[np.ndarray | None], list[dict], dict | None]] = []
    for si, sd in seed_pairs:
        w_seed = np.zeros((T, N), dtype=np.float32)
        w_vals: list[np.ndarray | None] = []
        flogs: list[dict] = []
        eq_p: dict | None = None
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, critic, flog = train_cvar_shac_v14_fold_seed(
                t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start:sp.test_end] = flog.pop('w_test_oos')
            w_vals.append(flog.pop('w_val_oos'))
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_v14_equivariance(
                    actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar
                )
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, w_vals, flogs, eq_p))
    return tf32_off, out


def _compute_val_gated_weights(
    seed_weights: np.ndarray,
    val_weights_per_fold: list[list[np.ndarray | None]],
    bundle_16,
    splits_use: list[CryptoFoldSplit],
    spec: V14FamilySpec,
) -> tuple[np.ndarray, list[list[float]], list[dict]]:
    """Compute per-fold W4_06 EB_CondRG_Soft val-gated ensemble strictly using [val_start, val_end - 1)."""
    S, T, N = seed_weights.shape
    w_gated = np.zeros((T, N), dtype=np.float32)
    alphas_all: list[list[float]] = []
    diags_all: list[dict] = []
    reward_cfg = spec.build_reward_cfg()
    for fi, sp in enumerate(splits_use):
        wv_list = val_weights_per_fold[fi]
        if all(x is not None for x in wv_list) and (sp.val_end - 1 - sp.val_start) >= 24:
            wv_batch = np.stack([x for x in wv_list if x is not None], axis=0)
            vm = eval_val_r6_metrics_batch(
                wv_batch, bundle_16, sp.val_start, sp.val_end,
                fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
                funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
                target_vol_ann=reward_cfg.target_vol_ann,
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


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V14 60-Agent Multi-GPU Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V14_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--v8-ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v9-ckpt-dir', type=Path, default=DEFAULT_V9_CKPT_DIR)
    parser.add_argument('--v10-ckpt-dir', type=Path, default=DEFAULT_V10_CKPT_DIR)
    parser.add_argument('--v11-ckpt-dir', type=Path, default=DEFAULT_V11_CKPT_DIR)
    parser.add_argument('--v12-ckpt-dir', type=Path, default=DEFAULT_V12_CKPT_DIR)
    parser.add_argument('--v13-ckpt-dir', type=Path, default=DEFAULT_V13_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V14_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None)
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--assemble-from-ckpts', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda_v14()
    dev = resolve_device(args.device)
    t_all = time.perf_counter()

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV14(d_model=32, d_critic=32, num_envs=4, horizon=4, total_iters=3, critic_epochs=1)
        fams, seeds, splits_use = V14_FAMILIES[:2], SEEDS_V14_CPU, splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfigV14(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=3)
        fams, seeds, splits_use = V14_FAMILIES, SEEDS_V14_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV14(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=3)
        fams, seeds, splits_use = V14_FAMILIES, SEEDS_V14_CPU, splits

    if args.only_family is not None:
        fams = (fams[int(args.only_family)],)

    tf32_disabled = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    print(
        f'[V14 60-Agent Orthogonal+ValGated Runner] dev={dev} | tf32_disabled={tf32_disabled} | B={base_cfg.num_envs} '
        f'| d={base_cfg.d_model} | seeds={len(seeds)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    families_out: dict[str, dict] = {}
    v14_eq_map: dict[str, np.ndarray] = {}
    v14_vg_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    ckpt_tf32_flags: list[bool] = []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v14_signature(spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                wg = np.asarray(z['val_gated_weights'], dtype=np.float32) if 'val_gated_weights' in z else np.mean(sw, axis=0).astype(np.float32)
                if meta.get('signature') == sig and meta.get('data_sha256') == bundle_16.data_sha256 and sw.shape == (len(seeds), T, N):
                    loaded = (sw, wg, meta)

        if loaded is not None:
            seed_weights, w_val_gated, meta = loaded
            fold_logs, eq_probe, elapsed = meta['fold_logs'], meta['equivariance_probe'], float(meta['elapsed_sec'])
            fold_seed_alphas = meta.get('fold_seed_alphas')
            val_gate_diags = meta.get('val_gate_diags')
            if meta.get('gpu_name'):
                gpu_names_seen.append(str(meta['gpu_name']))
            ckpt_tf32_flags.append(bool(meta.get('allow_tf32_disabled', False)))
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path} (gpu={meta.get("gpu_name", "unknown")})', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing V14 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            val_weights_per_fold: list[list[np.ndarray | None]] = [[None] * len(seeds) for _ in range(len(splits_use))]
            fold_logs = []
            eq_probe = None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            p_probe = probe_v14_equivariance(
                build_v14_actor(shac_cfg, device=dev),
                build_v14_critic(shac_cfg, device=dev),
                device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar,
            )
            print(
                f'  [{spec.name}] reb={spec.rebalance_bars*4}h | H={shac_cfg.horizon} | iters={shac_cfg.total_iters} '
                f'| u60={spec.use_60_transfer} | mask=(P:{spec.hard_mask_price},C:{spec.hard_mask_carry},K:{spec.hard_mask_crowd}) '
                f'| carry={spec.carry_mode} | roo={spec.use_regime_risk_head} '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, rm={p_probe["reg_mult_sign_even_max_err"]:.2e}, Q10={p_probe["q10_sign_even_max_err"]:.2e})',
                flush=True,
            )

            ram_gb = 64.0
            try:
                ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
            except Exception:
                pass
            max_ram_workers = 4 if ram_gb >= 24.0 else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_ram_workers, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1
            if n_workers > 1:
                env_cfg = spec.build_env_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                t_paths = _ensure_v14_shared_panels(t_bundle, spec, env_cfg, 'u60' if spec.use_60_transfer else 'u16')
                e_paths = _ensure_v14_shared_panels(bundle_16, spec, env_cfg, 'u16')
                print(f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds (atomic /dev/shm panels)...', flush=True)
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _v14_gpu_worker,
                        [(wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_dir), str(dev), t_paths, e_paths) for wi, bkt in enumerate(buckets) if bkt],
                    )
                per_seed_logs: dict[int, list[dict]] = {}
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
                print(f'    [{spec.name}] completed all {len(seeds)*len(splits_use)} fold-seeds in {time.perf_counter() - t0:.1f}s ({n_workers}x GPU workers, tf32_off={tf32_disabled})', flush=True)
            else:
                env_cfg = spec.build_env_cfg()
                reward_cfg = spec.build_reward_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(bundle_16.symbols)]
                t_env = FastV13CryptoEnv(
                    t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
                    train_clip_ret=0.18 if spec.use_60_transfer else 0.0,
                    train_clip_fund=0.0050 if spec.use_60_transfer else 0.0,
                    unclipped_coin_idx=u16_idx_in_train,
                )
                e_env = FastV13CryptoEnv(bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev)
                total_tasks = len(seeds) * len(splits_use)
                done = 0
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_v14_fold_seed(
                            t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                            seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                        val_weights_per_fold[fi][si] = flog.pop('w_val_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_v14_equivariance(
                                actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar
                            )
                        done += 1
                        if done % 6 == 0 or done == total_tasks:
                            print(f'    [{spec.name}] trained {done}/{total_tasks} fold-seeds (t={time.perf_counter() - t0:.1f}s)', flush=True)

            # W4_06: Compute strictly purged per-fold EB_CondRG_Soft val-gated ensemble!
            w_val_gated, fold_seed_alphas, val_gate_diags = _compute_val_gated_weights(
                seed_weights, val_weights_per_fold, bundle_16, splits_use, spec
            )
            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            ckpt_tf32_flags.append(bool(tf32_disabled))
            meta = {
                'signature': sig,
                'data_sha256': bundle_16.data_sha256,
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
            _save_npz_atomic(ckpt_path, seed_weights=seed_weights, val_gated_weights=w_val_gated, meta=np.array(json.dumps(meta)))

        w_eq = np.mean(seed_weights, axis=0).astype(np.float32)
        v14_eq_map[spec.name] = w_eq
        v14_vg_map[spec.name] = w_val_gated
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
        # W4_06 Anti-Bias Dual Reporting: report Val-Gated (EB_CondRG_Soft) AND Equal-Weight side-by-side!
        families_out[spec.name] = {
            'spec': spec.to_dict(),
            'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'metrics': eval_crypto_weight_matrix(bundle_16, w_val_gated),
            'metrics_equal_weight': eval_crypto_weight_matrix(bundle_16, w_eq),
            'val_gate_diags': val_gate_diags,
            'fold_seed_alphas': fold_seed_alphas,
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n14 = len(fams) * len(seeds)
    ens_specs: list[tuple[str, np.ndarray]] = []
    if args.only_family is None:
        w_v14_vg_raw = np.mean(np.stack(list(v14_vg_map.values()), axis=0), axis=0).astype(np.float32)
        w_v14_eq_raw = np.mean(np.stack(list(v14_eq_map.values()), axis=0), axis=0).astype(np.float32)
        ens_specs.extend([
            (f'V14_WtEns_{n14}S_ValGated_Raw', w_v14_vg_raw),
            (f'V14_WtEns_{n14}S_EqualWt_Raw', w_v14_eq_raw),
            (
                f'V14_WtEns_{n14}S_ValGated_InvCorrDD_NoDoubleBrake',
                apply_causal_invcorr_dd_blend(
                    bundle_16, v14_vg_map, vol_window=84, corr_window=168, dd_k=30.0,
                    rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False, rel_share_cap=None,
                ),
            ),
            (
                f'V14_WtEns_{n14}S_ValGated_RiskParity',
                apply_causal_risk_parity_blend(bundle_16, v14_vg_map, vol_window=84, ema_alpha=0.80, rebalance_bars=6),
            ),
        ])

        v7_map, _ = _load_frozen_gen_map(Path(args.v7_ckpt_dir), V7_FAMILIES, bundle_16.data_sha256)
        v9_map, _ = _load_frozen_gen_map(Path(args.v9_ckpt_dir), V9_FAMILIES, bundle_16.data_sha256)
        v11_map, _ = _load_frozen_gen_map(Path(args.v11_ckpt_dir), V11_FAMILIES, bundle_16.data_sha256)
        v12_map, _ = _load_frozen_gen_map(Path(args.v12_ckpt_dir), V12_FAMILIES, bundle_16.data_sha256)
        v13_map, n13 = _load_frozen_gen_map(Path(args.v13_ckpt_dir), V13_FAMILIES, bundle_16.data_sha256)

        if v13_map:
            v13_v14 = {**v13_map, **v14_vg_map}
            ens_specs.append((
                f'V13V14_OrthoPhysics_{n13+n14}S_InvCorrDD_NoDoubleBrake',
                apply_causal_invcorr_dd_blend(
                    bundle_16, v13_v14, vol_window=84, corr_window=168, dd_k=30.0,
                    rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False, rel_share_cap=None,
                ),
            ))

        clean_prior = {
            k: v for k, v in {**v7_map, **v9_map, **v11_map, **v12_map}.items()
            if ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
        }
        if clean_prior:
            # 2-Level No-Double-Brake Cluster Blend: Cluster 1 = V7-V12 Carry/Slow; Cluster 2 = V13+V14 PhysicsFiLM/Ortho
            w_c1 = apply_causal_invcorr_dd_blend(
                bundle_16, clean_prior, vol_window=84, corr_window=168, dd_k=50.0,
                rebalance_bars=6, ema_alpha=0.55, deadband=0.005, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125,
            )
            c2_pool = {**v13_map, **v14_vg_map}
            w_c2 = apply_causal_invcorr_dd_blend(
                bundle_16, c2_pool, vol_window=84, corr_window=168, dd_k=30.0,
                rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False, rel_share_cap=None,
            )
            n_tot = sum(4 for k in clean_prior if k.startswith(('V7_', 'V9_'))) + sum(12 for k in clean_prior if k.startswith(('V11_', 'V12_'))) + n13 + n14
            ens_specs.append((
                f'V7toV14_2LevelApex_{n_tot}S_InvCorrDD_NoDoubleBrake',
                apply_causal_invcorr_dd_blend(
                    bundle_16, {'C1_V7V12': w_c1, 'C2_V13V14': w_c2}, vol_window=84, corr_window=168, dd_k=35.0,
                    rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False, rel_share_cap=None,
                ),
            ))

    ensembles_out: dict[str, dict] = {}
    for ename, wm in ens_specs:
        _save_npz_atomic(Path(args.ckpt_dir) / f'{ename}_oos.npz', weights_4h=wm, data_sha256=np.array(bundle_16.data_sha256))
        ensembles_out[ename] = {'metrics': eval_crypto_weight_matrix(bundle_16, wm)}

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [np.sum(v14_vg_map[fn][prev_ix] * bundle_16.ret1[oix] - v14_vg_map[fn][prev_ix] * bundle_16.funding[oix], axis=1) for fn in fam_names]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    dsr_summary = {k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h']) for k in ensembles_out}

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    # W4_17 strict provenance verification on CPU assembly!
    all_tf32_off = bool(all(ckpt_tf32_flags)) if ckpt_tf32_flags else bool(tf32_disabled)

    report = {
        'version': 'rl_crypto_v14',
        'device': 'cuda' if uniq_gpus else str(dev),
        'gpu_name': gpu_label,
        'allow_tf32_disabled': all_tf32_off,
        'elapsed_sec': round(sum(float(families_out[k]['elapsed_sec']) for k in families_out), 2) if args.assemble_from_ckpts else round(time.perf_counter() - t_all, 2),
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
        'dsr_sensitivity_v14': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V14 60-Agent Orthogonal+ValGated Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        sp = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
        eq_note = ''
        if 'metrics_equal_weight' in entry:
            me = entry['metrics_equal_weight']
            eq_note = f' [EqWt:{me["cost1"]["sharpe_4h"]:+.2f}/{me["cost2"]["sharpe_4h"]:+.2f}]'
        print(
            f'{k:46s} 1x={c1["sharpe_4h"]:+.2f} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} '
            f'MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} TO={c1["ann_turnover_x"]:.1f}x '
            f'exTRX={sb["ex_trx_1x_sr"]:+.2f}/{sb["ex_trx_2x_sr"]:+.2f} '
            f'XRP={sb["xrp_net_pnl_pct"]:+.1f}% pos={sb["pos_coins"]}/16 Bear={m["bear_sr_1x"]:+.2f} JulAug={sp:+.2f}{eq_note}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()
