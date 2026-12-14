"""RL Crypto V13 40-Agent Synthesized Breakthrough Multi-GPU Runner.

48 Disjoint Seeds (6565..7676) x 4 Genuinely Orthogonal Families = 288 Fold-Seeds:
  - V13_Fam1_PhysicsFiLM_R6_S36_24h:
      Full PhysicsFiLM+Collision V13 actor (48 odd + 35 even channels incl. 11 derived microstructure laws),
      R6_Hybrid_VolUlcerCost non-hacking reward, 24h cadence (H=24, B=16, 32it), S36 causal stratified u60 bagging,
      ZCA P_corr^{1/2} (0.35), gentle anti-overfit SqueezeBrake (0.35), soft BTC-beta neut (0.50), Q10 CVaR_20%.
  - V13_Fam2_PurePriceIdio_u16Native_24h:
      u16-NATIVE (use_60_transfer=False + 80% coin bagging, W3_10 fix for u44 negative-IC momentum poisoning!),
      HARD-MASKS BOTH Carry AND Crowd streams (`funding_reward_mult=0.0`), soft BTC-beta neut (0.80),
      forcing a genuinely orthogonal Price/Idio/Volume/Pullback alpha sleeve (`rho < 0.25`).
  - V13_Fam3_BasisSharpe_BetaNeut_24h:
      Drops stale 7d funding (`f_168/rk_f168`), anchors on vol-normalized Basis Sharpe (`rk_b42_sh/rk_b6_sh`) +
      Beta-Neutralized Carry Sharpe (`rk_f42_bneut`) + clean `ls_top_pos`, strong BTC-beta neut (0.90).
  - V13_Fam4_Slow36h_Recency24m_R6_S36:
      36h low-turnover cadence (H=27 => 3 full rebalances) + controlled mild causal recency (`HL=24m`, 50/50 mix)
      + higher cost stress (`w_cost_extra=0.65`) for ultra-high 2x/3x Sharpe resilience.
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
    apply_causal_sharpe_vol_blend,
)
from roles.rsi_20261115.rl_crypto_next.models_v9_gpu import enforce_exact_fp32_cuda
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    CVaRSHACConfigV13,
    FastV13CryptoEnv,
    RewardConfigV13,
    build_v13_actor,
    build_v13_critic,
    compute_causal_zca_corr_panel,
    compute_derived_physics_panels,
    compute_v13_eff_vol_panel,
    probe_v13_equivariance,
    train_cvar_shac_v13_fold_seed,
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

DEFAULT_V13_CKPT_DIR = NEXT_CKPT_ROOT / 'v13'
DEFAULT_V13_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v13_results.json'
SEEDS_V13_GPU: tuple[int, ...] = (6565, 6666, 6767, 6868, 6969, 7070, 7171, 7272, 7373, 7474, 7575, 7676)
SEEDS_V13_CPU: tuple[int, ...] = (6565, 6666)


@dataclass(frozen=True)
class V13FamilySpec:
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
    carry_mode: str = 'full'
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.125
    beta_neut: float = 0.50
    eta_dro: float = 0.15
    recency_halflife_months: float = 0.0
    w_cost_extra: float = 0.50
    w_dd_q: float = 0.030
    w_ulcer: float = 0.006
    w_sq6: float = 0.035
    w_sq1: float = 0.020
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

    def build_shac_cfg(self, base: CVaRSHACConfigV13) -> CVaRSHACConfigV13:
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
            carry_mode=self.carry_mode,
            hard_mask_carry=self.hard_mask_carry,
            hard_mask_crowd=self.hard_mask_crowd,
            carry_dropout_p=self.carry_dropout_p,
            brake_strength=self.brake_strength,
            ema_cover=self.ema_cover,
            rel_share_cap=self.rel_share_cap,
            beta_neut=self.beta_neut,
            eta_dro=self.eta_dro,
            recency_halflife_months=self.recency_halflife_months,
            u16_bag_frac=self.u16_bag_frac,
        )
        return CVaRSHACConfigV13(**d)

    def to_dict(self) -> dict:
        return asdict(self)


V13_FAMILIES: tuple[V13FamilySpec, ...] = (
    V13FamilySpec(
        name='V13_Fam1_PhysicsFiLM_R6_S36_24h',
        use_60_transfer=True,
        d_model=64,
        rebalance_bars=6,    # 24h cadence with H=24 => 4 full rebalance steps
        ema_alpha=0.35,
        deadband=0.006,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=24,          # B=16 x H=24 x 32it = 12,288 transitions
        total_iters=32,
        lambda_cvar=0.30,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        carry_mode='full',
        brake_strength=0.35, # A06 calibrated non-overfit SqueezeBrake
        ema_cover=0.68,
        rel_share_cap=0.125,
        beta_neut=0.50,
        eta_dro=0.15,
        w_cost_extra=0.50,
        primary_tag='PRIMARY_1',
    ),
    V13FamilySpec(
        name='V13_Fam2_PurePriceIdio_u16Native_24h',
        use_60_transfer=False,  # W3_10 fix: u16-native + 80% bagging eliminates u44 negative-IC momentum poisoning!
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.35,
        deadband=0.005,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=24,
        total_iters=32,
        lambda_cvar=0.28,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.0,
        carry_dropout_p=0.0,
        hard_mask_carry=True,
        hard_mask_crowd=True,  # Hard-zero BOTH Carry & Crowd (Agents 06 & 09 + W3_10!)
        brake_strength=0.30,
        ema_cover=0.65,
        rel_share_cap=0.125,
        beta_neut=0.80,
        eta_dro=0.15,
        w_cost_extra=0.45,
        u16_bag_frac=0.80,
        primary_tag='PRIMARY_ORTHO',
    ),
    V13FamilySpec(
        name='V13_Fam3_BasisSharpe_BetaNeut_24h',
        use_60_transfer=True,
        d_model=64,
        rebalance_bars=6,
        ema_alpha=0.35,
        deadband=0.006,
        vol_floor_rel=0.84,
        vol_power=0.75,
        horizon=24,
        total_iters=32,
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.60,
        carry_dropout_p=0.40,
        carry_mode='basis_fast',  # W3_07: Vol-normalized Basis Sharpe (rk_b42_sh/rk_b6_sh) + Beta-Neut Carry Sharpe
        brake_strength=0.35,
        ema_cover=0.70,
        rel_share_cap=0.120,
        beta_neut=0.90,
        eta_dro=0.15,
        w_cost_extra=0.50,
        primary_tag='PRIMARY_2',
    ),
    V13FamilySpec(
        name='V13_Fam4_Slow36h_Recency24m_R6_S36',
        use_60_transfer=True,
        d_model=64,
        rebalance_bars=9,    # 36h slow cadence with H=27 => 3 full rebalance steps
        ema_alpha=0.38,
        deadband=0.006,
        vol_floor_rel=0.82,
        vol_power=0.80,
        horizon=27,
        total_iters=28,
        lambda_cvar=0.34,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.80,
        carry_dropout_p=0.40,
        carry_mode='full',
        brake_strength=0.35,
        ema_cover=0.70,
        rel_share_cap=0.125,
        beta_neut=0.50,
        eta_dro=0.15,
        recency_halflife_months=24.0,
        w_cost_extra=0.65,   # Ultra-high 2x/3x Sharpe cost resilience
    ),
)


def resolve_device(req: str = 'auto') -> torch.device:
    if req == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(req)


def _v13_signature(spec: V13FamilySpec, base_cfg: CVaRSHACConfigV13, splits: list[CryptoFoldSplit], seeds: tuple[int, ...], b60_sha: str, b16_sha: str) -> dict:
    return {
        'version': 'rl_crypto_v13',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _v13_shm_cache_paths(spec: V13FamilySpec, env_cfg: CryptoEnvConfig, b_sha: str, tag: str) -> tuple[Path, Path, Path, Path]:
    shm_root = Path('/dev/shm') if Path('/dev/shm').is_dir() else Path(tempfile.gettempdir())
    cdir = shm_root / 'rl_crypto_v13_cache'
    cdir.mkdir(parents=True, exist_ok=True)
    key = f'{tag}_{b_sha[:12]}_w{env_cfg.corr_window}_l{int(round(env_cfg.corr_lam*1000))}_v{int(round(env_cfg.vol_floor_rel*1000))}_s{int(round(env_cfg.squeeze_v6_mult*1000))}'
    dkey = f'{tag}_{b_sha[:12]}_phys_v13'
    return cdir / f'{key}_veff.npy', cdir / f'{key}_pcorr.npy', cdir / f'{dkey}_dodd.npy', cdir / f'{dkey}_deven.npy'


def _ensure_v13_shared_panels(bundle, spec: V13FamilySpec, env_cfg: CryptoEnvConfig, tag: str) -> tuple[Path, Path, Path, Path]:
    p_veff, p_pcorr, p_dodd, p_deven = _v13_shm_cache_paths(spec, env_cfg, bundle.data_sha256, tag)
    if not p_veff.is_file():
        v_eff = compute_v13_eff_vol_panel(
            bundle, squeeze_v6_mult=env_cfg.squeeze_v6_mult, vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor
        )
        np.save(p_veff, v_eff)
    if not p_pcorr.is_file():
        p_corr = compute_causal_zca_corr_panel(
            bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam, half_inverse=True
        )
        np.save(p_pcorr, p_corr)
    if not (p_dodd.is_file() and p_deven.is_file()):
        d_odd, d_even = compute_derived_physics_panels(bundle)
        np.save(p_dodd, d_odd)
        np.save(p_deven, d_even)
    return p_veff, p_pcorr, p_dodd, p_deven


def _v13_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V13FamilySpec,
    shac_cfg: CVaRSHACConfigV13,
    splits_use: list[CryptoFoldSplit],
    bundle_dir: Path,
    dev_str: str,
    t_paths: tuple[Path, Path, Path, Path],
    e_paths: tuple[Path, Path, Path, Path],
) -> tuple[bool, list[tuple[int, np.ndarray, list[dict], dict | None]]]:
    """Run disjoint seeds in an independent CUDA process with /dev/shm cached panels & verified TF32=False."""
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda()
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
        t_bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        train_clip_ret=0.18 if spec.use_60_transfer else 0.0,
        train_clip_fund=0.0050 if spec.use_60_transfer else 0.0,
        unclipped_coin_idx=u16_idx_in_train,
        precomputed_v_eff=np.load(t_veff_p),
        precomputed_p_corr=np.load(t_pcorr_p),
        precomputed_d_odd=np.load(t_dodd_p),
        precomputed_d_even=np.load(t_deven_p),
    )
    e_env = FastV13CryptoEnv(
        bundle_16,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        precomputed_v_eff=np.load(e_veff_p),
        precomputed_p_corr=np.load(e_pcorr_p),
        precomputed_d_odd=np.load(e_dodd_p),
        precomputed_d_even=np.load(e_deven_p),
    )
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    out: list[tuple[int, np.ndarray, list[dict], dict | None]] = []
    for si, sd in seed_pairs:
        w_seed = np.zeros((T, N), dtype=np.float32)
        flogs: list[dict] = []
        eq_p: dict | None = None
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, critic, flog = train_cvar_shac_v13_fold_seed(
                t_bundle,
                bundle_16,
                sp,
                env_cfg,
                reward_cfg,
                shac_cfg,
                seed=int(sd * 100 + fi),
                device=dev,
                train_env_cached=t_env,
                eval_env_cached=e_env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start:sp.test_end] = flog.pop('w_test_oos')
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_v13_equivariance(
                    actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar
                )
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, flogs, eq_p))
    return tf32_off, out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V13 20-Agent Synthesized Multi-GPU Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V13_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--v8-ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v9-ckpt-dir', type=Path, default=DEFAULT_V9_CKPT_DIR)
    parser.add_argument('--v10-ckpt-dir', type=Path, default=DEFAULT_V10_CKPT_DIR)
    parser.add_argument('--v11-ckpt-dir', type=Path, default=DEFAULT_V11_CKPT_DIR)
    parser.add_argument('--v12-ckpt-dir', type=Path, default=DEFAULT_V12_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V13_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None, help='0-based family index for multi-GPU sharding')
    parser.add_argument('--gpu-workers', type=int, default=4, help='Parallel CUDA worker processes sharing GPU')
    parser.add_argument('--assemble-from-ckpts', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda()
    dev = resolve_device(args.device)
    t_all = time.perf_counter()

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV13(d_model=32, d_critic=32, num_envs=4, horizon=4, total_iters=2, critic_epochs=1)
        fams, seeds, splits_use = V13_FAMILIES[:2], SEEDS_V13_CPU, splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfigV13(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=4)
        fams, seeds, splits_use = V13_FAMILIES, SEEDS_V13_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV13(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=4)
        fams, seeds, splits_use = V13_FAMILIES, SEEDS_V13_CPU, splits

    if args.only_family is not None:
        fams = (fams[int(args.only_family)],)

    tf32_disabled = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    print(
        f'[V13 20-Agent Breakthrough Runner] dev={dev} | tf32_disabled={tf32_disabled} | B={base_cfg.num_envs} '
        f'| d={base_cfg.d_model} | seeds={len(seeds)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    families_out: dict[str, dict] = {}
    v13_fam_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v13_signature(spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                if meta.get('signature') == sig and meta.get('data_sha256') == bundle_16.data_sha256 and sw.shape == (len(seeds), T, N):
                    loaded = (sw, meta)

        if loaded is not None:
            seed_weights, meta = loaded
            fold_logs, eq_probe, elapsed = meta['fold_logs'], meta['equivariance_probe'], float(meta['elapsed_sec'])
            if meta.get('gpu_name'):
                gpu_names_seen.append(str(meta['gpu_name']))
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path} (gpu={meta.get("gpu_name", "unknown")})', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing V13 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            fold_logs = []
            eq_probe = None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            p_probe = probe_v13_equivariance(
                build_v13_actor(shac_cfg, device=dev),
                build_v13_critic(shac_cfg, device=dev),
                device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar,
            )
            print(
                f'  [{spec.name}] reb={spec.rebalance_bars*4}h | H={shac_cfg.horizon} | iters={shac_cfg.total_iters} '
                f'| carry={spec.carry_mode}(mask={spec.hard_mask_carry}) | crowd_mask={spec.hard_mask_crowd} '
                f'| brake={spec.brake_strength} | hl={spec.recency_halflife_months}m '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, Q10={p_probe["q10_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e})',
                flush=True,
            )

            ram_gb = 64.0
            try:
                import os as _os
                ram_gb = (_os.sysconf('SC_PAGE_SIZE') * _os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
            except Exception:
                pass
            max_ram_workers = 4 if ram_gb >= 24.0 else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_ram_workers, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1
            if n_workers > 1:
                env_cfg = spec.build_env_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                t_paths = _ensure_v13_shared_panels(t_bundle, spec, env_cfg, 'u60' if spec.use_60_transfer else 'u16')
                e_paths = _ensure_v13_shared_panels(bundle_16, spec, env_cfg, 'u16')
                print(f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds (cached /dev/shm panels)...', flush=True)
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _v13_gpu_worker,
                        [
                            (wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_dir), str(dev), t_paths, e_paths)
                            for wi, bkt in enumerate(buckets)
                            if bkt
                        ],
                    )
                per_seed_logs: dict[int, list[dict]] = {}
                for w_tf32_off, chunk in worker_results:
                    tf32_disabled = tf32_disabled and bool(w_tf32_off)
                    for si, w_seed, flogs, eq_p in chunk:
                        seed_weights[si] = w_seed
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
                    t_bundle,
                    env_cfg=env_cfg,
                    reward_cfg=reward_cfg,
                    device=dev,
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
                        actor, critic, flog = train_cvar_shac_v13_fold_seed(
                            t_bundle,
                            bundle_16,
                            sp,
                            env_cfg,
                            reward_cfg,
                            shac_cfg,
                            seed=int(sd * 100 + fi),
                            device=dev,
                            train_env_cached=t_env,
                            eval_env_cached=e_env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_v13_equivariance(
                                actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar
                            )
                        done += 1
                        if done % 6 == 0 or done == total_tasks:
                            print(f'    [{spec.name}] trained {done}/{total_tasks} fold-seeds (t={time.perf_counter() - t0:.1f}s)', flush=True)

            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            meta = {
                'signature': sig,
                'data_sha256': bundle_16.data_sha256,
                'gpu_name': gname,
                'fold_logs': fold_logs,
                'equivariance_probe': eq_probe,
                'elapsed_sec': elapsed,
            }
            _save_npz_atomic(ckpt_path, seed_weights=seed_weights, meta=np.array(json.dumps(meta)))

        v13_fam_map[spec.name] = np.mean(seed_weights, axis=0).astype(np.float32)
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
        families_out[spec.name] = {
            'spec': spec.to_dict(),
            'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'metrics': eval_crypto_weight_matrix(bundle_16, v13_fam_map[spec.name]),
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n13 = len(fams) * len(seeds)
    w_v13_raw = np.mean(np.stack(list(v13_fam_map.values()), axis=0), axis=0).astype(np.float32)
    # A05/A08 fix: only write ensemble ckpts when assembling full generation (avoid partial-run clobbering!)
    ens_specs: list[tuple[str, np.ndarray]] = []
    if args.only_family is None:
        ens_specs = [
            (f'V13_WtEns_{n13}S_Raw', w_v13_raw),
            (f'V13_WtEns_{n13}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, v13_fam_map, vol_window=84, ema_alpha=0.70, rebalance_bars=6)),
            (
                f'V13_WtEns_{n13}S_CausalInvCorrDD_Reb6_SB35',
                apply_causal_invcorr_dd_blend(
                    bundle_16, v13_fam_map, vol_window=84, corr_window=168, dd_k=20.0,
                    rebalance_bars=6, ema_alpha=0.55, deadband=0.005, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125,
                ),
            ),
        ]

    if args.only_family is None:
        v7_map, n7 = _load_frozen_gen_map(Path(args.v7_ckpt_dir), V7_FAMILIES, bundle_16.data_sha256)
        v9_map, n9 = _load_frozen_gen_map(Path(args.v9_ckpt_dir), V9_FAMILIES, bundle_16.data_sha256)
        v11_map, n11 = _load_frozen_gen_map(Path(args.v11_ckpt_dir), V11_FAMILIES, bundle_16.data_sha256)
        v12_map, n12 = _load_frozen_gen_map(Path(args.v12_ckpt_dir), V12_FAMILIES, bundle_16.data_sha256)

        # Clean cross-gen elite pool (excludes negative ablations V8, V9_Fam3_DualAttn, V10, V11_Fam4_RMS, V7_Fam3_MultiRes)
        clean_prior = {
            k: v for k, v in {**v7_map, **v9_map, **v11_map, **v12_map}.items()
            if ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k)
        }
        if clean_prior:
            elite_pool = {**clean_prior, **v13_fam_map}
            n_el = sum(4 for k in clean_prior if k.startswith(('V7_', 'V9_'))) + sum(12 for k in clean_prior if k.startswith(('V11_', 'V12_'))) + n13
            ens_specs.extend([
                (
                    f'V7toV13_Elite_{n_el}S_InvCorrDD_Reb6_SB35',
                    apply_causal_invcorr_dd_blend(
                        bundle_16, elite_pool, vol_window=84, corr_window=168, dd_k=50.0,
                        rebalance_bars=6, ema_alpha=0.55, deadband=0.005, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125,
                    ),
                ),
                (
                    f'V7toV13_Elite_{n_el}S_InvCorrDD_Reb12_SB35',
                    apply_causal_invcorr_dd_blend(
                        bundle_16, elite_pool, vol_window=84, corr_window=168, dd_k=50.0,
                        rebalance_bars=12, ema_alpha=0.55, deadband=0.007, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125,
                    ),
                ),
            ])
        if v12_map:
            v12_v13 = {**v12_map, **v13_fam_map}
            n1213 = n12 + n13
            ens_specs.append((
                f'V12V13_OrthoApex_{n1213}S_InvCorrDD_Reb12_SB35',
                apply_causal_invcorr_dd_blend(
                    bundle_16, v12_v13, vol_window=84, corr_window=168, dd_k=50.0,
                    rebalance_bars=12, ema_alpha=0.55, deadband=0.006, apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125,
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
    fam_rets = [np.sum(v13_fam_map[fn][prev_ix] * bundle_16.ret1[oix] - v13_fam_map[fn][prev_ix] * bundle_16.funding[oix], axis=1) for fn in fam_names]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    dsr_summary = {k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h']) for k in ensembles_out}

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    report = {
        'version': 'rl_crypto_v13',
        'device': 'cuda' if uniq_gpus else str(dev),
        'gpu_name': gpu_label,
        'allow_tf32_disabled': tf32_disabled,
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
        'dsr_sensitivity_v13': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V13 20-Agent Synthesized Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        sp = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
        print(
            f'{k:46s} 1x={c1["sharpe_4h"]:+.2f} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} '
            f'MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} TO={c1["ann_turnover_x"]:.1f}x '
            f'exTRX={sb["ex_trx_1x_sr"]:+.2f}/{sb["ex_trx_2x_sr"]:+.2f} '
            f'XRP={sb["xrp_net_pnl_pct"]:+.1f}% pos={sb["pos_coins"]}/16 Bear={m["bear_sr_1x"]:+.2f} JulAug={sp:+.2f}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()
