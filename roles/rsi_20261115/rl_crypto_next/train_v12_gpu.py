"""RL Crypto V12 Multi-Horizon Orthogonal Ultra-Low-TO & Active-Gate Multi-GPU Runner.

48 Disjoint Seeds (5353..6464) x 4 Families = 288 Fold-Seeds designed to shatter:
  - Inter-family return correlation ceiling (0.78–0.88 -> orthogonal 48h + hard non-carry sleeve)
  - Multi-cost 2x/3x stress ceiling (GrandRL V5 2x=+1.65 / 3x=+1.54) via 48h rebalance + H=24 (96h)
  - Regime gate collapse (`[0.33, 0.33, 0.33]`) via `ActiveGateDualStreamV12Actor` + `lambda_gate_var`
  - Strict zero-lookahead `apply_causal_sharpe_vol_blend` cross-generation meta-allocator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    PURGE_BARS,
    CorrSqueezeCryptoEnv,
    CryptoEnvConfig,
    CryptoFoldSplit,
    RewardConfigV7,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_risk_parity_blend,
    apply_causal_sharpe_vol_blend,
)
from roles.rsi_20261115.rl_crypto_next.models_v10_gpu import enforce_exact_fp32_cuda, probe_v10_equivariance
from roles.rsi_20261115.rl_crypto_next.models_v12_gpu import (
    CVaRSHACConfigV12,
    build_v12_actor,
    build_v12_critic,
    train_cvar_shac_v12_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import (
    DEFAULT_V7_CKPT_DIR,
    V7_FAMILIES,
    _compute_dsr,
    _save_npz_atomic,
    apply_causal_post_refine,
)
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR, V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import DEFAULT_V11_CKPT_DIR, V11_FAMILIES

DEFAULT_V12_CKPT_DIR = NEXT_CKPT_ROOT / 'v12'
DEFAULT_V12_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v12_results.json'
SEEDS_V12_GPU: tuple[int, ...] = (5353, 5454, 5555, 5656, 5757, 5858, 5959, 6060, 6161, 6262, 6363, 6464)
SEEDS_V12_CPU: tuple[int, ...] = (5353, 5454)


@dataclass(frozen=True)
class V12FamilySpec:
    name: str
    use_60_transfer: bool
    actor_type: str
    d_model: int
    rebalance_bars: int
    ema_alpha: float
    deadband: float
    vol_floor_rel: float
    vol_power: float
    w_to: float
    horizon: int
    lambda_cvar: float
    corr_lam: float
    squeeze_v6_mult: float
    funding_reward_mult: float
    carry_dropout_p: float
    hard_mask_carry: bool = False
    lambda_gate_var: float = 0.0
    coin_subsample_frac: float = 0.75
    odd_feat_dropout_p: float = 0.15
    w_sq_tail: float = 0.22
    w_eff_n: float = 0.015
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
        )

    def build_reward_cfg(self) -> RewardConfigV7:
        return RewardConfigV7(
            w_to=self.w_to,
            funding_reward_mult=self.funding_reward_mult,
            w_sq_tail=self.w_sq_tail,
            w_eff_n=self.w_eff_n,
        )

    def build_shac_cfg(self, base: CVaRSHACConfigV12) -> CVaRSHACConfigV12:
        d = base.to_dict()
        eff_horizon = min(self.horizon, int(base.horizon)) if int(base.horizon) < 8 else self.horizon
        eff_d = min(self.d_model, int(base.d_model))
        d.update(
            actor_type=self.actor_type,
            d_model=eff_d,
            d_critic=eff_d,
            horizon=eff_horizon,
            lambda_cvar=self.lambda_cvar,
            lambda_gate_var=self.lambda_gate_var,
            carry_dropout_p=self.carry_dropout_p,
            hard_mask_carry=self.hard_mask_carry,
            coin_subsample_frac=self.coin_subsample_frac,
            odd_feat_dropout_p=self.odd_feat_dropout_p,
        )
        return CVaRSHACConfigV12(**d)

    def to_dict(self) -> dict:
        return asdict(self)


V12_FAMILIES: tuple[V12FamilySpec, ...] = (
    V12FamilySpec(
        name='V12_Fam1_Slow48h_UltraLowTO_H24',
        use_60_transfer=True,
        actor_type='dual_stream',
        d_model=64,
        rebalance_bars=12,  # 48h slow rebalance -> ultra-low TO (~10-14x/yr)
        ema_alpha=0.22,
        deadband=0.008,
        vol_floor_rel=0.75,
        vol_power=0.80,
        w_to=3.6,
        horizon=24,  # 96h differentiable trajectory
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.15,
        w_sq_tail=0.22,
        primary_tag='PRIMARY_1',
    ),
    V12FamilySpec(
        name='V12_Fam2_Slow48h_CrowdLed_H24',
        use_60_transfer=True,
        actor_type='dual_stream',
        d_model=64,
        rebalance_bars=12,  # 48h
        ema_alpha=0.24,
        deadband=0.007,
        vol_floor_rel=0.75,
        vol_power=0.75,
        w_to=3.4,
        horizon=24,  # 96h
        lambda_cvar=0.36,
        corr_lam=0.30,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.45,
        carry_dropout_p=0.50,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.20,
        w_sq_tail=0.28,
        primary_tag='PRIMARY_2',
    ),
    V12FamilySpec(
        name='V12_Fam3_Ortho_PriceCrowd_NoCarry_24h',
        use_60_transfer=True,
        actor_type='ortho_nocarry_v12',
        d_model=64,
        rebalance_bars=6,  # 24h
        ema_alpha=0.24,
        deadband=0.007,
        vol_floor_rel=0.75,
        vol_power=0.80,
        w_to=3.0,
        horizon=20,  # 80h
        lambda_cvar=0.34,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.0,
        carry_dropout_p=0.0,
        hard_mask_carry=True,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.10,
        w_sq_tail=0.25,
    ),
    V12FamilySpec(
        name='V12_Fam4_ActiveGate_24h_H20',
        use_60_transfer=True,
        actor_type='active_gate_v12',
        d_model=64,
        rebalance_bars=6,  # 24h
        ema_alpha=0.24,
        deadband=0.007,
        vol_floor_rel=0.75,
        vol_power=0.80,
        w_to=3.2,
        horizon=20,  # 80h
        lambda_cvar=0.32,
        corr_lam=0.35,
        squeeze_v6_mult=0.85,
        funding_reward_mult=0.85,
        carry_dropout_p=0.35,
        lambda_gate_var=0.05,
        coin_subsample_frac=0.75,
        odd_feat_dropout_p=0.15,
        w_sq_tail=0.22,
    ),
)


def resolve_device(req: str = 'auto') -> torch.device:
    if req == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(req)


def _v12_signature(spec: V12FamilySpec, base_cfg: CVaRSHACConfigV12, splits: list[CryptoFoldSplit], seeds: tuple[int, ...], b60_sha: str, b16_sha: str) -> dict:
    return {
        'version': 'rl_crypto_v12',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _v12_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V12FamilySpec,
    shac_cfg: CVaRSHACConfigV12,
    splits_use: list[CryptoFoldSplit],
    bundle_dir: Path,
    dev_str: str,
) -> list[tuple[int, np.ndarray, list[dict], dict | None]]:
    """Run a subset of disjoint seeds in an independent CUDA process (identical math & 0.00e+00 FP32)."""
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda()
    dev = torch.device(dev_str)
    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=bundle_dir, end_exclusive='2026-09-01')
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
    t_env = CorrSqueezeCryptoEnv(t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev)
    e_env = CorrSqueezeCryptoEnv(bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu')
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]
    out: list[tuple[int, np.ndarray, list[dict], dict | None]] = []
    for si, sd in seed_pairs:
        w_seed = np.zeros((T, N), dtype=np.float32)
        flogs: list[dict] = []
        eq_p: dict | None = None
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, critic, flog = train_cvar_shac_v12_fold_seed(
                t_bundle,
                bundle_16,
                sp,
                env_cfg,
                reward_cfg,
                shac_cfg,
                seed=int(sd * 100 + fi),
                device=dev,
                train_env_cached=t_env,
                eval_env_cpu_cached=e_env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start:sp.test_end] = flog.pop('w_test_oos')
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_v10_equivariance(
                    actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar
                )
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, flogs, eq_p))
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V12 Multi-Horizon Orthogonal Multi-GPU Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V12_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--v8-ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v9-ckpt-dir', type=Path, default=DEFAULT_V9_CKPT_DIR)
    parser.add_argument('--v10-ckpt-dir', type=Path, default=DEFAULT_V10_CKPT_DIR)
    parser.add_argument('--v11-ckpt-dir', type=Path, default=DEFAULT_V11_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V12_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None, help='0-based family index for multi-GPU sharding')
    parser.add_argument('--gpu-workers', type=int, default=4, help='Parallel CUDA worker processes sharing GPU (CUDA only)')
    parser.add_argument('--assemble-from-ckpts', action='store_true', help='Assemble full GPU report locally from downloaded v12 checkpoints')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda()
    dev = resolve_device(args.device)
    t_all = time.perf_counter()

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV12(d_model=32, d_critic=32, num_envs=4, horizon=4, total_iters=2, critic_epochs=1, critic_batch_size=8)
        fams, seeds, splits_use = V12_FAMILIES[:2], SEEDS_V12_CPU, splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        # Calibrated from V10/V11 transition-budget forensics: B=16 x H=20..24 x 32it (~10-12k transitions)
        # prevents cross-seed policy collapse while cutting 72-fold-seed GPU runtime in half.
        base_cfg = CVaRSHACConfigV12(d_model=64, d_critic=64, num_envs=16, total_iters=32, critic_epochs=4, critic_batch_size=128)
        fams, seeds, splits_use = V12_FAMILIES, SEEDS_V12_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV12(d_model=64, d_critic=64, num_envs=16, total_iters=36, critic_epochs=4, critic_batch_size=96)
        fams, seeds, splits_use = V12_FAMILIES, SEEDS_V12_CPU, splits

    if args.only_family is not None:
        fams = (fams[int(args.only_family)],)

    tf32_disabled = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    print(
        f'[V12 Multi-Horizon Ortho Runner] dev={dev} | tf32_disabled={tf32_disabled} | B={base_cfg.num_envs} '
        f'| d={base_cfg.d_model} | iters={base_cfg.total_iters} | seeds={len(seeds)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    env60_cache: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}
    env16_cpu_cache: dict[tuple[float, int], CorrSqueezeCryptoEnv] = {}

    def _get_train_env(is_60: bool, env_cfg: CryptoEnvConfig, reward_cfg: RewardConfigV7) -> CorrSqueezeCryptoEnv:
        b = bundle_60 if is_60 else bundle_16
        k = (round(float(env_cfg.corr_lam), 4), int(env_cfg.corr_window))
        if k not in env60_cache:
            env60_cache[k] = CorrSqueezeCryptoEnv(b, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev)
        e = env60_cache[k]
        e.env_cfg = env_cfg
        e.reward_cfg = reward_cfg
        return e

    def _get_eval_cpu_env(env_cfg: CryptoEnvConfig, reward_cfg: RewardConfigV7) -> CorrSqueezeCryptoEnv:
        k = (round(float(env_cfg.corr_lam), 4), int(env_cfg.corr_window))
        if k not in env16_cpu_cache:
            env16_cpu_cache[k] = CorrSqueezeCryptoEnv(bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device='cpu')
        e = env16_cpu_cache[k]
        e.env_cfg = env_cfg
        e.reward_cfg = reward_cfg
        return e

    families_out: dict[str, dict] = {}
    v12_fam_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v12_signature(spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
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
                raise FileNotFoundError(f'Missing V12 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            fold_logs = []
            eq_probe = None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            p_probe = probe_v10_equivariance(
                build_v12_actor(shac_cfg, device=dev),
                build_v12_critic(shac_cfg, device=dev),
                device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar,
            )
            print(
                f'  [{spec.name}] actor={spec.actor_type} | reb={spec.rebalance_bars*4}h | H={shac_cfg.horizon} '
                f'| hard_no_carry={spec.hard_mask_carry} | gvar={spec.lambda_gate_var} | w_to={spec.w_to} '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, Q9={p_probe["q9_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e})',
                flush=True,
            )

            env_cfg = spec.build_env_cfg()
            reward_cfg = spec.build_reward_cfg()
            ram_gb = 64.0
            try:
                import os as _os
                ram_gb = (_os.sysconf('SC_PAGE_SIZE') * _os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
            except Exception:
                pass
            max_ram_workers = 4 if ram_gb >= 24.0 else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_ram_workers, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1
            if n_workers > 1:
                print(f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds...', flush=True)
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _v12_gpu_worker,
                        [
                            (wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_dir), str(dev))
                            for wi, bkt in enumerate(buckets)
                            if bkt
                        ],
                    )
                per_seed_logs: dict[int, list[dict]] = {}
                for chunk in worker_results:
                    for si, w_seed, flogs, eq_p in chunk:
                        seed_weights[si] = w_seed
                        per_seed_logs[si] = flogs
                        if eq_p is not None:
                            eq_probe = eq_p
                for si in range(len(seeds)):
                    fold_logs.extend(per_seed_logs[si])
                print(f'    [{spec.name}] completed all {len(seeds)*len(splits_use)} fold-seeds in {time.perf_counter() - t0:.1f}s ({n_workers}x GPU workers)', flush=True)
            else:
                t_env = _get_train_env(spec.use_60_transfer, env_cfg, reward_cfg)
                e_env = _get_eval_cpu_env(env_cfg, reward_cfg)
                total_tasks = len(seeds) * len(splits_use)
                done = 0
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_v12_fold_seed(
                            bundle_60 if spec.use_60_transfer else bundle_16,
                            bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                            seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cpu_cached=e_env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_v10_equivariance(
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

        v12_fam_map[spec.name] = np.mean(seed_weights, axis=0).astype(np.float32)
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
            'metrics': eval_crypto_weight_matrix(bundle_16, v12_fam_map[spec.name]),
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n12 = len(fams) * len(seeds)
    w_v12_raw = np.mean(np.stack(list(v12_fam_map.values()), axis=0), axis=0).astype(np.float32)
    ens_specs: list[tuple[str, np.ndarray]] = [
        (f'V12_WtEns_{n12}S_Raw', w_v12_raw),
        (f'V12_WtEns_{n12}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, v12_fam_map, vol_window=84, ema_alpha=0.70, rebalance_bars=6)),
        (f'V12_WtEns_{n12}S_CausalSharpeVol', apply_causal_sharpe_vol_blend(bundle_16, v12_fam_map, vol_window=84, sr_window=1080, ema_alpha=0.70, rebalance_bars=6)),
    ]

    slow_map = {k: v for k, v in v12_fam_map.items() if 'NoCarry' not in k}
    if len(slow_map) >= 2:
        n_slow = len(slow_map) * len(seeds)
        w_slow = np.mean(np.stack(list(slow_map.values()), axis=0), axis=0).astype(np.float32)
        ens_specs.extend([
            (f'V12_CoreCarryCrowd_{n_slow}S_Raw', w_slow),
            (f'V12_CoreCarryCrowd_{n_slow}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, slow_map, vol_window=84, ema_alpha=0.70, rebalance_bars=6)),
        ])

    if args.only_family is None:
        v7_map, n7 = _load_frozen_gen_map(Path(args.v7_ckpt_dir), V7_FAMILIES, bundle_16.data_sha256)
        v9_map, n9 = _load_frozen_gen_map(Path(args.v9_ckpt_dir), V9_FAMILIES, bundle_16.data_sha256)
        v11_map, n11 = _load_frozen_gen_map(Path(args.v11_ckpt_dir), V11_FAMILIES, bundle_16.data_sha256)
        if v11_map:
            v11_v12 = {**v11_map, **v12_fam_map}
            n1112 = n11 + n12
            ens_specs.extend([
                (f'V11V12_MultiHorizon_{n1112}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, v11_v12, vol_window=84, ema_alpha=0.70, rebalance_bars=6)),
                (f'V11V12_MultiHorizon_{n1112}S_CausalSharpeVol', apply_causal_sharpe_vol_blend(bundle_16, v11_v12, vol_window=84, sr_window=1080, ema_alpha=0.70, rebalance_bars=6)),
            ])
        if v7_map or v9_map or v11_map:
            grand_apex = {**v7_map, **v9_map, **v11_map, **v12_fam_map}
            n_ga = n7 + n9 + n11 + n12
            w_ga = np.mean(np.stack(list(grand_apex.values()), axis=0), axis=0).astype(np.float32)
            ens_specs.extend([
                (f'V7V9V11V12_GrandApex_{n_ga}S_Raw', w_ga),
                (f'V7V9V11V12_GrandApex_{n_ga}S_CausalRiskParity', apply_causal_risk_parity_blend(bundle_16, grand_apex, vol_window=84, ema_alpha=0.70, rebalance_bars=6)),
                (f'V7V9V11V12_GrandApex_{n_ga}S_CausalSharpeVol', apply_causal_sharpe_vol_blend(bundle_16, grand_apex, vol_window=84, sr_window=1080, ema_alpha=0.70, rebalance_bars=6)),
            ])

    ensembles_out: dict[str, dict] = {}
    for ename, wm in ens_specs:
        _save_npz_atomic(Path(args.ckpt_dir) / f'{ename}_oos.npz', weights_4h=wm, data_sha256=np.array(bundle_16.data_sha256))
        ensembles_out[ename] = {'metrics': eval_crypto_weight_matrix(bundle_16, wm)}

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [np.sum(v12_fam_map[fn][prev_ix] * bundle_16.ret1[oix] - v12_fam_map[fn][prev_ix] * bundle_16.funding[oix], axis=1) for fn in fam_names]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    dsr_summary = {k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h']) for k in ensembles_out}

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    report = {
        'version': 'rl_crypto_v12',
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
        'dsr_sensitivity_v12': dsr_summary,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V12 Multi-Horizon Orthogonal Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        sp = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
        print(
            f'{k:46s} 1x={c1["sharpe_4h"]:+.2f} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} '
            f'MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} TO={c1["ann_turnover_x"]:.1f}x '
            f'exTRX={sb["ex_trx_1x_sr"]:+.2f}/{sb["ex_trx_2x_sr"]:+.2f} '
            f'XRP={sb["xrp_net_pnl_pct"]:+.1f}% Bear={m["bear_sr_1x"]:+.2f} JulAug={sp:+.2f}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()
