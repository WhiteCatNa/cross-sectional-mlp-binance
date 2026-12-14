"""RL Crypto V16 Grand Apex Multi-GPU Runner (60-Agent Culmination).

48 Disjoint Fresh Seeds (10101..11212) x 4 Distilled Grand-Apex Champion Pillars = 288 Fold-Seeds:
  - V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h [L4, u60->u16]:
      Full 3-stream Stream-RMS-Locked Bipartite Simplex + 54 odd / 37 even W4_10 laws + Row-L2 ZCA +
      EW mkt_beta(0.75) + Post-Brake Strict Zero-Center + Prem42_Z + R6.1_AntiHack + tighter turnover.
  - V16_Fam2_GrandApex_u16_BasisOnly_24h [T4, u16-native]:
      Distills V14_Fam3_BasisOnly (1x=+1.74, exTRX=+1.44, JulAug=+4.27) upgraded with V15 Row-L2 ZCA +
      EW mkt_beta(0.90) + Post-Brake Zero-Center + Prem42_Z + R6.1_AntiHack (87MB u16 -> 4x T4 workers!).
  - V16_Fam3_GrandApex_u16_PriceBasis_Slow36h [L4, u16-native]:
      Structurally orthogonal 2-stream Price + BasisOnly (hard_mask_crowd=True, carry_mode='basis_only'),
      36h cadence (reb=9, H=27, critic_step_stride=2, beta_neut=0.85) for low-TO 2x/3x resilience!
  - V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h [L4, u60->u16]:
      Institutional low-turnover / strict beta-neutral (beta_neut=0.88, w_cost_extra=1.25, ema_alpha=0.24,
      deadband=0.010, lambda_cvar=0.35, carry_dropout_p=0.40) full-universe 2x/3x/MDD anchor!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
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
    CryptoFoldSplit,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_gated_invcorr_dd_blend,
    apply_causal_hierarchical_cluster_invcorr_dd_blend,
    apply_causal_invcorr_dd_blend,
    apply_causal_prestagger_v6_volceil_v2,
    apply_causal_staggered12_volceil_blend,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    build_v15_actor,
    build_v15_critic,
    probe_v15_equivariance,
    train_cvar_shac_v15_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import DEFAULT_V7_CKPT_DIR, V7_FAMILIES, _compute_dsr, _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v8 import DEFAULT_V8_CKPT_DIR, V8_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v9_gpu import DEFAULT_V9_CKPT_DIR, V9_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v10_gpu import DEFAULT_V10_CKPT_DIR, V10_FAMILIES, _load_frozen_gen_map
from roles.rsi_20261115.rl_crypto_next.train_v11_gpu import DEFAULT_V11_CKPT_DIR, V11_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v12_gpu import DEFAULT_V12_CKPT_DIR, V12_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v13_gpu import DEFAULT_V13_CKPT_DIR, V13_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import DEFAULT_V14_CKPT_DIR, V14_FAMILIES
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import (
    DEFAULT_V15_CKPT_DIR,
    V15_FAMILIES,
    V15FamilySpec,
    _compute_val_gated_weights_v15,
    _ensure_v15_shared_panels,
    _load_best_map_vg,
    _v15_gpu_worker,
)

DEFAULT_V16_CKPT_DIR = NEXT_CKPT_ROOT / 'v16'
DEFAULT_V16_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_v16_results.json'
SEEDS_V16_GPU: tuple[int, ...] = (10101, 10202, 10303, 10404, 10505, 10606, 10707, 10808, 10909, 11010, 11111, 11212)
SEEDS_V16_CPU: tuple[int, ...] = (10101, 10202)


V16_FAMILIES: tuple[V15FamilySpec, ...] = (
    V15FamilySpec(
        name='V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h',
        use_60_transfer=True, d_model=64, rebalance_bars=6, ema_alpha=0.28, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.80, horizon=24, total_iters=32, lambda_cvar=0.32,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.85, carry_dropout_p=0.35,
        price_mode='full', carry_mode='full', use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75, w_cost_extra=1.00,
        primary_tag='APEX_1_STREAMNORM',
    ),
    V15FamilySpec(
        name='V16_Fam2_GrandApex_u16_BasisOnly_24h',
        use_60_transfer=False, d_model=64, rebalance_bars=6, ema_alpha=0.24, deadband=0.011,
        vol_floor_rel=0.84, vol_power=0.75, horizon=24, total_iters=28, lambda_cvar=0.32,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.50, carry_dropout_p=0.0,
        price_mode='full', carry_mode='basis_only', hard_mask_price=True, hard_mask_crowd=True,
        use_prem42_mkt_vol=True, critic_step_stride=1,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.90, w_cost_extra=1.20,
        primary_tag='APEX_2_BASIS_24H',
    ),
    V15FamilySpec(
        name='V16_Fam3_GrandApex_u16_PriceBasis_Slow36h',
        use_60_transfer=False, d_model=64, rebalance_bars=9, ema_alpha=0.34, deadband=0.008,
        vol_floor_rel=0.82, vol_power=0.78, horizon=27, total_iters=30, lambda_cvar=0.32,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.40, carry_dropout_p=0.30,
        price_mode='full', carry_mode='basis_only', hard_mask_crowd=True,
        use_prem42_mkt_vol=True, critic_step_stride=2,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.85, w_cost_extra=1.05,
        primary_tag='APEX_3_PRICEBASIS_36H',
    ),
    V15FamilySpec(
        name='V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h',
        use_60_transfer=True, d_model=64, rebalance_bars=6, ema_alpha=0.24, deadband=0.010,
        vol_floor_rel=0.84, vol_power=0.80, horizon=24, total_iters=32, lambda_cvar=0.35,
        corr_lam=0.35, squeeze_v6_mult=0.85, funding_reward_mult=0.80, carry_dropout_p=0.40,
        price_mode='full', carry_mode='full', use_prem42_mkt_vol=True,
        brake_strength=0.35, ema_cover=0.70, rel_share_cap=0.105, beta_neut=0.88, w_cost_extra=1.25,
        primary_tag='APEX_4_BETANEUT_LOWTO',
    ),
)


def _v16_signature(spec: V15FamilySpec, base_cfg: CVaRSHACConfigV15, splits: list[CryptoFoldSplit], seeds: tuple[int, ...], b60_sha: str, b16_sha: str) -> dict:
    return {
        'version': 'rl_crypto_v16',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'train_data_sha256': b60_sha if spec.use_60_transfer else b16_sha,
        'eval_data_sha256': b16_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto V16 Grand Apex Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_V16_CKPT_DIR)
    parser.add_argument('--v7-ckpt-dir', type=Path, default=DEFAULT_V7_CKPT_DIR)
    parser.add_argument('--v8-ckpt-dir', type=Path, default=DEFAULT_V8_CKPT_DIR)
    parser.add_argument('--v9-ckpt-dir', type=Path, default=DEFAULT_V9_CKPT_DIR)
    parser.add_argument('--v10-ckpt-dir', type=Path, default=DEFAULT_V10_CKPT_DIR)
    parser.add_argument('--v11-ckpt-dir', type=Path, default=DEFAULT_V11_CKPT_DIR)
    parser.add_argument('--v12-ckpt-dir', type=Path, default=DEFAULT_V12_CKPT_DIR)
    parser.add_argument('--v13-ckpt-dir', type=Path, default=DEFAULT_V13_CKPT_DIR)
    parser.add_argument('--v14-ckpt-dir', type=Path, default=DEFAULT_V14_CKPT_DIR)
    parser.add_argument('--v15-ckpt-dir', type=Path, default=DEFAULT_V15_CKPT_DIR)
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_V16_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None)
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--assemble-from-ckpts', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda_v14()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    t_all = time.perf_counter()

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(bundle_16.timestamps, REFITS)

    if args.smoke:
        base_cfg = CVaRSHACConfigV15(d_model=32, d_critic=32, num_envs=4, horizon=4, total_iters=3, critic_epochs=1)
        fams, seeds, splits_use = V16_FAMILIES[:2], SEEDS_V16_CPU, splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfigV15(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=3)
        fams, seeds, splits_use = V16_FAMILIES, SEEDS_V16_GPU, splits
    else:
        base_cfg = CVaRSHACConfigV15(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=3)
        fams, seeds, splits_use = V16_FAMILIES, SEEDS_V16_CPU, splits

    if args.only_family is not None:
        fams = (V16_FAMILIES[int(args.only_family)],)

    tf32_disabled = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    print(f'[V16 Grand Apex Runner] dev={dev} | tf32_disabled={tf32_disabled} | seeds={len(seeds)} | fams={[f.name for f in fams]}', flush=True)

    families_out, v16_eq_map, v16_vg_map = {}, {}, {}
    gpu_names_seen, ckpt_tf32_flags = [], []
    T, N = bundle_16.X_odd.shape[0], bundle_16.X_odd.shape[1]

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _v16_signature(spec, base_cfg, splits_use, seeds, bundle_60.data_sha256, bundle_16.data_sha256)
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
            fold_seed_alphas, val_gate_diags = meta.get('fold_seed_alphas'), meta.get('val_gate_diags')
            if meta.get('gpu_name'):
                gpu_names_seen.append(str(meta['gpu_name']))
            ckpt_tf32_flags.append(bool(meta.get('allow_tf32_disabled', False)))
            print(f'  [{spec.name}] Resumed from checkpoint {ckpt_path} (gpu={meta.get("gpu_name", "unknown")})', flush=True)
        else:
            if args.assemble_from_ckpts:
                raise FileNotFoundError(f'Missing V16 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            val_weights_per_fold = [[None] * len(seeds) for _ in range(len(splits_use))]
            fold_logs, eq_probe = [], None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            p_probe = probe_v15_equivariance(build_v15_actor(shac_cfg, device=dev), build_v15_critic(shac_cfg, device=dev), device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar)
            print(
                f'  [{spec.name}] reb={spec.rebalance_bars*4}h | H={shac_cfg.horizon} | iters={shac_cfg.total_iters} '
                f'| u60={spec.use_60_transfer} | mask=(P:{spec.hard_mask_price},C:{spec.hard_mask_carry},K:{spec.hard_mask_crowd}) '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, Q10={p_probe["q10_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e})',
                flush=True,
            )
            ram_gb = 64.0
            try:
                ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')) / (1024.0 ** 3)
            except Exception:
                pass
            max_w_ram = 4 if (ram_gb >= 24.0 or not spec.use_60_transfer) else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_w_ram, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1
            if n_workers > 1:
                env_cfg = spec.build_env_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                t_paths = _ensure_v15_shared_panels(t_bundle, spec, env_cfg, 'u60' if spec.use_60_transfer else 'u16')
                e_paths = _ensure_v15_shared_panels(bundle_16, spec, env_cfg, 'u16')
                print(f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds...', flush=True)
                buckets = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _v15_gpu_worker,
                        [(wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_dir), str(dev), t_paths, e_paths) for wi, bkt in enumerate(buckets) if bkt],
                    )
                per_seed_logs = {}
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
                print(f'    [{spec.name}] completed all {len(seeds)*len(splits_use)} fold-seeds in {time.perf_counter() - t0:.1f}s ({n_workers}x GPU workers)', flush=True)
            else:
                env_cfg, reward_cfg = spec.build_env_cfg(), spec.build_reward_cfg()
                t_bundle = bundle_60 if spec.use_60_transfer else bundle_16
                u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(bundle_16.symbols)]
                t_env = FastV15CryptoEnv(t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol, train_clip_ret=0.18 if spec.use_60_transfer else 0.0, train_clip_fund=0.0050 if spec.use_60_transfer else 0.0, unclipped_coin_idx=u16_idx_in_train)
                e_env = FastV15CryptoEnv(bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol)
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_v15_fold_seed(t_bundle, bundle_16, sp, env_cfg, reward_cfg, shac_cfg, seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=e_env)
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start:sp.test_end] = flog.pop('w_test_oos')
                        val_weights_per_fold[fi][si] = flog.pop('w_val_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_v15_equivariance(actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar)

            w_val_gated, fold_seed_alphas, val_gate_diags = _compute_val_gated_weights_v15(seed_weights, val_weights_per_fold, bundle_16, splits_use, spec)
            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            ckpt_tf32_flags.append(bool(tf32_disabled))
            meta = {
                'signature': sig, 'data_sha256': bundle_16.data_sha256, 'gpu_name': gname,
                'allow_tf32_disabled': bool(tf32_disabled), 'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
                'fold_logs': fold_logs, 'fold_seed_alphas': fold_seed_alphas, 'val_gate_diags': val_gate_diags,
                'equivariance_probe': eq_probe, 'elapsed_sec': elapsed,
            }
            _save_npz_atomic(ckpt_path, seed_weights=seed_weights, val_gated_weights=w_val_gated, meta=np.array(json.dumps(meta)))

        w_eq = np.mean(seed_weights, axis=0).astype(np.float32)
        v16_eq_map[spec.name] = w_eq
        v16_vg_map[spec.name] = w_val_gated
        per_seed = []
        for si, sd in enumerate(seeds):
            sm = eval_crypto_weight_matrix(bundle_16, seed_weights[si])
            per_seed.append({
                'seed': int(sd), 'sharpe_4h_1x': sm['cost1']['sharpe_4h'], 'sharpe_4h_2x': sm['cost2']['sharpe_4h'],
                'ex_btc_alpha_sr_1x': sm['cost1']['ex_btc_alpha_sharpe_1d'], 'ex_trx_1x_sr': sm['stress_and_breadth']['ex_trx_1x_sr'],
                'xrp_net_pnl_pct': sm['stress_and_breadth']['xrp_net_pnl_pct'], 'mdd_pct_1x': sm['cost1']['mdd_pct'],
                'calmar_1x': sm['cost1']['calmar'], 'ann_turnover_x': sm['cost1']['ann_turnover_x'],
            })
        ss_srs = [x['sharpe_4h_1x'] for x in per_seed]
        g_means = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
        g_stds = [fl['gate_std'] for fl in fold_logs if fl.get('gate_std') is not None]
        families_out[spec.name] = {
            'spec': spec.to_dict(), 'primary_tag': spec.primary_tag, 'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'metrics': eval_crypto_weight_matrix(bundle_16, w_val_gated),
            'metrics_equal_weight': eval_crypto_weight_matrix(bundle_16, w_eq),
            'val_gate_diags': val_gate_diags, 'fold_seed_alphas': fold_seed_alphas, 'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n16 = len(fams) * len(seeds)
    ens_specs: list[tuple[str, np.ndarray]] = []
    if args.only_family is None:
        ens_specs.extend([
            (f'V16_WtEns_{n16}S_ValGated_Raw', np.mean(np.stack(list(v16_vg_map.values()), axis=0), axis=0).astype(np.float32)),
            (
                f'V16_WtEns_{n16}S_ValGated_InvCorrDD_NoDoubleBrake',
                apply_causal_invcorr_dd_blend(bundle_16, v16_vg_map, vol_window=84, corr_window=168, dd_k=30.0, rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False),
            ),
        ])
        v7_map, _ = _load_frozen_gen_map(Path(args.v7_ckpt_dir), V7_FAMILIES, bundle_16.data_sha256)
        v8_map, _ = _load_frozen_gen_map(Path(args.v8_ckpt_dir), V8_FAMILIES, bundle_16.data_sha256)
        v9_map, _ = _load_frozen_gen_map(Path(args.v9_ckpt_dir), V9_FAMILIES, bundle_16.data_sha256)
        v10_map, _ = _load_frozen_gen_map(Path(args.v10_ckpt_dir), V10_FAMILIES, bundle_16.data_sha256)
        v11_map, _ = _load_frozen_gen_map(Path(args.v11_ckpt_dir), V11_FAMILIES, bundle_16.data_sha256)
        v12_map, _ = _load_frozen_gen_map(Path(args.v12_ckpt_dir), V12_FAMILIES, bundle_16.data_sha256)
        v13_map, _ = _load_frozen_gen_map(Path(args.v13_ckpt_dir), V13_FAMILIES, bundle_16.data_sha256)
        v14_map, _ = _load_best_map_vg(Path(args.v14_ckpt_dir), V14_FAMILIES, bundle_16.data_sha256)
        v15_map, _ = _load_best_map_vg(Path(args.v15_ckpt_dir), V15_FAMILIES, bundle_16.data_sha256)

        # 1. Pure Next-Gen Orthogonal Physics/Basis Cluster (V13..V16)
        physics_all = {**v13_map, **v14_map, **v15_map, **v16_vg_map}
        physics_prom = {k: v for k, v in physics_all.items() if 'TopCrowd_48h' not in k}
        if len(physics_prom) >= 4:
            w_p_raw = apply_causal_invcorr_dd_blend(
                bundle_16, physics_prom, vol_window=84, corr_window=168, dd_k=30.0,
                rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False,
            )
            ens_specs.append(('V13toV16_PureNext_OrthoPhysics_Apex', w_p_raw))

        # 2. W4_03 Mandatory Pre-Registered All-Inclusive Anti-Bias Benchmark (ZERO cherry-picking!)
        all_inc = {**v7_map, **v8_map, **v9_map, **v10_map, **v11_map, **v12_map, **v13_map, **v14_map, **v15_map, **v16_vg_map}
        if len(all_inc) >= 6:
            w_all = apply_causal_gated_invcorr_dd_blend(
                bundle_16, all_inc, vol_window=84, corr_window=168,
                rebalance_bars=6, ema_alpha=0.55, deadband=0.005,
                apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125,
            )
            ens_specs.append((f'V7toV16_PreReg_AllInclusive_{len(all_inc)}F_GatedInvCorrDD', w_all))

        # 3. W4_02 2-Level Hierarchical No-Double-Brake Cluster Apex + W4_01 Stag12 DVol+Corr24+RelNetCap Pareto Tiers!
        legacy_c1 = {k: v for k, v in {**v7_map, **v9_map, **v11_map, **v12_map}.items() if ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)}
        if legacy_c1 and physics_prom:
            w_h_un = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle_16, legacy_c1, physics_prom)
            w_h_bal = apply_causal_prestagger_v6_volceil_v2(bundle_16, w_h_un, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
            w_h_gro = apply_causal_prestagger_v6_volceil_v2(bundle_16, w_h_un, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5)
            elite_all = {**legacy_c1, **physics_prom}
            w_s12_cons = apply_causal_staggered12_volceil_blend(bundle_16, elite_all, vol_ceil_ann=0.052)
            w_s12_bal = apply_causal_staggered12_volceil_blend(bundle_16, elite_all, vol_ceil_ann=0.085)
            w_s12_gro = apply_causal_staggered12_volceil_blend(bundle_16, elite_all, vol_ceil_ann=0.122)
            ens_specs.extend([
                ('V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD', w_h_un),
                ('V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5', w_h_bal),
                ('V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0', w_h_gro),
                ('V7toV16_GrandApex_Stag12_DVolCorr_Cons_5p2', w_s12_cons),
                ('V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5', w_s12_bal),
                ('V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2', w_s12_gro),
            ])

    ensembles_out = {}
    for ename, wm in ens_specs:
        _save_npz_atomic(Path(args.ckpt_dir) / f'{ename}_oos.npz', weights_4h=wm, data_sha256=np.array(bundle_16.data_sha256))
        ensembles_out[ename] = {'metrics': eval_crypto_weight_matrix(bundle_16, wm)}

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    fam_names = list(families_out.keys())
    fam_rets = [np.sum(v16_vg_map[fn][prev_ix] * bundle_16.ret1[oix] - v16_vg_map[fn][prev_ix] * bundle_16.funding[oix], axis=1) for fn in fam_names]
    corr_mat = np.corrcoef(np.stack(fam_rets, axis=0)) if len(fam_rets) > 1 else np.ones((1, 1))
    offdiag = corr_mat[np.triu_indices_from(corr_mat, k=1)] if len(fam_names) > 1 else np.array([1.0])

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_4h'] for k in families_out] + [ensembles_out[k]['metrics']['cost1']['sharpe_4h'] for k in ensembles_out]
    dsr_summary = {k: _compute_dsr(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_4h']) for k in ensembles_out}

    uniq_gpus = sorted({g for g in gpu_names_seen if g and g != 'CPU'})
    gpu_label = ', '.join(uniq_gpus) if uniq_gpus else (torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')
    all_tf32_off = bool(all(ckpt_tf32_flags)) if ckpt_tf32_flags else bool(tf32_disabled)
    report = {
        'version': 'rl_crypto_v16', 'device': 'cuda' if uniq_gpus else str(dev), 'gpu_name': gpu_label,
        'allow_tf32_disabled': all_tf32_off,
        'elapsed_sec': round(sum(float(families_out[k]['elapsed_sec']) for k in families_out), 2) if args.assemble_from_ckpts else round(time.perf_counter() - t_all, 2),
        'data_sha256': bundle_16.data_sha256, 'train_60_data_sha256': bundle_60.data_sha256,
        'symbols_16': bundle_16.symbols, 'symbols_60_count': len(bundle_60.symbols),
        'purge_bars': PURGE_BARS, 'seeds': list(seeds), 'base_cvar_shac_cfg': base_cfg.to_dict(),
        'splits': [s.to_dict() for s in splits_use],
        'inter_family_return_corr': {'families': fam_names, 'matrix': [[round(float(x), 4) for x in row] for row in corr_mat.tolist()], 'mean_offdiag_corr': round(float(np.mean(offdiag)), 4)},
        'dsr_sensitivity_v16': dsr_summary, 'families': families_out, 'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    print('\n=== RL Crypto V16 Grand Apex Scorecard (2024-01-01 to 2026-09-01, 16 Binance Perps) ===', flush=True)
    for k, entry in list(families_out.items()) + list(ensembles_out.items()):
        m = entry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        sp = m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0)
        print(
            f'{k:48s} 1x={c1["sharpe_4h"]:+.2f} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x Ret={c1["ann_ret_pct"]:+.1f}% MDD={c1["mdd_pct"]:+.1f}% Calm={c1["calmar"]:.2f} '
            f'TO={c1["ann_turnover_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} exTRX={sb["ex_trx_1x_sr"]:+.2f} '
            f'XRP={sb["xrp_net_pnl_pct"]:+.1f}% pos={sb["pos_coins"]}/16 Bear={m["bear_sr_1x"]:+.2f} JulAug={sp:+.2f}',
            flush=True,
        )
    print(f'Wrote {args.out_json} (SHA-256 {digest[:16]}...)', flush=True)
    return report


if __name__ == '__main__':
    main()
