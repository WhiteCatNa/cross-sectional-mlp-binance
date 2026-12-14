"""Mode B v2: Low-Turnover Cost-Aware Pure 1-Hour Deep RL Multi-GPU Runner (Colab L4/T4 Ready).

6 Disjoint Fresh Seeds (21101..21606) x 6 Double-Purged 1h Folds (168h = 7d purge) x 4 Orthogonal Native 1h Families:
  - [0] H1V2_Fam1_Macro24h_ProxL1_12hReb:
      Macro (>=24h) 3-stream Anchor + bounded 1h Micro Residual, 12h cadence, H=72h (3d), Differentiable
      Active-Set L1 Proximal No-Trade Band, Extreme-Tail (<1% bars) Hysteresis Brake, Attached DD + 1x/2x/3x Stress.
  - [1] H1V2_Fam2_MacroAnchor_Slow24h_UltraLowTO:
      Full 3-stream Macro-24h Anchor, 24h cadence, H=96h (4d), ultra-low-TO target (<=16x/yr), beta_neut=0.88.
  - [2] H1V2_Fam3_PureBasis_FundWin24h_ProxL1:
      Sealed Pure Basis (`hard_mask_price=True`, `hard_mask_crowd=True`, `carry_mode='basis_only'`), 24h cadence
      snapped strictly to pre-funding window `hour%8==6` (zero 0ms settlement race!), H=96h, beta_neut=0.90.
  - [3] H1V2_Fam4_PurePriceTaker_Slow24h_ProxL1:
      Sealed Pure Price + Taker (`hard_mask_carry=True`, `hard_mask_crowd=True`), 24h cadence, H=96h (4d),
      orthogonal Bear & JulAug26 diversifier with low-TO L1 proximal execution.

Drop-in Colab L4/T4 CLI parity with `hourly_1h/train_1h_gpu.py` (enforces `allow_tf32=False`, exact `0.00e+00` FP32
odd-actor / even-critic / even-tau_mult equivariance, 168-bar double-purged folds, and atomic `.npz`/`.json` outputs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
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
from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    PURGE_BARS_1H,
    HourlyMarketBundle,
    compute_hourly_fold_splits,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    DEFAULT_FEE_RATE_1H,
    DEFAULT_IMPACT_COEF_1H,
    Fast1HCryptoEnv,
    _project_c0_1h_np,
    apply_causal_1h_invcorr_dd_blend,
    compute_1h_eff_vol_panel,
    compute_causal_1h_market_state_vol_panel,
    compute_causal_ew_mkt_beta_1h_panel,
    compute_causal_row_norm_zca_1h_panel,
    compute_eb_condrg_fold_weights_1h,
    eval_val_r6_metrics_batch_1h,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.train_1h_gpu import _load_mode_a_weights
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.derived_physics_1h import (
    augment_hourly_bundle_with_derived_physics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.eval_1h_v24_metrics import (
    eval_1h_v24_apples_to_apples,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v24_defensive import (
    DefensiveOverlayV24Config,
    MTFDefensiveBlendConfig,
    apply_causal_1h_v24_defensive_overlay,
    blend_mtf_4h_1h_defensive,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent01_1h_lowto.mode_b_v2_module import (
    MODE_B_V2_FAMILIES,
    MODE_B_V24_EXTENDED_FAMILIES,
    MODE_B_V24_SQUEEZE_DEFENSE_FAM5,
    CVaRSHACConfig1HV2,
    EnvConfig1HV2,
    ModeB_V2_LowTO_Spec,
    build_1h_v2_actor,
    build_1h_v2_critic,
    probe_1h_v2_equivariance,
    train_cvar_shac_1h_v2_fold_seed,
    with_v23_upgrades,
    with_v24_upgrades,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import _atomic_npy_save

DEFAULT_1H_V2_CKPT_DIR = NEXT_CKPT_ROOT / 'hourly_1h_v2'
DEFAULT_1H_V2_OUT_JSON = NEXT_RUNS_DIR / 'rl_crypto_1h_mode_b_v2_results.json'
SEEDS_1H_V2_GPU: tuple[int, ...] = (21101, 21202, 21303, 21404, 21505, 21606)
SEEDS_1H_V2_CPU: tuple[int, ...] = (21101, 21202)


def _h1_v2_signature(
    spec: ModeB_V2_LowTO_Spec,
    base_cfg: CVaRSHACConfig1HV2,
    splits: list[CryptoFoldSplit],
    seeds: tuple[int, ...],
    data_sha: str,
) -> dict:
    return {
        'version': 'rl_crypto_1h_mode_b_v2',
        'family': spec.to_dict(),
        'env_cfg': spec.build_env_cfg().to_dict(),
        'reward_cfg': spec.build_reward_cfg().to_dict(),
        'shac_cfg': spec.build_shac_cfg(base_cfg).to_dict(),
        'data_sha256': data_sha,
        'refits': [s.refit for s in splits],
        'seeds': list(seeds),
    }


def _ensure_1h_v2_shared_panels(
    bundle: HourlyMarketBundle,
    spec: ModeB_V2_LowTO_Spec,
    env_cfg: EnvConfig1HV2,
) -> tuple[Path, Path, Path, Path]:
    shm_root = Path('/dev/shm') if Path('/dev/shm').is_dir() else Path(tempfile.gettempdir())
    cdir = shm_root / 'rl_crypto_1h_mode_b_v2_cache'
    cdir.mkdir(parents=True, exist_ok=True)
    key = (
        f'u16_1h_{bundle.data_sha256[:12]}_cw{env_cfg.corr_window}_l{int(round(env_cfg.corr_lam * 1000))}'
        f'_vf{int(round(env_cfg.vol_floor_rel * 1000))}_sq{int(round(env_cfg.squeeze_v6_mult * 1000))}'
    )
    bkey = f'u16_1h_{bundle.data_sha256[:12]}_bw{env_cfg.beta_window}'
    mkey = f'u16_1h_{bundle.data_sha256[:12]}_prem168_r{max(int(env_cfg.rebalance_bars), 6)}_m{int(spec.use_prem168_mkt_vol)}'

    p_veff = cdir / f'{key}_veff.npy'
    p_pcorr = cdir / f'{key}_pcorr_rn.npy'
    p_mbeta = cdir / f'{bkey}_ewbeta.npy'
    p_mmkt = cdir / f'{mkey}_mmkt.npy'

    if not p_veff.is_file():
        _atomic_npy_save(
            p_veff,
            compute_1h_eff_vol_panel(
                bundle.vol_ref,
                bundle.v6,
                bundle.alive,
                squeeze_v6_mult=env_cfg.squeeze_v6_mult,
                vol_floor_rel=env_cfg.vol_floor_rel,
                vol_floor=env_cfg.vol_floor,
            ),
        )
    if not p_pcorr.is_file():
        _atomic_npy_save(
            p_pcorr,
            compute_causal_row_norm_zca_1h_panel(
                bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam
            ),
        )
    if not p_mbeta.is_file():
        _atomic_npy_save(
            p_mbeta,
            compute_causal_ew_mkt_beta_1h_panel(bundle.ret1, bundle.alive, window=env_cfg.beta_window),
        )
    if not p_mmkt.is_file():
        mm = (
            compute_causal_1h_market_state_vol_panel(
                bundle, rebalance_bars=max(int(env_cfg.rebalance_bars), 6)
            )
            if spec.use_prem168_mkt_vol
            else np.ones(bundle.X_odd.shape[0], dtype=np.float32)
        )
        _atomic_npy_save(p_mmkt, mm)
    return p_veff, p_pcorr, p_mbeta, p_mmkt


def _h1_v2_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: ModeB_V2_LowTO_Spec,
    shac_cfg: CVaRSHACConfig1HV2,
    splits_use: list[CryptoFoldSplit],
    bundle_path: Path,
    dev_str: str,
    panel_paths: tuple[Path, Path, Path, Path],
):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda_v14()
    tf32_off = (
        (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32))
        if torch.cuda.is_available()
        else True
    )
    assert tf32_off, 'Worker TF32 must be disabled!'
    dev = torch.device(dev_str)

    bundle = load_hourly_bundle(cache_path=bundle_path)
    if bool(spec.use_derived_physics):
        bundle = augment_hourly_bundle_with_derived_physics(bundle)
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    env = Fast1HCryptoEnv(
        bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        use_prem168_mkt_vol=spec.use_prem168_mkt_vol,
        precomputed_v_eff=np.load(panel_paths[0]),
        precomputed_p_corr=np.load(panel_paths[1]),
        precomputed_mkt_beta=np.load(panel_paths[2]),
        precomputed_m_mkt=np.load(panel_paths[3]),
    )
    T, N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]
    out = []
    for si, sd in seed_pairs:
        w_seed = np.zeros((T, N), dtype=np.float32)
        w_vals, flogs = [], []
        eq_p = None
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, critic, flog = train_cvar_shac_1h_v2_fold_seed(
                bundle,
                sp,
                env_cfg,
                reward_cfg,
                shac_cfg,
                seed=int(sd * 100 + fi),
                device=dev,
                env_cached=env,
            )
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            w_seed[sp.test_start : sp.test_end] = flog.pop('w_test_oos')
            w_vals.append(flog.pop('w_val_oos'))
            flogs.append(flog)
            if si == 0 and fi == 0:
                eq_p = probe_1h_v2_equivariance(
                    actor, critic, device=dev, n_coins_list=(N,), lambda_cvar=shac_cfg.lambda_cvar
                )
        print(f'    [{spec.name}][W{worker_id}] finished seed {sd} ({len(splits_use)} folds)', flush=True)
        out.append((si, w_seed, w_vals, flogs, eq_p))
    return tf32_off, out


def _compute_val_gated_weights_1h_v2(
    seed_weights: np.ndarray,
    val_weights_per_fold: list[list[np.ndarray | None]],
    bundle: HourlyMarketBundle,
    splits_use: list[CryptoFoldSplit],
    spec: ModeB_V2_LowTO_Spec,
    *,
    eq_blend_floor: float = 0.0,
) -> tuple[np.ndarray, list[list[float]], list[dict]]:
    S, T, N = seed_weights.shape
    w_gated = np.zeros((T, N), dtype=np.float32)
    alphas_all, diags_all = [], []
    rcfg = spec.build_reward_cfg()
    eq_w = np.full(S, 1.0 / float(S), dtype=np.float64)
    eb_floor = float(np.clip(eq_blend_floor, 0.0, 1.0))
    for fi, sp in enumerate(splits_use):
        wv_list = val_weights_per_fold[fi]
        if all(x is not None for x in wv_list) and (sp.val_end - 1 - sp.val_start) >= 24:
            wv_batch = np.stack([x for x in wv_list if x is not None], axis=0)
            vm = eval_val_r6_metrics_batch_1h(
                wv_batch,
                bundle,
                sp.val_start,
                sp.val_end,
                fee_rate=rcfg.fee_rate,
                impact_coef_1h=rcfg.impact_coef_1h,
                funding_reward_mult=rcfg.funding_reward_mult,
                w_cost_extra=rcfg.w_cost_extra,
                target_vol_ann=rcfg.target_vol_ann,
            )
            alpha, diag = compute_eb_condrg_fold_weights_1h(wv_batch, vm, rebalance_bars=spec.rebalance_bars)
            if eb_floor > 0.0:
                alpha = eb_floor * eq_w + (1.0 - eb_floor) * alpha
                alpha = alpha / max(float(np.sum(alpha)), 1e-12)
                diag['eq_blend_floor'] = eb_floor
                diag['n_eff_damped'] = round(float(1.0 / max(float(np.sum(alpha * alpha)), 1e-12)), 4)
            diag['refit'] = sp.refit
        else:
            alpha = eq_w.copy()
            diag = {'refit': sp.refit, 'n_eff': float(S), 'lam_eb': 0.0}
        w_gated[sp.test_start : sp.test_end] = np.tensordot(
            alpha.astype(np.float32), seed_weights[:, sp.test_start : sp.test_end, :], axes=([0], [0])
        )
        alphas_all.append([round(float(x), 5) for x in alpha.tolist()])
        diags_all.append(diag)
    return w_gated, alphas_all, diags_all


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Mode B v2: Low-TO Cost-Aware 1h Odd-Symmetric CVaR-SHAC Runner')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--bundle-path', type=Path, default=DEFAULT_1H_BUNDLE_PATH)
    parser.add_argument('--ckpt-dir', type=Path, default=DEFAULT_1H_V2_CKPT_DIR)
    parser.add_argument('--out-json', type=Path, default=DEFAULT_1H_V2_OUT_JSON)
    parser.add_argument('--only-family', type=int, default=None)
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--assemble-from-ckpts', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--v23-preset', action='store_true', help='Opt-in Mode B v2.3 upgrades (FirmBand + CrashGuard + Antithetic + Bellman + V-REx)')
    parser.add_argument('--v24-preset', action='store_true', help='Opt-in Mode B v2.4 upgrades (v2.3 + max_mult<=1.0 defensive cap + LOO/TopDay/RiskShare + Price floor)')
    parser.add_argument('--include-fam5', action='store_true', help='Include 5th orthogonal NoCrowd Anti-Squeeze family (index 4) under --v24-preset')
    parser.add_argument('--mode-a-npz', type=Path, default=None)
    parser.add_argument('--mode-a-key', type=str, default=None)
    parser.add_argument('--eval-start', type=str, default='2024-01-01')
    parser.add_argument('--eval-end', type=str, default='2026-09-01')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda_v14()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    t_all = time.perf_counter()

    bundle = load_hourly_bundle(cache_path=args.bundle_path)
    ts = bundle.timestamps
    T, N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]

    if T >= 10000:
        splits = compute_hourly_fold_splits(ts, REFITS)
    elif T >= 180:
        t_tr_s = min(16, max(1, T // 12))
        t_tr_e = max(t_tr_s + 72, int(T * 0.50))
        t_va_s = min(T - 44, t_tr_e + min(12, max(1, T // 24)))
        t_va_e = max(t_va_s + 28, int(T * 0.76))
        t_te_s = min(T - 12, t_va_e + min(12, max(1, T // 24)))
        splits = [
            CryptoFoldSplit(
                refit=str(ts[t_te_s])[:10],
                train_start=t_tr_s,
                train_end=t_tr_e,
                val_start=t_va_s,
                val_end=t_va_e,
                test_start=t_te_s,
                test_end=T,
                purge_bars=max(0, t_te_s - t_va_e),
            )
        ]
    else:
        # Ultra-tiny Cloud Rule V4 synthetic smoke path (e.g., T=48..179, N=6)
        t_tr_s = max(2, T // 16)
        t_tr_e = max(t_tr_s + 16, int(T * 0.50))
        t_va_s = min(T - 16, t_tr_e + 2)
        t_va_e = min(T - 10, max(t_va_s + 8, int(T * 0.75)))
        t_te_s = min(T - 6, t_va_e + 1)
        splits = [
            CryptoFoldSplit(
                refit=str(ts[t_te_s])[:10],
                train_start=t_tr_s,
                train_end=t_tr_e,
                val_start=t_va_s,
                val_end=t_va_e,
                test_start=t_te_s,
                test_end=T,
                purge_bars=max(0, t_te_s - t_va_e),
            )
        ]

    if args.smoke:
        h_smoke = 24 if T >= 180 else max(6, min(12, (splits[0].train_end - splits[0].train_start) // 2))
        d_smoke = 32 if T >= 180 else 16
        base_cfg = CVaRSHACConfig1HV2(
            d_model=d_smoke, d_critic=d_smoke, d_micro=max(8, d_smoke // 2), num_envs=4, horizon=h_smoke, total_iters=2, critic_epochs=1
        )
        fams = (MODE_B_V2_FAMILIES[0], MODE_B_V2_FAMILIES[2])
        seeds = SEEDS_1H_V2_CPU
        splits_use = splits[:2]
    elif dev.type == 'cuda' or args.assemble_from_ckpts:
        base_cfg = CVaRSHACConfig1HV2(
            d_model=64, d_critic=64, d_micro=24, num_envs=24, horizon=72, total_iters=32, critic_epochs=3
        )
        fams = MODE_B_V2_FAMILIES
        seeds = SEEDS_1H_V2_GPU
        splits_use = splits
    else:
        base_cfg = CVaRSHACConfig1HV2(
            d_model=64, d_critic=64, d_micro=24, num_envs=24, horizon=72, total_iters=32, critic_epochs=3
        )
        fams = MODE_B_V2_FAMILIES
        seeds = SEEDS_1H_V2_CPU
        splits_use = splits

    fam_pool = MODE_B_V24_EXTENDED_FAMILIES if (args.v24_preset and args.include_fam5) else (
        tuple(with_v24_upgrades(f) for f in MODE_B_V2_FAMILIES) if args.v24_preset else (
            tuple(with_v23_upgrades(f) for f in MODE_B_V2_FAMILIES) if args.v23_preset else MODE_B_V2_FAMILIES
        )
    )
    if args.only_family is not None:
        fams = (fam_pool[int(args.only_family)],)
    elif args.v24_preset and args.include_fam5 and not args.smoke:
        fams = fam_pool
    elif args.v24_preset:
        fams = tuple(with_v24_upgrades(f) for f in fams)
    elif args.v23_preset:
        fams = tuple(with_v23_upgrades(f) for f in fams)

    if args.v24_preset:
        if args.ckpt_dir == DEFAULT_1H_V2_CKPT_DIR:
            args.ckpt_dir = NEXT_CKPT_ROOT / 'hourly_1h_v24'
        if args.out_json == DEFAULT_1H_V2_OUT_JSON:
            args.out_json = NEXT_RUNS_DIR / 'rl_crypto_1h_mode_b_v24_results.json'
    elif args.v23_preset:
        if args.ckpt_dir == DEFAULT_1H_V2_CKPT_DIR:
            args.ckpt_dir = NEXT_CKPT_ROOT / 'hourly_1h_v23'
        if args.out_json == DEFAULT_1H_V2_OUT_JSON:
            args.out_json = NEXT_RUNS_DIR / 'rl_crypto_1h_mode_b_v23_results.json'

    eval_start, eval_end = str(args.eval_start), str(args.eval_end)
    oix_check = np.flatnonzero((ts >= pd.Timestamp(eval_start)) & (ts < pd.Timestamp(eval_end)))
    if len(oix_check) < 2:
        eval_start = str(ts[splits_use[0].test_start])
        eval_end = str(ts[splits_use[-1].test_end - 1] + pd.Timedelta(hours=1))

    tf32_disabled = (
        (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32))
        if torch.cuda.is_available()
        else True
    )
    print(
        f'[Mode B v2 Low-TO 1h RL Runner] dev={dev} | tf32_disabled={tf32_disabled} '
        f'| T={T} N={N} | seeds={len(seeds)} | folds={len(splits_use)} | fams={[f.name for f in fams]}',
        flush=True,
    )

    families_out: dict[str, dict] = {}
    h1_eq_map: dict[str, np.ndarray] = {}
    h1_vg_map: dict[str, np.ndarray] = {}
    gpu_names_seen: list[str] = []
    ckpt_tf32_flags: list[bool] = []

    for spec in fams:
        ckpt_path = Path(args.ckpt_dir) / f'{spec.name}_oos.npz'
        sig = _h1_v2_signature(spec, base_cfg, splits_use, seeds, bundle.data_sha256)
        loaded = None
        if ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                sw = np.asarray(z['seed_weights'], dtype=np.float32)
                wg = (
                    np.asarray(z['val_gated_weights'], dtype=np.float32)
                    if 'val_gated_weights' in z
                    else np.mean(sw, axis=0).astype(np.float32)
                )
                if (
                    meta.get('signature') == sig
                    and meta.get('data_sha256') == bundle.data_sha256
                    and sw.shape == (len(seeds), T, N)
                ):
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
                raise FileNotFoundError(f'Missing Mode B v2 family checkpoint for assembly: {ckpt_path}')
            t0 = time.perf_counter()
            seed_weights = np.zeros((len(seeds), T, N), dtype=np.float32)
            val_weights_per_fold: list[list[np.ndarray | None]] = [[None] * len(seeds) for _ in range(len(splits_use))]
            fold_logs: list[dict] = []
            eq_probe = None
            shac_cfg = spec.build_shac_cfg(base_cfg)
            fam_bundle = augment_hourly_bundle_with_derived_physics(bundle) if bool(spec.use_derived_physics) else bundle
            p_probe = probe_1h_v2_equivariance(
                build_1h_v2_actor(shac_cfg, fam_bundle.odd_names, fam_bundle.even_names, device=dev),
                build_1h_v2_critic(shac_cfg, fam_bundle.odd_names, fam_bundle.even_names, device=dev),
                device=dev,
                n_coins_list=(N,),
                lambda_cvar=shac_cfg.lambda_cvar,
            )
            assert p_probe['exact_fp32_zero'] is True, f'Equivariance probe failed before training: {p_probe}'
            print(
                f'  [{spec.name}] reb={spec.rebalance_bars}h (fw={spec.funding_window_only}, drv={spec.use_derived_physics}, '
                f'dim={fam_bundle.X_odd.shape[2]}o/{fam_bundle.X_even.shape[2]}e) | H={shac_cfg.horizon}h '
                f'| iters={shac_cfg.total_iters} | TO_bud={spec.to_budget_ann}x | carry={spec.carry_mode} '
                f'| mask=(P:{spec.hard_mask_price},C:{spec.hard_mask_carry},K:{spec.hard_mask_crowd},M:{spec.hard_mask_micro}) '
                f'| eq_err=(mu={p_probe["mu_sign_odd_max_err"]:.2e}, tau={p_probe["tau_mult_sign_even_max_err"]:.2e}, '
                f'Q10={p_probe["q10_sign_even_max_err"]:.2e}, perm={p_probe["perm_max_err"]:.2e})',
                flush=True,
            )

            n_workers = min(max(int(args.gpu_workers), 1), 4, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1
            if n_workers > 1:
                env_cfg = spec.build_env_cfg()
                panel_paths = _ensure_1h_v2_shared_panels(bundle, spec, env_cfg)
                print(
                    f'    [{spec.name}] Launching {n_workers} parallel CUDA worker processes over {len(seeds)} seeds...',
                    flush=True,
                )
                buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    worker_results = pool.starmap(
                        _h1_v2_gpu_worker,
                        [
                            (wi, bkt, spec, shac_cfg, splits_use, Path(args.bundle_path), str(dev), panel_paths)
                            for wi, bkt in enumerate(buckets)
                            if bkt
                        ],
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
                print(
                    f'    [{spec.name}] completed all {len(seeds) * len(splits_use)} fold-seeds in '
                    f'{time.perf_counter() - t0:.1f}s ({n_workers}x GPU workers)',
                    flush=True,
                )
            else:
                env_cfg = spec.build_env_cfg()
                reward_cfg = spec.build_reward_cfg()
                env = Fast1HCryptoEnv(
                    fam_bundle,
                    env_cfg=env_cfg,
                    reward_cfg=reward_cfg,
                    device=dev,
                    use_prem168_mkt_vol=spec.use_prem168_mkt_vol,
                )
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(splits_use):
                        t_fs = time.perf_counter()
                        actor, critic, flog = train_cvar_shac_1h_v2_fold_seed(
                            fam_bundle,
                            sp,
                            env_cfg,
                            reward_cfg,
                            shac_cfg,
                            seed=int(sd * 100 + fi),
                            device=dev,
                            env_cached=env,
                        )
                        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                        flog['outer_seed'] = int(sd)
                        seed_weights[si, sp.test_start : sp.test_end] = flog.pop('w_test_oos')
                        val_weights_per_fold[fi][si] = flog.pop('w_val_oos')
                        fold_logs.append(flog)
                        if si == 0 and fi == 0:
                            eq_probe = probe_1h_v2_equivariance(
                                actor, critic, device=dev, n_coins_list=(N,), lambda_cvar=shac_cfg.lambda_cvar
                            )

            w_val_gated, fold_seed_alphas, val_gate_diags = _compute_val_gated_weights_1h_v2(
                seed_weights, val_weights_per_fold, bundle, splits_use, spec,
                eq_blend_floor=0.50 if (bool(args.v23_preset) or bool(args.v24_preset)) else 0.0,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            gname = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
            gpu_names_seen.append(gname)
            ckpt_tf32_flags.append(bool(tf32_disabled))
            meta = {
                'signature': sig,
                'data_sha256': bundle.data_sha256,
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
                val_gated_weights=w_val_gated,
                weights_1h=w_val_gated,
                data_sha256=np.array(bundle.data_sha256),
                meta=np.array(json.dumps(meta)),
            )

        w_eq = np.mean(seed_weights, axis=0).astype(np.float32)
        h1_eq_map[spec.name] = w_eq
        h1_vg_map[spec.name] = w_val_gated

        per_seed = []
        for si, sd in enumerate(seeds):
            sm = eval_crypto_1h_weight_matrix(
                bundle,
                seed_weights[si],
                start=eval_start,
                end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H,
                impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            )
            per_seed.append({
                'seed': int(sd),
                'sharpe_1h_0x': sm['cost0']['sharpe_1h'],
                'sharpe_1h_1x': sm['cost1']['sharpe_1h'],
                'sharpe_1h_2x': sm['cost2']['sharpe_1h'],
                'sharpe_1h_3x': sm['stress_and_breadth']['sharpe_1h_3x'],
                'break_even_x': sm['stress_and_breadth']['break_even_x'],
                'ex_btc_alpha_sr_1x': sm['cost1']['ex_btc_alpha_sharpe_1d'],
                'ex_trx_1x_sr': sm['stress_and_breadth']['ex_trx_1x_sr'],
                'xrp_net_pnl_pct': sm['stress_and_breadth']['xrp_net_pnl_pct'],
                'mdd_pct_1x': sm['cost1']['mdd_pct'],
                'calmar_1x': sm['cost1']['calmar'],
                'ann_turnover_x': sm['cost1']['ann_turnover_x'],
            })
        ss_srs = [x['sharpe_1h_1x'] for x in per_seed]
        g_means = [fl['gate_mean'] for fl in fold_logs if fl.get('gate_mean') is not None]
        g_stds = [fl['gate_std'] for fl in fold_logs if fl.get('gate_std') is not None]
        obr_vals = [fl['off_reb_brake_bar_frac'] for fl in fold_logs if fl.get('off_reb_brake_bar_frac') is not None]
        mic_vals = [fl['micro_to_macro_rms_mean'] for fl in fold_logs if fl.get('micro_to_macro_rms_mean') is not None]
        families_out[spec.name] = {
            'spec': spec.to_dict(),
            'primary_tag': spec.primary_tag,
            'elapsed_sec': elapsed,
            'equivariance_probe': eq_probe,
            'single_seed_sr_mean': round(float(np.mean(ss_srs)), 4),
            'single_seed_sr_std': round(float(np.std(ss_srs, ddof=1)) if len(ss_srs) > 1 else 0.0, 4),
            'off_reb_brake_bar_frac_mean': round(float(np.mean(obr_vals)), 5) if obr_vals else None,
            'micro_to_macro_rms_mean': round(float(np.mean(mic_vals)), 4) if mic_vals else None,
            'metrics': eval_crypto_1h_weight_matrix(
                bundle, w_val_gated, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
            'metrics_v24_utc4h': eval_1h_v24_apples_to_apples(
                bundle, w_val_gated, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
            'metrics_equal_weight': eval_crypto_1h_weight_matrix(
                bundle, w_eq, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
            'val_gate_diags': val_gate_diags,
            'fold_seed_alphas': fold_seed_alphas,
            'per_seed_summary': per_seed,
            'gate_mean_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_means, axis=0)] if g_means else None,
            'gate_std_price_carry_crowd': [round(float(x), 4) for x in np.mean(g_stds, axis=0)] if g_stds else None,
        }

    n_total_seeds = len(fams) * len(seeds)
    ens_specs: list[tuple[str, np.ndarray]] = []
    mode_a_info: dict | None = None
    if args.only_family is None and len(h1_vg_map) >= 1:
        w_mode_b_raw = np.mean(np.stack(list(h1_vg_map.values()), axis=0), axis=0).astype(np.float32)
        w_mode_b_ic = apply_causal_1h_invcorr_dd_blend(
            bundle,
            h1_vg_map,
            vol_window=336,
            corr_window=672,
            dd_k=30.0,
            fee_rate=DEFAULT_FEE_RATE_1H,
            impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            max_coin=0.18,
            max_net=0.05,
            max_gross=2.0,
            zero_center=True,
            rebalance_bars=12,
        )
        ens_specs.extend([
            (f'ModeB_V2_1h_WtEns_{n_total_seeds}S_ValGated_Raw', w_mode_b_raw),
            (f'ModeB_V2_1h_WtEns_{n_total_seeds}S_CausalInvCorrDD', w_mode_b_ic),
        ])
        if args.v24_preset:
            w_mb_def, _ = apply_causal_1h_v24_defensive_overlay(
                bundle, w_mode_b_ic, DefensiveOverlayV24Config(),
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            )
            ens_specs.append((f'ModeB_V24_1h_WtEns_{n_total_seeds}S_CausalInvCorrDD_Defensive', w_mb_def))

        if args.mode_a_npz is not None:
            mode_a_path = Path(args.mode_a_npz)
            if not mode_a_path.is_file():
                raise FileNotFoundError(f'Specified --mode-a-npz does not exist: {mode_a_path}')
            w_mode_a, mode_a_key = _load_mode_a_weights(mode_a_path, bundle, preferred_key=args.mode_a_key)
            mode_a_info = {'path': str(mode_a_path), 'array_key': mode_a_key}
            w_mtf_eq = np.zeros((T, N), dtype=np.float32)
            w_mix_raw = 0.5 * w_mode_a + 0.5 * w_mode_b_ic
            for t in range(T):
                if np.any(bundle.alive[t]) and np.max(np.abs(w_mix_raw[t])) > 0.0:
                    w_mtf_eq[t] = _project_c0_1h_np(
                        w_mix_raw[t], bundle.alive[t], max_coin=0.18, max_net=0.05, max_gross=2.0, zero_center=True
                    ).astype(np.float32)
            mtf_2cluster = {'ModeA_4h_Cluster': w_mode_a, 'ModeB_V2_1h_Cluster': w_mode_b_ic}
            w_mtf_ic = apply_causal_1h_invcorr_dd_blend(
                bundle,
                mtf_2cluster,
                vol_window=336,
                corr_window=672,
                dd_k=30.0,
                fee_rate=DEFAULT_FEE_RATE_1H,
                impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
                max_coin=0.18,
                max_net=0.05,
                max_gross=2.0,
                zero_center=True,
                rebalance_bars=12,
            )
            ens_specs.extend([
                ('ModeA_4h_Baseline_1hEval', w_mode_a),
                ('MTF_4hModeA_1hModeBV2_Eq50_50', w_mtf_eq),
                ('MTF_4hModeA_1hModeBV2_CausalInvCorrDD', w_mtf_ic),
            ])
            if args.v24_preset:
                w_mtf_def, _ = blend_mtf_4h_1h_defensive(
                    bundle,
                    w_mode_a,
                    w_mode_b_ic,
                    MTFDefensiveBlendConfig(),
                    DefensiveOverlayV24Config(),
                    fee_rate=DEFAULT_FEE_RATE_1H,
                    impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
                )
                ens_specs.append(('MTF_4hModeA_1hModeBV24_DefensiveConvex', w_mtf_def))

    ensembles_out: dict[str, dict] = {}
    for ename, ew in ens_specs:
        _save_npz_atomic(
            Path(args.ckpt_dir) / f'{ename}_oos.npz',
            weights_1h=ew.astype(np.float32),
            data_sha256=np.array(bundle.data_sha256),
        )
        ensembles_out[ename] = {
            'metrics': eval_crypto_1h_weight_matrix(
                bundle, ew, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
            'metrics_v24_utc4h': eval_1h_v24_apples_to_apples(
                bundle, ew, start=eval_start, end=eval_end,
                fee_rate=DEFAULT_FEE_RATE_1H, impact_coef_1h=DEFAULT_IMPACT_COEF_1H,
            ),
        }

    # Inter-family 1h net return correlation matrix
    oix = np.flatnonzero((ts >= pd.Timestamp(eval_start)) & (ts < pd.Timestamp(eval_end)))
    prev_ix = np.maximum(oix - 1, 0)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    fam_names = list(h1_vg_map.keys())
    fam_rets = []
    for fn in fam_names:
        we = np.asarray(h1_vg_map[fn][prev_ix], dtype=np.float64)
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
        dw = np.abs(we - wp)
        nr = (
            np.sum(we * r_oos - we * f_oos, axis=1)
            - DEFAULT_FEE_RATE_1H * np.sum(dw, axis=1)
            - DEFAULT_IMPACT_COEF_1H * np.sum(sig_oos * (dw ** 1.5), axis=1)
        )
        fam_rets.append(nr)
    if len(fam_rets) >= 2:
        cmat = np.nan_to_num(np.corrcoef(np.stack(fam_rets, axis=0)), nan=0.0)
        off = [float(cmat[i, j]) for i in range(len(fam_rets)) for j in range(len(fam_rets)) if i != j]
        corr_info = {
            'families': fam_names,
            'matrix': [[round(float(cmat[i, j]), 4) for j in range(len(fam_rets))] for i in range(len(fam_rets))],
            'mean_offdiag_corr': round(float(np.mean(off)), 4),
        }
    else:
        corr_info = {'families': fam_names, 'matrix': [[1.0]], 'mean_offdiag_corr': 1.0}

    def _compute_dsr_1h(
        all_annual_srs: list[float],
        n_obs: int,
        cand_sr_ann: float,
        *,
        bars_per_year: int = BARS_PER_YEAR_1H,
        n_eff_grid: tuple[int, ...] = (20, 50, 100),
    ) -> dict:
        """Deflated Sharpe Ratio parameterized strictly by 1h bars_per_year=8760."""
        import math as _m
        from statistics import NormalDist as _ND

        ann = _m.sqrt(float(bars_per_year))
        sr_bar = float(cand_sr_ann) / ann
        vals = np.asarray([float(x) / ann for x in all_annual_srs if np.isfinite(x)], dtype=np.float64)
        disp = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.005
        disp = max(disp, 1e-4)
        se = _m.sqrt(1.0 / max(int(n_obs) - 1, 1))
        nd = _ND()
        gamma = 0.5772156649015329
        out = {}
        for ne in n_eff_grid:
            bench = disp * ((1.0 - gamma) * nd.inv_cdf(1.0 - 1.0 / float(ne)) + gamma * nd.inv_cdf(1.0 - 1.0 / (_m.e * float(ne))))
            out[str(ne)] = round(float(nd.cdf((sr_bar - bench) / max(se, 1e-12))), 5)
        return {'per_bar_sr_disp_1h': round(disp, 6), 'bars_per_year': int(bars_per_year), 'dsr_by_n_eff': out}

    all_srs = [families_out[k]['metrics']['cost1']['sharpe_1h'] for k in families_out] + [
        ensembles_out[k]['metrics']['cost1']['sharpe_1h'] for k in ensembles_out
    ]
    dsr_out = {
        k: _compute_dsr_1h(all_srs, len(oix), ensembles_out[k]['metrics']['cost1']['sharpe_1h'])
        for k in ensembles_out
    }

    eff_gpu_name = (
        torch.cuda.get_device_name(0)
        if dev.type == 'cuda'
        else (sorted(set(gpu_names_seen))[0] if gpu_names_seen else 'CPU')
    )
    eff_tf32_off = bool(tf32_disabled and (all(ckpt_tf32_flags) if ckpt_tf32_flags else True))
    report = {
        'version': 'rl_crypto_1h_mode_b_v2',
        'device': str(dev),
        'gpu_name': eff_gpu_name,
        'allow_tf32_disabled': eff_tf32_off,
        'elapsed_sec': round(time.perf_counter() - t_all, 2),
        'bars_per_year': int(BARS_PER_YEAR_1H),
        'purge_bars': int(PURGE_BARS_1H),
        'fee_rate': DEFAULT_FEE_RATE_1H,
        'impact_coef_1h': DEFAULT_IMPACT_COEF_1H,
        'data_sha256': bundle.data_sha256,
        'symbols': list(bundle.symbols),
        'odd_dim': int(bundle.X_odd.shape[2]),
        'even_dim': int(bundle.X_even.shape[2]),
        'eval_window': {'start': eval_start, 'end': eval_end, 'bars_1h': int(len(oix))},
        'seeds': list(seeds),
        'base_cvar_shac_v2_cfg': base_cfg.to_dict(),
        'splits': [sp.__dict__ for sp in splits_use],
        'mode_a_blend_source': mode_a_info,
        'inter_family_return_corr': corr_info,
        'dsr_sensitivity_1h': dsr_out,
        'families': families_out,
        'ensembles': ensembles_out,
    }
    atomic_json_write(args.out_json, report)
    sha = hashlib.sha256(Path(args.out_json).read_bytes()).hexdigest()
    Path(args.out_json).with_suffix('.json.sha256').write_text(
        f'{sha}  {Path(args.out_json).name}\n', encoding='utf-8'
    )

    print(f'\n=== Mode B v2 Low-TO 1h RL Results ({report["elapsed_sec"]:.1f}s) -> {args.out_json} ===', flush=True)
    for fn, fe in families_out.items():
        m = fe['metrics']
        sb = m['stress_and_breadth']
        print(
            f'  {fn:42s} | 0x={m["cost0"]["sharpe_1h"]:+.3f} 1x={m["cost1"]["sharpe_1h"]:+.3f} '
            f'2x={m["cost2"]["sharpe_1h"]:+.3f} 3x={sb["sharpe_1h_3x"]:+.3f} BE={sb["break_even_x"]:.2f}x '
            f'| TO={m["cost1"]["ann_turnover_x"]:5.1f}x MDD={m["cost1"]["mdd_pct"]:6.2f}% '
            f'| offReb={fe["off_reb_brake_bar_frac_mean"]} Bear={m["bear_sr_1x"]:+.3f}',
            flush=True,
        )
    for en, em_wrap in ensembles_out.items():
        em = em_wrap['metrics']
        sb = em['stress_and_breadth']
        print(
            f'  [ENS] {en:38s} | 0x={em["cost0"]["sharpe_1h"]:+.3f} 1x={em["cost1"]["sharpe_1h"]:+.3f} '
            f'2x={em["cost2"]["sharpe_1h"]:+.3f} 3x={sb["sharpe_1h_3x"]:+.3f} BE={sb["break_even_x"]:.2f}x '
            f'| TO={em["cost1"]["ann_turnover_x"]:5.1f}x MDD={em["cost1"]["mdd_pct"]:6.2f}%',
            flush=True,
        )
    return report


if __name__ == '__main__':
    main()
