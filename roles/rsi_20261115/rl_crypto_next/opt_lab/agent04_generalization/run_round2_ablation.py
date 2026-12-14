"""Round 2 Controlled Single-Fold Cross-Universe & Anti-Overfit Micro-Ablation Benchmark (Opt-04).

Strictly obeys Supervision Charter:
  - Uses ONLY frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz`, `u60_binance_4h_bundle.npz`).
  - Strictly single-fold fast CPU micro-benchmark (<= 60s total, d_model=32, B=8, H=12, iters=14).
  - Zero-shot cross-universe transfer evaluated on legal disjoint pools inside `u60 \\ u16`
    (`u44_pool_A_15`, `u44_pool_B_15`) plus OI/LSR-ablated stress (`u16_no_oi_lsr`, `u44_A_no_oi_lsr`).
  - Outputs `ROUND_2_REPORT.json`.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    probe_v15_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    EquivariantAugConfig,
    RegimeSamplerConfig,
    StructuredModalityDropoutConfig,
    SubUniverseDropoutConfig,
    V17GeneralizationConfig,
    WeightSpaceRegConfig,
    build_oi_lsr_ablated_bundle,
    build_subuniverse_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
    CVaRSHACConfigV17,
    eval_cross_universe_transfer,
    train_cvar_shac_v17_fold_seed,
)

OUT_DIR = Path(__file__).resolve().parent


def _build_ablation_arms() -> list[tuple[str, CVaRSHACConfigV17]]:
    off_sub = SubUniverseDropoutConfig(enabled=False)
    off_mod = StructuredModalityDropoutConfig(enabled=False)
    off_aug = EquivariantAugConfig(enabled=False)
    off_reg = RegimeSamplerConfig(enabled=False)
    off_w = WeightSpaceRegConfig(spectral_penalty_coef=0.0, l2_init_anchor_coef=0.0)

    on_sub = SubUniverseDropoutConfig(enabled=True, p_drop_lo=0.20, p_drop_hi=0.35, min_active_coins=8)
    on_mod = StructuredModalityDropoutConfig(enabled=True, p_crowd_episode_drop=0.25, p_crowd_coin_partial_prob=0.20)
    on_aug_rb = EquivariantAugConfig(enabled=True, antithetic_sign_flip=True, sign_flip_mode='antithetic_noise')
    on_aug_ind = EquivariantAugConfig(enabled=True, antithetic_sign_flip=False, sign_flip_mode='independent')
    on_reg = RegimeSamplerConfig(enabled=True)
    on_w = WeightSpaceRegConfig(
        ema_decay=0.88, ema_start_frac=0.40, swa_tail_frac=0.35, blend_ema_weight=0.50,
        spectral_penalty_coef=0.0025, spectral_target_odd=1.60, spectral_target_even=2.00,
        l2_init_anchor_coef=0.0002,
    )

    common = dict(
        d_model=32, d_critic=32, num_envs=8, horizon=12, total_iters=14, critic_epochs=2,
        use_prem42_mkt_vol=False, carry_dropout_p=0.35, beta_neut=0.75, rel_share_cap=0.105,
        compute_val_sharpness=True, sharpness_val_bars=180, sharpness_dirs=3,
    )
    return [
        ('A0_V16_Baseline', CVaRSHACConfigV17(
            **common, use_v17_generalization=False, use_ema_swa_blend=False,
        )),
        ('A1_SubUnivCoinDrop', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub, off_mod, off_aug, off_reg, off_w),
        )),
        ('A2_ModalityDrop', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(off_sub, on_mod, off_aug, off_reg, off_w),
        )),
        ('A3_EquivAug_Regime', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(off_sub, off_mod, on_aug_rb, on_reg, off_w),
        )),
        ('A4_WeightReg_EMASWA', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(off_sub, off_mod, off_aug, off_reg, on_w),
        )),
        ('A5_V17_Full_AntitheticRB', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub, on_mod, on_aug_rb, on_reg, on_w),
        )),
        ('A6_V17_Full_IndepSign', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub, on_mod, on_aug_ind, on_reg, on_w),
        )),
    ]


def _agg_mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def main() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    torch.set_num_threads(4)

    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    # Single representative fold spanning bull + bear onset (2025-07-01 .. 2026-01-01)
    sp = splits[3]
    ts = b60.timestamps
    pre_m = ts < pd.Timestamp('2024-01-01')
    oos_m = (ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))

    # Construct legal disjoint u60 \ u16 holdout pools (strictly <= 2026-09-01)
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    a44_oos = b60.alive[oos_m][:, u44_idx].mean(axis=0)
    a44_pre = b60.alive[pre_m][:, u44_idx].mean(axis=0)
    qv44_pre = np.array([float(np.mean(b60.X_even[pre_m, i, 6][b60.alive[pre_m, i]])) for i in u44_idx])
    clean_idx = [
        i for _, i in sorted(
            [(qv44_pre[k], u44_idx[k]) for k in range(len(u44_idx)) if a44_oos[k] >= 0.98 and a44_pre[k] >= 0.85],
            key=lambda kv: kv[0], reverse=True,
        )
    ]
    pool_a_idx = clean_idx[0:30:2]
    pool_b_idx = clean_idx[1:30:2]

    b16_no_oi = build_oi_lsr_ablated_bundle(b16)
    b_u44_a = build_subuniverse_bundle(b60, pool_a_idx, recompute_cov=True)
    b_u44_b = build_subuniverse_bundle(b60, pool_b_idx, recompute_cov=True)
    b_u44_a_no_oi = build_oi_lsr_ablated_bundle(b_u44_a)

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    # Pre-build all 5 evaluation environments ONCE
    e16 = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e16_no_oi = FastV15CryptoEnv(b16_no_oi, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    eu44_a = FastV15CryptoEnv(b_u44_a, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    eu44_b = FastV15CryptoEnv(b_u44_b, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    eu44_a_no_oi = FastV15CryptoEnv(b_u44_a_no_oi, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)

    eval_envs = {
        'u16': (e16, b16),
        'u16_no_oi_lsr': (e16_no_oi, b16_no_oi),
        'u44_pool_A_15': (eu44_a, b_u44_a),
        'u44_pool_B_15': (eu44_b, b_u44_b),
        'u44_pool_A_no_oi': (eu44_a_no_oi, b_u44_a_no_oi),
    }

    seeds = (4201, 4202)
    arms = _build_ablation_arms()
    results: dict[str, dict] = {}
    t_prep = round(time.perf_counter() - t0, 2)
    print(f'[Round 2 Micro-Ablation] Env prep={t_prep}s | Fold={sp.refit} | arms={len(arms)} | seeds={seeds}', flush=True)

    for arm_name, cfg in arms:
        ta = time.perf_counter()
        per_seed = []
        w_u16_seeds = []
        eq_all_ok = True
        for sd in seeds:
            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                b16, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu',
                train_env_cached=e16, eval_env_cached=e16,
            )
            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(16, 15))
            eq_all_ok = eq_all_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)
            xe = eval_cross_universe_transfer(actor, eval_envs, sp, cfg)
            w_u16_seeds.append(flog['w_test_oos'])
            per_seed.append({
                'seed': sd,
                'equivariance': eq_p,
                'val_metrics': flog['val_metrics'],
                'val_sharpness': flog['val_sharpness'],
                'spectral_stats': flog['spectral_stats'],
                'cross_universe': xe,
            })

        # Pairwise seed cosine agreement on u16 OOS weights
        f0 = w_u16_seeds[0].ravel().astype(np.float64)
        f1 = w_u16_seeds[1].ravel().astype(np.float64)
        seed_cos = float(np.dot(f0, f1) / max(np.linalg.norm(f0) * np.linalg.norm(f1), 1e-12))

        # Aggregate per-universe means cleanly
        agg_u: dict[str, dict] = {}
        for uname in eval_envs:
            u_rows = [ps['cross_universe'][uname] for ps in per_seed]
            agg_u[uname] = {
                'sr_0x': _agg_mean(u_rows, 'sr_0x'),
                'sr_1x': _agg_mean(u_rows, 'sr_1x'),
                'sr_2x': _agg_mean(u_rows, 'sr_2x'),
                'sr_3x': _agg_mean(u_rows, 'sr_3x'),
                'be_x': _agg_mean(u_rows, 'be_x'),
                'ann_ret_pct': _agg_mean(u_rows, 'ann_ret_pct'),
                'mdd_pct': _agg_mean(u_rows, 'mdd_pct'),
                'calmar': _agg_mean(u_rows, 'calmar'),
                'ann_to_x': _agg_mean(u_rows, 'ann_to_x'),
                'ex_top1_1x': _agg_mean(u_rows, 'ex_top1_1x'),
                'ex_trx_1x': _agg_mean(u_rows, 'ex_trx_1x'),
                'trx_gross_share_pct': _agg_mean(u_rows, 'trx_gross_share_pct'),
                'xrp_net_pnl_pct': _agg_mean(u_rows, 'xrp_net_pnl_pct'),
                'eff_n_gross': _agg_mean(u_rows, 'eff_n_gross'),
                'pos_coins': _agg_mean(u_rows, 'pos_coins'),
                'c0_max_coin': max(r['c0_audit']['max_coin'] for r in u_rows),
                'c0_max_gross': max(r['c0_audit']['max_gross'] for r in u_rows),
                'c0_max_abs_net': max(r['c0_audit']['max_abs_net'] for r in u_rows),
                'c0_dead_max': max(r['c0_audit']['dead_coin_max_abs_w'] for r in u_rows),
            }

        u44_mean_1x = round(0.5 * (agg_u['u44_pool_A_15']['sr_1x'] + agg_u['u44_pool_B_15']['sr_1x']), 4)
        u44_mean_2x = round(0.5 * (agg_u['u44_pool_A_15']['sr_2x'] + agg_u['u44_pool_B_15']['sr_2x']), 4)
        oi_drop_delta_u16 = round(agg_u['u16_no_oi_lsr']['sr_1x'] - agg_u['u16']['sr_1x'], 4)
        oi_drop_delta_u44 = round(agg_u['u44_pool_A_no_oi']['sr_1x'] - agg_u['u44_pool_A_15']['sr_1x'], 4)
        sharp_r040_j = round(float(np.mean([ps['val_sharpness']['by_rho']['rho_0.040']['j_sharpness_mean'] for ps in per_seed])), 4)
        sharp_r040_w = round(float(np.mean([ps['val_sharpness']['by_rho']['rho_0.040']['weight_rel_l1_drift_mean'] for ps in per_seed])), 4)
        max_sig1 = round(float(np.mean([ps['spectral_stats']['max_sigma1'] for ps in per_seed])), 4)
        val_j = round(float(np.mean([ps['val_metrics']['J'] for ps in per_seed])), 4)

        results[arm_name] = {
            'elapsed_sec': round(time.perf_counter() - ta, 2),
            'exact_fp32_zero_all': eq_all_ok,
            'seed_cos_u16': round(seed_cos, 4),
            'val_J_mean': val_j,
            'max_sigma1_mean': max_sig1,
            'val_sharpness_j_rho040': sharp_r040_j,
            'val_w_drift_rho040': sharp_r040_w,
            'u44_disjoint_mean_1x': u44_mean_1x,
            'u44_disjoint_mean_2x': u44_mean_2x,
            'oi_drop_delta_u16_1x': oi_drop_delta_u16,
            'oi_drop_delta_u44_1x': oi_drop_delta_u44,
            'summary_by_universe': agg_u,
            'per_seed': per_seed,
        }
        print(
            f"  {arm_name:26s} ({results[arm_name]['elapsed_sec']:4.1f}s) | "
            f"u16={agg_u['u16']['sr_1x']:+.2f}(2x={agg_u['u16']['sr_2x']:+.2f},exTRX={agg_u['u16']['ex_trx_1x']:+.2f},TRX%g={agg_u['u16']['trx_gross_share_pct']:.1f}%) "
            f"| u16_noOI={agg_u['u16_no_oi_lsr']['sr_1x']:+.2f}(d={oi_drop_delta_u16:+.2f}) "
            f"| u44_AB={u44_mean_1x:+.2f}(2x={u44_mean_2x:+.2f}) "
            f"| u44_noOI={agg_u['u44_pool_A_no_oi']['sr_1x']:+.2f} "
            f"| sig1={max_sig1:.2f} wDrift={sharp_r040_w:.3f} scos={seed_cos:.3f} eq0={eq_all_ok}",
            flush=True,
        )

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 2,
        'protocol': {
            'scope': 'single_fold_fast_cpu_micro_ablation',
            'fold': sp.to_dict(),
            'train_universe': 'u16_only (testing true zero-shot transfer to disjoint u44_pool_A_15 & u44_pool_B_15!)',
            'micro_shac': {'d_model': 32, 'num_envs': 8, 'horizon': 12, 'total_iters': 14, 'critic_epochs': 2},
            'seeds': list(seeds),
            'u16_sha256': b16.data_sha256,
            'u60_sha256': b60.data_sha256,
            'u44_pool_A_symbols': b_u44_a.symbols,
            'u44_pool_B_symbols': b_u44_b.symbols,
        },
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'arms': results,
    }
    out_path = OUT_DIR / 'ROUND_2_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
