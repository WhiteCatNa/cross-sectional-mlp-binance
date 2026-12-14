"""Round 3 Controlled Multi-Coin Transfer Micro-Ablation: u45 -> u16 & NEVER-SEEN u15 (Opt-04).

Strictly obeys Supervision Charter:
  - Uses ONLY frozen <= 2026-09-01 bundles (`u60_binance_4h_bundle.npz`, `u16_binance_4h_bundle.npz`).
  - Strictly single-fold fast CPU micro-benchmark (<= 60s total, Fold 2025-07-01, d_model=32, B=8, H=12, iters=12).
  - Partitions `u60` into:
      * `u45_train`: 45 coins (`u16` + 29 non-`u16` coins), strictly EXCLUDING the 15 clean coins in `u44_unseen_B_15`!
      * Eval 1 (`u16`): in-pool 16-coin target universe (`u60 -> u16` transfer & TRX dependence test)
      * Eval 2 (`u16_no_oi_lsr`): OI/LSR missingness stress test on `u16`
      * Eval 3 (`u44_unseen_B_15`): 15 clean non-`u16` coins NEVER PRESENT in `u45_train` (true zero-shot leave-universe-out!)
      * Eval 4 (`u44_unseen_B_no_oi`): 15 NEVER-SEEN coins AND zero OI/LSR simultaneously!
  - Outputs `ROUND_3_REPORT.json`.
"""
from __future__ import annotations

import copy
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
    CryptoMarketBundle,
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


def _truncate_bundle_causal(bundle: CryptoMarketBundle, t_max: int) -> CryptoMarketBundle:
    """Strictly causal prefix truncation [:t_max] for fast training-env construction with zero future data."""
    t_m = min(int(t_max), bundle.X_odd.shape[0])
    b = copy.copy(bundle)
    b.timestamps = bundle.timestamps[:t_m]
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b, attr, getattr(bundle, attr)[:t_m])
    return b


def _build_round3_arms() -> list[tuple[str, CVaRSHACConfigV17]]:
    off_sub = SubUniverseDropoutConfig(enabled=False)
    off_mod = StructuredModalityDropoutConfig(enabled=False)
    off_aug = EquivariantAugConfig(enabled=False)
    off_reg = RegimeSamplerConfig(enabled=False)
    off_w = WeightSpaceRegConfig(spectral_penalty_coef=0.0, ortho_decorr_coef=0.0, l2_init_anchor_coef=0.0)

    # Universe-size-aware sub-universe dropout for N=45 (targets N_active in [14, 28], fixes 0.253 stale-rank!)
    on_sub_u45 = SubUniverseDropoutConfig.for_universe_size(45)
    on_mod = StructuredModalityDropoutConfig(enabled=True, p_crowd_episode_drop=0.25, p_crowd_coin_partial_prob=0.20)
    on_aug_rb = EquivariantAugConfig(enabled=True, antithetic_sign_flip=True, sign_flip_mode='antithetic_noise')
    on_reg = RegimeSamplerConfig(enabled=True)
    on_w_active = WeightSpaceRegConfig(
        ema_decay=0.88, ema_start_frac=0.40, swa_tail_frac=0.35, blend_ema_weight=0.50,
        spectral_penalty_coef=0.0080, spectral_target_odd=1.05, spectral_target_even=1.25,
        spectral_target_router=1.55, ortho_decorr_coef=0.0025, l2_init_anchor_coef=0.0002,
    )

    common = dict(
        d_model=32, d_critic=32, num_envs=8, horizon=12, total_iters=12, critic_epochs=2,
        use_prem42_mkt_vol=False, carry_dropout_p=0.35, beta_neut=0.75, rel_share_cap=0.105,
        use_s36_bagging=True, s36_u44_sample=20,
        compute_val_sharpness=True, sharpness_val_bars=150, sharpness_dirs=3,
    )
    return [
        ('T0_V16_StaticS36_Base', CVaRSHACConfigV17(
            **common, use_v17_generalization=False, u16_equal_treatment=False, use_ema_swa_blend=False,
        )),
        ('T1_V17_SubUnivDrop_U45', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, off_mod, off_aug, off_reg, off_w),
        )),
        ('T2_V17_SubUniv_ModDrop', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, on_mod, off_aug, off_reg, off_w),
        )),
        ('T3_V17_ActiveSpecOrtho', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, on_mod, off_aug, off_reg, on_w_active),
        )),
        ('T4_V17_Full_Opt04_Champ', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, on_mod, on_aug_rb, on_reg, on_w_active),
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
    sp = splits[3]  # Fold 2025-07-01 .. 2026-01-01 (bull + Sep-Dec 2025 bear crash)
    ts = b60.timestamps
    pre_m = ts < pd.Timestamp('2024-01-01')
    oos_m = (ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))

    # Strictly disjoint split of u60:
    #   holdout_15 = 15 clean non-u16 coins (pool_B_15) COMPLETELY EXCLUDED from u45_train!
    #   train_45   = all remaining 45 coins in u60 (includes u16 + 29 non-u16 coins)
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
    unseen_15_idx = clean_idx[1:30:2]  # 15 clean coins NEVER in training pool!
    unseen_set = set(unseen_15_idx)
    train_45_idx = [i for i in range(len(b60.symbols)) if i not in unseen_set]
    assert len(train_45_idx) == 45 and len(unseen_15_idx) == 15
    assert set(train_45_idx).isdisjoint(unseen_set)

    # Build strictly causal prefix-truncated u45 training bundle (only <= sp.train_end + 4!)
    b45_full = build_subuniverse_bundle(_truncate_bundle_causal(b60, sp.train_end + 4), train_45_idx, recompute_cov=False)
    b_unseen_15 = build_subuniverse_bundle(b60, unseen_15_idx, recompute_cov=True)
    b16_no_oi = build_oi_lsr_ablated_bundle(b16)
    b_unseen_no_oi = build_oi_lsr_ablated_bundle(b_unseen_15)

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    u16_in_45 = [i for i, s in enumerate(b45_full.symbols) if s in u16_set]
    # Two cached train envs: V16-style (u16 unclipped) vs V17-style (equal treatment across all 45 coins)
    t_env_v16 = FastV15CryptoEnv(
        b45_full, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False,
        train_clip_ret=0.18, train_clip_fund=0.0050, unclipped_coin_idx=u16_in_45,
    )
    t_env_v17 = FastV15CryptoEnv(
        b45_full, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False,
        train_clip_ret=0.20, train_clip_fund=0.0055, unclipped_coin_idx=[],
        precomputed_v_eff=t_env_v16.v_eff.numpy(),
        precomputed_p_corr=t_env_v16.p_corr.numpy(),
        precomputed_d_odd=t_env_v16.D_odd.numpy(),
        precomputed_d_even=t_env_v16.D_even.numpy(),
        precomputed_mkt_beta=t_env_v16.mkt_beta.numpy(),
        precomputed_m_mkt=t_env_v16.m_mkt.numpy(),
    )

    e16 = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e16_no_oi = FastV15CryptoEnv(b16_no_oi, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e_un15 = FastV15CryptoEnv(b_unseen_15, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e_un15_no_oi = FastV15CryptoEnv(b_unseen_no_oi, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)

    eval_envs = {
        'u16_inpool': (e16, b16),
        'u16_no_oi_lsr': (e16_no_oi, b16_no_oi),
        'u15_never_seen': (e_un15, b_unseen_15),
        'u15_never_seen_no_oi': (e_un15_no_oi, b_unseen_no_oi),
    }

    seeds = (4301, 4302)
    arms = _build_round3_arms()
    results: dict[str, dict] = {}
    t_prep = round(time.perf_counter() - t0, 2)
    print(f'[Round 3 u45->u16 & Never-Seen u15 Transfer] Prep={t_prep}s | Fold={sp.refit} | arms={len(arms)} | seeds={seeds}', flush=True)

    for arm_name, cfg in arms:
        ta = time.perf_counter()
        t_env_use = t_env_v17 if (cfg.use_v17_generalization and cfg.u16_equal_treatment) else t_env_v16
        per_seed = []
        w_u16_seeds = []
        w_u15_seeds = []
        eq_all_ok = True
        for sd in seeds:
            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                b45_full, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu',
                train_env_cached=t_env_use, eval_env_cached=e16,
            )
            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(45, 16, 15))
            eq_all_ok = eq_all_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)
            xe = eval_cross_universe_transfer(actor, eval_envs, sp, cfg)
            w_u16_seeds.append(flog['w_test_oos'])
            # Grab unseen weights via quick deterministic rollout? Already evaluated inside xe; track u16 seed cos
            per_seed.append({
                'seed': sd,
                'equivariance': eq_p,
                'val_metrics': flog['val_metrics'],
                'val_sharpness': flog['val_sharpness'],
                'spectral_stats': flog['spectral_stats'],
                'spectral_pen_end': flog['spectral_pen_end'],
                'cross_universe': xe,
            })

        f0 = w_u16_seeds[0].ravel().astype(np.float64)
        f1 = w_u16_seeds[1].ravel().astype(np.float64)
        seed_cos = float(np.dot(f0, f1) / max(np.linalg.norm(f0) * np.linalg.norm(f1), 1e-12))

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

        u16_m = agg_u['u16_inpool']
        u16n_m = agg_u['u16_no_oi_lsr']
        u15_m = agg_u['u15_never_seen']
        u15n_m = agg_u['u15_never_seen_no_oi']
        oi_drop_u16 = round(u16n_m['sr_1x'] - u16_m['sr_1x'], 4)
        oi_drop_u15 = round(u15n_m['sr_1x'] - u15_m['sr_1x'], 4)
        max_sig1 = round(float(np.mean([ps['spectral_stats']['max_sigma1'] for ps in per_seed])), 4)
        mean_srank = round(float(np.mean([ps['spectral_stats']['mean_stable_rank'] for ps in per_seed])), 4)
        spec_pen_end = round(float(np.mean([ps['spectral_pen_end'] for ps in per_seed])), 6)
        sharp_j = round(float(np.mean([ps['val_sharpness']['by_rho']['rho_0.040']['j_sharpness_mean'] for ps in per_seed])), 4)
        w_drift = round(float(np.mean([ps['val_sharpness']['by_rho']['rho_0.040']['weight_rel_l1_drift_mean'] for ps in per_seed])), 4)
        val_j = round(float(np.mean([ps['val_metrics']['J'] for ps in per_seed])), 4)

        results[arm_name] = {
            'elapsed_sec': round(time.perf_counter() - ta, 2),
            'exact_fp32_zero_all': eq_all_ok,
            'seed_cos_u16': round(seed_cos, 4),
            'val_J_mean': val_j,
            'max_sigma1_mean': max_sig1,
            'mean_stable_rank': mean_srank,
            'spectral_pen_end': spec_pen_end,
            'val_sharpness_j_rho040': sharp_j,
            'val_w_drift_rho040': w_drift,
            'oi_drop_delta_u16_1x': oi_drop_u16,
            'oi_drop_delta_u15_1x': oi_drop_u15,
            'summary_by_universe': agg_u,
            'per_seed': per_seed,
        }
        print(
            f"  {arm_name:24s} ({results[arm_name]['elapsed_sec']:4.1f}s) | "
            f"u16={u16_m['sr_1x']:+.2f}(2x={u16_m['sr_2x']:+.2f},exTRX={u16_m['ex_trx_1x']:+.2f},TRX%g={u16_m['trx_gross_share_pct']:.1f}%) "
            f"| u16_noOI={u16n_m['sr_1x']:+.2f}(d={oi_drop_u16:+.2f}) "
            f"| u15_UNSEEN={u15_m['sr_1x']:+.2f}(2x={u15_m['sr_2x']:+.2f},MDD={u15_m['mdd_pct']:+.1f}%) "
            f"| u15_noOI={u15n_m['sr_1x']:+.2f} "
            f"| sig1={max_sig1:.3f} srank={mean_srank:.2f} pen={spec_pen_end:.5f} sharpJ={sharp_j:+.3f} wD={w_drift:.3f} scos={seed_cos:+.3f}",
            flush=True,
        )

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 3,
        'protocol': {
            'scope': 'single_fold_u45_to_u16_and_never_seen_u15_transfer_micro_ablation',
            'fold': sp.to_dict(),
            'train_universe': 'u45_train (45 coins from u60 strictly excluding 15 clean unseen coins)',
            'unseen_holdout_15_symbols': b_unseen_15.symbols,
            'micro_shac': {'d_model': 32, 'num_envs': 8, 'horizon': 12, 'total_iters': 12, 'critic_epochs': 2},
            'seeds': list(seeds),
            'u16_sha256': b16.data_sha256,
            'u60_sha256': b60.data_sha256,
            'u45_train_sha256': b45_full.data_sha256,
            'u15_never_seen_sha256': b_unseen_15.data_sha256,
        },
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'arms': results,
    }
    out_path = OUT_DIR / 'ROUND_3_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
