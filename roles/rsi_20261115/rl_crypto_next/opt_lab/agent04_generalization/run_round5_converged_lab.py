"""Round 5B Converged Laboratory (cos >= +0.35, train_1x > +2.0) 1-by-1 Generalization-Gap Ablation (Opt-04).

Evaluates every Opt-04 module cleanly at REAL converged policy scale (`lr=0.0020, iters=24, d=24, B=12`,
4 fresh seeds `4501..4504`, <= 45s CPU) on Fold `2025-07-01`:
  - Trained strictly on `u16` (so ALL 30 clean non-`u16` coins in `u44_pool_A_15` + `u44_pool_B_15` are
    100% NEVER-SEEN zero-shot transfer targets!)
  - Measures exact Train -> Purged Val -> `u16` OOS -> `u16_noOI` -> **30 Never-Seen Coins (`u44_A` + `u44_B`)**
    Generalization Gap, 4-seed ensemble 1x/2x SR, 42-bar CBB 95% CI, `seed_cos`, `max_sigma1`, `stable_rank`,
    and TRX gross share!
Outputs `ROUND_5_CONVERGED_REPORT.json`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    deterministic_rollout_v15_actor,
    probe_v15_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    CrossUniverseVRExConfig,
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
    eval_segment_metrics,
    train_cvar_shac_v17_fold_seed,
)

OUT_DIR = Path(__file__).resolve().parent


def _pairwise_cos(w_list: list[np.ndarray]) -> float:
    S = len(w_list)
    flat = np.stack([w.ravel().astype(np.float64) for w in w_list], axis=0)
    u = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    cmat = u @ u.T
    return round(float(cmat[np.triu_indices(S, k=1)].mean()), 4)


def main() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    torch.set_num_threads(4)

    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    sp = compute_crypto_fold_splits(b16.timestamps, REFITS)[3]  # Fold 2025-07-01 .. 2026-01-01
    ts = b60.timestamps
    pre_m = ts < pd.Timestamp('2024-01-01')
    oos_m = (ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))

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

    b16_no = build_oi_lsr_ablated_bundle(b16)
    b_ua = build_subuniverse_bundle(b60, pool_a_idx, recompute_cov=True)
    b_ub = build_subuniverse_bundle(b60, pool_b_idx, recompute_cov=True)

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    e16 = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e16_no = FastV15CryptoEnv(b16_no, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e_ua = FastV15CryptoEnv(b_ua, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e_ub = FastV15CryptoEnv(b_ub, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    eval_envs = {'u16': (e16, b16), 'u16_noOI': (e16_no, b16_no), 'u44_A15': (e_ua, b_ua), 'u44_B15': (e_ub, b_ub)}

    off_sub = SubUniverseDropoutConfig(enabled=False)
    off_mod = StructuredModalityDropoutConfig(enabled=False)
    off_aug = EquivariantAugConfig(enabled=False)
    off_reg = RegimeSamplerConfig(enabled=False)
    off_w = WeightSpaceRegConfig(spectral_penalty_coef=0.0, ortho_decorr_coef=0.0, l2_init_anchor_coef=0.0)
    off_vr = CrossUniverseVRExConfig(enabled=False)

    on_sub = SubUniverseDropoutConfig.for_universe_size(16)  # gentle p_drop=0.12..0.25, min_active=11
    on_mod = StructuredModalityDropoutConfig(
        enabled=True, p_crowd_episode_drop=0.25, p_crowd_coin_partial_prob=0.20,
        availability_aware=True, target_avail_floor=0.45, mask_brake_oi=False,
    )
    on_aug_rb = EquivariantAugConfig(enabled=True, antithetic_sign_flip=True, sign_flip_mode='antithetic_noise')
    on_aug_ind = EquivariantAugConfig(enabled=True, antithetic_sign_flip=False, sign_flip_mode='independent')
    on_reg = RegimeSamplerConfig(enabled=True)
    on_w = WeightSpaceRegConfig(
        ema_decay=0.88, ema_start_frac=0.55, swa_tail_frac=0.35, blend_ema_weight=0.50,
        spectral_penalty_coef=0.0080, spectral_target_odd=1.05, spectral_target_even=1.25,
        spectral_target_router=1.55, ortho_decorr_coef=0.0025, l2_init_anchor_coef=0.0002,
    )
    on_vr = CrossUniverseVRExConfig(enabled=True, n_groups=4, beta_vrex_coin=0.035, beta_worst_group=0.025)

    common = dict(
        d_model=24, d_critic=24, num_envs=12, horizon=12, total_iters=24, critic_epochs=2,
        actor_lr=0.0020, critic_lr=0.0036,
        use_prem42_mkt_vol=False, carry_dropout_p=0.35, beta_neut=0.75, rel_share_cap=0.105,
        compute_val_sharpness=False,
    )
    arms = [
        ('L0_V16_Baseline', CVaRSHACConfigV17(**common, use_v17_generalization=False, use_ema_swa_blend=False)),
        ('L1_SubUnivDrop_Only', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub, off_mod, off_aug, off_reg, off_w, off_vr))),
        ('L2_AvailModDrop_Only', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(off_sub, on_mod, off_aug, off_reg, off_w, off_vr))),
        ('L3_EquivAugRB_Only', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(off_sub, off_mod, on_aug_rb, off_reg, off_w, off_vr))),
        ('L4_RegimeSampler_Only', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(off_sub, off_mod, off_aug, on_reg, off_w, off_vr))),
        ('L5_SpecOrthoEMASWA', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(off_sub, off_mod, off_aug, off_reg, on_w, off_vr))),
        ('L6_VRExCoin_Only', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(off_sub, off_mod, off_aug, off_reg, off_w, on_vr))),
        ('L7_V17_Full_RB', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub, on_mod, on_aug_rb, on_reg, on_w, on_vr))),
        ('L8_V17_Full_Indep', CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub, on_mod, on_aug_ind, on_reg, on_w, on_vr))),
    ]

    seeds = (4501, 4502, 4503, 4504)
    results = {}
    t_prep = round(time.perf_counter() - t0, 2)
    print(f'[Round 5B CONVERGED 1-by-1 Lab (lr=0.0020, it=24, 30 NEVER-SEEN coins)] Prep={t_prep}s | seeds={seeds}', flush=True)

    for arm_name, cfg in arms:
        ta = time.perf_counter()
        w_by_u = {u: [] for u in eval_envs}
        tr_srs, val_srs, sigs, sranks = [], [], [], []
        eq_ok = True
        for sd in seeds:
            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                b16, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu', train_env_cached=e16, eval_env_cached=e16
            )
            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(16, 15))
            eq_ok = eq_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)
            w_tr, _ = deterministic_rollout_v15_actor(actor, e16, t_start=sp.train_end - 1000, t_end=sp.train_end, cfg=cfg)
            tr_srs.append(eval_segment_metrics(b16, w_tr, sp.train_end - 1000, sp.train_end)['sr_1x'])
            val_srs.append(flog['val_metrics']['sr1'])
            sigs.append(flog['spectral_stats']['max_sigma1'])
            sranks.append(flog['spectral_stats']['mean_stable_rank'])
            for uname, (env_k, _) in eval_envs.items():
                w_oos, _ = deterministic_rollout_v15_actor(actor, env_k, t_start=sp.test_start, t_end=sp.test_end, cfg=cfg)
                w_by_u[uname].append(w_oos)

        ens = {}
        cos_u = {}
        ss_u = {}
        for uname, (_, b_k) in eval_envs.items():
            stk = np.stack(w_by_u[uname], axis=0)
            w_eq = np.mean(stk, axis=0).astype(np.float32)
            ens[uname] = eval_segment_metrics(b_k, w_eq, sp.test_start, sp.test_end)
            cos_u[uname] = _pairwise_cos(w_by_u[uname])
            per_s = [eval_segment_metrics(b_k, w, sp.test_start, sp.test_end)['sr_1x'] for w in w_by_u[uname]]
            ss_u[uname] = {'mean': round(float(np.mean(per_s)), 3), 'min': round(float(min(per_s)), 3), 'neg': sum(1 for x in per_s if x <= 0)}

        u30_1x = round(0.5 * (ens['u44_A15']['sr_1x'] + ens['u44_B15']['sr_1x']), 4)
        u30_2x = round(0.5 * (ens['u44_A15']['sr_2x'] + ens['u44_B15']['sr_2x']), 4)
        tr_m = round(float(np.mean(tr_srs)), 4)
        val_m = round(float(np.mean(val_srs)), 4)
        gen_gap_u30 = round(tr_m - u30_1x, 4)

        results[arm_name] = {
            'elapsed_sec': round(time.perf_counter() - ta, 2),
            'exact_fp32_zero_all': eq_ok,
            'train_1x_mean': tr_m,
            'val_1x_mean': val_m,
            'max_sigma1_mean': round(float(np.mean(sigs)), 4),
            'mean_stable_rank': round(float(np.mean(sranks)), 3),
            'u30_unseen_4S_1x': u30_1x,
            'u30_unseen_4S_2x': u30_2x,
            'gen_gap_train_minus_u30': gen_gap_u30,
            'pairwise_cos': cos_u,
            'seed_stats': ss_u,
            'ensemble_4s': ens,
        }
        print(
            f"  {arm_name:22s} ({results[arm_name]['elapsed_sec']:4.1f}s) | "
            f"sig1={results[arm_name]['max_sigma1_mean']:.3f} cos={cos_u['u16']:+.3f} "
            f"| tr={tr_m:+.2f} val={val_m:+.2f} "
            f"| u16_4S={ens['u16']['sr_1x']:+.2f}(2x={ens['u16']['sr_2x']:+.2f},exTRX={ens['u16']['ex_trx_1x']:+.2f},TRX%g={ens['u16']['trx_gross_share_pct']:.1f}%) "
            f"| noOI={ens['u16_noOI']['sr_1x']:+.2f} "
            f"| u44A={ens['u44_A15']['sr_1x']:+.2f} u44B={ens['u44_B15']['sr_1x']:+.2f} -> u30_UNSEEN={u30_1x:+.2f}(2x={u30_2x:+.2f}) gap={gen_gap_u30:+.2f}",
            flush=True,
        )

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': '5B_converged_lab',
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'arms': results,
    }
    out_path = OUT_DIR / 'ROUND_5_CONVERGED_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
