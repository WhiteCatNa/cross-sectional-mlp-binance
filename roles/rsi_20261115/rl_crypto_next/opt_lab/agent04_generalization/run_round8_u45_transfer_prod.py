"""Round 8 Flagship Cross-Universe Transfer Benchmark: u45 -> u16 & 15 NEVER-SEEN Coins (Opt-04).

Tests the #1 V17 production flagship transfer regime (`V17_Fam1` / `V17_Fam4` style) at EXACT
V16 production hyperparameters (`actor_lr=0.00045, critic_lr=0.00080, even_lr_mult=2.5,
subhead_lr_mult=4.0, H=24, d=32, B=12, iters=24, use_prem42_mkt_vol=True`, 4 V16 seeds
`10101..10404`) on single Fold `2025-07-01` (1104 bars = `25JulAug` chop + `25SepDec` Bear).

Train universe (`u45`, 45 coins): `b60` MINUS `pool_A_15` (15 cleanest non-`u16` coins strictly
held out -> ZERO training exposure!).
Evaluates 4-seed Equal-Weight Ensembles across ALL FOUR domain-shift axes:
  1. `u16`             (target 16-coin transfer universe)
  2. `u16_noOI`        (target 16 coins, 100% OI/LSR ablated)
  3. `u15_UNSEEN`      (15 NEVER-SEEN coins held out of `u45`)
  4. `u15_UNSEEN_noOI` (DOUBLE shift: 15 NEVER-SEEN coins + 100% OI/LSR ablated!)

Compares:
  - `T0_V16_StaticS36`: Exact V16 static S36 bagging (locks in u16, unclipped u16, stale ranks)
  - `T1_SubUnivDrop_Only`: Dynamic `SubUniverseCoinDropout(14..26)` + `u16_equal_treatment=True`
  - `T2_SubUniv_FixedCoreTriad`: Production `V17_Fam1` default (`SubUnivDrop` + post-fix `AvailModDrop` + `VRExCoin` + `RelSpec+EMA/SWA`)
  - `T3_SubUniv_ModDrop_RelSpec`: Same as `T2` without `VRExCoin` (cleanly isolates V-REx on transfer!)

Outputs `ROUND_8_REPORT.json`.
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


def _cbb_and_regimes(bundle: CryptoMarketBundle, w_seg: np.ndarray, t_start: int, t_end: int, seed: int = 4800) -> dict[str, float]:
    idx_all = np.arange(int(t_start), int(t_end))
    valid = (idx_all + 1) < bundle.ret1.shape[0]
    idx = idx_all[valid]
    t_ret = idx + 1
    we = np.asarray(w_seg[valid], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r = np.asarray(bundle.ret1[t_ret], dtype=np.float64)
    f = np.asarray(bundle.funding[t_ret], dtype=np.float64)
    sig = np.asarray(bundle.vol_ref[idx], dtype=np.float64)
    nr1 = np.sum(we * r - we * f, axis=1) - (0.0004 * np.sum(dw, axis=1) + 0.025 * np.sum(sig * (dw ** 1.5), axis=1))
    L = len(nr1)
    rng = np.random.default_rng(int(seed))
    n_blocks = int(math.ceil(L / 42.0))
    starts = rng.integers(0, L, size=(1000, n_blocks))
    b_idx = (starts[:, :, None] + np.arange(42)[None, None, :]).reshape(1000, -1)[:, :L] % L
    samp = nr1[b_idx]
    sd = np.std(samp, axis=1, ddof=1)
    srs = np.where(sd > 1e-12, np.mean(samp, axis=1) / sd * math.sqrt(float(BARS_PER_YEAR)), 0.0)
    ts_ret = bundle.timestamps[t_ret]

    def _sr(arr: np.ndarray) -> float:
        s = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return round(float(np.mean(arr) / s * math.sqrt(float(BARS_PER_YEAR))), 4) if s > 1e-12 else 0.0

    m_ja = (ts_ret >= pd.Timestamp('2025-07-01')) & (ts_ret < pd.Timestamp('2025-09-01'))
    m_bear = (ts_ret >= pd.Timestamp('2025-09-01')) & (ts_ret < pd.Timestamp('2026-01-01'))
    return {
        'cbb95_lo_1x': round(float(np.quantile(srs, 0.025)), 4),
        'cbb95_hi_1x': round(float(np.quantile(srs, 0.975)), 4),
        'sr_1x_25JulAug': _sr(nr1[m_ja]),
        'sr_1x_25SepDec_Bear': _sr(nr1[m_bear]),
    }


def main() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    torch.set_num_threads(4)

    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    sp = compute_crypto_fold_splits(b16.timestamps, REFITS)[3]  # Fold 2025-07-01 (1104 bars)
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
    unseen_15_idx = clean_idx[0:30:2]  # 15 cleanest alternating non-u16 coins -> HELD OUT!
    unseen_set = set(unseen_15_idx)
    train_45_idx = [i for i in range(len(b60.symbols)) if i not in unseen_set]
    assert len(train_45_idx) == 45 and len(unseen_15_idx) == 15

    b45 = build_subuniverse_bundle(b60, train_45_idx, recompute_cov=True)
    b16_no = build_oi_lsr_ablated_bundle(b16)
    b_u15 = build_subuniverse_bundle(b60, unseen_15_idx, recompute_cov=True)
    b_u15_no = build_oi_lsr_ablated_bundle(b_u15)
    assert set(b45.symbols).isdisjoint(set(b_u15.symbols)), 'u15_UNSEEN must be 100% disjoint from u45!'

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    u16_in_45 = [i for i, s in enumerate(b45.symbols) if s in u16_set]
    e45_v16 = FastV15CryptoEnv(b45, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=True,
                               train_clip_ret=0.20, train_clip_fund=0.0055, unclipped_coin_idx=u16_in_45)
    e45_eq = FastV15CryptoEnv(b45, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=True,
                              train_clip_ret=0.20, train_clip_fund=0.0055, unclipped_coin_idx=[])

    e16 = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=True)
    e16_no = FastV15CryptoEnv(b16_no, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=True)
    e_u15 = FastV15CryptoEnv(b_u15, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=True)
    e_u15_no = FastV15CryptoEnv(b_u15_no, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=True)
    eval_envs = {
        'u16': (e16, b16),
        'u16_noOI': (e16_no, b16_no),
        'u15_UNSEEN': (e_u15, b_u15),
        'u15_UNSEEN_noOI': (e_u15_no, b_u15_no),
    }

    off_mod = StructuredModalityDropoutConfig(enabled=False)
    off_aug = EquivariantAugConfig(enabled=False)
    off_reg = RegimeSamplerConfig(enabled=False)
    off_w = WeightSpaceRegConfig(spectral_penalty_coef=0.0, ortho_decorr_coef=0.0, l2_init_anchor_coef=0.0)
    off_vr = CrossUniverseVRExConfig(enabled=False)

    sub_45 = SubUniverseDropoutConfig(enabled=True, p_drop_lo=0.35, p_drop_hi=0.65, min_active_coins=14, max_active_coins=26)
    mod_fix = StructuredModalityDropoutConfig(
        enabled=True, p_crowd_episode_drop=0.15, p_crowd_coin_partial_prob=0.10,
        partial_coin_drop_frac=0.35, p_crowd_scale_jitter=0.10,
        crowd_jitter_lo=0.75, crowd_jitter_hi=1.25,
        availability_aware=True, target_avail_floor=0.50, mask_brake_oi=False,
    )
    vr_fix = CrossUniverseVRExConfig(enabled=True, n_groups=4, beta_vrex_coin=0.015, beta_worst_group=0.010)
    w_fix = WeightSpaceRegConfig(
        ema_decay=0.80, ema_start_frac=0.65, swa_tail_frac=0.35, blend_ema_weight=0.50,
        spectral_penalty_coef=0.0050, spectral_relative_to_init=True, spectral_init_margin=1.08,
        ortho_decorr_coef=0.0010, l2_init_anchor_coef=0.0001,
    )

    common = dict(
        d_model=32, d_critic=32, num_envs=12, horizon=24, total_iters=24, critic_epochs=2,
        actor_lr=0.00045, critic_lr=0.00080, even_lr_mult=2.5, subhead_lr_mult=4.0,
        use_prem42_mkt_vol=True, carry_dropout_p=0.35, beta_neut=0.75, rel_share_cap=0.105,
        compute_val_sharpness=False,
    )
    arms = [
        ('T0_V16_StaticS36', e45_v16, CVaRSHACConfigV17(**common, use_v17_generalization=False, use_ema_swa_blend=False, u16_equal_treatment=False)),
        ('T1_SubUnivDrop_Only', e45_eq, CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=False, u16_equal_treatment=True,
            gen_cfg=V17GeneralizationConfig(sub_45, off_mod, off_aug, off_reg, off_w, off_vr))),
        ('T2_SubUniv_FixedCoreTriad', e45_eq, CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=True, u16_equal_treatment=True,
            gen_cfg=V17GeneralizationConfig(sub_45, mod_fix, off_aug, off_reg, w_fix, vr_fix))),
        ('T3_SubUniv_Mod_RelSpec', e45_eq, CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=True, u16_equal_treatment=True,
            gen_cfg=V17GeneralizationConfig(sub_45, mod_fix, off_aug, off_reg, w_fix, off_vr))),
    ]

    seeds = (10101, 10202, 10303, 10404)
    results = {}
    t_prep = round(time.perf_counter() - t0, 2)
    print(f'[Round 8 Flagship u45->u16 & 15-UNSEEN Transfer (Prod LR=4.5e-4, H=24, Fold 2025-07-01, 4 V16 Seeds)] Prep={t_prep}s', flush=True)

    for arm_name, tr_env, cfg in arms:
        ta = time.perf_counter()
        w_by_u = {u: [] for u in eval_envs}
        val_srs, sigs, sranks = [], [], []
        eq_ok = True
        for sd in seeds:
            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                b45, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu', train_env_cached=tr_env, eval_env_cached=e16
            )
            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(45, 16, 15))
            eq_ok = eq_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)
            val_srs.append(flog['val_metrics']['sr1'])
            sigs.append(flog['spectral_stats']['max_sigma1'])
            sranks.append(flog['spectral_stats']['mean_stable_rank'])
            for uname, (env_k, _) in eval_envs.items():
                w_oos, _ = deterministic_rollout_v15_actor(actor, env_k, t_start=sp.test_start, t_end=sp.test_end, cfg=cfg)
                w_by_u[uname].append(w_oos)

        ens, cos_u, ss_u = {}, {}, {}
        for uname, (_, b_k) in eval_envs.items():
            stk = np.stack(w_by_u[uname], axis=0)
            w_eq = np.mean(stk, axis=0).astype(np.float32)
            m = eval_segment_metrics(b_k, w_eq, sp.test_start, sp.test_end)
            m.update(_cbb_and_regimes(b_k, w_eq, sp.test_start, sp.test_end, seed=4800))
            ens[uname] = m
            cos_u[uname] = _pairwise_cos(w_by_u[uname])
            per_s = [eval_segment_metrics(b_k, w, sp.test_start, sp.test_end)['sr_1x'] for w in w_by_u[uname]]
            ss_u[uname] = {'mean': round(float(np.mean(per_s)), 3), 'min': round(float(min(per_s)), 3), 'neg': sum(1 for x in per_s if x <= 0)}

        avg4_1x = round(float(np.mean([ens[u]['sr_1x'] for u in eval_envs])), 4)
        avg4_2x = round(float(np.mean([ens[u]['sr_2x'] for u in eval_envs])), 4)
        val_m = round(float(np.mean(val_srs)), 4)

        results[arm_name] = {
            'elapsed_sec': round(time.perf_counter() - ta, 2),
            'exact_fp32_zero_all': eq_ok,
            'val_1x_mean': val_m,
            'max_sigma1_mean': round(float(np.mean(sigs)), 4),
            'mean_stable_rank': round(float(np.mean(sranks)), 3),
            'avg4_domain_1x': avg4_1x,
            'avg4_domain_2x': avg4_2x,
            'pairwise_cos': cos_u,
            'seed_stats': ss_u,
            'ensemble_4s': ens,
        }
        e16_m = ens['u16']
        u15_m = ens['u15_UNSEEN']
        print(
            f"  {arm_name:26s} ({results[arm_name]['elapsed_sec']:4.1f}s) | "
            f"cos={cos_u['u16']:+.3f} val={val_m:+.2f} "
            f"| u16={e16_m['sr_1x']:+.2f}(2x={e16_m['sr_2x']:+.2f},exTRX={e16_m['ex_trx_1x']:+.2f},TRX%g={e16_m['trx_gross_share_pct']:.1f}%,MDD={e16_m['mdd_pct']:+.1f}%,Bear={e16_m['sr_1x_25SepDec_Bear']:+.2f}) "
            f"| noOI={ens['u16_noOI']['sr_1x']:+.2f} "
            f"| u15_UNSEEN={u15_m['sr_1x']:+.2f}(2x={u15_m['sr_2x']:+.2f},Bear={u15_m['sr_1x_25SepDec_Bear']:+.2f}) "
            f"| u15_noOI={ens['u15_UNSEEN_noOI']['sr_1x']:+.2f} | AVG4={avg4_1x:+.2f}(2x={avg4_2x:+.2f})",
            flush=True,
        )

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 8,
        'fold': sp.refit,
        'test_bars': int(sp.test_end - sp.test_start),
        'unseen_15_symbols': list(b_u15.symbols),
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'arms': results,
    }
    out_path = OUT_DIR / 'ROUND_8_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
