"""Round 5 Converged Symmetric Cross-Split & 4-Seed Ensemble Verification (Opt-04).

Key methodological upgrade discovered in Round 5 diagnostics:
  - Previous micro-benchmarks (`lr=0.00045, iters=12`) only displaced weights by `1.99%` (`seed_cos ~ -0.04`),
    leaving single-seed metrics dominated by random-init noise.
  - Using converged micro-SHAC (`d_model=24, num_envs=12, horizon=12, total_iters=24, actor_lr=0.0030`)
    achieves `~20%` weight displacement, active spectral growth (`max_sigma1 > 1.75` on baseline), and
    genuine policy convergence (`seed_cos > +0.25`) in <= 55s CPU!
  - Flips the disjoint holdout universe from Round 4 (`pool_B_15`) to `pool_A_15` (`clean_idx[0:30:2]`,
    15 liquid non-`u16` coins strictly excluded from `u45_alt_train`), measuring:
      * Exact convergence (`rel_param_delta`, `max_sigma1`, `mean_stable_rank`, `pairwise_cos`)
      * Exact Train -> Val -> In-Pool (`u16`) -> Never-Seen (`u15A`) Generalization Gap
      * Full 4-seed Equal-Weight & `EB_CondRG_Soft` Val-Gated Ensembles + 42-bar CBB 95% CIs
      * OI/LSR missingness stress (`u16_noOI`, `u15A_noOI`) + `25JulAug` / `25SepDec` Bear sub-regimes.
Outputs `ROUND_5_REPORT.json`.
"""
from __future__ import annotations

import copy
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
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    compute_eb_condrg_fold_weights,
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    build_v15_actor,
    deterministic_rollout_v15_actor,
    probe_v15_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    CrossUniverseVRExConfig,
    EquivariantAugConfig,
    RegimeSamplerConfig,
    V17GeneralizationConfig,
    build_oi_lsr_ablated_bundle,
    build_subuniverse_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_presets_blueprint import (
    build_v17_gen_config,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
    CVaRSHACConfigV17,
    eval_segment_metrics,
    train_cvar_shac_v17_fold_seed,
)

OUT_DIR = Path(__file__).resolve().parent


def _truncate_bundle_causal(bundle: CryptoMarketBundle, t_max: int) -> CryptoMarketBundle:
    t_m = min(int(t_max), bundle.X_odd.shape[0])
    b = copy.copy(bundle)
    b.timestamps = bundle.timestamps[:t_m]
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b, attr, getattr(bundle, attr)[:t_m])
    return b


def _cbb_sr_ci(
    bundle: CryptoMarketBundle,
    w_seg: np.ndarray,
    t_start: int,
    t_end: int,
    *,
    block: int = 42,
    n_boot: int = 1000,
    seed: int = 4500,
) -> dict[str, float]:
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
    n_blocks = int(math.ceil(L / float(block)))
    starts = rng.integers(0, L, size=(int(n_boot), n_blocks))
    offsets = np.arange(block)[None, None, :]
    b_idx = (starts[:, :, None] + offsets).reshape(int(n_boot), -1)[:, :L] % L
    samp = nr1[b_idx]
    sd = np.std(samp, axis=1, ddof=1)
    srs = np.where(sd > 1e-12, np.mean(samp, axis=1) / sd * math.sqrt(float(BARS_PER_YEAR)), 0.0)
    lo, hi = float(np.quantile(srs, 0.025)), float(np.quantile(srs, 0.975))

    ts_ret = bundle.timestamps[t_ret]
    def _sr(arr: np.ndarray) -> float:
        s = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return round(float(np.mean(arr) / s * math.sqrt(float(BARS_PER_YEAR))), 4) if s > 1e-12 else 0.0
    m_ja = (ts_ret >= pd.Timestamp('2025-07-01')) & (ts_ret < pd.Timestamp('2025-09-01'))
    m_bear = (ts_ret >= pd.Timestamp('2025-09-01')) & (ts_ret < pd.Timestamp('2026-01-01'))
    return {
        'cbb95_lo_1x': round(lo, 4),
        'cbb95_hi_1x': round(hi, 4),
        'sr_1x_25JulAug': _sr(nr1[m_ja]),
        'sr_1x_25SepDec_Bear': _sr(nr1[m_bear]),
    }


def _pairwise_cos(w_list: list[np.ndarray]) -> float:
    S = len(w_list)
    if S < 2:
        return 1.0
    flat = np.stack([w.ravel().astype(np.float64) for w in w_list], axis=0)
    u = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    cmat = u @ u.T
    return round(float(cmat[np.triu_indices(S, k=1)].mean()), 4)


def main() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    torch.set_num_threads(4)

    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    sp = splits[3]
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
    unseen_a_idx = clean_idx[0:30:2]  # FLIPPED holdout: top-15 liquid non-u16 coins NEVER SEEN during training!
    unseen_set = set(unseen_a_idx)
    train_45_idx = [i for i in range(len(b60.symbols)) if i not in unseen_set]

    b45_alt = build_subuniverse_bundle(_truncate_bundle_causal(b60, sp.train_end + 4), train_45_idx, recompute_cov=False)
    b_unseen_a = build_subuniverse_bundle(b60, unseen_a_idx, recompute_cov=True)
    b16_no_oi = build_oi_lsr_ablated_bundle(b16)
    b_unseen_a_no_oi = build_oi_lsr_ablated_bundle(b_unseen_a)

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    u16_in_45 = [i for i, s in enumerate(b45_alt.symbols) if s in u16_set]
    t_env_v16 = FastV15CryptoEnv(
        b45_alt, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False,
        train_clip_ret=0.18, train_clip_fund=0.0050, unclipped_coin_idx=u16_in_45,
    )
    t_env_v17 = FastV15CryptoEnv(
        b45_alt, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False,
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
    e_una = FastV15CryptoEnv(b_unseen_a, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    e_una_no_oi = FastV15CryptoEnv(b_unseen_a_no_oi, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
    eval_envs = {
        'u16_inpool': (e16, b16),
        'u16_no_oi_lsr': (e16_no_oi, b16_no_oi),
        'u15_never_seen_A': (e_una, b_unseen_a),
        'u15_never_seen_A_no_oi': (e_una_no_oi, b_unseen_a_no_oi),
    }

    prod_gen = build_v17_gen_config(use_60_transfer=True, hard_mask_crowd=False)
    indep_gen = V17GeneralizationConfig(
        sub_universe=prod_gen.sub_universe,
        modality_drop=prod_gen.modality_drop,
        equivariant_aug=EquivariantAugConfig(enabled=True, antithetic_sign_flip=False, sign_flip_mode='independent'),
        regime_sampler=prod_gen.regime_sampler,
        weight_reg=prod_gen.weight_reg,
        vrex_coin=prod_gen.vrex_coin,
    )
    core_reg_gen = V17GeneralizationConfig(
        sub_universe=prod_gen.sub_universe,
        modality_drop=prod_gen.modality_drop,
        equivariant_aug=EquivariantAugConfig(enabled=False),
        regime_sampler=RegimeSamplerConfig(enabled=True),
        weight_reg=prod_gen.weight_reg,
        vrex_coin=prod_gen.vrex_coin,
    )

    # CONVERGED micro-SHAC regime (rel_param_delta ~20%, active spectral norm, real learned policies!)
    common = dict(
        d_model=24, d_critic=24, num_envs=12, horizon=12, total_iters=22, critic_epochs=2,
        actor_lr=0.0030, critic_lr=0.0054,
        use_prem42_mkt_vol=False, carry_dropout_p=0.35, beta_neut=0.75, rel_share_cap=0.105,
        use_s36_bagging=True, s36_u44_sample=20, compute_val_sharpness=False,
    )
    arms = [
        ('V0_V16_StaticS36_Base', CVaRSHACConfigV17(
            **common, use_v17_generalization=False, u16_equal_treatment=False, use_ema_swa_blend=False,
        )),
        ('V1_V17_CoreReg_FullB', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=True,
            gen_cfg=core_reg_gen,
        )),
        ('V2_V17_Full_AntitheticRB', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=True,
            gen_cfg=prod_gen,
        )),
        ('V3_V17_Full_IndepSign', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=True,
            gen_cfg=indep_gen,
        )),
    ]

    seeds = (4501, 4502, 4503, 4504)
    results: dict[str, dict] = {}
    t_prep = round(time.perf_counter() - t0, 2)
    print(f'[Round 5 CONVERGED Cross-Split (Holdout=pool_A_15) 4-Seed Verification] Prep={t_prep}s | seeds={seeds}', flush=True)

    for arm_name, cfg in arms:
        ta = time.perf_counter()
        t_env_use = t_env_v17 if (cfg.use_v17_generalization and cfg.u16_equal_treatment) else t_env_v16
        w_by_u: dict[str, list[np.ndarray]] = {u: [] for u in eval_envs}
        val_ws: list[np.ndarray] = []
        eq_all_ok = True
        per_seed_sr: dict[str, list[float]] = {u: [] for u in eval_envs}
        rel_deltas, max_sigs, mean_sranks, train_tail_srs = [], [], [], []

        for sd in seeds:
            # Capture exact initial parameter norm for convergence verification
            torch.manual_seed(int(sd))
            a_init = build_v15_actor(cfg, device='cpu')
            p0 = torch.cat([p.detach().ravel() for p in a_init.parameters()])

            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                b45_alt, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu',
                train_env_cached=t_env_use, eval_env_cached=e16,
            )
            p1 = torch.cat([p.detach().ravel() for p in actor.parameters()])
            rel_deltas.append(float((p1 - p0).norm() / p0.norm()))
            max_sigs.append(float(flog['spectral_stats']['max_sigma1']))
            mean_sranks.append(float(flog['spectral_stats']['mean_stable_rank']))

            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(45, 16, 15))
            eq_all_ok = eq_all_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)
            val_ws.append(flog['w_val_oos'])

            # Measure in-sample train tail fit (last 600 bars of train) to compute true Generalization Gap!
            w_tr, _ = deterministic_rollout_v15_actor(actor, e16, t_start=sp.train_end - 600, t_end=sp.train_end, cfg=cfg)
            train_tail_srs.append(eval_segment_metrics(b16, w_tr, sp.train_end - 600, sp.train_end)['sr_1x'])

            for uname, (env_k, b_k) in eval_envs.items():
                w_oos, _ = deterministic_rollout_v15_actor(
                    actor, env_k, t_start=sp.test_start, t_end=sp.test_end, cfg=cfg, record_gates=False
                )
                w_by_u[uname].append(w_oos)
                sm = eval_segment_metrics(b_k, w_oos, sp.test_start, sp.test_end)
                per_seed_sr[uname].append(sm['sr_1x'])

        vm = eval_val_r6_metrics_batch(
            np.stack(val_ws, axis=0), b16, sp.val_start, sp.val_end,
            fee_rate=rcfg.fee_rate, impact_coef=rcfg.impact_coef,
            funding_reward_mult=rcfg.funding_reward_mult, w_cost_extra=rcfg.w_cost_extra,
            target_vol_ann=rcfg.target_vol_ann,
        )
        alphas, vg_diag = compute_eb_condrg_fold_weights(np.stack(val_ws, axis=0), vm, rebalance_bars=ecfg.rebalance_bars)

        ens_eq: dict[str, dict] = {}
        ens_vg: dict[str, dict] = {}
        seed_stats: dict[str, dict] = {}
        for uname, (_, b_k) in eval_envs.items():
            stk = np.stack(w_by_u[uname], axis=0)
            w_eq = np.mean(stk, axis=0).astype(np.float32)
            w_vg = np.tensordot(alphas.astype(np.float32), stk, axes=([0], [0])).astype(np.float32)
            m_eq = eval_segment_metrics(b_k, w_eq, sp.test_start, sp.test_end)
            m_eq.update(_cbb_sr_ci(b_k, w_eq, sp.test_start, sp.test_end, seed=4500))
            m_vg = eval_segment_metrics(b_k, w_vg, sp.test_start, sp.test_end)
            m_vg.update(_cbb_sr_ci(b_k, w_vg, sp.test_start, sp.test_end, seed=4501))
            ens_eq[uname] = m_eq
            ens_vg[uname] = m_vg
            srs = per_seed_sr[uname]
            seed_stats[uname] = {
                'mean_1x': round(float(np.mean(srs)), 4),
                'std_1x': round(float(np.std(srs, ddof=1)), 4),
                'min_1x': round(float(min(srs)), 4),
                'max_1x': round(float(max(srs)), 4),
                'neg_seeds': sum(1 for x in srs if x <= 0.0),
                'pairwise_cos': _pairwise_cos(w_by_u[uname]),
                'per_seed_1x': [round(x, 4) for x in srs],
            }

        results[arm_name] = {
            'elapsed_sec': round(time.perf_counter() - ta, 2),
            'exact_fp32_zero_all': eq_all_ok,
            'convergence': {
                'rel_param_delta_mean': round(float(np.mean(rel_deltas)), 4),
                'max_sigma1_mean': round(float(np.mean(max_sigs)), 4),
                'mean_stable_rank': round(float(np.mean(mean_sranks)), 3),
                'train_tail_1x_mean': round(float(np.mean(train_tail_srs)), 4),
            },
            'val_gate_diag': vg_diag,
            'val_gate_alphas': [round(float(x), 4) for x in alphas.tolist()],
            'seed_stats': seed_stats,
            'ensemble_4s_equal_weight': ens_eq,
            'ensemble_4s_val_gated': ens_vg,
        }
        e16_m = ens_eq['u16_inpool']
        e15_m = ens_eq['u15_never_seen_A']
        e16n_m = ens_eq['u16_no_oi_lsr']
        e15n_m = ens_eq['u15_never_seen_A_no_oi']
        s16, s15 = seed_stats['u16_inpool'], seed_stats['u15_never_seen_A']
        cv = results[arm_name]['convergence']
        print(
            f"  {arm_name:24s} ({results[arm_name]['elapsed_sec']:4.1f}s) | "
            f"dW={cv['rel_param_delta_mean']:.3f} sig1={cv['max_sigma1_mean']:.3f} tr={cv['train_tail_1x_mean']:+.2f} "
            f"| u16_4S={e16_m['sr_1x']:+.2f}(2x={e16_m['sr_2x']:+.2f},exTRX={e16_m['ex_trx_1x']:+.2f},TRX%g={e16_m['trx_gross_share_pct']:.1f}%,cos={s16['pairwise_cos']:+.3f},ss={s16['mean_1x']:+.2f}±{s16['std_1x']:.2f}) "
            f"| u15A_4S={e15_m['sr_1x']:+.2f}(2x={e15_m['sr_2x']:+.2f},Bear={e15_m['sr_1x_25SepDec_Bear']:+.2f},MDD={e15_m['mdd_pct']:+.1f}%,cos={s15['pairwise_cos']:+.3f},ss={s15['mean_1x']:+.2f}±{s15['std_1x']:.2f},neg={s15['neg_seeds']}/4) "
            f"| noOI: u16={e16n_m['sr_1x']:+.2f} u15A={e15n_m['sr_1x']:+.2f}",
            flush=True,
        )

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 5,
        'protocol': {
            'scope': 'converged_symmetric_cross_split_4seed_ensemble_verification_single_fold',
            'fold': sp.to_dict(),
            'micro_shac_converged': {'d_model': 24, 'num_envs': 12, 'horizon': 12, 'total_iters': 22, 'actor_lr': 0.0030},
            'seeds': list(seeds),
            'holdout_flipped_to': 'u44_pool_A_15 (clean_idx[0:30:2])',
            'unseen_A_symbols': b_unseen_a.symbols,
            'u45_alt_sha256': b45_alt.data_sha256,
            'u15_never_seen_A_sha256': b_unseen_a.data_sha256,
        },
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'arms': results,
    }
    out_path = OUT_DIR / 'ROUND_5_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
