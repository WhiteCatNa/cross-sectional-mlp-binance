"""Round 4 Single-Fold Cross-Universe Ablation: Availability-Aware ModalityDrop + V-REx Coin-Group Invariance (Opt-04).

Strictly obeys Supervision Charter:
  - Uses ONLY frozen <= 2026-09-01 bundles (`u60_binance_4h_bundle.npz`, `u16_binance_4h_bundle.npz`).
  - Strictly single-fold fast CPU micro-benchmark (<= 60s total, Fold 2025-07-01, d=32, B=8, H=12, iters=12).
  - Evaluates zero-shot transfer on `u16_inpool`, `u16_no_oi_lsr`, `u15_never_seen` (15 clean non-u16 coins
    strictly excluded from `u45_train`), `u15_never_seen_no_oi`, AND reports Bull/Squeeze (`25JulAug`) vs
    Bear Crash (`25SepDec`) sub-regime 1x Sharpe on both `u16` and `u15_never_seen`!
  - Outputs `ROUND_4_REPORT.json`.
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


def _truncate_bundle_causal(bundle: CryptoMarketBundle, t_max: int) -> CryptoMarketBundle:
    t_m = min(int(t_max), bundle.X_odd.shape[0])
    b = copy.copy(bundle)
    b.timestamps = bundle.timestamps[:t_m]
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b, attr, getattr(bundle, attr)[:t_m])
    return b


def _subregime_sr1x(bundle: CryptoMarketBundle, w_seg: np.ndarray, t_start: int, t_end: int) -> dict[str, float]:
    """Compute exact 1x Sharpe over 25JulAug (bull/alt squeeze) and 25SepDec (bear crash) sub-windows."""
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
    ts_ret = bundle.timestamps[t_ret]

    def _sr(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return round(float(np.mean(arr) / sd * math.sqrt(float(BARS_PER_YEAR))), 4) if sd > 1e-12 else 0.0

    m_ja = (ts_ret >= pd.Timestamp('2025-07-01')) & (ts_ret < pd.Timestamp('2025-09-01'))
    m_bear = (ts_ret >= pd.Timestamp('2025-09-01')) & (ts_ret < pd.Timestamp('2026-01-01'))
    return {'sr_1x_25JulAug': _sr(nr1[m_ja]), 'sr_1x_25SepDec_Bear': _sr(nr1[m_bear])}


def _build_round4_arms() -> list[tuple[str, CVaRSHACConfigV17]]:
    off_mod = StructuredModalityDropoutConfig(enabled=False)
    off_aug = EquivariantAugConfig(enabled=False)
    off_reg = RegimeSamplerConfig(enabled=False)
    off_w = WeightSpaceRegConfig(spectral_penalty_coef=0.0, ortho_decorr_coef=0.0, l2_init_anchor_coef=0.0)
    off_vrex = CrossUniverseVRExConfig(enabled=False)

    on_sub_u45 = SubUniverseDropoutConfig.for_universe_size(45)
    on_mod_aa = StructuredModalityDropoutConfig(
        enabled=True, p_crowd_episode_drop=0.25, p_crowd_coin_partial_prob=0.20,
        partial_coin_drop_frac=0.40, p_crowd_scale_jitter=0.15,
        availability_aware=True, target_avail_floor=0.45, mask_brake_oi=False,
    )
    on_aug_rb = EquivariantAugConfig(enabled=True, antithetic_sign_flip=True, sign_flip_mode='antithetic_noise')
    on_reg = RegimeSamplerConfig(enabled=True)
    on_w_active = WeightSpaceRegConfig(
        ema_decay=0.88, ema_start_frac=0.40, swa_tail_frac=0.35, blend_ema_weight=0.50,
        spectral_penalty_coef=0.0080, spectral_target_odd=1.05, spectral_target_even=1.25,
        spectral_target_router=1.55, ortho_decorr_coef=0.0025, l2_init_anchor_coef=0.0002,
    )
    on_vrex = CrossUniverseVRExConfig(enabled=True, n_groups=4, beta_vrex_coin=0.035, beta_worst_group=0.025)

    common = dict(
        d_model=32, d_critic=32, num_envs=8, horizon=12, total_iters=12, critic_epochs=2,
        use_prem42_mkt_vol=False, carry_dropout_p=0.35, beta_neut=0.75, rel_share_cap=0.105,
        use_s36_bagging=True, s36_u44_sample=20,
        compute_val_sharpness=True, sharpness_val_bars=150, sharpness_dirs=3,
    )
    return [
        ('R0_V16_StaticS36_Base', CVaRSHACConfigV17(
            **common, use_v17_generalization=False, u16_equal_treatment=False, use_ema_swa_blend=False,
        )),
        ('R1_V17_SubUnivDrop', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, off_mod, off_aug, off_reg, off_w, off_vrex),
        )),
        ('R2_V17_SubUniv_AvailMod', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, on_mod_aa, off_aug, off_reg, off_w, off_vrex),
        )),
        ('R3_V17_SubUniv_VRExCoin', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=False,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, off_mod, off_aug, off_reg, off_w, on_vrex),
        )),
        ('R4_V17_Full_Unified_R4', CVaRSHACConfigV17(
            **common, use_v17_generalization=True, u16_equal_treatment=True, use_ema_swa_blend=True,
            gen_cfg=V17GeneralizationConfig(on_sub_u45, on_mod_aa, on_aug_rb, on_reg, on_w_active, on_vrex),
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
    unseen_15_idx = clean_idx[1:30:2]
    unseen_set = set(unseen_15_idx)
    train_45_idx = [i for i in range(len(b60.symbols)) if i not in unseen_set]

    b45_full = build_subuniverse_bundle(_truncate_bundle_causal(b60, sp.train_end + 4), train_45_idx, recompute_cov=False)
    b_unseen_15 = build_subuniverse_bundle(b60, unseen_15_idx, recompute_cov=True)
    b16_no_oi = build_oi_lsr_ablated_bundle(b16)
    b_unseen_no_oi = build_oi_lsr_ablated_bundle(b_unseen_15)

    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, zero_center=True)
    rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    u16_in_45 = [i for i, s in enumerate(b45_full.symbols) if s in u16_set]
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

    seeds = (4301, 4302)  # Exact same seeds as Round 3 for 100% apple-to-apple delta measurement!
    arms = _build_round4_arms()
    results: dict[str, dict] = {}
    t_prep = round(time.perf_counter() - t0, 2)
    print(f'[Round 4 AvailAwareModDrop + V-REx Coin] Prep={t_prep}s | Fold={sp.refit} | arms={len(arms)} | seeds={seeds}', flush=True)

    for arm_name, cfg in arms:
        ta = time.perf_counter()
        t_env_use = t_env_v17 if (cfg.use_v17_generalization and cfg.u16_equal_treatment) else t_env_v16
        per_seed = []
        eq_all_ok = True
        for sd in seeds:
            actor, critic, flog = train_cvar_shac_v17_fold_seed(
                b45_full, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu',
                train_env_cached=t_env_use, eval_env_cached=e16,
            )
            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(45, 16, 15))
            eq_all_ok = eq_all_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)

            xe: dict[str, dict] = {}
            for uname, (env_k, b_k) in eval_envs.items():
                w_oos, info = deterministic_rollout_v15_actor(
                    actor, env_k, t_start=sp.test_start, t_end=sp.test_end, cfg=cfg, record_gates=True
                )
                m = eval_segment_metrics(b_k, w_oos, sp.test_start, sp.test_end)
                m.update(_subregime_sr1x(b_k, w_oos, sp.test_start, sp.test_end))
                m['gate_mean'] = info.get('gate_mean')
                xe[uname] = m

            per_seed.append({
                'seed': sd,
                'equivariance': eq_p,
                'val_metrics': flog['val_metrics'],
                'val_sharpness': flog['val_sharpness'],
                'vrex_pen_end': flog['vrex_pen_end'],
                'cross_universe': xe,
            })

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
                'sr_1x_25JulAug': _agg_mean(u_rows, 'sr_1x_25JulAug'),
                'sr_1x_25SepDec_Bear': _agg_mean(u_rows, 'sr_1x_25SepDec_Bear'),
                'min_seed_sr_1x': round(float(min(r['sr_1x'] for r in u_rows)), 4),
                'max_seed_sr_1x': round(float(max(r['sr_1x'] for r in u_rows)), 4),
                'c0_max_coin': max(r['c0_audit']['max_coin'] for r in u_rows),
                'c0_max_gross': max(r['c0_audit']['max_gross'] for r in u_rows),
                'c0_max_abs_net': max(r['c0_audit']['max_abs_net'] for r in u_rows),
                'c0_dead_max': max(r['c0_audit']['dead_coin_max_abs_w'] for r in u_rows),
            }

        u16_m, u16n_m = agg_u['u16_inpool'], agg_u['u16_no_oi_lsr']
        u15_m, u15n_m = agg_u['u15_never_seen'], agg_u['u15_never_seen_no_oi']
        sharp_j = round(float(np.mean([ps['val_sharpness']['by_rho']['rho_0.040']['j_sharpness_mean'] for ps in per_seed])), 4)
        w_drift = round(float(np.mean([ps['val_sharpness']['by_rho']['rho_0.040']['weight_rel_l1_drift_mean'] for ps in per_seed])), 4)
        vrex_end = round(float(np.mean([ps['vrex_pen_end'] for ps in per_seed])), 5)

        results[arm_name] = {
            'elapsed_sec': round(time.perf_counter() - ta, 2),
            'exact_fp32_zero_all': eq_all_ok,
            'vrex_pen_end': vrex_end,
            'val_sharpness_j_rho040': sharp_j,
            'val_w_drift_rho040': w_drift,
            'summary_by_universe': agg_u,
            'per_seed': per_seed,
        }
        print(
            f"  {arm_name:24s} ({results[arm_name]['elapsed_sec']:4.1f}s) | "
            f"u16={u16_m['sr_1x']:+.2f}[min={u16_m['min_seed_sr_1x']:+.2f}](2x={u16_m['sr_2x']:+.2f},exTRX={u16_m['ex_trx_1x']:+.2f},Bear={u16_m['sr_1x_25SepDec_Bear']:+.2f}) "
            f"| u16_noOI={u16n_m['sr_1x']:+.2f} "
            f"| u15_UNSEEN={u15_m['sr_1x']:+.2f}[min={u15_m['min_seed_sr_1x']:+.2f}](2x={u15_m['sr_2x']:+.2f},Bear={u15_m['sr_1x_25SepDec_Bear']:+.2f},MDD={u15_m['mdd_pct']:+.1f}%) "
            f"| u15_noOI={u15n_m['sr_1x']:+.2f} | vrex={vrex_end:.4f} wD={w_drift:.3f}",
            flush=True,
        )

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 4,
        'protocol': {
            'scope': 'single_fold_u45_to_u16_and_never_seen_u15_vrex_availmod_ablation',
            'fold': sp.to_dict(),
            'seeds': list(seeds),
            'u45_train_sha256': b45_full.data_sha256,
            'u15_never_seen_sha256': b_unseen_15.data_sha256,
            'unseen_holdout_15_symbols': b_unseen_15.symbols,
        },
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'arms': results,
    }
    out_path = OUT_DIR / 'ROUND_4_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
