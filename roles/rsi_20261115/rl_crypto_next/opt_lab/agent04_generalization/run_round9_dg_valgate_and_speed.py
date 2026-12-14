"""Round 9 Benchmark: Zero-Retrain DG-ValGate on 48 Real V16 GPU Checkpoints + Batched Rank Speedup + 26JulAug Squeeze Stress (Opt-04).

Three strictly legal (`<= 2026-09-01`), zero-leakage benchmarks in one fast script:
  1. **Zero-Retrain Causal DG-ValGate vs EB_CondRG vs EQ on ALL 4 Real V16 Families**
     (`V16_Fam1..Fam4`, 12 real GPU seeds each = 48 models, strictly causal walk-forward across
     `splits[1..5]` = `2024H2..26JulAug`, 4752 bars, using strictly preceding double-purged
     window `[splits[fi-1].test_start, splits[fi-1].test_end - 42)` — ZERO test leakage!).
  2. **Batched Exact Rank Speedup (`sym_odd_rank_batched` vs 22-channel sequential `sym_odd_rank_torch`)**
     at live V17 `u60` (`B=16, N=60, C=22`) and `u16` (`B=16, N=16, C=22`) shapes (`0.00e+00` FP32 parity).
  3. **Production-LR (`4.5e-4, H=24`) `u45 -> u16 & 15 NEVER-SEEN Coins` on `Fold 2026-07-01` (`26JulAug` Squeeze Stress!)**:
     Direct head-to-head of `T0_V16_StaticS36` vs `T2_SubUniv_FixedCoreTriad` (live V17 config) on
     the hardest squeeze regime in the `<= 2026-09-01` history across all 4 domain axes!

Outputs `ROUND_9_REPORT.json`.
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
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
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
    sym_odd_rank_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_r9_post_train_dg import (
    CausalDGSeedGateConfig,
    compute_causal_dg_seed_weights,
    sym_odd_rank_batched,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_trainer_hook import (
    CVaRSHACConfigV17,
    eval_segment_metrics,
    train_cvar_shac_v17_fold_seed,
)

OUT_DIR = Path(__file__).resolve().parent


def _cbb_and_subs(bundle: CryptoMarketBundle, w_seg: np.ndarray, t_start: int, t_end: int, seed: int = 4900) -> dict[str, float]:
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

    m_ja26 = (ts_ret >= pd.Timestamp('2026-07-01')) & (ts_ret < pd.Timestamp('2026-09-01'))
    m_bear = (ts_ret >= pd.Timestamp('2025-09-01')) & (ts_ret < pd.Timestamp('2026-01-01'))
    return {
        'cbb95_lo_1x': round(float(np.quantile(srs, 0.025)), 4),
        'cbb95_hi_1x': round(float(np.quantile(srs, 0.975)), 4),
        'sr_1x_25SepDec_Bear': _sr(nr1[m_bear]),
        'sr_1x_26JulAug': _sr(nr1[m_ja26]),
    }


def benchmark_dg_valgate_on_v16_ckpts(b16: CryptoMarketBundle, splits) -> dict:
    """Strictly causal walk-forward seed gating audit across all 4 real 12-seed V16 families (`splits[1..5]`)."""
    v16_dir = NEXT_CKPT_ROOT / 'v16'
    fams = [
        ('V16_Fam1', 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 6, 0.85, 1.00),
        ('V16_Fam2', 'V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz', 6, 0.50, 1.20),
        ('V16_Fam3', 'V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_oos.npz', 9, 0.40, 1.05),
        ('V16_Fam4', 'V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h_oos.npz', 6, 0.80, 1.25),
    ]
    t_eval_start = splits[1].test_start
    t_eval_end = splits[-1].test_end
    methods = ('EQ_12S', 'EB_CondRG_Raw', 'EB_CondRG_Shrink50', 'DG_ValGate_Raw', 'DG_ValGate_Shrink50')
    out_fams = {}
    mega_w = {m: [] for m in methods}

    print(f'[Part 1] Real 48-Seed V16 Causal Walk-Forward Seed Gating ({t_eval_end - t_eval_start} bars, 2024H2..26JulAug)', flush=True)
    for short_name, fname, reb, frm, wce in fams:
        p = v16_dir / fname
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            sw = np.asarray(z['seed_weights'], dtype=np.float32)  # [12, T, 16]
        S, T, N = sw.shape
        w_m = {m: np.zeros((T, N), dtype=np.float32) for m in methods}
        neff_eb, neff_dg = [], []

        for fi in range(1, len(splits)):
            sp_prev = splits[fi - 1]
            sp_cur = splits[fi]
            # Strictly causal double-purged prior-fold window: 42-bar purge before sp_cur.test_start!
            v0 = int(sp_prev.test_start)
            v1 = int(sp_prev.test_end) - 42
            wv = sw[:, v0:v1 - 1, :]
            vm = eval_val_r6_metrics_batch(
                wv, b16, v0, v1, funding_reward_mult=frm, w_cost_extra=wce,
            )
            a_eq = np.full(S, 1.0 / float(S), dtype=np.float64)
            a_eb, d_eb = compute_eb_condrg_fold_weights(wv, vm, rebalance_bars=reb)
            a_dg, d_dg = compute_causal_dg_seed_weights(
                wv, vm, b16, v0, v1,
                cfg=CausalDGSeedGateConfig(rebalance_bars=reb),
                funding_reward_mult=frm,
            )
            neff_eb.append(d_eb['n_eff'])
            neff_dg.append(d_dg['n_eff'])

            alphas = {
                'EQ_12S': a_eq,
                'EB_CondRG_Raw': a_eb,
                'EB_CondRG_Shrink50': 0.5 * a_eq + 0.5 * a_eb,
                'DG_ValGate_Raw': a_dg,
                'DG_ValGate_Shrink50': 0.5 * a_eq + 0.5 * a_dg,
            }
            seg = sw[:, sp_cur.test_start:sp_cur.test_end, :]
            for m_name, al in alphas.items():
                w_m[m_name][sp_cur.test_start:sp_cur.test_end] = np.tensordot(al.astype(np.float32), seg, axes=([0], [0]))

        fam_res = {'mean_neff_eb': round(float(np.mean(neff_eb)), 2), 'mean_neff_dg': round(float(np.mean(neff_dg)), 2)}
        for m_name in methods:
            w_seg = w_m[m_name][t_eval_start:t_eval_end]
            mega_w[m_name].append(w_seg)
            em = eval_segment_metrics(b16, w_seg, t_eval_start, t_eval_end)
            em.update(_cbb_and_subs(b16, w_seg, t_eval_start, t_eval_end, seed=4900))
            fam_res[m_name] = em
        out_fams[short_name] = fam_res
        print(
            f"  {short_name}: EQ={fam_res['EQ_12S']['sr_1x']:+.3f}(26JA={fam_res['EQ_12S']['sr_1x_26JulAug']:+.2f},exTRX={fam_res['EQ_12S']['ex_trx_1x']:+.2f}) | "
            f"EB_Raw={fam_res['EB_CondRG_Raw']['sr_1x']:+.3f}(26JA={fam_res['EB_CondRG_Raw']['sr_1x_26JulAug']:+.2f},nEff={fam_res['mean_neff_eb']:.1f}) | "
            f"DG_Raw={fam_res['DG_ValGate_Raw']['sr_1x']:+.3f}(26JA={fam_res['DG_ValGate_Raw']['sr_1x_26JulAug']:+.2f},exTRX={fam_res['DG_ValGate_Raw']['ex_trx_1x']:+.2f},nEff={fam_res['mean_neff_dg']:.1f}) | "
            f"EB_S50={fam_res['EB_CondRG_Shrink50']['sr_1x']:+.3f} vs DG_S50={fam_res['DG_ValGate_Shrink50']['sr_1x']:+.3f}",
            flush=True,
        )

    # 4-family 48-seed equal-weight mega-ensemble comparison
    mega_res = {}
    for m_name in methods:
        w_mega = np.mean(np.stack(mega_w[m_name], axis=0), axis=0).astype(np.float32)
        em = eval_segment_metrics(b16, w_mega, t_eval_start, t_eval_end)
        em.update(_cbb_and_subs(b16, w_mega, t_eval_start, t_eval_end, seed=4901))
        mega_res[m_name] = em
    print(
        f"  MEGA_48S: EQ={mega_res['EQ_12S']['sr_1x']:+.3f}(2x={mega_res['EQ_12S']['sr_2x']:+.3f},exTRX={mega_res['EQ_12S']['ex_trx_1x']:+.3f},MDD={mega_res['EQ_12S']['mdd_pct']:+.2f}%,26JA={mega_res['EQ_12S']['sr_1x_26JulAug']:+.2f}) | "
        f"EB_Raw={mega_res['EB_CondRG_Raw']['sr_1x']:+.3f}(2x={mega_res['EB_CondRG_Raw']['sr_2x']:+.3f},MDD={mega_res['EB_CondRG_Raw']['mdd_pct']:+.2f}%,26JA={mega_res['EB_CondRG_Raw']['sr_1x_26JulAug']:+.2f}) | "
        f"DG_Raw={mega_res['DG_ValGate_Raw']['sr_1x']:+.3f}(2x={mega_res['DG_ValGate_Raw']['sr_2x']:+.3f},exTRX={mega_res['DG_ValGate_Raw']['ex_trx_1x']:+.3f},MDD={mega_res['DG_ValGate_Raw']['mdd_pct']:+.2f}%,26JA={mega_res['DG_ValGate_Raw']['sr_1x_26JulAug']:+.2f}) | "
        f"DG_S50={mega_res['DG_ValGate_Shrink50']['sr_1x']:+.3f}(2x={mega_res['DG_ValGate_Shrink50']['sr_2x']:+.3f},MDD={mega_res['DG_ValGate_Shrink50']['mdd_pct']:+.2f}%)",
        flush=True,
    )
    return {'by_family': out_fams, 'mega_48s': mega_res}


def benchmark_batched_rank_speed() -> dict:
    """Measure exact wall-clock speedup and 0.00e+00 FP32 parity of `sym_odd_rank_batched`."""
    enforce_exact_fp32_cuda_v14()
    g = torch.Generator().manual_seed(4909)
    res = {}
    print('[Part 2] Batched Exact Rank Speedup (`sym_odd_rank_batched` vs 22-ch sequential loop)', flush=True)
    for label, B, N, C, reps in [('u60_B16_C22', 16, 60, 22, 40), ('u16_B16_C22', 16, 16, 22, 120)]:
        x = torch.randn((B, N, C), generator=g)
        al = (torch.rand((B, N), generator=g) > 0.35).to(torch.float32)
        al[:, :6] = 1.0
        # Warmup + parity check
        rb = sym_odd_rank_batched(x, al, scale_mode='core_env')
        ref = torch.stack([sym_odd_rank_torch(x[:, :, c], al, scale_mode='core_env') for c in range(C)], dim=-1)
        max_err = float((rb - ref).abs().max().item())

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = torch.stack([sym_odd_rank_torch(x[:, :, c], al, scale_mode='core_env') for c in range(C)], dim=-1)
        t_seq = (time.perf_counter() - t0) / reps * 1000.0

        t1 = time.perf_counter()
        for _ in range(reps):
            _ = sym_odd_rank_batched(x, al, scale_mode='core_env')
        t_bat = (time.perf_counter() - t1) / reps * 1000.0

        sp = t_seq / max(t_bat, 1e-6)
        res[label] = {'seq_ms': round(t_seq, 3), 'batched_ms': round(t_bat, 3), 'speedup_x': round(sp, 2), 'max_fp32_err': max_err}
        print(f'  {label:14s}: seq={t_seq:.2f}ms -> batched={t_bat:.2f}ms ({sp:.2f}x speedup, max_fp32_err={max_err:.2e})', flush=True)
    return res


def benchmark_26julaug_u45_squeeze_stress(b60: CryptoMarketBundle, b16: CryptoMarketBundle, splits) -> dict:
    """Strictly single-fold `Fold 2026-07-01` (`26JulAug` squeeze, 372 bars) `u45 -> u16 & 15 NEVER-SEEN` test."""
    sp = splits[5]  # Fold 2026-07-01 (test = 2026-07-01..2026-09-01, 372 bars)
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
    unseen_15_idx = clean_idx[0:30:2]
    unseen_set = set(unseen_15_idx)
    train_45_idx = [i for i in range(len(b60.symbols)) if i not in unseen_set]

    b45 = build_subuniverse_bundle(b60, train_45_idx, recompute_cov=True)
    b16_no = build_oi_lsr_ablated_bundle(b16)
    b_u15 = build_subuniverse_bundle(b60, unseen_15_idx, recompute_cov=True)
    b_u15_no = build_oi_lsr_ablated_bundle(b_u15)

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
    eval_envs = {'u16': (e16, b16), 'u16_noOI': (e16_no, b16_no), 'u15_UNSEEN': (e_u15, b_u15), 'u15_UNSEEN_noOI': (e_u15_no, b_u15_no)}

    sub_45 = SubUniverseDropoutConfig(enabled=True, p_drop_lo=0.35, p_drop_hi=0.65, min_active_coins=14, max_active_coins=26)
    mod_fix = StructuredModalityDropoutConfig(
        enabled=True, p_crowd_episode_drop=0.15, p_crowd_coin_partial_prob=0.10,
        partial_coin_drop_frac=0.35, p_crowd_scale_jitter=0.10, crowd_jitter_lo=0.75, crowd_jitter_hi=1.25,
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
        ('S0_V16_StaticS36', e45_v16, CVaRSHACConfigV17(**common, use_v17_generalization=False, use_ema_swa_blend=False, u16_equal_treatment=False)),
        ('S1_LiveV17_SubUniv_CoreTriad', e45_eq, CVaRSHACConfigV17(**common, use_v17_generalization=True, use_ema_swa_blend=True, u16_equal_treatment=True,
            gen_cfg=V17GeneralizationConfig(sub_45, mod_fix, EquivariantAugConfig(enabled=False), RegimeSamplerConfig(enabled=False), w_fix, vr_fix))),
    ]
    seeds = (10101, 10202, 10303, 10404)
    out = {}
    print('[Part 3] Fold 2026-07-01 (`26JulAug` Squeeze Stress, 372 bars) u45->u16 & 15-UNSEEN Transfer (4 V16 Seeds)', flush=True)
    for arm_name, tr_env, cfg in arms:
        ta = time.perf_counter()
        w_by_u = {u: [] for u in eval_envs}
        eq_ok = True
        for sd in seeds:
            actor, critic, _ = train_cvar_shac_v17_fold_seed(
                b45, b16, sp, ecfg, rcfg, cfg, seed=sd, device='cpu', train_env_cached=tr_env, eval_env_cached=e16
            )
            eq_p = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(45, 16, 15))
            eq_ok = eq_ok and bool(eq_p['exact_fp32_zero']) and (eq_p['perm_max_err'] < 1e-5)
            for uname, (env_k, _) in eval_envs.items():
                w_oos, _ = deterministic_rollout_v15_actor(actor, env_k, t_start=sp.test_start, t_end=sp.test_end, cfg=cfg)
                w_by_u[uname].append(w_oos)
        ens = {}
        for uname, (_, b_k) in eval_envs.items():
            w_eq = np.mean(np.stack(w_by_u[uname], axis=0), axis=0).astype(np.float32)
            ens[uname] = eval_segment_metrics(b_k, w_eq, sp.test_start, sp.test_end)
        avg4_1x = round(float(np.mean([ens[u]['sr_1x'] for u in eval_envs])), 4)
        avg4_2x = round(float(np.mean([ens[u]['sr_2x'] for u in eval_envs])), 4)
        out[arm_name] = {'elapsed_sec': round(time.perf_counter() - ta, 2), 'exact_fp32_zero_all': eq_ok, 'avg4_1x': avg4_1x, 'avg4_2x': avg4_2x, 'ensemble_4s': ens}
        print(
            f"  {arm_name:30s} ({out[arm_name]['elapsed_sec']:4.1f}s) | "
            f"u16_26JA={ens['u16']['sr_1x']:+.2f}(2x={ens['u16']['sr_2x']:+.2f},exTRX={ens['u16']['ex_trx_1x']:+.2f},MDD={ens['u16']['mdd_pct']:+.1f}%) | "
            f"noOI={ens['u16_noOI']['sr_1x']:+.2f} | "
            f"u15_UNSEEN={ens['u15_UNSEEN']['sr_1x']:+.2f}(2x={ens['u15_UNSEEN']['sr_2x']:+.2f},MDD={ens['u15_UNSEEN']['mdd_pct']:+.1f}%) | "
            f"u15_noOI={ens['u15_UNSEEN_noOI']['sr_1x']:+.2f} | AVG4={avg4_1x:+.2f}(2x={avg4_2x:+.2f})",
            flush=True,
        )
    return out


def main() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    torch.set_num_threads(4)
    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)

    part1 = benchmark_dg_valgate_on_v16_ckpts(b16, splits)
    part2 = benchmark_batched_rank_speed()
    part3 = benchmark_26julaug_u45_squeeze_stress(b60, b16, splits)

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 9,
        'elapsed_sec_total': round(time.perf_counter() - t0, 2),
        'part1_v16_48s_dg_valgate': part1,
        'part2_batched_rank_speedup': part2,
        'part3_26julaug_u45_squeeze_stress': part3,
    }
    out_path = OUT_DIR / 'ROUND_9_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec_total"]}s', flush=True)
    return report


if __name__ == '__main__':
    main()
