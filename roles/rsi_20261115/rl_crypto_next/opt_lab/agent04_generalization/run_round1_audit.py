"""Round 1 Quantitative Audit & V17 Generalization Module Verification Script (Opt-04).

Strictly uses frozen <= 2026-09-01 bundles (`u60_binance_4h_bundle.npz`, `u16_binance_4h_bundle.npz`)
and existing V14-V16 checkpoints/ledgers. Outputs `ROUND_1_REPORT.json`.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    build_v15_actor,
    build_v15_critic,
    probe_v15_equivariance,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent04_generalization.v17_generalization import (
    ODD_RANK_RECOMPUTE_PAIRS,
    RegimeBalancedSampler,
    RegimeSamplerConfig,
    SubUniverseCoinDropout,
    SubUniverseDropoutConfig,
    V17GeneralizationConfig,
    V17GeneralizationPipeline,
    build_subuniverse_bundle,
    compute_weight_spectral_stats,
)

OUT_DIR = Path(__file__).resolve().parent


def _sr_1x(we: np.ndarray, r: np.ndarray, f: np.ndarray, sig: np.ndarray) -> float:
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    nr = np.sum(we * r - we * f, axis=1) - (0.0004 * np.sum(dw, axis=1) + 0.025 * np.sum(sig * (dw ** 1.5), axis=1))
    sd = float(np.std(nr, ddof=1))
    return float(np.mean(nr) / sd * np.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0


def main() -> dict:
    t0 = time.perf_counter()
    enforce_exact_fp32_cuda_v14()
    b60, b16, u16_in_60 = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive='2026-09-01')
    splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ts = b16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_ix = np.maximum(oix - 1, 0)
    pre_m = ts < pd.Timestamp('2024-01-01')
    oos_m = (ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01'))

    # 1. Audit V14-V16 families from frozen JSON ledgers + NPZ checkpoints
    r_oos = b16.ret1[oix].astype(np.float64)
    f_oos = b16.funding[oix].astype(np.float64)
    sig_oos = b16.vol_ref[prev_ix].astype(np.float64)

    family_audit: list[dict] = []
    for gen in ('v14', 'v15', 'v16'):
        d = json.loads((NEXT_RUNS_DIR / f'rl_crypto_{gen}_results.json').read_text())
        for fname, fd in d['families'].items():
            m = fd['metrics']
            c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
            ca = m['coin_attr']
            g_shares = np.array([v['gross_share_pct'] / 100.0 for v in ca.values()], dtype=np.float64)
            eff_n_g = float(1.0 / max(float(np.sum(g_shares ** 2)), 1e-12))
            max_g_sym, max_g_v = max(ca.items(), key=lambda kv: kv[1]['gross_share_pct'])
            vgd = fd.get('val_gate_diags') or []
            pss = fd.get('per_seed_summary') or []
            ss_srs = [x['sharpe_4h_1x'] for x in pss]
            ckpt_p = NEXT_CKPT_ROOT / gen / f'{fname}_oos.npz'
            seed_cos = None
            top3_loo = None
            if ckpt_p.is_file():
                with np.load(ckpt_p, allow_pickle=False) as z:
                    w = np.asarray(z['val_gated_weights'], dtype=np.float64)
                    sw = np.asarray(z['seed_weights'], dtype=np.float64)
                we = w[prev_ix]
                base_sr = _sr_1x(we, r_oos, f_oos, sig_oos)
                loo = {}
                for j, sym in enumerate(b16.symbols):
                    keep = [k for k in range(16) if k != j]
                    loo[sym] = round(base_sr - _sr_1x(we[:, keep], r_oos[:, keep], f_oos[:, keep], sig_oos[:, keep]), 4)
                top3_loo = sorted(loo.items(), key=lambda kv: kv[1], reverse=True)[:3]
                S = sw.shape[0]
                flat = sw[:, prev_ix, :].reshape(S, -1)
                u = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
                cmat = u @ u.T
                seed_cos = round(float(cmat[np.triu_indices(S, k=1)].mean()), 4) if S > 1 else 1.0

            family_audit.append({
                'gen': gen,
                'family': fname,
                'use_60_transfer': bool(fd['spec'].get('use_60_transfer', False)),
                'sr_0x': sb['sharpe_4h_0x'],
                'sr_1x': c1['sharpe_4h'],
                'sr_2x': c2['sharpe_4h'],
                'sr_3x': sb['sharpe_4h_3x'],
                'be_x': sb['break_even_x'],
                'ann_ret_pct': c1['ann_ret_pct'],
                'mdd_pct': c1['mdd_pct'],
                'calmar': c1['calmar'],
                'ann_to_x': c1['ann_turnover_x'],
                'ex_trx_1x': sb['ex_trx_1x_sr'],
                'ex_trx_gap': round(c1['sharpe_4h'] - sb['ex_trx_1x_sr'], 4),
                'ex_top1_1x': sb['ex_top1_1x_sr'],
                'ex_top2_1x': sb['ex_top2_1x_sr'],
                'ex_top3_1x': sb['ex_top3_1x_sr'],
                'trx_pnl_pct': ca['TRXUSDT']['net_pnl_pct'],
                'trx_gross_share_pct': ca['TRXUSDT']['gross_share_pct'],
                'xrp_pnl_pct': ca['XRPUSDT']['net_pnl_pct'],
                'xrp_gross_share_pct': ca['XRPUSDT']['gross_share_pct'],
                'max_gross_coin': max_g_sym,
                'max_gross_share_pct': max_g_v['gross_share_pct'],
                'eff_n_gross': round(eff_n_g, 3),
                'pos_coins': sb['pos_coins'],
                'bear_sr_1x': m['bear_sr_1x'],
                'julaug26_sr_1x': m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0),
                'single_seed_sr_mean': fd['single_seed_sr_mean'],
                'single_seed_sr_std': fd['single_seed_sr_std'],
                'neg_seeds': sum(1 for x in ss_srs if x <= 0.0),
                'total_seeds': len(ss_srs),
                'seed_pairwise_cos': seed_cos,
                'val_j_mean': round(float(np.mean([x.get('j_mean', 0.0) for x in vgd])), 4) if vgd else None,
                'val_j_std': round(float(np.mean([x.get('j_std', 0.0) for x in vgd])), 4) if vgd else None,
                'top3_loo_sr_drop': top3_loo,
            })

    # 2. Rank-staleness measurement BEFORE vs AFTER SubUniverseCoinDropout
    dropper = SubUniverseCoinDropout(SubUniverseDropoutConfig(enabled=True))
    sub_ix = oix[::12]  # 487 evenly spaced OOS bars
    so60 = torch.zeros((len(sub_ix), 60, V15_STATE_ODD_DIM), dtype=torch.float32)
    se60 = torch.zeros((len(sub_ix), 60, V15_STATE_EVEN_DIM), dtype=torch.float32)
    so60[:, :, :40] = torch.from_numpy(b60.X_odd[sub_ix])
    se60[:, :, :24] = torch.from_numpy(b60.X_even[sub_ix])
    al60 = torch.from_numpy(b60.alive[sub_ix].astype(np.float32))
    vref60 = torch.from_numpy(b60.vol_ref[sub_ix])
    keep_u16 = torch.zeros((len(sub_ix), 60), dtype=torch.float32)
    keep_u16[:, u16_in_60] = 1.0
    so_rec, se_rec, _ = dropper.recompute_subuniverse_obs(so60, se60, al60, keep_u16, vol_ref=vref60)

    rank_names = {
        14: 'rk_m6', 15: 'rk_m18', 16: 'rk_m42', 17: 'rk_m126', 18: 'rk_id42',
        24: 'rk_f42', 25: 'rk_f168', 29: 'rk_prem6', 33: 'rk_ls_taker', 34: 'rk_ls_top',
    }
    rank_staleness = {}
    for tgt_ch, _ in ODD_RANK_RECOMPUTE_PAIRS:
        r_stale = b60.X_odd[sub_ix][:, u16_in_60, tgt_ch]
        r_true = b16.X_odd[sub_ix, :, tgt_ch]
        r_fixed = so_rec[:, u16_in_60, tgt_ch].numpy()
        # Scale-normalized comparison (core_env divides by N=16, sym_odd_rank divides by N-1=15 -> *15/16)
        r_fixed_s = r_fixed * (15.0 / 16.0)
        rank_staleness[rank_names[tgt_ch]] = {
            'stale_u60_mae': round(float(np.abs(r_stale - r_true).mean()), 5),
            'stale_u60_xs_mean_abs_bias': round(float(np.abs(r_stale.mean(axis=1)).mean()), 5),
            'stale_u60_std_ratio': round(float(r_stale.std(axis=1).mean() / max(float(r_true.std(axis=1).mean()), 1e-8)), 4),
            'recomputed_mae_matched_scale': round(float(np.abs(r_fixed_s - r_true).mean()), 6),
            'recomputed_xs_mean_abs_bias': round(float(np.abs(r_fixed.mean(axis=1)).mean()), 8),
            'recomputed_corr_vs_u16': round(float(np.corrcoef(r_fixed.ravel(), r_true.ravel())[0, 1]), 6),
        }

    # 3. RegimeBalancedSampler diagnostics across all 6 walk-forward folds + exact causality/sign-even check
    sampler = RegimeBalancedSampler(RegimeSamplerConfig(enabled=True))
    regime_folds = {}
    max_causality_err = 0.0
    max_sign_even_err = 0.0
    for sp in splits:
        p, diag = sampler.build_sampling_probs(b16, sp, horizon=24)
        regime_folds[sp.refit] = diag
        b_neg = copy.copy(b16); b_neg.ret1 = -b16.ret1; b_neg.X_odd = -b16.X_odd
        pn, _ = sampler.build_sampling_probs(b_neg, sp, horizon=24)
        max_sign_even_err = max(max_sign_even_err, float(np.max(np.abs(p - pn))))
        b_cor = copy.copy(b16); b_cor.ret1 = b16.ret1.copy(); b_cor.ret1[sp.train_end:] = 100.0
        pc, _ = sampler.build_sampling_probs(b_cor, sp, horizon=24)
        max_causality_err = max(max_causality_err, float(np.max(np.abs(p - pc))))

    # 4. Legal Disjoint Cross-Universe Holdout Pools inside u60 \ u16 (<= 2026-09-01)
    u16_set = set(b16.symbols)
    u44_idx = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    a44_oos = b60.alive[oos_m][:, u44_idx].mean(axis=0)
    a44_pre = b60.alive[pre_m][:, u44_idx].mean(axis=0)
    qv44_pre = np.array([float(np.mean(b60.X_even[pre_m, i, 6][b60.alive[pre_m, i]])) for i in u44_idx])
    clean_pairs = sorted(
        [(qv44_pre[k], u44_idx[k]) for k in range(len(u44_idx)) if a44_oos[k] >= 0.98 and a44_pre[k] >= 0.85],
        key=lambda kv: kv[0],
        reverse=True,
    )
    clean_idx = [i for _, i in clean_pairs]
    # Interleave odd/even ranked clean coins into two balanced disjoint 15-coin pools (A & B)
    pool_a_idx = clean_idx[0:30:2]
    pool_b_idx = clean_idx[1:30:2]
    b_a = build_subuniverse_bundle(b60, pool_a_idx, recompute_cov=False)
    b_b = build_subuniverse_bundle(b60, pool_b_idx, recompute_cov=False)

    # 5. Pipeline CPU step timing & equivariance check (B=16, N=60 and B=16, N=16)
    ecfg = CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, corr_lam=0.35)
    rcfg = RewardConfigV15()
    shac_cfg = CVaRSHACConfigV15(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32)
    actor = build_v15_actor(shac_cfg, device='cpu')
    critic = build_v15_critic(shac_cfg, device='cpu')
    eq_probe = probe_v15_equivariance(actor, critic, device='cpu', n_coins_list=(60, 16, 15, 10))
    spec_init = compute_weight_spectral_stats(actor)

    timing_ms = {}
    for label, b_use in [('u16_B16_N16', b16), ('u60_B16_N60', b60)]:
        env = FastV15CryptoEnv(b_use, env_cfg=ecfg, reward_cfg=rcfg, device='cpu', use_prem42_mkt_vol=False)
        pipe = V17GeneralizationPipeline(actor, total_iters=32, cfg=V17GeneralizationConfig())
        pt, mt, _ = pipe.prepare_fold_sampler(b_use, splits[0], horizon=24, device=torch.device('cpu'))
        gen = torch.Generator(device='cpu').manual_seed(404)
        ep = pipe.begin_episode(env, pt, mt, batch_size=16, generator=gen)
        w0 = torch.zeros((16, env.N), dtype=torch.float32)
        eq0 = torch.zeros(16, dtype=torch.float32)
        pv0 = torch.full((16,), 0.14, dtype=torch.float32)
        t_obs = ep['t_starts']
        t_ret = t_obs + 1
        so0, se0 = env.build_obs_fast(t_obs, w0, w0, eq0, pv0, 0)
        # Warmup + 10 timed calls
        _ = pipe.transform_step(so0, se0, env, t_obs, t_ret, ep)
        t_s = time.perf_counter()
        for _ in range(10):
            _ = pipe.transform_step(so0, se0, env, t_obs, t_ret, ep)
        timing_ms[label] = round((time.perf_counter() - t_s) / 10.0 * 1000.0, 3)

    report = {
        'agent': 'Opt-04 (Anti-Overfit & Cross-Universe Domain Generalization Optimizer)',
        'round': 1,
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'frozen_bundles': {
            'u16_sha256': b16.data_sha256,
            'u60_sha256': b60.data_sha256,
            'u16_lsr_oi_avail_oos': [
                round(float((np.abs(b16.X_odd[oos_m, :, 32]) > 1e-8).mean()), 4),
                round(float((np.abs(b16.X_even[oos_m, :, 8]) > 1e-8).mean()), 4),
            ],
            'u44_lsr_oi_avail_oos': [
                round(float((np.abs(b60.X_odd[oos_m][:, u44_idx, 32]) > 1e-8).mean()), 4),
                round(float((np.abs(b60.X_even[oos_m][:, u44_idx, 8]) > 1e-8).mean()), 4),
            ],
            'u16_med_vol_oos': round(float(np.median(b16.vol_ref[oos_m][b16.alive[oos_m]])), 5),
            'u44_med_vol_oos': round(float(np.median(b60.vol_ref[oos_m][:, u44_idx][b60.alive[oos_m][:, u44_idx]])), 5),
        },
        'v14_v16_coin_sensitivity_audit': family_audit,
        'rank_staleness_audit_u60_to_u16': rank_staleness,
        'regime_sampler_audit': {
            'max_causality_err': max_causality_err,
            'max_sign_even_err': max_sign_even_err,
            'per_fold': regime_folds,
        },
        'legal_u44_disjoint_holdout_pools': {
            'clean_u44_count': len(clean_idx),
            'pool_A_15': {'symbols': b_a.symbols, 'sha256': b_a.data_sha256},
            'pool_B_15': {'symbols': b_b.symbols, 'sha256': b_b.data_sha256},
        },
        'v17_modules_verification': {
            'equivariance_probe_multi_N': eq_probe,
            'init_spectral_stats': {k: v for k, v in spec_init.items() if k != 'per_layer'},
            'transform_step_cpu_ms': timing_ms,
            'default_config': V17GeneralizationConfig().to_dict(),
        },
    }
    out_path = OUT_DIR / 'ROUND_1_REPORT.json'
    atomic_json_write(out_path, report)
    print(f'Wrote {out_path} in {report["elapsed_sec"]}s')
    print('Rank staleness fix (rk_f42):', rank_staleness['rk_f42'])
    print('Regime sampler errs:', max_causality_err, max_sign_even_err)
    print('Timing ms (CPU):', timing_ms)
    print('Legal u44 disjoint pools:', len(b_a.symbols), len(b_b.symbols))
    return report


if __name__ == '__main__':
    main()
