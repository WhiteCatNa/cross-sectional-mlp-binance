"""Quantitative Forensics for Mode B 1h RL (`H1_*`) vs 4h Mode A (`V16_Fam1`).

Strictly operates on frozen `<= 2026-09-01` 1h bundle & landed checkpoints inside `checkpoints/rl_crypto_next/hourly_1h/`.
NEVER touches any external lockbox/holdout directory.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)

OPT_DIR = Path(__file__).resolve().parent
CKPT_1H_DIR = ROOT / 'checkpoints' / 'rl_crypto_next' / 'hourly_1h'
MODE_A_V16_PATH = CKPT_1H_DIR / 'mode_a_weights' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_mode_a_1h_oos.npz'
FEE_RATE = 0.0004
IMPACT_COEF_1H = 0.05


def _sr_1h(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
    return float(np.mean(x) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0


def _analyze_weight_matrix(
    bundle: HourlyMarketBundle,
    w_full: np.ndarray,
    *,
    name: str,
    rebalance_bars: int = 6,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict:
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(w_full[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    dw_bar = np.sum(dw, axis=1)
    gross_bar_w = np.sum(np.abs(we), axis=1)

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64)
    ts_oos = ts[oix]
    ts_prev = ts[prev_idx]  # decision bar timestamps

    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(we * f_oos, axis=1)
    fee_bar = FEE_RATE * dw_bar
    imp_bar = IMPACT_COEF_1H * np.sum(sig_oos * (dw ** 1.5), axis=1)
    gross_pnl = price_bar + fund_bar
    cost_bar = fee_bar + imp_bar
    net_bar = gross_pnl - cost_bar

    L = len(oix)
    years = float(L) / float(BARS_PER_YEAR_1H)
    ann_to = float(np.sum(dw_bar) / years)
    mean_gross = float(np.mean(gross_bar_w))
    ann_vol = float(np.std(net_bar, ddof=1) * math.sqrt(float(BARS_PER_YEAR_1H)))

    # 1. Turnover & PnL breakdown by decision-bar hour % 8 (and funding-receipt hour % 8)
    hrs_dec = ts_prev.hour.to_numpy(np.int64)
    hrs_ret = ts_oos.hour.to_numpy(np.int64)
    by_hr8 = {}
    tot_dw = max(float(np.sum(dw_bar)), 1e-12)
    for h in range(8):
        m = (hrs_dec % 8) == h
        m_r = (hrs_ret % 8) == h
        by_hr8[f'dec_hr_mod8_{h}'] = {
            'to_share_pct': round(float(np.sum(dw_bar[m]) / tot_dw * 100.0), 2),
            'ann_to_contrib': round(float(np.sum(dw_bar[m]) / years), 2),
            'mean_dw': round(float(np.mean(dw_bar[m])), 6),
            'pct_nonzero_trade_bars': round(float(np.mean(dw_bar[m] > 1e-6) * 100.0), 2),
            'gross_pnl_pct_at_ret_hr': round(float(np.sum(gross_pnl[m_r]) * 100.0), 3),
            'fund_pnl_pct_at_ret_hr': round(float(np.sum(fund_bar[m_r]) * 100.0), 3),
        }

    # 2. Turnover on rebalance bars vs non-rebalance bars (with exact phase alignment!)
    reb_mask = np.zeros(L, dtype=bool)
    if rebalance_bars == 24 and 'V16_' in name:
        # 4h Mode A step-held weights update on 4h close bars (decision hour % 4 == 3, daily reb every 24h)
        reb_mask = (ts_prev.hour.to_numpy(np.int64) % 4) == 3
    else:
        for fi, r_str in enumerate(REFITS):
            s_ts = pd.Timestamp(r_str)
            e_ts = pd.Timestamp(REFITS[fi + 1]) if fi + 1 < len(REFITS) else pd.Timestamp(end)
            f_idx = np.flatnonzero((ts_prev >= s_ts) & (ts_prev < e_ts))
            if len(f_idx) > 0:
                reb_mask[f_idx[::rebalance_bars]] = True
    # Also check fold boundary jump (first bar of each fold)
    fold_start_mask = np.zeros(L, dtype=bool)
    for r_str in REFITS:
        ix0 = np.flatnonzero(ts_prev == pd.Timestamp(r_str))
        if len(ix0) > 0:
            fold_start_mask[ix0[0]] = True

    reb_to = float(np.sum(dw_bar[reb_mask]))
    nonreb_to = float(np.sum(dw_bar[~reb_mask]))
    fold_jump_to = float(np.sum(dw_bar[fold_start_mask]))

    # 3. Weight autocorrelation & turnover-implied holding period
    flat_w = we
    w_norm2 = np.sum(flat_w * flat_w, axis=1)
    autocorr = {}
    for lag in (1, 2, 4, 6, 8, 12, 24, 48, 72, 168):
        num = float(np.sum(flat_w[lag:] * flat_w[:-lag]))
        den = float(math.sqrt(max(np.sum(w_norm2[lag:]) * np.sum(w_norm2[:-lag]), 1e-12)))
        autocorr[f'lag_{lag}h'] = round(num / den, 4)

    # 4. Alpha half-life: forward cumulative gross return & Sharpe if weights at t are held constant for K hours
    # (Measures how long the cross-sectional signal in w[t] actually predicts future returns!)
    # Compute net coin total return per 1h bar = ret1 - funding
    tot_r_1h = np.asarray(bundle.ret1, dtype=np.float64) - np.asarray(bundle.funding, dtype=np.float64)
    cs_r = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), np.cumsum(tot_r_1h, axis=0)])
    alpha_horizon = {}
    for K in (1, 2, 4, 6, 8, 12, 24, 48, 72, 120, 168):
        valid_end = np.minimum(oix + K, len(ts))
        valid_len = valid_end - oix
        ok = valid_len == K
        fwd_r = cs_r[valid_end[ok]] - cs_r[oix[ok]]  # sum of ret-fund over [t+1 .. t+K]
        pnl_k = np.sum(we[ok] * fwd_r, axis=1)
        # Non-overlapping K-bar buckets for honest annualized SR & marginal decay
        pnl_nonov = pnl_k[::K]
        sd_k = float(np.std(pnl_nonov, ddof=1)) if len(pnl_nonov) > 2 else 0.0
        sr_k = float(np.mean(pnl_nonov) / sd_k * math.sqrt(float(BARS_PER_YEAR_1H) / float(K))) if sd_k > 1e-12 else 0.0
        # Marginal return in the window [K_prev..K]
        alpha_horizon[f'H_{K}h'] = {
            'mean_bps_per_bar': round(float(np.mean(pnl_k) / float(K) * 1e4), 4),
            'cum_bps': round(float(np.mean(pnl_k) * 1e4), 3),
            'nonov_gross_sr': round(sr_k, 4),
        }

    # Marginal alpha by delay bucket (weight at t evaluated on return at t+1+d)
    marginal_decay = {}
    for d0, d1 in ((0, 1), (1, 4), (4, 6), (6, 12), (12, 24), (24, 48), (48, 72), (72, 120), (120, 168)):
        idx_s = oix + d0
        idx_e = oix + d1
        ok = idx_e <= len(ts)
        fwd_d = cs_r[idx_e[ok]] - cs_r[idx_s[ok]]
        pnl_d = np.sum(we[ok] * fwd_d, axis=1)
        marginal_decay[f'h_{d0}_to_{d1}'] = round(float(np.mean(pnl_d) / float(d1 - d0) * 1e4), 4)

    # 5. Distribution of trade sizes |dw|
    dw_pos = dw[dw > 1e-7]
    dw_quantiles = (
        {f'q{int(q*100)}': round(float(np.quantile(dw_pos, q)), 6) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
        if len(dw_pos) > 0
        else {}
    )

    metrics = eval_crypto_1h_weight_matrix(bundle, w_full, start=start, end=end, fee_rate=FEE_RATE, impact_coef_1h=IMPACT_COEF_1H)

    return {
        'name': name,
        'summary': {
            'sr_0x': metrics['cost0']['sharpe_1h'],
            'sr_1x': metrics['cost1']['sharpe_1h'],
            'sr_2x': metrics['cost2']['sharpe_1h'],
            'sr_3x': metrics['stress_and_breadth']['sharpe_1h_3x'],
            'be_x': metrics['stress_and_breadth']['break_even_x'],
            'ann_ret_1x_pct': metrics['cost1']['ann_ret_pct'],
            'ann_vol_pct': round(ann_vol * 100.0, 2),
            'mdd_1x_pct': metrics['cost1']['mdd_pct'],
            'calmar_1x': metrics['cost1']['calmar'],
            'ann_to_x': round(ann_to, 2),
            'mean_gross': round(mean_gross, 4),
            'to_per_gross_yr': round(ann_to / max(mean_gross, 1e-6), 2),
            'cost_drag_sr': round(metrics['cost0']['sharpe_1h'] - metrics['cost1']['sharpe_1h'], 4),
            'price_pnl_pct': metrics['cost1']['price_pnl_pct'],
            'funding_pnl_pct': metrics['cost1']['funding_pnl_pct'],
            'fee_cost_pct': metrics['cost1']['fee_cost_pct'],
            'impact_cost_pct': metrics['cost1']['impact_cost_pct'],
            'ex_trx_1x_sr': metrics['stress_and_breadth']['ex_trx_1x_sr'],
            'xrp_net_pnl_pct': metrics['stress_and_breadth']['xrp_net_pnl_pct'],
            'bear_sr_1x': metrics['bear_sr_1x'],
            'julaug26_sr_1x': metrics['subperiods_6'].get('26JulAug', {}).get('sharpe_1h_1x'),
            'pos_coins': metrics['stress_and_breadth']['pos_coins'],
            'pos_folds': metrics['stress_and_breadth']['pos_folds'],
        },
        'turnover_split': {
            'rebalance_bars_param': rebalance_bars,
            'reb_bar_to_share_pct': round(reb_to / tot_dw * 100.0, 2),
            'nonreb_bar_to_share_pct': round(nonreb_to / tot_dw * 100.0, 2),
            'fold_boundary_to_share_pct': round(fold_jump_to / tot_dw * 100.0, 2),
            'pct_bars_with_any_trade': round(float(np.mean(dw_bar > 1e-6) * 100.0), 2),
            'pct_nonreb_bars_with_trade': round(float(np.mean(dw_bar[~reb_mask] > 1e-6) * 100.0), 2),
            'dw_coin_quantiles': dw_quantiles,
        },
        'by_hour_mod8': by_hr8,
        'weight_autocorr': autocorr,
        'alpha_horizon': alpha_horizon,
        'marginal_alpha_bps_per_bar': marginal_decay,
    }


def _analyze_feature_snr(bundle: HourlyMarketBundle) -> dict:
    """Measure feature autocorrelation (turnover proxy) & forward CS-IC STRICTLY on pre-2024 train (anti-overfit!)."""
    ts = bundle.timestamps
    al = np.asarray(bundle.alive, dtype=bool)
    X = np.asarray(bundle.X_odd, dtype=np.float64)
    tot_r = np.asarray(bundle.ret1, dtype=np.float64) - np.asarray(bundle.funding, dtype=np.float64)
    T, N, F = X.shape
    cs_r = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(tot_r, axis=0)])

    train_mask = (ts >= pd.Timestamp('2021-03-01')) & (ts < pd.Timestamp('2024-01-01'))

    def _eval_split(mask: np.ndarray) -> dict:
        idx = np.flatnonzero(mask)
        idx = idx[idx + 169 < T]
        out = {}
        # Precompute forward cross-sectionally demeaned returns for horizons
        horizons = (1, 4, 6, 12, 24, 48, 72, 168)
        fwd_dm = {}
        for H in horizons:
            fr = cs_r[idx + 1 + H] - cs_r[idx + 1]
            af = al[idx].astype(np.float64)
            na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
            fr_dm = (fr - (fr * af).sum(axis=1, keepdims=True) / na) * af
            fr_sd = np.sqrt(np.maximum((fr_dm * fr_dm).sum(axis=1, keepdims=True) / na, 1e-12))
            fwd_dm[H] = (fr_dm / fr_sd) * af

        af = al[idx].astype(np.float64)
        na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
        for f_i, fname in enumerate(bundle.odd_names):
            xf = X[idx, :, f_i] * af
            # Lag-1h, Lag-6h, and Lag-24h autocorrelation
            x0 = X[idx, :, f_i] * af
            x1 = X[idx + 1, :, f_i] * af
            x6 = X[idx + 6, :, f_i] * af
            x24 = X[idx + 24, :, f_i] * af
            n0 = float(np.sum(x0 * x0))
            ac1 = float(np.sum(x0 * x1) / math.sqrt(max(n0 * float(np.sum(x1 * x1)), 1e-12)))
            ac6 = float(np.sum(x0 * x6) / math.sqrt(max(n0 * float(np.sum(x6 * x6)), 1e-12)))
            ac24 = float(np.sum(x0 * x24) / math.sqrt(max(n0 * float(np.sum(x24 * x24)), 1e-12)))

            # Cross-sectional z-scored feature for IC
            xm = (xf - (xf * af).sum(axis=1, keepdims=True) / na) * af
            xsd = np.sqrt(np.maximum((xm * xm).sum(axis=1, keepdims=True) / na, 1e-12))
            xz = (xm / xsd) * af
            ics = {}
            ic_irs = {}
            for H in horizons:
                ic_t = (xz * fwd_dm[H]).sum(axis=1) / na[:, 0]
                ics[f'H{H}h'] = round(float(np.mean(ic_t)), 5)
                ic_no = ic_t[::H]
                sd_no = float(np.std(ic_no, ddof=1)) if len(ic_no) > 2 else 0.0
                ic_irs[f'H{H}h'] = round(float(np.mean(ic_no) / sd_no * math.sqrt(float(BARS_PER_YEAR_1H) / float(H))) if sd_no > 1e-12 else 0.0, 3)

            snr_24_vs_churn = abs(ics['H24h']) / math.sqrt(max(1.0 - ac6, 0.01))
            out[fname] = {
                'ac_1h': round(ac1, 4),
                'ac_6h': round(ac6, 4),
                'ac_24h': round(ac24, 4),
                'ic': ics,
                'ic_ir_ann': ic_irs,
                'snr_24h_over_6h_churn': round(snr_24_vs_churn, 5),
            }
        return out

    return {
        'train_2021_2023_only': _eval_split(train_mask),
    }


def main() -> None:
    bundle = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH)
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))

    report: dict = {'checkpoints_found': [], 'models': {}, 'seed_coherence': {}, 'v16_comparison': {}}

    # Inspect all landed H1_* checkpoints
    for ckpt_p in sorted(CKPT_1H_DIR.glob('H1_*_oos.npz')):
        report['checkpoints_found'].append(ckpt_p.name)
        with np.load(ckpt_p, allow_pickle=False) as z:
            sw = np.asarray(z['seed_weights'], dtype=np.float32)
            wg = np.asarray(z['val_gated_weights'], dtype=np.float32)
            meta = json.loads(str(z['meta']))
        reb = int(meta.get('signature', {}).get('family', {}).get('rebalance_bars', 6))
        fam_name = ckpt_p.name.replace('_oos.npz', '')
        w_eq = np.mean(sw, axis=0).astype(np.float32)

        report['models'][f'{fam_name}_ValGated'] = _analyze_weight_matrix(bundle, wg, name=f'{fam_name}_ValGated', rebalance_bars=reb)
        report['models'][f'{fam_name}_EqWeight'] = _analyze_weight_matrix(bundle, w_eq, name=f'{fam_name}_EqWeight', rebalance_bars=reb)

        # Single-seed analysis & pairwise cosine similarity
        S = sw.shape[0]
        seed_summaries = []
        vecs = []
        for si in range(S):
            st = _analyze_weight_matrix(bundle, sw[si], name=f'{fam_name}_seed{si}', rebalance_bars=reb)
            seed_summaries.append({
                'seed_idx': si,
                'sr_0x': st['summary']['sr_0x'],
                'sr_1x': st['summary']['sr_1x'],
                'ann_to_x': st['summary']['ann_to_x'],
                'ann_vol_pct': st['summary']['ann_vol_pct'],
                'mean_gross': st['summary']['mean_gross'],
                'reb_bar_to_share_pct': st['turnover_split']['reb_bar_to_share_pct'],
                'nonreb_bar_to_share_pct': st['turnover_split']['nonreb_bar_to_share_pct'],
                'ac_6h': st['weight_autocorr']['lag_6h'],
                'ac_24h': st['weight_autocorr']['lag_24h'],
            })
            v = sw[si, oix - 1].reshape(-1).astype(np.float64)
            vecs.append(v / max(float(np.linalg.norm(v)), 1e-12))

        cos_mat = np.zeros((S, S), dtype=np.float64)
        for i in range(S):
            for j in range(S):
                cos_mat[i, j] = float(np.dot(vecs[i], vecs[j]))
        offdiag = [cos_mat[i, j] for i in range(S) for j in range(S) if i != j]
        report['seed_coherence'][fam_name] = {
            'n_seeds': S,
            'mean_pairwise_weight_cos': round(float(np.mean(offdiag)), 4),
            'min_pairwise_weight_cos': round(float(np.min(offdiag)), 4),
            'max_pairwise_weight_cos': round(float(np.max(offdiag)), 4),
            'mean_seed_gross': round(float(np.mean([s['mean_gross'] for s in seed_summaries])), 4),
            'ens_vg_gross': report['models'][f'{fam_name}_ValGated']['summary']['mean_gross'],
            'ens_eq_gross': report['models'][f'{fam_name}_EqWeight']['summary']['mean_gross'],
            'gross_cancellation_ratio_eq': round(
                report['models'][f'{fam_name}_EqWeight']['summary']['mean_gross']
                / max(float(np.mean([s['mean_gross'] for s in seed_summaries])), 1e-8),
                4,
            ),
            'per_seed': seed_summaries,
        }

    # Benchmark V16_Fam1 Mode A (step_1h and a3_full_hybrid)
    if MODE_A_V16_PATH.is_file():
        with np.load(MODE_A_V16_PATH, allow_pickle=False) as z:
            for key in ('w_step_1h', 'w_a3_full_hybrid'):
                if key in z:
                    w_v16 = np.asarray(z[key], dtype=np.float32)
                    report['models'][f'V16_Fam1_{key}'] = _analyze_weight_matrix(
                        bundle, w_v16, name=f'V16_Fam1_{key}', rebalance_bars=24
                    )
            # Cosine similarity between H1_Fam1 and V16_Fam1
            if 'H1_Fam1_StreamNorm_Micro6h_LowTO_oos.npz' in report['checkpoints_found'] and 'w_step_1h' in z:
                with np.load(CKPT_1H_DIR / 'H1_Fam1_StreamNorm_Micro6h_LowTO_oos.npz', allow_pickle=False) as zh:
                    w_h1 = np.asarray(zh['val_gated_weights'], dtype=np.float64)[oix - 1]
                w_v = np.asarray(z['w_step_1h'], dtype=np.float64)[oix - 1]
                w_cos = float(np.sum(w_h1 * w_v) / math.sqrt(max(np.sum(w_h1 ** 2) * np.sum(w_v ** 2), 1e-12)))
                # Gross return correlation
                r_o = np.asarray(bundle.ret1[oix], dtype=np.float64) - np.asarray(bundle.funding[oix], dtype=np.float64)
                g_h1 = np.sum(w_h1 * r_o, axis=1)
                g_v = np.sum(w_v * r_o, axis=1)
                r_corr = float(np.corrcoef(g_h1, g_v)[0, 1])
                report['v16_comparison'] = {
                    'h1_fam1_vs_v16_fam1_weight_cos': round(w_cos, 4),
                    'h1_fam1_vs_v16_fam1_gross_ret_corr_1h': round(r_corr, 4),
                }

    # Feature SNR & IC forensics (train 2021-2023 vs OOS 2024-2026)
    report['feature_snr'] = _analyze_feature_snr(bundle)

    out_path = OPT_DIR / 'round1_forensics_raw.json'
    out_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    # Concise stdout summary
    print('=== 1H FORENSICS SUMMARY ===')
    print('Checkpoints:', report['checkpoints_found'])
    for k, m in report['models'].items():
        s = m['summary']
        ts_sp = m['turnover_split']
        print(
            f"{k:44s} | 0x={s['sr_0x']:+.3f} 1x={s['sr_1x']:+.3f} 2x={s['sr_2x']:+.3f} BE={s['be_x']:.2f}x "
            f"| TO={s['ann_to_x']:6.1f}x gross={s['mean_gross']:.3f} vol={s['ann_vol_pct']:4.2f}% "
            f"| rebTO={ts_sp['reb_bar_to_share_pct']:5.1f}% nonrebTO={ts_sp['nonreb_bar_to_share_pct']:5.1f}% "
            f"| ac6h={m['weight_autocorr']['lag_6h']:.3f} ac24h={m['weight_autocorr']['lag_24h']:.3f}"
        )
    for fam, sc in report['seed_coherence'].items():
        print(
            f"\n[Seed Coherence {fam}] mean_cos={sc['mean_pairwise_weight_cos']:.4f} "
            f"(min={sc['min_pairwise_weight_cos']:.4f}, max={sc['max_pairwise_weight_cos']:.4f}) "
            f"| mean_seed_gross={sc['mean_seed_gross']:.4f} -> ens_eq_gross={sc['ens_eq_gross']:.4f} "
            f"(retention={sc['gross_cancellation_ratio_eq']:.3f})"
        )
        for sd in sc['per_seed']:
            print(
                f"  seed{sd['seed_idx']}: 0x={sd['sr_0x']:+.3f} 1x={sd['sr_1x']:+.3f} TO={sd['ann_to_x']:6.1f}x "
                f"gross={sd['mean_gross']:.3f} vol={sd['ann_vol_pct']:.2f}% rebTO={sd['reb_bar_to_share_pct']:.1f}% "
                f"nonrebTO={sd['nonreb_bar_to_share_pct']:.1f}% ac6h={sd['ac_6h']:.3f} ac24h={sd['ac_24h']:.3f}"
            )
    print('\nV16 Comparison:', report['v16_comparison'])

    # Print H1_Fam1 hour % 8 & alpha horizon
    if 'H1_Fam1_StreamNorm_Micro6h_LowTO_ValGated' in report['models']:
        h1m = report['models']['H1_Fam1_StreamNorm_Micro6h_LowTO_ValGated']
        print('\n[H1_Fam1 ValGated] Turnover by decision hour % 8:')
        for k, v in h1m['by_hour_mod8'].items():
            print(f"  {k}: to_share={v['to_share_pct']:5.2f}% ann_to={v['ann_to_contrib']:5.2f}x nz={v['pct_nonzero_trade_bars']:5.1f}% fund_ret_hr={v['fund_pnl_pct_at_ret_hr']:+.3f}%")
        print('\n[H1_Fam1 ValGated] Alpha horizon (gross non-overlapping SR & bps/bar):')
        for k, v in h1m['alpha_horizon'].items():
            print(f"  {k:6s}: mean_bps/bar={v['mean_bps_per_bar']:+.4f} cum_bps={v['cum_bps']:+.3f} nonov_sr={v['nonov_gross_sr']:+.4f}")
        print('\n[H1_Fam1 ValGated] Marginal alpha bps/bar by delay bucket:')
        print(' ', h1m['marginal_alpha_bps_per_bar'])

    # Top/bottom features by Train 2021-2023 SNR (strictly causal pre-OOS selection — zero OOS IC peeking!)
    tr = report['feature_snr']['train_2021_2023_only']
    print('\n[Feature SNR sorted by Train 2021-2023 |IC_24h|/sqrt(1-ac6h) — STRICTLY PRE-OOS]')
    ranked = sorted(tr.items(), key=lambda kv: kv[1]['snr_24h_over_6h_churn'], reverse=True)
    for fn, v in ranked:
        print(
            f"  {fn:20s} | ac1={v['ac_1h']:+.3f} ac6={v['ac_6h']:+.3f} ac24={v['ac_24h']:+.3f} "
            f"| TR_IC(1h/6h/24h/72h/168h)=({v['ic']['H1h']:+.4f},{v['ic']['H6h']:+.4f},{v['ic']['H24h']:+.4f},{v['ic']['H72h']:+.4f},{v['ic']['H168h']:+.4f})"
        )


if __name__ == '__main__':
    main()
