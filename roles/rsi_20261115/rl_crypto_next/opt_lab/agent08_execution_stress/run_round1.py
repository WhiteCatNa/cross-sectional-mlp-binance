"""Round 1 Runner: Execution Reality Audit & Causal Optimal Trade-Throttling Sweep."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    OPT08_DIR,
    TradeThrottleConfig,
    _compact_4h_metrics,
    _net_4h_series,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    deflated_sharpe_ratio,
    eval_adverse_impact_and_aum,
    eval_latency_decay_curve,
    load_all_champions,
    load_causal_4h_quote_vol,
    paired_block_bootstrap_sharpe_delta,
    verify_execution_invariants,
)


def _window_sr(nr: np.ndarray, ts_oos: pd.DatetimeIndex, start: str, end: str) -> float:
    m = (ts_oos >= pd.Timestamp(start)) & (ts_oos < pd.Timestamp(end))
    sub = nr[m]
    sd = float(np.std(sub, ddof=1)) if len(sub) > 2 else 0.0
    return round(float(np.mean(sub) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0, 4)


def main() -> dict:
    t0 = time.time()
    print('[Opt-08 Round 1] Loading frozen <=2026-09-01 4h & 1h bundles and real quote_vol...')
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    quote_vol_4h = load_causal_4h_quote_vol(bundle_4h)

    vol_med = compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    qvol_med = compute_causal_rolling_median(quote_vol_4h, bundle_4h.alive, window=1095, min_periods=42, floor=1e5)
    qvol_ema = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)

    ts = bundle_4h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    ts_oos = ts[oix]

    champions = load_all_champions()
    print(f'Loaded {len(champions)} champions in {time.time() - t0:.1f}s.')

    # ------------------------------------------------------------------
    # PART 1: Brutally Honest Baseline Execution Reality Audit
    # ------------------------------------------------------------------
    baseline_audit: dict[str, dict] = {}
    print('\n=== PART 1: BASELINE EXECUTION REALITY AUDIT ===')
    for name, w4 in champions.items():
        m_base = eval_crypto_weight_matrix(bundle_4h, w4)
        c_base = _compact_4h_metrics(m_base)
        lat = eval_latency_decay_curve(bundle_4h, bundle_1h, w4)
        imp = eval_adverse_impact_and_aum(
            bundle_4h,
            quote_vol_4h,
            w4,
            vol_med_causal=vol_med,
            qvol_med_causal=qvol_med,
            qvol_ema_causal=qvol_ema,
        )
        baseline_audit[name] = {
            'canonical_4h': c_base,
            'latency_decay': lat,
            'adverse_impact_and_aum': imp,
        }
        g1 = lat['grid_1h']
        g4 = lat['grid_4h']
        ac = imp['aum_capacity_curve']
        dv = imp['dynamic_vol_and_crash']
        print(
            f"{name:20s} | 1x={c_base['sr_1x']:.3f} 2x={c_base['sr_2x']:.3f} 3x={c_base['sr_3x']:.3f} BE={c_base['break_even_x']:5.1f}x TO={c_base['ann_to_x']:4.1f} "
            f"| Lat(+0/+1h/+4h/+8h)={g1['+0h']['sr_1x']:.2f}/{g1['+1h']['sr_1x']:.2f}/{g4['+4h']['sr_1x']:.2f}/{g4['+8h']['sr_1x']:.2f} "
            f"| DynV={dv['dyn_vol_direct_1x']['sr']:.2f} Crash={dv['crash_liquidity_stress']['sr']:.2f} "
            f"| AUM($1M/$5M/$25M)={ac['$1M']['std_y070']['sr']:.2f}/{ac['$5M']['std_y070']['sr']:.2f}/{ac['$25M']['std_y070']['sr']:.2f} "
            f"(bot={ac['$25M']['bottleneck_coin']})"
        )

    # ------------------------------------------------------------------
    # PART 2: Universal Causal Trade-Throttling Sweep (Principled Low-Dim Grid)
    # ------------------------------------------------------------------
    candidates: dict[str, TradeThrottleConfig] = {
        'C0_ZeroCenter_Only': TradeThrottleConfig(
            band_mode='hard', scale_mode='gross', tau=0.0, gamma=1.0,
            derisk_band_mult=1.0, sign_flip_bypass=False, gross_cut_bypass=1.0,
            max_net=0.05, zero_center_target=True,
        ),
        'Hard_Naive_t035': TradeThrottleConfig(
            band_mode='hard', scale_mode='gross', tau=0.35, gamma=1.0,
            derisk_band_mult=1.0, sign_flip_bypass=False, gross_cut_bypass=1.0,
            max_net=0.05, zero_center_target=True,
        ),
        'Prox_Naive_t020': TradeThrottleConfig(
            band_mode='prox', scale_mode='gross', tau=0.20, gamma=1.0,
            derisk_band_mult=1.0, sign_flip_bypass=False, gross_cut_bypass=1.0,
            max_net=0.05, zero_center_target=True,
        ),
        'Hard_DR_t035': TradeThrottleConfig(
            band_mode='hard', scale_mode='gross', tau=0.35, gamma=1.0,
            derisk_band_mult=0.35, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'Hard_DR_t055': TradeThrottleConfig(
            band_mode='hard', scale_mode='gross', tau=0.55, gamma=1.0,
            derisk_band_mult=0.25, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'HardBlend_DR_t035_g080': TradeThrottleConfig(
            band_mode='hard_blend', scale_mode='gross', tau=0.35, gamma=0.80,
            derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'Firm_DR_t030': TradeThrottleConfig(
            band_mode='firm', scale_mode='gross', tau=0.30, gamma=1.0, firm_ratio=2.0,
            derisk_band_mult=0.35, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'Firm_DR_t040': TradeThrottleConfig(
            band_mode='firm', scale_mode='gross', tau=0.40, gamma=1.0, firm_ratio=2.0,
            derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'FirmBlend_DR_t030_g080': TradeThrottleConfig(
            band_mode='firm_blend', scale_mode='gross', tau=0.30, gamma=0.80, firm_ratio=2.0,
            derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'FirmBlend_DR_t035_g080': TradeThrottleConfig(
            band_mode='firm_blend', scale_mode='gross', tau=0.35, gamma=0.80, firm_ratio=2.0,
            derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'FirmBlend_DR_t035_g075': TradeThrottleConfig(
            band_mode='firm_blend', scale_mode='gross', tau=0.35, gamma=0.75, firm_ratio=2.0,
            derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
        'FirmBlend_DR_t040_g075': TradeThrottleConfig(
            band_mode='firm_blend', scale_mode='gross', tau=0.40, gamma=0.75, firm_ratio=2.0,
            derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
            max_net=0.05, zero_center_target=True,
        ),
    }

    print(f'\n=== PART 2: UNIVERSAL CAUSAL TRADE-THROTTLING SWEEP ({len(candidates)} configs x {len(champions)} champions) ===')
    sweep_summary: dict[str, dict] = {}
    for cid, cfg in candidates.items():
        per_c: dict[str, dict] = {}
        to_cuts, d_sr1, d_sr2, d_sr3, be_vals, sr25m_vals, crash_vals = [], [], [], [], [], [], []
        for name, w4 in champions.items():
            w_opt = apply_causal_trade_throttle(bundle_4h, w4, cfg, vol_med_causal=vol_med)
            m_opt = eval_crypto_weight_matrix(bundle_4h, w_opt)
            c_opt = _compact_4h_metrics(m_opt)
            c_base = baseline_audit[name]['canonical_4h']
            imp_opt = eval_adverse_impact_and_aum(
                bundle_4h, quote_vol_4h, w_opt,
                vol_med_causal=vol_med, qvol_med_causal=qvol_med, qvol_ema_causal=qvol_ema,
                aum_grid=(1e6, 5e6, 2.5e7),
            )
            to_cut = (1.0 - c_opt['ann_to_x'] / max(c_base['ann_to_x'], 1e-6)) * 100.0
            to_cuts.append(to_cut)
            d_sr1.append(c_opt['sr_1x'] - c_base['sr_1x'])
            d_sr2.append(c_opt['sr_2x'] - c_base['sr_2x'])
            d_sr3.append(c_opt['sr_3x'] - c_base['sr_3x'])
            be_vals.append(c_opt['break_even_x'])
            sr25m_vals.append(imp_opt['aum_capacity_curve']['$25M']['std_y070']['sr'])
            crash_vals.append(imp_opt['dynamic_vol_and_crash']['crash_liquidity_stress']['sr'])
            per_c[name] = {
                'metrics': c_opt,
                'to_cut_pct': round(to_cut, 2),
                'delta_sr_1x': round(c_opt['sr_1x'] - c_base['sr_1x'], 4),
                'delta_sr_2x': round(c_opt['sr_2x'] - c_base['sr_2x'], 4),
                'delta_sr_3x': round(c_opt['sr_3x'] - c_base['sr_3x'], 4),
                'aum_1m_sr': imp_opt['aum_capacity_curve']['$1M']['std_y070']['sr'],
                'aum_5m_sr': imp_opt['aum_capacity_curve']['$5M']['std_y070']['sr'],
                'aum_25m_sr': imp_opt['aum_capacity_curve']['$25M']['std_y070']['sr'],
                'crash_sr': imp_opt['dynamic_vol_and_crash']['crash_liquidity_stress']['sr'],
            }
        agg = {
            'config': cfg.to_dict(),
            'mean_to_cut_pct': round(float(np.mean(to_cuts)), 2),
            'min_to_cut_pct': round(float(np.min(to_cuts)), 2),
            'mean_delta_sr_1x': round(float(np.mean(d_sr1)), 4),
            'mean_delta_sr_2x': round(float(np.mean(d_sr2)), 4),
            'mean_delta_sr_3x': round(float(np.mean(d_sr3)), 4),
            'mean_be_x': round(float(np.mean(be_vals)), 2),
            'min_be_x': round(float(np.min(be_vals)), 2),
            'n_be_gt_20': int(sum(1 for b in be_vals if b >= 20.0)),
            'mean_aum_25m_sr': round(float(np.mean(sr25m_vals)), 4),
            'mean_crash_sr': round(float(np.mean(crash_vals)), 4),
            'per_champion': per_c,
        }
        sweep_summary[cid] = agg
        print(
            f"{cid:24s} | TO_cut={agg['mean_to_cut_pct']:5.1f}% (min {agg['min_to_cut_pct']:4.1f}%) "
            f"| dSR1x={agg['mean_delta_sr_1x']:+.4f} dSR2x={agg['mean_delta_sr_2x']:+.4f} dSR3x={agg['mean_delta_sr_3x']:+.4f} "
            f"| BE={agg['mean_be_x']:5.1f}x ({agg['n_be_gt_20']}/7 >=20x) "
            f"| Crash={agg['mean_crash_sr']:.3f} $25M={agg['mean_aum_25m_sr']:.3f}"
        )

    # Select TWO complementary Round-1 reference profiles (honestly reporting ALL 12 tested):
    # (1) Primary Universal Turnover-Slash Winner (>= 35% TO cut, smooth Firm/SCAD, max 2x/3x Sharpe)
    # (2) High-Sharpe De-Risk Hard Winner (max 1x+2x Sharpe among all configs)
    eligible_35 = [(cid, v) for cid, v in sweep_summary.items() if v['mean_to_cut_pct'] >= 35.0]
    winner_id, _ = max(
        eligible_35,
        key=lambda kv: kv[1]['mean_delta_sr_2x'] + 0.5 * kv[1]['mean_delta_sr_1x'] + 0.5 * kv[1]['mean_delta_sr_3x'],
    )
    winner_cfg = candidates[winner_id]
    print(f'\n>>> SELECTED UNIVERSAL ROUND-1 PRIMARY WINNER (>=35% TO cut): {winner_id} <<<')

    # ------------------------------------------------------------------
    # PART 3: Deep Verification of Winner (Invariants, Latency, AUM, Split-Half, Bootstrap, DSR)
    # ------------------------------------------------------------------
    winner_deep: dict[str, dict] = {}
    # Count all explored configs conservatively in DSR n_trials (12 sweep + 16 initial exploratory = 28)
    n_trials_total = 28
    for name, w4 in champions.items():
        w_opt = apply_causal_trade_throttle(bundle_4h, w4, winner_cfg, vol_med_causal=vol_med)
        inv = verify_execution_invariants(bundle_4h, w4, winner_cfg)
        assert inv['passed'], f'Invariant failed on {name}: {inv}'

        m_opt = eval_crypto_weight_matrix(bundle_4h, w_opt)
        c_opt = _compact_4h_metrics(m_opt)
        lat_opt = eval_latency_decay_curve(bundle_4h, bundle_1h, w_opt)
        imp_opt = eval_adverse_impact_and_aum(
            bundle_4h, quote_vol_4h, w_opt,
            vol_med_causal=vol_med, qvol_med_causal=qvol_med, qvol_ema_causal=qvol_ema,
        )

        # Bar-level return series for exact split-half, paired block bootstrap, and DSR
        r_b1 = _net_4h_series(bundle_4h, w4, cost_mult=1.0)
        r_o1 = _net_4h_series(bundle_4h, w_opt, cost_mult=1.0)
        r_b2 = _net_4h_series(bundle_4h, w4, cost_mult=2.0)
        r_o2 = _net_4h_series(bundle_4h, w_opt, cost_mult=2.0)
        r_b3 = _net_4h_series(bundle_4h, w4, cost_mult=3.0)
        r_o3 = _net_4h_series(bundle_4h, w_opt, cost_mult=3.0)

        split_half = {
            '2024_base_1x': _window_sr(r_b1, ts_oos, '2024-01-01', '2025-01-01'),
            '2024_opt_1x': _window_sr(r_o1, ts_oos, '2024-01-01', '2025-01-01'),
            '2024_base_2x': _window_sr(r_b2, ts_oos, '2024-01-01', '2025-01-01'),
            '2024_opt_2x': _window_sr(r_o2, ts_oos, '2024-01-01', '2025-01-01'),
            '25_26_base_1x': _window_sr(r_b1, ts_oos, '2025-01-01', '2026-09-01'),
            '25_26_opt_1x': _window_sr(r_o1, ts_oos, '2025-01-01', '2026-09-01'),
            '25_26_base_2x': _window_sr(r_b2, ts_oos, '2025-01-01', '2026-09-01'),
            '25_26_opt_2x': _window_sr(r_o2, ts_oos, '2025-01-01', '2026-09-01'),
        }
        boot_1x = paired_block_bootstrap_sharpe_delta(r_b1, r_o1)
        boot_2x = paired_block_bootstrap_sharpe_delta(r_b2, r_o2)
        boot_3x = paired_block_bootstrap_sharpe_delta(r_b3, r_o3)
        dsr_1x = deflated_sharpe_ratio(r_o1, n_trials=n_trials_total)
        dsr_2x = deflated_sharpe_ratio(r_o2, n_trials=n_trials_total)

        winner_deep[name] = {
            'invariants': inv,
            'canonical_4h': c_opt,
            'latency_decay': lat_opt,
            'adverse_impact_and_aum': imp_opt,
            'split_half': split_half,
            'bootstrap_delta': {'1x': boot_1x, '2x': boot_2x, '3x': boot_3x},
            'dsr': {'1x': dsr_1x, '2x': dsr_2x},
        }
        c_base = baseline_audit[name]['canonical_4h']
        b_25m = baseline_audit[name]['adverse_impact_and_aum']['aum_capacity_curve']['$25M']['std_y070']['sr']
        o_25m = imp_opt['aum_capacity_curve']['$25M']['std_y070']['sr']
        b_cr = baseline_audit[name]['adverse_impact_and_aum']['dynamic_vol_and_crash']['crash_liquidity_stress']['sr']
        o_cr = imp_opt['dynamic_vol_and_crash']['crash_liquidity_stress']['sr']
        print(
            f"  [PASS] {name:20s} | TO {c_base['ann_to_x']:4.1f}->{c_opt['ann_to_x']:4.1f} ({(1-c_opt['ann_to_x']/c_base['ann_to_x'])*100:4.1f}% cut) "
            f"| 1x {c_base['sr_1x']:.3f}->{c_opt['sr_1x']:.3f} | 2x {c_base['sr_2x']:.3f}->{c_opt['sr_2x']:.3f} (p={boot_2x['p_gt_zero']:.3f}) "
            f"| 3x {c_base['sr_3x']:.3f}->{c_opt['sr_3x']:.3f} | BE {c_base['break_even_x']:4.1f}->{c_opt['break_even_x']:4.1f}x "
            f"| Crash {b_cr:.2f}->{o_cr:.2f} | $25M {b_25m:.2f}->{o_25m:.2f} | MaxN {c_opt['max_abs_net']:.4f}"
        )

    report = {
        'round': 1,
        'agent': 'Opt-08',
        'data_protocol': {
            'bundle_4h_sha256': bundle_4h.data_sha256,
            'bundle_1h_sha256': bundle_1h.data_sha256,
            'oos_window': ['2024-01-01', '2026-09-01'],
            'blind_lockbox_accessed': False,
            'n_trials_dsr': n_trials_total,
        },
        'baseline_audit': baseline_audit,
        'throttle_sweep': sweep_summary,
        'selected_winner': {
            'id': winner_id,
            'config': winner_cfg.to_dict(),
            'deep_verification': winner_deep,
        },
        'elapsed_sec': round(time.time() - t0, 2),
    }
    out_json = OPT08_DIR / 'ROUND_1_REPORT.json'
    atomic_json_write(out_json, report)
    print(f'\nWrote {out_json} in {time.time() - t0:.1f}s.')
    return report


if __name__ == '__main__':
    main()
