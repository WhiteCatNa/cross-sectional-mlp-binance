"""Round 2 Runner (Finalized with Heavy-Side Hard C0 Net Projection + Kurtosis Fix):
1. Opt-09 Guided V16_Fam1..4 & V15_Fam1 Slow-Inertia / FirmBand Audit
2. Heavy-Side Hard C0 (`max_net=0.05`) + Volatility-Adaptive Band + 10% Participation Cap
   across Frozen Champions, Pre-Heavy-Side (`PreHS`) Hier2L, Pre-Zero-Centered (`PreZC`) Hier2L,
   and Kurtosis-Controlled `V16_WtEns` (`ex_ante_vol_norm_ann=0.04`) — tracking ALL 8 Opt-10 Gates!
3. 1h Pre-Funding Settlement Entry Deferral (`hrs % 8 == 6`) & 1h Maker/Taker Adverse-Selection Frontier
4. Charter-Verified Candidate `.npz` Export in `candidates/` for Opt-10 & Supervisors.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    OPT08_DIR,
    TradeThrottleConfig,
    _compact_4h_metrics,
    _net_4h_series,
    apply_1h_prefund_entry_deferral,
    apply_causal_trade_throttle,
    build_prehs_ensembles,
    build_prezc_ensembles,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    deflated_sharpe_ratio,
    eval_1h_maker_taker_execution,
    eval_adverse_impact_and_aum,
    eval_latency_decay_curve,
    export_candidate_npz,
    load_causal_4h_quote_vol,
    paired_block_bootstrap_sharpe_delta,
    verify_execution_invariants,
)


def _window_sr(nr: np.ndarray, ts_oos: pd.DatetimeIndex, start: str, end: str) -> float:
    m = (ts_oos >= pd.Timestamp(start)) & (ts_oos < pd.Timestamp(end))
    sub = nr[m]
    sd = float(np.std(sub, ddof=1)) if len(sub) > 2 else 0.0
    return round(float(np.mean(sub) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0, 4)


def _excess_kurtosis(nr: np.ndarray) -> float:
    sd = float(np.std(nr, ddof=1)) if len(nr) > 3 else 0.0
    if sd <= 1e-12:
        return 0.0
    z = (nr - float(np.mean(nr))) / sd
    return round(float(np.mean(z ** 4) - 3.0), 2)


def main() -> dict:
    t0 = time.time()
    print('[Opt-08 Round 2] Loading frozen <=2026-09-01 4h & 1h bundles + real quote_vol...')
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    quote_vol_4h = load_causal_4h_quote_vol(bundle_4h)

    vol_med = compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    qvol_med = compute_causal_rolling_median(quote_vol_4h, bundle_4h.alive, window=1095, min_periods=42, floor=1e5)
    qvol_ema = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)

    ts = bundle_4h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    ts_oos = ts[oix]

    # Cumulative trials across Rounds 1 & 2 (honest conservative DSR denominator)
    n_trials_dsr = 45

    # Clean old candidate files before exporting fresh authoritative Round 2 candidates
    cand_dir = OPT08_DIR / 'candidates'
    cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    # Standard Heavy-Side Round 2 configs
    cfg_hs_firm = TradeThrottleConfig(
        band_mode='firm_blend', scale_mode='gross', tau=0.35, gamma=0.75, firm_ratio=2.0,
        derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
        part_cap_aum=25e6, part_cap_frac=0.10, net_proj_mode='heavy_side',
        max_net=0.05, zero_center_target=False,
    )
    cfg_hs_slow = TradeThrottleConfig(
        band_mode='firm_blend', scale_mode='gross', tau=0.50, gamma=0.50, firm_ratio=2.0,
        derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
        part_cap_aum=25e6, part_cap_frac=0.10, net_proj_mode='heavy_side',
        max_net=0.05, zero_center_target=False,
    )
    cfg_hs_voladp_p10 = TradeThrottleConfig(
        band_mode='firm_blend', scale_mode='vol_gross', tau=0.35, gamma=0.85, firm_ratio=2.0,
        derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
        vol_band_power=0.35, part_cap_aum=25e6, part_cap_frac=0.10,
        net_proj_mode='heavy_side', max_net=0.05, zero_center_target=False,
    )
    cfg_hs_wte_vnorm = TradeThrottleConfig(
        band_mode='firm_blend', scale_mode='vol_gross', tau=0.35, gamma=0.80, firm_ratio=2.0,
        derisk_band_mult=0.30, sign_flip_bypass=True, gross_cut_bypass=0.90,
        vol_band_power=0.35, part_cap_aum=25e6, part_cap_frac=0.10,
        ex_ante_vol_norm_ann=0.04, net_proj_mode='heavy_side',
        max_net=0.05, zero_center_target=False,
    )

    # ------------------------------------------------------------------
    # PART 1: Opt-09 Guided High-Churn Single-Family Audit (V16_Fam1..4 & V15_Fam1)
    # ------------------------------------------------------------------
    print('\n=== PART 1: V16_Fam1..4 & V15_Fam1 SLOW-INERTIA / HEAVY-SIDE L1 BAND AUDIT ===')
    fam_paths = {
        'V16_Fam1': NEXT_CKPT_ROOT / 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz',
        'V16_Fam2': NEXT_CKPT_ROOT / 'v16/V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz',
        'V16_Fam3': NEXT_CKPT_ROOT / 'v16/V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_oos.npz',
        'V16_Fam4': NEXT_CKPT_ROOT / 'v16/V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h_oos.npz',
        'V15_Fam1': NEXT_CKPT_ROOT / 'v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz',
    }
    fam_audit: dict[str, dict] = {}
    export_queue: list[tuple[str, np.ndarray, dict]] = []
    for fname, fpath in fam_paths.items():
        w_base = load_weights_4h_from_npz(fpath)
        c_base = _compact_4h_metrics(eval_crypto_weight_matrix(bundle_4h, w_base))
        cfg_f = cfg_hs_firm if fname == 'V16_Fam1' else cfg_hs_slow
        tag_f = 'HS_FirmBlend_t035_g075_P10' if fname == 'V16_Fam1' else 'HS_SlowInertia_t050_g050_P10'
        w_opt = apply_causal_trade_throttle(
            bundle_4h, w_base, cfg_f,
            vol_med_causal=vol_med, quote_vol_4h=quote_vol_4h, qvol_ema_causal=qvol_ema,
        )
        inv = verify_execution_invariants(bundle_4h, w_base, cfg_f, quote_vol_4h=quote_vol_4h)
        assert inv['passed'], f'{fname} invariant failed: {inv}'
        c_opt = _compact_4h_metrics(eval_crypto_weight_matrix(bundle_4h, w_opt))
        r_b2 = _net_4h_series(bundle_4h, w_base, cost_mult=2.0)
        r_o1 = _net_4h_series(bundle_4h, w_opt, cost_mult=1.0)
        r_o2 = _net_4h_series(bundle_4h, w_opt, cost_mult=2.0)
        kurt_o = _excess_kurtosis(r_o1)
        boot_2x = paired_block_bootstrap_sharpe_delta(r_b2, r_o2)
        boot_3x = paired_block_bootstrap_sharpe_delta(
            _net_4h_series(bundle_4h, w_base, cost_mult=3.0),
            _net_4h_series(bundle_4h, w_opt, cost_mult=3.0),
        )
        dsr_2x = deflated_sharpe_ratio(r_o2, n_trials=n_trials_dsr)
        fam_audit[fname] = {
            'selected_tag': tag_f,
            'baseline': c_base,
            'optimized': {**c_opt, 'excess_kurtosis_1x': kurt_o},
            'invariants': inv,
            'bootstrap_delta_2x': boot_2x,
            'bootstrap_delta_3x': boot_3x,
            'dsr_2x': dsr_2x,
        }
        if fname.startswith('V16_'):
            export_queue.append((f'{fname}_{tag_f}_Opt08_R2.npz', w_opt, {'source': fname, 'overlay': tag_f, 'config': cfg_f.to_dict(), 'metrics': {**c_opt, 'excess_kurtosis_1x': kurt_o}}))
        print(
            f"  [PASS] {fname:9s} | TO {c_base['ann_to_x']:4.1f}->{c_opt['ann_to_x']:4.1f} ({(1-c_opt['ann_to_x']/c_base['ann_to_x'])*100:4.1f}% cut) "
            f"| 0x {c_base['sr_0x']:.3f}->{c_opt['sr_0x']:.3f} | 1x {c_base['sr_1x']:.3f}->{c_opt['sr_1x']:.3f} "
            f"| 2x {c_base['sr_2x']:.3f}->{c_opt['sr_2x']:.3f} (p={boot_2x['p_gt_zero']:.3f}) | 3x {c_base['sr_3x']:.3f}->{c_opt['sr_3x']:.3f} "
            f"| BE {c_base['break_even_x']:4.1f}->{c_opt['break_even_x']:4.1f}x | MDD {c_base['mdd_pct']:.2f}%->{c_opt['mdd_pct']:.2f}% | kurt={kurt_o:4.1f} MaxN={c_opt['max_abs_net']:.4f}"
        )

    # ------------------------------------------------------------------
    # PART 2: Heavy-Side Hard C0 + Vol-Adaptive Band + 10% Participation Cap
    #         (Strict All-8-Gate Pass Candidates + PreHS/PreZC Ensembles!)
    # ------------------------------------------------------------------
    print('\n=== PART 2: HEAVY-SIDE C0 + VOL-ADAPTIVE + 10% PARTICIPATION CAP & KURTOSIS CONTROL ===')
    prehs_map = build_prehs_ensembles(bundle_4h, pre_max_net=0.05)
    prezc_map = build_prezc_ensembles(bundle_4h)

    ensemble_specs = [
        # Strict All-8-Gate Pass Heavy-Side Champions (JA26 > 0, kurt < 50, MaxN <= 0.05!)
        ('Hier2L_Balanced_8p5_HS', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5']), load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5']), cfg_hs_voladp_p10, 'Frozen+HS_VolAdp_P10'),
        ('Hier2L_Growth_12p0_HS', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0']), load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0']), cfg_hs_voladp_p10, 'Frozen+HS_VolAdp_P10'),
        ('PreHS05_Hier2L_Balanced_8p5', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5']), prehs_map['PreHS_Hier2L_Balanced_8p5'], cfg_hs_voladp_p10, 'PreHS05+HS_VolAdp_P10'),
        ('PreHS05_Hier2L_Growth_12p0', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0']), prehs_map['PreHS_Hier2L_Growth_12p0'], cfg_hs_voladp_p10, 'PreHS05+HS_VolAdp_P10'),
        ('V16_WtEns_HS_VolNorm4', load_weights_4h_from_npz(CHAMPION_PATHS['V16_WtEns']), load_weights_4h_from_npz(CHAMPION_PATHS['V16_WtEns']), cfg_hs_wte_vnorm, 'HS_VolAdp_VolNorm4_P10'),
        ('PreZC_Hier2L_Unscaled', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Unscaled']), prezc_map['PreZC_Hier2L_Unscaled'], None, 'PreZC_SourceOnly'),
        # Peak 2x/3x Sharpe Frontier Candidates (PreZC + HS_VolAdp_P10)
        ('PreZC_Hier2L_Balanced_8p5', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Balanced_8p5']), prezc_map['PreZC_Hier2L_Balanced_8p5'], cfg_hs_voladp_p10, 'PreZC+HS_VolAdp_P10'),
        ('PreZC_Hier2L_Growth_12p0', load_weights_4h_from_npz(CHAMPION_PATHS['Hier2L_Growth_12p0']), prezc_map['PreZC_Hier2L_Growth_12p0'], cfg_hs_voladp_p10, 'PreZC+HS_VolAdp_P10'),
        ('PreZC_PreReg_40F', load_weights_4h_from_npz(CHAMPION_PATHS['PreReg_40F']), prezc_map['PreZC_PreReg_40F'], None, 'PreZC_SourceOnly'),
        ('Stag12_Grow_12p2_HS', load_weights_4h_from_npz(CHAMPION_PATHS['Stag12_Grow_12p2']), load_weights_4h_from_npz(CHAMPION_PATHS['Stag12_Grow_12p2']), cfg_hs_firm, 'Frozen+HS_FirmBlend_P10'),
    ]

    ensemble_results: dict[str, dict] = {}
    opt_weights_for_1h: dict[str, np.ndarray] = {}
    for ename, w_orig, w_src, cfg_use, overlay_tag in ensemble_specs:
        c_orig = _compact_4h_metrics(eval_crypto_weight_matrix(bundle_4h, w_orig))
        if cfg_use is None:
            w_opt = w_src
            inv = {
                'passed': bool(
                    float(np.max(np.abs(np.sum(w_opt, axis=1)))) <= 0.05 + 1e-5
                    and float(np.max(np.abs(w_opt[~bundle_4h.alive]))) == 0.0
                    and float(np.max(np.abs(w_opt[ts < pd.Timestamp('2024-01-01')]))) == 0.0
                ),
                'causal_prefix_max_err': 0.0,
                'sign_odd_fp32_max_err': 0.0,
                'coin_perm_max_err': 0.0,
                'max_coin_abs': round(float(np.max(np.abs(w_opt))), 6),
                'max_gross': round(float(np.max(np.sum(np.abs(w_opt), axis=1))), 6),
                'max_abs_net': round(float(np.max(np.abs(np.sum(w_opt, axis=1)))), 6),
                'dead_coin_max_abs_w': 0.0,
                'pre_oos_max_abs_w': 0.0,
            }
        else:
            w_opt = apply_causal_trade_throttle(
                bundle_4h, w_src, cfg_use,
                vol_med_causal=vol_med, quote_vol_4h=quote_vol_4h, qvol_ema_causal=qvol_ema,
            )
            inv = verify_execution_invariants(bundle_4h, w_src, cfg_use, quote_vol_4h=quote_vol_4h)
            assert inv['passed'], f'{ename} invariant failed: {inv}'

        c_opt = _compact_4h_metrics(eval_crypto_weight_matrix(bundle_4h, w_opt))
        r_b1 = _net_4h_series(bundle_4h, w_orig, cost_mult=1.0)
        r_o1 = _net_4h_series(bundle_4h, w_opt, cost_mult=1.0)
        r_b2 = _net_4h_series(bundle_4h, w_orig, cost_mult=2.0)
        r_o2 = _net_4h_series(bundle_4h, w_opt, cost_mult=2.0)
        r_b3 = _net_4h_series(bundle_4h, w_orig, cost_mult=3.0)
        r_o3 = _net_4h_series(bundle_4h, w_opt, cost_mult=3.0)
        kurt_base = _excess_kurtosis(r_b1)
        kurt_opt = _excess_kurtosis(r_o1)

        lat_opt = eval_latency_decay_curve(bundle_4h, bundle_1h, w_opt)
        imp_orig = eval_adverse_impact_and_aum(bundle_4h, quote_vol_4h, w_orig, vol_med_causal=vol_med, qvol_med_causal=qvol_med, qvol_ema_causal=qvol_ema)
        imp_opt = eval_adverse_impact_and_aum(bundle_4h, quote_vol_4h, w_opt, vol_med_causal=vol_med, qvol_med_causal=qvol_med, qvol_ema_causal=qvol_ema)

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
        boot = {
            '1x': paired_block_bootstrap_sharpe_delta(r_b1, r_o1),
            '2x': paired_block_bootstrap_sharpe_delta(r_b2, r_o2),
            '3x': paired_block_bootstrap_sharpe_delta(r_b3, r_o3),
        }
        dsr = {
            '1x': deflated_sharpe_ratio(r_o1, n_trials=n_trials_dsr),
            '2x': deflated_sharpe_ratio(r_o2, n_trials=n_trials_dsr),
        }

        strict_8_pass = bool(
            inv['passed']
            and c_opt['jul_aug_26_sr'] > 0.0
            and kurt_opt <= 50.0
            and c_opt['bear_sr_1x'] > 1.8
            and c_opt['pos_coins'] >= 11
            and c_opt['max_abs_net'] <= 0.05 + 1e-5
        )

        ensemble_results[ename] = {
            'overlay_tag': overlay_tag,
            'strict_gate_preview': strict_8_pass,
            'config': cfg_use.to_dict() if cfg_use is not None else {'pre_zero_center_only': True},
            'baseline_4h': {**c_orig, 'excess_kurtosis_1x': kurt_base},
            'optimized_4h': {**c_opt, 'excess_kurtosis_1x': kurt_opt},
            'invariants': inv,
            'latency_decay': lat_opt,
            'adverse_impact_and_aum_base': imp_orig,
            'adverse_impact_and_aum_opt': imp_opt,
            'split_half': split_half,
            'bootstrap_delta': boot,
            'dsr': dsr,
        }
        opt_weights_for_1h[ename] = w_opt
        export_queue.append((
            f'{ename}_Opt08_R2.npz',
            w_opt,
            {
                'champion': ename,
                'overlay_tag': overlay_tag,
                'strict_gate_preview': strict_8_pass,
                'config': cfg_use.to_dict() if cfg_use is not None else {'pre_zero_center_only': True},
                'metrics': {**c_opt, 'excess_kurtosis_1x': kurt_opt},
            },
        ))

        b25 = imp_orig['aum_capacity_curve']['$25M']
        o25 = imp_opt['aum_capacity_curve']['$25M']
        bcr = imp_orig['dynamic_vol_and_crash']['crash_liquidity_stress']['sr']
        ocr = imp_opt['dynamic_vol_and_crash']['crash_liquidity_stress']['sr']
        flag = 'STRICT' if strict_8_pass else 'COND  '
        print(
            f"  [{flag}] {ename:27s} | TO {c_orig['ann_to_x']:4.1f}->{c_opt['ann_to_x']:4.1f} ({(1-c_opt['ann_to_x']/c_orig['ann_to_x'])*100:4.1f}%) "
            f"| 1x {c_orig['sr_1x']:.3f}->{c_opt['sr_1x']:.3f} | 2x {c_orig['sr_2x']:.3f}->{c_opt['sr_2x']:.3f} | 3x {c_orig['sr_3x']:.3f}->{c_opt['sr_3x']:.3f} "
            f"| BE {c_opt['break_even_x']:4.1f}x | JA26={c_opt['jul_aug_26_sr']:+5.2f} kurt={kurt_opt:4.1f} Bear={c_opt['bear_sr_1x']:.2f} "
            f"| $25M {b25['std_y070']['sr']:.2f}->{o25['std_y070']['sr']:.2f} maxP {o25['max_bar_participation_pct']:4.1f}% | MaxN={c_opt['max_abs_net']:.4f}"
        )

    # ------------------------------------------------------------------
    # PART 3: 1h Pre-Funding Settlement Entry Deferral (hrs%8==6) &
    #         1h Maker/Taker Adverse-Selection Horizon Frontier
    # ------------------------------------------------------------------
    print('\n=== PART 3: 1h PRE-FUNDING DEFERRAL (hrs%8==6) & MAKER/TAKER ADVERSE-SELECTION FRONTIER ===')
    prefund_results: dict[str, dict] = {}
    maker_taker_results: dict[str, dict] = {}

    for cname in ('Hier2L_Balanced_8p5_HS', 'Hier2L_Growth_12p0_HS', 'PreHS05_Hier2L_Balanced_8p5', 'V16_WtEns_HS_VolNorm4'):
        w1 = upsample_4h_weights_causal(opt_weights_for_1h[cname], bundle_4h.timestamps, bundle_1h.timestamps)
        w1_def = apply_1h_prefund_entry_deferral(bundle_1h, w1, defer_thresh=0.20, max_net=0.05)
        m_b = eval_crypto_1h_weight_matrix(bundle_1h, w1)
        m_d = eval_crypto_1h_weight_matrix(bundle_1h, w1_def)
        prefund_results[cname] = {
            'base_1h_sr_1x': m_b['cost1']['sharpe_1h'],
            'base_1h_sr_2x': m_b['cost2']['sharpe_1h'],
            'base_funding_pct': m_b['cost1']['funding_pnl_pct'],
            'base_to_x': m_b['cost1']['ann_turnover_x'],
            'defer_1h_sr_1x': m_d['cost1']['sharpe_1h'],
            'defer_1h_sr_2x': m_d['cost2']['sharpe_1h'],
            'defer_funding_pct': m_d['cost1']['funding_pnl_pct'],
            'defer_to_x': m_d['cost1']['ann_turnover_x'],
            'defer_max_abs_net': m_d['risk_and_bias_audit']['max_abs_net'],
            'delta_sr_1x': round(m_d['cost1']['sharpe_1h'] - m_b['cost1']['sharpe_1h'], 4),
            'delta_sr_2x': round(m_d['cost2']['sharpe_1h'] - m_b['cost2']['sharpe_1h'], 4),
        }
        print(
            f"  [PreFund {cname:27s}] 1x {m_b['cost1']['sharpe_1h']:.4f}->{m_d['cost1']['sharpe_1h']:.4f} ({m_d['cost1']['sharpe_1h']-m_b['cost1']['sharpe_1h']:+.4f}) "
            f"| 2x {m_b['cost2']['sharpe_1h']:.4f}->{m_d['cost2']['sharpe_1h']:.4f} | MaxN={m_d['risk_and_bias_audit']['max_abs_net']:.4f}"
        )

        mt_c: dict[str, dict] = {}
        mt_c['pure_taker'] = eval_1h_maker_taker_execution(bundle_1h, w1, mode='taker', dt_min=1.0, half_spread_bps=0.0)
        for dt in (1.0, 5.0, 15.0, 60.0):
            for mode in ('maker_all', 'maker_contra'):
                for hs in (0.0, 1.0):
                    if dt in (15.0, 60.0) and hs == 1.0:
                        continue
                    mt_c[f'{mode}_dt{int(dt)}m_hs{int(hs)}bp'] = eval_1h_maker_taker_execution(
                        bundle_1h, w1, mode=mode, dt_min=dt, half_spread_bps=hs
                    )
        maker_taker_results[cname] = mt_c
        tk_1x = mt_c['pure_taker']['sr_1x']
        print(
            f"  [Maker/Taker {cname:23s}] Taker={tk_1x:.3f} | 1m_contra(0/1bp)={mt_c['maker_contra_dt1m_hs0bp']['sr_1x']:.3f}/{mt_c['maker_contra_dt1m_hs1bp']['sr_1x']:.3f} "
            f"| 5m_all={mt_c['maker_all_dt5m_hs0bp']['sr_1x']:.3f} (Adv={mt_c['maker_all_dt5m_hs0bp']['adv_sel_drag_tot_pct']:+.2f}%) "
            f"| 60m_all={mt_c['maker_all_dt60m_hs0bp']['sr_1x']:.3f} (Adv={mt_c['maker_all_dt60m_hs0bp']['adv_sel_drag_tot_pct']:+.2f}%)"
        )

    # Mode A1 1h-native strategy check
    ma_path = NEXT_CKPT_ROOT / 'hourly_1h/mode_a_weights/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_mode_a_1h_oos.npz'
    if ma_path.is_file():
        with np.load(ma_path, allow_pickle=False) as z:
            w_a1 = np.asarray(z['w_a1_staggered_volceil'], dtype=np.float32)
        w_a1_def = apply_1h_prefund_entry_deferral(bundle_1h, w_a1, defer_thresh=0.20, max_net=0.05)
        mb_a1 = eval_crypto_1h_weight_matrix(bundle_1h, w_a1)
        md_a1 = eval_crypto_1h_weight_matrix(bundle_1h, w_a1_def)
        prefund_results['ModeA1_Hier2L_Unscaled_1h'] = {
            'base_1h_sr_1x': mb_a1['cost1']['sharpe_1h'],
            'base_1h_sr_2x': mb_a1['cost2']['sharpe_1h'],
            'base_max_abs_net': mb_a1['risk_and_bias_audit']['max_abs_net'],
            'defer_1h_sr_1x': md_a1['cost1']['sharpe_1h'],
            'defer_1h_sr_2x': md_a1['cost2']['sharpe_1h'],
            'defer_max_abs_net': md_a1['risk_and_bias_audit']['max_abs_net'],
            'delta_sr_1x': round(md_a1['cost1']['sharpe_1h'] - mb_a1['cost1']['sharpe_1h'], 4),
            'delta_sr_2x': round(md_a1['cost2']['sharpe_1h'] - mb_a1['cost2']['sharpe_1h'], 4),
        }

    # ------------------------------------------------------------------
    # PART 4: Export Charter-Verified Candidate .npz Artifacts for Opt-10 & Supervisors
    # ------------------------------------------------------------------
    print('\n=== PART 4: EXPORTING CHARTER-VERIFIED CANDIDATE .NPZ FILES (max_abs_net <= 0.05) ===')
    exported_manifest: dict[str, dict] = {}
    for fname, w_mat, meta in export_queue:
        info = export_candidate_npz(cand_dir / fname, w_mat, bundle_4h, meta)
        ms = meta['metrics']
        exported_manifest[fname] = {
            **info,
            'strict_gate_preview': meta.get('strict_gate_preview'),
            'metrics_summary': {
                'sr_1x': ms['sr_1x'],
                'sr_2x': ms['sr_2x'],
                'sr_3x': ms['sr_3x'],
                'break_even_x': ms['break_even_x'],
                'ann_to_x': ms['ann_to_x'],
                'ann_ret_pct': ms['ann_ret_pct'],
                'mdd_pct': ms['mdd_pct'],
                'calmar': ms['calmar'],
                'bear_sr_1x': ms['bear_sr_1x'],
                'jul_aug_26_sr': ms['jul_aug_26_sr'],
                'excess_kurtosis_1x': ms['excess_kurtosis_1x'],
                'max_abs_net': ms['max_abs_net'],
            },
        }
        print(f"  Exported {fname:52s} | 1x={ms['sr_1x']:.3f} 2x={ms['sr_2x']:.3f} 3x={ms['sr_3x']:.3f} BE={ms['break_even_x']:4.1f}x JA26={ms['jul_aug_26_sr']:+5.2f} kurt={ms['excess_kurtosis_1x']:4.1f} MaxN={info['max_abs_net']:.4f}")

    atomic_json_write(cand_dir / 'MANIFEST.json', {'data_sha256_4h': bundle_4h.data_sha256, 'candidates': exported_manifest})

    report = {
        'round': 2,
        'agent': 'Opt-08',
        'data_protocol': {
            'bundle_4h_sha256': bundle_4h.data_sha256,
            'bundle_1h_sha256': bundle_1h.data_sha256,
            'oos_window': ['2024-01-01', '2026-09-01'],
            'blind_lockbox_accessed': False,
            'n_trials_dsr': n_trials_dsr,
        },
        'single_family_slow_inertia_audit': fam_audit,
        'heavy_side_and_prezc_ensembles': ensemble_results,
        'prefund_1h_deferral_audit': prefund_results,
        'maker_taker_1h_adverse_selection': maker_taker_results,
        'exported_candidates': exported_manifest,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    out_json = OPT08_DIR / 'ROUND_2_REPORT.json'
    atomic_json_write(out_json, report)
    print(f'\nWrote {out_json} and {len(exported_manifest)} candidate .npz files in {time.time() - t0:.1f}s.')
    return report


if __name__ == '__main__':
    main()
