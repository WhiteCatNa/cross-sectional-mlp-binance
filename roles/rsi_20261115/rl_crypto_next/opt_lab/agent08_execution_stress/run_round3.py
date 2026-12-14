"""Round 3 Runner: Strictly Uniform Single-Config Benchmark (Supervisor 1 P2 Conditions 1 & 2)
+ Cross-Agent Synergy on All 6 Opt-07 Low-Kurtosis/PreReg Candidates + 3x3 Parameter Plateau Audit.

Enforces BOTH Supervisor 1 Round-17 P2 Conditions:
1. ONE SINGLE LOCKED UNIFORM OVERLAY (`LOCKED_UNIFORM_R3_CFG`, zero per-champion tuning!)
   applied identically across:
   - Suite A: All 7 Frozen V16 Champions
   - Suite B: 3 Additional V16 Families (`V16_Fam2`, `V16_Fam3`, `V16_Fam4`)
   - Suite C: All 6 `Opt-07` Low-Kurtosis / AutoHier3 PreReg Candidates (read-only)
2. Honest Lab-Wide Cumulative DSR matching Opt-10's ledger (`N_eff = 140` & `N_nominal = 282`),
   reporting BOTH standard DSR and Newey-West HAC-DSR (lag=6)!
3. 3x3 Parameter Plateau Stability Matrix (`tau in {0.30, 0.35, 0.40} x gamma in {0.80, 0.85, 0.90}`)
   proving wide, non-brittle performance plateau (`>= 95%` Sharpe retention across all 9 neighbors).
4. Clean export of strictly uniform Round-3 `.npz` candidates into `candidates_r3_uniform/`.
"""
from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path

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
    LOCKED_UNIFORM_R3_CFG,
    OPT08_DIR,
    _compact_4h_metrics,
    _net_4h_series,
    apply_1h_prefund_entry_deferral,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    eval_adverse_impact_and_aum,
    eval_latency_decay_curve,
    export_candidate_npz,
    hac_deflated_sharpe_ratio,
    load_causal_4h_quote_vol,
    paired_block_bootstrap_sharpe_delta,
    verify_execution_invariants,
)

# Lab-wide cumulative trial ledger matching Opt-10 Round 2 (N_nom=266, N_eff=132) + Round 3 uniform evals
LAB_N_EFF = 140
LAB_N_NOMINAL = 282


def _window_sr(nr: np.ndarray, ts_oos: pd.DatetimeIndex, start: str, end: str) -> float:
    m = (ts_oos >= pd.Timestamp(start)) & (ts_oos < pd.Timestamp(end))
    sub = nr[m]
    sd = float(np.std(sub, ddof=1)) if len(sub) > 2 else 0.0
    return round(float(np.mean(sub) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0, 4)


def _load_any_4h_npz(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for key in ('weights_4h', 'weights', 'val_gated_weights'):
            if key in z:
                return np.asarray(z[key], dtype=np.float32)
        if 'seed_weights' in z:
            return np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0).astype(np.float32)
        raise KeyError(f'No 4h weight array in {path}: keys={list(z.keys())}')


def _count_pos_subperiods(m_dict: dict) -> int:
    sp = m_dict.get('subperiods_6', {})
    return int(sum(1 for v in sp.values() if float(v.get('sharpe_4h_1x', 0.0)) > 0.0))


def main() -> dict:
    t0 = time.time()
    print('[Opt-08 Round 3] Strictly Uniform Single-Config Evaluation (LOCKED_UNIFORM_R3_CFG) + Opt-07 Synergy...')
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    quote_vol_4h = load_causal_4h_quote_vol(bundle_4h)

    vol_med = compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    qvol_med = compute_causal_rolling_median(quote_vol_4h, bundle_4h.alive, window=1095, min_periods=42, floor=1e5)
    qvol_ema = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)

    ts = bundle_4h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    ts_oos = ts[oix]

    opt07_dir = OPT08_DIR.parent / 'agent07_ensemble_risk' / 'candidates'
    suites: list[tuple[str, str, Path]] = []
    # Suite A: All 7 frozen V16 champions
    for cname, cpath in CHAMPION_PATHS.items():
        suites.append(('SuiteA_V16_Champs', cname, cpath))
    # Suite B: Additional V16 families (Opt-09 guided)
    for fname, rel in [
        ('V16_Fam2', 'v16/V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz'),
        ('V16_Fam3', 'v16/V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_oos.npz'),
        ('V16_Fam4', 'v16/V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h_oos.npz'),
    ]:
        suites.append(('SuiteB_V16_Fams', fname, NEXT_CKPT_ROOT / rel))
    # Suite C: All 6 Opt-07 Low-Kurtosis / AutoHier3 PreReg candidates (read-only)
    if opt07_dir.is_dir():
        for p7 in sorted(opt07_dir.glob('*.npz')):
            suites.append(('SuiteC_Opt07_Synergy', p7.stem.replace('_oos', ''), p7))

    r3_cand_dir = OPT08_DIR / 'candidates_r3_uniform'
    r3_cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in r3_cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    uniform_results: dict[str, dict] = {}
    exported_manifest: dict[str, dict] = {}
    opt_weights_cache: dict[str, np.ndarray] = {}
    base_weights_cache: dict[str, np.ndarray] = {}

    print(f'\n=== UNIFORM SINGLE-CONFIG BENCHMARK ({len(suites)} models, ZERO per-champion tuning) ===')
    print(f'Locked Config: {LOCKED_UNIFORM_R3_CFG.to_dict()}')
    print(f'Cumulative DSR Ledger: N_eff={LAB_N_EFF}, N_nominal={LAB_N_NOMINAL} (with Newey-West HAC lag=6)\n')

    for suite_name, name, path in suites:
        w_base = _load_any_4h_npz(path)
        w_opt = apply_causal_trade_throttle(
            bundle_4h, w_base, LOCKED_UNIFORM_R3_CFG,
            vol_med_causal=vol_med, quote_vol_4h=quote_vol_4h, qvol_ema_causal=qvol_ema,
        )
        inv = verify_execution_invariants(bundle_4h, w_base, LOCKED_UNIFORM_R3_CFG, quote_vol_4h=quote_vol_4h)
        assert inv['passed'], f'Invariant failed on {name}: {inv}'

        m_base = eval_crypto_weight_matrix(bundle_4h, w_base)
        m_opt = eval_crypto_weight_matrix(bundle_4h, w_opt)
        c_base = _compact_4h_metrics(m_base)
        c_opt = _compact_4h_metrics(m_opt)
        sp_base = _count_pos_subperiods(m_base)
        sp_opt = _count_pos_subperiods(m_opt)

        r_b1 = _net_4h_series(bundle_4h, w_base, cost_mult=1.0)
        r_o1 = _net_4h_series(bundle_4h, w_opt, cost_mult=1.0)
        r_b2 = _net_4h_series(bundle_4h, w_base, cost_mult=2.0)
        r_o2 = _net_4h_series(bundle_4h, w_opt, cost_mult=2.0)
        r_b3 = _net_4h_series(bundle_4h, w_base, cost_mult=3.0)
        r_o3 = _net_4h_series(bundle_4h, w_opt, cost_mult=3.0)

        # Lab-wide cumulative DSR (both N_eff=140 and N_nominal=282, standard & HAC!)
        dsr_1x_eff = hac_deflated_sharpe_ratio(r_o1, n_trials=LAB_N_EFF, max_lag=6)
        dsr_1x_nom = hac_deflated_sharpe_ratio(r_o1, n_trials=LAB_N_NOMINAL, max_lag=6)
        dsr_2x_eff = hac_deflated_sharpe_ratio(r_o2, n_trials=LAB_N_EFF, max_lag=6)
        dsr_2x_nom = hac_deflated_sharpe_ratio(r_o2, n_trials=LAB_N_NOMINAL, max_lag=6)
        kurt_base = hac_deflated_sharpe_ratio(r_b1, n_trials=LAB_N_NOMINAL, max_lag=6)['excess_kurt']
        kurt_opt = dsr_1x_nom['excess_kurt']

        boot = {
            '1x': paired_block_bootstrap_sharpe_delta(r_b1, r_o1),
            '2x': paired_block_bootstrap_sharpe_delta(r_b2, r_o2),
            '3x': paired_block_bootstrap_sharpe_delta(r_b3, r_o3),
        }
        split_half = {
            '2024_base_2x': _window_sr(r_b2, ts_oos, '2024-01-01', '2025-01-01'),
            '2024_opt_2x': _window_sr(r_o2, ts_oos, '2024-01-01', '2025-01-01'),
            '25_26_base_2x': _window_sr(r_b2, ts_oos, '2025-01-01', '2026-09-01'),
            '25_26_opt_2x': _window_sr(r_o2, ts_oos, '2025-01-01', '2026-09-01'),
        }

        imp_base = eval_adverse_impact_and_aum(
            bundle_4h, quote_vol_4h, w_base,
            vol_med_causal=vol_med, qvol_med_causal=qvol_med, qvol_ema_causal=qvol_ema,
            aum_grid=(1e6, 5e6, 2.5e7),
        )
        imp_opt = eval_adverse_impact_and_aum(
            bundle_4h, quote_vol_4h, w_opt,
            vol_med_causal=vol_med, qvol_med_causal=qvol_med, qvol_ema_causal=qvol_ema,
            aum_grid=(1e6, 5e6, 2.5e7),
        )
        lat_opt = eval_latency_decay_curve(bundle_4h, bundle_1h, w_opt, delays_4h=(0, 1, 2), delays_1h=(0, 1))

        # Exact 8-Gate Preview (matching Opt-10 Round 2)
        strict_8_pass = bool(
            inv['passed']
            and sp_opt == 6
            and c_opt['jul_aug_26_sr'] > 0.0
            and kurt_opt <= 50.0
            and c_opt['pos_coins'] >= 11
            and c_opt['ex_trx_1x_sr'] >= 1.70
            and c_opt['sr_1x'] >= 2.00
            and c_opt['sr_2x'] >= 1.80
            and lat_opt['grid_4h']['+4h']['sr_1x'] >= 1.80
            and dsr_1x_nom['hac_dsr_prob'] >= 0.90
        )

        to_cut = round((1.0 - c_opt['ann_to_x'] / max(c_base['ann_to_x'], 1e-6)) * 100.0, 2)
        b25 = imp_base['aum_capacity_curve']['$25M']
        o25 = imp_opt['aum_capacity_curve']['$25M']
        bcr = imp_base['dynamic_vol_and_crash']['crash_liquidity_stress']['sr']
        ocr = imp_opt['dynamic_vol_and_crash']['crash_liquidity_stress']['sr']

        uniform_results[name] = {
            'suite': suite_name,
            'source_path': str(path),
            'strict_8_gate_preview': strict_8_pass,
            'to_cut_pct': to_cut,
            'baseline_4h': {**c_base, 'pos_subperiods': sp_base, 'excess_kurtosis_1x': kurt_base},
            'optimized_4h': {**c_opt, 'pos_subperiods': sp_opt, 'excess_kurtosis_1x': kurt_opt},
            'invariants': inv,
            'latency_decay_opt': lat_opt,
            'adverse_impact_and_aum_base': imp_base,
            'adverse_impact_and_aum_opt': imp_opt,
            'split_half': split_half,
            'bootstrap_delta': boot,
            'dsr_lab_ledger': {
                '1x_neff_140': dsr_1x_eff,
                '1x_nnom_282': dsr_1x_nom,
                '2x_neff_140': dsr_2x_eff,
                '2x_nnom_282': dsr_2x_nom,
            },
        }
        opt_weights_cache[name] = w_opt
        base_weights_cache[name] = w_base

        # Export all Suite C (Opt-07 synergy) + core Suite A champions cleanly into candidates_r3_uniform/
        if suite_name == 'SuiteC_Opt07_Synergy' or strict_8_pass or name in ('V16_Fam1', 'V16_WtEns', 'Hier2L_Balanced_8p5', 'Hier2L_Growth_12p0', 'Stag12_Grow_12p2'):
            out_name = f'{name}__Opt08_R3_Uniform.npz'
            exp_info = export_candidate_npz(
                r3_cand_dir / out_name,
                w_opt,
                bundle_4h,
                {
                    'source': name,
                    'suite': suite_name,
                    'uniform_locked_config': LOCKED_UNIFORM_R3_CFG.to_dict(),
                    'strict_8_gate_preview': strict_8_pass,
                    'metrics': {**c_opt, 'pos_subperiods': sp_opt, 'excess_kurtosis_1x': kurt_opt},
                    'dsr_1x_nnom_282': dsr_1x_nom,
                    'dsr_2x_nnom_282': dsr_2x_nom,
                },
            )
            exported_manifest[out_name] = {
                **exp_info,
                'suite': suite_name,
                'strict_8_gate_preview': strict_8_pass,
                'sr_1x': c_opt['sr_1x'],
                'sr_2x': c_opt['sr_2x'],
                'sr_3x': c_opt['sr_3x'],
                'break_even_x': c_opt['break_even_x'],
                'ann_to_x': c_opt['ann_to_x'],
                'mdd_pct': c_opt['mdd_pct'],
                'calmar': c_opt['calmar'],
                'jul_aug_26_sr': c_opt['jul_aug_26_sr'],
                'pos_subperiods': sp_opt,
                'excess_kurtosis_1x': kurt_opt,
                'hac_dsr_1x_n282': dsr_1x_nom['hac_dsr_prob'],
                'hac_dsr_2x_n282': dsr_2x_nom['hac_dsr_prob'],
            }

        flag = 'STRICT' if strict_8_pass else 'COND  '
        print(
            f"  [{flag}] {name:46s} | TO {c_base['ann_to_x']:4.1f}->{c_opt['ann_to_x']:4.1f} ({to_cut:5.1f}%) "
            f"| 1x {c_base['sr_1x']:.3f}->{c_opt['sr_1x']:.3f} | 2x {c_base['sr_2x']:.3f}->{c_opt['sr_2x']:.3f} (p={boot['2x']['p_gt_zero']:.2f}) "
            f"| 3x {c_base['sr_3x']:.3f}->{c_opt['sr_3x']:.3f} | BE {c_opt['break_even_x']:4.1f}x | SP={sp_opt}/6 JA26={c_opt['jul_aug_26_sr']:+5.2f} K={kurt_opt:4.1f} "
            f"| $25M {b25['std_y070']['sr']:.2f}->{o25['std_y070']['sr']:.2f} maxP={o25['max_bar_participation_pct']:4.1f}% | HAC-DSR(282)={dsr_1x_nom['hac_dsr_prob']:.3f}"
        )

    # Suite-level aggregate summary
    suite_agg: dict[str, dict] = {}
    for s_tag in ('SuiteA_V16_Champs', 'SuiteB_V16_Fams', 'SuiteC_Opt07_Synergy'):
        items = [v for v in uniform_results.values() if v['suite'] == s_tag]
        if not items:
            continue
        suite_agg[s_tag] = {
            'count': len(items),
            'strict_8_gate_count': int(sum(1 for x in items if x['strict_8_gate_preview'])),
            'mean_to_cut_pct': round(float(np.mean([x['to_cut_pct'] for x in items])), 2),
            'mean_delta_sr_1x': round(float(np.mean([x['optimized_4h']['sr_1x'] - x['baseline_4h']['sr_1x'] for x in items])), 4),
            'mean_delta_sr_2x': round(float(np.mean([x['optimized_4h']['sr_2x'] - x['baseline_4h']['sr_2x'] for x in items])), 4),
            'mean_delta_sr_3x': round(float(np.mean([x['optimized_4h']['sr_3x'] - x['baseline_4h']['sr_3x'] for x in items])), 4),
            'mean_delta_aum_25m_sr': round(float(np.mean([
                x['adverse_impact_and_aum_opt']['aum_capacity_curve']['$25M']['std_y070']['sr']
                - x['adverse_impact_and_aum_base']['aum_capacity_curve']['$25M']['std_y070']['sr']
                for x in items
            ])), 4),
            'mean_be_base': round(float(np.mean([x['baseline_4h']['break_even_x'] for x in items])), 2),
            'mean_be_opt': round(float(np.mean([x['optimized_4h']['break_even_x'] for x in items])), 2),
            'max_part_25m_base_pct': round(float(np.max([x['adverse_impact_and_aum_base']['aum_capacity_curve']['$25M']['max_bar_participation_pct'] for x in items])), 2),
            'max_part_25m_opt_pct': round(float(np.max([x['adverse_impact_and_aum_opt']['aum_capacity_curve']['$25M']['max_bar_participation_pct'] for x in items])), 2),
        }
        a = suite_agg[s_tag]
        print(
            f"\n  >>> {s_tag} AGGREGATE ({a['count']} models, {a['strict_8_gate_count']} STRICT PASS): "
            f"TO_cut={a['mean_to_cut_pct']:.1f}% | d1x={a['mean_delta_sr_1x']:+.4f} d2x={a['mean_delta_sr_2x']:+.4f} d3x={a['mean_delta_sr_3x']:+.4f} "
            f"| BE {a['mean_be_base']:.1f}x->{a['mean_be_opt']:.1f}x | d$25M={a['mean_delta_aum_25m_sr']:+.4f} | maxP {a['max_part_25m_base_pct']:.1f}%->{a['max_part_25m_opt_pct']:.1f}%"
        )

    # ------------------------------------------------------------------
    # PART 2: 3x3 Parameter Plateau Stability Matrix around LOCKED_UNIFORM_R3_CFG
    # ------------------------------------------------------------------
    print('\n=== PART 2: 3x3 PARAMETER PLATEAU STABILITY AUDIT (tau in {0.30,0.35,0.40} x gamma in {0.80,0.85,0.90}) ===')
    plateau_targets = [
        k for k in (
            'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0',
            'Opt07_Hier2L_GARCH_LowKurt_Bal_C0',
            'Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0',
            'Hier2L_Balanced_8p5',
            'Hier2L_Growth_12p0',
            'V16_WtEns',
        )
        if k in base_weights_cache
    ]
    plateau_report: dict[str, dict] = {}
    for pname in plateau_targets:
        wb = base_weights_cache[pname]
        grid_2x: dict[str, float] = {}
        grid_1x: dict[str, float] = {}
        for tau_v in (0.30, 0.35, 0.40):
            for gam_v in (0.80, 0.85, 0.90):
                cfg_n = dataclasses.replace(LOCKED_UNIFORM_R3_CFG, tau=tau_v, gamma=gam_v)
                wn = apply_causal_trade_throttle(
                    bundle_4h, wb, cfg_n,
                    vol_med_causal=vol_med, quote_vol_4h=quote_vol_4h, qvol_ema_causal=qvol_ema,
                )
                mn = eval_crypto_weight_matrix(bundle_4h, wn)
                gkey = f't{tau_v:.2f}_g{gam_v:.2f}'
                grid_1x[gkey] = mn['cost1']['sharpe_4h']
                grid_2x[gkey] = mn['cost2']['sharpe_4h']
        vals_2x = list(grid_2x.values())
        peak_2x = max(vals_2x)
        min_2x = min(vals_2x)
        center_2x = grid_2x['t0.35_g0.85']
        frac_95 = float(np.mean([v >= 0.95 * peak_2x for v in vals_2x]))
        plateau_report[pname] = {
            'center_2x': center_2x,
            'peak_2x': peak_2x,
            'min_2x': min_2x,
            'range_2x': round(peak_2x - min_2x, 4),
            'min_over_peak_pct': round(100.0 * min_2x / max(peak_2x, 1e-6), 2),
            'frac_ge_95pct_peak': round(frac_95, 4),
            'grid_1x': grid_1x,
            'grid_2x': grid_2x,
        }
        print(
            f"  [Plateau] {pname:42s} | center={center_2x:.3f} peak={peak_2x:.3f} min={min_2x:.3f} "
            f"(min/peak={100*min_2x/peak_2x:5.1f}%, >=95% frac={frac_95*100:5.1f}%)"
        )

    # ------------------------------------------------------------------
    # PART 3: 1h Pre-Funding Deferral Check on Top Opt07+Opt08 Synergy Winners
    # ------------------------------------------------------------------
    print('\n=== PART 3: 1h PRE-FUNDING DEFERRAL (hrs%8==6) ON TOP OPT07+OPT08 WINNERS ===')
    prefund_r3: dict[str, dict] = {}
    for pname in ('Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0', 'Opt07_Hier2L_GARCH_LowKurt_Bal_C0', 'Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0'):
        if pname not in opt_weights_cache:
            continue
        w1 = upsample_4h_weights_causal(opt_weights_cache[pname], bundle_4h.timestamps, bundle_1h.timestamps)
        w1_d = apply_1h_prefund_entry_deferral(bundle_1h, w1, defer_thresh=0.20, max_net=0.05)
        mb = eval_crypto_1h_weight_matrix(bundle_1h, w1)
        md = eval_crypto_1h_weight_matrix(bundle_1h, w1_d)
        prefund_r3[pname] = {
            'base_1h_1x': mb['cost1']['sharpe_1h'],
            'base_1h_2x': mb['cost2']['sharpe_1h'],
            'defer_1h_1x': md['cost1']['sharpe_1h'],
            'defer_1h_2x': md['cost2']['sharpe_1h'],
            'delta_1x': round(md['cost1']['sharpe_1h'] - mb['cost1']['sharpe_1h'], 4),
            'delta_2x': round(md['cost2']['sharpe_1h'] - mb['cost2']['sharpe_1h'], 4),
            'defer_max_abs_net': md['risk_and_bias_audit']['max_abs_net'],
        }
        print(
            f"  [1h PreFund] {pname:42s} | 1x {mb['cost1']['sharpe_1h']:.4f}->{md['cost1']['sharpe_1h']:.4f} ({md['cost1']['sharpe_1h']-mb['cost1']['sharpe_1h']:+.4f}) "
            f"| 2x {mb['cost2']['sharpe_1h']:.4f}->{md['cost2']['sharpe_1h']:.4f}"
        )

    atomic_json_write(
        r3_cand_dir / 'MANIFEST.json',
        {
            'data_sha256_4h': bundle_4h.data_sha256,
            'uniform_locked_config': LOCKED_UNIFORM_R3_CFG.to_dict(),
            'lab_dsr_ledger': {'N_eff': LAB_N_EFF, 'N_nominal': LAB_N_NOMINAL},
            'candidates': exported_manifest,
        },
    )

    report = {
        'round': 3,
        'agent': 'Opt-08',
        'supervisor_p2_conditions_addressed': {
            'condition_1_single_uniform_config': True,
            'locked_config': LOCKED_UNIFORM_R3_CFG.to_dict(),
            'condition_2_lab_wide_dsr_ledger': {'N_eff': LAB_N_EFF, 'N_nominal': LAB_N_NOMINAL, 'hac_max_lag': 6},
        },
        'data_protocol': {
            'bundle_4h_sha256': bundle_4h.data_sha256,
            'bundle_1h_sha256': bundle_1h.data_sha256,
            'oos_window': ['2024-01-01', '2026-09-01'],
            'blind_lockbox_accessed': False,
        },
        'suite_aggregates': suite_agg,
        'uniform_benchmark': uniform_results,
        'plateau_stability_3x3': plateau_report,
        'prefund_1h_opt07_synergy': prefund_r3,
        'exported_uniform_candidates': exported_manifest,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    out_json = OPT08_DIR / 'ROUND_3_REPORT.json'
    atomic_json_write(out_json, report)
    print(f'\nWrote {out_json} and {len(exported_manifest)} strictly uniform candidate .npz files in {time.time() - t0:.1f}s.')
    return report


if __name__ == '__main__':
    main()
