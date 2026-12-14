"""Round 4 Runner: Triple-Agent Uniform Causal 1h Stack (`Opt-07` + `Opt-08` Locked Uniform 4h
+ `Opt-02` 1h FlashCrashBrake + `Opt-08` `hrs%8==6` PreFund Deferral) & Live Binance Operational Stress Suite.

Uses Opt-10 Round-3 Cumulative DSR Ledger (`N_eff=175`, `N_nominal=327`, Newey-West HAC lag=6).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
    LOCKED_UNIFORM_R3_CFG,
    OPT08_DIR,
    _shift_weights_causal,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    hac_deflated_sharpe_ratio,
    load_causal_4h_quote_vol,
    paired_block_bootstrap_sharpe_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    eval_1h_aum_capacity_and_ceiling,
    eval_binance_vip_fee_tiers,
    export_1h_candidate_npz,
    run_triple_agent_1h_stack,
    simulate_api_blackout_stress,
    simulate_partial_fill_and_min_notional,
    verify_triple_stack_invariants,
)

# Opt-10 Round 3 Cumulative Ledger (N_nom=321, N_eff=175) + 6 Round 4 evaluations
LAB_R4_N_EFF = 175
LAB_R4_N_NOMINAL = 327


def _load_any_4h(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for k in ('weights_4h', 'weights', 'val_gated_weights'):
            if k in z:
                return np.asarray(z[k], dtype=np.float32)
        raise KeyError(f'No 4h weights in {path}: {list(z.keys())}')


def _net_1h_to_4h_series(bundle_1h, w1: np.ndarray, cost_mult: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(w1[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    nr1 = (
        np.sum(we * bundle_1h.ret1[oix] - we * bundle_1h.funding[oix], axis=1)
        - float(cost_mult) * (0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(bundle_1h.vol_ref[prev_idx] * (dw ** 1.5), axis=1))
    )
    nr4 = pd.Series(nr1, index=ts[oix]).resample('4h').apply(lambda x: float(np.prod(1.0 + x) - 1.0)).to_numpy(np.float64)
    return nr1, nr4


def main() -> dict:
    t0 = time.time()
    print('[Opt-08 Round 4] Triple-Agent Uniform 1h Stack + Live Binance Operational Stress Suite...')
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    quote_vol_4h = load_causal_4h_quote_vol(bundle_4h)

    vol_med_4h = compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    qvol_ema_4h = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)
    mvr_1h = compute_causal_market_vol_ratio(bundle_1h, agg='median')

    opt07_dir = OPT08_DIR.parent / 'agent07_ensemble_risk' / 'candidates'
    targets: list[tuple[str, Path]] = [
        ('Opt07_Hier2L_UltraLowKurt_Bal', opt07_dir / 'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos.npz'),
        ('Opt07_Hier2L_LowKurt_Bal', opt07_dir / 'Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos.npz'),
        ('Opt07_PreReg40F_AutoHier3_LowKurt', opt07_dir / 'Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0_oos.npz'),
        ('Opt07_Hier2L_LowKurt_ExactZC', opt07_dir / 'Opt07_Hier2L_GARCH_LowKurt_ExactZC_oos.npz'),
        ('V16_Hier2L_Balanced_8p5', CHAMPION_PATHS['Hier2L_Balanced_8p5']),
        ('V16_Hier2L_Growth_12p0', CHAMPION_PATHS['Hier2L_Growth_12p0']),
    ]

    r4_cand_dir = OPT08_DIR / 'candidates_r4_triple_1h'
    r4_cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in r4_cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    triple_results: dict[str, dict] = {}
    exported_manifest: dict[str, dict] = {}

    print(f'\n=== TRIPLE-AGENT UNIFORM 1H STACK & LIVE BINANCE STRESS ({len(targets)} models, ZERO new tuning) ===')
    print(f'Cumulative Lab DSR Ledger: N_eff={LAB_R4_N_EFF}, N_nominal={LAB_R4_N_NOMINAL} (4h UTC compounded HAC lag=6)\n')

    for name, path in targets:
        w4_base = _load_any_4h(path)
        w1_base_step = upsample_4h_weights_causal(w4_base, bundle_4h.timestamps, bundle_1h.timestamps)
        w4_opt, w1_triple = run_triple_agent_1h_stack(
            bundle_4h, bundle_1h, w4_base, quote_vol_4h,
            throttle_cfg=LOCKED_UNIFORM_R3_CFG,
            vol_med_4h=vol_med_4h,
            qvol_ema_4h=qvol_ema_4h,
            market_vol_ratio_1h=mvr_1h,
        )

        # Full end-to-end invariant verification on every single model!
        inv = verify_triple_stack_invariants(bundle_4h, bundle_1h, w4_base, quote_vol_4h)
        assert inv['passed'], f'Triple-stack invariant failed on {name}: {inv}'

        m_base = eval_crypto_1h_weight_matrix(bundle_1h, w1_base_step)
        m_tri = eval_crypto_1h_weight_matrix(bundle_1h, w1_triple)
        m_tri_p1 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_triple, 1, bundle_1h.alive))
        m_tri_p4 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_triple, 4, bundle_1h.alive))

        _, r4_b1 = _net_1h_to_4h_series(bundle_1h, w1_base_step, cost_mult=1.0)
        _, r4_t1 = _net_1h_to_4h_series(bundle_1h, w1_triple, cost_mult=1.0)
        _, r4_b2 = _net_1h_to_4h_series(bundle_1h, w1_base_step, cost_mult=2.0)
        _, r4_t2 = _net_1h_to_4h_series(bundle_1h, w1_triple, cost_mult=2.0)

        dsr_1x_eff = hac_deflated_sharpe_ratio(r4_t1, n_trials=LAB_R4_N_EFF, max_lag=6)
        dsr_1x_nom = hac_deflated_sharpe_ratio(r4_t1, n_trials=LAB_R4_N_NOMINAL, max_lag=6)
        dsr_2x_nom = hac_deflated_sharpe_ratio(r4_t2, n_trials=LAB_R4_N_NOMINAL, max_lag=6)
        boot_1x = paired_block_bootstrap_sharpe_delta(r4_b1, r4_t1)
        boot_2x = paired_block_bootstrap_sharpe_delta(r4_b2, r4_t2)

        # Live Binance operational stress simulations
        vip_tiers = eval_binance_vip_fee_tiers(bundle_1h, w1_triple)
        blackout = simulate_api_blackout_stress(bundle_1h, w1_triple, durations_h=(4, 8, 24), n_mc=200)
        pf_lot = simulate_partial_fill_and_min_notional(bundle_1h, w1_triple)
        cap_base = eval_1h_aum_capacity_and_ceiling(bundle_4h, bundle_1h, quote_vol_4h, w1_base_step)
        cap_tri = eval_1h_aum_capacity_and_ceiling(bundle_4h, bundle_1h, quote_vol_4h, w1_triple)

        c1, c2, sb, au = m_tri['cost1'], m_tri['cost2'], m_tri['stress_and_breadth'], m_tri['risk_and_bias_audit']
        bc1, bc2, bsb = m_base['cost1'], m_base['cost2'], m_base['stress_and_breadth']
        sp_cnt = int(sum(1 for v in m_tri['subperiods_6'].values() if v['sharpe_1h_1x'] > 0))
        ja26 = m_tri['subperiods_6']['26JulAug']['sharpe_1h_1x']
        k4 = dsr_1x_nom['excess_kurt']

        strict_8_pass = bool(
            inv['passed']
            and sp_cnt == 6
            and ja26 > 0.0
            and k4 <= 50.0
            and sb['pos_coins'] >= 11
            and sb['ex_trx_1x_sr'] >= 1.70
            and c1['sharpe_1h'] >= 2.00
            and c2['sharpe_1h'] >= 1.80
            and m_tri_p1['cost1']['sharpe_1h'] >= 1.80
        )

        summary_metrics = {
            'sr_0x': m_tri['cost0']['sharpe_1h'],
            'sr_1x': c1['sharpe_1h'],
            'sr_2x': c2['sharpe_1h'],
            'sr_3x': sb['sharpe_1h_3x'],
            'sr_1h_delay': m_tri_p1['cost1']['sharpe_1h'],
            'sr_4h_delay': m_tri_p4['cost1']['sharpe_1h'],
            'break_even_x': sb['break_even_x'],
            'ann_ret_pct': c1['ann_ret_pct'],
            'mdd_pct': c1['mdd_pct'],
            'calmar': c1['calmar'],
            'ann_to_x': c1['ann_turnover_x'],
            'to_cut_vs_base_pct': round((1.0 - c1['ann_turnover_x'] / max(bc1['ann_turnover_x'], 1e-6)) * 100.0, 2),
            'ex_trx_1x_sr': sb['ex_trx_1x_sr'],
            'xrp_net_pnl_pct': sb['xrp_net_pnl_pct'],
            'bear_sr_1x': m_tri['bear_sr_1x'],
            'jul_aug_26_sr': ja26,
            'pos_coins': sb['pos_coins'],
            'pos_subperiods': sp_cnt,
            'kurt_4h_excess': k4,
            'max_coin_abs': au['max_coin_abs'],
            'max_gross': au['max_gross'],
            'max_abs_net': au['max_abs_net'],
        }

        triple_results[name] = {
            'source_path': str(path),
            'strict_8_gate_preview': strict_8_pass,
            'baseline_1h_step': {
                'sr_1x': bc1['sharpe_1h'],
                'sr_2x': bc2['sharpe_1h'],
                'sr_3x': bsb['sharpe_1h_3x'],
                'break_even_x': bsb['break_even_x'],
                'ann_to_x': bc1['ann_turnover_x'],
                'mdd_pct': bc1['mdd_pct'],
                'calmar': bc1['calmar'],
                'aum_ceiling_sr_ge_2p0_usd_m': cap_base['aum_ceiling_sr_ge_2p0_usd_m'],
            },
            'triple_1h': summary_metrics,
            'invariants': inv,
            'dsr_lab_r4': {
                '1x_neff_175': dsr_1x_eff,
                '1x_nnom_327': dsr_1x_nom,
                '2x_nnom_327': dsr_2x_nom,
            },
            'bootstrap_delta_4h': {'1x': boot_1x, '2x': boot_2x},
            'live_binance_stress': {
                'vip_fee_tiers': vip_tiers,
                'api_blackout_stress': blackout,
                'partial_fill_and_min_notional': pf_lot,
                'aum_capacity_base': cap_base,
                'aum_capacity_triple': cap_tri,
            },
        }

        out_fn = f'{name}__TripleStack_Opt07_Opt08_Opt02_1h.npz'
        exp = export_1h_candidate_npz(
            r4_cand_dir / out_fn,
            w1_triple,
            bundle_1h,
            {
                'source': name,
                'pipeline': '4h_source -> Opt08_LOCKED_UNIFORM_R3_CFG -> causal_4h_to_1h -> Opt02_apply_1h_flash_crash_brake(heavy_side) -> Opt08_hrs8eq6_prefund_deferral',
                'strict_8_gate_preview': strict_8_pass,
                'metrics_1h': summary_metrics,
                'dsr_1x_nnom_327': dsr_1x_nom,
                'aum_ceiling_sr2p0_m': cap_tri['aum_ceiling_sr_ge_2p0_usd_m'],
            },
        )
        exported_manifest[out_fn] = {
            **exp,
            'strict_8_gate_preview': strict_8_pass,
            **summary_metrics,
            'dsr_1x_n327': dsr_1x_nom['dsr_prob'],
            'hac_dsr_1x_n327': dsr_1x_nom['hac_dsr_prob'],
            'aum_ceiling_sr2p0_m': cap_tri['aum_ceiling_sr_ge_2p0_usd_m'],
            'aum_ceiling_sr1p5_m': cap_tri['aum_ceiling_sr_ge_1p5_usd_m'],
        }

        flag = 'STRICT' if strict_8_pass else 'COND  '
        print(
            f"  [{flag}] {name:34s} | 1x {bc1['sharpe_1h']:.3f}->{c1['sharpe_1h']:.3f} | 2x {bc2['sharpe_1h']:.3f}->{c2['sharpe_1h']:.3f} (p={boot_2x['p_gt_zero']:.2f}) "
            f"| 3x {sb['sharpe_1h_3x']:.3f} | TO {bc1['ann_turnover_x']:4.1f}->{c1['ann_turnover_x']:4.1f} | SP={sp_cnt}/6 JA26={ja26:+5.2f} K4={k4:4.1f} "
            f"| DSR(327)={dsr_1x_nom['dsr_prob']:.3f}/HAC={dsr_1x_nom['hac_dsr_prob']:.3f}"
        )
        print(
            f"           LiveStress: VIP3={vip_tiers['VIP3_Inst_2p2bp']['sr_1h']:.2f} VIP0={vip_tiers['VIP0_Retail_5p0bp']['sr_1h']:.2f} "
            f"| CrashBlackout(6x8h)={blackout['worst_6x8h_crash_blackout']['sr_1h']:.2f} ({blackout['worst_crash_sr_retention_pct']:.1f}%) "
            f"MC8h_p05={blackout['monte_carlo_outages']['blackout_8h']['sr_p05_worst']:.2f} "
            f"| PF85%={pf_lot['partial_fill_85pct']['sr_1h']:.2f} $50k={pf_lot['min_notional_20usd_accounts']['$50k']['sr_1h']:.2f} "
            f"| AUM_Ceil(SR>=2.0): ${cap_base['aum_ceiling_sr_ge_2p0_usd_m']:.1f}M->${cap_tri['aum_ceiling_sr_ge_2p0_usd_m']:.1f}M (SR>=1.5: ${cap_tri['aum_ceiling_sr_ge_1p5_usd_m']:.1f}M)"
        )

    atomic_json_write(
        r4_cand_dir / 'MANIFEST.json',
        {
            'data_sha256_1h': bundle_1h.data_sha256,
            'data_sha256_4h': bundle_4h.data_sha256,
            'uniform_locked_4h_config': LOCKED_UNIFORM_R3_CFG.to_dict(),
            'lab_dsr_ledger': {'N_eff': LAB_R4_N_EFF, 'N_nominal': LAB_R4_N_NOMINAL},
            'candidates': exported_manifest,
        },
    )

    report = {
        'round': 4,
        'agent': 'Opt-08',
        'data_protocol': {
            'bundle_4h_sha256': bundle_4h.data_sha256,
            'bundle_1h_sha256': bundle_1h.data_sha256,
            'oos_window': ['2024-01-01', '2026-09-01'],
            'blind_lockbox_accessed': False,
            'lab_dsr_ledger': {'N_eff': LAB_R4_N_EFF, 'N_nominal': LAB_R4_N_NOMINAL},
        },
        'triple_agent_1h_results': triple_results,
        'exported_1h_candidates': exported_manifest,
        'elapsed_sec': round(time.time() - t0, 2),
    }
    out_json = OPT08_DIR / 'ROUND_4_REPORT.json'
    atomic_json_write(out_json, report)
    print(f'\nWrote {out_json} and {len(exported_manifest)} verified 1h Triple-Agent .npz files in {time.time() - t0:.1f}s.')
    return report


if __name__ == '__main__':
    main()
