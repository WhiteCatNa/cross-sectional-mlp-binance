"""Round 7 Runner: NEW Opt-09 R13 PlateauAvg6 + Opt-07 R3 Calmar6/ExactZC + Zero-Param 50/50 Orthogonal
Meta-Portfolio + Full 3x3 TWAP/POV Parameter-Plateau Audit + Extreme Live Microstructure Stress Battery.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling artifacts (`Opt-02`, `Opt-07`, `Opt-09`).

Obeys Supervisor 1 P2 Conditions strictly:
1. Locked uniform configs (`LOCKED_UNIFORM_R3_CFG` + frozen `Opt-02` `ModeAV2Config()` v2.2 defaults +
   `LOCKED_ADAPTIVE_TWAP_PORT_CFG` + `POV100`, ZERO per-model tuning!).
2. Conservative lab-wide cumulative DSR ledger updated to `N_eff=250, N_nominal=460` (strictly
   above `Opt-10` Round 5's `233 / 427`, Newey-West HAC lag=6 on 4h UTC compounded returns).
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import eval_crypto_weight_matrix, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    compute_causal_market_1h_shock,
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    run_triple_agent_1h_stack_v22,
    verify_stack_v22_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    OPT08_DIR,
    _compact_4h_metrics,
    _net_4h_series,
    _shift_weights_causal,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    export_candidate_npz,
    hac_deflated_sharpe_ratio,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    eval_binance_vip_fee_tiers,
    export_1h_candidate_npz,
    simulate_api_blackout_stress,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.stress_microstructure import (
    eval_crash_liquidity_drought_stress,
    eval_funding_shock_stress,
    eval_subhour_latency_curve,
    eval_twap_pov_plateau_audit,
    eval_vol_regime_spread_widening,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    eval_1h_metaorder_aum_capacity,
    map_causal_4h_qvol_to_1h,
)

# Conservative lab-wide cumulative DSR ledger (Opt-10 R5: 427/233 + R6 + R7 evals)
LAB_R7_N_EFF = 250
LAB_R7_N_NOMINAL = 460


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
        - float(cost_mult) * (
            0.0004 * np.sum(dw, axis=1)
            + 0.05 * np.sum(bundle_1h.vol_ref[prev_idx] * (dw ** 1.5), axis=1)
        )
    )
    nr4 = (
        pd.Series(nr1, index=ts[oix])
        .resample('4h')
        .apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        .to_numpy(np.float64)
    )
    return nr1, nr4


def _compact_1h(
    m: dict[str, Any],
    dsr_eff: dict[str, Any],
    dsr_nom: dict[str, Any],
    *,
    sr_p1h: float | None = None,
    sr_p4h: float | None = None,
) -> dict[str, Any]:
    c0, c1, c2 = m['cost0'], m['cost1'], m['cost2']
    sb, au = m['stress_and_breadth'], m['risk_and_bias_audit']
    sp_cnt = int(sum(1 for v in m['subperiods_6'].values() if float(v['sharpe_1h_1x']) > 0.0))
    ja26 = float(m['subperiods_6']['26JulAug']['sharpe_1h_1x'])
    k4 = float(dsr_nom['excess_kurt'])
    strict_8 = bool(
        sp_cnt == 6
        and ja26 > 0.0
        and k4 <= 50.0
        and sb['pos_coins'] >= 11
        and sb['ex_trx_1x_sr'] >= 1.70
        and c1['sharpe_1h'] >= 2.00
        and c2['sharpe_1h'] >= 1.80
        and au['max_abs_net'] <= 0.05 + 1e-5
    )
    res = {
        'sr_0x': round(float(c0['sharpe_1h']), 4),
        'sr_1x': round(float(c1['sharpe_1h']), 4),
        'sr_2x': round(float(c2['sharpe_1h']), 4),
        'sr_3x': round(float(sb['sharpe_1h_3x']), 4),
        'be_x': round(float(sb['break_even_x']), 2),
        'ann_ret_pct': round(float(c1['ann_ret_pct']), 2),
        'ann_vol_pct': round(float(c1['ann_vol_pct']), 2),
        'mdd_pct': round(float(c1['mdd_pct']), 2),
        'calmar': round(float(c1['calmar']), 3),
        'ann_to_x': round(float(c1['ann_turnover_x']), 2),
        'ex_trx_1x': round(float(sb['ex_trx_1x_sr']), 4),
        'xrp_pct': round(float(sb['xrp_net_pnl_pct']), 2),
        'bear_sr': round(float(m['bear_sr_1x']), 4),
        'pos_coins': int(sb['pos_coins']),
        'sp_pos': sp_cnt,
        'ja26_sr': round(ja26, 4),
        'excess_kurt_4h': round(k4, 2),
        'max_abs_net': round(float(au['max_abs_net']), 6),
        'dsr_eff_250': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_250': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_460': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_460': round(float(dsr_nom['hac_dsr_prob']), 4),
        'strict_8_gate_pass': strict_8,
    }
    if sr_p1h is not None:
        res['sr_1x_p1h'] = round(float(sr_p1h), 4)
        res['ret_p1h_pct'] = round(100.0 * float(sr_p1h) / max(float(c1['sharpe_1h']), 1e-6), 2)
    if sr_p4h is not None:
        res['sr_1x_p4h'] = round(float(sr_p4h), 4)
        res['ret_p4h_pct'] = round(100.0 * float(sr_p4h) / max(float(c1['sharpe_1h']), 1e-6), 2)
    return res


def _compact_4h(m: dict[str, Any], dsr_eff: dict[str, Any], dsr_nom: dict[str, Any]) -> dict[str, Any]:
    cm = _compact_4h_metrics(m)
    sp_cnt = int(sum(1 for v in m.get('subperiods_6', {}).values() if float(v.get('sharpe_4h_1x', 0.0)) > 0.0))
    ja26 = float(cm['jul_aug_26_sr'])
    k4 = float(dsr_nom['excess_kurt'])
    strict_8 = bool(
        sp_cnt == 6
        and ja26 > 0.0
        and k4 <= 50.0
        and cm['pos_coins'] >= 11
        and cm['ex_trx_1x_sr'] >= 1.70
        and cm['sr_1x'] >= 2.00
        and cm['sr_2x'] >= 1.80
        and cm['max_abs_net'] <= 0.05 + 1e-5
    )
    return {
        'sr_0x': round(float(cm['sr_0x']), 4),
        'sr_1x': round(float(cm['sr_1x']), 4),
        'sr_2x': round(float(cm['sr_2x']), 4),
        'sr_3x': round(float(cm['sr_3x']), 4),
        'be_x': round(float(cm['break_even_x']), 2),
        'ann_ret_pct': round(float(cm['ann_ret_pct']), 2),
        'mdd_pct': round(float(cm['mdd_pct']), 2),
        'calmar': round(float(cm['calmar']), 3),
        'ann_to_x': round(float(cm['ann_to_x']), 2),
        'ex_trx_1x': round(float(cm['ex_trx_1x_sr']), 4),
        'xrp_pct': round(float(cm['xrp_net_pnl_pct']), 2),
        'bear_sr': round(float(cm['bear_sr_1x']), 4),
        'pos_coins': int(cm['pos_coins']),
        'sp_pos': sp_cnt,
        'ja26_sr': round(ja26, 4),
        'excess_kurt_4h': round(k4, 2),
        'max_abs_net': round(float(cm['max_abs_net']), 6),
        'dsr_eff_250': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_250': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_460': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_460': round(float(dsr_nom['hac_dsr_prob']), 4),
        'strict_8_gate_pass': strict_8,
    }


def main() -> dict[str, Any]:
    t0 = time.time()
    print('[Opt-08 Round 7] NEW Opt-09 R13 PlateauAvg6 + Opt-07 R3 Calmar6 + 50/50 Orthogonal Meta + Plateau & Extreme Stress')
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    quote_vol_4h = load_causal_4h_quote_vol(bundle_4h)

    vol_med_4h = compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    qvol_ema_4h = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)
    mvr_1h = compute_causal_market_vol_ratio(bundle_1h, agg='median')
    z1_1h = compute_causal_market_1h_shock(bundle_1h, agg='median')
    v_1h_eff = map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, quote_vol_4h)

    opt07_dir = OPT08_DIR.parent / 'agent07_ensemble_risk' / 'candidates'
    opt09_dir = OPT08_DIR.parent / 'agent09_interpretability'

    r7_cand_dir = OPT08_DIR / 'candidates_r7_final'
    r7_cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in r7_cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    exported_manifest: dict[str, Any] = {}

    w4_opt09_p6 = _load_any_4h(opt09_dir / 'V17_PlateauAvg6_StrictC0_Bal8p5_oos.npz')
    w4_opt07_r3_bal = _load_any_4h(opt07_dir / 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0_oos.npz')
    w4_opt07_r3_apex = _load_any_4h(opt07_dir / 'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0_oos.npz')
    w4_opt07_r3_ezc = _load_any_4h(opt07_dir / 'Opt07_R3_PreReg40F_RP50_ExactZC_Apex_0000_oos.npz')
    w4_opt07_r3_h2c6 = _load_any_4h(opt07_dir / 'Opt07_R3_Hier2L_RP75_GARCH_Calmar6_LowKurt_C0_oos.npz')
    w4_opt07_r3_h2ap = _load_any_4h(opt07_dir / 'Opt07_R3_Hier2L_RP75_GARCH_Apex_C0_oos.npz')

    # Zero-parameter 50/50 Orthogonal Meta-Portfolio (Deep-RL PlateauAvg6 + Zero-Cherry-Pick All-40F RP50!)
    # Convex average of two strictly C0, 0.00e+00 causal & sign-odd portfolios => automatically C0 & exact sign-odd!
    w4_ortho_50_50 = (0.5 * w4_opt09_p6 + 0.5 * w4_opt07_r3_bal).astype(np.float32)

    targets: list[tuple[str, np.ndarray, bool]] = [
        ('Opt09_R13_V17_PlateauAvg6_Bal8p5', w4_opt09_p6, False),
        ('Opt07_R3_PreReg40F_RP50_Bal_LowKurt', w4_opt07_r3_bal, False),
        ('Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex', w4_opt07_r3_apex, False),
        ('Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__NoDT', w4_opt07_r3_apex, True),
        ('Opt07_R3_PreReg40F_RP50_ExactZC_Apex', w4_opt07_r3_ezc, False),
        ('Opt07_R3_Hier2L_RP75_Calmar6_LowKurt', w4_opt07_r3_h2c6, False),
        ('Opt07_R3_Hier2L_RP75_Apex', w4_opt07_r3_h2ap, False),
        ('OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg', w4_ortho_50_50, False),
    ]

    # ------------------------------------------------------------------
    # PART 1: Strictly Uniform Locked QuadStack v2.2 & Inst POV100 Evaluation
    # ------------------------------------------------------------------
    print(f'\n=== PART 1: NEW Opt-09 R13 PlateauAvg6 + Opt-07 R3 Calmar6 + 50/50 ORTHO META (ZERO TUNING) ===')
    print(f'Cumulative Lab DSR Ledger: N_eff={LAB_R7_N_EFF}, N_nominal={LAB_R7_N_NOMINAL} (4h UTC compounded, HAC lag=6)\n')

    part1_res: dict[str, Any] = {}
    cached_w1_oneshot: dict[str, np.ndarray] = {}
    cached_w1_inst: dict[str, np.ndarray] = {}

    for name, w4_src, skip_4h in targets:
        # 4h Base & Uniform
        m4_b = eval_crypto_weight_matrix(bundle_4h, w4_src)
        r4_b1 = _net_4h_series(bundle_4h, w4_src, cost_mult=1.0)
        s4_b = _compact_4h(
            m4_b,
            hac_deflated_sharpe_ratio(r4_b1, n_trials=LAB_R7_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r4_b1, n_trials=LAB_R7_N_NOMINAL, max_lag=6),
        )
        if not skip_4h:
            w4_u = apply_causal_trade_throttle(
                bundle_4h, w4_src, LOCKED_UNIFORM_R3_CFG,
                vol_med_causal=vol_med_4h, quote_vol_4h=quote_vol_4h, qvol_ema_causal=qvol_ema_4h,
            )
            m4_u = eval_crypto_weight_matrix(bundle_4h, w4_u)
            r4_u1 = _net_4h_series(bundle_4h, w4_u, cost_mult=1.0)
            s4_u = _compact_4h(
                m4_u,
                hac_deflated_sharpe_ratio(r4_u1, n_trials=LAB_R7_N_EFF, max_lag=6),
                hac_deflated_sharpe_ratio(r4_u1, n_trials=LAB_R7_N_NOMINAL, max_lag=6),
            )
        else:
            w4_u = w4_src
            s4_u = s4_b

        # 1h QuadStack v2.2 OneShot & Inst (AdapTWAP + POV100)
        _, w1_os = run_triple_agent_1h_stack_v22(
            bundle_4h, bundle_1h, w4_src, quote_vol_4h,
            skip_4h_throttle=skip_4h, use_v22_brake=True,
            vol_med_4h=vol_med_4h, qvol_ema_4h=qvol_ema_4h,
            market_vol_ratio_1h=mvr_1h, market_1h_shock_1h=z1_1h,
        )
        _, w1_inst = run_triple_agent_1h_stack_v22(
            bundle_4h, bundle_1h, w4_src, quote_vol_4h,
            skip_4h_throttle=skip_4h, use_v22_brake=True,
            twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG,
            emerg_pov_aum=100e6, emerg_max_1h_part=1.00,
            vol_med_4h=vol_med_4h, qvol_ema_4h=qvol_ema_4h,
            market_vol_ratio_1h=mvr_1h, market_1h_shock_1h=z1_1h, v_1h_eff=v_1h_eff,
        )
        cached_w1_oneshot[name] = w1_os
        cached_w1_inst[name] = w1_inst

        inv_inst = verify_stack_v22_invariants(
            bundle_4h, bundle_1h, w4_src, quote_vol_4h,
            skip_4h_throttle=skip_4h, twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG, emerg_max_1h_part=1.00,
        )
        assert inv_inst['passed'], f'Invariant fail on {name}: {inv_inst}'

        m1_os = eval_crypto_1h_weight_matrix(bundle_1h, w1_os)
        m1_in = eval_crypto_1h_weight_matrix(bundle_1h, w1_inst)
        m1_in_p1 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_inst, 1, bundle_1h.alive))
        m1_in_p4 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_inst, 4, bundle_1h.alive))

        _, r14_os = _net_1h_to_4h_series(bundle_1h, w1_os, 1.0)
        _, r14_in = _net_1h_to_4h_series(bundle_1h, w1_inst, 1.0)
        s1_os = _compact_1h(
            m1_os,
            hac_deflated_sharpe_ratio(r14_os, n_trials=LAB_R7_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r14_os, n_trials=LAB_R7_N_NOMINAL, max_lag=6),
        )
        s1_in = _compact_1h(
            m1_in,
            hac_deflated_sharpe_ratio(r14_in, n_trials=LAB_R7_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r14_in, n_trials=LAB_R7_N_NOMINAL, max_lag=6),
            sr_p1h=m1_in_p1['cost1']['sharpe_1h'],
            sr_p4h=m1_in_p4['cost1']['sharpe_1h'],
        )
        cap_os = eval_1h_metaorder_aum_capacity(bundle_4h, bundle_1h, quote_vol_4h, w1_os, aum_grid=(5e7, 1e8, 2e8))
        cap_in = eval_1h_metaorder_aum_capacity(bundle_4h, bundle_1h, quote_vol_4h, w1_inst, aum_grid=(5e7, 1e8, 2e8))

        part1_res[name] = {
            'skip_4h_throttle': bool(skip_4h),
            'invariants': inv_inst,
            'base_4h': s4_b,
            'uniform_4h': s4_u,
            'quad_v22_oneshot_1h': {
                **s1_os,
                'split_ceil2_m': cap_os['metaorder_split_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
                'max_1h_part_100m_pct': cap_os['metaorder_split_ac']['aum_curve']['$100M']['max_1h_part_pct'],
            },
            'quad_v22_inst_pov100_1h': {
                **s1_in,
                'split_ac': cap_in['metaorder_split_ac'],
                'bar_ac_ceil2_m': cap_in['bar_level_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
            },
        }

        sp = cap_in['metaorder_split_ac']
        print(
            f'{name:45s} | 4hU: 1x={s4_u["sr_1x"]:+.3f} 2x={s4_u["sr_2x"]:+.3f} Calm={s4_u["calmar"]:.2f} K4={s4_u["excess_kurt_4h"]:4.1f} | '
            f'InstPOV100: 1x={s1_in["sr_1x"]:+.3f} 2x={s1_in["sr_2x"]:+.3f} 3x={s1_in["sr_3x"]:+.3f} MDD={s1_in["mdd_pct"]:5.2f}% '
            f'Calm={s1_in["calmar"]:.2f} TO={s1_in["ann_to_x"]:4.1f} JA={s1_in["ja26_sr"]:+.2f} K4={s1_in["excess_kurt_4h"]:4.1f} '
            f'HAC={s1_in["hac_dsr_nom_460"]:.3f} Ceil2=${sp["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M MaxP100={sp["aum_curve"]["$100M"]["max_1h_part_pct"]:5.1f}% '
            f'[{"STRICT-PASS" if s1_in["strict_8_gate_pass"] else "COND"}]'
        )

        # Export top verified Strict-Pass 4h Uniform & 1h Inst POV100 candidates
        if (not skip_4h) and s4_u['strict_8_gate_pass'] and s4_u['sr_2x'] >= 2.50:
            exp4 = export_candidate_npz(
                r7_cand_dir / f'{name}__Opt08_R7_Uniform4h.npz',
                w4_u, bundle_4h,
                meta={'agent': 'Opt-08', 'round': 7, 'timeframe': '4h', 'source': name, 'metrics_4h': s4_u},
            )
            exported_manifest[f'{name}__Opt08_R7_Uniform4h'] = exp4
        if s1_in['strict_8_gate_pass'] and s1_in['sr_2x'] >= 2.55:
            exp_in = export_1h_candidate_npz(
                r7_cand_dir / f'{name}__Inst_v22_AdapTWAP_POV100.npz',
                w1_inst, bundle_1h,
                meta={
                    'agent': 'Opt-08', 'round': 7, 'timeframe': '1h', 'source': name,
                    'skip_4h_throttle': bool(skip_4h),
                    'metrics_1h': s1_in,
                    'split_ceil2_usd_m': sp['aum_ceiling_sr_ge_2p0_usd_m'],
                    'max_1h_part_100m_pct': sp['aum_curve']['$100M']['max_1h_part_pct'],
                    'invariants': inv_inst,
                },
            )
            exported_manifest[f'{name}__Inst_v22_AdapTWAP_POV100'] = exp_in

    # ------------------------------------------------------------------
    # PART 2: Full 3x3 Adaptive-Port TWAP + 4-Point EmergPOV Plateau Audit
    # ------------------------------------------------------------------
    print('\n=== PART 2: 3x3 ADAPTIVE-PORT TWAP & 4-POINT EMERG-POV PARAMETER-PLATEAU AUDIT ===')
    plateau_targets = [
        'OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg',
        'Opt09_R13_V17_PlateauAvg6_Bal8p5',
        'Opt07_R3_PreReg40F_RP50_Bal_LowKurt',
    ]
    part2_plateau: dict[str, Any] = {}
    for pname in plateau_targets:
        pl = eval_twap_pov_plateau_audit(
            bundle_4h, bundle_1h, quote_vol_4h, cached_w1_oneshot[pname], v_1h_eff=v_1h_eff
        )
        part2_plateau[pname] = pl
        ps = pl['twap_3x3_summary']
        print(
            f'  {pname:44s} | 3x3 TWAP: peak@100M={ps["peak_sr_100m"]:+.3f} min={ps["min_sr_100m"]:+.3f} '
            f'({ps["min_to_peak_pct"]:.2f}%) >=95%={ps["frac_neighbors_ge_95pct"]*100:.0f}% Ceil2=${ps["ceil2_range_usd_m"][0]:.0f}M..${ps["ceil2_range_usd_m"][1]:.0f}M'
        )
        for row in pl['emerg_pov_4pt_sweep']:
            print(
                f'     POV={int(row["emerg_max_1h_part"]*100):3d}%: SR@1M={row["sr_1m"]:+.3f} SR@100M={row["sr_100m"]:+.3f} '
                f'MDD={row["mdd_1m_pct"]:5.2f}% Ceil2=${row["split_ceil2_usd_m"]:5.1f}M MaxP100={row["max_1h_part_at_100m_pct"]:5.1f}% ClampedBars={row["pov_clamped_bars"]}'
            )

    # ------------------------------------------------------------------
    # PART 3: Extreme Live Binance Microstructure Stress Battery
    # ------------------------------------------------------------------
    print('\n=== PART 3: EXTREME LIVE BINANCE MICROSTRUCTURE STRESS BATTERY ===')
    stress_targets = [
        'OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg',
        'Opt09_R13_V17_PlateauAvg6_Bal8p5',
        'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__NoDT',
    ]
    part3_stress: dict[str, Any] = {}
    for sname in stress_targets:
        w1_in = cached_w1_inst[sname]
        w1_os = cached_w1_oneshot[sname]
        fs = eval_funding_shock_stress(bundle_1h, w1_in)
        sw = eval_vol_regime_spread_widening(bundle_1h, w1_in)
        lt = eval_subhour_latency_curve(bundle_1h, w1_in)
        dr_in = eval_crash_liquidity_drought_stress(bundle_4h, bundle_1h, quote_vol_4h, w1_in)
        dr_os = eval_crash_liquidity_drought_stress(bundle_4h, bundle_1h, quote_vol_4h, w1_os)
        vip = eval_binance_vip_fee_tiers(bundle_1h, w1_in)
        blk = simulate_api_blackout_stress(bundle_1h, w1_in, durations_h=(4, 8, 24), n_mc=200, seed=20260808)
        part3_stress[sname] = {
            'funding_shock': fs,
            'vol_spread_widening': sw,
            'subhour_latency': lt,
            'crash_drought_inst_pov100': dr_in,
            'crash_drought_oneshot': dr_os,
            'vip_tiers': vip,
            'api_blackout': blk,
        }
        print(f'\n  >> {sname} (Inst_v22_AdapTWAP_POV100)')
        print(
            f'     Funding Shock : 0x={fs["fund_0x"]["sr_1h"]:+.3f} 1x={fs["fund_1x"]["sr_1h"]:+.3f}({fs["fund_1x"]["ann_funding_pnl_pct"]:+.2f}%/yr) '
            f'2x={fs["fund_2x"]["sr_1h"]:+.3f} 3x={fs["fund_3x"]["sr_1h"]:+.3f} -1x={fs["fund_-1x"]["sr_1h"]:+.3f}'
        )
        print(
            f'     Spread Shock  : Base={sw["base_canonical"]["sr_1h"]:+.3f} Realistic(+3/8/15bp)={sw["realistic_spread_shock"]["sr_1h"]:+.3f}({sw["realistic_spread_shock"]["sr_retention_pct"]:.1f}%) '
            f'Severe2x(+6/16/30bp)={sw["severe_2x_spread_shock"]["sr_1h"]:+.3f}({sw["severe_2x_spread_shock"]["sr_retention_pct"]:.1f}%)'
        )
        print(
            f'     Sub-Hour Lat  : +0m={lt["+0m"]["sr_1h"]:+.3f} +1m={lt["+1m"]["sr_1h"]:+.3f}({lt["+1m"]["sr_retention_pct"]:.1f}%) '
            f'+5m={lt["+5m"]["sr_1h"]:+.3f}({lt["+5m"]["sr_retention_pct"]:.1f}%) +15m={lt["+15m"]["sr_1h"]:+.3f}({lt["+15m"]["sr_retention_pct"]:.1f}%) '
            f'+60m={lt["+60m"]["sr_1h"]:+.3f}({lt["+60m"]["sr_retention_pct"]:.1f}%)'
        )
        print(
            f'     3x Liq Drought: OneShot Ceil2 ${dr_os["normal_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:.1f}M -> ${dr_os["drought_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:.1f}M '
            f'| InstPOV100 Ceil2 ${dr_in["normal_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:.1f}M -> ${dr_in["drought_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:.1f}M '
            f'($100M Drought SR: {dr_os["drought_split_ac"]["aum_curve"]["$100M"]["sr_1h"]:+.2f} -> {dr_in["drought_split_ac"]["aum_curve"]["$100M"]["sr_1h"]:+.2f})'
        )
        print(
            f'     VIP & Blackout: VIP3={vip["VIP3_Inst_2p2bp"]["sr_1h"]:+.3f} VIP1={vip["VIP1_Canonical_4p0bp"]["sr_1h"]:+.3f} VIP0={vip["VIP0_Retail_5p0bp"]["sr_1h"]:+.3f} '
            f'| CrashBlk={blk["worst_6x8h_crash_blackout"]["sr_1h"]:+.3f}({blk["worst_crash_sr_retention_pct"]:.1f}%) MC24hP05={blk["monte_carlo_outages"]["blackout_24h"]["sr_p05_worst"]:+.3f}'
        )

    atomic_json_write(r7_cand_dir / 'MANIFEST.json', exported_manifest)
    report = {
        'agent': 'Opt-08',
        'round': 7,
        'elapsed_sec': round(time.time() - t0, 2),
        'cumulative_dsr_ledger': {
            'n_eff': LAB_R7_N_EFF,
            'n_nominal': LAB_R7_N_NOMINAL,
            'hac_max_lag': 6,
            'clock': '4h_utc_compounded',
        },
        'part1_r13_r3_orthometa': part1_res,
        'part2_twap_pov_plateau': part2_plateau,
        'part3_extreme_microstructure_stress': part3_stress,
        'exported_candidates_r7': exported_manifest,
    }
    atomic_json_write(OPT08_DIR / 'ROUND_7_REPORT.json', report)
    print(f'\n[Opt-08 Round 7] Complete in {time.time() - t0:.1f}s. Exported {len(exported_manifest)} verified .npz candidates to {r7_cand_dir}')
    return report


if __name__ == '__main__':
    main()
