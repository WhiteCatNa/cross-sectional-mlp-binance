"""Round 6 Runner: Quad-Agent Kurtosis-Safe v2.2 Stack (`Opt-09` V17 + `Opt-07` R2 + `Opt-02` v2.2
+ `Opt-08` Locked Uniform 4h / PreFund / ADV Liquidity Cap / Adaptive-Port TWAP / Emergency POV Guard).

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling artifacts (`Opt-02`, `Opt-07`, `Opt-09`).

Obeys Supervisor 1 P2 Conditions strictly:
1. Locked uniform configs (`LOCKED_UNIFORM_R3_CFG` + frozen `Opt-02` `ModeAV2Config()` defaults +
   `LOCKED_ADV_CAP_100M_50PCT` + `LOCKED_ADAPTIVE_TWAP_PORT_CFG`, zero per-model tuning!).
2. Conservative cumulative DSR ledger (`N_eff=210, N_nominal=390`, strictly above Opt-10 Round 4's
   `191 / 348`, Newey-West HAC lag=6 on 4h UTC compounded returns).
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
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    compute_causal_market_1h_shock,
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    LOCKED_ADV_CAP_100M_50PCT,
    apply_causal_adv_weight_cap,
    run_triple_agent_1h_stack_v22,
    verify_stack_v22_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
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
    paired_block_bootstrap_sharpe_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    eval_binance_vip_fee_tiers,
    export_1h_candidate_npz,
    simulate_api_blackout_stress,
    simulate_partial_fill_and_min_notional,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    eval_1h_metaorder_aum_capacity,
    map_causal_4h_qvol_to_1h,
)

# Conservative lab-wide cumulative DSR ledger (Opt-10 R4: 348/191 + R5 + R6 evals)
LAB_R6_N_EFF = 210
LAB_R6_N_NOMINAL = 390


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
        'dsr_eff_210': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_210': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_390': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_390': round(float(dsr_nom['hac_dsr_prob']), 4),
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
        'dsr_eff_210': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_210': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_390': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_390': round(float(dsr_nom['hac_dsr_prob']), 4),
        'strict_8_gate_pass': strict_8,
    }


def main() -> dict[str, Any]:
    t0 = time.time()
    print('[Opt-08 Round 6] Quad-Agent Kurtosis-Safe v2.2 Stack + Causal ADV Liquidity Cap & Emergency POV Guard')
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

    r6_cand_dir = OPT08_DIR / 'candidates_r6_v22_adv'
    r6_cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in r6_cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    exported_manifest: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # PART 1: Strictly Uniform v2.1 vs v2.2 Kurtosis-Safe Stack across 9 Champions
    #         (including NEW Opt-09 V17 HeavySideC0 champions!)
    # ------------------------------------------------------------------
    print(f'\n=== PART 1: QUAD-AGENT UNIFORM STACK (Opt-02 v2.1 -> v2.2 KURTOSIS-SAFE BRAKE, ZERO TUNING) ===')
    print(f'Cumulative Lab DSR Ledger: N_eff={LAB_R6_N_EFF}, N_nominal={LAB_R6_N_NOMINAL} (4h UTC compounded, HAC lag=6)\n')

    suite1_targets: list[tuple[str, Path, bool]] = [
        ('Opt09_V17_HeavySideC0_Bal8p5', opt09_dir / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz', False),
        ('Opt09_V17_HeavySideC0_Unscaled', opt09_dir / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Unscaled_oos.npz', False),
        ('Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt', opt07_dir / 'Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0_oos.npz', False),
        ('Opt07_R2_PreReg40F_EqSeed_LowTO_Apex', opt07_dir / 'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0_oos.npz', False),
        ('Opt07_R2_Hier2L_PostHS_GARCH_Bal', opt07_dir / 'Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0_oos.npz', False),
        ('Opt07_R2_PreReg40F_EqSeed_Unscaled', opt07_dir / 'Opt07_R2_PreReg40F_EqSeed_StrongDD_Unscaled_C0_oos.npz', False),
        ('Opt07_R1_Hier2L_UltraLowKurt_Bal', opt07_dir / 'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos.npz', False),
        ('V16_Hier2L_Balanced_8p5', CHAMPION_PATHS['Hier2L_Balanced_8p5'], False),
        ('V16_Hier2L_Growth_12p0', CHAMPION_PATHS['Hier2L_Growth_12p0'], False),
        # No-Double-Throttle architectural ablation rows (pre-throttled upstream ensembles)
        ('Opt07_R2_PreReg40F_LowTO_Apex__NoDT', opt07_dir / 'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0_oos.npz', True),
        ('Opt09_V17_HeavySideC0_Bal8p5__NoDT', opt09_dir / 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos.npz', True),
    ]

    part1_results: dict[str, Any] = {}
    cached_w4: dict[str, np.ndarray] = {}
    cached_w1_v22: dict[str, np.ndarray] = {}

    for name, path, skip_4h in suite1_targets:
        w4_base = _load_any_4h(path)
        cached_w4[name] = w4_base

        # Also evaluate 4h Uniform for NEW Opt-09 V17 candidates
        opt09_4h_info = None
        if name.startswith('Opt09_V17_') and not skip_4h:
            w4_u = apply_causal_trade_throttle(
                bundle_4h, w4_base, LOCKED_UNIFORM_R3_CFG,
                vol_med_causal=vol_med_4h, quote_vol_4h=quote_vol_4h, qvol_ema_causal=qvol_ema_4h,
            )
            m4_b = eval_crypto_weight_matrix(bundle_4h, w4_base)
            m4_u = eval_crypto_weight_matrix(bundle_4h, w4_u)
            r4_b1 = _net_4h_series(bundle_4h, w4_base, cost_mult=1.0)
            r4_u1 = _net_4h_series(bundle_4h, w4_u, cost_mult=1.0)
            r4_b2 = _net_4h_series(bundle_4h, w4_base, cost_mult=2.0)
            r4_u2 = _net_4h_series(bundle_4h, w4_u, cost_mult=2.0)
            s4_b = _compact_4h(m4_b, hac_deflated_sharpe_ratio(r4_b1, n_trials=LAB_R6_N_EFF, max_lag=6), hac_deflated_sharpe_ratio(r4_b1, n_trials=LAB_R6_N_NOMINAL, max_lag=6))
            s4_u = _compact_4h(m4_u, hac_deflated_sharpe_ratio(r4_u1, n_trials=LAB_R6_N_EFF, max_lag=6), hac_deflated_sharpe_ratio(r4_u1, n_trials=LAB_R6_N_NOMINAL, max_lag=6))
            opt09_4h_info = {
                'base_4h': s4_b,
                'uniform_4h': s4_u,
                'boot_2x_vs_base': paired_block_bootstrap_sharpe_delta(r4_b2, r4_u2),
            }
            if s4_u['strict_8_gate_pass']:
                exp4 = export_candidate_npz(
                    r6_cand_dir / f'{name}__Opt08_R6_Uniform4h.npz',
                    w4_u, bundle_4h,
                    meta={'agent': 'Opt-08', 'round': 6, 'timeframe': '4h', 'source': name, 'metrics_4h': s4_u},
                )
                exported_manifest[f'{name}__Opt08_R6_Uniform4h'] = exp4
            print(
                f'  [NEW Opt-09 4h] {name:32s} | Base: 1x={s4_b["sr_1x"]:+.3f} 2x={s4_b["sr_2x"]:+.3f} TO={s4_b["ann_to_x"]:4.1f} Calm={s4_b["calmar"]:.2f} JA={s4_b["ja26_sr"]:+.2f} K4={s4_b["excess_kurt_4h"]:4.1f} '
                f'| 4hU: 1x={s4_u["sr_1x"]:+.3f} 2x={s4_u["sr_2x"]:+.3f} 3x={s4_u["sr_3x"]:+.3f} BE={s4_u["be_x"]:4.1f}x TO={s4_u["ann_to_x"]:4.1f} Calm={s4_u["calmar"]:.2f} JA={s4_u["ja26_sr"]:+.2f} K4={s4_u["excess_kurt_4h"]:4.1f} [{"STRICT-PASS" if s4_u["strict_8_gate_pass"] else "COND"}]'
            )

        # v2.1 vs v2.2 1h Stack comparison
        _, w1_v21 = run_triple_agent_1h_stack_v22(
            bundle_4h, bundle_1h, w4_base, quote_vol_4h,
            skip_4h_throttle=skip_4h, use_v22_brake=False,
            vol_med_4h=vol_med_4h, qvol_ema_4h=qvol_ema_4h, market_vol_ratio_1h=mvr_1h,
        )
        _, w1_v22 = run_triple_agent_1h_stack_v22(
            bundle_4h, bundle_1h, w4_base, quote_vol_4h,
            skip_4h_throttle=skip_4h, use_v22_brake=True,
            vol_med_4h=vol_med_4h, qvol_ema_4h=qvol_ema_4h,
            market_vol_ratio_1h=mvr_1h, market_1h_shock_1h=z1_1h,
        )
        cached_w1_v22[name] = w1_v22

        inv_v22 = verify_stack_v22_invariants(bundle_4h, bundle_1h, w4_base, quote_vol_4h, skip_4h_throttle=skip_4h)
        assert inv_v22['passed'], f'v2.2 invariant failure on {name}: {inv_v22}'

        m_v21 = eval_crypto_1h_weight_matrix(bundle_1h, w1_v21)
        m_v22 = eval_crypto_1h_weight_matrix(bundle_1h, w1_v22)
        m_v22_p1 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_v22, 1, bundle_1h.alive))
        m_v22_p4 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_v22, 4, bundle_1h.alive))

        _, r14_v21_1 = _net_1h_to_4h_series(bundle_1h, w1_v21, 1.0)
        _, r14_v22_1 = _net_1h_to_4h_series(bundle_1h, w1_v22, 1.0)
        _, r14_v21_2 = _net_1h_to_4h_series(bundle_1h, w1_v21, 2.0)
        _, r14_v22_2 = _net_1h_to_4h_series(bundle_1h, w1_v22, 2.0)

        s_v21 = _compact_1h(
            m_v21,
            hac_deflated_sharpe_ratio(r14_v21_1, n_trials=LAB_R6_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r14_v21_1, n_trials=LAB_R6_N_NOMINAL, max_lag=6),
        )
        s_v22 = _compact_1h(
            m_v22,
            hac_deflated_sharpe_ratio(r14_v22_1, n_trials=LAB_R6_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r14_v22_1, n_trials=LAB_R6_N_NOMINAL, max_lag=6),
            sr_p1h=m_v22_p1['cost1']['sharpe_1h'],
            sr_p4h=m_v22_p4['cost1']['sharpe_1h'],
        )
        cap_v22 = eval_1h_metaorder_aum_capacity(bundle_4h, bundle_1h, quote_vol_4h, w1_v22, aum_grid=(1e6, 5e7, 1e8))

        part1_results[name] = {
            'source_path': str(path),
            'skip_4h_throttle': bool(skip_4h),
            'opt09_4h': opt09_4h_info,
            'invariants_v22': inv_v22,
            'stack_v21': s_v21,
            'stack_v22': s_v22,
            'boot_v22_vs_v21_1x': paired_block_bootstrap_sharpe_delta(r14_v21_1, r14_v22_1),
            'boot_v22_vs_v21_2x': paired_block_bootstrap_sharpe_delta(r14_v21_2, r14_v22_2),
            'split_ceil2_v22_m': cap_v22['metaorder_split_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
            'split_ceil15_v22_m': cap_v22['metaorder_split_ac']['aum_ceiling_sr_ge_1p5_usd_m'],
        }

        tag21 = 'PASS' if s_v21['strict_8_gate_pass'] else 'COND'
        tag22 = 'STRICT-PASS' if s_v22['strict_8_gate_pass'] else 'COND/FAIL'
        print(
            f'{name:40s} | v2.1: 1x={s_v21["sr_1x"]:+.3f} Calm={s_v21["calmar"]:.2f} K4={s_v21["excess_kurt_4h"]:4.1f}[{tag21}] '
            f'-> v2.2: 1x={s_v22["sr_1x"]:+.3f} 2x={s_v22["sr_2x"]:+.3f} 3x={s_v22["sr_3x"]:+.3f} MDD={s_v22["mdd_pct"]:5.2f}% Calm={s_v22["calmar"]:.2f} '
            f'TO={s_v22["ann_to_x"]:4.1f} JA={s_v22["ja26_sr"]:+.2f} K4={s_v22["excess_kurt_4h"]:4.1f} HAC={s_v22["hac_dsr_nom_390"]:.3f} '
            f'Ceil2=${cap_v22["metaorder_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M [{tag22}]'
        )

        if s_v22['strict_8_gate_pass'] and s_v22['sr_2x'] >= 2.45:
            exp1 = export_1h_candidate_npz(
                r6_cand_dir / f'{name}__QuadStack_v22_1h.npz',
                w1_v22,
                bundle_1h,
                meta={
                    'agent': 'Opt-08',
                    'round': 6,
                    'timeframe': '1h',
                    'source': name,
                    'skip_4h_throttle': bool(skip_4h),
                    'stack': 'QuadStack_v22 (Opt08_4h -> Opt02_v2.2_3PillarBrake -> Opt08_PreFund)',
                    'metrics_1h': s_v22,
                    'invariants': inv_v22,
                },
            )
            exported_manifest[f'{name}__QuadStack_v22_1h'] = exp1

    # ------------------------------------------------------------------
    # PART 2: Institutional $50M-$200M Execution Matrix:
    #         Causal ADV Cap + Adaptive-Port TWAP + 100% Emergency POV Guard
    # ------------------------------------------------------------------
    print('\n=== PART 2: INSTITUTIONAL $50M-$200M AUM EXECUTION MATRIX (ADV CAP + ADAPTIVE-PORT TWAP + EMERG POV) ===')
    suite2_targets = [
        ('Opt09_V17_HeavySideC0_Bal8p5', False),
        ('Opt07_R2_PreReg40F_LowTO_Apex__NoDT', True),
        ('Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt', False),
        ('V16_Hier2L_Balanced_8p5', False),
    ]
    profiles = [
        ('A_V22_OneShot', None, None, 0.0),
        ('B_V22_AdapTWAP', None, LOCKED_ADAPTIVE_TWAP_PORT_CFG, 0.0),
        ('B2_V22_AdapTWAP_POV100', None, LOCKED_ADAPTIVE_TWAP_PORT_CFG, 1.00),
        ('C_ADVCap50_V22_AdapTWAP_NEG', LOCKED_ADV_CAP_100M_50PCT, LOCKED_ADAPTIVE_TWAP_PORT_CFG, 0.0),
    ]

    part2_inst: dict[str, Any] = {}
    cached_best_inst_w1: dict[str, np.ndarray] = {}

    for tname, skip_4h in suite2_targets:
        w4_src = cached_w4[tname]
        _, adv_diag = apply_causal_adv_weight_cap(
            bundle_4h, w4_src, quote_vol_4h, LOCKED_ADV_CAP_100M_50PCT, qvol_ema_4h=qvol_ema_4h, return_diagnostics=True
        )
        print(f'\n  >> {tname} (ADV50 top-capped coins: {adv_diag["top_capped_coins"]})')
        part2_inst[tname] = {'adv50_diagnostics': adv_diag, 'profiles': {}}

        for pname, acfg, tcfg, epov in profiles:
            _, w1_p = run_triple_agent_1h_stack_v22(
                bundle_4h, bundle_1h, w4_src, quote_vol_4h,
                skip_4h_throttle=skip_4h,
                adv_cap_cfg=acfg,
                use_v22_brake=True,
                twap_cfg=tcfg,
                emerg_pov_aum=100e6,
                emerg_max_1h_part=epov,
                vol_med_4h=vol_med_4h,
                qvol_ema_4h=qvol_ema_4h,
                market_vol_ratio_1h=mvr_1h,
                market_1h_shock_1h=z1_1h,
                v_1h_eff=v_1h_eff,
            )
            inv_p = verify_stack_v22_invariants(
                bundle_4h, bundle_1h, w4_src, quote_vol_4h,
                skip_4h_throttle=skip_4h, adv_cap_cfg=acfg, twap_cfg=tcfg, emerg_max_1h_part=epov,
            )
            assert inv_p['passed'], f'Inst profile invariant failure {tname}/{pname}: {inv_p}'

            m_p = eval_crypto_1h_weight_matrix(bundle_1h, w1_p)
            _, r14_p = _net_1h_to_4h_series(bundle_1h, w1_p, 1.0)
            s_p = _compact_1h(
                m_p,
                hac_deflated_sharpe_ratio(r14_p, n_trials=LAB_R6_N_EFF, max_lag=6),
                hac_deflated_sharpe_ratio(r14_p, n_trials=LAB_R6_N_NOMINAL, max_lag=6),
            )
            cap_p = eval_1h_metaorder_aum_capacity(
                bundle_4h, bundle_1h, quote_vol_4h, w1_p,
                aum_grid=(1e6, 5e7, 1e8, 1.5e8, 2e8),
            )
            sp = cap_p['metaorder_split_ac']
            bl = cap_p['bar_level_ac']
            part2_inst[tname]['profiles'][pname] = {
                'invariants': inv_p,
                'metrics_1h': s_p,
                'capacity': cap_p,
            }
            print(
                f'     {pname:32s}: 1x={s_p["sr_1x"]:+.3f} 2x={s_p["sr_2x"]:+.3f} MDD={s_p["mdd_pct"]:5.2f}% Calm={s_p["calmar"]:.2f} '
                f'JA={s_p["ja26_sr"]:+.2f} K4={s_p["excess_kurt_4h"]:4.1f} | '
                f'SplitAC: $50M={sp["aum_curve"]["$50M"]["sr_1h"]:+.2f} $100M={sp["aum_curve"]["$100M"]["sr_1h"]:+.2f} '
                f'$150M={sp["aum_curve"]["$150M"]["sr_1h"]:+.2f} $200M={sp["aum_curve"]["$200M"]["sr_1h"]:+.2f} '
                f'Ceil2=${sp["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M (Bar=${bl["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M) '
                f'MaxP@100M={sp["aum_curve"]["$100M"]["max_1h_part_pct"]:5.1f}% [{"PASS" if s_p["strict_8_gate_pass"] else "COND"}]'
            )

            if pname == 'B2_V22_AdapTWAP_POV100':
                cached_best_inst_w1[tname] = w1_p
                if s_p['strict_8_gate_pass']:
                    exp_d = export_1h_candidate_npz(
                        r6_cand_dir / f'{tname}__Inst_v22_AdapTWAP_POV100.npz',
                        w1_p,
                        bundle_1h,
                        meta={
                            'agent': 'Opt-08',
                            'round': 6,
                            'timeframe': '1h',
                            'source': tname,
                            'profile': pname,
                            'metrics_1h': s_p,
                            'split_ceil2_usd_m': sp['aum_ceiling_sr_ge_2p0_usd_m'],
                            'split_ceil15_usd_m': sp['aum_ceiling_sr_ge_1p5_usd_m'],
                            'max_1h_part_at_100m_pct': sp['aum_curve']['$100M']['max_1h_part_pct'],
                            'invariants': inv_p,
                        },
                    )
                    exported_manifest[f'{tname}__Inst_v22_AdapTWAP_POV100'] = exp_d

    # ------------------------------------------------------------------
    # PART 3: Live Binance Operational Stress on Top Round 6 Quad-Agent Champions
    # ------------------------------------------------------------------
    print('\n=== PART 3: LIVE BINANCE OPERATIONAL STRESS ON TOP ROUND 6 QUAD-AGENT v2.2 CHAMPIONS ===')
    op_targets = [
        ('Opt09_V17_HeavySideC0_Bal8p5__Uniform_v22', cached_w1_v22['Opt09_V17_HeavySideC0_Bal8p5']),
        ('Opt09_V17_Bal8p5__Inst_v22_AdapTWAP_POV100', cached_best_inst_w1['Opt09_V17_HeavySideC0_Bal8p5']),
        ('Opt07_R2_PreReg40F_LowTO_Apex__NoDT__v22', cached_w1_v22['Opt07_R2_PreReg40F_LowTO_Apex__NoDT']),
        ('Opt07_R2_PreReg40F_Bal_LowKurt__v22', cached_w1_v22['Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt']),
    ]
    part3_ops: dict[str, Any] = {}
    for oname, ow1 in op_targets:
        vip = eval_binance_vip_fee_tiers(bundle_1h, ow1)
        blk = simulate_api_blackout_stress(bundle_1h, ow1, durations_h=(4, 8, 24), n_mc=200, seed=20260808)
        pfl = simulate_partial_fill_and_min_notional(bundle_1h, ow1, seed=20260808)
        part3_ops[oname] = {'vip_tiers': vip, 'api_blackout': blk, 'partial_fill_and_min_lot': pfl}
        print(
            f'  {oname:44s} | VIP3={vip["VIP3_Inst_2p2bp"]["sr_1h"]:+.3f} VIP1={vip["VIP1_Canonical_4p0bp"]["sr_1h"]:+.3f} '
            f'VIP0={vip["VIP0_Retail_5p0bp"]["sr_1h"]:+.3f} | CrashBlk={blk["worst_6x8h_crash_blackout"]["sr_1h"]:+.3f} '
            f'({blk["worst_crash_sr_retention_pct"]:.1f}%) MC24hP05={blk["monte_carlo_outages"]["blackout_24h"]["sr_p05_worst"]:+.3f} | '
            f'PF85={pfl["partial_fill_85pct"]["sr_1h"]:+.3f} $50k={pfl["min_notional_20usd_accounts"]["$50k"]["sr_1h"]:+.3f}'
        )

    atomic_json_write(r6_cand_dir / 'MANIFEST.json', exported_manifest)
    report = {
        'agent': 'Opt-08',
        'round': 6,
        'elapsed_sec': round(time.time() - t0, 2),
        'cumulative_dsr_ledger': {
            'n_eff': LAB_R6_N_EFF,
            'n_nominal': LAB_R6_N_NOMINAL,
            'hac_max_lag': 6,
            'clock': '4h_utc_compounded',
        },
        'locked_configs': {
            'throttle_4h': dataclasses.asdict(LOCKED_UNIFORM_R3_CFG),
            'adv_cap_4h': dataclasses.asdict(LOCKED_ADV_CAP_100M_50PCT),
            'twap_1h': dataclasses.asdict(LOCKED_ADAPTIVE_TWAP_PORT_CFG),
            'brake_1h': 'Opt-02 ModeAV2Config() frozen v2.2 defaults (z1=0.36, sq=0.50, id168=0.35, gross_preserve=0.0)',
        },
        'part1_quad_v22_uniform': part1_results,
        'part2_institutional_adv_pov': part2_inst,
        'part3_live_binance_ops': part3_ops,
        'exported_candidates_r6': exported_manifest,
    }
    atomic_json_write(OPT08_DIR / 'ROUND_6_REPORT.json', report)
    print(f'\n[Opt-08 Round 6] Complete in {time.time() - t0:.1f}s. Exported {len(exported_manifest)} verified .npz candidates to {r6_cand_dir}')
    return report


if __name__ == '__main__':
    main()
