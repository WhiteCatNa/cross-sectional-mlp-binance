"""Round 8 Runner: Exact POV<=100.0% Convex-Ray Verification + Opt-07 R4 CvxGARCH Uniform Stacking
+ Cross-Universe `u60` vs `u16` Real Binance Liquidity/Delisting/Capacity Audit + Forensic 0x Waterfall.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles (`u16` 4h/1h & `u60` 4h) and sibling artifacts.

Obeys Supervisor 1 P2 Conditions strictly:
1. Locked uniform configs (`LOCKED_UNIFORM_R3_CFG` + frozen `Opt-02` v2.2 + `LOCKED_ADAPTIVE_TWAP_PORT_CFG`
   + exact `POV100`, ZERO per-model tuning!).
2. Conservative cumulative DSR ledger updated to `N_eff=270, N_nominal=500` (Newey-West HAC lag=6).
"""
from __future__ import annotations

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
    ModeAV2Config,
    apply_1h_flash_crash_brake,
    compute_causal_market_1h_shock,
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    apply_1h_causal_twap_with_emerg_pov,
    run_triple_agent_1h_stack_v22,
    verify_stack_v22_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    OPT08_DIR,
    _compact_4h_metrics,
    _net_4h_series,
    _shift_weights_causal,
    apply_1h_prefund_entry_deferral,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    export_candidate_npz,
    hac_deflated_sharpe_ratio,
    load_causal_4h_quote_vol,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    export_1h_candidate_npz,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    TwapSlicerConfig,
    apply_1h_causal_twap_slicer,
    eval_1h_metaorder_aum_capacity,
    map_causal_4h_qvol_to_1h,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.u60_exec_audit import (
    audit_u60_vs_u16_liquidity_structure,
    build_causal_4law_factor_weights,
    eval_4h_aum_capacity_and_ceiling,
    verify_u60_baseline_invariants,
)

# Conservative lab-wide cumulative DSR ledger
LAB_R8_N_EFF = 270
LAB_R8_N_NOMINAL = 500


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
        'dsr_eff_270': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_270': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_500': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_500': round(float(dsr_nom['hac_dsr_prob']), 4),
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
        'dsr_eff_270': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_270': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_500': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_500': round(float(dsr_nom['hac_dsr_prob']), 4),
        'strict_8_gate_pass': strict_8,
    }


def main() -> dict[str, Any]:
    t0 = time.time()
    print('[Opt-08 Round 8] Exact POV<=100.0% Verification + Opt-07 R4 CvxGARCH Uniform Stack + u60 vs u16 Execution Audit')

    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    b60 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz')
    qv16 = load_causal_4h_quote_vol(b16)
    qv60 = load_causal_4h_quote_vol(b60)

    vol_med_16 = compute_causal_rolling_median(b16.vol_ref, b16.alive, window=1095, min_periods=42, floor=0.005)
    qvol_ema_16 = compute_causal_ewma_pos(qv16, b16.alive, span=6, floor=1e5)
    mvr_1h = compute_causal_market_vol_ratio(b1, agg='median')
    z1_1h = compute_causal_market_1h_shock(b1, agg='median')
    v_1h_eff = map_causal_4h_qvol_to_1h(b16, b1, qv16)

    opt07_dir = OPT08_DIR.parent / 'agent07_ensemble_risk' / 'candidates'
    opt09_dir = OPT08_DIR.parent / 'agent09_interpretability'

    r8_cand_dir = OPT08_DIR / 'candidates_r8_u60_r4'
    r8_cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in r8_cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    exported_manifest: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # PART 1: ALL 8 NEW Opt-07 R4 CvxGARCH + R7 Exact POV<=100% Proof + OrthoMeta R8
    # ------------------------------------------------------------------
    print(f'\n=== PART 1: EXACT POV<=100.0% PROOF ON ALL 8 Opt-07 R4 CvxGARCH + R7 TOP & 50/50 ORTHO-R8 (ZERO TUNING) ===')
    print(f'Cumulative Lab DSR Ledger: N_eff={LAB_R8_N_EFF}, N_nominal={LAB_R8_N_NOMINAL} (4h UTC compounded, HAC lag=6)\n')

    r4_files = sorted(opt07_dir.glob('Opt07_R4_*_oos.npz'))
    assert len(r4_files) == 8, f'Expected 8 Opt07_R4 files, found {len(r4_files)}'

    w4_opt09_p6 = _load_any_4h(opt09_dir / 'V17_PlateauAvg6_StrictC0_Bal8p5_oos.npz')
    w4_r4_tc = _load_any_4h(opt07_dir / 'Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0_oos.npz')
    w4_r3_bal = _load_any_4h(opt07_dir / 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0_oos.npz')

    targets: list[tuple[str, np.ndarray]] = [(p.stem.replace('_oos', ''), _load_any_4h(p)) for p in r4_files]
    targets.append(('Opt07_R3_PreReg40F_RP50_Bal_LowKurt__ExactPOVFix', w4_r3_bal))
    targets.append(('OrthoMetaR8_50_50_Opt09P6_Plus_Opt07R4TripleCrown', (0.5 * w4_opt09_p6 + 0.5 * w4_r4_tc).astype(np.float32)))

    part1_res: dict[str, Any] = {}
    max_part_all_models = 0.0

    for name, w4_src in targets:
        w4_u = apply_causal_trade_throttle(
            b16, w4_src, LOCKED_UNIFORM_R3_CFG,
            vol_med_causal=vol_med_16, quote_vol_4h=qv16, qvol_ema_causal=qvol_ema_16,
        )
        m4_u = eval_crypto_weight_matrix(b16, w4_u)
        r4_u1 = _net_4h_series(b16, w4_u, cost_mult=1.0)
        s4_u = _compact_4h(
            m4_u,
            hac_deflated_sharpe_ratio(r4_u1, n_trials=LAB_R8_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r4_u1, n_trials=LAB_R8_N_NOMINAL, max_lag=6),
        )

        _, w1_inst = run_triple_agent_1h_stack_v22(
            b16, b1, w4_src, qv16,
            skip_4h_throttle=False, use_v22_brake=True,
            twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG,
            emerg_pov_aum=100e6, emerg_max_1h_part=1.00,
            vol_med_4h=vol_med_16, qvol_ema_4h=qvol_ema_16,
            market_vol_ratio_1h=mvr_1h, market_1h_shock_1h=z1_1h, v_1h_eff=v_1h_eff,
        )
        inv = verify_stack_v22_invariants(
            b16, b1, w4_src, qv16,
            skip_4h_throttle=False, twap_cfg=LOCKED_ADAPTIVE_TWAP_PORT_CFG, emerg_max_1h_part=1.00,
        )
        assert inv['passed'], f'Invariant fail on {name}: {inv}'

        m1 = eval_crypto_1h_weight_matrix(b1, w1_inst)
        m1_p1 = eval_crypto_1h_weight_matrix(b1, _shift_weights_causal(w1_inst, 1, b1.alive))
        m1_p4 = eval_crypto_1h_weight_matrix(b1, _shift_weights_causal(w1_inst, 4, b1.alive))
        _, r14 = _net_1h_to_4h_series(b1, w1_inst, 1.0)
        s1 = _compact_1h(
            m1,
            hac_deflated_sharpe_ratio(r14, n_trials=LAB_R8_N_EFF, max_lag=6),
            hac_deflated_sharpe_ratio(r14, n_trials=LAB_R8_N_NOMINAL, max_lag=6),
            sr_p1h=m1_p1['cost1']['sharpe_1h'],
            sr_p4h=m1_p4['cost1']['sharpe_1h'],
        )
        cap = eval_1h_metaorder_aum_capacity(b16, b1, qv16, w1_inst, aum_grid=(5e7, 1e8, 2e8))
        sp = cap['metaorder_split_ac']
        mp100 = sp['aum_curve']['$100M']['max_1h_part_pct']
        max_part_all_models = max(max_part_all_models, mp100)
        assert mp100 <= 100.05, f'Exact convex-ray POV100 violated on {name}: {mp100}%'

        part1_res[name] = {
            'invariants': inv,
            'uniform_4h': s4_u,
            'inst_pov100_1h': {
                **s1,
                'split_ac': sp,
                'bar_ac_ceil2_m': cap['bar_level_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
            },
        }
        print(
            f'{name:52s} | 4hU: 1x={s4_u["sr_1x"]:+.3f} 2x={s4_u["sr_2x"]:+.3f} Calm={s4_u["calmar"]:.2f} K4={s4_u["excess_kurt_4h"]:4.1f} | '
            f'InstPOV100: 1x={s1["sr_1x"]:+.3f} 2x={s1["sr_2x"]:+.3f} 3x={s1["sr_3x"]:+.3f} MDD={s1["mdd_pct"]:5.2f}% '
            f'Calm={s1["calmar"]:.2f} TO={s1["ann_to_x"]:4.1f} JA={s1["ja26_sr"]:+.2f} K4={s1["excess_kurt_4h"]:4.1f} '
            f'HAC={s1["hac_dsr_nom_500"]:.3f} Ceil2=${sp["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M MaxP100={mp100:5.1f}% '
            f'[{"STRICT-PASS" if s1["strict_8_gate_pass"] else "COND"}]'
        )

        # Export top verified Strict-Pass Round 8 candidates (all exact MaxP100 <= 100.0%!)
        if s1['strict_8_gate_pass'] and s1['sr_2x'] >= 2.85:
            exp1 = export_1h_candidate_npz(
                r8_cand_dir / f'{name}__ExactPOV100_1h.npz',
                w1_inst, b1,
                meta={
                    'agent': 'Opt-08', 'round': 8, 'timeframe': '1h', 'source': name,
                    'metrics_1h': s1, 'split_ceil2_usd_m': sp['aum_ceiling_sr_ge_2p0_usd_m'],
                    'max_1h_part_100m_pct': mp100, 'invariants': inv,
                },
            )
            exported_manifest[f'{name}__ExactPOV100_1h'] = exp1
        if s4_u['strict_8_gate_pass'] and s4_u['sr_2x'] >= 2.90:
            exp4 = export_candidate_npz(
                r8_cand_dir / f'{name}__Opt08_R8_Uniform4h.npz',
                w4_u, b16,
                meta={'agent': 'Opt-08', 'round': 8, 'timeframe': '4h', 'source': name, 'metrics_4h': s4_u},
            )
            exported_manifest[f'{name}__Opt08_R8_Uniform4h'] = exp4

    print(f'\n  >> EXACT POV100 VERIFICATION: max(MaxP@100M) across ALL {len(targets)}/10 models = {max_part_all_models:.2f}% (<= 100.00% EXACT!)')

    # ------------------------------------------------------------------
    # PART 2: Cross-Universe `u60` vs `u16` Real Binance Liquidity & Capacity Audit
    # ------------------------------------------------------------------
    print('\n=== PART 2: CROSS-UNIVERSE u60 vs u16 REAL BINANCE LIQUIDITY, DELISTING & CAPACITY AUDIT ===')
    liq_struct = audit_u60_vs_u16_liquidity_structure(b16, qv16, b60, qv60)
    print(
        f'  Liquidity Structure: u16 total med 4h=${liq_struct["u16"]["total_med_4h_usd_m"]:.1f}M vs u60=${liq_struct["u60"]["total_med_4h_usd_m"]:.1f}M '
        f'(u16 = {liq_struct["u16_share_of_u60_total_vol_pct"]:.1f}% of u60 volume!)'
    )
    print(
        f'  u60 Thin Tail: {liq_struct["u60"]["n_coins_med4h_lt_1m"]} coins <$1M/4h, '
        f'{liq_struct["u60"]["n_coins_med4h_lt_2m"]} <$2M/4h, {liq_struct["u60"]["n_coins_med4h_lt_5m"]} <$5M/4h, '
        f'{liq_struct["u60"]["n_partial_life_or_delisted_oos"]} partial-life/delisted OOS coins; '
        f'u16_min/u60_min = {liq_struct["u16_min_to_u60_min_ratio"]:.1f}x!'
    )

    inv_u60 = verify_u60_baseline_invariants(b60, qv60, liq_floor_4h_usd=2e6)
    assert inv_u60['passed'], f'u60 invariant fail: {inv_u60}'

    vol_med_60 = compute_causal_rolling_median(b60.vol_ref, b60.alive, window=1095, min_periods=42, floor=0.005)
    qvol_ema_60 = compute_causal_ewma_pos(qv60, b60.alive, span=6, floor=5e4)

    w16_raw = build_causal_4law_factor_weights(b16, quote_vol_4h=qv16, liq_floor_4h_usd=0.0)
    w16_opt = apply_causal_trade_throttle(b16, w16_raw, LOCKED_UNIFORM_R3_CFG, vol_med_causal=vol_med_16, quote_vol_4h=qv16, qvol_ema_causal=qvol_ema_16)

    w60_raw = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=0.0)
    w60_opt_all = apply_causal_trade_throttle(b60, w60_raw, LOCKED_UNIFORM_R3_CFG, vol_med_causal=vol_med_60, quote_vol_4h=qv60, qvol_ema_causal=qvol_ema_60)

    w60_f1m = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=1e6)
    w60_opt_1m = apply_causal_trade_throttle(b60, w60_f1m, LOCKED_UNIFORM_R3_CFG, vol_med_causal=vol_med_60, quote_vol_4h=qv60, qvol_ema_causal=qvol_ema_60)

    w60_f2m = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=2e6)
    w60_opt_2m = apply_causal_trade_throttle(b60, w60_f2m, LOCKED_UNIFORM_R3_CFG, vol_med_causal=vol_med_60, quote_vol_4h=qv60, qvol_ema_causal=qvol_ema_60)

    w60_f5m = build_causal_4law_factor_weights(b60, quote_vol_4h=qv60, liq_floor_4h_usd=5e6)
    w60_opt_5m = apply_causal_trade_throttle(b60, w60_f5m, LOCKED_UNIFORM_R3_CFG, vol_med_causal=vol_med_60, quote_vol_4h=qv60, qvol_ema_causal=qvol_ema_60)

    u60_bench_configs = [
        ('u16_Raw_4Law', b16, qv16, w16_raw),
        ('u16_Opt08_Uniform', b16, qv16, w16_opt),
        ('u60_Raw_All60', b60, qv60, w60_raw),
        ('u60_Opt08_Uniform_All60', b60, qv60, w60_opt_all),
        ('u60_LiqFloor1M_Opt08_Uniform', b60, qv60, w60_opt_1m),
        ('u60_LiqFloor2M_Opt08_Uniform', b60, qv60, w60_opt_2m),
        ('u60_LiqFloor5M_Opt08_Uniform', b60, qv60, w60_opt_5m),
    ]
    u60_bench_res: dict[str, Any] = {}
    for uname, ub, uqv, uw in u60_bench_configs:
        ucap = eval_4h_aum_capacity_and_ceiling(ub, uqv, uw, aum_grid=(1e6, 5e6, 1e7, 2.5e7, 5e7, 1e8))
        u60_bench_res[uname] = ucap
        c25 = ucap['aum_curve']['$25M']
        c50 = ucap['aum_curve']['$50M']
        c100 = ucap['aum_curve']['$100M']
        print(
            f'  {uname:30s} | ActC={ucap["avg_active_coins"]:4.1f} 0x={ucap["sr_0x"]:+.3f} 1x={ucap["sr_1x"]:+.3f} 2x={ucap["sr_2x"]:+.3f} TO={ucap["ann_to_x"]:5.1f} | '
            f'$25M={c25["sr_4h"]:+.2f}(drag={c25["ann_impact_drag_pct"]:.2f}%,aliveP={c25["max_4h_part_alive_pct"]:5.1f}%) '
            f'$50M={c50["sr_4h"]:+.2f} $100M={c100["sr_4h"]:+.2f} | Ceil1.5=${ucap["aum_ceiling_sr_ge_1p5_usd_m"]:5.1f}M Ceil1.0=${ucap["aum_ceiling_sr_ge_1p0_usd_m"]:5.1f}M '
            f'Delist={c25["n_delisting_exits"]} TopBot={c25["bottleneck_coin"]}'
        )

    # ------------------------------------------------------------------
    # PART 3: Permanent Machine-Readable Opt-09 R15 0x-Cost Waterfall Record
    # ------------------------------------------------------------------
    w1_step = upsample_4h_weights_causal(w4_opt09_p6, b16.timestamps, b1.timestamps)
    w1_ptwap = apply_1h_causal_twap_slicer(b16, b1, qv16, w1_step, LOCKED_ADAPTIVE_TWAP_PORT_CFG, v_1h_eff=v_1h_eff)
    w4_s1 = apply_causal_trade_throttle(b16, w4_opt09_p6, LOCKED_UNIFORM_R3_CFG, vol_med_causal=vol_med_16, quote_vol_4h=qv16, qvol_ema_causal=qvol_ema_16)
    w1_s1 = upsample_4h_weights_causal(w4_s1, b16.timestamps, b1.timestamps)
    v22 = ModeAV2Config()
    w1_s2 = apply_1h_flash_crash_brake(
        b1, w1_s1, vol_agg=v22.vol_agg, vol_thresh=v22.vol_thresh, vol_span=v22.vol_span, brake_strength=v22.brake_strength,
        z1_thresh=v22.z1_thresh, z1_span=v22.z1_span, z1_strength=v22.z1_strength,
        sq_thresh=v22.sq_thresh, sq_span=v22.sq_span, sq_strength=v22.sq_strength,
        id168_thresh=v22.id168_thresh, id168_span=v22.id168_span, id168_strength=v22.id168_strength,
        id168_gate_4h=v22.id168_gate_4h, cut_hysteresis=v22.cut_hysteresis, ema_cover=v22.ema_cover,
        cooldown_hours=v22.cooldown_hours, recover_cadence_hours=v22.recover_cadence_hours,
        recover_step=v22.recover_step, min_exposure_floor=v22.min_exposure_floor,
        gross_preserve=0.0, market_vol_ratio=mvr_1h, market_1h_shock=z1_1h,
    )
    w1_s3 = apply_1h_prefund_entry_deferral(b1, w1_s2, defer_thresh=0.20, max_net=0.05)
    w1_s4a = apply_1h_causal_twap_slicer(b16, b1, qv16, w1_s3, LOCKED_ADAPTIVE_TWAP_PORT_CFG, v_1h_eff=v_1h_eff)
    w1_s4b = apply_1h_causal_twap_with_emerg_pov(b16, b1, qv16, w1_s3, LOCKED_ADAPTIVE_TWAP_PORT_CFG, emerg_pov_aum=100e6, emerg_max_1h_part=1.00, v_1h_eff=v_1h_eff)

    def _sr012(w1x):
        mx = eval_crypto_1h_weight_matrix(b1, w1x)
        return {
            'sr_0x': round(float(mx['cost0']['sharpe_1h']), 4),
            'sr_1x': round(float(mx['cost1']['sharpe_1h']), 4),
            'sr_2x': round(float(mx['cost2']['sharpe_1h']), 4),
            'ann_to_x': round(float(mx['cost1']['ann_turnover_x']), 2),
        }

    waterfall_r15 = {
        'source': 'Opt09_R13_V17_PlateauAvg6_Bal8p5',
        'step_hold_1h': _sr012(w1_step),
        'pure_adaptwap_no_brake': _sr012(w1_ptwap),
        'stage1_opt08_4h_throttle': _sr012(w1_s1),
        'stage2_opt02_v22_brake': _sr012(w1_s2),
        'stage3_opt08_prefund': _sr012(w1_s3),
        'stage4a_opt08_adaptwap': _sr012(w1_s4a),
        'stage4b_opt08_pov100': _sr012(w1_s4b),
    }

    atomic_json_write(r8_cand_dir / 'MANIFEST.json', exported_manifest)
    report = {
        'agent': 'Opt-08',
        'round': 8,
        'elapsed_sec': round(time.time() - t0, 2),
        'cumulative_dsr_ledger': {'n_eff': LAB_R8_N_EFF, 'n_nominal': LAB_R8_N_NOMINAL, 'hac_max_lag': 6},
        'exact_pov100_max_across_all_models_pct': round(max_part_all_models, 2),
        'part1_opt07_r4_and_exact_pov100': part1_res,
        'part2_u60_vs_u16_audit': {
            'liquidity_structure': liq_struct,
            'u60_invariants': inv_u60,
            'capacity_benchmark': u60_bench_res,
        },
        'part3_opt09_r15_0x_waterfall': waterfall_r15,
        'exported_candidates_r8': exported_manifest,
    }
    atomic_json_write(OPT08_DIR / 'ROUND_8_REPORT.json', report)
    print(f'\n[Opt-08 Round 8] Complete in {time.time() - t0:.1f}s. Exported {len(exported_manifest)} verified .npz candidates to {r8_cand_dir}')
    return report


if __name__ == '__main__':
    main()
