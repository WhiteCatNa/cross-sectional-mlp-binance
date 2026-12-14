"""Round 5 Runner: Opt-07 R2 All-40F PreReg Uniform Stacking + 1h Causal TWAP Slicer & Dual Metaorder Capacity.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling artifacts (`Opt-07`, `Opt-02`).

Obeys Supervisor 1 P2 Conditions strictly:
1. Applies ONE single locked uniform overlay (`LOCKED_UNIFORM_R3_CFG`) across all 8 `Opt07_R2_*`
   candidates with ZERO per-model picking (and documents the no-double-throttle ablation separately).
2. Uses updated lab-wide cumulative DSR ledger (`N_eff=185`, `N_nominal=350`, Newey-West HAC lag=6).

Exports verified strict-pass 4h & 1h `.npz` candidates into `candidates_r5_opt07r2/`.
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
    apply_1h_flash_crash_brake,
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    CHAMPION_PATHS,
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
    paired_block_bootstrap_sharpe_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    eval_binance_vip_fee_tiers,
    export_1h_candidate_npz,
    run_triple_agent_1h_stack,
    simulate_api_blackout_stress,
    simulate_partial_fill_and_min_notional,
    verify_triple_stack_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    LOCKED_ADAPTIVE_TWAP_COIN_CFG,
    LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    TwapSlicerConfig,
    apply_1h_causal_twap_slicer,
    eval_1h_metaorder_aum_capacity,
    map_causal_4h_qvol_to_1h,
    verify_twap_slicer_invariants,
)

# Conservative lab-wide cumulative trials ledger (Opt-10 R3: 321/175 + R4: 6 + R5: 23)
LAB_R5_N_EFF = 185
LAB_R5_N_NOMINAL = 350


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
        'ann_vol_pct': round(float(m['cost1']['ann_vol_pct']), 2),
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
        'dsr_eff_185': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_185': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_350': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_350': round(float(dsr_nom['hac_dsr_prob']), 4),
        'strict_8_gate_pass': strict_8,
    }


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
        'dsr_eff_185': round(float(dsr_eff['dsr_prob']), 4),
        'hac_dsr_eff_185': round(float(dsr_eff['hac_dsr_prob']), 4),
        'dsr_nom_350': round(float(dsr_nom['dsr_prob']), 4),
        'hac_dsr_nom_350': round(float(dsr_nom['hac_dsr_prob']), 4),
        'strict_8_gate_pass': strict_8,
    }
    if sr_p1h is not None:
        res['sr_1x_p1h'] = round(float(sr_p1h), 4)
        res['ret_p1h_pct'] = round(100.0 * float(sr_p1h) / max(float(c1['sharpe_1h']), 1e-6), 2)
    if sr_p4h is not None:
        res['sr_1x_p4h'] = round(float(sr_p4h), 4)
        res['ret_p4h_pct'] = round(100.0 * float(sr_p4h) / max(float(c1['sharpe_1h']), 1e-6), 2)
    return res


def _run_1h_only_brake_prefund(
    bundle_4h,
    bundle_1h,
    w4_base: np.ndarray,
    *,
    market_vol_ratio_1h: np.ndarray,
    max_net: float = 0.05,
) -> np.ndarray:
    """1h-only causal execution overlay (NO redundant 4h throttle) for pre-throttled ensembles."""
    w1 = upsample_4h_weights_causal(w4_base, bundle_4h.timestamps, bundle_1h.timestamps)
    w1 = apply_1h_flash_crash_brake(
        bundle_1h,
        w1,
        market_vol_ratio=market_vol_ratio_1h,
        max_coin=0.18,
        max_gross=2.0,
        max_net=max_net,
        gross_preserve=0.0,
    )
    w1 = apply_1h_prefund_entry_deferral(
        bundle_1h,
        w1,
        defer_thresh=0.20,
        max_coin=0.18,
        max_gross=2.0,
        max_net=max_net,
    )
    return w1


def main() -> dict[str, Any]:
    t0 = time.time()
    print('[Opt-08 Round 5] Opt-07 R2 All-40F Uniform Stacking + 1h Causal TWAP Slicer & Dual Metaorder Capacity')
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    quote_vol_4h = load_causal_4h_quote_vol(bundle_4h)

    vol_med_4h = compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    qvol_ema_4h = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)
    mvr_1h = compute_causal_market_vol_ratio(bundle_1h, agg='median')
    v_1h_eff = map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, quote_vol_4h)

    opt07_dir = OPT08_DIR.parent / 'agent07_ensemble_risk' / 'candidates'
    r2_files = sorted(opt07_dir.glob('Opt07_R2_*_oos.npz'))
    assert len(r2_files) == 8, f'Expected 8 Opt07_R2 candidates, found {len(r2_files)}'

    r5_cand_dir = OPT08_DIR / 'candidates_r5_opt07r2'
    r5_cand_dir.mkdir(parents=True, exist_ok=True)
    for old_f in r5_cand_dir.glob('*'):
        if old_f.is_file():
            old_f.unlink()

    exported_manifest: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # PART 1: Strictly Uniform Locked Evaluation of ALL 8 Opt07_R2 Models
    # ------------------------------------------------------------------
    print(f'\n=== PART 1: STRICTLY UNIFORM LOCKED EVALUATION OF ALL 8 Opt07_R2 CANDIDATES (ZERO TUNING) ===')
    print(f'Cumulative Lab DSR Ledger: N_eff={LAB_R5_N_EFF}, N_nominal={LAB_R5_N_NOMINAL} (4h UTC compounded, HAC lag=6)\n')

    part1_results: dict[str, Any] = {}
    cached_w1_tri: dict[str, np.ndarray] = {}
    cached_w4_base: dict[str, np.ndarray] = {}

    for p in r2_files:
        name = p.stem.replace('_oos', '')
        w4_base = _load_any_4h(p)
        cached_w4_base[name] = w4_base

        w4_opt, w1_tri = run_triple_agent_1h_stack(
            bundle_4h, bundle_1h, w4_base, quote_vol_4h,
            throttle_cfg=LOCKED_UNIFORM_R3_CFG,
            vol_med_4h=vol_med_4h,
            qvol_ema_4h=qvol_ema_4h,
            market_vol_ratio_1h=mvr_1h,
        )
        cached_w1_tri[name] = w1_tri

        inv = verify_triple_stack_invariants(bundle_4h, bundle_1h, w4_base, quote_vol_4h)
        assert inv['passed'], f'Invariant check failed on {name}: {inv}'

        # 4h baseline & 4h uniform
        m4_base = eval_crypto_weight_matrix(bundle_4h, w4_base)
        m4_opt = eval_crypto_weight_matrix(bundle_4h, w4_opt)
        r4_b1 = _net_4h_series(bundle_4h, w4_base, cost_mult=1.0)
        r4_b2 = _net_4h_series(bundle_4h, w4_base, cost_mult=2.0)
        r4_o1 = _net_4h_series(bundle_4h, w4_opt, cost_mult=1.0)
        r4_o2 = _net_4h_series(bundle_4h, w4_opt, cost_mult=2.0)
        dsr4_b_eff = hac_deflated_sharpe_ratio(r4_b1, n_trials=LAB_R5_N_EFF, max_lag=6)
        dsr4_b_nom = hac_deflated_sharpe_ratio(r4_b1, n_trials=LAB_R5_N_NOMINAL, max_lag=6)
        dsr4_o_eff = hac_deflated_sharpe_ratio(r4_o1, n_trials=LAB_R5_N_EFF, max_lag=6)
        dsr4_o_nom = hac_deflated_sharpe_ratio(r4_o1, n_trials=LAB_R5_N_NOMINAL, max_lag=6)
        boot4_2x = paired_block_bootstrap_sharpe_delta(r4_b2, r4_o2)

        # 1h triple stack
        w1_base_step = upsample_4h_weights_causal(w4_base, bundle_4h.timestamps, bundle_1h.timestamps)
        m1_tri = eval_crypto_1h_weight_matrix(bundle_1h, w1_tri)
        m1_p1 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_tri, 1, bundle_1h.alive))
        m1_p4 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_tri, 4, bundle_1h.alive))

        _, r14_b1 = _net_1h_to_4h_series(bundle_1h, w1_base_step, cost_mult=1.0)
        _, r14_b2 = _net_1h_to_4h_series(bundle_1h, w1_base_step, cost_mult=2.0)
        _, r14_t1 = _net_1h_to_4h_series(bundle_1h, w1_tri, cost_mult=1.0)
        _, r14_t2 = _net_1h_to_4h_series(bundle_1h, w1_tri, cost_mult=2.0)
        dsr1_eff = hac_deflated_sharpe_ratio(r14_t1, n_trials=LAB_R5_N_EFF, max_lag=6)
        dsr1_nom = hac_deflated_sharpe_ratio(r14_t1, n_trials=LAB_R5_N_NOMINAL, max_lag=6)
        boot1_1x = paired_block_bootstrap_sharpe_delta(r14_b1, r14_t1)
        boot1_2x = paired_block_bootstrap_sharpe_delta(r14_b2, r14_t2)

        cap_base = eval_1h_metaorder_aum_capacity(bundle_4h, bundle_1h, quote_vol_4h, w1_base_step, aum_grid=(1e6, 2.5e7, 5e7, 1e8))
        cap_tri = eval_1h_metaorder_aum_capacity(bundle_4h, bundle_1h, quote_vol_4h, w1_tri, aum_grid=(1e6, 2.5e7, 5e7, 1e8))

        s4_base = _compact_4h(m4_base, dsr4_b_eff, dsr4_b_nom)
        s4_opt = _compact_4h(m4_opt, dsr4_o_eff, dsr4_o_nom)
        s1_tri = _compact_1h(
            m1_tri, dsr1_eff, dsr1_nom,
            sr_p1h=m1_p1['cost1']['sharpe_1h'],
            sr_p4h=m1_p4['cost1']['sharpe_1h'],
        )

        part1_results[name] = {
            'source_path': str(p),
            'invariants': inv,
            'base_4h': s4_base,
            'uniform_4h': {**s4_opt, 'boot_2x_vs_base': boot4_2x},
            'triple_1h': {
                **s1_tri,
                'boot_1x_vs_base': boot1_1x,
                'boot_2x_vs_base': boot1_2x,
                'aum_ceiling_base_bar_sr2_m': cap_base['bar_level_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
                'aum_ceiling_tri_bar_sr2_m': cap_tri['bar_level_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
                'aum_ceiling_tri_split_sr2_m': cap_tri['metaorder_split_ac']['aum_ceiling_sr_ge_2p0_usd_m'],
                'aum_ceiling_tri_split_sr15_m': cap_tri['metaorder_split_ac']['aum_ceiling_sr_ge_1p5_usd_m'],
            },
        }

        tag4 = 'STRICT-PASS' if s4_opt['strict_8_gate_pass'] else 'COND/FAIL'
        tag1 = 'STRICT-PASS' if s1_tri['strict_8_gate_pass'] else 'COND/FAIL'
        print(
            f'{name:52s} | '
            f'4hU: 1x={s4_opt["sr_1x"]:+.3f} 2x={s4_opt["sr_2x"]:+.3f} BE={s4_opt["be_x"]:4.1f}x TO={s4_opt["ann_to_x"]:4.1f} JA={s4_opt["ja26_sr"]:+.2f} K4={s4_opt["excess_kurt_4h"]:4.1f} [{tag4}] | '
            f'1hT: 1x={s1_tri["sr_1x"]:+.3f} 2x={s1_tri["sr_2x"]:+.3f} 3x={s1_tri["sr_3x"]:+.3f} JA={s1_tri["ja26_sr"]:+.2f} K4={s1_tri["excess_kurt_4h"]:4.1f} HAC={s1_tri["hac_dsr_nom_350"]:.3f} Ceil2=${cap_tri["metaorder_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M [{tag1}]'
        )

        # Export top verified Strict-Pass 4h Uniform & 1h TripleStack candidates
        if s4_opt['strict_8_gate_pass'] and s4_opt['sr_2x'] >= 2.38:
            exp4 = export_candidate_npz(
                r5_cand_dir / f'{name}__Opt08_R5_Uniform4h.npz',
                w4_opt,
                bundle_4h,
                meta={
                    'agent': 'Opt-08',
                    'round': 5,
                    'timeframe': '4h',
                    'source': name,
                    'uniform_cfg': dataclasses.asdict(LOCKED_UNIFORM_R3_CFG),
                    'metrics_4h': s4_opt,
                    'invariants': inv,
                },
            )
            exported_manifest[f'{name}__Opt08_R5_Uniform4h'] = exp4
        if s1_tri['strict_8_gate_pass'] and s1_tri['sr_2x'] >= 2.43:
            exp1 = export_1h_candidate_npz(
                r5_cand_dir / f'{name}__Opt08_R5_Triple1h.npz',
                w1_tri,
                bundle_1h,
                meta={
                    'agent': 'Opt-08',
                    'round': 5,
                    'timeframe': '1h',
                    'source': name,
                    'stack': 'Opt07_R2 -> Opt08_LOCKED_UNIFORM_R3_CFG(4h) -> Opt02_1hBrake -> Opt08_PreFund(hrs%8==6)',
                    'metrics_1h': s1_tri,
                    'invariants': inv,
                },
            )
            exported_manifest[f'{name}__Opt08_R5_Triple1h'] = exp1

    # ------------------------------------------------------------------
    # PART 2: Architectural Ablation — No-Double-Throttle Law on LowTO_Apex
    # ------------------------------------------------------------------
    print('\n=== PART 2: ARCHITECTURAL ABLATION — NO-DOUBLE-THROTTLE LAW ON PRE-THROTTLED LowTO_Apex ===')
    apex_name = 'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0'
    w4_apex = cached_w4_base[apex_name]
    w1_apex_nodbl = _run_1h_only_brake_prefund(bundle_4h, bundle_1h, w4_apex, market_vol_ratio_1h=mvr_1h)
    # Verify exact invariants on 1h-only stack using verify_triple_stack_invariants style check
    inv_apex_nodbl = verify_twap_slicer_invariants(
        bundle_4h, bundle_1h, quote_vol_4h, w1_apex_nodbl, TwapSlicerConfig(slice_mode='none')
    )
    # Also verify exact sign-odd & causality end-to-end on _run_1h_only_brake_prefund
    oos4 = int(bundle_4h.timestamps.searchsorted(pd.Timestamp('2024-01-01'), side='left'))
    s4_0, s4_1, cut4 = max(0, oos4 - 40), min(len(bundle_4h.timestamps), oos4 + 300), 180
    s1_0 = int(bundle_1h.timestamps.searchsorted(bundle_4h.timestamps[s4_0], side='left'))
    s1_1 = int(bundle_1h.timestamps.searchsorted(bundle_4h.timestamps[s4_1 - 1] + pd.Timedelta(hours=3), side='right'))
    cut1 = int(bundle_1h.timestamps[s1_0:s1_1].searchsorted(bundle_4h.timestamps[s4_0 + cut4] + pd.Timedelta(hours=3), side='left'))
    sb4 = dataclasses.replace(bundle_4h, timestamps=bundle_4h.timestamps[s4_0:s4_1], alive=bundle_4h.alive[s4_0:s4_1].copy())
    sb1 = dataclasses.replace(
        bundle_1h,
        timestamps=bundle_1h.timestamps[s1_0:s1_1],
        alive=bundle_1h.alive[s1_0:s1_1].copy(),
        X_odd=bundle_1h.X_odd[s1_0:s1_1].copy(),
        v6=bundle_1h.v6[s1_0:s1_1].copy(),
        vol_ref=bundle_1h.vol_ref[s1_0:s1_1].copy(),
    )
    sw4 = w4_apex[s4_0:s4_1].copy()
    smvr = compute_causal_market_vol_ratio(sb1, agg='median')
    w1_c = _run_1h_only_brake_prefund(sb4, sb1, sw4, market_vol_ratio_1h=smvr)
    sw4_p = sw4.copy()
    sw4_p[cut4 + 1:] = -2.0 * sw4_p[cut4 + 1:] + 0.05
    sb1_p = dataclasses.replace(sb1, X_odd=sb1.X_odd.copy(), v6=sb1.v6.copy())
    sb1_p.X_odd[cut1 + 1:] = 0.9
    sb1_p.v6[cut1 + 1:] *= 7.0
    w1_p = _run_1h_only_brake_prefund(sb4, sb1_p, sw4_p, market_vol_ratio_1h=compute_causal_market_vol_ratio(sb1_p, agg='median'))
    sb1_f = dataclasses.replace(sb1, X_odd=(-sb1.X_odd).astype(np.float32))
    w1_f = _run_1h_only_brake_prefund(sb4, sb1_f, (-sw4).astype(np.float32), market_vol_ratio_1h=smvr)
    nodbl_caus = float(np.max(np.abs(w1_c[:cut1 + 1] - w1_p[:cut1 + 1])))
    nodbl_odd = float(np.max(np.abs(w1_c + w1_f)))
    assert nodbl_caus == 0.0 and nodbl_odd == 0.0

    m1_apex_nd = eval_crypto_1h_weight_matrix(bundle_1h, w1_apex_nodbl)
    m1_apex_nd_p1 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_apex_nodbl, 1, bundle_1h.alive))
    m1_apex_nd_p4 = eval_crypto_1h_weight_matrix(bundle_1h, _shift_weights_causal(w1_apex_nodbl, 4, bundle_1h.alive))
    _, r14_nd1 = _net_1h_to_4h_series(bundle_1h, w1_apex_nodbl, cost_mult=1.0)
    _, r14_nd2 = _net_1h_to_4h_series(bundle_1h, w1_apex_nodbl, cost_mult=2.0)
    _, r14_ab1 = _net_1h_to_4h_series(bundle_1h, upsample_4h_weights_causal(w4_apex, bundle_4h.timestamps, bundle_1h.timestamps), cost_mult=1.0)
    _, r14_ab2 = _net_1h_to_4h_series(bundle_1h, upsample_4h_weights_causal(w4_apex, bundle_4h.timestamps, bundle_1h.timestamps), cost_mult=2.0)
    dsr_nd_eff = hac_deflated_sharpe_ratio(r14_nd1, n_trials=LAB_R5_N_EFF, max_lag=6)
    dsr_nd_nom = hac_deflated_sharpe_ratio(r14_nd1, n_trials=LAB_R5_N_NOMINAL, max_lag=6)
    s1_apex_nd = _compact_1h(
        m1_apex_nd, dsr_nd_eff, dsr_nd_nom,
        sr_p1h=m1_apex_nd_p1['cost1']['sharpe_1h'],
        sr_p4h=m1_apex_nd_p4['cost1']['sharpe_1h'],
    )
    cap_apex_nd = eval_1h_metaorder_aum_capacity(bundle_4h, bundle_1h, quote_vol_4h, w1_apex_nodbl, aum_grid=(1e6, 2.5e7, 5e7, 1e8, 1.5e8))
    part2_ablation = {
        'model': apex_name,
        'note': 'Architectural ablation (separate from uniform table): LowTO_Apex already embeds Opt-07 deadband; skipping redundant 4h throttle avoids double-throttling.',
        'invariants': {
            **inv_apex_nodbl,
            'end_to_end_causal_err': nodbl_caus,
            'end_to_end_sign_odd_err': nodbl_odd,
        },
        'metrics_1h': s1_apex_nd,
        'boot_1x_vs_base': paired_block_bootstrap_sharpe_delta(r14_ab1, r14_nd1),
        'boot_2x_vs_base': paired_block_bootstrap_sharpe_delta(r14_ab2, r14_nd2),
        'aum_capacity': cap_apex_nd,
    }
    print(
        f'  LowTO_Apex Base4h       : 1x={part1_results[apex_name]["base_4h"]["sr_1x"]:+.3f} 2x={part1_results[apex_name]["base_4h"]["sr_2x"]:+.3f} 3x={part1_results[apex_name]["base_4h"]["sr_3x"]:+.3f} TO={part1_results[apex_name]["base_4h"]["ann_to_x"]:4.1f} Calm={part1_results[apex_name]["base_4h"]["calmar"]:.2f} JA={part1_results[apex_name]["base_4h"]["ja26_sr"]:+.2f} K4={part1_results[apex_name]["base_4h"]["excess_kurt_4h"]:4.1f}'
    )
    print(
        f'  LowTO_Apex DoubleThr 1h : 1x={part1_results[apex_name]["triple_1h"]["sr_1x"]:+.3f} 2x={part1_results[apex_name]["triple_1h"]["sr_2x"]:+.3f} 3x={part1_results[apex_name]["triple_1h"]["sr_3x"]:+.3f} TO={part1_results[apex_name]["triple_1h"]["ann_to_x"]:4.1f} Calm={part1_results[apex_name]["triple_1h"]["calmar"]:.2f} JA={part1_results[apex_name]["triple_1h"]["ja26_sr"]:+.2f} K4={part1_results[apex_name]["triple_1h"]["excess_kurt_4h"]:4.1f} Ceil2=${part1_results[apex_name]["triple_1h"]["aum_ceiling_tri_split_sr2_m"]:.1f}M'
    )
    print(
        f'  LowTO_Apex 1hOnly (NoDT): 1x={s1_apex_nd["sr_1x"]:+.3f} 2x={s1_apex_nd["sr_2x"]:+.3f} 3x={s1_apex_nd["sr_3x"]:+.3f} TO={s1_apex_nd["ann_to_x"]:4.1f} Calm={s1_apex_nd["calmar"]:.2f} JA={s1_apex_nd["ja26_sr"]:+.2f} K4={s1_apex_nd["excess_kurt_4h"]:4.1f} HAC={s1_apex_nd["hac_dsr_nom_350"]:.3f} Ceil2=${cap_apex_nd["metaorder_split_ac"]["aum_ceiling_sr_ge_2p0_usd_m"]:.1f}M [{"STRICT-PASS" if s1_apex_nd["strict_8_gate_pass"] else "COND"}]'
    )
    if s1_apex_nd['strict_8_gate_pass']:
        exp_nd = export_1h_candidate_npz(
            r5_cand_dir / f'{apex_name}__Opt08_R5_1hBrakePreFund_NoDT.npz',
            w1_apex_nodbl,
            bundle_1h,
            meta={
                'agent': 'Opt-08',
                'round': 5,
                'timeframe': '1h',
                'tag': 'architecture_ablation_no_double_throttle',
                'source': apex_name,
                'metrics_1h': s1_apex_nd,
                'invariants': part2_ablation['invariants'],
            },
        )
        exported_manifest[f'{apex_name}__Opt08_R5_1hBrakePreFund_NoDT'] = exp_nd

    # ------------------------------------------------------------------
    # PART 3: 1h Sub-Bar Causal TWAP Slicer Benchmark (Dual AC Models)
    # ------------------------------------------------------------------
    print('\n=== PART 3: 1H SUB-BAR CAUSAL TWAP SLICER BENCHMARK ($1M..$150M, DUAL BAR-LEVEL & METAORDER-SPLIT AC) ===')
    # Build 4 top Triple-Agent 1h Champions for TWAP benchmarking
    opt07_r1_ulk = _load_any_4h(opt07_dir / 'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos.npz')
    _, w1_r1_ulk = run_triple_agent_1h_stack(
        bundle_4h, bundle_1h, opt07_r1_ulk, quote_vol_4h,
        throttle_cfg=LOCKED_UNIFORM_R3_CFG, vol_med_4h=vol_med_4h, qvol_ema_4h=qvol_ema_4h, market_vol_ratio_1h=mvr_1h,
    )
    v16_h2_bal = _load_any_4h(CHAMPION_PATHS['Hier2L_Balanced_8p5'])
    _, w1_v16_bal = run_triple_agent_1h_stack(
        bundle_4h, bundle_1h, v16_h2_bal, quote_vol_4h,
        throttle_cfg=LOCKED_UNIFORM_R3_CFG, vol_med_4h=vol_med_4h, qvol_ema_4h=qvol_ema_4h, market_vol_ratio_1h=mvr_1h,
    )

    twap_targets: list[tuple[str, np.ndarray]] = [
        ('Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h', cached_w1_tri['Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0']),
        ('Opt07_R2_PreReg40F_EqSeed_LowTO_Apex__1hNoDT', w1_apex_nodbl),
        ('Opt07_R1_Hier2L_UltraLowKurt_Bal__Tri1h', w1_r1_ulk),
        ('V16_Hier2L_Balanced_8p5__Tri1h', w1_v16_bal),
    ]
    twap_modes: list[tuple[str, TwapSlicerConfig]] = [
        ('OneShot_K1', TwapSlicerConfig(slice_mode='none')),
        ('TWAP_2h_K2', TwapSlicerConfig(slice_mode='fixed', fixed_k=2)),
        ('TWAP_4h_K4', TwapSlicerConfig(slice_mode='fixed', fixed_k=4)),
        ('Adaptive_Port_50M', LOCKED_ADAPTIVE_TWAP_PORT_CFG),
        ('Adaptive_Coin_50M', LOCKED_ADAPTIVE_TWAP_COIN_CFG),
    ]

    part3_twap: dict[str, Any] = {}
    exported_twap_w1: dict[str, np.ndarray] = {}

    for cname, w1_src in twap_targets:
        print(f'\n  >> {cname}')
        part3_twap[cname] = {}
        for mname, tcfg in twap_modes:
            w1_sl, diag = apply_1h_causal_twap_slicer(
                bundle_4h, bundle_1h, quote_vol_4h, w1_src, tcfg, v_1h_eff=v_1h_eff, return_diagnostics=True
            )
            inv_t = verify_twap_slicer_invariants(bundle_4h, bundle_1h, quote_vol_4h, w1_src, tcfg)
            assert inv_t['passed'], f'TWAP invariant fail {cname}/{mname}: {inv_t}'
            m1_sl = eval_crypto_1h_weight_matrix(bundle_1h, w1_sl)
            _, r14_sl = _net_1h_to_4h_series(bundle_1h, w1_sl, cost_mult=1.0)
            dsr_eff = hac_deflated_sharpe_ratio(r14_sl, n_trials=LAB_R5_N_EFF, max_lag=6)
            dsr_nom = hac_deflated_sharpe_ratio(r14_sl, n_trials=LAB_R5_N_NOMINAL, max_lag=6)
            s1_sl = _compact_1h(m1_sl, dsr_eff, dsr_nom)
            cap = eval_1h_metaorder_aum_capacity(
                bundle_4h, bundle_1h, quote_vol_4h, w1_sl, aum_grid=(1e6, 2.5e7, 5e7, 1e8, 1.5e8)
            )
            part3_twap[cname][mname] = {
                'config': dataclasses.asdict(tcfg),
                'diagnostics': diag,
                'invariants': inv_t,
                'metrics_1h': s1_sl,
                'capacity': cap,
            }
            sp_c = cap['metaorder_split_ac']
            bl_c = cap['bar_level_ac']
            print(
                f'     {mname:18s}: 1x={s1_sl["sr_1x"]:+.3f} 2x={s1_sl["sr_2x"]:+.3f} TO={s1_sl["ann_to_x"]:4.1f} '
                f'JA={s1_sl["ja26_sr"]:+.2f} K4={s1_sl["excess_kurt_4h"]:4.1f} | '
                f'SplitAC: $25M={sp_c["aum_curve"]["$25M"]["sr_1h"]:+.2f} $50M={sp_c["aum_curve"]["$50M"]["sr_1h"]:+.2f} '
                f'$100M={sp_c["aum_curve"]["$100M"]["sr_1h"]:+.2f} $150M={sp_c["aum_curve"]["$150M"]["sr_1h"]:+.2f} '
                f'Ceil2=${sp_c["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M (BarCeil2=${bl_c["aum_ceiling_sr_ge_2p0_usd_m"]:5.1f}M) '
                f'MaxP@100M={sp_c["aum_curve"]["$100M"]["max_1h_part_pct"]:5.1f}%'
            )
            if mname == 'Adaptive_Port_50M':
                exported_twap_w1[cname] = w1_sl
                if s1_sl['strict_8_gate_pass']:
                    exp_tw = export_1h_candidate_npz(
                        r5_cand_dir / f'{cname}__AdaptiveTWAP_Port50M.npz',
                        w1_sl,
                        bundle_1h,
                        meta={
                            'agent': 'Opt-08',
                            'round': 5,
                            'timeframe': '1h',
                            'source': cname,
                            'twap_cfg': dataclasses.asdict(tcfg),
                            'metrics_1h': s1_sl,
                            'capacity_ceilings_usd_m': {
                                'metaorder_split_sr2': sp_c['aum_ceiling_sr_ge_2p0_usd_m'],
                                'metaorder_split_sr15': sp_c['aum_ceiling_sr_ge_1p5_usd_m'],
                                'bar_level_sr2': bl_c['aum_ceiling_sr_ge_2p0_usd_m'],
                                'bar_level_sr15': bl_c['aum_ceiling_sr_ge_1p5_usd_m'],
                            },
                            'invariants': inv_t,
                        },
                    )
                    exported_manifest[f'{cname}__AdaptiveTWAP_Port50M'] = exp_tw

    # ------------------------------------------------------------------
    # PART 4: Live Binance Operational Stress on Top All-40F PreReg Champions
    # ------------------------------------------------------------------
    print('\n=== PART 4: LIVE BINANCE OPERATIONAL STRESS (VIP TIERS, BLACKOUTS, PARTIAL FILLS, $20 MIN-LOT) ===')
    op_targets = [
        ('Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h', cached_w1_tri['Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0']),
        ('Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h_AdapTWAP', exported_twap_w1['Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h']),
        ('Opt07_R2_PreReg40F_EqSeed_LowTO_Apex__1hNoDT', w1_apex_nodbl),
    ]
    part4_ops: dict[str, Any] = {}
    for oname, ow1 in op_targets:
        vip = eval_binance_vip_fee_tiers(bundle_1h, ow1)
        blk = simulate_api_blackout_stress(bundle_1h, ow1, durations_h=(4, 8, 24), n_mc=200, seed=20260808)
        pfl = simulate_partial_fill_and_min_notional(bundle_1h, ow1, seed=20260808)
        part4_ops[oname] = {'vip_tiers': vip, 'api_blackout': blk, 'partial_fill_and_min_lot': pfl}
        print(
            f'  {oname:56s} | VIP3={vip["VIP3_Inst_2p2bp"]["sr_1h"]:+.3f} VIP1={vip["VIP1_Canonical_4p0bp"]["sr_1h"]:+.3f} '
            f'VIP0={vip["VIP0_Retail_5p0bp"]["sr_1h"]:+.3f} | CrashBlk={blk["worst_6x8h_crash_blackout"]["sr_1h"]:+.3f} '
            f'({blk["worst_crash_sr_retention_pct"]:.1f}%) MC24hP05={blk["monte_carlo_outages"]["blackout_24h"]["sr_p05_worst"]:+.3f} | '
            f'PF85={pfl["partial_fill_85pct"]["sr_1h"]:+.3f} $50k={pfl["min_notional_20usd_accounts"]["$50k"]["sr_1h"]:+.3f}'
        )

    # Write manifest & Round 5 JSON report
    atomic_json_write(r5_cand_dir / 'MANIFEST.json', exported_manifest)
    report = {
        'agent': 'Opt-08',
        'round': 5,
        'elapsed_sec': round(time.time() - t0, 2),
        'locked_uniform_4h_cfg': dataclasses.asdict(LOCKED_UNIFORM_R3_CFG),
        'cumulative_dsr_ledger': {
            'n_eff': LAB_R5_N_EFF,
            'n_nominal': LAB_R5_N_NOMINAL,
            'hac_max_lag': 6,
            'clock': '4h_utc_compounded',
        },
        'part1_opt07_r2_uniform': part1_results,
        'part2_no_double_throttle_ablation': part2_ablation,
        'part3_twap_slicer_benchmark': part3_twap,
        'part4_live_binance_ops': part4_ops,
        'exported_candidates_r5': exported_manifest,
    }
    atomic_json_write(OPT08_DIR / 'ROUND_5_REPORT.json', report)
    print(f'\n[Opt-08 Round 5] Complete in {time.time() - t0:.1f}s. Exported {len(exported_manifest)} verified .npz candidates to {r5_cand_dir}')
    return report


if __name__ == '__main__':
    main()
