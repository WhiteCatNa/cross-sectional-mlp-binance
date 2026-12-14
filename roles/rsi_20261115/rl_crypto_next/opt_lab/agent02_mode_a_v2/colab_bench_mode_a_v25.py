"""Colab CPU Benchmark Runner for Mode A v2.4-hr6 & Mode A v2.5 (Agent 02 -> Opt-16 Execution).

CLOUD RULE V4: Intended ONLY for Colab CPU execution (NEVER run locally on Mac).
Runs strictly on frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`).

Evaluates ALL Mode A v2.3 / v2.4-hr6 / v2.5 variants on:
1. Canonical UTC 4h-compounded Sharpe (`0x/1x/2x/3x`, `sqrt(2190)`) + explicit Lo-MacKinlay VR audit
2. Dual `funding_lag = 1` vs `funding_lag = 2` execution parity audit
3. Event concentration audit (`top2_bar_kurtosis_share_pct`, `top1/3/5_pos_delta_share_pct`,
   `ex_top3_pos_delta_bars_delta_sr_4h`, `ex_oct10_delta_sr_4h`, `eff_num_pos_delta_bars`, `n_brake_episodes`)
4. Exact 12,870-split CSCV/PBO computed strictly on UTC 4h compounded returns
5. +1h execution-latency stress, 6 disjoint half-year regimes, 3-champion pre-scaled ensemble
6. Full-OOS hard invariants (`0.00e+00` causality, sign-odd, perm, hr%8==7 poison, scale-down-only, Hard C0)
7. Verified v2.5 strict-C0 candidate `.npz` export into `candidates_v25/` + `ROUND_6_COLAB_REPORT.json`.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import HourlyMarketBundle, load_hourly_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    BARS_PER_YEAR_4H,
    PRE2024_V6_P99,
    ModeAV2Config,
    apply_1h_firm_ntb_filter,
    apply_1h_mode_a_v2,
    deflated_sharpe_ratio_4h,
    eval_1h_as_utc_4h_compounded,
    eval_overlay_concentration_vs_base,
    make_v23_legacy_config,
    make_v24_hr6_fixed_config,
    make_v25_sparse_causal_q_config,
    make_v25_sparse_continuous_p95_config,
    make_v25_sparse_hr6_fund_config,
    make_v25_sparse_low_to_config,
    make_v25_sparse_pre2024_config,
    paired_block_bootstrap_delta_sr_4h,
)

OUT_DIR = Path(__file__).resolve().parent
CAND_V25_DIR = OUT_DIR / 'candidates_v25'

CHAMPIONS: list[tuple[str, str, bool]] = [
    ('V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h', 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', False),
    ('V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h', 'v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz', False),
    ('V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD', 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', False),
    ('V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', True),
    ('V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz', True),
    ('V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2', 'v16/V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_oos.npz', True),
]

HALF_YEAR_REGIMES: list[tuple[str, str, str]] = [
    ('2024H1', '2024-01-01', '2024-07-01'),
    ('2024H2', '2024-07-01', '2025-01-01'),
    ('2025H1', '2025-01-01', '2025-07-01'),
    ('2025H2', '2025-07-01', '2026-01-01'),
    ('2026H1', '2026-01-01', '2026-07-01'),
    ('2026Q3_preSep', '2026-07-01', '2026-09-01'),
]


def _build_configs() -> dict[str, ModeAV2Config]:
    return {
        'v23_legacy': make_v23_legacy_config(),
        'v24_hr6_fixed': make_v24_hr6_fixed_config(lock_hr7=False),
        'v24_hr6_locked': make_v24_hr6_fixed_config(lock_hr7=True),
        'v25_sparse_p95': make_v25_sparse_continuous_p95_config(),
        'v25_sparse_pre2024': make_v25_sparse_pre2024_config(),
        'v25_sparse_p99': make_v25_sparse_pre2024_config(vol_thresh=PRE2024_V6_P99),
        'v25_sparse_causal_q': make_v25_sparse_causal_q_config(),
        'v25_sparse_hr6_fund': make_v25_sparse_hr6_fund_config(lock_hr7=True),
        'v25_sparse_low_to': make_v25_sparse_low_to_config(lock_hr7=True),
    }


def _cscv_pbo_4h(ret_4h_matrix: np.ndarray, *, n_blocks: int = 16, base_col: int = 0) -> dict:
    """Exact Bailey et al. (2015) 12,870-split CSCV/PBO strictly on UTC 4h compounded returns."""
    T, M = ret_4h_matrix.shape
    blk_len = T // n_blocks
    trimmed = ret_4h_matrix[: blk_len * n_blocks].reshape(n_blocks, blk_len, M)
    blk_sum = np.sum(trimmed, axis=1)
    blk_sq = np.sum(trimmed ** 2, axis=1)
    tot_sum = np.sum(blk_sum, axis=0)
    tot_sq = np.sum(blk_sq, axis=0)

    half = n_blocks // 2
    n_half = float(half * blk_len)
    ann = math.sqrt(BARS_PER_YEAR_4H)

    combos = np.array(list(itertools.combinations(range(n_blocks), half)), dtype=np.int64)
    is_sum = np.sum(blk_sum[combos], axis=1)
    is_sq = np.sum(blk_sq[combos], axis=1)
    os_sum = tot_sum[None, :] - is_sum
    os_sq = tot_sq[None, :] - is_sq

    is_mean = is_sum / n_half
    is_var = np.maximum((is_sq - n_half * (is_mean ** 2)) / (n_half - 1.0), 1e-24)
    is_sr = is_mean / np.sqrt(is_var) * ann

    os_mean = os_sum / n_half
    os_var = np.maximum((os_sq - n_half * (os_mean ** 2)) / (n_half - 1.0), 1e-24)
    os_sr = os_mean / np.sqrt(os_var) * ann

    best_is = np.argmax(is_sr, axis=1)
    sel_os_sr = os_sr[np.arange(len(combos)), best_is]
    base_os_sr = os_sr[:, base_col]

    less = np.sum(os_sr < sel_os_sr[:, None] - 1e-12, axis=1)
    eq = np.sum(np.abs(os_sr - sel_os_sr[:, None]) <= 1e-12, axis=1)
    omega = (less + 0.5 * eq) / float(M)
    return {
        'clock': 'utc_4h_compounded',
        'n_blocks': int(n_blocks),
        'n_splits': int(len(combos)),
        'n_configs': int(M),
        'pbo': round(float(np.mean(omega <= 0.5)), 4),
        'prob_oos_selected_beats_base': round(float(np.mean(sel_os_sr > base_os_sr)), 4),
        'median_oos_delta_sr_4h_vs_base': round(float(np.median(sel_os_sr - base_os_sr)), 4),
        'median_oos_rel_rank': round(float(np.median(omega)), 4),
    }


def _check_hard_invariants(
    bundle_1h: HourlyMarketBundle,
    w_in: np.ndarray,
    cfg: ModeAV2Config,
    *,
    strict_scale_down: bool,
) -> dict:
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2025-09-25 00:00:00')))
    s1 = s0 + 720
    T_cut = 420
    b_sub = HourlyMarketBundle(
        timestamps=bundle_1h.timestamps[s0:s1],
        symbols=list(bundle_1h.symbols),
        X_odd=bundle_1h.X_odd[s0:s1].copy(),
        X_even=bundle_1h.X_even[s0:s1].copy(),
        odd_names=list(bundle_1h.odd_names),
        even_names=list(bundle_1h.even_names),
        ret1=bundle_1h.ret1[s0:s1].copy(),
        funding=bundle_1h.funding[s0:s1].copy(),
        v6=bundle_1h.v6[s0:s1].copy(),
        vol_ref=bundle_1h.vol_ref[s0:s1].copy(),
        cov_shrunk=bundle_1h.cov_shrunk[s0:s1].copy(),
        alive=bundle_1h.alive[s0:s1].copy(),
        btc_idx=bundle_1h.btc_idx,
        data_sha256=bundle_1h.data_sha256,
    )
    w_sub = w_in[s0:s1].copy()

    # Prefix causality
    b_poi = dataclasses.replace(
        b_sub,
        X_odd=b_sub.X_odd.copy(),
        X_even=b_sub.X_even.copy(),
        ret1=b_sub.ret1.copy(),
        funding=b_sub.funding.copy(),
        v6=b_sub.v6.copy(),
        vol_ref=b_sub.vol_ref.copy(),
    )
    b_poi.v6[T_cut + 1:] = 0.45
    b_poi.vol_ref[T_cut + 1:] = 0.002
    b_poi.ret1[T_cut + 1:] = -0.35
    b_poi.X_odd[T_cut + 1:] = 9.0
    w_poi = w_sub.copy()
    w_poi[T_cut + 1:] = -0.17
    o_clean = apply_1h_mode_a_v2(b_sub, w_sub, cfg)
    o_poi = apply_1h_mode_a_v2(b_poi, w_poi, cfg)
    caus_err = float(np.max(np.abs(o_clean[:T_cut + 1] - o_poi[:T_cut + 1])))

    # Zero hr%8==7 funding race
    hrs = b_sub.timestamps.hour.to_numpy(np.int64)
    hr7 = (hrs % 8) == 7
    b_hr7 = dataclasses.replace(b_sub, X_odd=b_sub.X_odd.copy(), funding=b_sub.funding.copy())
    c_idx = list(b_sub.odd_names).index('c_fund_last')
    b_hr7.X_odd[hr7, :, c_idx] = -9.9
    b_hr7.funding[hr7] = -0.05
    o_hr7 = apply_1h_mode_a_v2(b_hr7, w_sub, cfg)
    hr7_fund_err = float(np.max(np.abs(o_clean - o_hr7)))

    # Sign-odd & coin-perm
    b_neg = dataclasses.replace(
        b_sub,
        X_odd=(-b_sub.X_odd).astype(np.float32),
        ret1=(-b_sub.ret1).astype(np.float32),
        funding=(-b_sub.funding).astype(np.float32),
    )
    o_neg = apply_1h_mode_a_v2(b_neg, (-w_sub).astype(np.float32), cfg)
    odd_err = float(np.max(np.abs(o_clean + o_neg)))

    perm = np.random.default_rng(20261213).permutation(len(b_sub.symbols))
    new_btc = int(np.flatnonzero(perm == b_sub.btc_idx)[0])
    b_perm = HourlyMarketBundle(
        timestamps=b_sub.timestamps,
        symbols=[b_sub.symbols[i] for i in perm],
        X_odd=b_sub.X_odd[:, perm, :].copy(),
        X_even=b_sub.X_even[:, perm, :].copy(),
        odd_names=list(b_sub.odd_names),
        even_names=list(b_sub.even_names),
        ret1=b_sub.ret1[:, perm].copy(),
        funding=b_sub.funding[:, perm].copy(),
        v6=b_sub.v6[:, perm].copy(),
        vol_ref=b_sub.vol_ref[:, perm].copy(),
        cov_shrunk=b_sub.cov_shrunk[:, perm, :][:, :, perm].copy(),
        alive=b_sub.alive[:, perm].copy(),
        btc_idx=new_btc,
        data_sha256=b_sub.data_sha256,
    )
    o_perm = apply_1h_mode_a_v2(b_perm, w_sub[:, perm].copy(), cfg)
    perm_err = float(np.max(np.abs(o_perm - o_clean[:, perm])))

    out = {
        'causality_max_abs_err': caus_err,
        'hr7_funding_poison_err': hr7_fund_err,
        'sign_odd_max_abs_err': odd_err,
        'perm_equiv_max_abs_err': perm_err,
        'max_coin': round(float(np.max(np.abs(o_clean))), 6),
        'max_gross': round(float(np.max(np.sum(np.abs(o_clean), axis=1))), 6),
        'max_abs_net': round(float(np.max(np.abs(np.sum(o_clean, axis=1)))), 6),
        'dead_coin_max_abs': float(np.max(np.abs(o_clean[~b_sub.alive]))) if np.any(~b_sub.alive) else 0.0,
    }
    if strict_scale_down:
        w_c0 = apply_1h_firm_ntb_filter(b_sub, w_sub, firm_rho=0.0, gross_preserve=0.0, max_net=cfg.max_net)
        out['scale_down_excess_gross'] = round(
            float(np.max(np.sum(np.abs(o_clean), axis=1) - np.sum(np.abs(w_c0), axis=1))), 8
        )
    return out


def _compact_eval(ev: dict) -> dict:
    c1 = ev['costs']['1x']
    c2 = ev['costs']['2x']
    c3 = ev['costs']['3x']
    return {
        'funding_lag': ev['funding_lag'],
        'sr4_1x': c1['sharpe_4h'],
        'sr4_2x': c2['sharpe_4h'],
        'sr4_3x': c3['sharpe_4h'],
        'sr1_1x': c1['sharpe_1h'],
        'vr_4h_over_1h': c1['vr_4h_over_1h'],
        'vr_inflation_factor': c1['vr_inflation_factor'],
        'ann_ret_4h_pct': c1['ann_ret_4h_pct'],
        'mdd_4h_pct': c1['mdd_4h_pct'],
        'mdd_1h_pct': c1['mdd_1h_pct'],
        'calmar_4h': c1['calmar_4h'],
        'ann_turnover_x': c1['ann_turnover_x'],
        'break_even_cost_x': ev['break_even_cost_x'],
        'funding_pnl_pct': c1['funding_pnl_pct'],
        'pk4h': c1['pk4h'],
        'skew_4h': c1['skew_4h'],
        'left_semi_kurt_4h': c1['left_semi_kurt_4h'],
        'cvar_1pct_4h_pct': c1['cvar_1pct_4h_pct'],
        'top2_bar_kurtosis_share_pct': c1['top2_bar_kurtosis_share_pct'],
        'top3_pos_bar_pnl_share_pct': c1['top3_pos_bar_pnl_share_pct'],
        'ex_top3_abs_sr_4h': c1['ex_top3_abs_sr_4h'],
        'ex_oct10_sr_4h': c1['ex_oct10_sr_4h'],
    }


def run_benchmark(*, export_candidates: bool = True, out_json: Path | None = None) -> dict:
    bundle_4h = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_1h = load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    pre_mask = bundle_1h.timestamps < pd.Timestamp('2024-01-01')

    configs = _build_configs()
    cfg_names = list(configs.keys())

    per_champion: dict[str, dict] = {}
    ensemble_weights: dict[str, list[np.ndarray]] = {k: [] for k in ['raw_step_1h', 'c0_heavy_base'] + cfg_names}
    manifest_entries: list[dict] = []

    if export_candidates:
        CAND_V25_DIR.mkdir(parents=True, exist_ok=True)

    for champ_name, rel_npz, is_prescaled in CHAMPIONS:
        npz_path = NEXT_CKPT_ROOT / rel_npz
        w4 = load_weights_4h_from_npz(npz_path)
        w_raw = upsample_4h_weights_causal(w4, bundle_4h.timestamps, bundle_1h.timestamps)
        w_c0 = apply_1h_firm_ntb_filter(bundle_1h, w_raw, firm_rho=0.0, gross_preserve=0.0, max_net=0.05)

        ev_raw_l1 = eval_1h_as_utc_4h_compounded(bundle_1h, w_raw, funding_lag=1)
        ev_raw_l2 = eval_1h_as_utc_4h_compounded(bundle_1h, w_raw, funding_lag=2, return_series=True)
        ev_c0_l1 = eval_1h_as_utc_4h_compounded(bundle_1h, w_c0, funding_lag=1)
        ev_c0_l2 = eval_1h_as_utc_4h_compounded(bundle_1h, w_c0, funding_lag=2, return_series=True)

        # Strictly align ALL 4h-clock audits (CSCV, concentration, DSR, block bootstrap) to conservative funding_lag=2!
        r4_raw = ev_raw_l2['r4h_by_cost']['1x']
        r4_c0 = ev_c0_l2['r4h_by_cost']['1x']
        ts_4h = ev_c0_l2['timestamps_4h']

        champ_res: dict[str, dict] = {
            'is_prescaled': is_prescaled,
            'raw_step_1h': {'lag1': _compact_eval(ev_raw_l1), 'lag2': _compact_eval(ev_raw_l2)},
            'c0_heavy_base': {'lag1': _compact_eval(ev_c0_l1), 'lag2': _compact_eval(ev_c0_l2)},
            'variants': {},
            'half_year_regimes_4h': {},
            'latency_plus1h_4h': {},
        }

        if is_prescaled:
            ensemble_weights['raw_step_1h'].append(w_raw)
            ensemble_weights['c0_heavy_base'].append(w_c0)

        cscv_cols: list[np.ndarray] = [r4_c0]
        exported_arrays: dict[str, np.ndarray] = {'w_step_1h': w_raw.astype(np.float32), 'w_c0_heavy_1h': w_c0.astype(np.float32)}

        for cname, cfg in configs.items():
            w_out, diag = apply_1h_mode_a_v2(bundle_1h, w_raw, cfg, return_diagnostics=True)
            assert float(np.max(np.abs(w_out[pre_mask]))) == 0.0, f'Pre-OOS leak in {champ_name}/{cname}'

            ev_l1 = eval_1h_as_utc_4h_compounded(bundle_1h, w_out, funding_lag=1)
            ev_l2 = eval_1h_as_utc_4h_compounded(bundle_1h, w_out, funding_lag=2, return_series=True)
            r4_cand = ev_l2['r4h_by_cost']['1x']
            cscv_cols.append(r4_cand)

            conc_vs_c0 = eval_overlay_concentration_vs_base(r4_c0, r4_cand, ts_4h)
            conc_vs_raw = eval_overlay_concentration_vs_base(r4_raw, r4_cand, ts_4h)
            dsr4 = deflated_sharpe_ratio_4h(r4_cand, n_trials=20)
            boot4 = paired_block_bootstrap_delta_sr_4h(r4_c0, r4_cand, block_bars_4h=42, n_boot=1000)

            diag_clean = {k: v for k, v in diag.items() if not isinstance(v, np.ndarray)}
            champ_res['variants'][cname] = {
                'lag1': _compact_eval(ev_l1),
                'lag2': _compact_eval(ev_l2),
                'lag2_minus_lag1_sr4_1x': round(ev_l2['sharpe_4h_1x'] - ev_l1['sharpe_4h_1x'], 5),
                'lag2_minus_lag1_fund_pnl_pct': round(ev_l2['funding_pnl_pct'] - ev_l1['funding_pnl_pct'], 5),
                'dsr_4h_lag2': dsr4,
                'bootstrap_7d_delta_sr4_vs_c0_lag2': boot4,
                'conc_vs_c0': conc_vs_c0,
                'conc_vs_raw': conc_vs_raw,
                'brake_diag': diag_clean,
            }

            # +1h latency stress & half-year regimes on key v2.5 / v2.4-hr6 variants
            if cname in ('v24_hr6_locked', 'v25_sparse_p95', 'v25_sparse_pre2024', 'v25_sparse_causal_q', 'v25_sparse_hr6_fund', 'v25_sparse_low_to'):
                w_lat = np.vstack([np.zeros((1, w_out.shape[1]), dtype=np.float32), w_out[:-1]])
                ev_lat = eval_1h_as_utc_4h_compounded(bundle_1h, w_lat, funding_lag=2)
                champ_res['latency_plus1h_4h'][cname] = _compact_eval(ev_lat)

                reg_map: dict[str, dict] = {}
                for rname, rs, re in HALF_YEAR_REGIMES:
                    ev_r = eval_1h_as_utc_4h_compounded(bundle_1h, w_out, start=rs, end=re, funding_lag=2)
                    ev_b = eval_1h_as_utc_4h_compounded(bundle_1h, w_c0, start=rs, end=re, funding_lag=2)
                    reg_map[rname] = {
                        'sr4_1x': ev_r['sharpe_4h_1x'],
                        'base_sr4_1x': ev_b['sharpe_4h_1x'],
                        'delta_sr4_1x': round(ev_r['sharpe_4h_1x'] - ev_b['sharpe_4h_1x'], 4),
                        'mdd_4h_pct': ev_r['mdd_4h_pct_1x'],
                        'pk4h': ev_r['pk4h_1x'],
                    }
                champ_res['half_year_regimes_4h'][cname] = reg_map

            if is_prescaled:
                ensemble_weights[cname].append(w_out)

            if cname in ('v25_sparse_p95', 'v25_sparse_pre2024', 'v25_sparse_causal_q', 'v25_sparse_hr6_fund', 'v25_sparse_low_to', 'v24_hr6_locked'):
                exported_arrays[f'weights_1h_{cname}'] = w_out.astype(np.float32)

        champ_res['cscv_pbo_4h'] = _cscv_pbo_4h(np.column_stack(cscv_cols), n_blocks=16, base_col=0)
        per_champion[champ_name] = champ_res

        if export_candidates:
            out_npz = CAND_V25_DIR / f'{champ_name}_mode_a_v25_strict_c0_1h_oos.npz'
            np.savez_compressed(
                out_npz,
                timestamps=np.asarray(bundle_1h.timestamps.to_numpy(dtype='datetime64[ns]').astype(np.int64)),
                symbols=np.asarray(bundle_1h.symbols),
                data_sha256_1h=np.asarray(bundle_1h.data_sha256),
                weights_1h=exported_arrays['weights_1h_v25_sparse_pre2024'],
                **exported_arrays,
            )
            sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
            manifest_entries.append({
                'champion': champ_name,
                'is_prescaled': is_prescaled,
                'filename': out_npz.name,
                'sha256': sha,
                'keys': sorted(list(exported_arrays.keys()) + ['weights_1h']),
            })

    # Invariant audit on Hier2L_Grow_12p0
    w4_h = load_weights_4h_from_npz(NEXT_CKPT_ROOT / CHAMPIONS[4][1])
    w1_h = upsample_4h_weights_causal(w4_h, bundle_4h.timestamps, bundle_1h.timestamps)
    invariants = {
        cname: _check_hard_invariants(
            bundle_1h,
            w1_h,
            cfg,
            strict_scale_down=(cname in ('v25_sparse_p95', 'v25_sparse_pre2024', 'v25_sparse_p99', 'v25_sparse_causal_q')),
        )
        for cname, cfg in configs.items()
    }

    # 3-Champion Equal-Weight Pre-Scaled Ensemble on UTC 4h clock (lag=1 & lag=2)
    ensemble_4h: dict[str, dict] = {}
    for k, mats in ensemble_weights.items():
        w_ens = np.mean(np.stack(mats, axis=0), axis=0).astype(np.float32)
        ev1 = eval_1h_as_utc_4h_compounded(bundle_1h, w_ens, funding_lag=1)
        ev2 = eval_1h_as_utc_4h_compounded(bundle_1h, w_ens, funding_lag=2)
        ensemble_4h[k] = {'lag1': _compact_eval(ev1), 'lag2': _compact_eval(ev2)}

    # Cross-champion aggregate scoreboard (mean over all 6 champions on UTC 4h clock, lag=2!)
    scoreboard: dict[str, dict] = {}
    for cname in cfg_names:
        d_sr4_c0 = [
            per_champion[c]['variants'][cname]['lag2']['sr4_1x'] - per_champion[c]['c0_heavy_base']['lag2']['sr4_1x']
            for c, _, _ in CHAMPIONS
        ]
        d_sr4_2x_c0 = [
            per_champion[c]['variants'][cname]['lag2']['sr4_2x'] - per_champion[c]['c0_heavy_base']['lag2']['sr4_2x']
            for c, _, _ in CHAMPIONS
        ]
        d_cal4_c0 = [
            per_champion[c]['variants'][cname]['lag2']['calmar_4h'] - per_champion[c]['c0_heavy_base']['lag2']['calmar_4h']
            for c, _, _ in CHAMPIONS
        ]
        d_to_c0 = [
            per_champion[c]['variants'][cname]['lag2']['ann_turnover_x'] - per_champion[c]['c0_heavy_base']['lag2']['ann_turnover_x']
            for c, _, _ in CHAMPIONS
        ]
        pk4_vals = [per_champion[c]['variants'][cname]['lag2']['pk4h'] for c, _, _ in CHAMPIONS]
        pk4_wins = sum(
            1
            for c, _, _ in CHAMPIONS
            if per_champion[c]['variants'][cname]['lag2']['pk4h'] <= per_champion[c]['c0_heavy_base']['lag2']['pk4h'] + 0.05
        )
        ex_top3 = [per_champion[c]['variants'][cname]['conc_vs_c0']['ex_top3_pos_delta_bars_delta_sr_4h'] for c, _, _ in CHAMPIONS]
        ex_oct10 = [
            per_champion[c]['variants'][cname]['conc_vs_c0']['ex_oct10_delta_sr_4h']
            for c, _, _ in CHAMPIONS
            if per_champion[c]['variants'][cname]['conc_vs_c0']['ex_oct10_delta_sr_4h'] is not None
        ]
        max_lag_diff = max(
            abs(per_champion[c]['variants'][cname]['lag2_minus_lag1_fund_pnl_pct']) for c, _, _ in CHAMPIONS
        )
        scoreboard[cname] = {
            'wins_sr4_1x_vs_c0_lag2': f'{sum(x > 0 for x in d_sr4_c0)}/6',
            'mean_delta_sr4_1x_vs_c0_lag2': round(float(np.mean(d_sr4_c0)), 4),
            'mean_delta_sr4_2x_vs_c0_lag2': round(float(np.mean(d_sr4_2x_c0)), 4),
            'mean_delta_calmar4_vs_c0_lag2': round(float(np.mean(d_cal4_c0)), 3),
            'mean_delta_to_vs_c0': round(float(np.mean(d_to_c0)), 2),
            'mean_pk4h_lag2': round(float(np.mean(pk4_vals)), 2),
            'pk4h_le_base_count': f'{pk4_wins}/6',
            'mean_ex_top3_delta_sr4': round(float(np.mean(ex_top3)), 4),
            'mean_ex_oct10_delta_sr4': round(float(np.mean(ex_oct10)), 4) if ex_oct10 else None,
            'max_abs_lag2_minus_lag1_fund_pnl_pct': round(max_lag_diff, 5),
        }

    report = {
        'agent_id': 'agent02_mode_a_v2',
        'version': 'mode_a_v2.5_and_v2.4_hr6_fix',
        'eval_clock': 'utc_4h_compounded_with_dual_funding_lag_1_and_2',
        'data_sha256_1h': bundle_1h.data_sha256,
        'scoreboard_lag2_utc_4h': scoreboard,
        'ensemble_3champ_utc_4h': ensemble_4h,
        'invariants': invariants,
        'per_champion': per_champion,
    }

    target_json = out_json or (OUT_DIR / 'ROUND_6_COLAB_REPORT.json')
    target_json.write_text(json.dumps(report, indent=2), encoding='utf-8')

    if export_candidates:
        manifest = {
            'version': 'mode_a_v2.5_strict_c0',
            'data_sha256_1h': bundle_1h.data_sha256,
            'candidates': manifest_entries,
        }
        (CAND_V25_DIR / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    return report


def _format_compact_stdout_table(rep: dict) -> str:
    """Format full 9-variant UTC-4h lag2 scoreboard + ensemble + invariants in < 1,600 chars for Opt-16 tail."""
    lines = ['[Opt-02 UTC-4h Lag2 Scoreboard vs C0-Heavy (6 Champs)]']
    lines.append('variant              | W/6 | dSR4_1x | dSR4_2x | dCal4  |  dTO  | pK4h  | exT3    | exO10   | dLagF')
    for cname, s in rep['scoreboard_lag2_utc_4h'].items():
        exo = f"{s['mean_ex_oct10_delta_sr4']:+.4f}" if s['mean_ex_oct10_delta_sr4'] is not None else '  n/a '
        lines.append(
            f"{cname:<20} | {s['wins_sr4_1x_vs_c0_lag2']} | {s['mean_delta_sr4_1x_vs_c0_lag2']:+.4f} | "
            f"{s['mean_delta_sr4_2x_vs_c0_lag2']:+.4f} | {s['mean_delta_calmar4_vs_c0_lag2']:+.3f} | "
            f"{s['mean_delta_to_vs_c0']:+5.2f} | {s['mean_pk4h_lag2']:5.2f} | "
            f"{s['mean_ex_top3_delta_sr4']:+.4f} | {exo} | {s['max_abs_lag2_minus_lag1_fund_pnl_pct']:.4f}"
        )
    ens = rep['ensemble_3champ_utc_4h']
    ens_parts = [
        f"{k}:SR4={ens[k]['lag2']['sr4_1x']:.3f}/Cal={ens[k]['lag2']['calmar_4h']:.2f}/pK={ens[k]['lag2']['pk4h']:.1f}"
        for k in ('c0_heavy_base', 'v24_hr6_locked', 'v25_sparse_p95', 'v25_sparse_pre2024', 'v25_sparse_hr6_fund')
        if k in ens
    ]
    lines.append('Ens3(lag2): ' + ' ; '.join(ens_parts))
    inv = rep['invariants']
    max_caus = max(v['causality_max_abs_err'] for v in inv.values())
    max_hr7 = max(v['hr7_funding_poison_err'] for v in inv.values())
    max_odd = max(v['sign_odd_max_abs_err'] for v in inv.values())
    max_perm = max(v['perm_equiv_max_abs_err'] for v in inv.values())
    max_sd = max(v.get('scale_down_excess_gross', 0.0) for v in inv.values())
    lines.append(f'InvMax: caus={max_caus:.1e} hr7={max_hr7:.1e} odd={max_odd:.1e} perm={max_perm:.1e} sd_exc={max_sd:.1e}')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='Colab CPU benchmark for Mode A v2.4-hr6 & v2.5.')
    parser.add_argument('--no-export', action='store_true', help='Skip writing candidates_v25 NPZs.')
    parser.add_argument('--out-json', type=Path, default=None, help='Optional output JSON path.')
    args = parser.parse_args()
    rep = run_benchmark(export_candidates=not args.no_export, out_json=args.out_json)
    print(_format_compact_stdout_table(rep), flush=True)


if __name__ == '__main__':
    main()
