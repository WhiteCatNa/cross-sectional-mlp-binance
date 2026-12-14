"""Round 1 Full Canonical 1h Benchmark for Mode A v2 across all 6 Frozen V16 Mode A Champions.

Runs ONLY on frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`)
and writes `ROUND_1_REPORT.json` strictly inside `opt_lab/agent02_mode_a_v2/`.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    _compact_1h_summary,
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    ModeAV2Config,
    apply_1h_mode_a_v2,
    apply_1h_ntb_execution_filter,
)

OUT_DIR = Path(__file__).resolve().parent

CHAMPIONS: list[tuple[str, str, bool]] = [
    ('V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h', 'v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', False),
    ('V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h', 'v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz', False),
    ('V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD', 'v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', False),
    ('V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', True),
    ('V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0', 'v16/V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz', True),
    ('V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2', 'v16/V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_oos.npz', True),
]


def _bar_returns_1h(bundle: HourlyMarketBundle, w_1h: np.ndarray, cost_mult: float = 1.0) -> tuple[np.ndarray, pd.DatetimeIndex]:
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    prev = oix - 1
    we = np.asarray(w_1h[prev], dtype=np.float64)
    r = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig = np.asarray(bundle.vol_ref[prev], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    gross = np.sum(we * r - we * f, axis=1)
    c1 = 0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(sig * (dw ** 1.5), axis=1)
    return gross - float(cost_mult) * c1, ts[oix]


def _sr1h(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
    return float(np.mean(x) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0


def _paired_block_bootstrap_delta_sr(
    r_base: np.ndarray,
    r_cand: np.ndarray,
    *,
    block_bars: int = 168,   # 7-day block bootstrap preserves serial & volatility clustering
    n_boot: int = 2000,
    seed: int = 20261212,
) -> dict:
    """Paired circular block bootstrap CI & p-value on Delta 1h Sharpe (`cand - base`)."""
    T = len(r_base)
    n_blk = (T + block_bars - 1) // block_bars
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T, size=(n_boot, n_blk))
    offsets = np.arange(block_bars)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % T).reshape(n_boot, -1)[:, :T]

    rb = r_base[idx]
    rc = r_cand[idx]
    ann = math.sqrt(float(BARS_PER_YEAR_1H))
    sb = np.mean(rb, axis=1) / np.maximum(np.std(rb, axis=1, ddof=1), 1e-12) * ann
    sc = np.mean(rc, axis=1) / np.maximum(np.std(rc, axis=1, ddof=1), 1e-12) * ann
    deltas = sc - sb
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        'delta_point': round(_sr1h(r_cand) - _sr1h(r_base), 4),
        'ci95_lo': round(float(lo), 4),
        'ci95_hi': round(float(hi), 4),
        'prob_positive': round(float(np.mean(deltas > 0.0)), 4),
    }


def _verify_invariants_quick(bundle_1h: HourlyMarketBundle, w_1h: np.ndarray, cfg: ModeAV2Config) -> dict:
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2025-09-25 00:00:00')))
    s1 = s0 + 800
    T_cut = 500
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
    w_sub = w_1h[s0:s1].copy()

    # Prefix causality
    b_poi = dataclasses.replace(
        b_sub,
        X_odd=b_sub.X_odd.copy(), X_even=b_sub.X_even.copy(),
        ret1=b_sub.ret1.copy(), funding=b_sub.funding.copy(),
        v6=b_sub.v6.copy(), vol_ref=b_sub.vol_ref.copy(),
    )
    b_poi.v6[T_cut + 1:] = 0.45
    b_poi.vol_ref[T_cut + 1:] = 0.002
    w_poi = w_sub.copy()
    w_poi[T_cut + 1:] = -0.17
    o_clean = apply_1h_mode_a_v2(b_sub, w_sub, cfg)
    o_poi = apply_1h_mode_a_v2(b_poi, w_poi, cfg)
    caus_err = float(np.max(np.abs(o_clean[:T_cut + 1] - o_poi[:T_cut + 1])))

    # Sign-odd equivariance
    b_neg = dataclasses.replace(
        b_sub,
        X_odd=(-b_sub.X_odd).astype(np.float32),
        ret1=(-b_sub.ret1).astype(np.float32),
        funding=(-b_sub.funding).astype(np.float32),
    )
    o_neg = apply_1h_mode_a_v2(b_neg, (-w_sub).astype(np.float32), cfg)
    odd_err = float(np.max(np.abs(o_clean + o_neg)))

    # Coin-permutation equivariance
    perm = np.random.default_rng(777).permutation(len(b_sub.symbols))
    b_perm = dataclasses.replace(
        b_sub,
        symbols=[b_sub.symbols[i] for i in perm],
        X_odd=b_sub.X_odd[:, perm, :].copy(),
        X_even=b_sub.X_even[:, perm, :].copy(),
        ret1=b_sub.ret1[:, perm].copy(),
        funding=b_sub.funding[:, perm].copy(),
        v6=b_sub.v6[:, perm].copy(),
        vol_ref=b_sub.vol_ref[:, perm].copy(),
        cov_shrunk=b_sub.cov_shrunk[:, perm, :][:, :, perm].copy(),
        alive=b_sub.alive[:, perm].copy(),
        btc_idx=int(np.flatnonzero(perm == b_sub.btc_idx)[0]),
    )
    o_perm = apply_1h_mode_a_v2(b_perm, w_sub[:, perm].copy(), cfg)
    perm_err = float(np.max(np.abs(o_perm - o_clean[:, perm])))
    return {'caus_max_abs_diff': caus_err, 'odd_max_abs_diff': odd_err, 'perm_max_abs_diff': perm_err}


def main() -> dict:
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)
    assert b4.symbols == b1.symbols

    cfg_strict = ModeAV2Config(
        vol_agg='median', vol_thresh=2.33, vol_span=0.90, brake_strength=0.70,
        cut_hysteresis=0.08, ema_cover=0.85, cooldown_hours=8, recover_cadence_hours=8,
        recover_step=0.35, tau_ntb=0.005, max_net=0.05,
    )
    cfg_parity = dataclasses.replace(cfg_strict, max_net=0.50)
    cfg_causal_q99 = dataclasses.replace(cfg_strict, use_causal_rolling_quantile=True, rolling_quantile=0.99, max_net=0.50)

    report: dict = {
        'round': 1,
        'agent': 'Opt-02 (Mode A v2 Execution & Tail-Brake Optimizer)',
        'bundle_1h_sha256': b1.data_sha256,
        'bundle_4h_sha256': b4.data_sha256,
        'configs': {
            'strict_c0': dataclasses.asdict(cfg_strict),
            'preserve_net_parity': dataclasses.asdict(cfg_parity),
            'causal_rolling_q99_parity': dataclasses.asdict(cfg_causal_q99),
        },
        'champions': {},
    }

    w1_first = None
    agg_strict_vs_raw = []
    agg_strict_vs_c0 = []
    agg_parity_vs_raw = []
    agg_causal_vs_raw = []

    for cname, rel_p, is_ps in CHAMPIONS:
        w4 = load_weights_4h_from_npz(NEXT_CKPT_ROOT / rel_p)
        w_step = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)
        if w1_first is None:
            w1_first = w_step

        # C0-compliant step_held baseline (max_net <= 0.05, tau_ntb = 0.0)
        w_step_c0 = apply_1h_ntb_execution_filter(b1, w_step, tau_ntb=0.0, max_net=0.05)

        w_v2_strict, diag_strict = apply_1h_mode_a_v2(b1, w_step, cfg_strict, return_diagnostics=True)
        w_v2_parity, diag_parity = apply_1h_mode_a_v2(b1, w_step, cfg_parity, return_diagnostics=True)
        w_v2_causal, diag_causal = apply_1h_mode_a_v2(b1, w_step, cfg_causal_q99, return_diagnostics=True)

        m_step = eval_crypto_1h_weight_matrix(b1, w_step)
        m_step_c0 = eval_crypto_1h_weight_matrix(b1, w_step_c0)
        m_strict = eval_crypto_1h_weight_matrix(b1, w_v2_strict)
        m_parity = eval_crypto_1h_weight_matrix(b1, w_v2_parity)
        m_causal = eval_crypto_1h_weight_matrix(b1, w_v2_causal)

        # Paired block-bootstrap & ex-Oct10 stress test
        r_step_1x, ts_oos = _bar_returns_1h(b1, w_step, 1.0)
        r_step_2x, _ = _bar_returns_1h(b1, w_step, 2.0)
        r_c0_1x, _ = _bar_returns_1h(b1, w_step_c0, 1.0)
        r_c0_2x, _ = _bar_returns_1h(b1, w_step_c0, 2.0)
        r_str_1x, _ = _bar_returns_1h(b1, w_v2_strict, 1.0)
        r_str_2x, _ = _bar_returns_1h(b1, w_v2_strict, 2.0)
        r_par_1x, _ = _bar_returns_1h(b1, w_v2_parity, 1.0)
        r_par_2x, _ = _bar_returns_1h(b1, w_v2_parity, 2.0)
        r_cau_1x, _ = _bar_returns_1h(b1, w_v2_causal, 1.0)

        ex10 = ~((ts_oos >= pd.Timestamp('2025-10-10')) & (ts_oos < pd.Timestamp('2025-10-13')))

        s_step = _compact_1h_summary(m_step)
        s_step_c0 = _compact_1h_summary(m_step_c0)
        s_strict = _compact_1h_summary(m_strict)
        s_parity = _compact_1h_summary(m_parity)
        s_causal = _compact_1h_summary(m_causal)

        for s_obj, r1_vec in [
            (s_step, r_step_1x), (s_step_c0, r_c0_1x), (s_strict, r_str_1x),
            (s_parity, r_par_1x), (s_causal, r_cau_1x),
        ]:
            s_obj['ex_oct10_1x_sr'] = round(_sr1h(r1_vec[ex10]), 4)

        def _delta_pack(cand: dict, base: dict) -> dict:
            return {
                'd_sr_1x': round(cand['sr_1x'] - base['sr_1x'], 4),
                'd_sr_2x': round(cand['sr_2x'] - base['sr_2x'], 4),
                'd_sr_3x': round(cand['sr_3x'] - base['sr_3x'], 4),
                'd_ex_oct10_1x': round(cand['ex_oct10_1x_sr'] - base['ex_oct10_1x_sr'], 4),
                'd_mdd_pct': round(cand['mdd_pct'] - base['mdd_pct'], 2),
                'd_calmar': round(cand['calmar'] - base['calmar'], 3),
                'd_to_x': round(cand['ann_to_x'] - base['ann_to_x'], 2),
                'd_bear_sr': round(cand['bear_sr_1x'] - base['bear_sr_1x'], 4),
                'd_jul_aug_sr': round((cand['jul_aug_2026_sr'] or 0.0) - (base['jul_aug_2026_sr'] or 0.0), 4),
                'd_be_x': round(cand['break_even_x'] - base['break_even_x'], 3),
            }

        d_str_raw = _delta_pack(s_strict, s_step)
        d_str_c0 = _delta_pack(s_strict, s_step_c0)
        d_par_raw = _delta_pack(s_parity, s_step)
        d_cau_raw = _delta_pack(s_causal, s_step)

        agg_strict_vs_raw.append(d_str_raw)
        agg_strict_vs_c0.append(d_str_c0)
        agg_parity_vs_raw.append(d_par_raw)
        agg_causal_vs_raw.append(d_cau_raw)

        report['champions'][cname] = {
            'is_pre_scaled': is_ps,
            'summaries': {
                'step_held_1h_raw': s_step,
                'step_held_1h_c0_net005': s_step_c0,
                'mode_a_v2_strict_c0': s_strict,
                'mode_a_v2_preserve_net': s_parity,
                'mode_a_v2_causal_q99': s_causal,
            },
            'deltas': {
                'strict_c0_vs_raw': d_str_raw,
                'strict_c0_vs_c0_base': d_str_c0,
                'preserve_net_vs_raw': d_par_raw,
                'causal_q99_vs_raw': d_cau_raw,
            },
            'subperiods_6': {
                'step_held_1h_raw': m_step['subperiods_6'],
                'mode_a_v2_strict_c0': m_strict['subperiods_6'],
                'mode_a_v2_preserve_net': m_parity['subperiods_6'],
            },
            'risk_audit': {
                'mode_a_v2_strict_c0': m_strict['risk_and_bias_audit'],
                'mode_a_v2_preserve_net': m_parity['risk_and_bias_audit'],
            },
            'brake_diagnostics': {
                'strict_c0': {k: v for k, v in diag_strict.items() if k != 'm_hist'},
                'preserve_net': {k: v for k, v in diag_parity.items() if k != 'm_hist'},
                'causal_q99': {k: v for k, v in diag_causal.items() if k != 'm_hist'},
            },
            'bootstrap_7d_block': {
                'preserve_net_vs_raw_1x': _paired_block_bootstrap_delta_sr(r_step_1x, r_par_1x),
                'preserve_net_vs_raw_2x': _paired_block_bootstrap_delta_sr(r_step_2x, r_par_2x),
                'strict_c0_vs_c0_base_1x': _paired_block_bootstrap_delta_sr(r_c0_1x, r_str_1x),
                'strict_c0_vs_c0_base_2x': _paired_block_bootstrap_delta_sr(r_c0_2x, r_str_2x),
            },
        }

    def _mean_pack(lst: list[dict]) -> dict:
        keys = lst[0].keys()
        return {k: round(float(np.mean([d[k] for d in lst])), 4) for k in keys}

    report['aggregate_mean_deltas'] = {
        'strict_c0_vs_raw': _mean_pack(agg_strict_vs_raw),
        'strict_c0_vs_c0_base': _mean_pack(agg_strict_vs_c0),
        'preserve_net_vs_raw': _mean_pack(agg_parity_vs_raw),
        'causal_q99_vs_raw': _mean_pack(agg_causal_vs_raw),
    }

    report['invariants'] = {
        'strict_c0': _verify_invariants_quick(b1, w1_first, cfg_strict),
        'preserve_net': _verify_invariants_quick(b1, w1_first, cfg_parity),
        'causal_q99': _verify_invariants_quick(b1, w1_first, cfg_causal_q99),
    }

    # Plateau sensitivity check across wide physical threshold range [2.0, 2.2, 2.33, 2.5]
    plateau = {}
    for thr in (2.0, 2.2, 2.33, 2.5):
        cfg_t = dataclasses.replace(cfg_parity, vol_thresh=thr)
        d1s, d2s, dcals, dmdds, djas = [], [], [], [], []
        wins = 0
        for cname, rel_p, _ in CHAMPIONS:
            w4 = load_weights_4h_from_npz(NEXT_CKPT_ROOT / rel_p)
            ws = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)
            wt = apply_1h_mode_a_v2(b1, ws, cfg_t)
            ms = eval_crypto_1h_weight_matrix(b1, ws)
            mt = eval_crypto_1h_weight_matrix(b1, wt)
            ss, st = _compact_1h_summary(ms), _compact_1h_summary(mt)
            d1, d2 = st['sr_1x'] - ss['sr_1x'], st['sr_2x'] - ss['sr_2x']
            dc, dm = st['calmar'] - ss['calmar'], st['mdd_pct'] - ss['mdd_pct']
            dja = (st['jul_aug_2026_sr'] or 0.0) - (ss['jul_aug_2026_sr'] or 0.0)
            d1s.append(d1); d2s.append(d2); dcals.append(dc); dmdds.append(dm); djas.append(dja)
            if d1 > 0 and d2 > 0 and dc > 0 and dm >= 0:
                wins += 1
        plateau[f'thr_{thr:.2f}'] = {
            'wins_of_6': wins,
            'mean_d_sr_1x': round(float(np.mean(d1s)), 4),
            'mean_d_sr_2x': round(float(np.mean(d2s)), 4),
            'mean_d_mdd_pct': round(float(np.mean(dmdds)), 3),
            'mean_d_calmar': round(float(np.mean(dcals)), 3),
            'mean_d_jul_aug_sr': round(float(np.mean(djas)), 3),
        }
    report['parameter_plateau'] = plateau

    out_path = OUT_DIR / 'ROUND_1_REPORT.json'
    out_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {out_path}')
    print('Invariants:', json.dumps(report['invariants']))
    print('Aggregate Mean Deltas:', json.dumps(report['aggregate_mean_deltas'], indent=2))
    print('Parameter Plateau:', json.dumps(report['parameter_plateau'], indent=2))
    return report


if __name__ == '__main__':
    main()
