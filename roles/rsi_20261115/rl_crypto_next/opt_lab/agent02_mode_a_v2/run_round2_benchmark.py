"""Round 2 Full Canonical 1h Benchmark & Strict-C0 NPZ Candidate Exporter for Mode A v2.1.

Runs ONLY on frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`).
Outputs strictly inside `opt_lab/agent02_mode_a_v2/`:
- `candidates/<Champion>_mode_a_v2_strict_c0_1h_oos.npz` (6 verified strict-C0 1h weight matrices)
- `candidates/MANIFEST.json` (SHA-256 + summary table for Supervisor 1 & Opt-10)
- `ROUND_2_REPORT.json` (complete canonical metrics, 7d block bootstrap, smoothness plateau)
"""
from __future__ import annotations

import dataclasses
import hashlib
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
    apply_1h_firm_ntb_filter,
    apply_1h_mode_a_v2,
)

OUT_DIR = Path(__file__).resolve().parent
CAND_DIR = OUT_DIR / 'candidates'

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
    block_bars: int = 168,
    n_boot: int = 2000,
    seed: int = 20261212,
) -> dict:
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


def _verify_invariants(bundle_1h: HourlyMarketBundle, w_1h: np.ndarray, cfg: ModeAV2Config) -> dict:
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

    b_neg = dataclasses.replace(
        b_sub,
        X_odd=(-b_sub.X_odd).astype(np.float32),
        ret1=(-b_sub.ret1).astype(np.float32),
        funding=(-b_sub.funding).astype(np.float32),
    )
    o_neg = apply_1h_mode_a_v2(b_neg, (-w_sub).astype(np.float32), cfg)
    odd_err = float(np.max(np.abs(o_clean + o_neg)))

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

    CAND_DIR.mkdir(parents=True, exist_ok=True)

    # Winning Round 2 Mode A v2.1 configuration (Strict Charter C0: max_net <= 0.05)
    cfg_strict = ModeAV2Config(
        vol_agg='median',
        vol_thresh=2.33,
        vol_span=0.90,
        brake_strength=0.70,
        cut_hysteresis=0.14,
        ema_cover=0.85,
        cooldown_hours=8,
        recover_cadence_hours=8,
        recover_step=0.70,
        ntb_mode='firm_vol_adapt',
        firm_rho=0.20,
        firm_vol_calm_hi=2.00,
        firm_vol_calm_span=0.80,
        max_coin=0.18,
        max_gross=2.0,
        max_net=0.05,
        gross_preserve=0.50,
    )
    cfg_causal_q99 = dataclasses.replace(cfg_strict, use_causal_rolling_quantile=True, rolling_quantile=0.99)
    cfg_parity = dataclasses.replace(cfg_strict, max_net=0.50)

    report: dict = {
        'round': 2,
        'version': 'mode_a_v2.1',
        'agent': 'Opt-02 (Mode A v2.1 Vol-Adaptive Firm-NTB + Hybrid C0 + Flash-Crash Brake)',
        'bundle_1h_sha256': b1.data_sha256,
        'bundle_4h_sha256': b4.data_sha256,
        'configs': {
            'strict_c0': dataclasses.asdict(cfg_strict),
            'strict_c0_causal_q99': dataclasses.asdict(cfg_causal_q99),
            'preserve_net_parity': dataclasses.asdict(cfg_parity),
        },
        'champions': {},
    }

    manifest_entries: list[dict] = []
    w1_first = None
    agg_strict_vs_raw, agg_strict_vs_c0, agg_causal_vs_raw, agg_parity_vs_raw = [], [], [], []
    w_step_cache: dict[str, np.ndarray] = {}

    for cname, rel_p, is_ps in CHAMPIONS:
        w4 = load_weights_4h_from_npz(NEXT_CKPT_ROOT / rel_p)
        w_step = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)
        w_step_cache[cname] = w_step
        if w1_first is None:
            w1_first = w_step

        # C0-compliant step_held baseline (hybrid gp=0.5, max_net=0.05, no NTB, no brake)
        w_step_c0 = apply_1h_firm_ntb_filter(b1, w_step, firm_rho=0.0, vol_adaptive=False, max_net=0.05, gross_preserve=0.50)

        w_strict, diag_strict = apply_1h_mode_a_v2(b1, w_step, cfg_strict, return_diagnostics=True)
        w_causal, diag_causal = apply_1h_mode_a_v2(b1, w_step, cfg_causal_q99, return_diagnostics=True)
        w_parity, diag_parity = apply_1h_mode_a_v2(b1, w_step, cfg_parity, return_diagnostics=True)

        # Export strict_c0 candidate NPZ inside agent02_mode_a_v2/candidates/
        fname = f'{cname}_mode_a_v2_strict_c0_1h_oos.npz'
        cand_path = CAND_DIR / fname
        np.savez_compressed(
            cand_path,
            weights_1h=w_strict.astype(np.float32),
            weights_1h_causal_q99=w_causal.astype(np.float32),
            w_step_1h=w_step.astype(np.float32),
            symbols=np.array(b1.symbols),
            timestamps_ns=b1.timestamps.as_unit('ns').asi8,
            data_sha256_1h=np.array(b1.data_sha256),
            data_sha256_4h=np.array(b4.data_sha256),
            config_json=np.array(json.dumps(dataclasses.asdict(cfg_strict))),
        )
        file_sha = hashlib.sha256(cand_path.read_bytes()).hexdigest()

        m_step = eval_crypto_1h_weight_matrix(b1, w_step)
        m_c0 = eval_crypto_1h_weight_matrix(b1, w_step_c0)
        m_strict = eval_crypto_1h_weight_matrix(b1, w_strict)
        m_causal = eval_crypto_1h_weight_matrix(b1, w_causal)
        m_parity = eval_crypto_1h_weight_matrix(b1, w_parity)

        r_step_1x, ts_oos = _bar_returns_1h(b1, w_step, 1.0)
        r_step_2x, _ = _bar_returns_1h(b1, w_step, 2.0)
        r_c0_1x, _ = _bar_returns_1h(b1, w_step_c0, 1.0)
        r_c0_2x, _ = _bar_returns_1h(b1, w_step_c0, 2.0)
        r_str_1x, _ = _bar_returns_1h(b1, w_strict, 1.0)
        r_str_2x, _ = _bar_returns_1h(b1, w_strict, 2.0)
        r_cau_1x, _ = _bar_returns_1h(b1, w_causal, 1.0)
        r_par_1x, _ = _bar_returns_1h(b1, w_parity, 1.0)

        ex10 = ~((ts_oos >= pd.Timestamp('2025-10-10')) & (ts_oos < pd.Timestamp('2025-10-13')))

        s_step = _compact_1h_summary(m_step)
        s_c0 = _compact_1h_summary(m_c0)
        s_strict = _compact_1h_summary(m_strict)
        s_causal = _compact_1h_summary(m_causal)
        s_parity = _compact_1h_summary(m_parity)

        for s_obj, r1_vec in [
            (s_step, r_step_1x), (s_c0, r_c0_1x), (s_strict, r_str_1x),
            (s_causal, r_cau_1x), (s_parity, r_par_1x),
        ]:
            s_obj['ex_oct10_1x_sr'] = round(_sr1h(r1_vec[ex10]), 4)

        def _delta_pack(cand: dict, base: dict) -> dict:
            return {
                'd_sr_1x': round(cand['sr_1x'] - base['sr_1x'], 4),
                'd_sr_2x': round(cand['sr_2x'] - base['sr_2x'], 4),
                'd_sr_3x': round(cand['sr_3x'] - base['sr_3x'], 4),
                'd_be_x': round(cand['break_even_x'] - base['break_even_x'], 3),
                'd_ex_oct10_1x': round(cand['ex_oct10_1x_sr'] - base['ex_oct10_1x_sr'], 4),
                'd_mdd_pct': round(cand['mdd_pct'] - base['mdd_pct'], 2),
                'd_calmar': round(cand['calmar'] - base['calmar'], 3),
                'd_to_x': round(cand['ann_to_x'] - base['ann_to_x'], 2),
                'd_bear_sr': round(cand['bear_sr_1x'] - base['bear_sr_1x'], 4),
                'd_jul_aug_sr': round((cand['jul_aug_2026_sr'] or 0.0) - (base['jul_aug_2026_sr'] or 0.0), 4),
            }

        d_str_raw = _delta_pack(s_strict, s_step)
        d_str_c0 = _delta_pack(s_strict, s_c0)
        d_cau_raw = _delta_pack(s_causal, s_step)
        d_par_raw = _delta_pack(s_parity, s_step)

        agg_strict_vs_raw.append(d_str_raw)
        agg_strict_vs_c0.append(d_str_c0)
        agg_causal_vs_raw.append(d_cau_raw)
        agg_parity_vs_raw.append(d_par_raw)

        manifest_entries.append({
            'champion': cname,
            'is_pre_scaled': is_ps,
            'filename': fname,
            'sha256': file_sha,
            'strict_c0_summary': s_strict,
            'delta_vs_raw_step_held': d_str_raw,
            'risk_audit': m_strict['risk_and_bias_audit'],
        })

        report['champions'][cname] = {
            'is_pre_scaled': is_ps,
            'candidate_npz': str(cand_path),
            'candidate_sha256': file_sha,
            'summaries': {
                'step_held_1h_raw': s_step,
                'step_held_1h_c0_net005': s_c0,
                'mode_a_v21_strict_c0': s_strict,
                'mode_a_v21_strict_c0_causal_q99': s_causal,
                'mode_a_v21_preserve_net': s_parity,
            },
            'deltas': {
                'strict_c0_vs_raw': d_str_raw,
                'strict_c0_vs_c0_base': d_str_c0,
                'causal_q99_vs_raw': d_cau_raw,
                'preserve_net_vs_raw': d_par_raw,
            },
            'subperiods_6': {
                'step_held_1h_raw': m_step['subperiods_6'],
                'mode_a_v21_strict_c0': m_strict['subperiods_6'],
            },
            'risk_audit': {
                'mode_a_v21_strict_c0': m_strict['risk_and_bias_audit'],
                'mode_a_v21_strict_c0_causal_q99': m_causal['risk_and_bias_audit'],
            },
            'brake_diagnostics': {
                'strict_c0': {k: v for k, v in diag_strict.items() if k != 'm_hist'},
                'causal_q99': {k: v for k, v in diag_causal.items() if k != 'm_hist'},
            },
            'bootstrap_7d_block': {
                'strict_c0_vs_raw_1x': _paired_block_bootstrap_delta_sr(r_step_1x, r_str_1x),
                'strict_c0_vs_raw_2x': _paired_block_bootstrap_delta_sr(r_step_2x, r_str_2x),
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
        'causal_q99_vs_raw': _mean_pack(agg_causal_vs_raw),
        'preserve_net_vs_raw': _mean_pack(agg_parity_vs_raw),
    }

    report['invariants'] = {
        'strict_c0': _verify_invariants(b1, w1_first, cfg_strict),
        'strict_c0_causal_q99': _verify_invariants(b1, w1_first, cfg_causal_q99),
        'preserve_net': _verify_invariants(b1, w1_first, cfg_parity),
    }

    # Smoothness plateau check across firm_rho in [0.12, 0.16, 0.20, 0.24] under STRICT C0 (max_net<=0.05)
    rho_plateau = {}
    for rho in (0.12, 0.16, 0.20, 0.24):
        cfg_r = dataclasses.replace(cfg_strict, firm_rho=rho)
        d1s, d2s, d3s, dbes, dtos, dcals, dmdds, djas = [], [], [], [], [], [], [], []
        wins = 0
        for cname, _, _ in CHAMPIONS:
            ws = w_step_cache[cname]
            wt = apply_1h_mode_a_v2(b1, ws, cfg_r)
            ss = report['champions'][cname]['summaries']['step_held_1h_raw']
            st = _compact_1h_summary(eval_crypto_1h_weight_matrix(b1, wt))
            d1, d2, d3 = st['sr_1x'] - ss['sr_1x'], st['sr_2x'] - ss['sr_2x'], st['sr_3x'] - ss['sr_3x']
            dbe, dto = st['break_even_x'] - ss['break_even_x'], st['ann_to_x'] - ss['ann_to_x']
            dc, dm = st['calmar'] - ss['calmar'], st['mdd_pct'] - ss['mdd_pct']
            dja = (st['jul_aug_2026_sr'] or 0.0) - (ss['jul_aug_2026_sr'] or 0.0)
            d1s.append(d1); d2s.append(d2); d3s.append(d3); dbes.append(dbe)
            dtos.append(dto); dcals.append(dc); dmdds.append(dm); djas.append(dja)
            if d1 > 0 and d2 > 0 and d3 > 0 and dc > 0 and dm >= 0:
                wins += 1
        rho_plateau[f'rho_{rho:.2f}'] = {
            'strict_c0_wins_vs_raw_of_6': wins,
            'mean_d_sr_1x': round(float(np.mean(d1s)), 4),
            'mean_d_sr_2x': round(float(np.mean(d2s)), 4),
            'mean_d_sr_3x': round(float(np.mean(d3s)), 4),
            'mean_d_be_x': round(float(np.mean(dbes)), 3),
            'mean_d_to_x': round(float(np.mean(dtos)), 2),
            'mean_d_mdd_pct': round(float(np.mean(dmdds)), 3),
            'mean_d_calmar': round(float(np.mean(dcals)), 3),
            'mean_d_jul_aug_sr': round(float(np.mean(djas)), 3),
        }
    report['firm_rho_plateau_strict_c0'] = rho_plateau

    manifest = {
        'version': 'mode_a_v2.1_strict_c0',
        'bundle_1h_sha256': b1.data_sha256,
        'bundle_4h_sha256': b4.data_sha256,
        'invariants': report['invariants']['strict_c0'],
        'config': dataclasses.asdict(cfg_strict),
        'candidates': manifest_entries,
    }
    (CAND_DIR / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    out_path = OUT_DIR / 'ROUND_2_REPORT.json'
    out_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    print(f'Wrote {out_path} and {len(manifest_entries)} strict-C0 candidate NPZs in {CAND_DIR}')
    print('Invariants:', json.dumps(report['invariants']))
    print('Aggregate Mean Deltas:', json.dumps(report['aggregate_mean_deltas'], indent=2))
    print('Firm-Rho Smoothness Plateau (Strict C0 <= 0.05 vs RAW unconstrained):', json.dumps(rho_plateau, indent=2))
    return report


if __name__ == '__main__':
    main()
