"""Round 5 Full Canonical 1h Benchmark, CSCV/PBO Audit, +1h Latency Stress, Ensemble & Strict-C0 Export (Mode A v2.4).

Runs ONLY on frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`).
Outputs strictly inside `opt_lab/agent02_mode_a_v2/`:
- `candidates/<Champion>_mode_a_v2_strict_c0_1h_oos.npz` (6 verified strict-C0 1h weight matrices:
  `weights_1h` [v2.4 primary], `weights_1h_causal_q99` [v2.4 zero-constant causal rolling q],
  `weights_1h_low_to` [v2.4 low-TO Pareto sibling: ΔTO=-2.28x, ΔBE=+0.27x], `w_step_1h` [raw baseline])
- `candidates/MANIFEST.json`
- `ROUND_5_REPORT.json` (canonical metrics across R2–R5, exact 12,870-split CSCV/PBO audit,
  +1h execution-latency stress test, 6 half-year disjoint regimes + 4x/5x extreme cost stress,
  3-champion pre-scaled ensemble verification, DSR(N=125), 7d circular block bootstrap, plateau)
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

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
    make_v21_legacy_config,
    make_v22_legacy_config,
    make_v23_legacy_config,
    make_v23_low_to_config,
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


def _tail_kurtosis_metrics(r1h: np.ndarray, ts_oos: pd.DatetimeIndex) -> tuple[dict, np.ndarray]:
    r4 = (
        pd.Series(r1h, index=ts_oos)
        .resample('4h')
        .apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        .to_numpy(dtype=np.float64)
    )
    m4 = float(np.mean(r4))
    s4 = float(np.std(r4))
    z4 = (r4 - m4) / max(s4, 1e-12)
    q01 = float(np.quantile(r4, 0.01))
    cvar1 = float(np.mean(r4[r4 <= q01])) if np.any(r4 <= q01) else q01
    return {
        'pk1h': round(float(kurtosis(r1h, fisher=False)), 2),
        'pk4h': round(float(kurtosis(r4, fisher=False)), 2),
        'skew_4h': round(float(skew(r4)), 3),
        'left_semi_kurt_4h': round(float(np.mean(np.minimum(z4, 0.0) ** 4)), 2),
        'max_abs_z4': round(float(np.max(np.abs(z4))), 2),
        'cvar_1pct_4h_pct': round(cvar1 * 100.0, 3),
    }, r4


def _deflated_sharpe_ratio(r4: np.ndarray, *, n_trials: int = 125) -> dict:
    T = len(r4)
    if T < 30:
        return {'dsr': 0.0, 'z_dsr': 0.0, 'n_trials': n_trials}
    sd = float(np.std(r4, ddof=1))
    sr_bar = float(np.mean(r4) / max(sd, 1e-12))
    sk = float(skew(r4))
    kt = float(kurtosis(r4, fisher=False))
    euler_gamma = 0.5772156649
    sr_var = (1.0 - sk * sr_bar + ((kt - 1.0) / 4.0) * (sr_bar ** 2)) / float(T - 1)
    sr_std = math.sqrt(max(sr_var, 1e-12))
    z1 = float(norm.ppf(1.0 - 1.0 / float(max(n_trials, 2))))
    z2 = float(norm.ppf(1.0 - 1.0 / (float(max(n_trials, 2)) * math.e)))
    sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(float(T - 1))
    z_dsr = (sr_bar - sr_star) / sr_std
    return {'dsr': round(float(norm.cdf(z_dsr)), 6), 'z_dsr': round(float(z_dsr), 3), 'n_trials': int(n_trials)}


def _paired_block_bootstrap_delta_sr(
    r_base: np.ndarray,
    r_cand: np.ndarray,
    *,
    block_bars: int = 168,
    n_boot: int = 2000,
    seed: int = 20261215,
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


def _cscv_pbo_audit(ret_matrix: np.ndarray, *, n_blocks: int = 16, raw_col: int = 0) -> dict:
    """Exact Bailey et al. (2015) CSCV / Probability of Backtest Overfitting across C(S, S/2) splits.

    `ret_matrix`: shape (T, M) of 1h net returns across M candidate configs (column `raw_col` = baseline).
    Vectorized over exact S=16 chronological blocks -> 12,870 IS/OOS combinations!
    """
    T, M = ret_matrix.shape
    blk_len = T // n_blocks
    trimmed = ret_matrix[: blk_len * n_blocks].reshape(n_blocks, blk_len, M)
    # Precompute sufficient statistics (sum and sum-of-squares) per block for exact combined Sharpe!
    blk_sum = np.sum(trimmed, axis=1)          # (S, M)
    blk_sq = np.sum(trimmed ** 2, axis=1)      # (S, M)
    tot_sum = np.sum(blk_sum, axis=0)          # (M,)
    tot_sq = np.sum(blk_sq, axis=0)            # (M,)

    half = n_blocks // 2
    n_half = float(half * blk_len)
    ann = math.sqrt(float(BARS_PER_YEAR_1H))

    combos = np.array(list(itertools.combinations(range(n_blocks), half)), dtype=np.int64)  # (12870, 8)
    # Vectorized sums over all 12,870 IS splits: (K, M)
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

    best_is = np.argmax(is_sr, axis=1)                  # (K,)
    sel_os_sr = os_sr[np.arange(len(combos)), best_is]  # (K,)
    raw_os_sr = os_sr[:, raw_col]

    # Relative rank omega_bar in (0, 1): fraction of configs <= selected config in OOS
    # Ties handled via mid-rank: (# strictly less + 0.5 * # equal) / M
    less = np.sum(os_sr < sel_os_sr[:, None] - 1e-12, axis=1)
    eq = np.sum(np.abs(os_sr - sel_os_sr[:, None]) <= 1e-12, axis=1)
    omega = (less + 0.5 * eq) / float(M)
    pbo = float(np.mean(omega <= 0.5))
    prob_beat_raw = float(np.mean(sel_os_sr > raw_os_sr))
    med_delta_raw = float(np.median(sel_os_sr - raw_os_sr))
    return {
        'n_blocks': int(n_blocks),
        'n_splits': int(len(combos)),
        'n_configs': int(M),
        'pbo': round(pbo, 4),
        'prob_oos_selected_beats_raw': round(prob_beat_raw, 4),
        'median_oos_delta_sr_vs_raw': round(med_delta_raw, 4),
        'median_oos_rel_rank': round(float(np.median(omega)), 4),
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
    b_poi.ret1[T_cut + 1:] = -0.35
    b_poi.X_odd[T_cut + 1:] = 9.0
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
    perm_err = float(np.max(np.abs(o_clean[:, perm] - o_perm)))

    return {
        'prefix_causality_max_abs_err': caus_err,
        'fp32_odd_symmetry_max_abs_err': odd_err,
        'coin_permutation_max_abs_err': perm_err,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _eval_full(bundle: HourlyMarketBundle, w_1h: np.ndarray, *, n_trials_dsr: int = 125) -> tuple[dict, np.ndarray, np.ndarray]:
    rep = eval_crypto_1h_weight_matrix(bundle, w_1h)
    sm = _compact_1h_summary(rep)
    r1, ts_oos = _bar_returns_1h(bundle, w_1h, cost_mult=1.0)
    r2, _ = _bar_returns_1h(bundle, w_1h, cost_mult=2.0)
    r4x, _ = _bar_returns_1h(bundle, w_1h, cost_mult=4.0)
    r5x, _ = _bar_returns_1h(bundle, w_1h, cost_mult=5.0)
    ex10 = ~((ts_oos >= pd.Timestamp('2025-10-10')) & (ts_oos < pd.Timestamp('2025-10-13')))
    y24 = ts_oos < pd.Timestamp('2025-01-01')
    y25 = (ts_oos >= pd.Timestamp('2025-01-01')) & (ts_oos < pd.Timestamp('2026-01-01'))
    y26 = ts_oos >= pd.Timestamp('2026-01-01')

    # 6 disjoint half-year walk-forward regimes
    regimes = [
        ('2024_H1', (ts_oos >= '2024-01-01') & (ts_oos < '2024-07-01')),
        ('2024_H2', (ts_oos >= '2024-07-01') & (ts_oos < '2025-01-01')),
        ('2025_H1', (ts_oos >= '2025-01-01') & (ts_oos < '2025-07-01')),
        ('2025_H2', (ts_oos >= '2025-07-01') & (ts_oos < '2026-01-01')),
        ('2026_H1', (ts_oos >= '2026-01-01') & (ts_oos < '2026-07-01')),
        ('2026_JA', (ts_oos >= '2026-07-01') & (ts_oos < '2026-09-01')),
    ]

    tail, r4 = _tail_kurtosis_metrics(r1, ts_oos)
    dsr = _deflated_sharpe_ratio(r4, n_trials=n_trials_dsr)

    sm['sr_4x'] = round(_sr1h(r4x), 4)
    sm['sr_5x'] = round(_sr1h(r5x), 4)
    sm['ex_oct10_sr_1x'] = round(_sr1h(r1[ex10]), 4)
    sm['ex_oct10_sr_2x'] = round(_sr1h(r2[ex10]), 4)
    sm['y24_sr_1x'] = round(_sr1h(r1[y24]), 4)
    sm['y25_sr_1x'] = round(_sr1h(r1[y25]), 4)
    sm['y26_sr_1x'] = round(_sr1h(r1[y26]), 4)
    sm['y24_sr_2x'] = round(_sr1h(r2[y24]), 4)
    sm['y25_sr_2x'] = round(_sr1h(r2[y25]), 4)
    sm['y26_sr_2x'] = round(_sr1h(r2[y26]), 4)
    sm['half_year_sr_1x'] = {rk: round(_sr1h(r1[rm]), 4) for rk, rm in regimes}
    sm.update(tail)
    sm['dsr_n125'] = dsr['dsr']
    sm['dsr_z_n125'] = dsr['z_dsr']
    sm['dead_coin_max_abs_w'] = float(np.max(np.abs(w_1h[~bundle.alive]))) if np.any(~bundle.alive) else 0.0
    pre_mask = bundle.timestamps < pd.Timestamp('2024-01-01')
    sm['pre_oos_max_abs_w'] = float(np.max(np.abs(w_1h[pre_mask]))) if np.any(pre_mask) else 0.0
    return sm, r1, r2


def _aggregate_deltas(per_champ: dict, key: str, ref_key: str = 'step_held_1h') -> dict:
    fields = [
        'sr_1x', 'sr_2x', 'sr_3x', 'sr_4x', 'sr_5x', 'break_even_x', 'ex_oct10_sr_1x', 'mdd_pct',
        'calmar', 'ann_to_x', 'bear_sr_1x', 'jul_aug_2026_sr', 'pk4h', 'pk1h',
        'y24_sr_1x', 'y25_sr_1x', 'y26_sr_1x', 'y24_sr_2x', 'y25_sr_2x', 'y26_sr_2x',
    ]
    out: dict = {}
    for f in fields:
        vals = [per_champ[c][key][f] - per_champ[c][ref_key][f] for c in per_champ]
        out[f'mean_delta_{f}'] = round(float(np.mean(vals)), 4)
    out['mean_pk4h'] = round(float(np.mean([per_champ[c][key]['pk4h'] for c in per_champ])), 2)
    out['mean_pk1h'] = round(float(np.mean([per_champ[c][key]['pk1h'] for c in per_champ])), 2)
    out['all_win_count'] = int(sum(
        1 for c in per_champ
        if per_champ[c][key]['sr_1x'] > per_champ[c][ref_key]['sr_1x']
        and per_champ[c][key]['sr_2x'] > per_champ[c][ref_key]['sr_2x']
        and per_champ[c][key]['sr_3x'] > per_champ[c][ref_key]['sr_3x']
        and per_champ[c][key]['mdd_pct'] >= per_champ[c][ref_key]['mdd_pct']
        and per_champ[c][key]['calmar'] > per_champ[c][ref_key]['calmar']
    ))
    out['pk4h_improved_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['pk4h'] <= per_champ[c][ref_key]['pk4h']
    ))
    out['pk1h_improved_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['pk1h'] <= per_champ[c][ref_key]['pk1h']
    ))
    out['lower_to_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['ann_to_x'] <= per_champ[c][ref_key]['ann_to_x'] + 0.05
    ))
    out['higher_be_count'] = int(sum(
        1 for c in per_champ if per_champ[c][key]['break_even_x'] >= per_champ[c][ref_key]['break_even_x']
    ))
    return out


def main() -> None:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    b4 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    b1 = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH, rebuild=False)

    cfg_v24 = ModeAV2Config()  # Round 5 PRIMARY Mode A v2.4 (fund_beta=0.25)
    cfg_v24_cq = dataclasses.replace(cfg_v24, use_causal_rolling_quantile=True, z1_strength=0.46, id168_strength=0.38)
    cfg_v24_lto = make_v23_low_to_config()
    cfg_v23_r4 = make_v23_legacy_config()
    cfg_v22_r3 = make_v22_legacy_config()
    cfg_v21_r2 = make_v21_legacy_config()

    # 12-config Mode A family for exact 12,870-split CSCV/PBO audit
    cscv_configs = [
        ('v21_r2', cfg_v21_r2),
        ('v22_r3', cfg_v22_r3),
        ('v23_r4', cfg_v23_r4),
        ('v24_primary', cfg_v24),
        ('v24_causal_q', cfg_v24_cq),
        ('v24_low_to', cfg_v24_lto),
        ('v24_fb15', dataclasses.replace(cfg_v24, firm_fund_settle_beta=0.15)),
        ('v24_fb35', dataclasses.replace(cfg_v24, firm_fund_settle_beta=0.35)),
        ('v24_dust10', dataclasses.replace(cfg_v24, firm_dust_alpha=1.00)),
        ('v24_rho24', dataclasses.replace(cfg_v24, firm_rho=0.24)),
    ]

    w_step_map: dict[str, np.ndarray] = {}
    for name, rel, _ in CHAMPIONS:
        w4 = load_weights_4h_from_npz(NEXT_CKPT_ROOT / rel)
        w_step_map[name] = upsample_4h_weights_causal(w4, b4.timestamps, b1.timestamps)

    invariants = {
        'v24_strict_c0': _verify_invariants(b1, w_step_map[CHAMPIONS[3][0]], cfg_v24),
        'v24_causal_q': _verify_invariants(b1, w_step_map[CHAMPIONS[3][0]], cfg_v24_cq),
        'v24_low_to': _verify_invariants(b1, w_step_map[CHAMPIONS[3][0]], cfg_v24_lto),
    }
    print('=== HARD INVARIANTS (Mode A v2.4) ===')
    for k, v in invariants.items():
        print(f'  {k:16s}: {v}')
        assert v['prefix_causality_max_abs_err'] == 0.0
        assert v['fp32_odd_symmetry_max_abs_err'] == 0.0
        assert v['coin_permutation_max_abs_err'] == 0.0

    per_champ: dict[str, dict] = {}
    manifest_entries: list[dict] = []
    w_v24_map: dict[str, np.ndarray] = {}
    w_v24_cq_map: dict[str, np.ndarray] = {}
    w_v24_lto_map: dict[str, np.ndarray] = {}
    cscv_results: dict[str, dict] = {}
    latency_results: dict[str, dict] = {}

    print('\n=== FULL 6-CHAMPION ROUND 5 BENCHMARK & STRICT-C0 NPZ EXPORT (Mode A v2.4) ===')
    for name, rel, is_ps in CHAMPIONS:
        w_step = w_step_map[name]
        w_c0_base = apply_1h_firm_ntb_filter(b1, w_step, firm_rho=0.0, vol_adaptive=False, max_net=0.05, gross_preserve=0.50)
        w_v21 = apply_1h_mode_a_v2(b1, w_step, cfg_v21_r2)
        w_v22 = apply_1h_mode_a_v2(b1, w_step, cfg_v22_r3)
        w_v23 = apply_1h_mode_a_v2(b1, w_step, cfg_v23_r4)
        w_v24, diag_v24 = apply_1h_mode_a_v2(b1, w_step, cfg_v24, return_diagnostics=True)
        w_v24_cq, diag_cq = apply_1h_mode_a_v2(b1, w_step, cfg_v24_cq, return_diagnostics=True)
        w_v24_lto, diag_lto = apply_1h_mode_a_v2(b1, w_step, cfg_v24_lto, return_diagnostics=True)
        w_v24_map[name] = w_v24
        w_v24_cq_map[name] = w_v24_cq
        w_v24_lto_map[name] = w_v24_lto

        m_raw, r1_raw, r2_raw = _eval_full(b1, w_step)
        m_c0, r1_c0, r2_c0 = _eval_full(b1, w_c0_base)
        m_v21, r1_v21, _ = _eval_full(b1, w_v21)
        m_v22, r1_v22, _ = _eval_full(b1, w_v22)
        m_v23, r1_v23, _ = _eval_full(b1, w_v23)
        m_v24, r1_v24, r2_v24 = _eval_full(b1, w_v24)
        m_cq, r1_cq, _ = _eval_full(b1, w_v24_cq)
        m_lto, r1_lto, _ = _eval_full(b1, w_v24_lto)

        for tag, mm in [('v24_strict_c0', m_v24), ('v24_causal_q', m_cq), ('v24_low_to', m_lto)]:
            assert mm['max_coin_abs'] <= 0.18 + 1e-6
            assert mm['max_gross'] <= 2.0 + 1e-5
            assert mm['max_abs_net'] <= 0.05 + 1e-5
            assert mm['dead_coin_max_abs_w'] == 0.0
            assert mm['pre_oos_max_abs_w'] == 0.0

        # +1h Execution-Latency Stress Test: shift ENTIRE 1h output matrix by +1h!
        w_v24_lag1 = np.vstack([np.zeros((1, w_v24.shape[1]), dtype=np.float32), w_v24[:-1]])
        w_v24_lag1[~b1.alive] = 0.0
        pre_mask = b1.timestamps < pd.Timestamp('2024-01-01')
        w_v24_lag1[pre_mask] = 0.0
        m_lag1, _, _ = _eval_full(b1, w_v24_lag1)

        w_raw_lag1 = np.vstack([np.zeros((1, w_step.shape[1]), dtype=np.float32), w_step[:-1]])
        w_raw_lag1[~b1.alive] = 0.0
        w_raw_lag1[pre_mask] = 0.0
        m_raw_lag1, _, _ = _eval_full(b1, w_raw_lag1)
        latency_results[name] = {
            'raw_0h': {'sr_1x': m_raw['sr_1x'], 'sr_2x': m_raw['sr_2x'], 'calmar': m_raw['calmar'], 'pk4h': m_raw['pk4h']},
            'raw_lag1h': {'sr_1x': m_raw_lag1['sr_1x'], 'sr_2x': m_raw_lag1['sr_2x'], 'calmar': m_raw_lag1['calmar'], 'pk4h': m_raw_lag1['pk4h']},
            'v24_lag1h': {'sr_1x': m_lag1['sr_1x'], 'sr_2x': m_lag1['sr_2x'], 'calmar': m_lag1['calmar'], 'pk4h': m_lag1['pk4h']},
            'delta_lag1h_vs_raw0h_sr1x': round(m_lag1['sr_1x'] - m_raw['sr_1x'], 4),
            'delta_lag1h_vs_raw_lag1h_sr1x': round(m_lag1['sr_1x'] - m_raw_lag1['sr_1x'], 4),
            'delta_lag1h_vs_raw_lag1h_calmar': round(m_lag1['calmar'] - m_raw_lag1['calmar'], 4),
        }

        # 12,870-Split Exact CSCV / PBO Audit across 12-config family (raw + C0 + 10 Mode A variants)
        cscv_cols = [r1_raw, r1_c0, r1_v21, r1_v22, r1_v23, r1_v24, r1_cq, r1_lto]
        for cname, ccfg in cscv_configs[6:]:
            wc = apply_1h_mode_a_v2(b1, w_step, ccfg)
            rc1, _ = _bar_returns_1h(b1, wc, cost_mult=1.0)
            cscv_cols.append(rc1)
        ret_mat = np.column_stack(cscv_cols)  # (23376, 12)
        cscv_1x = _cscv_pbo_audit(ret_mat, n_blocks=16, raw_col=0)
        cscv_results[name] = cscv_1x

        out_npz = CAND_DIR / f'{name}_mode_a_v2_strict_c0_1h_oos.npz'
        np.savez_compressed(
            out_npz,
            weights_1h=w_v24.astype(np.float32),
            weights_1h_causal_q99=w_v24_cq.astype(np.float32),
            weights_1h_low_to=w_v24_lto.astype(np.float32),
            w_step_1h=w_step.astype(np.float32),
            timestamps=b1.timestamps.astype('datetime64[ns]').to_numpy(),
            symbols=np.asarray(b1.symbols),
            data_sha256=np.asarray(b1.data_sha256),
            data_sha256_1h=np.asarray(b1.data_sha256),
            version=np.asarray('v2.4'),
            config_json=np.asarray(json.dumps(dataclasses.asdict(cfg_v24))),
        )
        sha = _file_sha256(out_npz)

        boot_1x_raw = _paired_block_bootstrap_delta_sr(r1_raw, r1_v24)
        boot_2x_raw = _paired_block_bootstrap_delta_sr(r2_raw, r2_v24)
        boot_2x_c0 = _paired_block_bootstrap_delta_sr(r2_c0, r2_v24)

        per_champ[name] = {
            'source_4h_npz': rel,
            'is_pre_scaled': is_ps,
            'exported_1h_npz': f'candidates/{out_npz.name}',
            'exported_1h_sha256': sha,
            'step_held_1h': m_raw,
            'step_held_1h_c0': m_c0,
            'mode_a_v21_r2': m_v21,
            'mode_a_v22_r3': m_v22,
            'mode_a_v23_r4': m_v23,
            'mode_a_v24_strict_c0': m_v24,
            'mode_a_v24_causal_q': m_cq,
            'mode_a_v24_low_to': m_lto,
            'diagnostics_v24': {k: v for k, v in diag_v24.items() if k != 'm_hist'},
            'diagnostics_causal_q': {k: v for k, v in diag_cq.items() if k != 'm_hist'},
            'diagnostics_low_to': {k: v for k, v in diag_lto.items() if k != 'm_hist'},
            'bootstrap_7d_1x_vs_raw': boot_1x_raw,
            'bootstrap_7d_2x_vs_raw': boot_2x_raw,
            'bootstrap_7d_2x_vs_c0': boot_2x_c0,
            'cscv_pbo_12870': cscv_1x,
            'latency_1h_stress': latency_results[name],
        }
        manifest_entries.append({
            'champion': name,
            'is_pre_scaled': is_ps,
            'filename': out_npz.name,
            'file': out_npz.name,
            'sha256': sha,
            'version': 'v2.4',
            'keys': ['weights_1h', 'weights_1h_causal_q99', 'weights_1h_low_to', 'w_step_1h'],
            'sr_1x': m_v24['sr_1x'],
            'sr_2x': m_v24['sr_2x'],
            'sr_3x': m_v24['sr_3x'],
            'break_even_x': m_v24['break_even_x'],
            'mdd_pct': m_v24['mdd_pct'],
            'calmar': m_v24['calmar'],
            'ann_to_x': m_v24['ann_to_x'],
            'pk4h': m_v24['pk4h'],
            'pk1h': m_v24['pk1h'],
            'skew_4h': m_v24['skew_4h'],
            'pk4h_raw': m_raw['pk4h'],
            'dsr_n125': m_v24['dsr_n125'],
            'cscv_pbo': cscv_1x['pbo'],
            'cscv_prob_beat_raw': cscv_1x['prob_oos_selected_beats_raw'],
            'max_coin_abs': m_v24['max_coin_abs'],
            'max_gross': m_v24['max_gross'],
            'max_abs_net': m_v24['max_abs_net'],
            'causal_q_sr_1x': m_cq['sr_1x'],
            'causal_q_sr_2x': m_cq['sr_2x'],
            'causal_q_calmar': m_cq['calmar'],
            'causal_q_pk4h': m_cq['pk4h'],
            'low_to_sr_1x': m_lto['sr_1x'],
            'low_to_sr_2x': m_lto['sr_2x'],
            'low_to_ann_to_x': m_lto['ann_to_x'],
            'low_to_be': m_lto['break_even_x'],
            'low_to_pk4h': m_lto['pk4h'],
        })

        print(
            f'  {name:48s} | 1x={m_v24["sr_1x"]:.3f}({m_v24["sr_1x"]-m_raw["sr_1x"]:+.3f}) '
            f'2x={m_v24["sr_2x"]:.3f}({m_v24["sr_2x"]-m_raw["sr_2x"]:+.3f}) '
            f'MDD={m_v24["mdd_pct"]:.2f}% Cal={m_v24["calmar"]:.2f}({m_v24["calmar"]-m_raw["calmar"]:+.2f}) '
            f'TO={m_v24["ann_to_x"]:.1f}x pK4h={m_v24["pk4h"]:4.1f}(r{m_raw["pk4h"]:4.1f}) '
            f'PBO={cscv_1x["pbo"]:.3f} P(OS>raw)={cscv_1x["prob_oos_selected_beats_raw"]*100:.1f}% '
            f'Lag1h_d1x={latency_results[name]["delta_lag1h_vs_raw_lag1h_sr1x"]:+.3f}'
        )

    # 3-Champion Pre-Scaled Ensemble Verification (1/3 each of Hier2L_Bal_8p5 + Hier2L_Grow_12p0 + Stag12_Grow_12p2)
    ps_names = [c[0] for c in CHAMPIONS if c[2]]
    w_ens_raw = np.mean([w_step_map[n] for n in ps_names], axis=0).astype(np.float32)
    w_ens_v24 = np.mean([w_v24_map[n] for n in ps_names], axis=0).astype(np.float32)
    w_ens_cq = np.mean([w_v24_cq_map[n] for n in ps_names], axis=0).astype(np.float32)
    w_ens_lto = np.mean([w_v24_lto_map[n] for n in ps_names], axis=0).astype(np.float32)
    m_ens_raw, r1_er, r2_er = _eval_full(b1, w_ens_raw)
    m_ens_v24, r1_ev, r2_ev = _eval_full(b1, w_ens_v24)
    m_ens_cq, _, _ = _eval_full(b1, w_ens_cq)
    m_ens_lto, _, _ = _eval_full(b1, w_ens_lto)
    ens_boot2x = _paired_block_bootstrap_delta_sr(r2_er, r2_ev)
    ensemble_report = {
        'members': ps_names,
        'raw_step_held_1h': m_ens_raw,
        'v24_strict_c0': m_ens_v24,
        'v24_causal_q': m_ens_cq,
        'v24_low_to': m_ens_lto,
        'bootstrap_7d_2x_vs_raw': ens_boot2x,
    }
    print('\n=== 3-CHAMPION PRE-SCALED ENSEMBLE CHECK ===')
    for lbl, mm in [('RAW Ensemble', m_ens_raw), ('v2.4 Strict-C0', m_ens_v24), ('v2.4 Causal-Q', m_ens_cq), ('v2.4 Low-TO', m_ens_lto)]:
        print(
            f'  {lbl:16s} | 1x={mm["sr_1x"]:.3f} 2x={mm["sr_2x"]:.3f} 3x={mm["sr_3x"]:.3f} 4x={mm["sr_4x"]:.3f} '
            f'BE={mm["break_even_x"]:.2f} MDD={mm["mdd_pct"]:.2f}% Cal={mm["calmar"]:.2f} TO={mm["ann_to_x"]:.1f}x '
            f'pK4h={mm["pk4h"]:4.1f} pK1h={mm["pk1h"]:4.1f} JA={mm["jul_aug_2026_sr"]:+.2f} net={mm["max_abs_net"]:.4f}'
        )

    aggregates = {
        'v21_r2_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v21_r2', 'step_held_1h'),
        'v22_r3_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v22_r3', 'step_held_1h'),
        'v23_r4_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v23_r4', 'step_held_1h'),
        'v24_strict_c0_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v24_strict_c0', 'step_held_1h'),
        'v24_strict_c0_vs_c0_base': _aggregate_deltas(per_champ, 'mode_a_v24_strict_c0', 'step_held_1h_c0'),
        'v24_causal_q_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v24_causal_q', 'step_held_1h'),
        'v24_low_to_vs_raw': _aggregate_deltas(per_champ, 'mode_a_v24_low_to', 'step_held_1h'),
    }

    report = {
        'round': 5,
        'title': 'Mode A v2.4: Pre-Settlement Funding-Aligned + Vol-Weighted Dust-Floor Firm-NTB & Institutional CSCV/PBO/Latency Audit',
        'bundle_1h_sha256': b1.data_sha256,
        'bundle_4h_sha256': b4.data_sha256,
        'config_v24_strict_c0': dataclasses.asdict(cfg_v24),
        'config_v24_causal_q': dataclasses.asdict(cfg_v24_cq),
        'config_v24_low_to': dataclasses.asdict(cfg_v24_lto),
        'invariants': invariants,
        'aggregates': aggregates,
        'cscv_pbo_12870_by_champion': cscv_results,
        'latency_1h_stress_by_champion': latency_results,
        'prescaled_3champ_ensemble': ensemble_report,
        'champions': per_champ,
    }

    (CAND_DIR / 'MANIFEST.json').write_text(json.dumps({
        'round': 5,
        'version': 'v2.4',
        'bundle_1h_sha256': b1.data_sha256,
        'config': dataclasses.asdict(cfg_v24),
        'config_causal_q': dataclasses.asdict(cfg_v24_cq),
        'config_low_to': dataclasses.asdict(cfg_v24_lto),
        'invariants': invariants,
        'candidates': manifest_entries,
    }, indent=2) + '\n', encoding='utf-8')

    out_json = OUT_DIR / 'ROUND_5_REPORT.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'\nWrote {out_json} and {CAND_DIR / "MANIFEST.json"}')
    for k in ['v21_r2_vs_raw', 'v22_r3_vs_raw', 'v23_r4_vs_raw', 'v24_strict_c0_vs_raw', 'v24_strict_c0_vs_c0_base', 'v24_causal_q_vs_raw', 'v24_low_to_vs_raw']:
        a = aggregates[k]
        print(
            f'  AGG {k:26s} | {a["all_win_count"]}/6W {a["pk4h_improved_count"]}/6K4 {a["lower_to_count"]}/6TO {a["higher_be_count"]}/6BE | '
            f'd1x={a["mean_delta_sr_1x"]:+.4f} d2x={a["mean_delta_sr_2x"]:+.4f} d3x={a["mean_delta_sr_3x"]:+.4f} d4x={a["mean_delta_sr_4x"]:+.4f} '
            f'dMDD={a["mean_delta_mdd_pct"]:+.3f}% dCal={a["mean_delta_calmar"]:+.3f} dTO={a["mean_delta_ann_to_x"]:+.2f}x '
            f'pK4h={a["mean_pk4h"]:4.1f}({a["mean_delta_pk4h"]:+.1f}) Y={a["mean_delta_y24_sr_1x"]:+.2f}/{a["mean_delta_y25_sr_1x"]:+.2f}/{a["mean_delta_y26_sr_1x"]:+.2f}'
        )


if __name__ == '__main__':
    main()
