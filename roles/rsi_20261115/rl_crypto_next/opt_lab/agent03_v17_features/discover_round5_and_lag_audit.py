"""Round 5: Institutional Lag-Decay / Cadence Stress Audit & Ultra-Slow Multi-Week Physics Lab.

Part A: Execution Lag-Decay (+4h/+12h/+24h/+48h), Cadence Sweep (24h/36h/48h/72h), and
        ex-Top1/Top2/Top3 + 6-Subperiod Breadth Stress across all 13 V17 laws, NonBas7, and V16 baselines.
Part B: Ultra-Slow Multi-Week Structural Physics Lab (`F15_ULTRASLOW`, span=168..504, strictly pre-2024
        Train-Locked <= 2023-12-31, ZERO OOS peeking):
          - Signed Aroon / Drawdown-Duration Asymmetry (`bars_since_lo - bars_since_hi` on cumulative `r_id_ew`)
          - L1 Omega Log-Ratio (`log(E[z+]/E[z-])` orthogonalized vs `mom126`)
          - Ultra-Slow Jensen Concavity (`span=336` orth vs `mom126`)
          - Ultra-Slow Peer-Cluster FIP (`span=336`)
          - Ultra-Slow Wyckoff / Amihud / L-Moment ES (`W=336`) & Ultra-Slow Basis Dislocation (`span=168/336`)
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, CryptoMarketBundle, eval_crypto_weight_matrix
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import (
    causal_ew_beta_and_resid,
    ewma_causal,
    odd_rank_vec,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_feature_full,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    make_synthetic_btc_absent_bundle,
    signal_to_c0_weights,
    verify_panel_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    V17_NEW_ODD_NAMES,
    _causal_peer_and_pc1,
    _causal_roll_core_minus_es,
    _ortho_xs,
    compute_v17_new_physics_panels,
)


def _causal_aroon_asym(lp: np.ndarray, alive: np.ndarray, window: int = 336) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-odd Aroon / Drawdown-Duration Asymmetry on cumulative log-price.

    Under lp -> -lp: argmax(-lp) == argmin(lp) (using identical numpy argmax tie rule on lp and -lp!),
    so (idx_max - idx_min) / (w - 1) maps to (idx_min - idx_max) / (w - 1) with EXACT 0.00e+00 odd parity!
    """
    T, N = lp.shape
    w = int(window)
    lp64 = np.where(alive, np.asarray(lp, dtype=np.float64), 0.0)
    out = np.zeros((T, N), dtype=np.float64)
    if T < w:
        return out
    cs_a = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(alive.astype(np.int32), axis=0)])
    idx = np.arange(w - 1, T)
    cnt = cs_a[idx + 1] - cs_a[idx - w + 1]
    ok = alive[w - 1:] & (cnt >= max(w // 2, 42))
    chunk = 1024
    denom = float(max(w - 1, 1))
    for s0 in range(0, T - w + 1, chunk):
        s1 = min(s0 + chunk, T - w + 1)
        win = sliding_window_view(lp64[s0:s1 + w - 1], w, axis=0)  # [B, N, w]
        # CRITICAL: use np.argmax on win AND np.argmax on -win so tie-breaking is 100% sign-symmetric!
        i_hi = np.argmax(win, axis=-1).astype(np.float64)
        i_lo = np.argmax(-win, axis=-1).astype(np.float64)
        out[w - 1 + s0:w - 1 + s1] = np.where(ok[s0:s1], (i_hi - i_lo) / denom, 0.0)
    return out


def compute_round5_ultraslow_candidates(bundle: CryptoMarketBundle) -> dict[str, np.ndarray]:
    """Compute 14 ultra-slow multi-week structural sign-odd candidates (`span/W = 168..504`)."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    T, N = alive.shape

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    _, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)
    lp_id = np.cumsum(r_id_ew, axis=0)

    r_peer, _ = _causal_peer_and_pc1(r1, alive, window=84)
    z_peer_res = np.clip(np.where(alive, (r1 - r_peer) / v_ref, 0.0), -4.0, 4.0)

    f168_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 22], -0.995, 0.995)) * 0.020 / 168.0, 0.0)
    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)
    qv_z = np.where(alive, xe[:, :, 5], 0.0)

    cands: dict[str, np.ndarray] = {}

    # 1. Signed Aroon / Drawdown-Duration Asymmetry (time-domain persistence, scale-free!)
    ar336 = _causal_aroon_asym(lp_id, alive, window=336)
    ar504 = _causal_aroon_asym(lp_id, alive, window=504)
    cands['F15_aroon_id_336'] = odd_rank_vec(ewma_causal(ar336, 42), alive)
    cands['F15_aroon_id_504'] = odd_rank_vec(ewma_causal(ar504, 42), alive)
    cands['F15_aroon336_orth_m126'] = odd_rank_vec(_ortho_xs(ewma_causal(ar336, 42), xo[:, :, 5], alive), alive)

    # 2. L1 Omega Log-Ratio (Keating-Shadwick gain/loss probability mass ratio, exact 0.00e+00 odd!)
    om_up = ewma_causal(np.maximum(z_id_ew, 0.0), 336)
    om_dn = ewma_causal(np.maximum(-z_id_ew, 0.0), 336)
    omega_336 = np.where(alive, np.log((om_up + 0.05) / (om_dn + 0.05)), 0.0)
    cands['F15_omega_log_336'] = odd_rank_vec(omega_336, alive)
    cands['F15_omega336_orth_m126'] = odd_rank_vec(_ortho_xs(omega_336, xo[:, :, 5], alive), alive)

    # 3. Ultra-Slow Jensen Concavity (span=336 & orthogonalized vs mom126!)
    jensen_bar = np.sign(z_id_ew) * np.log1p(np.abs(z_id_ew)) - 0.55 * z_id_ew
    j_336 = ewma_causal(jensen_bar, 336)
    cands['F15_jensen_336'] = odd_rank_vec(j_336, alive)
    cands['F15_jensen336_orth_m126'] = odd_rank_vec(_ortho_xs(j_336, xo[:, :, 5], alive), alive)
    cands['F15_jensen_accel_84_336'] = odd_rank_vec(ewma_causal(jensen_bar, 84) - j_336, alive)

    # 4. Ultra-Slow Peer-Cluster FIP (span=336)
    pfip_336 = ewma_causal(np.tanh(z_peer_res / 0.5), 336)
    cands['F15_peer_fip_336'] = odd_rank_vec(pfip_336, alive)
    cands['F15_peer_fip336_orth_m126'] = odd_rank_vec(_ortho_xs(pfip_336, xo[:, :, 5], alive), alive)

    # 5. Ultra-Slow Wyckoff / Amihud / L-Moment ES (W=336, TO < 25x target!)
    w_qv = np.exp(0.5 * np.clip(qv_z, -3.0, 3.0))
    inv_qv = np.exp(-0.5 * np.clip(qv_z, -3.0, 3.0))
    ami_336 = np.where(alive, np.log((ewma_causal(inv_qv * np.maximum(z_id_ew, 0.0), 336) + 0.05) / (ewma_causal(inv_qv * np.maximum(-z_id_ew, 0.0), 336) + 0.05)), 0.0)
    qv_336 = np.where(alive, np.log((ewma_causal(w_qv * (np.maximum(z_id_ew, 0.0) ** 2), 336) + 0.05) / (ewma_causal(w_qv * (np.maximum(-z_id_ew, 0.0) ** 2), 336) + 0.05)), 0.0)
    cands['F15_wyckoff_336_om126'] = odd_rank_vec(
        _ortho_xs(odd_rank_vec(ami_336, alive).astype(np.float64) - odd_rank_vec(qv_336, alive).astype(np.float64), xo[:, :, 5], alive),
        alive,
    )
    cmt_336 = _causal_roll_core_minus_es(z_id_ew, alive, window=336, tail_k=20)
    cands['F15_core_minus_es_336'] = odd_rank_vec(ewma_causal(cmt_336, 42), alive)

    # 6. Ultra-Slow Basis Persistence & Dislocation (span=168/336)
    prem_sign_sm = np.where(alive, np.tanh(prem_cur / (0.04 * v_ref)), 0.0)
    cands['F15_basis_fip336_bneut'] = odd_rank_vec(_ortho_xs(ewma_causal(prem_sign_sm, 336), beta_ew, alive), alive)
    bf_slow = np.where(alive, (prem_e42 - 6.0 * f168_bar) / v_ref, 0.0)
    cands['F15_bf_disloc_e168'] = odd_rank_vec(ewma_causal(bf_slow, 168), alive)

    return cands


def _eval_lag_decay(bundle: CryptoMarketBundle, weights: np.ndarray, lags: tuple[int, ...] = (0, 1, 3, 6, 12)) -> dict:
    """Measure exact 0x/1x Sharpe retention under +4h/+12h/+24h/+48h execution delay."""
    out = {}
    base_0x = None
    for lg in lags:
        if lg == 0:
            w_l = weights
        else:
            w_l = np.zeros_like(weights)
            w_l[lg:] = weights[:-lg]
            # Keep pre-OOS strictly zero so C0 audit stays clean
            ts = bundle.timestamps
            w_l[ts < pd.Timestamp(OOS_START)] = 0.0
        m = eval_crypto_weight_matrix(bundle, w_l)
        sr0 = m['stress_and_breadth']['sharpe_4h_0x']
        sr1 = m['cost1']['sharpe_4h']
        sr2 = m['cost2']['sharpe_4h']
        if lg == 0:
            base_0x = sr0
        ret_pct = round(sr0 / base_0x * 100.0, 1) if (base_0x is not None and abs(base_0x) > 1e-6) else 0.0
        out[f'lag_{lg*4}h'] = {'sr_0x': sr0, 'sr_1x': sr1, 'sr_2x': sr2, 'gross_retention_pct': ret_pct}
    return out


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    d_odd16, _ = compute_v17_new_physics_panels(b16)
    d_odd60, _ = compute_v17_new_physics_panels(b60)

    # =========================================================================
    # PART A: LAG-DECAY (+4h..+48h), CADENCE SWEEP (24h..72h) & BREADTH STRESS
    # =========================================================================
    print('=== PART A1: EXECUTION LAG-DECAY AUDIT (+0h / +4h / +12h / +24h / +48h) ===', flush=True)
    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    nb7_16 = np.mean(d_odd16[:, :, nb7_idx], axis=-1)
    nb7_60 = np.mean(d_odd60[:, :, nb7_idx], axis=-1)
    st50_16 = 0.5 * np.mean(d_odd16[:, :, :4], axis=-1) + 0.5 * nb7_16
    st50_60 = 0.5 * np.mean(d_odd60[:, :, :4], axis=-1) + 0.5 * nb7_60
    c13_16 = np.mean(d_odd16, axis=-1)
    c13_60 = np.mean(d_odd60, axis=-1)

    lag_audit = {}
    for lbl, w in [
        ('V16_Fam1 (ref)', v16_weights['V16_Fam1']),
        ('V16_Fam2 BasisOnly (ref)', v16_weights['V16_Fam2']),
        ('V17_R4_13Law_Core', signal_to_c0_weights(b16, c13_16)),
        ('V17_R4_NonBas7', signal_to_c0_weights(b16, nb7_16)),
        ('V17_R4_Static50_Bas_NB7', signal_to_c0_weights(b16, st50_16)),
    ]:
        ld = _eval_lag_decay(b16, w)
        lag_audit[lbl] = ld
        print(
            f"  {lbl:25s} | 0h={ld['lag_0h']['sr_0x']:+.2f}/{ld['lag_0h']['sr_1x']:+.2f} "
            f"| +4h={ld['lag_4h']['sr_0x']:+.2f}({ld['lag_4h']['gross_retention_pct']:.0f}%) "
            f"| +12h={ld['lag_12h']['sr_0x']:+.2f}({ld['lag_12h']['gross_retention_pct']:.0f}%) "
            f"| +24h={ld['lag_24h']['sr_0x']:+.2f}({ld['lag_24h']['gross_retention_pct']:.0f}%) "
            f"| +48h={ld['lag_48h']['sr_0x']:+.2f}({ld['lag_48h']['gross_retention_pct']:.0f}%)"
        )

    # Per-law +24h gross retention across all 13 V17 laws
    per_law_lag = {}
    for i, nm in enumerate(V17_NEW_ODD_NAMES):
        ld = _eval_lag_decay(b16, signal_to_c0_weights(b16, d_odd16[:, :, i]), lags=(0, 6, 12))
        per_law_lag[nm] = ld
        print(
            f"    ch{54+i:2d} {nm:26s} | 0h={ld['lag_0h']['sr_0x']:+.2f} "
            f"| +24h={ld['lag_24h']['sr_0x']:+.2f} ({ld['lag_24h']['gross_retention_pct']:5.1f}%) "
            f"| +48h={ld['lag_48h']['sr_0x']:+.2f} ({ld['lag_48h']['gross_retention_pct']:5.1f}%)"
        )

    print('\n=== PART A2: REBALANCE CADENCE SWEEP (24h / 36h / 48h / 72h) & BREADTH EX-TOP3 ===', flush=True)
    cadence_audit = {}
    for sname, s16, s60 in [('V17_NonBas7', nb7_16, nb7_60), ('V17_Static50', st50_16, st50_60), ('V17_13Law', c13_16, c13_60)]:
        cadence_audit[sname] = {}
        for reb in (6, 9, 12, 18):
            # Scale ema_alpha proportionally with rebalance cadence to keep equivalent half-life!
            ema = min(0.28 * (reb / 6.0), 0.75)
            w16 = signal_to_c0_weights(b16, s16, rebalance_bars=reb, ema_alpha=ema)
            w60 = signal_to_c0_weights(b60, s60, rebalance_bars=reb, ema_alpha=ema)
            m16 = eval_crypto_weight_matrix(b16, w16)
            m60 = eval_crypto_weight_matrix(b60, w60)
            sb16 = m16['stress_and_breadth']
            cadence_audit[sname][f'reb_{reb*4}h'] = {
                'u16_1x': m16['cost1']['sharpe_4h'], 'u16_2x': m16['cost2']['sharpe_4h'], 'u16_3x': sb16['sharpe_4h_3x'],
                'u16_be': sb16['break_even_x'], 'u16_to': m16['cost1']['ann_turnover_x'], 'u16_mdd': m16['cost1']['mdd_pct'],
                'u16_ex_top1': sb16['ex_top1_1x_sr'], 'u16_ex_top2': sb16['ex_top2_1x_sr'], 'u16_ex_top3': sb16['ex_top3_1x_sr'],
                'u16_bear': m16['bear_sr_1x'], 'u16_ja': m16['subperiods_6']['26JulAug']['sharpe_4h_1x'],
                'u60_1x': m60['cost1']['sharpe_4h'], 'u60_2x': m60['cost2']['sharpe_4h'], 'u60_3x': m60['stress_and_breadth']['sharpe_4h_3x'],
                'u60_be': m60['stress_and_breadth']['break_even_x'], 'u60_to': m60['cost1']['ann_turnover_x'],
                'subperiods_6': {k: v['sharpe_4h_1x'] for k, v in m16['subperiods_6'].items()},
            }
            print(
                f"  {sname:12s} reb={reb*4:2d}h | u16 1x/2x/3x={m16['cost1']['sharpe_4h']:+.2f}/{m16['cost2']['sharpe_4h']:+.2f}/{sb16['sharpe_4h_3x']:+.2f} "
                f"BE={sb16['break_even_x']:.1f}x TO={m16['cost1']['ann_turnover_x']:.1f}x MDD={m16['cost1']['mdd_pct']:+.1f}% "
                f"exTop1/2/3={sb16['ex_top1_1x_sr']:+.2f}/{sb16['ex_top2_1x_sr']:+.2f}/{sb16['ex_top3_1x_sr']:+.2f} "
                f"| u60 1x/2x/3x={m60['cost1']['sharpe_4h']:+.2f}/{m60['cost2']['sharpe_4h']:+.2f}/{m60['stress_and_breadth']['sharpe_4h_3x']:+.2f} "
                f"BE={m60['stress_and_breadth']['break_even_x']:.1f}x"
            )

    # =========================================================================
    # PART B: ULTRA-SLOW MULTI-WEEK PHYSICS LAB (STRICT PRE-2024 TRAIN-LOCKED!)
    # =========================================================================
    print('\n=== PART B: ULTRA-SLOW MULTI-WEEK PHYSICS LAB (14 CANDIDATES, SPAN 168..504) ===', flush=True)
    c16 = compute_round5_ultraslow_candidates(b16)
    c60 = compute_round5_ultraslow_candidates(b60)
    names = list(c16.keys())

    def _panel_fn(b: CryptoMarketBundle):
        od = compute_round5_ultraslow_candidates(b)
        return np.stack([od[k] for k in names], axis=-1), np.zeros((b.alive.shape[0], b.alive.shape[1], 1), dtype=np.float32)

    b_nb_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nb_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3500])

    invs = {
        'u16': verify_panel_invariants(_panel_fn, b16, cut=6500, seed=5101),
        'u60_slice': verify_panel_invariants(_panel_fn, b60_s, cut=1800, seed=5102),
        'noBTC_ref': verify_panel_invariants(_panel_fn, b_nb_ref, cut=6500, seed=5103),
        'noBTC_none': verify_panel_invariants(_panel_fn, b_nb_none, cut=6500, seed=5104),
    }
    for lbl, iv in invs.items():
        print(f"  inv {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
        assert iv['all_pass'], (lbl, iv)

    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    passed = []
    all_tr_meta = {}
    for k in names:
        w16_p = signal_to_c0_weights(b16, c16[k], start=TRAIN_START, end=TRAIN_END)
        w60_p = signal_to_c0_weights(b60, c60[k], start=TRAIN_START, end=TRAIN_END)
        m16_p = eval_window_sharpe_fast(b16, w16_p, start=TRAIN_START, end=TRAIN_END)
        m60_p = eval_window_sharpe_fast(b60, w60_p, start=TRAIN_START, end=TRAIN_END)
        sgn = 1.0 if (m16_p['sr_0x'] + m60_p['sr_0x']) >= 0.0 else -1.0
        m16 = eval_window_sharpe_fast(b16, sgn * w16_p, start=TRAIN_START, end=TRAIN_END)
        m60 = eval_window_sharpe_fast(b60, sgn * w60_p, start=TRAIN_START, end=TRAIN_END)
        y16 = sum(eval_window_sharpe_fast(b16, sgn * w16_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        y60 = sum(eval_window_sharpe_fast(b60, sgn * w60_p, start=s, end=e)['sr_1x'] > 0 for s, e in [('2021-03-01','2022-01-01'),('2022-01-01','2023-01-01'),('2023-01-01','2024-01-01')])
        sf = (sgn * c16[k])[tr_m][al_tr].astype(np.float64)
        mc_v15 = max((abs(float(np.corrcoef(sf, v15_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                      for ch in range(v15_odd16.shape[-1]) if np.std(v15_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0
        mc_r4 = max((abs(float(np.corrcoef(sf, d_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(d_odd16.shape[-1]) if np.std(d_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0

        g_a = (m16['sr_1x'] > 0.25 and m60['sr_1x'] > 0.25 and m16['sr_2x'] > 0.0 and m60['sr_2x'] > 0.0 and y16 >= 2 and y60 >= 2 and mc_v15 < 0.78)
        g_b = (not g_a) and (m60['sr_1x'] >= 0.60 and m60['sr_2x'] >= 0.30 and y60 == 3 and m16['sr_1x'] > -0.35 and mc_v15 < 0.60)
        tier = 'A' if g_a else ('B' if g_b else '')
        all_tr_meta[k] = {
            'locked_sign': int(sgn), 'tier': tier, 'tr16': m16, 'tr60': m60,
            'y16': y16, 'y60': y60, 'trV15': round(mc_v15, 3), 'trR4': round(mc_r4, 3),
        }
        print(f"  [{tier:2s}] {k:27s} ({int(sgn):+d}) | tr16={m16['sr_1x']:+.2f}/{m16['sr_2x']:+.2f}(y{y16}) | tr60={m60['sr_1x']:+.2f}/{m60['sr_2x']:+.2f}(y{y60}) | trV15={mc_v15:.2f} trR4={mc_r4:.2f}")
        if tier:
            passed.append((tier, k, sgn, mc_v15, mc_r4))

    print(f'\n=== UNTOUCHED OOS VERIFICATION OF ALL {len(passed)} ROUND 5 TRAIN-PASSED CANDIDATES ===', flush=True)
    oos_res = {}
    for tier, k, sgn, mc_v15, mc_r4 in passed:
        ev = eval_feature_full(b16, b60, sgn * c16[k], sgn * c60[k], v16_rets_1x, v15_odd16)
        ev['train_meta'] = all_tr_meta[k]
        oos_res[k] = ev
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c = ev['v16_oos_return_corr']
        bd = ev['blend_with_v16_fam1']
        print(
            f"  [{tier:2s}] {k:27s} ({int(sgn):+d}) | u16 1x/2x/3x={p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f}/{p16['sr_3x']:+.2f} "
            f"BE={p16['be_x']:.1f}x TO={p16['to_yr']:.0f}x Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} | cF1={c['V16_Fam1']:+.2f} trR4={mc_r4:.2f} | dSR={bd['delta_sr_1x']:+.3f}"
        )

    rep = {
        'round': 5,
        'agent': 'Opt-03 (V17 Orthogonal Market-Physics & Alpha Feature Lab)',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'cumulative_candidates_scanned_odd': 114,
        'lag_decay_audit': lag_audit,
        'per_law_lag_decay': per_law_lag,
        'cadence_and_breadth_audit': cadence_audit,
        'ultraslow_invariants': invs,
        'ultraslow_train_meta': all_tr_meta,
        'ultraslow_train_passed_oos': oos_res,
    }
    (out_dir / 'ROUND_5_REPORT.json').write_text(json.dumps(rep, indent=2))
    print(f'\nWrote ROUND_5_REPORT.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()
