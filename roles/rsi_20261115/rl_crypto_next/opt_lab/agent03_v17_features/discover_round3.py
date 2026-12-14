"""Round 3 Second-Order Microstructure & Information-Theoretic Physics Discovery Lab.

Strictly Pre-2024 Train-Locked (`2021-03-01..2023-12-31`, ZERO OOS peeking):
  - F9_AMIHUD_ORTH: Momentum-orthogonalized Amihud thin-book impact asymmetry & Amihud-minus-QV-RSJ Wyckoff spread.
  - F10_VR_DRIFT: Autocorrelation / Variance-Ratio & Kaufman Fractal-Efficiency gated idiosyncratic drift.
  - F11_TAIL_ES: Robust Order-Statistic L-Moment Expected-Shortfall Tail Asymmetry (`ES_up + ES_dn`, `Core - Tail`).
  - F12_BASIS_SKEW: Basis Realized Semi-Variance Skew, Own-Vol Basis Information Ratio, Funding-IR, and Beta-Neut Slow Dislocation.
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

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.discover_round1 import (
    beta_neutralize_xs,
    causal_ew_beta_and_resid,
    ewma_causal,
    ewma_masked_causal,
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
    compute_v17_new_physics_panels,
)


def _ortho_odd_against_odd(sig: np.ndarray, ctrl: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Exact 0.00e+00 sign-odd, perm-equivariant cross-sectional projection residual: sig ⊥ ctrl.

    Proof of odd parity: under (sig, ctrl) -> (-sig, -ctrl), <sig, ctrl>/<ctrl, ctrl> is sign-even,
    so beta*(-ctrl) = -proj and (-sig) - (-proj) = -(sig - proj).
    """
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    s = np.where(alive, np.asarray(sig, dtype=np.float64), 0.0)
    c = np.where(alive, np.asarray(ctrl, dtype=np.float64), 0.0)
    s_c = (s - (s * af).sum(axis=1, keepdims=True) / na) * af
    c_c = (c - (c * af).sum(axis=1, keepdims=True) / na) * af
    denom = np.maximum((c_c * c_c).sum(axis=1, keepdims=True), 1e-8)
    beta = (s_c * c_c).sum(axis=1, keepdims=True) / denom
    return np.where(alive, s_c - beta * c_c, 0.0)


def _causal_roll_tail_es(z: np.ndarray, alive: np.ndarray, window: int = 84, tail_k: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling L-moment tail Expected Shortfall (ES_up + ES_dn) & Core-minus-Tail.

    Under z -> -z, sorted(-z) = -reversed(sorted(z)), so:
      - top_k(-z) = -bot_k(z), bot_k(-z) = -top_k(z)
      - es_asym = mean(top_k) + mean(bot_k) flips sign with 0.00e+00 FP error!
      - core_minus_tail = mean(middle) - (mean(top_k) + mean(bot_k)) flips sign with 0.00e+00 FP error!
    """
    T, N = z.shape
    w = int(window)
    k = int(tail_k)
    z64 = np.where(alive, np.asarray(z, dtype=np.float64), 0.0)
    es_asym = np.zeros((T, N), dtype=np.float64)
    core_m_tail = np.zeros((T, N), dtype=np.float64)
    if T < w:
        return es_asym, core_m_tail

    cs_a = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(alive.astype(np.int32), axis=0)])
    idx = np.arange(w - 1, T)
    cnt = cs_a[idx + 1] - cs_a[idx - w + 1]
    ok = alive[w - 1:] & (cnt >= max(w // 2, 2 * k + 2))

    # sliding_window_view shape: [T - w + 1, N, w]
    # Process in chunks to keep RAM tiny (<40MB even on u60!)
    chunk = 1024
    for s0 in range(0, T - w + 1, chunk):
        s1 = min(s0 + chunk, T - w + 1)
        win = sliding_window_view(z64[s0:s1 + w - 1], w, axis=0)  # [B, N, w]
        srt = np.sort(win, axis=-1)
        bot = np.mean(srt[:, :, :k], axis=-1)
        top = np.mean(srt[:, :, w - k:], axis=-1)
        mid = np.mean(srt[:, :, k:w - k], axis=-1)
        ea = top + bot
        es_asym[w - 1 + s0:w - 1 + s1] = np.where(ok[s0:s1], ea, 0.0)
        core_m_tail[w - 1 + s0:w - 1 + s1] = np.where(ok[s0:s1], mid - 0.5 * ea, 0.0)
    return es_asym, core_m_tail


def compute_round3_candidates(bundle: CryptoMarketBundle) -> dict[str, np.ndarray]:
    """Compute Round 3 second-order microstructure & information-theoretic sign-odd candidates."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    T, N = alive.shape

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    _, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)

    f_last_r = np.where(alive, np.arctanh(np.clip(xo[:, :, 19], -0.995, 0.995)) * 0.0005, 0.0)
    f42_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 21], -0.995, 0.995)) * 0.006 / 42.0, 0.0)
    f168_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 22], -0.995, 0.995)) * 0.020 / 168.0, 0.0)
    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)
    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    oi_d42 = np.where(alive, xe[:, :, 8], 0.0)
    oi_avail = alive & (np.abs(oi_d42) > 1e-8)

    cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # F9: MOMENTUM-ORTHOGONALIZED AMIHUD THIN-BOOK IMPACT & WYCKOFF SPREAD
    # =========================================================================
    w_qv = np.exp(0.5 * np.clip(qv_z, -3.0, 3.0))
    inv_qv = np.exp(-0.5 * np.clip(qv_z, -3.0, 3.0))
    ill_up = inv_qv * np.maximum(z_id_ew, 0.0)
    ill_dn = inv_qv * np.maximum(-z_id_ew, 0.0)
    ami_168 = np.where(alive, np.log((ewma_causal(ill_up, 168) + 0.05) / (ewma_causal(ill_dn, 168) + 0.05)), 0.0)
    ami_84 = np.where(alive, np.log((ewma_causal(ill_up, 84) + 0.05) / (ewma_causal(ill_dn, 84) + 0.05)), 0.0)

    # Sequential exact-odd Gram-Schmidt orthogonalization against mom42 & mom126 & ewma(z_id_ew, 168)
    z_tr_168 = ewma_causal(z_id_ew, 168)
    ami168_om42 = _ortho_odd_against_odd(ami_168, xo[:, :, 4], alive)
    ami168_om42_126 = _ortho_odd_against_odd(ami168_om42, xo[:, :, 5], alive)
    ami168_oz = _ortho_odd_against_odd(ami_168, z_tr_168, alive)
    ami84_oz = _ortho_odd_against_odd(ami_84, ewma_causal(z_id_ew, 84), alive)

    cands['F9_amihud168_orth_mom'] = odd_rank_vec(beta_neutralize_xs(ami168_om42_126, beta_ew, alive), alive)
    cands['F9_amihud168_orth_zid'] = odd_rank_vec(ami168_oz, alive)
    cands['F9_amihud84_orth_zid'] = odd_rank_vec(ami84_oz, alive)

    # Pure Wyckoff Stealth-vs-Climax Spread: Amihud (low-vol drift) minus QV-RSJ (high-vol climax)
    qv_rsj_168 = np.where(
        alive,
        np.log((ewma_causal(w_qv * (np.maximum(z_id_ew, 0.0) ** 2), 168) + 0.05)
               / (ewma_causal(w_qv * (np.maximum(-z_id_ew, 0.0) ** 2), 168) + 0.05)),
        0.0,
    )
    rk_ami = odd_rank_vec(ami_168, alive).astype(np.float64)
    rk_qv = odd_rank_vec(qv_rsj_168, alive).astype(np.float64)
    cands['F9_wyckoff_ami_minus_qv168'] = odd_rank_vec(rk_ami - rk_qv, alive)
    # Also orthogonalized against mom42 for pure zero-trend Wyckoff!
    cands['F9_wyckoff_ami_qv_om42'] = odd_rank_vec(_ortho_odd_against_odd(rk_ami - rk_qv, xo[:, :, 4], alive), alive)

    # =========================================================================
    # F10: VARIANCE-RATIO & FRACTAL-EFFICIENCY PERSISTENCE-GATED DRIFT
    # =========================================================================
    # 3-bar & 6-bar Variance Ratio (strictly sign-even!)
    z_l1 = np.vstack([np.zeros((1, N)), z_id_ew[:-1]])
    z_l2 = np.vstack([np.zeros((2, N)), z_id_ew[:-2]])
    z_s3 = z_id_ew + z_l1 + z_l2
    vr3 = ewma_causal(z_s3 * z_s3, 84) / (3.0 * np.maximum(ewma_causal(z_id_ew * z_id_ew, 84), 0.1)) - 1.0
    # 6-bar sum via rolling prefix sum
    cs_z = np.vstack([np.zeros((1, N)), np.cumsum(z_id_ew, axis=0)])
    idx_t = np.arange(T)
    z_s6 = cs_z[idx_t + 1] - cs_z[np.maximum(0, idx_t - 5)]
    vr6 = ewma_causal(z_s6 * z_s6, 168) / (6.0 * np.maximum(ewma_causal(z_id_ew * z_id_ew, 168), 0.1)) - 1.0

    # Lag-1 autocorrelation of z_id_ew (strictly sign-even!)
    ac1 = ewma_causal(z_id_ew * z_l1, 84) / np.maximum(ewma_causal(z_id_ew * z_id_ew, 84), 0.1)

    cands['F10_vr3_gated_id42'] = odd_rank_vec(np.where(alive, xo[:, :, 12] * np.tanh(vr3 * 2.0), 0.0), alive)
    cands['F10_vr6_gated_zid168'] = odd_rank_vec(np.where(alive, z_tr_168 * np.tanh(vr6 * 2.0), 0.0), alive)
    cands['F10_ac1_gated_zid84'] = odd_rank_vec(np.where(alive, ewma_causal(z_id_ew, 84) * np.tanh(ac1 * 4.0), 0.0), alive)

    # Kaufman Fractal Efficiency Ratio (ER_42 = |sum_42(r_id)| / sum_42(|r_id|), strictly sign-even in [0,1]!)
    cs_rid = np.vstack([np.zeros((1, N)), np.cumsum(r_id_ew, axis=0)])
    cs_arid = np.vstack([np.zeros((1, N)), np.cumsum(np.abs(r_id_ew), axis=0)])
    st42 = np.maximum(0, idx_t - 41)
    net42 = cs_rid[idx_t + 1] - cs_rid[st42]
    path42 = np.maximum(cs_arid[idx_t + 1] - cs_arid[st42], 1e-6)
    er42 = np.where(alive, np.abs(net42) / path42, 0.0)
    # Signed fractal quality orthogonal to raw idio42: sign(net42) * ER^2 orth vs idio42!
    frac_tr = np.where(alive, np.sign(net42) * (er42 ** 1.5), 0.0)
    cands['F10_fractal_er42_orth'] = odd_rank_vec(_ortho_odd_against_odd(ewma_causal(frac_tr, 42), xo[:, :, 12], alive), alive)
    # Choppy-trend vs Smooth-trend contrast: idio42 * (ER - xs_mean(ER))
    af = alive.astype(np.float64)
    er_m = (er42 * af).sum(axis=1, keepdims=True) / np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    cands['F10_er_contrast_id42'] = odd_rank_vec(ewma_causal(np.where(alive, xo[:, :, 12] * (er42 - er_m), 0.0), 42), alive)

    # =========================================================================
    # F11: ORDER-STATISTIC L-MOMENT EXPECTED-SHORTFALL TAIL ASYMMETRY
    # =========================================================================
    es84, cmt84 = _causal_roll_tail_es(z_id_ew, alive, window=84, tail_k=6)
    es168, cmt168 = _causal_roll_tail_es(z_id_ew, alive, window=168, tail_k=10)
    cands['F11_es_tail_asym_84'] = odd_rank_vec(ewma_causal(es84, 18), alive)
    cands['F11_es_tail_asym_168'] = odd_rank_vec(ewma_causal(es168, 24), alive)
    cands['F11_core_minus_es_84'] = odd_rank_vec(ewma_causal(cmt84, 18), alive)
    cands['F11_core_minus_es_168'] = odd_rank_vec(ewma_causal(cmt168, 24), alive)
    # Tail-ES orthogonalized against mom42 (pure L-skewness residual!)
    cands['F11_es168_orth_mom42'] = odd_rank_vec(_ortho_odd_against_odd(ewma_causal(es168, 24), xo[:, :, 4], alive), alive)

    # =========================================================================
    # F12: BASIS SEMI-VARIANCE SKEW, OWN-VOL BASIS IR & FUNDING-IR
    # =========================================================================
    p_norm = np.where(alive, prem_cur / v_ref, 0.0)
    p_up2 = np.maximum(p_norm, 0.0) ** 2
    p_dn2 = np.maximum(-p_norm, 0.0) ** 2
    basis_rsj_168 = np.where(alive, np.log((ewma_causal(p_up2, 168) + 1e-4) / (ewma_causal(p_dn2, 168) + 1e-4)), 0.0)
    cands['F12_basis_log_rsj_168'] = odd_rank_vec(beta_neutralize_xs(basis_rsj_168, beta_ew, alive), alive)

    # Own-Vol Basis Information Ratio: ewma(prem_cur, H) / sqrt(ewma(prem_cur^2, H) + eps)
    b_ir_168 = np.where(alive, ewma_causal(prem_cur, 168) / (np.sqrt(ewma_causal(prem_cur * prem_cur, 168)) + 1e-5), 0.0)
    cands['F12_basis_own_ir_168_bn'] = odd_rank_vec(beta_neutralize_xs(b_ir_168, beta_ew, alive), alive)

    # Own-Vol Funding Persistence IR: ewma(f_last, 168) / sqrt(ewma(f_last^2, 168) + eps)
    f_ir_168 = np.where(alive, ewma_causal(f_last_r, 168) / (np.sqrt(ewma_causal(f_last_r * f_last_r, 168)) + 1e-6), 0.0)
    cands['F12_fund_own_ir_168_bn'] = odd_rank_vec(beta_neutralize_xs(f_ir_168, beta_ew, alive), alive)

    # Beta-Neutralized Slow Basis-Funding Dislocation (upgrade check on R2's ch56!)
    bf_slow = np.where(alive, (prem_e42 - 6.0 * f168_bar) / v_ref, 0.0)
    cands['F12_bf_disloc_slow_bn84'] = odd_rank_vec(beta_neutralize_xs(ewma_causal(bf_slow, 84), beta_ew, alive), alive)

    # OI-Rectified Basis-Funding Dislocation: (prem_e42 - 6*f168_bar)/v_ref * relu(oi_d42)
    bf_oi_pos = np.where(oi_avail, bf_slow * np.maximum(oi_d42, 0.0), 0.0)
    cands['F12_bf_disloc_oipos_e84'] = odd_rank_vec(ewma_masked_causal(bf_oi_pos, oi_avail, 84), alive)

    return cands


def main() -> None:
    t0 = time.perf_counter()
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)
    r2_odd16, _ = compute_v17_new_physics_panels(b16)

    c16 = compute_round3_candidates(b16)
    c60 = compute_round3_candidates(b60)
    names = list(c16.keys())
    print(f'Computed {len(names)} Round 3 candidates in {time.perf_counter()-t0:.1f}s', flush=True)

    # 1. Exact invariant verification BEFORE any return evaluation
    def _panel_fn(b: CryptoMarketBundle):
        od = compute_round3_candidates(b)
        return np.stack([od[k] for k in names], axis=-1), np.zeros((b.alive.shape[0], b.alive.shape[1], 1), dtype=np.float32)

    b_nb_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nb_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3500])

    invs = {
        'u16': verify_panel_invariants(_panel_fn, b16, cut=6500, seed=3101),
        'u60_slice': verify_panel_invariants(_panel_fn, b60_s, cut=1800, seed=3102),
        'noBTC_ref': verify_panel_invariants(_panel_fn, b_nb_ref, cut=6500, seed=3103),
        'noBTC_none': verify_panel_invariants(_panel_fn, b_nb_none, cut=6500, seed=3104),
    }
    print('\n=== ROUND 3 INVARIANT VERIFICATION ===')
    for lbl, iv in invs.items():
        print(f"  {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
        assert iv['all_pass'], (lbl, iv)

    # 2. STRICT PRE-2024 TRAIN-ONLY MECHANICAL GATE (<= 2023-12-31)
    ts = b16.timestamps
    tr_m = (ts >= pd.Timestamp(TRAIN_START)) & (ts < pd.Timestamp(TRAIN_END))
    al_tr = b16.alive[tr_m]

    print('\n=== PHASE A: STRICT PRE-2024 TRAIN-ONLY GATE (<= 2023-12-31) ===')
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
        mc_r2 = max((abs(float(np.corrcoef(sf, r2_odd16[tr_m, :, ch][al_tr].astype(np.float64))[0, 1]))
                     for ch in range(r2_odd16.shape[-1]) if np.std(r2_odd16[tr_m, :, ch][al_tr]) > 1e-12), default=0.0) if np.std(sf) > 1e-12 else 1.0

        g_a = (m16['sr_1x'] > 0.25 and m60['sr_1x'] > 0.25 and m16['sr_2x'] > 0.0 and m60['sr_2x'] > 0.0 and y16 >= 2 and y60 >= 2 and mc_v15 < 0.78)
        g_b = (not g_a) and (m60['sr_1x'] >= 0.60 and m60['sr_2x'] >= 0.30 and y60 == 3 and m16['sr_1x'] > -0.35 and mc_v15 < 0.60)
        tier = 'A' if g_a else ('B' if g_b else '')
        all_tr_meta[k] = {
            'locked_sign': int(sgn), 'tier': tier,
            'tr16': m16, 'tr60': m60, 'y16': y16, 'y60': y60,
            'trV15': round(mc_v15, 3), 'trR2': round(mc_r2, 3),
        }
        print(
            f"  [{tier:2s}] {k:27s} ({int(sgn):+d}) | tr16={m16['sr_1x']:+.2f}/{m16['sr_2x']:+.2f}(y{y16}) "
            f"| tr60={m60['sr_1x']:+.2f}/{m60['sr_2x']:+.2f}(y{y60}) | trV15={mc_v15:.2f} trR2={mc_r2:.2f}"
        )
        if tier:
            passed.append((tier, k, sgn, mc_v15, mc_r2))

    # 3. UNTOUCHED OOS VERIFICATION OF ALL TRAIN-PASSED CANDIDATES
    print(f'\n=== PHASE B: UNTOUCHED OOS VERIFICATION OF ALL {len(passed)} TRAIN-PASSED CANDIDATES ===')
    oos_res = {}
    for tier, k, sgn, mc_v15, mc_r2 in passed:
        ev = eval_feature_full(b16, b60, sgn * c16[k], sgn * c60[k], v16_rets_1x, v15_odd16)
        ev['train_meta'] = all_tr_meta[k]
        oos_res[k] = ev
        p16, p60 = ev['port_u16_oos'], ev['port_u60_oos']
        c = ev['v16_oos_return_corr']
        bd = ev['blend_with_v16_fam1']
        print(
            f"  [{tier:2s}] {k:27s} ({int(sgn):+d}) | u16 0x/1x/2x/3x={p16['sr_0x']:+.2f}/{p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f}/{p16['sr_3x']:+.2f} "
            f"BE={p16['be_x']:.1f}x TO={p16['to_yr']:.0f}x Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} | cF1={c['V16_Fam1']:+.2f} cF2={c['V16_Fam2']:+.2f} trR2={mc_r2:.2f} | dSR={bd['delta_sr_1x']:+.3f}"
        )

    out_dir = Path(__file__).resolve().parent
    (out_dir / 'round3_raw_scan.json').write_text(json.dumps({
        'invariants': invs,
        'all_train_meta': all_tr_meta,
        'train_passed_oos': oos_res,
    }, indent=2))
    print(f'\nSaved round3_raw_scan.json in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()
