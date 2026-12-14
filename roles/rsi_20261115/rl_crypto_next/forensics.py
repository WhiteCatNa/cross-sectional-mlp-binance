"""Read-only Deep Forensics & Strictly Causal Zero-Retraining Blend Diagnostics for RL Crypto Next."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)

# Canonical feature channel indices in bundle.X_odd for cross-sectional exposure audit
FACTOR_CHANNELS: dict[str, int] = {
    'mom_6': 2,
    'mom_42': 4,
    'mom_126': 5,
    'idio_42': 12,
    'rk_m126': 17,
    'rk_id42': 18,
    'f_42_odd': 21,
    'f_168_odd': 22,
    'rk_f42': 24,
    'rk_f168': 25,
    'rk_prem6': 29,
    'ls_taker': 30,
    'ls_top_pos': 32,
    'rk_ls_top': 34,
}


def _cross_seed_weight_corr(seed_weights: np.ndarray, oix: np.ndarray) -> float:
    """Mean pairwise correlation of 4h weights across seeds on OOS bars."""
    S = seed_weights.shape[0]
    if S < 2:
        return 1.0
    flats = [seed_weights[s, oix].reshape(-1).astype(np.float64) for s in range(S)]
    corrs = []
    for i in range(S):
        for j in range(i + 1, S):
            si, sj = float(np.std(flats[i])), float(np.std(flats[j]))
            if si > 1e-12 and sj > 1e-12:
                corrs.append(float(np.corrcoef(flats[i], flats[j])[0, 1]))
    return round(float(np.mean(corrs)) if corrs else 0.0, 4)


def _factor_exposures(w_mat: np.ndarray, bundle: CryptoMarketBundle, oix: np.ndarray) -> dict[str, float]:
    """Cross-sectional correlation between OOS portfolio weights and canonical X_odd channels."""
    prev_ix = np.maximum(oix - 1, 0)
    we = w_mat[prev_ix]
    alive = bundle.alive[prev_ix]
    mask = alive & (np.abs(we) > 1e-8)
    if not np.any(mask):
        return {k: 0.0 for k in FACTOR_CHANNELS}
    w_vec = we[mask].astype(np.float64)
    w_sd = float(np.std(w_vec))
    if w_sd <= 1e-12:
        return {k: 0.0 for k in FACTOR_CHANNELS}
    out: dict[str, float] = {}
    for fname, ch_idx in FACTOR_CHANNELS.items():
        f_vec = bundle.X_odd[prev_ix, :, ch_idx][mask].astype(np.float64)
        f_sd = float(np.std(f_vec))
        out[fname] = round(float(np.corrcoef(w_vec, f_vec)[0, 1]) if f_sd > 1e-12 else 0.0, 4)
    return out


def apply_causal_risk_parity_blend(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 84,
    rebalance_bars: int = 3,
    ema_alpha: float = 0.65,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """V8-H3: Strictly causal inverse-trailing-vol risk-parity blend across multiple RL families."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    T, N = mats[0].shape

    # Compute each family's strictly causal realized 4h net return proxy up to bar t
    # Weight chosen at bar u earns ret1[u+1], so at bar t we know returns up to index t (from w[u-1] * r[u])
    fam_rets = np.zeros((M, T), dtype=np.float64)
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            fam_rets[m_i, 1:] = np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1) - 0.0004 * np.sum(dw, axis=1)

    # Trailing rolling std (strictly <= t) via prefix sums
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)
    idx = np.arange(T)
    starts = np.maximum(0, idx - vol_window + 1)
    cnt = np.maximum((idx - starts + 1).astype(np.float64), 1.0)
    mean_r = (cs_r[:, idx + 1] - cs_r[:, starts]) / cnt[None, :]
    var_r = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, starts]) / cnt[None, :] - mean_r * mean_r, 1e-9)
    inv_vol = 1.0 / np.sqrt(var_r)
    alloc = inv_vol / np.maximum(np.sum(inv_vol, axis=0, keepdims=True), 1e-12)  # [M, T]

    raw_blend = np.zeros((T, N), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        raw_blend += alloc[m_i, :, None] * wm

    # Enforce hard C0 & optional causal EMA
    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue
        if (t % max(int(rebalance_bars), 1)) != 0:
            w_prev = w_prev * alive_t
            out[t] = w_prev.astype(np.float32)
            continue
        w_t = float(ema_alpha) * np.where(alive_t, raw_blend[t], 0.0) + (1.0 - float(ema_alpha)) * w_prev
        n_a = max(float(np.sum(alive_t)), 1.0)
        for _ in range(2):
            w_t = np.clip(np.where(alive_t, w_t, 0.0), -max_coin, max_coin)
            net = float(np.sum(w_t))
            if abs(net) > max_net:
                w_t = w_t - (net - np.clip(net, -max_net, max_net)) / n_a
        w_t = np.clip(np.where(alive_t, w_t, 0.0), -max_coin, max_coin)
        gross = float(np.sum(np.abs(w_t)))
        if gross > max_gross:
            w_t = w_t * (max_gross / max(gross, 1e-8))
        w_prev = np.where(alive_t, w_t, 0.0)
        out[t] = w_prev.astype(np.float32)
    return out


def apply_causal_sharpe_vol_blend(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 84,
    sr_window: int = 1080,
    prior_bars: int = 360,
    sr_floor: float = 0.35,
    sr_cap: float = 1.85,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.65,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """V12: Strictly causal trailing-Sharpe-tilted inverse-vol blend (zero lookahead, Bayesian shrunk)."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    T, N = mats[0].shape

    fam_rets = np.zeros((M, T), dtype=np.float64)
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            fam_rets[m_i, 1:] = np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1) - 0.0004 * np.sum(dw, axis=1)

    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)
    idx = np.arange(T)

    # Short-horizon trailing vol (strictly <= t)
    v_starts = np.maximum(0, idx - vol_window + 1)
    v_cnt = np.maximum((idx - v_starts + 1).astype(np.float64), 1.0)
    v_mean = (cs_r[:, idx + 1] - cs_r[:, v_starts]) / v_cnt[None, :]
    v_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, v_starts]) / v_cnt[None, :] - v_mean * v_mean, 1e-9)
    inv_vol = 1.0 / np.sqrt(v_var)

    # Long-horizon trailing causal annualized Sharpe shrunk smoothly toward 1.0 (strictly <= t)
    s_starts = np.maximum(0, idx - sr_window + 1)
    s_cnt = np.maximum((idx - s_starts + 1).astype(np.float64), 1.0)
    s_mean = (cs_r[:, idx + 1] - cs_r[:, s_starts]) / s_cnt[None, :]
    s_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, s_starts]) / s_cnt[None, :] - s_mean * s_mean, 1e-9)
    ann_sr = (s_mean / np.sqrt(s_var)) * np.sqrt(2190.0)
    # Count only active (non-zero return) trailing bars so warmup before OOS stays neutral 1.0
    cs_act = np.zeros((M, T + 1), dtype=np.float64)
    cs_act[:, 1:] = np.cumsum((np.abs(fam_rets) > 1e-12).astype(np.float64), axis=1)
    act_cnt = cs_act[:, idx + 1] - cs_act[:, s_starts]
    sr_shrunk = (act_cnt * ann_sr + float(prior_bars) * 1.0) / (act_cnt + float(prior_bars))
    sr_tilt = np.clip(sr_shrunk, float(sr_floor), float(sr_cap))

    raw_score = sr_tilt * inv_vol
    alloc = raw_score / np.maximum(np.sum(raw_score, axis=0, keepdims=True), 1e-12)

    raw_blend = np.zeros((T, N), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        raw_blend += alloc[m_i, :, None] * wm

    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue
        if (t % max(int(rebalance_bars), 1)) != 0:
            w_prev = w_prev * alive_t
            out[t] = w_prev.astype(np.float32)
            continue
        w_t = float(ema_alpha) * np.where(alive_t, raw_blend[t], 0.0) + (1.0 - float(ema_alpha)) * w_prev
        n_a = max(float(np.sum(alive_t)), 1.0)
        for _ in range(2):
            w_t = np.clip(np.where(alive_t, w_t, 0.0), -max_coin, max_coin)
            net = float(np.sum(w_t))
            if abs(net) > max_net:
                w_t = w_t - (net - np.clip(net, -max_net, max_net)) / n_a
        w_t = np.clip(np.where(alive_t, w_t, 0.0), -max_coin, max_coin)
        gross = float(np.sum(np.abs(w_t)))
        if gross > max_gross:
            w_t = w_t * (max_gross / max(gross, 1e-8))
        w_prev = np.where(alive_t, w_t, 0.0)
        out[t] = w_prev.astype(np.float32)
    return out


def _project_c0_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
    rel_share_cap: float | None = None,
    rel_net_cap: float | None = None,
) -> np.ndarray:
    """Strictly sign-odd, permutation-equivariant C0 risk projection with iterative rel_share_cap & optional rel_net_cap."""
    w = np.where(alive_t, w_t, 0.0).astype(np.float64, copy=True)
    n_a = max(float(np.sum(alive_t)), 1.0)
    use_rel = (rel_share_cap is not None) and (float(rel_share_cap) > 0.0)
    use_rnet = (rel_net_cap is not None) and (float(rel_net_cap) >= 0.0)
    n_passes = 4 if use_rnet else 3
    for _ in range(n_passes):
        w = np.clip(np.where(alive_t, w, 0.0), -max_coin, max_coin)
        gc = float(np.sum(np.abs(w)))
        if use_rel and gc > 1e-12:
            cap_val = float(rel_share_cap) * (16.0 / n_a) * gc
            w = np.clip(w, -cap_val, cap_val)
            gc = float(np.sum(np.abs(w)))
        net = float(np.sum(w))
        net_lim = min(float(max_net), float(rel_net_cap) * gc) if use_rnet else float(max_net)
        if abs(net) > net_lim:
            w = np.where(alive_t, w - (net - float(np.clip(net, -net_lim, net_lim))) / n_a, 0.0)
    w = np.clip(np.where(alive_t, w, 0.0), -max_coin, max_coin)
    gross = float(np.sum(np.abs(w)))
    if gross > max_gross:
        w = w * (max_gross / max(gross, 1e-8))
    return np.where(alive_t, w, 0.0)


def apply_causal_squeeze_brake_and_share_cap(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.55,
    ema_cover: float = 0.72,
    deadband: float = 0.005,
    brake_strength: float = 0.75,
    rel_share_cap: float | None = 0.125,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 FP32 sign-flip & coin-permutation equivariant SqueezeBrake + ShareCap + Deadband.

    Uses only bar-t causal bundle signals:
      - X_odd[:,:,3] (mom_18), X_odd[:,:,4] (mom_42)  [sign-odd]
      - X_even[:,:,8] (oi_d42), v6 / vol_ref          [sign-even]
    Because opp42 = max(0, -sign(w)*mom_42) and opp18 = max(0, -sign(w)*mom_18) are strictly sign-even,
    damping w_t <- w_t * (1 - brake_strength * trig) preserves exact sign-oddness and coin symmetry.
    """
    w_in = np.asarray(weights_4h, dtype=np.float64)
    T, N = w_in.shape
    mom18 = np.asarray(bundle.X_odd[:, :, 3], dtype=np.float64)
    mom42 = np.asarray(bundle.X_odd[:, :, 4], dtype=np.float64)
    oi_d42 = np.asarray(bundle.X_even[:, :, 8], dtype=np.float64)
    v_ratio = np.asarray(bundle.v6, dtype=np.float64) / np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 1e-4)

    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    reb = max(int(rebalance_bars), 1)
    alpha = float(ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    db = float(deadband)
    b_str = float(brake_strength)
    t_anchor: int | None = None

    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue

        w_raw = np.where(alive_t, w_in[t], 0.0)
        if t_anchor is None and np.any(np.abs(w_raw) > 1e-12):
            t_anchor = t
        is_reb = (t_anchor is not None) and (((t - t_anchor) % reb) == 0)

        # Compute strictly sign-even OI + FastVol + Mom42/Mom18 squeeze conflict trigger
        w_ref = w_raw if is_reb else w_prev
        sgn = np.sign(w_ref)
        opp42 = np.maximum(0.0, -sgn * mom42[t])
        opp18 = np.maximum(0.0, -sgn * mom18[t])
        oi_p = np.clip(oi_d42[t], 0.0, 1.0)
        v6_s = np.clip(v_ratio[t] - 1.15, 0.0, 1.0)
        gate = np.clip(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
        trig = np.maximum(
            np.clip((opp42 * gate - 0.18) / 0.32, 0.0, 1.0),
            np.clip((opp18 - 0.35) / 0.35, 0.0, 1.0) * v6_s * oi_p,
        )
        damp = 1.0 - b_str * trig

        if not is_reb:
            # Asymmetric fast-cover on off-rebalance bars ONLY when severe squeeze conflict fires
            # A09 fix: pass rel_share_cap=None on off-rebalance single-coin covers to prevent spillover TO!
            cover_mask = alive_t & (trig > 0.15)
            if np.any(cover_mask):
                w_target_cov = w_prev * damp
                w_new = np.where(cover_mask, a_cov * w_target_cov + (1.0 - a_cov) * w_prev, w_prev)
                w_prev = _project_c0_np(
                    w_new, alive_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=None
                )
            else:
                w_prev = w_prev * alive_t
            out[t] = w_prev.astype(np.float32)
            continue

        w_tgt = w_raw * damp
        if db > 0.0:
            # Bypass deadband for squeeze de-risking so compressed shorts cover immediately
            bypass = (trig > 0.05) & (np.abs(w_tgt) < np.abs(w_prev))
            w_cand = np.where((np.abs(w_tgt - w_prev) < db) & (~bypass), w_prev, w_tgt)
        else:
            w_cand = w_tgt
        a_vec = np.where((trig > 0.05) & (np.abs(w_cand) < np.abs(w_prev)), a_cov, alpha)
        w_t = a_vec * w_cand + (1.0 - a_vec) * w_prev
        w_prev = _project_c0_np(
            w_t, alive_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=rel_share_cap
        )
        out[t] = w_prev.astype(np.float32)
    return out


def apply_causal_invcorr_dd_blend(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 84,
    corr_window: int = 168,
    corr_gamma: float = 1.0,
    dd_k: float = 50.0,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.55,
    deadband: float = 0.005,
    apply_squeeze_brake: bool = False,
    brake_strength: float = 0.75,
    rel_share_cap: float | None = None,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """V13: Strictly causal Inverse-Correlation × Drawdown-Damped Risk Parity blend (0.0 prefix-invariance)."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    T, N = mats[0].shape

    fam_rets = np.zeros((M, T), dtype=np.float64)
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            fam_rets[m_i, 1:] = np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1) - 0.0004 * np.sum(dw, axis=1)

    # Active-bar-only trailing vol (A09 fix: prevents pre-OOS zero-padding variance dilution!)
    act_m = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act_m, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)
    idx = np.arange(T)
    v_starts = np.maximum(0, idx - int(vol_window) + 1)
    v_act = cs_a[:, idx + 1] - cs_a[:, v_starts]
    v_cnt = np.maximum(v_act, 1.0)
    v_mean = (cs_r[:, idx + 1] - cs_r[:, v_starts]) / v_cnt
    v_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, v_starts]) / v_cnt - v_mean * v_mean, 1e-9)
    inv_vol = np.where(v_act >= 6.0, 1.0 / np.sqrt(v_var), 1.0)
    # Zero out completely inactive families once at least one peer has >= 12 active bars
    any_mature = np.max(v_act, axis=0, keepdims=True) >= 12.0
    inv_vol = np.where(any_mature & (v_act < 1.0), 0.0, inv_vol)

    # Expanding causal drawdown (strictly <= t)
    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-8))
    dd_mult = np.exp(-float(dd_k) * dd)

    # Active-bar-only trailing pairwise correlation matrix (strictly <= t)
    inv_corr = np.ones((M, T), dtype=np.float64)
    if M >= 2:
        cs_xy = np.zeros((M, M, T + 1), dtype=np.float64)
        cs_ab = np.zeros((M, M, T + 1), dtype=np.float64)
        for i in range(M):
            for j in range(i, M):
                prod = np.cumsum(fam_rets[i] * fam_rets[j])
                both = np.cumsum(act_m[i] * act_m[j])
                cs_xy[i, j, 1:] = prod
                cs_xy[j, i, 1:] = prod
                cs_ab[i, j, 1:] = both
                cs_ab[j, i, 1:] = both
        c_starts = np.maximum(0, idx - int(corr_window) + 1)
        c_act = cs_a[:, idx + 1] - cs_a[:, c_starts]
        c_cnt = np.maximum(c_act, 1.0)
        c_mean = (cs_r[:, idx + 1] - cs_r[:, c_starts]) / c_cnt
        c_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, c_starts]) / c_cnt - c_mean * c_mean, 1e-12)
        c_sd = np.sqrt(c_var)

        pos_corr_sum = np.zeros((M, T), dtype=np.float64)
        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                ab_cnt = np.maximum(cs_ab[i, j, idx + 1] - cs_ab[i, j, c_starts], 1.0)
                cov_ij = (cs_xy[i, j, idx + 1] - cs_xy[i, j, c_starts]) / ab_cnt - c_mean[i] * c_mean[j]
                rho_ij = np.clip(cov_ij / np.maximum(c_sd[i] * c_sd[j], 1e-10), -1.0, 1.0)
                shrink = np.clip(ab_cnt / float(corr_window), 0.0, 1.0)
                pos_corr_sum[i] += np.maximum(0.0, shrink * rho_ij)
        mean_pos_corr = pos_corr_sum / float(M - 1)
        inv_corr = np.where(
            c_act >= 24.0,
            np.power(np.maximum(1.0 - mean_pos_corr, 0.05), float(corr_gamma)),
            1.0,
        )

    score = inv_corr * dd_mult * inv_vol
    alloc = score / np.maximum(np.sum(score, axis=0, keepdims=True), 1e-12)

    raw_blend = np.zeros((T, N), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        raw_blend += alloc[m_i, :, None] * wm

    if apply_squeeze_brake:
        return apply_causal_squeeze_brake_and_share_cap(
            bundle,
            raw_blend,
            rebalance_bars=rebalance_bars,
            ema_alpha=ema_alpha,
            deadband=deadband,
            brake_strength=brake_strength,
            rel_share_cap=rel_share_cap,
            max_coin=max_coin,
            max_net=max_net,
            max_gross=max_gross,
        )

    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    reb = max(int(rebalance_bars), 1)
    db = float(deadband)
    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue
        if (t % reb) != 0:
            w_prev = w_prev * alive_t
            out[t] = w_prev.astype(np.float32)
            continue
        w_tgt = np.where(alive_t, raw_blend[t], 0.0)
        w_cand = np.where(np.abs(w_tgt - w_prev) < db, w_prev, w_tgt) if db > 0.0 else w_tgt
        w_t = float(ema_alpha) * w_cand + (1.0 - float(ema_alpha)) * w_prev
        w_prev = _project_c0_np(
            w_t, alive_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=rel_share_cap
        )
        out[t] = w_prev.astype(np.float32)
    return out


def apply_causal_gated_invcorr_dd_blend(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 84,
    corr_window: int = 168,
    corr_gamma: float = 1.0,
    dd_z_k: float = 1.2,
    mdd_z_k: float = 1.2,
    sr_prior_bars: int = 360,
    sr_prior_val: float = 1.0,
    sr_floor_cut: float = 0.75,
    sr_slope: float = 5.0,
    dd_z_cut: float = 1.10,
    dd_slope: float = 4.0,
    sr_beta: float = 1.5,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.55,
    deadband: float = 0.005,
    apply_squeeze_brake: bool = False,
    brake_strength: float = 0.35,
    rel_share_cap: float | None = None,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """W4_03: Strictly causal Pre-Registered All-Inclusive Sharpe/VolNormDD-Gated InvCorr Risk Parity (0.00e+00 parity)."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    T, N = mats[0].shape
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    sig_arr = np.asarray(bundle.vol_ref, dtype=np.float64)

    fam_rets = np.zeros((M, T), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            cost = 0.0004 * np.sum(dw, axis=1) + 0.025 * np.sum(sig_arr[:-1] * (dw ** 1.5), axis=1)
            fam_rets[m_i, 1:] = np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1) - cost

    act_m = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act_m, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)
    idx = np.arange(T)

    v_starts = np.maximum(0, idx - int(vol_window) + 1)
    v_act = cs_a[:, idx + 1] - cs_a[:, v_starts]
    v_cnt = np.maximum(v_act, 1.0)
    v_mean = (cs_r[:, idx + 1] - cs_r[:, v_starts]) / v_cnt
    v_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, v_starts]) / v_cnt - v_mean * v_mean, 1e-9)
    inv_vol = np.where(v_act >= 6.0, 1.0 / np.sqrt(v_var), 1.0)
    any_mature = np.max(v_act, axis=0, keepdims=True) >= 12.0
    inv_vol = np.where(any_mature & (v_act < 1.0), 0.0, inv_vol)

    e_act = cs_a[:, idx + 1]
    e_cnt = np.maximum(e_act, 1.0)
    e_mean = cs_r[:, idx + 1] / e_cnt
    e_var = np.maximum(cs_r2[:, idx + 1] / e_cnt - e_mean * e_mean, 1e-9)
    e_vol_ann = np.sqrt(e_var) * np.sqrt(2190.0)
    e_sr_raw = (e_mean / np.sqrt(e_var)) * np.sqrt(2190.0)
    e_sr_shrunk = (e_act * e_sr_raw + float(sr_prior_bars) * float(sr_prior_val)) / (e_act + float(sr_prior_bars))

    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-8))
    mdd = np.maximum.accumulate(dd, axis=1)
    dd_z = np.where(e_act >= 42.0, dd / np.maximum(e_vol_ann, 0.015), 0.0)
    mdd_z = np.where(e_act >= 42.0, mdd / np.maximum(e_vol_ann, 0.015), 0.0)
    mdd_z_shrunk = (e_act * mdd_z + float(sr_prior_bars) * 0.5) / (e_act + float(sr_prior_bars))

    dd_mult = np.exp(-float(dd_z_k) * dd_z - float(mdd_z_k) * np.maximum(0.0, mdd_z_shrunk - 0.5))
    sr_gate = 1.0 / (1.0 + np.exp(-float(sr_slope) * (e_sr_shrunk - float(sr_floor_cut))))
    dd_gate = 1.0 / (1.0 + np.exp(float(dd_slope) * (mdd_z_shrunk - float(dd_z_cut))))
    sr_tilt = np.exp(float(sr_beta) * np.clip(e_sr_shrunk - 1.0, -2.0, 2.0))
    quality_gate = sr_gate * dd_gate * sr_tilt

    inv_corr = np.ones((M, T), dtype=np.float64)
    if M >= 2 and float(corr_gamma) > 0.0:
        cs_xy = np.zeros((M, M, T + 1), dtype=np.float64)
        cs_ab = np.zeros((M, M, T + 1), dtype=np.float64)
        for i in range(M):
            for j in range(i, M):
                prod = np.cumsum(fam_rets[i] * fam_rets[j])
                both = np.cumsum(act_m[i] * act_m[j])
                cs_xy[i, j, 1:] = cs_xy[j, i, 1:] = prod
                cs_ab[i, j, 1:] = cs_ab[j, i, 1:] = both
        c_starts = np.maximum(0, idx - int(corr_window) + 1)
        c_act = cs_a[:, idx + 1] - cs_a[:, c_starts]
        c_cnt = np.maximum(c_act, 1.0)
        c_mean = (cs_r[:, idx + 1] - cs_r[:, c_starts]) / c_cnt
        c_sd = np.sqrt(np.maximum((cs_r2[:, idx + 1] - cs_r2[:, c_starts]) / c_cnt - c_mean * c_mean, 1e-12))
        pos_corr_sum = np.zeros((M, T), dtype=np.float64)
        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                ab_cnt = np.maximum(cs_ab[i, j, idx + 1] - cs_ab[i, j, c_starts], 1.0)
                cov_ij = (cs_xy[i, j, idx + 1] - cs_xy[i, j, c_starts]) / ab_cnt - c_mean[i] * c_mean[j]
                rho_ij = np.clip(cov_ij / np.maximum(c_sd[i] * c_sd[j], 1e-10), -1.0, 1.0)
                pos_corr_sum[i] += np.maximum(0.0, np.clip(ab_cnt / float(corr_window), 0.0, 1.0) * rho_ij)
        inv_corr = np.where(c_act >= 24.0, np.power(np.maximum(1.0 - pos_corr_sum / float(M - 1), 0.05), float(corr_gamma)), 1.0)

    score = quality_gate * inv_corr * dd_mult * inv_vol
    alloc = score / np.maximum(np.sum(score, axis=0, keepdims=True), 1e-12)
    raw_blend = np.zeros((T, N), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        raw_blend += alloc[m_i, :, None] * wm

    if apply_squeeze_brake:
        return apply_causal_squeeze_brake_and_share_cap(
            bundle, raw_blend, rebalance_bars=rebalance_bars, ema_alpha=ema_alpha, deadband=deadband,
            brake_strength=brake_strength, rel_share_cap=rel_share_cap,
            max_coin=max_coin, max_net=max_net, max_gross=max_gross,
        )
    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    reb = max(int(rebalance_bars), 1)
    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue
        if (t % reb) != 0:
            w_prev = w_prev * alive_t
            out[t] = w_prev.astype(np.float32)
            continue
        w_tgt = np.where(alive_t, raw_blend[t], 0.0)
        w_cand = np.where(np.abs(w_tgt - w_prev) < float(deadband), w_prev, w_tgt) if float(deadband) > 0.0 else w_tgt
        w_t = float(ema_alpha) * w_cand + (1.0 - float(ema_alpha)) * w_prev
        w_prev = _project_c0_np(w_t, alive_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=rel_share_cap)
        out[t] = w_prev.astype(np.float32)
    return out


def compute_causal_market_state_vol_panel(
    bundle: CryptoMarketBundle,
    *,
    mode: str = 'prem42_z',
    norm_win: int | None = 2190,
    min_periods: int = 126,
    ema_span: int = 12,
    strength: float = 0.38,
    tau: float = 1.50,
    rebalance_bars: int = 6,
    mult_deadband: float = 0.03,
) -> np.ndarray:
    """W4_05: Strictly causal, 0.00e+00 FP32 sign-even, permutation-invariant Market-State Vol Multiplier [T]."""
    alive = np.asarray(bundle.alive, dtype=bool)
    ret1 = np.asarray(bundle.ret1, dtype=np.float64)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    T, N = ret1.shape
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1), 1.0)
    idx = np.arange(T)

    prem42_abs = (np.tanh(np.abs(xo[:, :, 28])) * af).sum(axis=1) / na

    def _causal_z(x: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(x)])
        cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
        s = np.maximum(0, idx - int(norm_win) + 1) if norm_win is not None else np.zeros_like(idx)
        cnt = np.maximum((idx - s + 1).astype(np.float64), 1.0)
        mu = (cs[idx + 1] - cs[s]) / cnt
        var = np.maximum((cs2[idx + 1] - cs2[s]) / cnt - mu * mu, 1e-8)
        return np.clip(np.where(cnt >= int(min_periods), (x - mu) / np.sqrt(var), 0.0), -3.0, 3.0)

    def _causal_logr(x: np.ndarray, floor: float = 0.02) -> np.ndarray:
        xf = np.maximum(x, floor)
        cs = np.concatenate([[0.0], np.cumsum(xf)])
        s = np.maximum(0, idx - int(norm_win) + 1) if norm_win is not None else np.zeros_like(idx)
        cnt = np.maximum((idx - s + 1).astype(np.float64), 1.0)
        mu = (cs[idx + 1] - cs[s]) / cnt
        return np.clip(np.where(cnt >= int(min_periods), np.log(xf / np.maximum(mu, floor)), 0.0), -1.5, 1.5)

    if mode == 'prem42_z':
        raw_s = _causal_z(prem42_abs)
    elif mode == 'prem42_logr':
        raw_s = _causal_logr(prem42_abs, floor=0.02)
    elif mode == 'opprisk_3p_z':
        r64 = np.where(alive, np.nan_to_num(ret1, nan=0.0), 0.0)
        s42 = np.maximum(0, idx - 42 + 1)
        c42 = (idx - s42 + 1).astype(np.float64)
        mc42 = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            idx_a = np.flatnonzero(alive[t])
            m = len(idx_a)
            if m < 2:
                continue
            sub = r64[s42[t]:t + 1, idx_a]
            sub = sub - sub.mean(axis=0, keepdims=True)
            sd = np.sqrt(np.maximum((sub * sub).mean(axis=0), 1e-10))
            zs = (sub / sd[None, :]).sum(axis=1)
            mc42[t] = np.clip((float(np.mean(zs * zs)) - float(m)) / float(m * (m - 1)), -0.99, 0.99)
        cs_u = np.zeros((T + 1, N), dtype=np.float64); cs_u[1:] = np.cumsum(np.maximum(r64, 0.0) ** 2, axis=0)
        cs_d = np.zeros((T + 1, N), dtype=np.float64); cs_d[1:] = np.cumsum(np.maximum(-r64, 0.0) ** 2, axis=0)
        up_sv = np.sqrt((cs_u[idx + 1] - cs_u[s42]) / c42[:, None] + 1e-12)
        dn_sv = np.sqrt((cs_d[idx + 1] - cs_d[s42]) / c42[:, None] + 1e-12)
        max_sv42 = (np.maximum(up_sv, dn_sv) * af).sum(axis=1) / na
        raw_s = 0.50 * _causal_z(prem42_abs) + 0.25 * _causal_z(-mc42) + 0.25 * _causal_z(-max_sv42)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    if int(ema_span) > 1:
        a = 2.0 / (float(ema_span) + 1.0)
        sm = np.empty_like(raw_s); sm[0] = raw_s[0]
        for t in range(1, T):
            sm[t] = a * raw_s[t] + (1.0 - a) * sm[t - 1]
    else:
        sm = raw_s

    m_raw = np.exp(float(strength) * np.tanh(sm / float(tau)))
    out = np.ones(T, dtype=np.float32)
    m_cur = 1.0
    reb = max(int(rebalance_bars), 1)
    for t in range(T):
        if (t % reb) == 0 and abs(float(m_raw[t]) - m_cur) >= float(mult_deadband):
            m_cur = float(m_raw[t])
        out[t] = np.float32(m_cur)
    return out


def apply_causal_market_state_vol_schedule(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
    **panel_kwargs,
) -> np.ndarray:
    """W4_05 C0-safe wrapper applying causal Market-State Vol Multiplier (0.00e+00 FP32 parity)."""
    m = compute_causal_market_state_vol_panel(bundle, **panel_kwargs)
    T, N = weights_4h.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        al = bundle.alive[t]
        if not np.any(al):
            continue
        out[t] = _project_c0_np(
            np.asarray(weights_4h[t], dtype=np.float64) * float(m[t]),
            al, max_coin=max_coin, max_net=max_net, max_gross=max_gross,
        ).astype(np.float32)
    return out


def apply_cbg_udd_riskoff(
    w_in: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    *,
    L_c: int = 24,
    k_c: float = 0.50,
    fl_c: float = 0.20,
    k_dd: float = 1.50,
    z0_dd: float = 0.12,
    c_base: float = 0.25,
    fl_dd: float = 0.35,
    hwm_w: int = 360,
    reb: int = 6,
    ema_dn: float = 0.80,
    ema_up: float = 0.25,
    preserve_gross: bool = False,
) -> np.ndarray:
    """W4_14: Universal Dollar-Neutral Coin-Bleed Brake + Rebound-Unlatched Vol-Norm DD Gate (0.00e+00 FP32)."""
    dt = np.float32
    w = np.asarray(w_in, dtype=dt)
    r_in = np.asarray(ret1, dtype=dt)
    f_in = np.asarray(funding, dtype=dt)
    vref = np.asarray(vol_ref, dtype=dt)
    Tn, Nn = w.shape
    idx = np.arange(Tn)

    c_pnl = np.zeros((Tn, Nn), dtype=dt)
    c_pnl[1:] = w[:-1] * r_in[1:] - w[:-1] * f_in[1:]
    c_vol = np.zeros((Tn, Nn), dtype=dt)
    c_vol[1:] = np.abs(w[:-1]) * vref[:-1]
    cs_p = np.zeros((Tn + 1, Nn), dtype=dt); cs_p[1:] = np.cumsum(c_pnl, axis=0)
    cs_v2 = np.zeros((Tn + 1, Nn), dtype=dt); cs_v2[1:] = np.cumsum(c_vol * c_vol, axis=0)
    st = np.maximum(0, idx - int(L_c) + 1)
    sd_p = np.sqrt(np.maximum(cs_v2[idx + 1] - cs_v2[st], dt(1e-12)))
    z_c = np.where(sd_p > dt(1e-5), (cs_p[idx + 1] - cs_p[st]) / sd_p, dt(0.0))
    raw_mc = np.clip(dt(1.0) + dt(k_c) * np.minimum(dt(0.0), z_c), dt(fl_c), dt(1.0))

    w1 = np.zeros_like(w); m_cur = np.ones(Nn, dtype=dt); t_anchor = None
    for t in range(Tn):
        al = alive[t]; n_a = int(np.sum(al))
        if n_a == 0 or float(np.sum(np.abs(w[t]))) < 1e-12:
            continue
        if t_anchor is None:
            t_anchor = t
        if ((t - t_anchor) % int(reb)) == 0:
            a = np.where(raw_mc[t] < m_cur, dt(ema_dn), dt(ema_up))
            m_cur = a * raw_mc[t] + (dt(1.0) - a) * m_cur
        wt = np.where(al, w[t] * m_cur, dt(0.0))
        wt = np.where(al, wt - np.sum(wt) / dt(n_a), dt(0.0))
        if preserve_gross:
            g0, g1 = float(np.sum(np.abs(w[t]))), float(np.sum(np.abs(wt)))
            if g0 > 1e-8 and g1 > 1e-8:
                wt = wt * dt(min(g0 / g1, 1.20))
        w1[t] = _project_c0_np(wt.astype(np.float64), al, max_coin=0.18, max_net=0.50, max_gross=2.0).astype(dt)

    rb = np.zeros(Tn, dtype=dt)
    wp = np.vstack([np.zeros((1, Nn), dtype=dt), w1[:-2]])
    dw = np.abs(w1[:-1] - wp)
    rb[1:] = np.sum(w1[:-1] * r_in[1:] - w1[:-1] * f_in[1:], axis=1) - dt(0.0004) * np.sum(dw, axis=1) - dt(0.025) * np.sum(vref[:-1] * (dw ** dt(1.5)), axis=1)
    act = (np.abs(rb) > dt(1e-12)).astype(dt)
    cs_a = np.zeros(Tn + 1, dtype=dt); cs_a[1:] = np.cumsum(act)
    cs_r = np.zeros(Tn + 1, dtype=dt); cs_r[1:] = np.cumsum(rb)
    cs_r2 = np.zeros(Tn + 1, dtype=dt); cs_r2[1:] = np.cumsum(rb * rb)
    st_v = np.maximum(0, idx - 167); cnt_v = np.maximum(cs_a[idx + 1] - cs_a[st_v], dt(1.0))
    mu_v = (cs_r[idx + 1] - cs_r[st_v]) / cnt_v
    sig168 = np.sqrt(np.maximum((cs_r2[idx + 1] - cs_r2[st_v]) / cnt_v - mu_v * mu_v, dt(1e-10)))
    sig_ann = np.where(cnt_v >= dt(24.0), sig168 * dt(np.sqrt(2190.0)), dt(0.06))
    st_l = np.maximum(0, idx - int(L_c) + 1); cnt_l = np.maximum(cs_a[idx + 1] - cs_a[st_l], dt(1.0))
    z_tr = np.where(cnt_l >= dt(12.0), (cs_r[idx + 1] - cs_r[st_l]) / (np.sqrt(cnt_l) * np.maximum(sig168, dt(1e-5))), dt(0.0))
    bleed_gate = dt(1.0) / (dt(1.0) + np.exp(np.clip(dt(1.5) * z_tr, dt(-15.0), dt(15.0))))

    out = np.zeros_like(w1); eq = dt(1.0); eq_hist = np.ones(Tn, dtype=dt); s_cur = dt(1.0); t_anchor = None
    for t in range(Tn):
        al = alive[t]
        if t > 0 and float(np.sum(np.abs(out[t - 1]))) > 1e-12:
            dwt = np.abs(out[t - 1] - (out[t - 2] if t > 1 else np.zeros(Nn, dtype=dt)))
            rt = np.sum(out[t - 1] * r_in[t] - out[t - 1] * f_in[t]) - dt(0.0004) * np.sum(dwt) - dt(0.025) * np.sum(vref[t - 1] * (dwt ** dt(1.5)))
            eq = max(eq * (dt(1.0) + rt), dt(1e-4))
        eq_hist[t] = eq
        if not np.any(al) or float(np.sum(np.abs(w1[t]))) < 1e-12:
            continue
        if t_anchor is None:
            t_anchor = t
        if ((t - t_anchor) % int(reb)) == 0:
            pk = np.max(eq_hist[max(0, t - int(hwm_w) + 1):t + 1])
            z_dd = max(dt(0.0), dt(1.0) - eq / max(pk, dt(1e-8))) / max(sig_ann[t], dt(0.01))
            eff_k = dt(k_dd) * (dt(c_base) + (dt(1.0) - dt(c_base)) * bleed_gate[t])
            s_tgt = np.clip(dt(1.0) - eff_k * max(dt(0.0), z_dd - dt(z0_dd)), dt(fl_dd), dt(1.0))
            a = dt(ema_dn) if s_tgt < s_cur else dt(ema_up)
            s_cur = a * s_tgt + (dt(1.0) - a) * s_cur
        out[t] = w1[t] * s_cur
    return out


def apply_causal_pre_stagger_volceil_overlay(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    m_base: float = 2.4,
    vol_ceil_ann: float = 0.125,
    n_phases: int = 12,
    stagger_cadence: int = 12,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """W3_01/04 + W4_13: Strictly PRE-STAGGER StagK(V6VolCeil(W)) conviction-preserving vol recovery (0.00e+00 parity)."""
    w = np.asarray(weights_4h, dtype=np.float64)
    T, N = w.shape
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 1e-4)
    vref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 1e-4)
    cov = np.asarray(bundle.cov_shrunk, dtype=np.float64)
    alive = np.asarray(bundle.alive, dtype=bool)
    ann = math.sqrt(2190.0)

    w_scaled = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        al = alive[t]
        wt = np.where(al, w[t], 0.0)
        if float(np.sum(np.abs(wt))) < 1e-12:
            continue
        vr_ratio = np.maximum(v6[t] / vref[t], 1.0)
        w_adj = wt * vr_ratio
        var_fast = float(w_adj @ cov[t] @ w_adj)
        vol_fast_ann = math.sqrt(max(var_fast, 1e-12)) * ann
        mult = min(float(m_base), float(vol_ceil_ann) / max(vol_fast_ann, 1e-4))
        w_scaled[t] = _project_c0_np(
            wt * mult, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross,
        )

    K = max(int(stagger_cadence), 1)
    P = max(min(int(n_phases), K), 1)
    if K == 1:
        return w_scaled.astype(np.float32)
    phases = sorted({int(round(x)) % K for x in np.linspace(0, K - 1, P, endpoint=True)})
    acc = np.zeros((T, N), dtype=np.float64)
    for ph in phases:
        w_ph = np.zeros((T, N), dtype=np.float64)
        cur = np.zeros(N, dtype=np.float64)
        for t in range(T):
            al = alive[t]
            if not np.any(al):
                cur[:] = 0.0
                continue
            if (t % K) == ph or float(np.sum(np.abs(cur))) < 1e-12:
                cur = w_scaled[t].copy()
            else:
                cur = cur * al
            w_ph[t] = cur
        acc += w_ph
    out = acc / float(len(phases))
    for t in range(T):
        al = alive[t]
        if np.any(al):
            out[t] = _project_c0_np(out[t], al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
    return out.astype(np.float32)


def _causal_invcorr_dd_raw_blend(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 84,
    corr_window: int = 168,
    corr_gamma: float = 1.0,
    dd_k: float = 50.0,
    dd_vol_norm: bool = False,
    vol_floor_ann: float = 0.0,
    alloc_ema: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """W4_02: Strictly causal InvCorr x DD x InvVol raw weight blend [T, N] and allocation panel [M, T]."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    T, N = mats[0].shape

    fam_rets = np.zeros((M, T), dtype=np.float64)
    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            fam_rets[m_i, 1:] = (
                np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1)
                - 0.0004 * np.sum(dw, axis=1)
            )

    act_m = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act_m, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)

    idx = np.arange(T)
    v_starts = np.maximum(0, idx - int(vol_window) + 1)
    v_act = cs_a[:, idx + 1] - cs_a[:, v_starts]
    v_cnt = np.maximum(v_act, 1.0)
    v_mean = (cs_r[:, idx + 1] - cs_r[:, v_starts]) / v_cnt
    v_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, v_starts]) / v_cnt - v_mean * v_mean, 1e-9)
    v_sd = np.sqrt(v_var)

    ann = math.sqrt(2190.0)
    bar_vf = float(vol_floor_ann) / ann if float(vol_floor_ann) > 0.0 else 0.0
    inv_vol = np.where(v_act >= 6.0, 1.0 / np.maximum(v_sd, bar_vf), 1.0)
    any_mature = np.max(v_act, axis=0, keepdims=True) >= 12.0
    inv_vol = np.where(any_mature & (v_act < 1.0), 0.0, inv_vol)

    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-8))
    if dd_vol_norm:
        ann_vol = np.where(v_act >= 6.0, v_sd * ann, 0.05)
        dd_mult = np.exp(-float(dd_k) * (dd / np.maximum(ann_vol, 0.015)))
    else:
        dd_mult = np.exp(-float(dd_k) * dd)

    inv_corr = np.ones((M, T), dtype=np.float64)
    if M >= 2 and float(corr_gamma) > 0.0:
        cs_xy = np.zeros((M, M, T + 1), dtype=np.float64)
        cs_ab = np.zeros((M, M, T + 1), dtype=np.float64)
        for i in range(M):
            for j in range(i, M):
                prod = np.cumsum(fam_rets[i] * fam_rets[j])
                both = np.cumsum(act_m[i] * act_m[j])
                cs_xy[i, j, 1:] = cs_xy[j, i, 1:] = prod
                cs_ab[i, j, 1:] = cs_ab[j, i, 1:] = both
        c_starts = np.maximum(0, idx - int(corr_window) + 1)
        c_act = cs_a[:, idx + 1] - cs_a[:, c_starts]
        c_cnt = np.maximum(c_act, 1.0)
        c_mean = (cs_r[:, idx + 1] - cs_r[:, c_starts]) / c_cnt
        c_sd = np.sqrt(np.maximum((cs_r2[:, idx + 1] - cs_r2[:, c_starts]) / c_cnt - c_mean * c_mean, 1e-12))
        pos_corr_sum = np.zeros((M, T), dtype=np.float64)
        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                ab_cnt = np.maximum(cs_ab[i, j, idx + 1] - cs_ab[i, j, c_starts], 1.0)
                cov_ij = (cs_xy[i, j, idx + 1] - cs_xy[i, j, c_starts]) / ab_cnt - c_mean[i] * c_mean[j]
                rho_ij = np.clip(cov_ij / np.maximum(c_sd[i] * c_sd[j], 1e-10), -1.0, 1.0)
                pos_corr_sum[i] += np.maximum(0.0, np.clip(ab_cnt / float(corr_window), 0.0, 1.0) * rho_ij)
        inv_corr = np.where(
            c_act >= 24.0,
            np.power(np.maximum(1.0 - pos_corr_sum / float(M - 1), 0.05), float(corr_gamma)),
            1.0,
        )

    score = inv_corr * dd_mult * inv_vol
    alloc = score / np.maximum(np.sum(score, axis=0, keepdims=True), 1e-12)
    if float(alloc_ema) < 1.0:
        a_e = float(alloc_ema)
        a_sm = alloc.copy()
        for t in range(1, T):
            a_sm[:, t] = a_e * alloc[:, t] + (1.0 - a_e) * a_sm[:, t - 1]
        alloc = a_sm / np.maximum(np.sum(a_sm, axis=0, keepdims=True), 1e-12)

    raw_blend = np.zeros((T, N), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        raw_blend += alloc[m_i, :, None] * wm
    return raw_blend, alloc


def _apply_deadband_c0_np(
    bundle: CryptoMarketBundle,
    w_in: np.ndarray,
    *,
    deadband: float = 0.005,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
    rel_share_cap: float | None = None,
) -> np.ndarray:
    """Strictly causal bar-by-bar per-coin deadband + hard C0 projection (0.00e+00 FP32 sign-odd)."""
    w_arr = np.asarray(w_in, dtype=np.float64)
    T, N = w_arr.shape
    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    db = float(deadband)
    for t in range(T):
        alive_t = bundle.alive[t]
        if not np.any(alive_t):
            w_prev[:] = 0.0
            continue
        w_t = np.where(alive_t, w_arr[t], 0.0)
        w_cand = np.where(np.abs(w_t - w_prev) < db, w_prev, w_t) if db > 0.0 else w_t
        w_prev = _project_c0_np(
            w_cand, alive_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=rel_share_cap
        )
        out[t] = w_prev.astype(np.float32)
    return out


def apply_causal_hierarchical_cluster_invcorr_dd_blend(
    bundle: CryptoMarketBundle,
    legacy_weights: dict[str, np.ndarray],
    ortho_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 84,
    corr_window: int = 168,
    c1_vol_floor_ann: float = 0.03,
    c1_dd_k: float = 50.0,
    c1_rebalance_bars: int = 6,
    c1_ema_alpha: float = 0.55,
    c1_deadband: float = 0.005,
    c1_brake_strength: float = 0.35,
    c1_rel_share_cap: float | None = 0.125,
    c2_corr_gamma: float = 0.5,
    c2_dd_k: float = 1.5,
    c2_dd_vol_norm: bool = True,
    c2_deadband: float = 0.005,
    l2_dd_k: float = 1.5,
    l2_dd_vol_norm: bool = True,
    l2_deadband: float = 0.005,
    l2_rel_share_cap: float | None = None,
    alloc_ema: float = 0.15,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """W4_02: Strictly causal 2-Level Hierarchical No-Double-Brake Cluster InvCorrDD Allocator (0.00e+00 parity)."""
    c1_raw, _ = _causal_invcorr_dd_raw_blend(
        bundle, legacy_weights, vol_window=vol_window, corr_window=corr_window,
        corr_gamma=1.0, dd_k=c1_dd_k, dd_vol_norm=False, vol_floor_ann=c1_vol_floor_ann, alloc_ema=1.0,
    )
    w_c1 = apply_causal_squeeze_brake_and_share_cap(
        bundle, c1_raw, rebalance_bars=c1_rebalance_bars, ema_alpha=c1_ema_alpha,
        deadband=c1_deadband, brake_strength=c1_brake_strength, rel_share_cap=c1_rel_share_cap,
        max_coin=max_coin, max_net=max_net, max_gross=max_gross,
    )
    c2_raw, _ = _causal_invcorr_dd_raw_blend(
        bundle, ortho_weights, vol_window=vol_window, corr_window=corr_window,
        corr_gamma=c2_corr_gamma, dd_k=c2_dd_k, dd_vol_norm=c2_dd_vol_norm, vol_floor_ann=0.0, alloc_ema=alloc_ema,
    )
    w_c2 = _apply_deadband_c0_np(
        bundle, c2_raw, deadband=c2_deadband, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=None,
    )
    l2_raw, _ = _causal_invcorr_dd_raw_blend(
        bundle, {'C1_Legacy': w_c1, 'C2_Ortho': w_c2}, vol_window=vol_window, corr_window=corr_window,
        corr_gamma=0.0, dd_k=l2_dd_k, dd_vol_norm=l2_dd_vol_norm, vol_floor_ann=0.0, alloc_ema=alloc_ema,
    )
    return _apply_deadband_c0_np(
        bundle, l2_raw, deadband=l2_deadband, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=l2_rel_share_cap,
    )


def apply_causal_prestagger_v6_volceil_v2(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    stagger_bars: int = 2,
    target_vol_ann: float = 0.12,
    v6_mult: float = 0.90,
    real_vol_windows: tuple[int, ...] = (18, 42),
    max_mult: float = 3.5,
    min_mult: float = 0.5,
    scale_reb_bars: int = 6,
    derisk_drop_frac: float = 0.10,
    mult_deadband: float = 0.08,
    weight_deadband: float = 0.006,
    rel_share_cap: float | None = 0.125,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """W4_02 True Pre-Stagger V6+VolCeil: V6VolCeil(StagK(W)) with zero de-risking lag & 0.00e+00 parity."""
    w_in = np.asarray(weights_4h, dtype=np.float64)
    T, N = w_in.shape
    ann = math.sqrt(2190.0)
    K = max(int(stagger_bars), 1)
    if K > 1:
        cs = np.zeros((T + 1, N), dtype=np.float64)
        cs[1:] = np.cumsum(w_in, axis=0)
        idx = np.arange(T)
        st = np.maximum(0, idx - K + 1)
        act = (np.sum(np.abs(w_in), axis=1) > 1e-12).astype(np.float64)
        cs_a = np.zeros(T + 1, dtype=np.float64)
        cs_a[1:] = np.cumsum(act)
        cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
        w_base = np.where(act[:, None] > 0.5, (cs[idx + 1] - cs[st]) / cnt[:, None], 0.0)
    else:
        w_base = w_in.copy()

    real_vol = np.zeros(T, dtype=np.float64)
    if real_vol_windows and T > 1:
        r_arr = np.asarray(bundle.ret1, dtype=np.float64)
        f_arr = np.asarray(bundle.funding, dtype=np.float64)
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), w_base[:-2]])
        dw = np.abs(w_base[:-1] - wp)
        pret = np.zeros(T, dtype=np.float64)
        pret[1:] = np.sum(w_base[:-1] * r_arr[1:] - w_base[:-1] * f_arr[1:], axis=1) - 0.0004 * np.sum(dw, axis=1)
        act_p = (np.abs(pret) > 1e-12).astype(np.float64)
        cs_a = np.zeros(T + 1, dtype=np.float64)
        cs_r = np.zeros(T + 1, dtype=np.float64)
        cs_r2 = np.zeros(T + 1, dtype=np.float64)
        cs_a[1:] = np.cumsum(act_p)
        cs_r[1:] = np.cumsum(pret)
        cs_r2[1:] = np.cumsum(pret * pret)
        idx = np.arange(T)
        for win in real_vol_windows:
            st = np.maximum(0, idx - int(win) + 1)
            va = cs_a[idx + 1] - cs_a[st]
            vc = np.maximum(va, 1.0)
            vm = (cs_r[idx + 1] - cs_r[st]) / vc
            vv = np.maximum((cs_r2[idx + 1] - cs_r2[st]) / vc - vm * vm, 1e-10)
            real_vol = np.maximum(real_vol, np.where(va >= 6.0, np.sqrt(vv) * ann, 0.0))

    v6 = np.asarray(bundle.v6, dtype=np.float64)
    vref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 1e-4)
    cov_all = np.asarray(bundle.cov_shrunk, dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)
    m_prev: float | None = None
    w_prev = np.zeros(N, dtype=np.float64)
    t_anchor: int | None = None
    reb = max(int(scale_reb_bars), 1)

    for t in range(T):
        al = bundle.alive[t]
        if not np.any(al):
            w_prev[:] = 0.0
            continue
        wt = np.where(al, w_base[t], 0.0)
        if float(np.sum(np.abs(wt))) <= 1e-10:
            w_prev[:] = 0.0
            continue
        if t_anchor is None:
            t_anchor = t
        cov_t = cov_all[t]
        sig42 = math.sqrt(max(float(wt @ cov_t @ wt), 1e-12)) * ann
        if float(v6_mult) > 0.0:
            wv6 = wt * np.maximum(1.0, float(v6_mult) * (v6[t] / vref[t]))
            sig_v6 = math.sqrt(max(float(wv6 @ cov_t @ wv6), 1e-12)) * ann
        else:
            sig_v6 = sig42
        sig_eff = max(sig42, sig_v6, real_vol[t], 1e-4)
        m_raw = float(np.clip(float(target_vol_ann) / sig_eff, float(min_mult), float(max_mult)))

        is_reb = ((t - t_anchor) % reb) == 0
        if m_prev is None:
            m_cur, derisk = m_raw, False
        elif m_raw < m_prev * (1.0 - float(derisk_drop_frac)):
            m_cur, derisk = m_raw, True
        elif is_reb:
            derisk = m_raw < m_prev
            if abs(m_raw - m_prev) / max(m_prev, 1e-6) < float(mult_deadband) and not derisk:
                m_cur = m_prev
            else:
                m_cur = 0.85 * m_raw + 0.15 * m_prev if derisk else 0.35 * m_raw + 0.65 * m_prev
        else:
            m_cur, derisk = m_prev, False
        m_prev = m_cur

        ws = wt * m_cur
        if float(weight_deadband) > 0.0 and not derisk:
            ws = np.where(np.abs(ws - w_prev) < float(weight_deadband), w_prev, ws)
        w_prev = _project_c0_np(
            ws, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, rel_share_cap=rel_share_cap
        )
        out[t] = w_prev.astype(np.float32)
    return out


def _project_c0_batch_np(
    W: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
    rel_share_cap: float | None = None,
    rel_net_cap: float | None = None,
) -> np.ndarray:
    """Vectorized [P, N] strictly sign-odd, permutation-equivariant C0 projection across staggered phases."""
    W = np.where(alive_t[None, :], W, 0.0).astype(np.float64, copy=True)
    n_a = max(float(np.sum(alive_t)), 1.0)
    use_rel = (rel_share_cap is not None) and (float(rel_share_cap) > 0.0)
    use_rnet = (rel_net_cap is not None) and (float(rel_net_cap) >= 0.0)
    for _ in range(4):
        W = np.clip(np.where(alive_t[None, :], W, 0.0), -max_coin, max_coin)
        gc = np.sum(np.abs(W), axis=1, keepdims=True)
        if use_rel:
            cap_val = np.where(gc > 1e-12, float(rel_share_cap) * (16.0 / n_a) * gc, max_coin)
            W = np.clip(W, -cap_val, cap_val)
            gc = np.sum(np.abs(W), axis=1, keepdims=True)
        net = np.sum(W, axis=1, keepdims=True)
        net_lim = np.minimum(float(max_net), float(rel_net_cap) * gc) if use_rnet else float(max_net)
        exc = net - np.clip(net, -net_lim, net_lim)
        W = np.where(alive_t[None, :], W - exc / n_a, 0.0)
    W = np.clip(np.where(alive_t[None, :], W, 0.0), -max_coin, max_coin)
    gr = np.sum(np.abs(W), axis=1, keepdims=True)
    W = np.where(gr > max_gross, W * (max_gross / np.maximum(gr, 1e-8)), W)
    return np.where(alive_t[None, :], W, 0.0)


def _compute_causal_v6_corr24_cov(
    bundle: CryptoMarketBundle,
    *,
    corr_window: int = 24,
    corr_shrink: float = 0.35,
    v6_mult: float = 1.0,
) -> np.ndarray:
    """Strictly causal O(T) 24-bar shrunk correlation matrix scaled by max(vol_ref, v6_mult * v6)."""
    T, N = bundle.ret1.shape
    r64 = np.where(bundle.alive, np.nan_to_num(bundle.ret1, nan=0.0).astype(np.float64), 0.0)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_r[1:] = np.cumsum(r64, axis=0)
    cs_rr[1:] = np.cumsum(r64[:, :, None] * r64[:, None, :], axis=0)

    idx = np.arange(T)
    s0 = np.maximum(0, idx - int(corr_window) + 1)
    cnt = (idx - s0 + 1).astype(np.float64)
    mean_r = (cs_r[idx + 1] - cs_r[s0]) / cnt[:, None]
    cov = (cs_rr[idx + 1] - cs_rr[s0]) / cnt[:, None, None] - mean_r[:, :, None] * mean_r[:, None, :]
    var = np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.005 ** 2, 1.0)
    sd = np.sqrt(var)
    corr = np.clip(cov / (sd[:, :, None] * sd[:, None, :]), -0.99, 0.99)
    ar = np.arange(N)
    corr[:, ar, ar] = 1.0
    corr_shr = (1.0 - float(corr_shrink)) * corr + float(corr_shrink) * np.eye(N, dtype=np.float64)[None, :, :]
    v_eff = np.maximum(
        np.asarray(bundle.vol_ref, dtype=np.float64),
        float(v6_mult) * np.asarray(bundle.v6, dtype=np.float64),
    )
    return corr_shr * v_eff[:, :, None] * v_eff[:, None, :]


def apply_causal_staggered12_volceil_blend(
    bundle: CryptoMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_ceil_ann: float = 0.085,
    max_mult: float | None = None,
    dvol_window: int = 42,
    dvol_ceil_ratio: float = 0.88,
    corr24_window: int = 24,
    corr24_shrink: float = 0.35,
    v6_mult: float = 1.0,
    vol_window: int = 84,
    corr_window: int = 168,
    corr_gamma: float = 1.0,
    dd_k: float = 50.0,
    n_phases: int = 12,
    ema_alpha: float = 0.85,
    ema_cover: float = 0.72,
    deadband_rel: float = 0.020,
    brake_strength: float = 0.35,
    rel_share_cap: float | None = 0.125,
    rel_net_cap: float | None = 0.14,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
    phase_offset: int = 0,
    return_phases: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """W4_01: PRE-STAGGER 12-Phase Staggered InvCorrDD + DVol42 + Corr24 + V6+VolCeil + RelNetCap."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    T, N = mats[0].shape
    ann = math.sqrt(float(BARS_PER_YEAR))
    idx = np.arange(T)

    r_arr = np.asarray(bundle.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle.funding, dtype=np.float64)
    fam_rets = np.zeros((M, T), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            fam_rets[m_i, 1:] = (
                np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1)
                - 0.0004 * np.sum(dw, axis=1)
            )

    act_m = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act_m, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)

    v_s = np.maximum(0, idx - int(vol_window) + 1)
    v_act = cs_a[:, idx + 1] - cs_a[:, v_s]
    v_cnt = np.maximum(v_act, 1.0)
    v_mean = (cs_r[:, idx + 1] - cs_r[:, v_s]) / v_cnt
    v_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, v_s]) / v_cnt - v_mean * v_mean, 1e-9)
    inv_vol = np.where(v_act >= 6.0, 1.0 / np.sqrt(v_var), 1.0)
    any_mature = np.max(v_act, axis=0, keepdims=True) >= 12.0
    inv_vol = np.where(any_mature & (v_act < 1.0), 0.0, inv_vol)

    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-8))
    dd_mult = np.exp(-float(dd_k) * dd)

    inv_corr = np.ones((M, T), dtype=np.float64)
    if M >= 2:
        cs_xy = np.zeros((M, M, T + 1), dtype=np.float64)
        cs_ab = np.zeros((M, M, T + 1), dtype=np.float64)
        for i in range(M):
            for j in range(i, M):
                prod = np.cumsum(fam_rets[i] * fam_rets[j])
                both = np.cumsum(act_m[i] * act_m[j])
                cs_xy[i, j, 1:] = cs_xy[j, i, 1:] = prod
                cs_ab[i, j, 1:] = cs_ab[j, i, 1:] = both
        c_s = np.maximum(0, idx - int(corr_window) + 1)
        c_act = cs_a[:, idx + 1] - cs_a[:, c_s]
        c_cnt = np.maximum(c_act, 1.0)
        c_mean = (cs_r[:, idx + 1] - cs_r[:, c_s]) / c_cnt
        c_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, c_s]) / c_cnt - c_mean * c_mean, 1e-12)
        c_sd = np.sqrt(c_var)
        pos_corr_sum = np.zeros((M, T), dtype=np.float64)
        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                ab_cnt = np.maximum(cs_ab[i, j, idx + 1] - cs_ab[i, j, c_s], 1.0)
                cov_ij = (cs_xy[i, j, idx + 1] - cs_xy[i, j, c_s]) / ab_cnt - c_mean[i] * c_mean[j]
                rho_ij = np.clip(cov_ij / np.maximum(c_sd[i] * c_sd[j], 1e-10), -1.0, 1.0)
                shrink = np.clip(ab_cnt / float(corr_window), 0.0, 1.0)
                pos_corr_sum[i] += np.maximum(0.0, shrink * rho_ij)
        mean_pos_corr = pos_corr_sum / float(M - 1)
        inv_corr = np.where(
            c_act >= 24.0,
            np.power(np.maximum(1.0 - mean_pos_corr, 0.05), float(corr_gamma)),
            1.0,
        )

    score = inv_corr * dd_mult * inv_vol
    alloc = score / np.maximum(np.sum(score, axis=0, keepdims=True), 1e-12)
    raw_blend = np.zeros((T, N), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        raw_blend += alloc[m_i, :, None] * wm

    cov_v6_c24 = _compute_causal_v6_corr24_cov(
        bundle, corr_window=corr24_window, corr_shrink=corr24_shrink, v6_mult=v6_mult
    )
    vol_v6c24 = np.sqrt(np.maximum(np.einsum('ti,tij,tj->t', raw_blend, cov_v6_c24, raw_blend), 1e-12)) * ann

    rp = np.zeros(T, dtype=np.float64)
    if T > 1:
        wp_b = np.vstack([np.zeros((1, N), dtype=np.float64), raw_blend[:-2]])
        dw_b = np.abs(raw_blend[:-1] - wp_b)
        rp[1:] = (
            np.sum(raw_blend[:-1] * r_arr[1:] - raw_blend[:-1] * f_arr[1:], axis=1)
            - 0.0004 * np.sum(dw_b, axis=1)
        )
    dn2 = np.minimum(rp, 0.0) ** 2
    cs_dn = np.zeros(T + 1, dtype=np.float64)
    cs_ac = np.zeros(T + 1, dtype=np.float64)
    cs_dn[1:] = np.cumsum(dn2)
    cs_ac[1:] = np.cumsum((np.abs(rp) > 1e-12).astype(np.float64))
    d_s = np.maximum(0, idx - int(dvol_window) + 1)
    d_cnt = cs_ac[idx + 1] - cs_ac[d_s]
    dvol_ann = np.where(
        d_cnt >= 12.0,
        np.sqrt(2.0 * (cs_dn[idx + 1] - cs_dn[d_s]) / np.maximum(d_cnt, 1.0)) * ann,
        0.0,
    )

    if max_mult is None:
        act_v = (vol_v6c24 > 1e-4).astype(np.float64)
        v_exp = np.sqrt((np.cumsum((vol_v6c24 * vol_v6c24) * act_v) + 84.0 * (0.036 ** 2)) / (np.cumsum(act_v) + 84.0))
        bm = np.clip(float(vol_ceil_ann) / np.maximum(v_exp, 1e-3), 0.25, 8.0)
    else:
        bm = np.full(T, float(max_mult), dtype=np.float64)

    sc_v6 = np.minimum(bm, float(vol_ceil_ann) / np.maximum(vol_v6c24, 1e-4))
    dc_ann = float(dvol_ceil_ratio) * float(vol_ceil_ann)
    sc_dv = np.where(dvol_ann > 1e-5, np.minimum(1.0, dc_ann / np.maximum(bm * dvol_ann, 1e-4)), 1.0)
    w_pre = raw_blend * (sc_v6 * sc_dv)[:, None]

    P = max(int(n_phases), 1)
    mom18 = np.asarray(bundle.X_odd[:, :, 3], dtype=np.float64)
    mom42 = np.asarray(bundle.X_odd[:, :, 4], dtype=np.float64)
    oi_p = np.clip(np.asarray(bundle.X_even[:, :, 8], dtype=np.float64), 0.0, 1.0)
    v_ratio = np.asarray(bundle.v6, dtype=np.float64) / np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 1e-4)
    v6_s = np.clip(v_ratio - 1.15, 0.0, 1.0)
    sb_gate = np.clip(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)

    tr = np.zeros((P, N), dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)
    phases_out = np.zeros((P, T, N), dtype=np.float32) if return_phases else None
    alpha = float(ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    b_str = float(brake_strength)
    db_r = float(deadband_rel)
    off = int(phase_offset) % P

    for t in range(T):
        a = bundle.alive[t]
        if not np.any(a):
            tr[:] = 0.0
            continue
        p_reb = (t + off) % P
        w_t0 = np.where(a, w_pre[t], 0.0)
        w_ref = tr.copy()
        w_ref[p_reb] = w_t0
        sgn = np.sign(w_ref)
        opp42 = np.maximum(0.0, -sgn * mom42[t][None, :])
        opp18 = np.maximum(0.0, -sgn * mom18[t][None, :])
        trig = np.maximum(
            np.clip((opp42 * sb_gate[t][None, :] - 0.18) / 0.32, 0.0, 1.0),
            np.clip((opp18 - 0.35) / 0.35, 0.0, 1.0) * (v6_s[t] * oi_p[t])[None, :],
        )
        damp = 1.0 - b_str * trig

        cm = a[None, :] & (trig > 0.15)
        cm[p_reb] = False
        tr_new = np.where(cm, a_cov * (tr * damp) + (1.0 - a_cov) * tr, tr * a[None, :])
        if np.any(cm):
            tr_new = _project_c0_batch_np(
                tr_new, a, max_coin=max_coin, max_net=max_net, max_gross=max_gross,
                rel_share_cap=None, rel_net_cap=rel_net_cap,
            )

        w_tgt = w_t0 * damp[p_reb]
        if db_r > 0.0:
            g_ref = max(float(np.sum(np.abs(w_tgt))), float(np.sum(np.abs(tr[p_reb]))))
            db = db_r * g_ref
            byp = (trig[p_reb] > 0.05) & (np.abs(w_tgt) < np.abs(tr[p_reb]))
            wc = np.where((np.abs(w_tgt - tr[p_reb]) < db) & (~byp), tr[p_reb], w_tgt)
        else:
            wc = w_tgt
        av = np.where((trig[p_reb] > 0.05) & (np.abs(wc) < np.abs(tr[p_reb])), a_cov, alpha)
        tr_new[p_reb] = _project_c0_np(
            av * wc + (1.0 - av) * tr[p_reb], a, max_coin=max_coin, max_net=max_net, max_gross=max_gross,
            rel_share_cap=rel_share_cap, rel_net_cap=rel_net_cap,
        )
        tr = tr_new
        out[t] = np.mean(tr, axis=0).astype(np.float32)
        if phases_out is not None:
            phases_out[:, t, :] = tr.astype(np.float32)

    return (out, phases_out) if return_phases else out


def run_forensics(gen: int, *, ckpt_root: Path = NEXT_CKPT_ROOT, runs_dir: Path = NEXT_RUNS_DIR, bundle_dir: Path = BUNDLE_CACHE_DIR) -> dict:
    """Run deep read-only forensics on generation `gen` (`7`..`20`)."""
    res_path = runs_dir / f'rl_crypto_v{gen}_results.json'
    if not res_path.is_file():
        raise FileNotFoundError(f'Missing results ledger: {res_path}')
    rep = json.loads(res_path.read_text(encoding='utf-8'))
    bundle_16 = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')

    ts = bundle_16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')))
    ckpt_dir = ckpt_root / f'v{gen}'

    fam_forensics: dict[str, dict] = {}
    fam_weights_map: dict[str, np.ndarray] = {}

    for fname, fentry in rep.get('families', {}).items():
        p_npz = ckpt_dir / f'{fname}_oos.npz'
        if not p_npz.is_file():
            continue
        with np.load(p_npz, allow_pickle=False) as z:
            sw = np.asarray(z['seed_weights'], dtype=np.float32)
        ens_w = np.mean(sw, axis=0).astype(np.float32)
        fam_weights_map[fname] = ens_w
        m = fentry['metrics']
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        fam_forensics[fname] = {
            'sr_1x': c1['sharpe_4h'],
            'sr_2x': c2['sharpe_4h'],
            'ex_btc_asr': c1['ex_btc_alpha_sharpe_1d'],
            'calmar': c1['calmar'],
            'mdd_pct': c1['mdd_pct'],
            'to_y': c1['ann_turnover_x'],
            'funding_pct': c1['funding_pnl_pct'],
            'ex_trx_1x_2x': [sb['ex_trx_1x_sr'], sb['ex_trx_2x_sr']],
            'trx_gross_share_pct': sb['trx_gross_share_pct'],
            'xrp_net_pnl_pct': sb['xrp_net_pnl_pct'],
            'pos_coins': sb['pos_coins'],
            'bear_sr': m['bear_sr_1x'],
            'jul_aug_2026_sr': m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x'),
            'seed_w_corr': _cross_seed_weight_corr(sw, oix),
            'single_seed_mean_sd': [fentry['single_seed_sr_mean'], fentry['single_seed_sr_std']],
            'gate_mean_price_carry_crowd': fentry.get('gate_mean_price_carry_crowd'),
            'gate_std_price_carry_crowd': fentry.get('gate_std_price_carry_crowd'),
            'factor_exposures': _factor_exposures(ens_w, bundle_16, oix),
        }

    # Causal risk parity & V13 InvCorr-DD + SqueezeBrake diagnostics across current generation families
    zero_retrain: dict[str, dict] = {}
    if len(fam_weights_map) >= 2:
        for zname, w_z in [
            (
                f'V{gen}_CausalRiskParity_EMA70',
                apply_causal_risk_parity_blend(bundle_16, fam_weights_map, vol_window=84, ema_alpha=0.70, rebalance_bars=3),
            ),
            (
                f'V{gen}_CausalInvCorrDD_SqueezeBrake',
                apply_causal_invcorr_dd_blend(
                    bundle_16,
                    fam_weights_map,
                    vol_window=84,
                    corr_window=168,
                    dd_k=50.0,
                    rebalance_bars=6,
                    ema_alpha=0.55,
                    deadband=0.005,
                    apply_squeeze_brake=True,
                    brake_strength=0.75,
                    rel_share_cap=0.125,
                ),
            ),
        ]:
            m_z = eval_crypto_weight_matrix(bundle_16, w_z)
            zero_retrain[zname] = {
                'sr_1x': m_z['cost1']['sharpe_4h'],
                'sr_2x': m_z['cost2']['sharpe_4h'],
                'sr_3x': m_z['stress_and_breadth']['sharpe_4h_3x'],
                'break_even_x': m_z['stress_and_breadth']['break_even_x'],
                'ex_btc_asr': m_z['cost1']['ex_btc_alpha_sharpe_1d'],
                'calmar': m_z['cost1']['calmar'],
                'mdd_pct': m_z['cost1']['mdd_pct'],
                'to_y': m_z['cost1']['ann_turnover_x'],
                'ex_trx_1x_2x': [m_z['stress_and_breadth']['ex_trx_1x_sr'], m_z['stress_and_breadth']['ex_trx_2x_sr']],
                'xrp_net_pnl_pct': m_z['stress_and_breadth']['xrp_net_pnl_pct'],
                'pos_coins': m_z['stress_and_breadth']['pos_coins'],
                'bear_sr': m_z['bear_sr_1x'],
                'jul_aug_2026_sr': m_z['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x'),
            }

    out = {
        'gen': int(gen),
        'inter_family_return_corr': rep.get('inter_family_return_corr'),
        'families': fam_forensics,
        'zero_retrain_ablations': zero_retrain,
    }
    out_path = runs_dir / f'rl_crypto_v{gen}_forensics.json'
    atomic_json_write(out_path, out)
    f_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    out_path.with_suffix('.json.sha256').write_text(f'{f_sha}  {out_path.name}\n', encoding='utf-8')
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='RL Crypto Next Forensics')
    parser.add_argument('--gen', type=int, required=True)
    args = parser.parse_args(argv)
    res = run_forensics(args.gen)
    print(f'=== V{args.gen} Deep Forensics ===')
    for k, v in res['families'].items():
        fx = v['factor_exposures']
        top_f = sorted(fx.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        print(
            f'  {k:40s} 1x={v["sr_1x"]:+.2f} 2x={v["sr_2x"]:+.2f} w_corr={v["seed_w_corr"]:.2f} '
            f'gates={v["gate_mean_price_carry_crowd"]} top_factors={top_f} XRP={v["xrp_net_pnl_pct"]:+.1f}% JulAug={v["jul_aug_2026_sr"]:+.2f}'
        )
    for k, v in res['zero_retrain_ablations'].items():
        print(f'  [ZeroRetrain] {k}: {v}')
    return res


if __name__ == '__main__':
    main()
