"""Mode A (4h-Direction + 1h Execution/Risk Hybrid Layer) for RL Crypto Next.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/hourly_1h/`.
Implements:
1. `upsample_4h_weights_causal`: strict zero-lookahead 4h -> 1h alignment where 4h bar `t0`
   (closing at `t0 + 4h`) first becomes executable at 1h bar `t0 + 3h` (closing at `t0 + 4h`).
2. Mode A1 (`apply_1h_staggered_volceil`): 1h staggered hourly execution tranches + 1h fast V6 VolCeil.
3. Mode A2 (`apply_1h_fast_squeeze_brake`): 1h intraday emergency SqueezeBrake + strict zero-centering.
4. Mode A3 (`apply_1h_full_hybrid`): Mode A1 + Mode A2 + 1h pre-funding-settlement extreme-crowding guard.

All overlays guarantee:
- 0.00e+00 prefix causality (future bars cannot alter past weights)
- 0.00e+00 FP32 sign-flip equivariance (simultaneous -w, -X_odd, -ret1, -funding => exact -w_out)
- Hard C0 compliance (max_coin <= 0.18, max_gross <= 2.0, max_abs_net <= 0.50, dead coins == 0)
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    _project_c0_batch_np,
    _project_c0_np,
    apply_causal_hierarchical_cluster_invcorr_dd_blend,
    apply_causal_prestagger_v6_volceil_v2,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h import (
    DEFAULT_1H_BUNDLE_PATH,
    HOURLY_CKPT_DIR,
    MODE_A_RESULTS_PATH,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)


# ---------------------------------------------------------------------------
# 1. Strictly Causal 4h -> 1h Weight Upsampling
# ---------------------------------------------------------------------------

def upsample_4h_weights_causal(
    w_4h: np.ndarray,
    ts_4h: pd.DatetimeIndex,
    ts_1h: pd.DatetimeIndex,
) -> np.ndarray:
    """Strictly causal 4h -> 1h weight upsampler.

    A 4h bar with `open_time = t0` closes at wall-clock `t0 + 4h`.
    Its resulting portfolio weight `w_4h[i]` first becomes executable at the 1h bar
    `ts_1h == t0 + 3h` (which also closes at wall-clock `t0 + 4h` and earns `ret1_1h[t0 + 4h]`),
    held across `[t0 + 3h, t0 + 4h, t0 + 5h, t0 + 6h]` — matching the exact 4h convention where
    `w_4h[i]` earns the next 4h return `[t0 + 4h, t0 + 8h)`.
    """
    w4 = np.asarray(w_4h, dtype=np.float32)
    t4 = pd.DatetimeIndex(ts_4h)
    t1 = pd.DatetimeIndex(ts_1h)
    if len(w4) != len(t4):
        raise ValueError(f'Length mismatch: w_4h={len(w4)} vs ts_4h={len(t4)}')
    N = w4.shape[1]
    out = np.zeros((len(t1), N), dtype=np.float32)
    if len(t4) == 0 or len(t1) == 0:
        return out

    exec_ts_4h = t4 + pd.Timedelta(hours=3)
    pos = exec_ts_4h.searchsorted(t1, side='right') - 1
    valid = pos >= 0
    if np.any(valid):
        # Also guard against stale carry across multi-day data gaps (> 4h after 4h close)
        age = t1[valid] - exec_ts_4h[pos[valid]]
        fresh = age < pd.Timedelta(hours=4)
        valid_idx = np.flatnonzero(valid)[fresh]
        src_idx = pos[valid][fresh]
        out[valid_idx] = w4[src_idx]
    return out


# ---------------------------------------------------------------------------
# 2. Mode A1: 1h Staggered Execution + 1h Fast V6 VolCeil
# ---------------------------------------------------------------------------

def _compute_causal_1h_v6_cov(
    bundle_1h: HourlyMarketBundle,
    *,
    corr_window: int = 96,
    corr_shrink: float = 0.35,
    v6_mult: float = 1.0,
) -> np.ndarray:
    """Strictly causal O(T) 96h shrunk correlation matrix scaled by max(vol_ref_1h, v6_mult * v6_1h)."""
    T, N = bundle_1h.ret1.shape
    r64 = np.where(bundle_1h.alive, np.nan_to_num(bundle_1h.ret1, nan=0.0).astype(np.float64), 0.0)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_r[1:] = np.cumsum(r64, axis=0)
    cs_rr[1:] = np.cumsum(r64[:, :, None] * r64[:, None, :], axis=0)

    idx = np.arange(T)
    s0 = np.maximum(0, idx - int(corr_window) + 1)
    cnt = (idx - s0 + 1).astype(np.float64)
    mean_r = (cs_r[idx + 1] - cs_r[s0]) / cnt[:, None]
    cov = (cs_rr[idx + 1] - cs_rr[s0]) / cnt[:, None, None] - mean_r[:, :, None] * mean_r[:, None, :]
    var = np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.002 ** 2, 1.0)
    sd = np.sqrt(var)
    corr = np.clip(cov / (sd[:, :, None] * sd[:, None, :]), -0.99, 0.99)
    ar = np.arange(N)
    corr[:, ar, ar] = 1.0
    corr_shr = (1.0 - float(corr_shrink)) * corr + float(corr_shrink) * np.eye(N, dtype=np.float64)[None, :, :]

    v_eff = np.maximum(
        np.asarray(bundle_1h.vol_ref, dtype=np.float64),
        float(v6_mult) * np.asarray(bundle_1h.v6, dtype=np.float64),
    )
    return corr_shr * v_eff[:, :, None] * v_eff[:, None, :]


def apply_1h_staggered_volceil(
    bundle_1h: HourlyMarketBundle,
    w_target_1h: np.ndarray,
    *,
    n_phases: int = 8,
    vol_ceil_ann: float = 0.085,
    max_mult: float = 2.5,
    min_mult: float = 0.35,
    v6_mult: float = 1.0,
    corr_window: int = 96,
    dvol_window: int = 168,
    dvol_ceil_ratio: float = 0.90,
    scale_reb_bars: int = 24,
    derisk_drop_frac: float = 0.20,
    mult_deadband: float = 0.08,
    deadband_rel: float = 0.020,
    ema_alpha: float = 1.0,
    rel_share_cap: float | None = 0.125,
    rel_net_cap: float | None = 0.14,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Mode A1: Strictly causal, 0.00e+00 sign-odd 1h staggered execution + 1h fast V6 VolCeil.

    - Routine volatility multiplier re-evaluation runs on a calm 24h cadence (`scale_reb_bars=24`)
      with deadband (`mult_deadband=0.08`) to avoid hourly scaling churn, while genuine 1h volatility
      spikes (`m_raw < m_prev * (1 - derisk_drop_frac)`) cut leverage immediately with zero 4h lag.
    - `n_phases` hourly execution tranches (`ema_alpha=1.0` per tranche = exact `n_phases`-hour TWAP)
      smooth 4h step transitions into hourly slices, cutting square-root market impact and netting
      short-lived reversals without residual multi-pass churn.
    """
    w_in = np.asarray(w_target_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    ann = math.sqrt(float(BARS_PER_YEAR_1H))

    # Strictly causal 1h fast V6 + 96h shrunk correlation covariance (sign-even!)
    cov_v6 = _compute_causal_1h_v6_cov(
        bundle_1h, corr_window=corr_window, corr_shrink=0.35, v6_mult=v6_mult
    )
    w_alive = np.where(alive, w_in, 0.0)
    vol_v6_ann = np.sqrt(np.maximum(np.einsum('ti,tij,tj->t', w_alive, cov_v6, w_alive), 1e-12)) * ann
    vol_cov168_ann = np.sqrt(
        np.maximum(np.einsum('ti,tij,tj->t', w_alive, np.asarray(bundle_1h.cov_shrunk, dtype=np.float64), w_alive), 1e-12)
    ) * ann
    vol_ex_ante = np.maximum(vol_v6_ann, vol_cov168_ann)

    # Strictly causal trailing 1h realized downside semivol of input strategy (sign-even under -w, -r, -f!)
    r_arr = np.asarray(bundle_1h.ret1, dtype=np.float64)
    f_arr = np.asarray(bundle_1h.funding, dtype=np.float64)
    rp = np.zeros(T, dtype=np.float64)
    if T > 1:
        wp_b = np.vstack([np.zeros((1, N), dtype=np.float64), w_alive[:-2]])
        dw_b = np.abs(w_alive[:-1] - wp_b)
        rp[1:] = (
            np.sum(w_alive[:-1] * r_arr[1:] - w_alive[:-1] * f_arr[1:], axis=1)
            - 0.0004 * np.sum(dw_b, axis=1)
        )
    dn2 = np.minimum(rp, 0.0) ** 2
    cs_dn = np.zeros(T + 1, dtype=np.float64)
    cs_ac = np.zeros(T + 1, dtype=np.float64)
    cs_dn[1:] = np.cumsum(dn2)
    cs_ac[1:] = np.cumsum((np.abs(rp) > 1e-12).astype(np.float64))
    idx = np.arange(T)
    d_s = np.maximum(0, idx - int(dvol_window) + 1)
    d_cnt = cs_ac[idx + 1] - cs_ac[d_s]
    dvol_ann = np.where(
        d_cnt >= 48.0,
        np.sqrt(2.0 * (cs_dn[idx + 1] - cs_dn[d_s]) / np.maximum(d_cnt, 1.0)) * ann,
        0.0,
    )

    P = max(int(n_phases), 1)
    tr = np.zeros((P, N), dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float32)

    m_prev: float | None = None
    t_anchor: int | None = None
    reb_s = max(int(scale_reb_bars), 1)
    alpha = float(ema_alpha)
    db_r = float(deadband_rel)
    vc = float(vol_ceil_ann)
    dc = float(dvol_ceil_ratio) * vc

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        if not np.any(al) or float(np.sum(np.abs(wt))) <= 1e-12:
            tr[:] = 0.0
            m_prev = None
            t_anchor = None
            continue

        if t_anchor is None:
            t_anchor = t

        sig_v6 = max(float(vol_ex_ante[t]), 1e-4)
        m_v6 = min(float(max_mult), vc / sig_v6)
        dv_t = float(dvol_ann[t])
        if dv_t > 1e-5:
            m_dv = min(1.0, dc / max(m_v6 * dv_t, 1e-4))
            m_raw = float(np.clip(m_v6 * m_dv, float(min_mult), float(max_mult)))
        else:
            m_raw = float(np.clip(m_v6, float(min_mult), float(max_mult)))

        is_scale_reb = ((t - t_anchor) % reb_s) == 0
        emergency_cut = False
        if m_prev is None:
            m_cur = m_raw
        elif m_raw < m_prev * (1.0 - float(derisk_drop_frac)):
            # Immediate zero-lag de-risking on severe 1h volatility spike (> derisk_drop_frac jump)!
            m_cur = m_raw
            emergency_cut = True
        elif is_scale_reb:
            derisk = m_raw < m_prev
            rel_chg = abs(m_raw - m_prev) / max(m_prev, 1e-6)
            if rel_chg < float(mult_deadband) and not derisk:
                m_cur = m_prev
            elif derisk:
                m_cur = 0.80 * m_raw + 0.20 * m_prev
            else:
                m_cur = 0.35 * m_raw + 0.65 * m_prev
        else:
            m_cur = m_prev

        if emergency_cut and m_prev is not None and m_prev > 1e-6:
            # Propagate emergency vol cut across all staggered tranches simultaneously (sign-even ratio!)
            ratio = m_cur / m_prev
            tr = tr * ratio

        m_prev = m_cur
        w_pre_t = _project_c0_np(
            wt * m_cur,
            al,
            max_coin=max_coin,
            max_net=max_net,
            max_gross=max_gross,
            rel_share_cap=rel_share_cap,
            rel_net_cap=rel_net_cap,
        )

        # Rebalance only active hourly phase `p_reb` -> exact P-hour TWAP of target transitions
        p_reb = (t - t_anchor) % P
        tr_new = tr * al[None, :]
        w_cur_p = tr_new[p_reb]
        if db_r > 0.0 and not emergency_cut:
            g_ref = max(float(np.sum(np.abs(w_pre_t))), float(np.sum(np.abs(w_cur_p))))
            db = db_r * g_ref
            wc = np.where(np.abs(w_pre_t - w_cur_p) < db, w_cur_p, w_pre_t)
        else:
            wc = w_pre_t

        a_use = 1.0 if emergency_cut else alpha
        tr_new[p_reb] = _project_c0_np(
            a_use * wc + (1.0 - a_use) * w_cur_p,
            al,
            max_coin=max_coin,
            max_net=max_net,
            max_gross=max_gross,
            rel_share_cap=None,
            rel_net_cap=rel_net_cap,
        )
        if emergency_cut:
            tr_new = _project_c0_batch_np(
                tr_new, al,
                max_coin=max_coin, max_net=max_net, max_gross=max_gross,
                rel_share_cap=None, rel_net_cap=rel_net_cap,
            )
        tr = tr_new
        w_avg = np.mean(tr, axis=0)
        w_out = _project_c0_np(
            w_avg, al,
            max_coin=max_coin, max_net=max_net, max_gross=max_gross,
            rel_share_cap=None, rel_net_cap=rel_net_cap,
        )
        out[t] = w_out.astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# 3. Mode A2: 1h Fast Intraday Emergency SqueezeBrake (with strict zero-centering)
# ---------------------------------------------------------------------------

def apply_1h_fast_squeeze_brake(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
    *,
    brake_strength: float = 0.45,
    ema_cover: float = 0.75,
    ema_recover: float = 0.15,
    rel_net_cap: float | None = 0.14,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Mode A2: Strictly causal, 0.00e+00 sign-odd 1h intraday emergency SqueezeBrake.

    Triggered strictly by bar-t causal 1h signals:
      - Adverse 6h / 24h 1h-resolution momentum (`p_mom6h`, `p_mom24h`) [sign-odd]
      - 1h vol ratio (`v6_1h / vol_ref_1h`)                             [sign-even]
      - 1h extreme adverse premium spikes (`c_basis_prem1h`, `c_basis_prem6h`) [sign-odd]
    Applies strict post-brake zero-centering across alive coins + hard C0 projection.
    """
    w_in = np.asarray(w_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    odd_idx = {name: i for i, name in enumerate(bundle_1h.odd_names)}

    mom6 = np.asarray(bundle_1h.X_odd[:, :, odd_idx['p_mom6h']], dtype=np.float64)
    mom24 = np.asarray(bundle_1h.X_odd[:, :, odd_idx['p_mom24h']], dtype=np.float64)
    prem1h = np.asarray(bundle_1h.X_odd[:, :, odd_idx['c_basis_prem1h']], dtype=np.float64)
    prem6h = np.asarray(bundle_1h.X_odd[:, :, odd_idx['c_basis_prem6h']], dtype=np.float64)
    v_ratio = np.asarray(bundle_1h.v6, dtype=np.float64) / np.maximum(np.asarray(bundle_1h.vol_ref, dtype=np.float64), 1e-4)

    out = np.zeros((T, N), dtype=np.float32)
    damp_cur = np.ones(N, dtype=np.float64)
    hrs_arr = bundle_1h.timestamps.hour.to_numpy(np.int64)
    b_str = float(brake_strength)
    a_cov = float(ema_cover)
    a_rec = float(ema_recover)

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        n_a = int(np.sum(al))
        if n_a == 0 or float(np.sum(np.abs(wt))) <= 1e-12:
            damp_cur[:] = 1.0
            continue

        # Strictly sign-even squeeze conflict trigger (all products of odd*odd or even)
        sgn = np.sign(wt)
        opp6 = np.maximum(0.0, -sgn * mom6[t])
        opp24 = np.maximum(0.0, -sgn * mom24[t])
        opp_prem = np.maximum(np.maximum(0.0, -sgn * prem1h[t]), np.maximum(0.0, -sgn * prem6h[t]))

        # Auditor 1 Round-5 fix: true tail-squeeze thresholds (<5% bars) + 0.08 worsening hysteresis to eliminate 1h churn!
        v6_s = np.clip((v_ratio[t] - 1.65) / 0.85, 0.0, 1.0)
        prem_s = np.clip((opp_prem - 0.55) / 0.45, 0.0, 1.0)
        stress_gate = np.clip(0.55 * v6_s + 0.65 * prem_s, 0.0, 1.2)

        trig24 = np.clip((opp24 * stress_gate - 0.42) / 0.38, 0.0, 1.0)
        trig6 = np.clip((opp6 - 0.65) / 0.35, 0.0, 1.0) * np.clip(0.60 * v6_s + 0.60 * prem_s, 0.0, 1.0)
        trig = np.where(al, np.maximum(trig24, trig6), 0.0)

        damp_tgt = 1.0 - b_str * trig
        # Asymmetric fast 1h cover ONLY on meaningful tail-squeeze worsening (-0.08 hysteresis);
        # recover ONLY on 4h boundaries (`hour % 4 == 3`) so calm hours never churn all 16 coins!
        is_recover_bar = (int(hrs_arr[t]) % 4) == 3
        worsening = damp_tgt < (damp_cur - 0.08)
        next_cov = a_cov * damp_tgt + (1.0 - a_cov) * damp_cur
        if is_recover_bar:
            next_rec = a_rec * damp_tgt + (1.0 - a_rec) * damp_cur
            # Only step recovery when move is meaningful (>= 0.04) or snaps cleanly back to 1.0
            next_rec = np.where((trig <= 1e-8) & (next_rec > 0.94), 1.0, next_rec)
            damp_cur = np.where(al, np.where(worsening, next_cov, next_rec), 1.0)
        else:
            damp_cur = np.where(al, np.where(worsening, next_cov, damp_cur), 1.0)

        w_braked = wt * damp_cur
        # Strict post-brake zero-centering across alive coins whenever brake is engaged (sign-odd!)
        if np.any(damp_cur < 0.999999):
            w_braked = np.where(al, w_braked - float(np.sum(w_braked)) / float(n_a), 0.0)
        else:
            # Also strictly enforce rel_net_cap / C0 cleanly
            w_braked = np.where(al, w_braked, 0.0)

        w_proj = _project_c0_np(
            w_braked,
            al,
            max_coin=max_coin,
            max_net=max_net,
            max_gross=max_gross,
            rel_share_cap=None,
            rel_net_cap=rel_net_cap,
        )
        out[t] = w_proj.astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# 4. Mode A3: Full 1h Hybrid (Staggered VolCeil + Fast SqueezeBrake + Pre-Funding Guard)
# ---------------------------------------------------------------------------

def apply_1h_pre_funding_crowding_guard(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
    *,
    guard_strength: float = 0.45,
    fund_thresh: float = 0.80,
    prem_thresh: float = 0.35,
    ema_cover: float = 0.80,
    ema_recover: float = 0.12,
    rel_net_cap: float | None = 0.14,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-odd 1h pre-funding-settlement extreme-crowding guard.

    At the decision hour immediately preceding an 8h funding settlement (`e_near_funding_1h > 0.5`),
    trims positions that are about to PAY an extreme funding bill (`sgn(w) * c_fund_last > fund_thresh`
    confirmed by adverse 1h basis premium `sgn(w) * c_basis_prem1h > prem_thresh`), with slow recovery
    so fee drag from round-trips is avoided.
    """
    w_in = np.asarray(w_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    odd_idx = {name: i for i, name in enumerate(bundle_1h.odd_names)}
    even_idx = {name: i for i, name in enumerate(bundle_1h.even_names)}

    c_fund_last = np.asarray(bundle_1h.X_odd[:, :, odd_idx['c_fund_last']], dtype=np.float64)
    c_prem1h = np.asarray(bundle_1h.X_odd[:, :, odd_idx['c_basis_prem1h']], dtype=np.float64)
    # Auditor 1 P1 fix: trigger 1 full hour before settlement (hrs%8==6, closing at 07/15/23 UTC) to avoid 0ms snapshot race
    hrs_arr = bundle_1h.timestamps.hour.to_numpy(np.int64)
    near_f = ((hrs_arr % 8) == 6).astype(np.float64)[:, None] * np.ones((1, N), dtype=np.float64)

    out = np.zeros((T, N), dtype=np.float32)
    damp_cur = np.ones(N, dtype=np.float64)
    g_str = float(guard_strength)
    f_th = float(fund_thresh)
    p_th = float(prem_thresh)
    a_cov = float(ema_cover)
    a_rec = float(ema_recover)

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        n_a = int(np.sum(al))
        if n_a == 0 or float(np.sum(np.abs(wt))) <= 1e-12:
            damp_cur[:] = 1.0
            continue

        # Strictly sign-even adverse crowding indicator: paying extreme funding AND adverse premium
        sgn = np.sign(wt)
        pay_fund = np.maximum(0.0, sgn * c_fund_last[t])
        adv_prem = np.maximum(0.0, sgn * c_prem1h[t])

        f_exc = np.clip((pay_fund - f_th) / max(1.0 - f_th, 1e-4), 0.0, 1.0)
        p_exc = np.clip((adv_prem - p_th) / max(1.0 - p_th, 1e-4), 0.0, 1.0)
        trig = np.where(al, near_f[t] * f_exc * p_exc, 0.0)

        damp_tgt = 1.0 - g_str * trig
        # Fast trim right before settlement when extreme crowding fires; recover only on 4h boundaries
        is_recover_bar = (int(hrs_arr[t]) % 4) == 3
        worsening = damp_tgt < damp_cur
        next_cov = a_cov * damp_tgt + (1.0 - a_cov) * damp_cur
        if is_recover_bar:
            next_rec = a_rec * damp_tgt + (1.0 - a_rec) * damp_cur
            next_rec = np.where((trig <= 1e-8) & (next_rec > 0.94), 1.0, next_rec)
            damp_cur = np.where(al, np.where(worsening, next_cov, next_rec), 1.0)
        else:
            damp_cur = np.where(al, np.where(worsening, next_cov, damp_cur), 1.0)

        w_g = wt * damp_cur
        if np.any(damp_cur < 0.999999):
            w_g = np.where(al, w_g - float(np.sum(w_g)) / float(n_a), 0.0)

        out[t] = _project_c0_np(
            w_g,
            al,
            max_coin=max_coin,
            max_net=max_net,
            max_gross=max_gross,
            rel_share_cap=None,
            rel_net_cap=rel_net_cap,
        ).astype(np.float32)

    return out


def apply_1h_full_hybrid(
    bundle_1h: HourlyMarketBundle,
    w_target_1h: np.ndarray,
    *,
    n_phases: int = 8,
    vol_ceil_ann: float = 0.085,
    max_mult: float = 2.5,
    v6_mult: float = 1.0,
    brake_strength: float = 0.45,
    ema_cover: float = 0.75,
    fund_guard_strength: float = 0.45,
    rel_share_cap: float | None = 0.125,
    rel_net_cap: float | None = 0.14,
    max_coin: float = 0.18,
    max_net: float = 0.50,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Mode A3: Complete 1h hybrid stack (Staggered V6+VolCeil -> Fast SqueezeBrake -> Pre-Funding Guard)."""
    w_a1 = apply_1h_staggered_volceil(
        bundle_1h,
        w_target_1h,
        n_phases=n_phases,
        vol_ceil_ann=vol_ceil_ann,
        max_mult=max_mult,
        v6_mult=v6_mult,
        rel_share_cap=rel_share_cap,
        rel_net_cap=rel_net_cap,
        max_coin=max_coin,
        max_net=max_net,
        max_gross=max_gross,
    )
    w_a2 = apply_1h_fast_squeeze_brake(
        bundle_1h,
        w_a1,
        brake_strength=brake_strength,
        ema_cover=ema_cover,
        rel_net_cap=rel_net_cap,
        max_coin=max_coin,
        max_net=max_net,
        max_gross=max_gross,
    )
    w_a3 = apply_1h_pre_funding_crowding_guard(
        bundle_1h,
        w_a2,
        guard_strength=fund_guard_strength,
        rel_net_cap=rel_net_cap,
        max_coin=max_coin,
        max_net=max_net,
        max_gross=max_gross,
    )
    return w_a3


# ---------------------------------------------------------------------------
# 5. Loading Frozen 4h Champions & Live Evaluation Runner
# ---------------------------------------------------------------------------

def load_weights_4h_from_npz(path: Path) -> np.ndarray:
    """Load canonical [T_4h, 16] 4h OOS weights from any RL Crypto Next checkpoint npz."""
    with np.load(path, allow_pickle=False) as z:
        for key in ('weights_4h', 'val_gated_weights'):
            if key in z:
                return np.asarray(z[key], dtype=np.float32)
        if 'seed_weights' in z:
            return np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0).astype(np.float32)
        raise KeyError(f'No recognized 4h weight array in {path}; keys={list(z.keys())}')


def _load_frozen_gen_weights_map(ckpt_dir: Path, prefer_val_gated: bool = False) -> dict[str, np.ndarray]:
    """Load per-family OOS weight matrices from a frozen generation checkpoint directory."""
    out: dict[str, np.ndarray] = {}
    if not ckpt_dir.is_dir():
        return out
    for p in sorted(ckpt_dir.glob('*_Fam*_oos.npz')):
        name = p.name.replace('_oos.npz', '')
        with np.load(p, allow_pickle=False) as z:
            if prefer_val_gated and 'val_gated_weights' in z:
                out[name] = np.asarray(z['val_gated_weights'], dtype=np.float32)
            elif 'seed_weights' in z:
                out[name] = np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0).astype(np.float32)
            elif 'weights_4h' in z:
                out[name] = np.asarray(z['weights_4h'], dtype=np.float32)
    return out


def build_v7_to_v14_hier2l_tiers(bundle_4h: CryptoMarketBundle, ckpt_root: Path = NEXT_CKPT_ROOT) -> dict[str, np.ndarray]:
    """Construct frozen V7-V14 Hier2L Unscaled, Balanced (8.5%), and Growth (12.0%) 4h weights."""
    v7 = _load_frozen_gen_weights_map(ckpt_root / 'v7')
    v9 = _load_frozen_gen_weights_map(ckpt_root / 'v9')
    v11 = _load_frozen_gen_weights_map(ckpt_root / 'v11')
    v12 = _load_frozen_gen_weights_map(ckpt_root / 'v12')
    v13 = _load_frozen_gen_weights_map(ckpt_root / 'v13')
    v14 = _load_frozen_gen_weights_map(ckpt_root / 'v14', prefer_val_gated=True)

    legacy_c1 = {
        k: v for k, v in {**v7, **v9, **v11, **v12}.items()
        if ('DualAttn' not in k and 'RMS' not in k and 'MultiRes' not in k and 'NoCarry' not in k)
    }
    physics_c2_prom = {
        k: v for k, v in {**v13, **v14}.items()
        if ('TopCrowd_48h' not in k)
    }
    if not legacy_c1 or not physics_c2_prom:
        return {}

    w_un = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle_4h, legacy_c1, physics_c2_prom)
    w_bal = apply_causal_prestagger_v6_volceil_v2(bundle_4h, w_un, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    w_gro = apply_causal_prestagger_v6_volceil_v2(bundle_4h, w_un, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5)
    return {
        'V7toV14_Hier2L_PreStagV6_Balanced_8p5': w_bal,
        'V7toV14_Hier2L_PreStagV6_Growth_12p0': w_gro,
    }


def _compact_1h_summary(m: dict) -> dict:
    c0, c1, c2, sb = m['cost0'], m['cost1'], m['cost2'], m['stress_and_breadth']
    return {
        'sr_0x': c0['sharpe_1h'],
        'sr_1x': c1['sharpe_1h'],
        'sr_2x': c2['sharpe_1h'],
        'sr_3x': sb['sharpe_1h_3x'],
        'break_even_x': sb['break_even_x'],
        'ex_btc_asr_1d': c1['ex_btc_alpha_sharpe_1d'],
        'calmar': c1['calmar'],
        'mdd_pct': c1['mdd_pct'],
        'ann_ret_pct': c1['ann_ret_pct'],
        'tot_ret_pct': c1['tot_ret_pct'],
        'ann_vol_pct': c1['ann_vol_pct'],
        'ann_to_x': c1['ann_turnover_x'],
        'funding_pnl_pct': c1['funding_pnl_pct'],
        'bear_sr_1x': m['bear_sr_1x'],
        'ex_trx_1x_sr': sb['ex_trx_1x_sr'],
        'ex_trx_2x_sr': sb['ex_trx_2x_sr'],
        'xrp_net_pnl_pct': sb['xrp_net_pnl_pct'],
        'pos_coins': sb['pos_coins'],
        'max_coin_abs': m['risk_and_bias_audit']['max_coin_abs'],
        'max_gross': m['risk_and_bias_audit']['max_gross'],
        'max_abs_net': m['risk_and_bias_audit']['max_abs_net'],
        'jul_aug_2026_sr': m['subperiods_6'].get('26JulAug', {}).get('sharpe_1h_1x'),
    }


def evaluate_champion_mode_a(
    name: str,
    w_4h: np.ndarray,
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    *,
    vol_ceil_ann: float = 0.085,
    max_mult: float = 2.5,
    n_phases: int = 8,
    is_pre_scaled: bool = False,
    save_dir: Path | None = HOURLY_CKPT_DIR,
) -> dict:
    """Evaluate 4h reference, 1h step-held baseline, and Mode A overlays (guarding pre-scaled tiers against double-scaling)."""
    m_4h_ref = eval_crypto_weight_matrix(bundle_4h, w_4h)
    w_step_1h = upsample_4h_weights_causal(w_4h, bundle_4h.timestamps, bundle_1h.timestamps)
    m_step_1h = eval_crypto_1h_weight_matrix(bundle_1h, w_step_1h)

    w_a2 = apply_1h_fast_squeeze_brake(
        bundle_1h, w_step_1h,
        brake_strength=0.45, ema_cover=0.75, rel_net_cap=0.14,
    )
    m_a2 = eval_crypto_1h_weight_matrix(bundle_1h, w_a2)

    if is_pre_scaled:
        # Auditor 1 P1 fix: NEVER double-scale already vol-scaled PreStagV6/Stag12 tiers; audit exact 1h step-held + brake only.
        summary_1h = {
            'step_held_1h': _compact_1h_summary(m_step_1h),
            'mode_a2_fast_squeezebrake': _compact_1h_summary(m_a2),
        }
        metrics_1h = {
            'step_held_1h': m_step_1h,
            'mode_a2_fast_squeezebrake': m_a2,
        }
        if save_dir is not None:
            out_dir = Path(save_dir) / 'mode_a_weights'
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / f'{name}_mode_a_1h_oos.npz',
                w_step_1h=w_step_1h,
                w_a2_fast_squeezebrake=w_a2,
                data_sha256_1h=np.array(bundle_1h.data_sha256),
                data_sha256_4h=np.array(bundle_4h.data_sha256),
            )
    else:
        w_a1 = apply_1h_staggered_volceil(
            bundle_1h, w_step_1h,
            n_phases=n_phases, vol_ceil_ann=vol_ceil_ann, max_mult=max_mult, v6_mult=1.0, rel_net_cap=0.14,
        )
        m_a1 = eval_crypto_1h_weight_matrix(bundle_1h, w_a1)

        w_a3 = apply_1h_full_hybrid(
            bundle_1h, w_step_1h,
            n_phases=n_phases, vol_ceil_ann=vol_ceil_ann, max_mult=max_mult, v6_mult=1.0,
            brake_strength=0.45, ema_cover=0.75, fund_guard_strength=0.45, rel_net_cap=0.14,
        )
        m_a3 = eval_crypto_1h_weight_matrix(bundle_1h, w_a3)
        summary_1h = {
            'step_held_1h': _compact_1h_summary(m_step_1h),
            'mode_a1_staggered_volceil': _compact_1h_summary(m_a1),
            'mode_a2_fast_squeezebrake': _compact_1h_summary(m_a2),
            'mode_a3_full_hybrid': _compact_1h_summary(m_a3),
        }
        metrics_1h = {
            'step_held_1h': m_step_1h,
            'mode_a1_staggered_volceil': m_a1,
            'mode_a2_fast_squeezebrake': m_a2,
            'mode_a3_full_hybrid': m_a3,
        }
        if save_dir is not None:
            out_dir = Path(save_dir) / 'mode_a_weights'
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / f'{name}_mode_a_1h_oos.npz',
                w_step_1h=w_step_1h,
                w_a1_staggered_volceil=w_a1,
                w_a2_fast_squeezebrake=w_a2,
                w_a3_full_hybrid=w_a3,
                data_sha256_1h=np.array(bundle_1h.data_sha256),
                data_sha256_4h=np.array(bundle_4h.data_sha256),
            )

    return {
        'config': {
            'vol_ceil_ann': float(vol_ceil_ann),
            'max_mult': float(max_mult),
            'n_phases': int(n_phases),
            'is_pre_scaled': bool(is_pre_scaled),
            'double_scaling_guard': bool(is_pre_scaled),
        },
        'ref_4h': {
            'sr_1x': m_4h_ref['cost1']['sharpe_4h'],
            'sr_2x': m_4h_ref['cost2']['sharpe_4h'],
            'calmar': m_4h_ref['cost1']['calmar'],
            'mdd_pct': m_4h_ref['cost1']['mdd_pct'],
            'ann_ret_pct': m_4h_ref['cost1']['ann_ret_pct'],
            'tot_ret_pct': m_4h_ref['cost1']['tot_ret_pct'],
            'ann_to_x': m_4h_ref['cost1']['ann_turnover_x'],
            'funding_pnl_pct': m_4h_ref['cost1']['funding_pnl_pct'],
            'bear_sr_1x': m_4h_ref['bear_sr_1x'],
        },
        'alignment_check_4h_vs_1h_step': {
            'tot_ret_diff_pct': round(abs(m_4h_ref['cost1']['tot_ret_pct'] - m_step_1h['cost1']['tot_ret_pct']), 3),
            'ann_ret_diff_pct': round(abs(m_4h_ref['cost1']['ann_ret_pct'] - m_step_1h['cost1']['ann_ret_pct']), 3),
            'funding_diff_pct': round(abs(m_4h_ref['cost1']['funding_pnl_pct'] - m_step_1h['cost1']['funding_pnl_pct']), 3),
            'turnover_diff_x': round(abs(m_4h_ref['cost1']['ann_turnover_x'] - m_step_1h['cost1']['ann_turnover_x']), 3),
            'sr_1d_diff': round(abs(m_4h_ref['cost1']['sharpe_1d'] - m_step_1h['cost1']['sharpe_1d']), 4),
        },
        'summary_1h': summary_1h,
        'metrics_1h': metrics_1h,
    }


def run_mode_a_evaluation(
    *,
    weights_npz: list[Path] | None = None,
    bundle_1h_path: Path = DEFAULT_1H_BUNDLE_PATH,
    bundle_4h_path: Path = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz',
    out_json: Path = MODE_A_RESULTS_PATH,
    vol_ceil_ann: float | None = None,
    max_mult: float = 2.5,
    n_phases: int = 8,
) -> dict:
    """Run live Mode A 1h hybrid evaluation on frozen 4h champions (or user-supplied --weights-npz)."""
    bundle_4h = load_crypto_bundle(cache_path=bundle_4h_path)
    bundle_1h = load_hourly_bundle(cache_path=bundle_1h_path, rebuild=False)
    if bundle_4h.symbols != bundle_1h.symbols:
        raise AssertionError(f'Symbol order mismatch: 4h={bundle_4h.symbols} vs 1h={bundle_1h.symbols}')

    targets: list[tuple[str, np.ndarray, float, float, bool]] = []
    if weights_npz:
        for p in weights_npz:
            p = Path(p)
            name = p.stem.replace('_oos', '')
            w4 = load_weights_4h_from_npz(p)
            is_ps = any(tok in name for tok in ('PreStagV6', 'Stag12', 'VolCeil'))
            vc = float(vol_ceil_ann) if vol_ceil_ann is not None else (0.120 if 'Growth' in name or '12p0' in name or '12p2' in name else 0.085)
            mm = 3.5 if vc >= 0.11 else float(max_mult)
            targets.append((name, w4, vc, mm, is_ps))
    else:
        for rel_p, vc, mm, is_ps in [
            ('v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 0.085, 2.5, False),
            ('v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz', 0.085, 2.5, False),
            ('v16/V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz', 0.085, 2.5, False),
            ('v16/V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 0.085, 2.5, True),
            ('v16/V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz', 0.120, 3.5, True),
            ('v16/V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_oos.npz', 0.122, 3.5, True),
        ]:
            fp = NEXT_CKPT_ROOT / rel_p
            if fp.is_file():
                targets.append((fp.stem.replace('_oos', ''), load_weights_4h_from_npz(fp), vc, mm, is_ps))
        if not targets:
            apex14_p = NEXT_CKPT_ROOT / 'v14' / 'V7toV14_2LevelApex_192S_InvCorrDD_NoDoubleBrake_oos.npz'
            if apex14_p.is_file():
                targets.append(('V7toV14_2LevelApex_192S_InvCorrDD_NoDoubleBrake', load_weights_4h_from_npz(apex14_p), 0.085, 2.5, False))

    results: dict[str, dict] = {}
    for name, w4, vc, mm, is_ps in targets:
        vc_use = float(vol_ceil_ann) if vol_ceil_ann is not None else vc
        results[name] = evaluate_champion_mode_a(
            name, w4, bundle_4h, bundle_1h,
            vol_ceil_ann=vc_use, max_mult=mm, n_phases=n_phases, is_pre_scaled=is_ps,
        )

    report = {
        'mode': 'mode_a_4h_signal_1h_execution_risk_hybrid',
        'bundle_1h_sha256': bundle_1h.data_sha256,
        'bundle_4h_sha256': bundle_4h.data_sha256,
        'symbols': bundle_1h.symbols,
        'bars_1h_total': int(len(bundle_1h.timestamps)),
        'bars_4h_total': int(len(bundle_4h.timestamps)),
        'oos_window': {'start': '2024-01-01', 'end_exclusive': '2026-09-01'},
        'fee_rate': 0.0004,
        'impact_coef_1h': 0.05,
        'champions': results,
    }
    out_path = Path(out_json)
    atomic_json_write(out_path, report)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    out_path.with_suffix('.json.sha256').write_text(f'{digest}  {out_path.name}\n', encoding='utf-8')
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Evaluate Mode A (4h-Signal + 1h Hybrid Execution/Risk)')
    parser.add_argument('--weights-npz', type=Path, nargs='*', default=None, help='Optional 4h champion *_oos.npz file(s)')
    parser.add_argument('--bundle-1h', type=Path, default=DEFAULT_1H_BUNDLE_PATH)
    parser.add_argument('--out-json', type=Path, default=MODE_A_RESULTS_PATH)
    parser.add_argument('--vol-ceil-ann', type=float, default=None)
    parser.add_argument('--max-mult', type=float, default=2.5)
    parser.add_argument('--n-phases', type=int, default=8)
    args = parser.parse_args(argv)

    rep = run_mode_a_evaluation(
        weights_npz=args.weights_npz,
        bundle_1h_path=args.bundle_1h,
        out_json=args.out_json,
        vol_ceil_ann=args.vol_ceil_ann,
        max_mult=args.max_mult,
        n_phases=args.n_phases,
    )
    print(f'=== Mode A 1h Hybrid Evaluation ({args.out_json}) ===')
    for cname, entry in rep['champions'].items():
        r4 = entry['ref_4h']
        al = entry['alignment_check_4h_vs_1h_step']
        print(f'\n[{cname}] 4h ref: 1x={r4["sr_1x"]:+.2f} 2x={r4["sr_2x"]:+.2f} Calmar={r4["calmar"]:.2f} MDD={r4["mdd_pct"]:+.2f}% Ann={r4["ann_ret_pct"]:+.2f}% TO={r4["ann_to_x"]:.1f}x')
        print(f'  4h-vs-1h align diffs: tot_ret={al["tot_ret_diff_pct"]:.3f}% fund={al["funding_diff_pct"]:.3f}% TO={al["turnover_diff_x"]:.3f}x sr1d={al["sr_1d_diff"]:.4f}')
        for tag, s in entry['summary_1h'].items():
            print(
                f'  {tag:28s} | 1x={s["sr_1x"]:+.2f} 2x={s["sr_2x"]:+.2f} 3x={s["sr_3x"]:+.2f} BE={s["break_even_x"]:.2f}x '
                f'| Calmar={s["calmar"]:.2f} MDD={s["mdd_pct"]:+.2f}% Ann={s["ann_ret_pct"]:+.2f}% TO={s["ann_to_x"]:.1f}x '
                f'| Bear={s["bear_sr_1x"]:+.2f} ExTRX1x={s["ex_trx_1x_sr"]:+.2f} XRP={s["xrp_net_pnl_pct"]:+.1f}% Pos={s["pos_coins"]}/16'
            )
    return rep


if __name__ == '__main__':
    main()
