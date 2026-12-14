"""Strictly causal evaluation, orthogonality, and parity harness for Opt-03 V17 Physics Lab.

Operates exclusively on frozen <= 2026-09-01 bundles (`u16`, `u60`) and frozen V16 checkpoints.
Zero lookahead, zero sign-peeking on OOS: all sign locking and feature selection happen strictly
on train (<= 2023-12-31), followed by untouched walk-forward evaluation on 2024-01-01..2026-08-31.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import compute_derived_physics_v15_panels

TRAIN_START = '2021-03-01'
TRAIN_END = '2024-01-01'
OOS_START = '2024-01-01'
OOS_END = '2026-09-01'

V16_FAM_CKPTS: dict[str, str] = {
    'V16_Fam1': 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz',
    'V16_Fam2': 'V16_Fam2_GrandApex_u16_BasisOnly_24h_oos.npz',
    'V16_Fam3': 'V16_Fam3_GrandApex_u16_PriceBasis_Slow36h_oos.npz',
    'V16_Fam4': 'V16_Fam4_GrandApex_S36_BetaNeut_LowTO_24h_oos.npz',
}


def load_bundles_and_v16() -> tuple[CryptoMarketBundle, CryptoMarketBundle, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load frozen <= 2026-09-01 u60/u16 bundles plus V16 OOS weight matrices and 1x net 4h returns."""
    b60, b16, _ = load_transfer_bundles_60_to_16(cache_dir=BUNDLE_CACHE_DIR, end_exclusive=OOS_END)
    v16_weights: dict[str, np.ndarray] = {}
    v16_rets_1x: dict[str, np.ndarray] = {}
    v16_dir = NEXT_CKPT_ROOT / 'v16'
    ts = b16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    prev_ix = np.maximum(oix - 1, 0)
    r_oos = np.asarray(b16.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(b16.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(b16.vol_ref[prev_ix], dtype=np.float64)

    for short_name, fname in V16_FAM_CKPTS.items():
        p = v16_dir / fname
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            w = np.asarray(z['val_gated_weights'], dtype=np.float32)
        v16_weights[short_name] = w
        we = w[prev_ix].astype(np.float64)
        wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
        dw = np.abs(we - wp)
        nr = (
            np.sum(we * r_oos - we * f_oos, axis=1)
            - 0.0004 * np.sum(dw, axis=1)
            - 0.025 * np.sum(sig_oos * (dw ** 1.5), axis=1)
        )
        v16_rets_1x[short_name] = nr
    return b60, b16, v16_weights, v16_rets_1x


def get_v15_odd_panel(bundle: CryptoMarketBundle) -> np.ndarray:
    """Return all 52 market sign-odd channels in V15 (40 base + 12 derived V13/W4_10)."""
    d_odd, _ = compute_derived_physics_v15_panels(bundle)
    return np.concatenate([bundle.X_odd, d_odd], axis=-1).astype(np.float32)


def _rank_rows_avg_ties(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blazing-fast vectorized average-tie row ranks (matches scipy.stats.rankdata / pandas rank)."""
    T, N = arr.shape
    vp = np.where(mask, arr, np.inf)
    vn = np.where(mask, -arr, np.inf)
    op = np.argsort(vp, axis=1, kind='mergesort')
    on = np.argsort(vn, axis=1, kind='mergesort')
    rows = np.arange(T)[:, None]
    rp = np.empty((T, N), dtype=np.float64)
    rn = np.empty((T, N), dtype=np.float64)
    pos = np.broadcast_to(np.arange(N, dtype=np.float64)[None, :], (T, N))
    rp[rows, op] = pos
    rn[rows, on] = pos
    # For valid entries, rp - rn = L - G (exact average-tie rank centered around 0!)
    return np.where(mask, rp - rn, 0.0)


def _spearman_xs_series(sig: np.ndarray, fwd: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Vectorized cross-sectional Spearman rank correlation at each bar t (exact tie handling)."""
    m = alive & np.isfinite(sig) & np.isfinite(fwd)
    cnt = m.sum(axis=1)
    s_clean = np.where(m, np.asarray(sig, dtype=np.float64), 0.0)
    f_clean = np.where(m, np.asarray(fwd, dtype=np.float64), 0.0)
    rx = _rank_rows_avg_ties(s_clean, m)
    ry = _rank_rows_avg_ties(f_clean, m)
    # Center valid ranks per row (already near 0, exact centering guarantees Pearson on ranks)
    cnt_f = np.maximum(cnt.astype(np.float64), 1.0)[:, None]
    rx = np.where(m, rx - rx.sum(axis=1, keepdims=True) / cnt_f, 0.0)
    ry = np.where(m, ry - ry.sum(axis=1, keepdims=True) / cnt_f, 0.0)
    vx = np.sum(rx * rx, axis=1)
    vy = np.sum(ry * ry, axis=1)
    denom = np.sqrt(vx * vy)
    valid_row = (cnt >= 4) & (denom > 1e-12)
    out = np.full(sig.shape[0], np.nan, dtype=np.float64)
    out[valid_row] = np.sum(rx[valid_row] * ry[valid_row], axis=1) / denom[valid_row]
    return out


def compute_forward_net_returns(bundle: CryptoMarketBundle, horizon: int) -> np.ndarray:
    """Forward cumulative return minus funding over (t+1 .. t+horizon] for IC evaluation."""
    T, N = bundle.ret1.shape
    net_1 = np.where(bundle.alive, bundle.ret1.astype(np.float64) - bundle.funding.astype(np.float64), 0.0)
    cs = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(net_1, axis=0)])
    fwd = np.full((T, N), np.nan, dtype=np.float64)
    h = int(horizon)
    if T > h:
        fwd[:T - h] = cs[1 + h:T + 1] - cs[1:T - h + 1]
    return fwd


def eval_ic_window(
    bundle: CryptoMarketBundle,
    signal: np.ndarray,
    *,
    start: str,
    end: str,
    horizons: tuple[int, ...] = (6, 9, 18),
    subsample_step: int = 6,
) -> dict[str, dict[str, float]]:
    """Evaluate non-overlapping / strided cross-sectional Spearman IC & t-stat on [start, end)."""
    ts = bundle.timestamps
    idx = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    if len(idx) == 0:
        return {}
    res: dict[str, dict[str, float]] = {}
    for h in horizons:
        fwd = compute_forward_net_returns(bundle, h)
        # Non-overlapping step = max(subsample_step, h) for clean Newey-West-free t-stat,
        # and also daily (step=6) IC mean for comparability.
        step = max(int(subsample_step), 1)
        sub = idx[::step]
        sub = sub[sub + h < len(ts)]
        ics = _spearman_xs_series(signal[sub], fwd[sub], bundle.alive[sub])
        valid = ics[np.isfinite(ics)]
        n = len(valid)
        if n < 5:
            res[f'h{h}'] = {'ic': 0.0, 'ic_ir_ann': 0.0, 't_stat': 0.0, 'hit_rate': 0.0, 'n': int(n)}
            continue
        mu = float(np.mean(valid))
        sd = float(np.std(valid, ddof=1))
        # Effective independent obs accounting for horizon overlap
        overlap = max(float(h) / float(step), 1.0)
        n_eff = max(float(n) / overlap, 1.0)
        t_stat = mu / max(sd, 1e-12) * math.sqrt(n_eff)
        ir_ann = mu / max(sd, 1e-12) * math.sqrt(float(BARS_PER_YEAR) / float(h))
        res[f'h{h}'] = {
            'ic': round(mu, 5),
            'ic_ir_ann': round(ir_ann, 3),
            't_stat': round(t_stat, 3),
            'hit_rate': round(float(np.mean(valid > 0.0)), 4),
            'n': int(n),
        }
    return res


def signal_to_c0_weights(
    bundle: CryptoMarketBundle,
    signal: np.ndarray,
    *,
    start: str = OOS_START,
    end: str = OOS_END,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.28,
    target_vol_ann: float = 0.14,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    vol_floor_rel: float = 0.80,
    vol_power: float = 0.80,
    phase: int = 0,
) -> np.ndarray:
    """Strictly causal, exact C0-compliant, sign-odd standalone rank portfolio constructor."""
    T, N = signal.shape
    ts = bundle.timestamps
    s_idx = int(ts.searchsorted(pd.Timestamp(start), side='left'))
    e_idx = int(ts.searchsorted(pd.Timestamp(end), side='left'))

    weights = np.zeros((T, N), dtype=np.float32)
    alive = np.asarray(bundle.alive, dtype=bool)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 0.005)
    cov = np.asarray(bundle.cov_shrunk, dtype=np.float64)
    sig = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    w_prev = np.zeros(N, dtype=np.float64)
    has_init = False
    reb = max(int(rebalance_bars), 1)
    ph = int(phase) % reb
    alpha = float(ema_alpha)

    def _project_c0(w: np.ndarray, al: np.ndarray) -> np.ndarray:
        af = al.astype(np.float64)
        na = float(af.sum())
        if na < 2.0:
            return np.zeros_like(w)
        w = w * af
        for _ in range(6):
            w = (w - float(w.sum()) / na) * af
            w = np.clip(w, -max_coin, max_coin) * af
        net = float(w.sum())
        if abs(net) > max_net:
            excess = net - np.clip(net, -max_net, max_net)
            w = (w - excess / na) * af
            w = np.clip(w, -max_coin, max_coin) * af
        gross = float(np.abs(w).sum())
        if gross > max_gross:
            w = w * (max_gross / gross)
        return w

    for t in range(s_idx, e_idx):
        al = alive[t]
        na = int(al.sum())
        if na < 2:
            w_prev = np.zeros(N, dtype=np.float64)
            weights[t] = 0.0
            continue
        if (t - s_idx) % reb == ph or not has_init:
            s_t = sig[t] * al
            if float(np.abs(s_t).sum()) < 1e-12:
                w_target = np.zeros(N, dtype=np.float64)
            else:
                s_c = (s_t - float(s_t.sum()) / float(na)) * al
                # Squeeze-aware inverse vol weighting (strictly sign-even!)
                v_sq = np.maximum(v_ref[t], 0.85 * v6[t])
                med_v = float(np.median(v_ref[t, al]))
                v_eff = np.maximum(v_sq, vol_floor_rel * med_v)
                w_raw = np.where(al, s_c / (v_eff ** vol_power), 0.0)
                w_raw = (w_raw - float(w_raw.sum()) / float(na)) * al
                var_p = float(w_raw @ cov[t] @ w_raw)
                vol_ann = math.sqrt(max(var_p, 1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                if vol_ann > 1e-4:
                    w_target = w_raw * (target_vol_ann / vol_ann)
                else:
                    w_target = np.zeros(N, dtype=np.float64)
            if not has_init:
                w_cur = w_target
                has_init = True
            else:
                w_cur = alpha * w_target + (1.0 - alpha) * w_prev
            w_cur = _project_c0(w_cur, al)
        else:
            w_cur = _project_c0(w_prev, al)
        w_prev = w_cur
        weights[t] = w_cur.astype(np.float32)
    return weights


def portfolio_1x_oos_returns(bundle: CryptoMarketBundle, weights_4h: np.ndarray, start: str = OOS_START, end: str = OOS_END) -> np.ndarray:
    """Compute exact 1x net 4h return series matching eval_crypto_weight_matrix."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    return (
        np.sum(we * r_oos - we * f_oos, axis=1)
        - 0.0004 * np.sum(dw, axis=1)
        - 0.025 * np.sum(sig_oos * (dw ** 1.5), axis=1)
    )


def eval_window_sharpe_fast(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str,
    end: str,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> dict[str, float]:
    """Exact 0x/1x/2x 4h Sharpe & MDD accounting on an arbitrary window (e.g., pre-2024 train)."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_ix = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_ix], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_w = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_w = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_w = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    gross = np.sum(we * r_w - we * f_w, axis=1)
    cost1 = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef) * np.sum(sig_w * (dw ** 1.5), axis=1)

    def _sr(a: np.ndarray) -> float:
        sd = float(np.std(a, ddof=1)) if len(a) > 2 else 0.0
        return round(float(np.mean(a) / sd * math.sqrt(float(BARS_PER_YEAR))), 4) if sd > 1e-12 else 0.0

    nr1 = gross - cost1
    eq = np.cumprod(np.maximum(1.0 + nr1, 1e-6))
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0) * 100.0)
    return {
        'sr_0x': _sr(gross),
        'sr_1x': _sr(nr1),
        'sr_2x': _sr(gross - 2.0 * cost1),
        'mdd_pct': round(mdd, 2),
    }


def eval_feature_full(
    b16: CryptoMarketBundle,
    b60: CryptoMarketBundle,
    sig16: np.ndarray,
    sig60: np.ndarray,
    v16_rets_1x: dict[str, np.ndarray],
    v15_odd16: np.ndarray,
    *,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.28,
) -> dict:
    """Comprehensive Train + OOS IC, standalone C0 portfolio (u16 & u60), V16 correlation, and blend check."""
    # 1. Train & OOS ICs
    ic16_tr = eval_ic_window(b16, sig16, start=TRAIN_START, end=TRAIN_END)
    ic60_tr = eval_ic_window(b60, sig60, start=TRAIN_START, end=TRAIN_END)
    ic16_oos = eval_ic_window(b16, sig16, start=OOS_START, end=OOS_END)
    ic60_oos = eval_ic_window(b60, sig60, start=OOS_START, end=OOS_END)
    ic16_bear = eval_ic_window(b16, sig16, start='2025-09-01', end=OOS_END, horizons=(6, 18))
    ic16_ja = eval_ic_window(b16, sig16, start='2026-07-01', end=OOS_END, horizons=(6, 18))

    # 2. Standalone C0 portfolio on Train & OOS (both u16 & u60)
    w16_tr = signal_to_c0_weights(b16, sig16, start=TRAIN_START, end=TRAIN_END, rebalance_bars=rebalance_bars, ema_alpha=ema_alpha)
    w60_tr = signal_to_c0_weights(b60, sig60, start=TRAIN_START, end=TRAIN_END, rebalance_bars=rebalance_bars, ema_alpha=ema_alpha)
    w16_oos = signal_to_c0_weights(b16, sig16, start=OOS_START, end=OOS_END, rebalance_bars=rebalance_bars, ema_alpha=ema_alpha)
    w60_oos = signal_to_c0_weights(b60, sig60, start=OOS_START, end=OOS_END, rebalance_bars=rebalance_bars, ema_alpha=ema_alpha)

    m16_tr = eval_window_sharpe_fast(b16, w16_tr, start=TRAIN_START, end=TRAIN_END)
    m60_tr = eval_window_sharpe_fast(b60, w60_tr, start=TRAIN_START, end=TRAIN_END)
    m16_oos = eval_crypto_weight_matrix(b16, w16_oos, start=OOS_START, end=OOS_END)
    m60_oos = eval_crypto_weight_matrix(b60, w60_oos, start=OOS_START, end=OOS_END)

    # 3. OOS 4h return correlation with V16_Fam1..4
    r16_oos = portfolio_1x_oos_returns(b16, w16_oos, start=OOS_START, end=OOS_END)
    v16_corrs: dict[str, float] = {}
    for fn, rv in v16_rets_1x.items():
        if len(rv) == len(r16_oos) and float(np.std(r16_oos)) > 1e-12 and float(np.std(rv)) > 1e-12:
            v16_corrs[fn] = round(float(np.corrcoef(r16_oos, rv)[0, 1]), 4)
        else:
            v16_corrs[fn] = 0.0

    # 4. Max abs feature-level correlation against all 52 existing V15 odd channels on u16 OOS
    ts = b16.timestamps
    om = (ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END))
    al_m = b16.alive[om]
    s_flat = sig16[om][al_m].astype(np.float64)
    s_sd = float(np.std(s_flat))
    max_v15_corr = 0.0
    max_v15_ch = -1
    if s_sd > 1e-12:
        for ch in range(v15_odd16.shape[-1]):
            c_flat = v15_odd16[om, :, ch][al_m].astype(np.float64)
            c_sd = float(np.std(c_flat))
            if c_sd > 1e-12:
                cr = abs(float(np.corrcoef(s_flat, c_flat)[0, 1]))
                if cr > max_v15_corr:
                    max_v15_corr = cr
                    max_v15_ch = ch

    # 5. Marginal diversification value when blended 85/15 with V16_Fam1 (vol-matched on OOS 1x)
    blend_diag = {}
    if 'V16_Fam1' in v16_rets_1x and float(np.std(r16_oos)) > 1e-12:
        r_f1 = v16_rets_1x['V16_Fam1']
        scale = float(np.std(r_f1, ddof=1) / max(np.std(r16_oos, ddof=1), 1e-12))
        r_mix = 0.85 * r_f1 + 0.15 * (r16_oos * scale)
        def _sr(a):
            s = float(np.std(a, ddof=1))
            return float(np.mean(a) / s * math.sqrt(float(BARS_PER_YEAR))) if s > 1e-12 else 0.0
        def _mdd(a):
            eq = np.cumprod(np.maximum(1.0 + a, 1e-6))
            return float(np.min(eq / np.maximum.accumulate(eq) - 1.0) * 100.0)
        ts_oos = ts[om]
        ja_m = (ts_oos >= pd.Timestamp('2026-07-01')) & (ts_oos < pd.Timestamp(OOS_END))
        blend_diag = {
            'f1_sr_1x': round(_sr(r_f1), 4),
            'mix85_15_sr_1x': round(_sr(r_mix), 4),
            'delta_sr_1x': round(_sr(r_mix) - _sr(r_f1), 4),
            'f1_mdd_pct': round(_mdd(r_f1), 2),
            'mix85_15_mdd_pct': round(_mdd(r_mix), 2),
            'f1_julaug_sr': round(_sr(r_f1[ja_m]), 4),
            'mix85_15_julaug_sr': round(_sr(r_mix[ja_m]), 4),
        }

    def _pack_port(m: dict) -> dict:
        return {
            'sr_0x': m['stress_and_breadth']['sharpe_4h_0x'],
            'sr_1x': m['cost1']['sharpe_4h'],
            'sr_2x': m['cost2']['sharpe_4h'],
            'sr_3x': m['stress_and_breadth']['sharpe_4h_3x'],
            'be_x': m['stress_and_breadth']['break_even_x'],
            'ann_ret_pct': m['cost1']['ann_ret_pct'],
            'mdd_pct': m['cost1']['mdd_pct'],
            'calmar': m['cost1']['calmar'],
            'to_yr': m['cost1']['ann_turnover_x'],
            'ex_trx_1x': m['stress_and_breadth']['ex_trx_1x_sr'],
            'xrp_pnl_pct': m['stress_and_breadth']['xrp_net_pnl_pct'],
            'bear_sr': m['bear_sr_1x'],
            'julaug_sr': m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x', 0.0),
            'pos_coins': f"{m['stress_and_breadth']['pos_coins']}/{m['stress_and_breadth']['total_coins']}",
            'pos_folds': f"{m['stress_and_breadth']['pos_folds']}/{m['stress_and_breadth']['total_folds']}",
            'c0_audit': m['risk_and_bias_audit'],
        }

    return {
        'ic_u16_train': ic16_tr,
        'ic_u60_train': ic60_tr,
        'ic_u16_oos': ic16_oos,
        'ic_u60_oos': ic60_oos,
        'ic_u16_bear': ic16_bear,
        'ic_u16_julaug': ic16_ja,
        'port_u16_train': m16_tr,
        'port_u60_train': m60_tr,
        'port_u16_oos': _pack_port(m16_oos),
        'port_u60_oos': _pack_port(m60_oos),
        'v16_oos_return_corr': v16_corrs,
        'max_abs_corr_v15_odd': round(max_v15_corr, 4),
        'max_corr_v15_ch': int(max_v15_ch),
        'blend_with_v16_fam1': blend_diag,
    }


def make_synthetic_btc_absent_bundle(b16: CryptoMarketBundle, *, with_btc_ref: bool = True) -> CryptoMarketBundle:
    """Create a synthetic BTC-absent bundle (drop column 0 = BTCUSDT) to verify unseen-coin generalization."""
    keep = [i for i in range(len(b16.symbols)) if i != b16.btc_idx]
    b = CryptoMarketBundle(
        timestamps=b16.timestamps,
        symbols=[b16.symbols[i] for i in keep],
        btc_idx=-1,
        alive=b16.alive[:, keep].copy(),
        ret1=b16.ret1[:, keep].copy(),
        funding=b16.funding[:, keep].copy(),
        vol_ref=b16.vol_ref[:, keep].copy(),
        v6=b16.v6[:, keep].copy(),
        btc_beta=b16.btc_beta[:, keep].copy(),
        cov_shrunk=b16.cov_shrunk[:, keep, :][:, :, keep].copy(),
        X_odd=b16.X_odd[:, keep, :].copy(),
        X_even=b16.X_even[:, keep, :].copy(),
        data_sha256='synthetic_no_btc',
    )
    if with_btc_ref:
        setattr(b, 'btc_ref_ret1', b16.ret1[:, b16.btc_idx].copy())
    return b


def permute_bundle(bundle: CryptoMarketBundle, perm: np.ndarray) -> CryptoMarketBundle:
    """Return a coin-permuted copy of bundle (preserving btc_idx mapping & optional btc_ref_ret1)."""
    p = np.asarray(perm, dtype=np.int64)
    if 0 <= bundle.btc_idx < len(bundle.symbols):
        new_btc = int(np.flatnonzero(p == bundle.btc_idx)[0])
    else:
        new_btc = int(bundle.btc_idx)
    out = CryptoMarketBundle(
        timestamps=bundle.timestamps,
        symbols=[bundle.symbols[int(i)] for i in p],
        btc_idx=new_btc,
        alive=bundle.alive[:, p].copy(),
        ret1=bundle.ret1[:, p].copy(),
        funding=bundle.funding[:, p].copy(),
        vol_ref=bundle.vol_ref[:, p].copy(),
        v6=bundle.v6[:, p].copy(),
        btc_beta=bundle.btc_beta[:, p].copy(),
        cov_shrunk=bundle.cov_shrunk[:, p, :][:, :, p].copy(),
        X_odd=bundle.X_odd[:, p, :].copy(),
        X_even=bundle.X_even[:, p, :].copy(),
        data_sha256=bundle.data_sha256,
    )
    if hasattr(bundle, 'btc_ref_ret1'):
        setattr(out, 'btc_ref_ret1', np.asarray(getattr(bundle, 'btc_ref_ret1')).copy())
    return out


def verify_panel_invariants(
    fn: Callable[[CryptoMarketBundle], tuple[np.ndarray, np.ndarray]],
    bundle: CryptoMarketBundle,
    *,
    cut: int = 6500,
    seed: int = 17,
) -> dict[str, float | bool]:
    """Verify exact 0.00e+00 causality (truncation + future corruption), sign parity (X_odd-only + full),
    coin-permutation equivariance, dead-coin zeroing, and finiteness."""
    d_odd, d_even = fn(bundle)
    T, N = bundle.alive.shape
    assert d_odd.shape[:2] == (T, N) and d_even.shape[:2] == (T, N)

    # 1. Finiteness & dead-coin zeroing
    finite_ok = bool(np.all(np.isfinite(d_odd)) and np.all(np.isfinite(d_even)))
    dead_mask = ~bundle.alive
    dead_odd_err = float(np.max(np.abs(d_odd[dead_mask]))) if np.any(dead_mask) else 0.0
    dead_even_err = float(np.max(np.abs(d_even[dead_mask]))) if np.any(dead_mask) else 0.0

    # 2a. Sign parity (X_odd-only flip, matching V15 test contract!)
    b_neg_x = copy.copy(bundle)
    b_neg_x.X_odd = -bundle.X_odd
    do_nx, de_nx = fn(b_neg_x)
    odd_err_xonly = float(np.max(np.abs(d_odd + do_nx))) if d_odd.shape[-1] > 0 else 0.0
    even_err_xonly = float(np.max(np.abs(d_even - de_nx))) if d_even.shape[-1] > 0 else 0.0

    # 2b. Sign parity (full flip: X_odd, ret1, funding, btc_ref_ret1)
    b_neg_full = copy.copy(bundle)
    b_neg_full.X_odd = -bundle.X_odd
    b_neg_full.ret1 = -bundle.ret1
    b_neg_full.funding = -bundle.funding
    if hasattr(bundle, 'btc_ref_ret1') and getattr(bundle, 'btc_ref_ret1') is not None:
        setattr(b_neg_full, 'btc_ref_ret1', -np.asarray(getattr(bundle, 'btc_ref_ret1')))
    do_nf, de_nf = fn(b_neg_full)
    odd_err_full = float(np.max(np.abs(d_odd + do_nf))) if d_odd.shape[-1] > 0 else 0.0
    even_err_full = float(np.max(np.abs(d_even - de_nf))) if d_even.shape[-1] > 0 else 0.0

    # 3a. Causality: exact prefix truncation
    cut = min(int(cut), T - 10)
    b_trunc = copy.copy(bundle)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b_trunc, attr, getattr(bundle, attr)[:cut])
    if hasattr(bundle, 'btc_ref_ret1') and getattr(bundle, 'btc_ref_ret1') is not None:
        setattr(b_trunc, 'btc_ref_ret1', np.asarray(getattr(bundle, 'btc_ref_ret1'))[:cut])
    do_tr, de_tr = fn(b_trunc)
    caus_trunc_odd = float(np.max(np.abs(d_odd[:cut] - do_tr))) if d_odd.shape[-1] > 0 else 0.0
    caus_trunc_even = float(np.max(np.abs(d_even[:cut] - de_tr))) if d_even.shape[-1] > 0 else 0.0

    # 3b. Causality: extreme corruption on >= cut
    rng = np.random.default_rng(seed)
    b_corr = copy.copy(bundle)
    b_corr.X_odd = bundle.X_odd.copy()
    b_corr.X_even = bundle.X_even.copy()
    b_corr.ret1 = bundle.ret1.copy()
    b_corr.funding = bundle.funding.copy()
    b_corr.vol_ref = bundle.vol_ref.copy()
    b_corr.v6 = bundle.v6.copy()
    b_corr.btc_beta = bundle.btc_beta.copy()
    b_corr.cov_shrunk = bundle.cov_shrunk.copy()
    b_corr.X_odd[cut:] = np.clip(rng.normal(0.0, 0.9, size=b_corr.X_odd[cut:].shape), -0.99, 0.99).astype(np.float32)
    b_corr.X_even[cut:] = rng.normal(0.0, 1.0, size=b_corr.X_even[cut:].shape).astype(np.float32)
    b_corr.ret1[cut:] = rng.normal(0.0, 0.1, size=b_corr.ret1[cut:].shape).astype(np.float32)
    b_corr.funding[cut:] = rng.normal(0.0, 0.002, size=b_corr.funding[cut:].shape).astype(np.float32)
    b_corr.vol_ref[cut:] = (rng.uniform(0.01, 0.2, size=b_corr.vol_ref[cut:].shape)).astype(np.float32)
    b_corr.v6[cut:] = (rng.uniform(0.01, 0.2, size=b_corr.v6[cut:].shape)).astype(np.float32)
    if hasattr(bundle, 'btc_ref_ret1') and getattr(bundle, 'btc_ref_ret1') is not None:
        arr = np.asarray(getattr(bundle, 'btc_ref_ret1')).copy()
        arr[cut:] = rng.normal(0.0, 0.1, size=arr[cut:].shape).astype(arr.dtype)
        setattr(b_corr, 'btc_ref_ret1', arr)
    do_co, de_co = fn(b_corr)
    caus_corr_odd = float(np.max(np.abs(d_odd[:cut] - do_co[:cut]))) if d_odd.shape[-1] > 0 else 0.0
    caus_corr_even = float(np.max(np.abs(d_even[:cut] - de_co[:cut]))) if d_even.shape[-1] > 0 else 0.0

    # 4. Permutation equivariance
    perm = rng.permutation(N)
    b_perm = permute_bundle(bundle, perm)
    do_p, de_p = fn(b_perm)
    perm_odd_err = float(np.max(np.abs(d_odd[:, perm, :] - do_p))) if d_odd.shape[-1] > 0 else 0.0
    perm_even_err = float(np.max(np.abs(d_even[:, perm, :] - de_p))) if d_even.shape[-1] > 0 else 0.0

    caus_err = max(caus_trunc_odd, caus_trunc_even, caus_corr_odd, caus_corr_even)
    odd_err = max(odd_err_xonly, odd_err_full)
    even_err = max(even_err_xonly, even_err_full)
    perm_err = max(perm_odd_err, perm_even_err)
    dead_err = max(dead_odd_err, dead_even_err)

    return {
        'finite_ok': finite_ok,
        'caus_err': caus_err,
        'odd_err_xonly': odd_err_xonly,
        'odd_err_full': odd_err_full,
        'odd_err': odd_err,
        'even_err_xonly': even_err_xonly,
        'even_err_full': even_err_full,
        'even_err': even_err,
        'perm_err': perm_err,
        'dead_err': dead_err,
        'all_pass': bool(
            finite_ok and caus_err == 0.0 and odd_err == 0.0 and even_err == 0.0 and perm_err < 1e-6 and dead_err == 0.0
        ),
    }
