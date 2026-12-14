"""Opt-08 Round 8: Cross-Universe `u60` vs `u16` Real Binance Liquidity, Tail-Impact & Capacity Scaling Audit.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles (`u16_binance_4h_bundle.npz`, `u60_binance_4h_bundle.npz`).

Implements:
1. `audit_u60_vs_u16_liquidity_structure`:
   Quantifies real Binance Perpetual liquidity concentration, bottom-decile thin-coin tail
   (`CVC/CTK/DEFI/BAND/BEL/SKL`), partial-life/delisting coin counts, and p10 crash-depth
   bottlenecks across `u60` vs `u16` (`2024-01-01 .. 2026-09-01`).
2. `build_causal_4law_factor_weights`:
   Zero-training, strictly causal (`0.00e+00`), exact FP32 sign-odd (`0.00e+00`), coin-permutation
   equivariant (`<1e-5`) 4-Law Cross-Sectional Factor Baseline (`+rk_id42 - rk_f42 - rk_prem6 + rk_ls_taker`)
   with optional **30-day (180-bar) Causal Rolling-Median Liquidity Eligibility Floor** (avoiding
   noisy bar-by-bar volume-bobbing churn!).
3. `eval_4h_aum_capacity_and_ceiling`:
   Real Binance ADV Almgren-Chriss (`Y=0.70`) capacity curve (`$1M .. $100M`) + exact `SR>=1.5` /
   `SR>=2.0` AUM ceiling and bottleneck coin audit on any `u16` or `u60` 4h weight matrix.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import BARS_PER_YEAR, CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    project_c0_strict,
)


def audit_u60_vs_u16_liquidity_structure(
    bundle_16: CryptoMarketBundle,
    qvol_16: np.ndarray,
    bundle_60: CryptoMarketBundle,
    qvol_60: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Compare real Binance 4h USD quote-volume structure between `u16` and `u60` on frozen OOS."""
    def _summarize(b: CryptoMarketBundle, qv: np.ndarray) -> dict[str, Any]:
        oix = np.flatnonzero((b.timestamps >= pd.Timestamp(start)) & (b.timestamps < pd.Timestamp(end)))
        al_o = np.asarray(b.alive[oix], dtype=bool)
        qv_o = np.asarray(qv[oix], dtype=np.float64)
        T_o, N = al_o.shape

        rows = []
        partial_life_coins = []
        for j, sym in enumerate(b.symbols):
            m = al_o[:, j]
            alive_frac = float(np.mean(m))
            if alive_frac < 0.999:
                partial_life_coins.append({'symbol': sym, 'alive_pct': round(alive_frac * 100.0, 2)})
            vals = qv_o[m, j]
            if len(vals) > 0:
                rows.append({
                    'symbol': sym,
                    'med_4h_usd_m': round(float(np.median(vals)) / 1e6, 3),
                    'p10_4h_usd_m': round(float(np.quantile(vals, 0.10)) / 1e6, 3),
                    'alive_pct': round(alive_frac * 100.0, 2),
                })
        rows.sort(key=lambda x: x['med_4h_usd_m'])
        tot_med = sum(x['med_4h_usd_m'] for x in rows)
        top16_med = sum(x['med_4h_usd_m'] for x in rows[-16:])
        top30_med = sum(x['med_4h_usd_m'] for x in rows[-min(30, len(rows)):])
        bot10_med = sum(x['med_4h_usd_m'] for x in rows[:min(10, len(rows))])

        n_lt_1m = sum(1 for x in rows if x['med_4h_usd_m'] < 1.0)
        n_lt_2m = sum(1 for x in rows if x['med_4h_usd_m'] < 2.0)
        n_lt_5m = sum(1 for x in rows if x['med_4h_usd_m'] < 5.0)
        return {
            'n_symbols': int(N),
            'oos_bars_4h': int(T_o),
            'total_med_4h_usd_m': round(tot_med, 1),
            'top16_vol_share_pct': round(100.0 * top16_med / max(tot_med, 1e-6), 2),
            'top30_vol_share_pct': round(100.0 * top30_med / max(tot_med, 1e-6), 2),
            'bottom10_vol_share_pct': round(100.0 * bot10_med / max(tot_med, 1e-6), 3),
            'btc_to_min_coin_ratio': round(rows[-1]['med_4h_usd_m'] / max(rows[0]['med_4h_usd_m'], 1e-6), 1),
            'n_coins_med4h_lt_1m': int(n_lt_1m),
            'n_coins_med4h_lt_2m': int(n_lt_2m),
            'n_coins_med4h_lt_5m': int(n_lt_5m),
            'n_partial_life_or_delisted_oos': int(len(partial_life_coins)),
            'partial_life_coins': partial_life_coins[:12],
            'bottom_10_coins': rows[:10],
            'top_5_coins': rows[-5:][::-1],
        }

    s16 = _summarize(bundle_16, qvol_16)
    s60 = _summarize(bundle_60, qvol_60)
    u16_set = set(bundle_16.symbols)
    u60_in_u16_vol = sum(
        float(np.median(qvol_60[bundle_60.alive[:, j] & (bundle_60.timestamps >= pd.Timestamp(start)), j])) / 1e6
        for j, sym in enumerate(bundle_60.symbols)
        if sym in u16_set
    )
    return {
        'u16': s16,
        'u60': s60,
        'u16_share_of_u60_total_vol_pct': round(100.0 * u60_in_u16_vol / max(s60['total_med_4h_usd_m'], 1e-6), 2),
        'u16_min_to_u60_min_ratio': round(s16['bottom_10_coins'][0]['med_4h_usd_m'] / max(s60['bottom_10_coins'][0]['med_4h_usd_m'], 1e-6), 1),
    }


def build_causal_4law_factor_weights(
    bundle: CryptoMarketBundle,
    *,
    quote_vol_4h: np.ndarray | None = None,
    liq_floor_4h_usd: float = 0.0,
    liq_med_window: int = 180,  # 30 days on 4h bars (ultra-stable, zero bar-by-bar churn!)
    target_gross: float = 1.0,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> np.ndarray:
    """Zero-training, 0.00e+00 causal & FP32 sign-odd 4-Law Cross-Sectional Factor Baseline on any universe.

    Combines 4 canonical odd channels from `bundle.X_odd`:
      - idx 18: `rk_id42`   (+0.25, 7d idiosyncratic momentum)
      - idx 24: `rk_f42`    (-0.25, 7d funding carry)
      - idx 29: `rk_prem6`  (-0.25, 24h basis/premium reversion)
      - idx 33: `rk_ls_taker` (+0.25, taker order flow)
    Inverse-vol weighted (`1 / vol_ref`), scaled to `target_gross`, and Hard-C0 Heavy-Side projected.
    Optional `liq_floor_4h_usd > 0` masks coins whose 30-day causal rolling median 4h quote volume
    falls below the threshold (strictly EVEN, causal, permutation-invariant, zero bar-by-bar churn!).
    """
    X_odd = np.asarray(bundle.X_odd, dtype=np.float64)
    vol_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    alive = np.asarray(bundle.alive, dtype=bool)
    T, N, _ = X_odd.shape

    if liq_floor_4h_usd > 0.0:
        if quote_vol_4h is None:
            raise ValueError('quote_vol_4h required when liq_floor_4h_usd > 0')
        qmed = compute_causal_rolling_median(
            quote_vol_4h, alive, window=int(liq_med_window), min_periods=24, floor=1e4
        )
        elig = alive & (qmed >= float(liq_floor_4h_usd))
    else:
        elig = alive

    raw_sig = 0.25 * (X_odd[:, :, 18] - X_odd[:, :, 24] - X_odd[:, :, 29] + X_odd[:, :, 33])
    inv_vol = 1.0 / vol_ref

    ts = bundle.timestamps
    oos_mask = (ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))
    out = np.zeros((T, N), dtype=np.float32)

    for t in range(T):
        if not oos_mask[t]:
            continue
        el = elig[t]
        if int(np.sum(el)) < 4:
            continue
        s = np.where(el, raw_sig[t] * inv_vol[t], 0.0)
        # Demean across eligible coins (exact sign-odd & permutation-equivariant via sorted sum)
        mu = float(np.sum(np.sort(s[el]))) / float(np.sum(el))
        w = np.where(el, s - mu, 0.0)
        g = float(np.sum(np.sort(np.abs(w))))
        if g <= 1e-12:
            continue
        w = w * (float(target_gross) / g)
        w_proj = project_c0_strict(
            w, el, max_coin=max_coin, max_gross=max_gross, max_net=max_net, net_proj_mode='heavy_side'
        )
        out[t] = w_proj.astype(np.float32)
    return out


def verify_u60_baseline_invariants(
    bundle: CryptoMarketBundle,
    quote_vol_4h: np.ndarray,
    *,
    liq_floor_4h_usd: float = 2e6,
    start: str = '2024-01-01',
) -> dict[str, Any]:
    """Verify exact 0.00e+00 causality, 0.00e+00 FP32 sign-odd, <1e-5 coin-perm, and Hard C0 on `u60`."""
    oos0 = int(bundle.timestamps.searchsorted(pd.Timestamp(start), side='left'))
    s0 = max(0, oos0 - 200)
    s1 = min(len(bundle.timestamps), oos0 + 360)
    cut = 300
    sub_b = dataclasses.replace(
        bundle,
        timestamps=bundle.timestamps[s0:s1],
        alive=bundle.alive[s0:s1].copy(),
        vol_ref=bundle.vol_ref[s0:s1].copy(),
        X_odd=bundle.X_odd[s0:s1].copy(),
    )
    sub_qv = quote_vol_4h[s0:s1].copy()

    w_c = build_causal_4law_factor_weights(sub_b, quote_vol_4h=sub_qv, liq_floor_4h_usd=liq_floor_4h_usd, start=start)

    # Prefix causality
    sub_b_p = dataclasses.replace(sub_b, X_odd=sub_b.X_odd.copy(), vol_ref=sub_b.vol_ref.copy())
    sub_b_p.X_odd[cut + 1:] = 0.9
    sub_b_p.vol_ref[cut + 1:] *= 5.0
    sub_qv_p = sub_qv.copy()
    sub_qv_p[cut + 1:] *= 0.01
    w_p = build_causal_4law_factor_weights(sub_b_p, quote_vol_4h=sub_qv_p, liq_floor_4h_usd=liq_floor_4h_usd, start=start)
    caus_err = float(np.max(np.abs(w_c[:cut + 1] - w_p[:cut + 1])))

    # FP32 sign-odd
    sub_b_f = dataclasses.replace(sub_b, X_odd=(-sub_b.X_odd).astype(np.float32))
    w_f = build_causal_4law_factor_weights(sub_b_f, quote_vol_4h=sub_qv, liq_floor_4h_usd=liq_floor_4h_usd, start=start)
    odd_err = float(np.max(np.abs(w_c + w_f)))

    # Coin-permutation
    N = sub_b.X_odd.shape[1]
    rng = np.random.default_rng(20260808)
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)
    sub_b_pm = dataclasses.replace(
        sub_b,
        alive=sub_b.alive[:, perm].copy(),
        vol_ref=sub_b.vol_ref[:, perm].copy(),
        X_odd=sub_b.X_odd[:, perm].copy(),
    )
    w_pm = build_causal_4law_factor_weights(sub_b_pm, quote_vol_4h=sub_qv[:, perm], liq_floor_4h_usd=liq_floor_4h_usd, start=start)
    perm_err = float(np.max(np.abs(w_c - w_pm[:, inv_perm])))

    # Full C0
    w_full = build_causal_4law_factor_weights(bundle, quote_vol_4h=quote_vol_4h, liq_floor_4h_usd=liq_floor_4h_usd, start=start)
    dead_max = float(np.max(np.abs(w_full[~bundle.alive]))) if np.any(~bundle.alive) else 0.0
    pre_max = float(np.max(np.abs(w_full[bundle.timestamps < pd.Timestamp(start)])))
    mc = float(np.max(np.abs(w_full)))
    mg = float(np.max(np.sum(np.abs(w_full), axis=1)))
    mn = float(np.max(np.abs(np.sum(w_full, axis=1))))

    passed = (
        caus_err == 0.0
        and odd_err == 0.0
        and perm_err < 1e-5
        and dead_max == 0.0
        and pre_max == 0.0
        and mc <= 0.18 + 1e-6
        and mg <= 2.0 + 1e-6
        and mn <= 0.05 + 1e-5
    )
    return {
        'passed': bool(passed),
        'causal_prefix_max_err': caus_err,
        'sign_odd_fp32_max_err': odd_err,
        'coin_perm_max_err': perm_err,
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_max,
        'max_coin_abs': round(mc, 6),
        'max_gross': round(mg, 6),
        'max_abs_net': round(mn, 6),
    }


def eval_4h_aum_capacity_and_ceiling(
    bundle_4h: CryptoMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_4h: np.ndarray,
    *,
    aum_grid: tuple[float, ...] = (1e6, 5e6, 1e7, 2.5e7, 5e7, 1e8),
    almgren_y: float = 0.70,
    fee_rate: float = 0.0004,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Evaluate exact real Binance 4h ADV Almgren-Chriss capacity curve on any `u16` or `u60` 4h strategy."""
    qema = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=5e4)
    qeff_raw = np.maximum(np.minimum(qema, np.maximum(quote_vol_4h, 5e4)), 5e4)
    # Forward-fill last alive volume strictly causally for delisting settlement exits (no $0-volume artifact)
    qeff = qeff_raw.copy()
    last_al = np.full(qeff.shape[1], 5e4, dtype=np.float64)
    for t_i in range(len(qeff)):
        al_i = bundle_4h.alive[t_i]
        last_al = np.where(al_i, qeff_raw[t_i], last_al)
        qeff[t_i] = np.where(al_i, qeff_raw[t_i], last_al)

    ts = bundle_4h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    alive_prev = np.asarray(bundle_4h.alive[prev_idx], dtype=bool)
    n_delisting_exits = int(np.sum((~alive_prev) & (np.abs(wp) > 1e-6)))
    r_oos = np.asarray(bundle_4h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_4h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_4h.vol_ref[prev_idx], dtype=np.float64)
    v_prev = qeff[prev_idx]

    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    fee_bar = float(fee_rate) * np.sum(dw, axis=1)
    years = float(len(oix)) / float(BARS_PER_YEAR)
    ann_to_x = float(np.sum(dw) / max(years, 1e-4))
    avg_active_coins = float(np.mean(np.sum(np.abs(we) > 1e-6, axis=1)))

    def _eval(aum: float) -> tuple[dict[str, Any], float]:
        part = (float(aum) * dw) / v_prev
        imp_mat = dw * float(almgren_y) * sig_oos * np.sqrt(part)
        imp_bar = np.sum(imp_mat, axis=1)
        nr = gross - fee_bar - imp_bar
        sd = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
        sr = float(np.mean(nr) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0
        eq = np.cumprod(np.maximum(1.0 + nr, 1e-6))
        mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0) * 100.0)
        ann_ret = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
        coin_imp = np.sum(imp_mat, axis=0) / max(years, 1e-4) * 100.0
        wj = int(np.argmax(coin_imp))
        top3_idx = np.argsort(coin_imp)[::-1][:3]
        alive_trade_mask = alive_prev.copy()
        alive_trade_mask[0, :] = False  # Exclude bar-0 cold-start initial portfolio build
        info = {
            'aum_usd': float(aum),
            'sr_4h': round(sr, 4),
            'ann_ret_pct': round(ann_ret, 2),
            'mdd_pct': round(mdd, 2),
            'ann_impact_drag_pct': round(float(np.sum(imp_bar) / max(years, 1e-4) * 100.0), 3),
            'max_4h_part_pct': round(float(np.max(part) * 100.0), 2),
            'max_4h_part_alive_pct': round(float(np.max(part[alive_trade_mask]) * 100.0), 2) if np.any(alive_trade_mask) else 0.0,
            'p99_4h_part_pct': round(float(np.percentile(part[dw > 1e-6], 99) * 100.0), 2) if np.any(dw > 1e-6) else 0.0,
            'n_delisting_exits': n_delisting_exits,
            'bottleneck_coin': bundle_4h.symbols[wj],
            'top3_impact_coins': {bundle_4h.symbols[int(i)]: round(float(coin_imp[int(i)]), 3) for i in top3_idx},
        }
        return info, sr

    curve = {f'${aum / 1e6:g}M': _eval(aum)[0] for aum in aum_grid}

    # Exact canonical 1x/2x/3x Sharpe
    imp_canon = 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)
    def _sr_mult(m: float) -> float:
        nr = gross - m * (fee_bar + imp_canon)
        sd = float(np.std(nr, ddof=1))
        return round(float(np.mean(nr) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0, 4)

    def _find_ceil(target_sr: float) -> float:
        _, sr0 = _eval(1e5)
        if sr0 < target_sr:
            return 0.0
        lo, hi = 1e5, 5e8
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if _eval(mid)[1] >= target_sr:
                lo = mid
            else:
                hi = mid
        return round(lo / 1e6, 2)

    return {
        'sr_0x': _sr_mult(0.0),
        'sr_1x': _sr_mult(1.0),
        'sr_2x': _sr_mult(2.0),
        'sr_3x': _sr_mult(3.0),
        'ann_to_x': round(ann_to_x, 2),
        'avg_active_coins': round(avg_active_coins, 1),
        'aum_curve': curve,
        'aum_ceiling_sr_ge_1p5_usd_m': _find_ceil(1.5),
        'aum_ceiling_sr_ge_1p0_usd_m': _find_ceil(1.0),
    }
