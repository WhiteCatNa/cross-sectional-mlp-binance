"""Opt-08 Round 4: Triple-Agent Causal 1h Execution Stack & Live Binance Perpetual Stress Simulator.

Isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling `Opt-07` / `Opt-02` artifacts.

Implements:
1. `run_triple_agent_1h_stack`: Clean composable causal stack:
     4h weights -> Opt-08 Locked Uniform 4h Throttle (`LOCKED_UNIFORM_R3_CFG`)
                -> Causal 4h->1h upsample
                -> Opt-02 1h Flash-Crash Vol-Cascade Scalar Brake (`apply_1h_flash_crash_brake`)
                -> Opt-08 1h `hrs%8==6` Zero-Fee Pre-Funding Entry Deferral
   with exact 0.00e+00 prefix causality, 0.00e+00 FP32 sign-odd, <1e-5 coin-perm, max_abs_net <= 0.05!
2. `eval_binance_vip_fee_tiers`: VIP0 (5 bps) / VIP1 Canonical (4 bps) / VIP2 (3 bps) / VIP3 (2.2 bps) / 2x / 3x.
3. `simulate_api_blackout_stress`: Deterministic top-vol crash blackouts + 200-trial Monte Carlo 4h/8h/24h API outages.
4. `simulate_partial_fill_and_min_notional`: Random partial fills (85% fill + backlog) + Binance $20 min-order quantization.
5. `eval_1h_aum_capacity_and_ceiling`: Real Binance ADV / quote-volume capacity curve ($100k..$50M) + exact SR>=2.0 / SR>=1.5 AUM ceiling!
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    apply_1h_flash_crash_brake,
    compute_causal_market_vol_ratio,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    LOCKED_UNIFORM_R3_CFG,
    TradeThrottleConfig,
    apply_1h_prefund_entry_deferral,
    apply_causal_trade_throttle,
    compute_causal_ewma_pos,
    compute_causal_rolling_median,
    hac_deflated_sharpe_ratio,
    project_c0_strict,
)


# ---------------------------------------------------------------------------
# 1. Triple-Agent Causal 1h Stack + Exact Invariant Verifier + 1h .npz Export
# ---------------------------------------------------------------------------

def run_triple_agent_1h_stack(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    weights_4h: np.ndarray,
    quote_vol_4h: np.ndarray,
    *,
    throttle_cfg: TradeThrottleConfig = LOCKED_UNIFORM_R3_CFG,
    vol_med_4h: np.ndarray | None = None,
    qvol_ema_4h: np.ndarray | None = None,
    market_vol_ratio_1h: np.ndarray | None = None,
    use_flash_crash_brake: bool = True,
    use_prefund_deferral: bool = True,
    defer_thresh: float = 0.20,
    max_net: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the complete strictly-causal 4h->1h Triple-Agent execution stack.

    Returns `(w_4h_throttled, w_1h_final)` both strictly `float32`, `0.00e+00` causal & sign-odd.
    """
    w4_opt = apply_causal_trade_throttle(
        bundle_4h,
        weights_4h,
        throttle_cfg,
        vol_med_causal=vol_med_4h,
        quote_vol_4h=quote_vol_4h,
        qvol_ema_causal=qvol_ema_4h,
    )
    w1 = upsample_4h_weights_causal(w4_opt, bundle_4h.timestamps, bundle_1h.timestamps)
    if use_flash_crash_brake:
        mvr = (
            market_vol_ratio_1h
            if market_vol_ratio_1h is not None
            else compute_causal_market_vol_ratio(bundle_1h, agg='median')
        )
        w1 = apply_1h_flash_crash_brake(
            bundle_1h,
            w1,
            market_vol_ratio=mvr,
            max_coin=throttle_cfg.max_coin,
            max_gross=throttle_cfg.max_gross,
            max_net=max_net,
            gross_preserve=0.0,  # Pure heavy-side C0
        )
    if use_prefund_deferral:
        w1 = apply_1h_prefund_entry_deferral(
            bundle_1h,
            w1,
            defer_thresh=defer_thresh,
            max_coin=throttle_cfg.max_coin,
            max_gross=throttle_cfg.max_gross,
            max_net=max_net,
        )
    return w4_opt, w1


def verify_triple_stack_invariants(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    weights_4h: np.ndarray,
    quote_vol_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
) -> dict[str, Any]:
    """Verify exact 0.00e+00 prefix causality, 0.00e+00 FP32 sign-odd, <1e-5 coin-perm, and C0 on the full 4h->1h stack."""
    oos4 = int(bundle_4h.timestamps.searchsorted(pd.Timestamp(start), side='left'))
    s4_0 = max(0, oos4 - 60)
    s4_1 = min(len(bundle_4h.timestamps), oos4 + 360)
    cut4 = 240  # relative index inside slice

    t0_ts = bundle_4h.timestamps[s4_0]
    t1_ts = bundle_4h.timestamps[s4_1 - 1] + pd.Timedelta(hours=3)
    s1_0 = int(bundle_1h.timestamps.searchsorted(t0_ts, side='left'))
    s1_1 = int(bundle_1h.timestamps.searchsorted(t1_ts, side='right'))
    # Causal cutoff on 1h grid: bar closing at ts_4h[s4_0 + cut4] + 4h => ts_1h == ts_4h[s4_0 + cut4] + 3h
    cut1_ts = bundle_4h.timestamps[s4_0 + cut4] + pd.Timedelta(hours=3)
    cut1 = int(bundle_1h.timestamps[s1_0:s1_1].searchsorted(cut1_ts, side='left'))

    sub_b4 = CryptoMarketBundle(
        timestamps=bundle_4h.timestamps[s4_0:s4_1],
        symbols=list(bundle_4h.symbols),
        btc_idx=bundle_4h.btc_idx,
        alive=bundle_4h.alive[s4_0:s4_1].copy(),
        ret1=bundle_4h.ret1[s4_0:s4_1].copy(),
        funding=bundle_4h.funding[s4_0:s4_1].copy(),
        vol_ref=bundle_4h.vol_ref[s4_0:s4_1].copy(),
        v6=bundle_4h.v6[s4_0:s4_1].copy(),
        btc_beta=bundle_4h.btc_beta[s4_0:s4_1].copy(),
        cov_shrunk=bundle_4h.cov_shrunk[s4_0:s4_1].copy(),
        X_odd=bundle_4h.X_odd[s4_0:s4_1].copy(),
        X_even=bundle_4h.X_even[s4_0:s4_1].copy(),
        data_sha256=bundle_4h.data_sha256,
    )
    sub_b1 = dataclasses.replace(
        bundle_1h,
        timestamps=bundle_1h.timestamps[s1_0:s1_1],
        X_odd=bundle_1h.X_odd[s1_0:s1_1].copy(),
        X_even=bundle_1h.X_even[s1_0:s1_1].copy(),
        ret1=bundle_1h.ret1[s1_0:s1_1].copy(),
        funding=bundle_1h.funding[s1_0:s1_1].copy(),
        v6=bundle_1h.v6[s1_0:s1_1].copy(),
        vol_ref=bundle_1h.vol_ref[s1_0:s1_1].copy(),
        cov_shrunk=bundle_1h.cov_shrunk[s1_0:s1_1].copy(),
        alive=bundle_1h.alive[s1_0:s1_1].copy(),
    )
    sub_w4 = weights_4h[s4_0:s4_1].copy()
    sub_qv = quote_vol_4h[s4_0:s4_1].copy()

    # A. Clean
    _, w1_clean = run_triple_agent_1h_stack(sub_b4, sub_b1, sub_w4, sub_qv)

    # B. Prefix causality: poison everything strictly after cut4 (on 4h) and cut1 (on 1h)
    sub_w4_p = sub_w4.copy()
    sub_w4_p[cut4 + 1:] = -2.5 * sub_w4_p[cut4 + 1:] + 0.08
    sub_qv_p = sub_qv.copy()
    sub_qv_p[cut4 + 1:] *= 0.05
    sub_b4_p = dataclasses.replace(sub_b4, vol_ref=sub_b4.vol_ref.copy(), v6=sub_b4.v6.copy())
    sub_b4_p.vol_ref[cut4 + 1:] *= 5.0
    sub_b4_p.v6[cut4 + 1:] *= 7.0
    sub_b1_p = dataclasses.replace(
        sub_b1, X_odd=sub_b1.X_odd.copy(), v6=sub_b1.v6.copy(), vol_ref=sub_b1.vol_ref.copy()
    )
    sub_b1_p.X_odd[cut1 + 1:] = 0.95
    sub_b1_p.v6[cut1 + 1:] *= 8.0
    _, w1_poison = run_triple_agent_1h_stack(sub_b4_p, sub_b1_p, sub_w4_p, sub_qv_p)
    causal_err = float(np.max(np.abs(w1_clean[:cut1 + 1] - w1_poison[:cut1 + 1])))

    # C. Exact FP32 sign-odd equivariance
    sub_b4_f = dataclasses.replace(
        sub_b4,
        ret1=(-sub_b4.ret1).astype(np.float32),
        funding=(-sub_b4.funding).astype(np.float32),
        X_odd=(-sub_b4.X_odd).astype(np.float32),
    )
    sub_b1_f = dataclasses.replace(
        sub_b1,
        ret1=(-sub_b1.ret1).astype(np.float32),
        funding=(-sub_b1.funding).astype(np.float32),
        X_odd=(-sub_b1.X_odd).astype(np.float32),
    )
    _, w1_flip = run_triple_agent_1h_stack(sub_b4_f, sub_b1_f, (-sub_w4).astype(np.float32), sub_qv)
    sign_odd_err = float(np.max(np.abs(w1_clean + w1_flip)))

    # D. Coin-permutation equivariance
    perm = np.array([11, 2, 14, 0, 9, 5, 15, 3, 12, 1, 8, 6, 13, 4, 10, 7], dtype=np.int64)
    inv_perm = np.argsort(perm)
    sub_b4_pm = dataclasses.replace(
        sub_b4,
        symbols=[sub_b4.symbols[i] for i in perm],
        btc_idx=int(np.where(perm == sub_b4.btc_idx)[0][0]),
        alive=sub_b4.alive[:, perm].copy(),
        ret1=sub_b4.ret1[:, perm].copy(),
        funding=sub_b4.funding[:, perm].copy(),
        vol_ref=sub_b4.vol_ref[:, perm].copy(),
        v6=sub_b4.v6[:, perm].copy(),
        btc_beta=sub_b4.btc_beta[:, perm].copy(),
        cov_shrunk=sub_b4.cov_shrunk[:, perm][:, :, perm].copy(),
        X_odd=sub_b4.X_odd[:, perm].copy(),
        X_even=sub_b4.X_even[:, perm].copy(),
    )
    sub_b1_pm = dataclasses.replace(
        sub_b1,
        symbols=[sub_b1.symbols[i] for i in perm],
        btc_idx=int(np.where(perm == sub_b1.btc_idx)[0][0]),
        alive=sub_b1.alive[:, perm].copy(),
        ret1=sub_b1.ret1[:, perm].copy(),
        funding=sub_b1.funding[:, perm].copy(),
        vol_ref=sub_b1.vol_ref[:, perm].copy(),
        v6=sub_b1.v6[:, perm].copy(),
        cov_shrunk=sub_b1.cov_shrunk[:, perm][:, :, perm].copy(),
        X_odd=sub_b1.X_odd[:, perm].copy(),
        X_even=sub_b1.X_even[:, perm].copy(),
    )
    _, w1_perm = run_triple_agent_1h_stack(sub_b4_pm, sub_b1_pm, sub_w4[:, perm], sub_qv[:, perm])
    perm_err = float(np.max(np.abs(w1_clean - w1_perm[:, inv_perm])))

    # E. Full-series C0 audit
    _, w1_full = run_triple_agent_1h_stack(bundle_4h, bundle_1h, weights_4h, quote_vol_4h)
    dead_max = float(np.max(np.abs(w1_full[~bundle_1h.alive]))) if np.any(~bundle_1h.alive) else 0.0
    pre_oos_max = float(np.max(np.abs(w1_full[bundle_1h.timestamps < pd.Timestamp(start)])))
    max_coin = float(np.max(np.abs(w1_full)))
    max_gross = float(np.max(np.sum(np.abs(w1_full), axis=1)))
    max_abs_net = float(np.max(np.abs(np.sum(w1_full, axis=1))))

    passed = (
        causal_err == 0.0
        and sign_odd_err == 0.0
        and perm_err < 1e-5
        and dead_max == 0.0
        and pre_oos_max == 0.0
        and max_coin <= 0.18 + 1e-6
        and max_gross <= 2.0 + 1e-6
        and max_abs_net <= 0.05 + 1e-5
    )
    return {
        'passed': bool(passed),
        'causal_prefix_max_err': causal_err,
        'sign_odd_fp32_max_err': sign_odd_err,
        'coin_perm_max_err': perm_err,
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_oos_max,
        'max_coin_abs': round(max_coin, 6),
        'max_gross': round(max_gross, 6),
        'max_abs_net': round(max_abs_net, 6),
    }


def export_1h_candidate_npz(
    path: Path,
    weights_1h: np.ndarray,
    bundle_1h: HourlyMarketBundle,
    meta: dict[str, Any],
    *,
    start: str = '2024-01-01',
) -> dict[str, Any]:
    """Atomically export charter-verified 1h candidate `.npz` + `.sha256` inside agent08 folder."""
    w32 = np.asarray(weights_1h, dtype=np.float32)
    assert w32.shape == bundle_1h.ret1.shape
    assert np.isfinite(w32).all()
    dead_max = float(np.max(np.abs(w32[~bundle_1h.alive]))) if np.any(~bundle_1h.alive) else 0.0
    pre_oos_max = float(np.max(np.abs(w32[bundle_1h.timestamps < pd.Timestamp(start)])))
    mc = float(np.max(np.abs(w32)))
    mg = float(np.max(np.sum(np.abs(w32), axis=1)))
    mn = float(np.max(np.abs(np.sum(w32, axis=1))))
    assert dead_max == 0.0 and pre_oos_max == 0.0
    assert mc <= 0.18 + 1e-6 and mg <= 2.0 + 1e-6 and mn <= 0.05 + 1e-5

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, prefix=f'.{out_path.name}.', suffix='.npz', delete=False) as tf:
        np.savez_compressed(
            tf,
            weights=w32,
            weights_1h=w32,
            data_sha256=np.array(bundle_1h.data_sha256),
            symbols=np.array(bundle_1h.symbols),
            meta_json=np.array(json.dumps(meta)),
        )
        tmp = tf.name
    os.replace(tmp, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    out_path.with_suffix('.npz.sha256').write_text(f'{sha}  {out_path.name}\n', encoding='utf-8')
    return {
        'path': str(out_path),
        'sha256': sha,
        'max_coin_abs': round(mc, 6),
        'max_gross': round(mg, 6),
        'max_abs_net': round(mn, 6),
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_oos_max,
    }


# ---------------------------------------------------------------------------
# 2. Live Binance Operational Stress Simulators (VIP Tiers, API Blackouts,
#    Partial Fills / Min-Notional Quantization, & AUM Capacity Ceiling)
# ---------------------------------------------------------------------------

def _eval_1h_return_series(nr: np.ndarray, ts_oos: pd.DatetimeIndex) -> dict[str, float]:
    sd = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
    sr = float(np.mean(nr) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0
    eq = np.cumprod(np.maximum(1.0 + nr, 1e-6))
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0) * 100.0)
    years = float(len(nr)) / float(BARS_PER_YEAR_1H)
    ann_ret = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    calmar = float(ann_ret / max(-mdd, 1e-4))
    bear_m = ts_oos >= pd.Timestamp('2025-09-01')
    nb = nr[bear_m]
    sdb = float(np.std(nb, ddof=1)) if len(nb) > 2 else 0.0
    bear_sr = float(np.mean(nb) / sdb * math.sqrt(float(BARS_PER_YEAR_1H))) if sdb > 1e-12 else 0.0
    return {
        'sr_1h': round(sr, 4),
        'ann_ret_pct': round(ann_ret, 2),
        'mdd_pct': round(mdd, 2),
        'calmar': round(calmar, 3),
        'bear_sr': round(bear_sr, 4),
    }


def eval_binance_vip_fee_tiers(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Evaluate exact net performance across Binance Perpetual VIP0–VIP3 & 2x/3x stress fee tiers."""
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    ts_oos = ts[oix]

    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    l1_dw = np.sum(dw, axis=1)
    imp_base = 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)

    tiers = [
        ('VIP3_Inst_2p2bp', 0.00022, 0.8),
        ('VIP2_Mix_3p0bp', 0.00030, 1.0),
        ('VIP1_Canonical_4p0bp', 0.00040, 1.0),
        ('VIP0_Retail_5p0bp', 0.00050, 1.0),
        ('Stress_2x_8p0bp', 0.00080, 2.0),
        ('Stress_3x_12p0bp', 0.00120, 3.0),
    ]
    out: dict[str, Any] = {}
    for label, f_rate, imp_m in tiers:
        nr = gross - f_rate * l1_dw - imp_m * imp_base
        out[label] = {
            'fee_bps': round(f_rate * 1e4, 2),
            'impact_mult': float(imp_m),
            **_eval_1h_return_series(nr, ts_oos),
        }
    return out


def simulate_api_blackout_stress(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    durations_h: tuple[int, ...] = (4, 8, 24),
    n_mc: int = 200,
    outages_per_year: float = 12.0,
    seed: int = 20260808,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Simulate real exchange API outages / VPS blackouts freezing positions during live trading.

    Tests BOTH:
    1. Deterministic worst-case stress: 6x 8h blackouts triggered at the top-6 highest-volatility
       market crash episodes across OOS!
    2. 200-trial Monte Carlo random Poisson outages (12 outages/yr) of durations 4h, 8h, and 24h!
    """
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    w_clean = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    ts_oos = ts[oix]
    T_o, N = w_clean.shape

    def _run_mask(frozen_mask: np.ndarray) -> dict[str, float]:
        we = w_clean.copy()
        for k in range(1, T_o):
            if frozen_mask[k]:
                we[k] = we[k - 1]
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
        dw = np.abs(we - wp)
        nr = (
            np.sum(we * r_oos - we * f_oos, axis=1)
            - 0.0004 * np.sum(dw, axis=1)
            - 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)
        )
        return _eval_1h_return_series(nr, ts_oos)

    clean_perf = _run_mask(np.zeros(T_o, dtype=bool))

    # 1. Deterministic worst-case crash blackout: freeze for 8h starting at top-6 disjoint market vol peaks
    mkt_vr = np.median(bundle_1h.v6[prev_idx] / np.maximum(bundle_1h.vol_ref[prev_idx], 1e-4), axis=1)
    order = np.argsort(mkt_vr)[::-1]
    peaks: list[int] = []
    for idx in order:
        if all(abs(int(idx) - p) >= 168 for p in peaks):
            peaks.append(int(idx))
        if len(peaks) >= 6:
            break
    crash_mask = np.zeros(T_o, dtype=bool)
    for p in peaks:
        crash_mask[p:min(T_o, p + 8)] = True
    worst_crash_blackout = _run_mask(crash_mask)

    # 2. Monte Carlo random outages (n_mc trials per duration)
    rng = np.random.default_rng(int(seed))
    years = float(T_o) / float(BARS_PER_YEAR_1H)
    n_events = max(1, int(round(outages_per_year * years)))
    mc_results: dict[str, Any] = {}
    for dur in durations_h:
        srs, mdds = [], []
        for _ in range(int(n_mc)):
            mask = np.zeros(T_o, dtype=bool)
            starts = rng.integers(1, max(2, T_o - dur), size=n_events)
            for s in starts:
                mask[s:min(T_o, s + dur)] = True
            perf = _run_mask(mask)
            srs.append(perf['sr_1h'])
            mdds.append(perf['mdd_pct'])
        mc_results[f'blackout_{dur}h'] = {
            'duration_h': int(dur),
            'n_events_oos': int(n_events),
            'n_trials': int(n_mc),
            'sr_median': round(float(np.median(srs)), 4),
            'sr_p05_worst': round(float(np.percentile(srs, 5)), 4),
            'sr_min': round(float(np.min(srs)), 4),
            'sr_retention_p05_pct': round(100.0 * float(np.percentile(srs, 5)) / max(clean_perf['sr_1h'], 1e-6), 2),
            'mdd_median_pct': round(float(np.median(mdds)), 2),
            'mdd_p05_worst_pct': round(float(np.percentile(mdds, 5)), 2),
        }

    return {
        'clean_baseline': clean_perf,
        'worst_6x8h_crash_blackout': worst_crash_blackout,
        'worst_crash_sr_retention_pct': round(100.0 * worst_crash_blackout['sr_1h'] / max(clean_perf['sr_1h'], 1e-6), 2),
        'monte_carlo_outages': mc_results,
    }


def simulate_partial_fill_and_min_notional(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    fill_rate: float = 0.85,
    account_sizes_usd: tuple[float, ...] = (5e4, 2e5, 1e6),
    min_order_usd: float = 20.0,
    seed: int = 20260808,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Simulate realistic 85% partial fills (backlog rolled to next bar) and Binance $20 min-order quantization."""
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    w_tgt = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    ts_oos = ts[oix]
    T_o, N = w_tgt.shape

    def _eval_exec(we: np.ndarray) -> dict[str, Any]:
        wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
        dw = np.abs(we - wp)
        nr = (
            np.sum(we * r_oos - we * f_oos, axis=1)
            - 0.0004 * np.sum(dw, axis=1)
            - 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)
        )
        years = float(T_o) / float(BARS_PER_YEAR_1H)
        return {
            **_eval_1h_return_series(nr, ts_oos),
            'ann_to_x': round(float(np.sum(dw) / max(years, 1e-4)), 2),
        }

    # 1. Partial fill (85% deterministic or stochastic per coin-order, backlog rolled to next 1h bar)
    rng = np.random.default_rng(int(seed))
    w_pf = np.zeros_like(w_tgt)
    w_held = np.zeros(N, dtype=np.float64)
    for k in range(T_o):
        dw = w_tgt[k] - w_held
        if float(np.sum(np.abs(dw))) > 1e-12:
            # Uniform [fill_rate - 0.15, 1.0] random partial fill clipped in [0, 1]
            frac = np.clip(rng.uniform(max(0.1, fill_rate - 0.15), 1.0, size=N), 0.0, 1.0)
            w_held = w_held + frac * dw
        w_pf[k] = w_held
    pf_res = _eval_exec(w_pf)

    # 2. Binance $20 minimum notional order quantization across small/medium live accounts
    acct_res: dict[str, Any] = {}
    for acct in account_sizes_usd:
        min_dw = float(min_order_usd) / max(float(acct), 1.0)
        w_q = np.zeros_like(w_tgt)
        w_h = np.zeros(N, dtype=np.float64)
        for k in range(T_o):
            dw = w_tgt[k] - w_h
            # Skip micro-orders below Binance $20 min notional (unless flattening to 0)
            exec_mask = (np.abs(dw) >= min_dw) | (np.abs(w_tgt[k]) <= 1e-12)
            w_h = np.where(exec_mask, w_tgt[k], w_h)
            w_q[k] = w_h
        acct_res[f'${int(acct // 1000)}k'] = _eval_exec(w_q)

    return {
        'partial_fill_85pct': pf_res,
        'min_notional_20usd_accounts': acct_res,
    }


def eval_1h_aum_capacity_and_ceiling(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h: np.ndarray,
    *,
    aum_grid: tuple[float, ...] = (1e5, 1e6, 5e6, 1e7, 2.5e7, 5e7, 1e8),
    almgren_y: float = 0.70,
    fee_rate: float = 0.0004,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Evaluate real Binance ADV square-root capacity curve on 1h weights and find exact SR>=2.0 & SR>=1.5 AUM ceiling.

    Uses causal 4h Binance quote volume scaled to 1h liquidity (`V_1h_eff = V_4h_eff / 4`), which by
    Almgren-Chriss scale-invariance (`sigma_1h / sqrt(V_1h) == (sigma_4h/2) / (sqrt(V_4h)/2) == sigma_4h / sqrt(V_4h)`)
    gives exact apples-to-apples institutional market impact parity with 4h capacity!
    """
    # Map strictly causal 4h effective quote vol onto 1h timestamps (4h bar t0 closes at t0+4h => visible at ts_1h >= t0+3h)
    qema_4h = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)
    qeff_4h = np.maximum(np.minimum(qema_4h, np.maximum(quote_vol_4h, 1e5)), 1e5)
    exec_ts_4h = bundle_4h.timestamps + pd.Timedelta(hours=3)
    pos = np.clip(exec_ts_4h.searchsorted(bundle_1h.timestamps, side='right') - 1, 0, len(qeff_4h) - 1)
    v_1h_eff = np.maximum(qeff_4h[pos] / 4.0, 2.5e4)

    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    v_prev = v_1h_eff[prev_idx]
    ts_oos = ts[oix]

    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    fee_bar = float(fee_rate) * np.sum(dw, axis=1)
    years = float(len(oix)) / float(BARS_PER_YEAR_1H)

    def _sr_at_aum(aum: float) -> tuple[dict[str, Any], float]:
        part = (float(aum) * dw) / v_prev
        imp_mat = dw * float(almgren_y) * sig_oos * np.sqrt(part)
        imp_bar = np.sum(imp_mat, axis=1)
        nr = gross - fee_bar - imp_bar
        perf = _eval_1h_return_series(nr, ts_oos)
        coin_imp = np.sum(imp_mat, axis=0) / max(years, 1e-4) * 100.0
        wj = int(np.argmax(coin_imp))
        info = {
            'aum_usd': float(aum),
            **perf,
            'ann_impact_drag_pct': round(float(np.sum(imp_bar) / max(years, 1e-4) * 100.0), 3),
            'max_1h_part_pct': round(float(np.max(part) * 100.0), 2),
            'bottleneck_coin': bundle_1h.symbols[wj],
        }
        return info, perf['sr_1h']

    curve: dict[str, Any] = {}
    for aum in aum_grid:
        lbl = f'${aum / 1e6:g}M'
        info, _ = _sr_at_aum(aum)
        curve[lbl] = info

    # Bisection search for exact AUM ceiling where net Sharpe >= 2.0 and >= 1.5
    def _find_ceiling(target_sr: float) -> float:
        _, sr0 = _sr_at_aum(1e5)
        if sr0 < target_sr:
            return 0.0
        lo, hi = 1e5, 5e8
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            _, srm = _sr_at_aum(mid)
            if srm >= target_sr:
                lo = mid
            else:
                hi = mid
        return round(lo / 1e6, 2)

    return {
        'aum_curve': curve,
        'aum_ceiling_sr_ge_2p0_usd_m': _find_ceiling(2.0),
        'aum_ceiling_sr_ge_1p5_usd_m': _find_ceiling(1.5),
    }
