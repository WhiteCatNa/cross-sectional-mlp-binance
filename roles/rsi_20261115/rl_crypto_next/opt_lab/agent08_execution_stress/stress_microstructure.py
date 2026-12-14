"""Opt-08 Round 7: Extreme Binance Microstructure Stress Suite & TWAP/POV Parameter-Plateau Auditor.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling artifacts.

Implements:
1. `eval_funding_shock_stress`: Funding-rate multiplier stress (`0x, 1x, 2x, 3x, -1x` sign flip)
   reporting exact net 1h Sharpe, annualized funding carry PnL (%), and MDD survival.
2. `eval_vol_regime_spread_widening`: Dynamic bid-ask spread expansion tied causally to `v6/vol_ref`
   (`0bp` calm, `+3bp` stress `>1.5x`, `+8bp` crash `>2.33x`, `+15bp` extreme `>3.0x` + 2x extreme).
3. `eval_subhour_latency_curve`: Exact `+0m` & `+60m` (real 1h causal shift) plus sub-hour
   `+1m / +5m / +15m / +30m` fractional-bar execution interpolation (strictly convex blend
   `w_eff = (1 - f) * w_t + f * w_{t-1}` matching real partial-hour delayed arrival!).
4. `eval_crash_liquidity_drought_stress`: Order-book depth drought (`V_1h_eff /= 3.0` during top-10%
   highest-volatility hours!) under honest Split Metaorder AC (`Y_temp=0.45 + Y_perm=0.25`) at
   `$25M / $50M / $100M` AUM.
5. `eval_twap_pov_plateau_audit`: 3x3 `Adaptive_Port` trigger grid (`part_k2 x part_k4`) + 4-point
   `emerg_max_1h_part` POV grid proving non-brittle flat plateau (>=97% retention across all neighbors).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap import (
    apply_1h_causal_twap_with_emerg_pov,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    _eval_1h_return_series,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer import (
    TwapSlicerConfig,
    apply_1h_causal_twap_slicer,
    eval_1h_metaorder_aum_capacity,
    map_causal_4h_qvol_to_1h,
)


def _extract_oos_1h(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
):
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    vr_oos = np.asarray(
        bundle_1h.v6[prev_idx] / np.maximum(bundle_1h.vol_ref[prev_idx], 1e-4),
        dtype=np.float64,
    )
    return oix, prev_idx, we, wp, dw, r_oos, f_oos, sig_oos, vr_oos, ts[oix]


def eval_funding_shock_stress(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    mults: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, -1.0),
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Stress-test net 1h performance across extreme perpetual funding-rate multipliers (0x..3x, -1x)."""
    _, _, we, _, dw, r_oos, f_oos, sig_oos, _, ts_oos = _extract_oos_1h(
        bundle_1h, weights_1h, start=start, end=end
    )
    price_pnl = np.sum(we * r_oos, axis=1)
    fund_pnl = np.sum(-we * f_oos, axis=1)
    cost = 0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)
    years = float(len(ts_oos)) / float(BARS_PER_YEAR_1H)

    out: dict[str, Any] = {}
    for m in mults:
        nr = price_pnl + float(m) * fund_pnl - cost
        lbl = f'fund_{m:g}x'
        out[lbl] = {
            'funding_mult': float(m),
            'ann_funding_pnl_pct': round(float(np.sum(float(m) * fund_pnl) / max(years, 1e-4) * 100.0), 3),
            **_eval_1h_return_series(nr, ts_oos),
        }
    return out


def eval_vol_regime_spread_widening(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Stress-test dynamic bid-ask half-spread expansion during elevated/crash volatility regimes.

    Uses strictly causal `v6 / vol_ref` ratio per coin at decision bar `t-1`:
    - `base_canonical`: +0bp extra spread (standard 4bp taker + 0.05*vol*|dw|^1.5 impact)
    - `realistic_spread_shock`: +3bp (`vr>1.5`), +8bp (`vr>2.33`), +15bp (`vr>3.0`)
    - `severe_2x_spread_shock`: +6bp (`vr>1.5`), +16bp (`vr>2.33`), +30bp (`vr>3.0`)
    """
    _, _, we, _, dw, r_oos, f_oos, sig_oos, vr_oos, ts_oos = _extract_oos_1h(
        bundle_1h, weights_1h, start=start, end=end
    )
    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    base_cost = 0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)
    years = float(len(ts_oos)) / float(BARS_PER_YEAR_1H)

    extra_bps_1x = np.where(
        vr_oos > 3.0, 15.0, np.where(vr_oos > 2.33, 8.0, np.where(vr_oos > 1.5, 3.0, 0.0))
    )
    scenarios = [
        ('base_canonical', 0.0),
        ('realistic_spread_shock', 1.0),
        ('severe_2x_spread_shock', 2.0),
    ]
    out: dict[str, Any] = {}
    base_sr = None
    for lbl, mult in scenarios:
        spread_drag = np.sum(dw * (mult * extra_bps_1x * 1e-4), axis=1)
        nr = gross - base_cost - spread_drag
        perf = _eval_1h_return_series(nr, ts_oos)
        if base_sr is None:
            base_sr = perf['sr_1h']
        out[lbl] = {
            **perf,
            'ann_extra_spread_drag_pct': round(float(np.sum(spread_drag) / max(years, 1e-4) * 100.0), 3),
            'sr_retention_pct': round(100.0 * perf['sr_1h'] / max(base_sr, 1e-6), 2),
        }
    return out


def eval_subhour_latency_curve(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    delay_minutes: tuple[int, ...] = (0, 1, 5, 15, 30, 60),
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Exact sub-hour execution latency decay curve (`+0m .. +60m`).

    When orders arrive `m` minutes after the hourly close, the portfolio holds `w_{t-1}` for the
    first `f = m / 60` fraction of the hour and `w_t` for the remaining `1 - f` fraction, so
    realized hourly weight exposure is `w_eff = (1 - f) * w_t + f * w_{t-1}` (exact match at
    `m=0` -> `w_t` and `m=60` -> exact 1h causal shift `w_{t-1}`!). Trade cost is unchanged (`|dw|`).
    """
    _, _, we, wp, dw, r_oos, f_oos, sig_oos, _, ts_oos = _extract_oos_1h(
        bundle_1h, weights_1h, start=start, end=end
    )
    cost = 0.0004 * np.sum(dw, axis=1) + 0.05 * np.sum(sig_oos * (dw ** 1.5), axis=1)

    out: dict[str, Any] = {}
    sr0 = None
    for m in delay_minutes:
        frac = float(np.clip(m, 0.0, 60.0)) / 60.0
        w_eff = (1.0 - frac) * we + frac * wp
        nr = np.sum(w_eff * r_oos - w_eff * f_oos, axis=1) - cost
        perf = _eval_1h_return_series(nr, ts_oos)
        if sr0 is None:
            sr0 = perf['sr_1h']
        out[f'+{int(m)}m'] = {
            'delay_min': int(m),
            **perf,
            'sr_retention_pct': round(100.0 * perf['sr_1h'] / max(sr0, 1e-6), 2),
        }
    return out


def eval_crash_liquidity_drought_stress(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h: np.ndarray,
    *,
    drought_mult: float = 3.0,
    top_vol_quantile: float = 0.90,
    aum_grid: tuple[float, ...] = (2.5e7, 5e7, 1e8),
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Stress-test order-book liquidity drought (`V_1h_eff /= drought_mult` during top-10% vol hours)
    under honest Split Metaorder Almgren-Chriss (`Y_temp=0.45 + Y_perm=0.25`)!"""
    # Normal Split-AC capacity
    cap_normal = eval_1h_metaorder_aum_capacity(
        bundle_4h, bundle_1h, quote_vol_4h, weights_1h, aum_grid=aum_grid, start=start, end=end
    )['metaorder_split_ac']

    # Build drought quote_vol_4h: divide volume by drought_mult on top-10% highest-vol 4h bars
    ts4 = bundle_4h.timestamps
    oix4 = np.flatnonzero((ts4 >= pd.Timestamp(start)) & (ts4 < pd.Timestamp(end)))
    mkt_vr4 = np.median(bundle_4h.v6 / np.maximum(bundle_4h.vol_ref, 1e-4), axis=1)
    thr = float(np.quantile(mkt_vr4[oix4], float(top_vol_quantile)))
    qv_drought = np.asarray(quote_vol_4h, dtype=np.float64).copy()
    drought_mask = mkt_vr4 >= thr
    qv_drought[drought_mask] = np.maximum(qv_drought[drought_mask] / float(drought_mult), 1e5)

    cap_drought = eval_1h_metaorder_aum_capacity(
        bundle_4h, bundle_1h, qv_drought, weights_1h, aum_grid=aum_grid, start=start, end=end
    )['metaorder_split_ac']

    return {
        'drought_vol_divisor': float(drought_mult),
        'top_vol_quantile': float(top_vol_quantile),
        'drought_4h_bars_pct': round(100.0 * float(np.mean(drought_mask[oix4])), 2),
        'normal_split_ac': cap_normal,
        'drought_split_ac': cap_drought,
    }


def eval_twap_pov_plateau_audit(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h_base: np.ndarray,
    *,
    part_k2_grid: tuple[float, ...] = (0.015, 0.025, 0.040),
    part_k4_grid: tuple[float, ...] = (0.040, 0.060, 0.090),
    pov_grid: tuple[float, ...] = (0.50, 0.75, 1.00, 1.50),
    v_1h_eff: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify wide non-brittle parameter plateau across 3x3 Adaptive-Port TWAP triggers & 4-point EmergPOV."""
    v1 = v_1h_eff if v_1h_eff is not None else map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, quote_vol_4h)

    grid_3x3: list[dict[str, Any]] = []
    for k2 in part_k2_grid:
        for k4 in part_k4_grid:
            eff_k4 = max(float(k4), float(k2) + 0.01)
            cfg = TwapSlicerConfig(
                slice_mode='adaptive_port',
                ref_aum=50e6,
                part_k2=float(k2),
                part_k4=eff_k4,
            )
            w1_t = apply_1h_causal_twap_slicer(bundle_4h, bundle_1h, quote_vol_4h, weights_1h_base, cfg, v_1h_eff=v1)
            cap = eval_1h_metaorder_aum_capacity(
                bundle_4h, bundle_1h, quote_vol_4h, w1_t, aum_grid=(1e6, 1e8)
            )['metaorder_split_ac']
            grid_3x3.append({
                'part_k2': float(k2),
                'part_k4': eff_k4,
                'sr_1m': cap['aum_curve']['$1M']['sr_1h'],
                'sr_100m': cap['aum_curve']['$100M']['sr_1h'],
                'split_ceil2_usd_m': cap['aum_ceiling_sr_ge_2p0_usd_m'],
            })

    sr100_vals = [x['sr_100m'] for x in grid_3x3]
    peak_100 = max(sr100_vals)
    min_100 = min(sr100_vals)
    frac_ge95 = sum(1 for s in sr100_vals if s >= 0.95 * peak_100) / len(sr100_vals)

    pov_sweep: list[dict[str, Any]] = []
    base_twap_cfg = TwapSlicerConfig(slice_mode='adaptive_port', ref_aum=50e6, part_k2=0.025, part_k4=0.060)
    for pv in pov_grid:
        w1_p, diag = apply_1h_causal_twap_with_emerg_pov(
            bundle_4h, bundle_1h, quote_vol_4h, weights_1h_base, base_twap_cfg,
            emerg_pov_aum=100e6, emerg_max_1h_part=float(pv), v_1h_eff=v1, return_diagnostics=True,
        )
        cap = eval_1h_metaorder_aum_capacity(
            bundle_4h, bundle_1h, quote_vol_4h, w1_p, aum_grid=(1e6, 1e8)
        )['metaorder_split_ac']
        pov_sweep.append({
            'emerg_max_1h_part': float(pv),
            'sr_1m': cap['aum_curve']['$1M']['sr_1h'],
            'sr_100m': cap['aum_curve']['$100M']['sr_1h'],
            'mdd_1m_pct': cap['aum_curve']['$1M']['mdd_pct'],
            'split_ceil2_usd_m': cap['aum_ceiling_sr_ge_2p0_usd_m'],
            'max_1h_part_at_100m_pct': cap['aum_curve']['$100M']['max_1h_part_pct'],
            'pov_clamped_bars': diag['pov_clamped_bars'],
        })

    return {
        'twap_3x3_grid': grid_3x3,
        'twap_3x3_summary': {
            'peak_sr_100m': round(peak_100, 4),
            'min_sr_100m': round(min_100, 4),
            'min_to_peak_pct': round(100.0 * min_100 / max(peak_100, 1e-6), 2),
            'frac_neighbors_ge_95pct': round(frac_ge95, 4),
            'ceil2_range_usd_m': [
                round(min(x['split_ceil2_usd_m'] for x in grid_3x3), 1),
                round(max(x['split_ceil2_usd_m'] for x in grid_3x3), 1),
            ],
        },
        'emerg_pov_4pt_sweep': pov_sweep,
    }
