"""Opt-08 Round 5: 1h Sub-Bar Causal TWAP / Child-Order Slicer & Metaorder Capacity Engine.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Read-only on frozen `<= 2026-09-01` bundles and sibling artifacts.

Implements:
1. `TwapSlicerConfig` & `apply_1h_causal_twap_slicer`:
   Splits 4h parent rebalance transitions on the 1h grid into `K in {1, 2, 4}` hourly child slices
   with:
   - `slice_mode='none'`: 1-shot baseline (`K=1`).
   - `slice_mode='fixed'`: uniform `K in {2, 4}` convex TWAP across all coins (zero C0 net drift).
   - `slice_mode='adaptive_port'`: causal liquidity-triggered portfolio-convex TWAP
     (`K=1` when max coin 1h participation < `part_k2`, `K=2` in `[part_k2, part_k4)`, `K=4` >= `part_k4`).
   - `slice_mode='adaptive_coin'`: causal coin-wise liquidity-triggered TWAP (liquid coins `K=1`,
     illiquid bottlenecks `ATOM`/`XLM`/`ETC` sliced `K=2/4`, heavy-side C0 projected).
   - Immediate `K=1` bypass on emergency portfolio gross cuts (`g_tgt < 0.90 * g_prev`, e.g.,
     `Opt-02` 1h flash-crash brake) and intraday de-risking cuts.
   - Strict `bars_left = 4 - ((hour - 3) % 4)` cap so every parent order completes before the next 4h bar.
   - Exact `0.00e+00` prefix causality, `0.00e+00` FP32 sign-odd equivariance, `<1e-5` coin-perm, Hard C0!
2. `eval_1h_metaorder_aum_capacity`:
   Honest dual Almgren-Chriss capacity audit comparing:
   - Model A (Canonical 1h Bar-Level Temporary AC: `Y_temp=0.70, Y_perm=0.00`)
   - Model B (Realistic 65% Temporary + 35% Permanent Metaorder AC: `Y_temp=0.45` per child slice
     + `Y_perm=0.25` on net 4h parent metaorder — EXACTLY equal to Model A at `K=1`, immune to
     permanent-impact gaming under TWAP!).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt import (
    compute_causal_ewma_pos,
    project_c0_strict,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.live_exec_sim import (
    _eval_1h_return_series,
)


@dataclass(frozen=True)
class TwapSlicerConfig:
    """Strictly causal 1h sub-bar TWAP child-order slicer configuration."""

    slice_mode: str = 'adaptive_port'  # 'none', 'fixed', 'adaptive_port', 'adaptive_coin'
    fixed_k: int = 2
    ref_aum: float = 50e6
    part_k2: float = 0.025
    part_k4: float = 0.060
    emergency_gross_ratio: float = 0.90
    allow_intraday_derisk_immediate: bool = True
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    net_proj_mode: str = 'heavy_side'


LOCKED_ADAPTIVE_TWAP_PORT_CFG = TwapSlicerConfig(
    slice_mode='adaptive_port',
    ref_aum=50e6,
    part_k2=0.025,
    part_k4=0.060,
    emergency_gross_ratio=0.90,
    allow_intraday_derisk_immediate=True,
    max_coin=0.18,
    max_gross=2.0,
    max_net=0.05,
    net_proj_mode='heavy_side',
)

LOCKED_ADAPTIVE_TWAP_COIN_CFG = TwapSlicerConfig(
    slice_mode='adaptive_coin',
    ref_aum=50e6,
    part_k2=0.025,
    part_k4=0.060,
    emergency_gross_ratio=0.90,
    allow_intraday_derisk_immediate=True,
    max_coin=0.18,
    max_gross=2.0,
    max_net=0.05,
    net_proj_mode='heavy_side',
)


def map_causal_4h_qvol_to_1h(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    *,
    span: int = 6,
    floor_4h: float = 1e5,
) -> np.ndarray:
    """Map strictly causal 4h effective Binance quote volume onto the 1h grid (`V_1h_eff = V_4h_eff / 4`).

    A 4h bar opening at `t0` closes at `t0 + 4h`, so its volume is strictly observable starting
    at the 1h bar `ts_1h >= t0 + 3h` (which also closes at `t0 + 4h`). Zero lookahead!
    """
    qema_4h = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=span, floor=floor_4h)
    qeff_4h = np.maximum(np.minimum(qema_4h, np.maximum(quote_vol_4h, floor_4h)), floor_4h)
    exec_ts_4h = bundle_4h.timestamps + pd.Timedelta(hours=3)
    pos = np.clip(exec_ts_4h.searchsorted(bundle_1h.timestamps, side='right') - 1, 0, len(qeff_4h) - 1)
    return np.maximum(qeff_4h[pos] / 4.0, floor_4h / 4.0).astype(np.float64)


def apply_1h_causal_twap_slicer(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h_target: np.ndarray,
    cfg: TwapSlicerConfig = LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    *,
    v_1h_eff: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Apply strictly causal 1h sub-bar TWAP child-order slicing with emergency risk-cut bypass.

    Guarantees:
    - Exact `0.00e+00` prefix causality
    - Exact `0.00e+00` FP32 sign-odd equivariance (`w(-X) == -w(X)`)
    - `<1e-5` coin-permutation equivariance
    - Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`, dead == 0)
    """
    w_in = np.asarray(weights_1h_target, dtype=np.float32)
    T1, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    hrs = bundle_1h.timestamps.hour.to_numpy(dtype=np.int32)
    v1 = v_1h_eff if v_1h_eff is not None else map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, quote_vol_4h)

    out = np.zeros((T1, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    anchor_w = np.zeros(N, dtype=np.float64)
    parent_tgt = np.zeros(N, dtype=np.float64)
    k_slices = np.ones(N, dtype=np.int32)
    step_done = np.ones(N, dtype=np.int32)

    n_parent_events = 0
    n_emergency_bypasses = 0
    k_hist = {1: 0, 2: 0, 3: 0, 4: 0}
    c0_trigger_bars = 0

    mode = str(cfg.slice_mode)
    if mode not in ('none', 'fixed', 'adaptive_port', 'adaptive_coin'):
        raise ValueError(f'Unknown slice_mode={mode!r}')

    for t in range(T1):
        al_t = alive[t]
        wt = np.where(al_t, w_in[t].astype(np.float64), 0.0)
        w_prev = np.where(al_t, w_prev, 0.0)
        anchor_w = np.where(al_t, anchor_w, 0.0)
        parent_tgt = np.where(al_t, parent_tgt, 0.0)

        g_tgt = float(np.sum(np.abs(wt)))
        if g_tgt <= 1e-12:
            w_prev.fill(0.0)
            anchor_w.fill(0.0)
            parent_tgt.fill(0.0)
            k_slices.fill(1)
            step_done.fill(1)
            continue

        g_prev = float(np.sum(np.abs(w_prev)))
        hr = int(hrs[t])
        bars_left = 4 - ((hr - 3) % 4)  # 4 at 03/07/11/15/19/23, 3 at 00/04/..., 2 at 01/..., 1 at 02/...

        is_gross_emerg = (g_prev > 1e-6) and (g_tgt < float(cfg.emergency_gross_ratio) * g_prev)
        if mode == 'none' or is_gross_emerg:
            if is_gross_emerg:
                n_emergency_bypasses += 1
            w_raw = wt.copy()
            anchor_w = wt.copy()
            parent_tgt = wt.copy()
            k_slices.fill(1)
            step_done.fill(1)
        elif mode in ('fixed', 'adaptive_port'):
            changed = bool(np.any(np.abs(wt - parent_tgt) > 1e-7))
            if changed:
                n_parent_events += 1
                is_intraday_derisk = (
                    bool(cfg.allow_intraday_derisk_immediate)
                    and (hr % 4 != 3)
                    and (g_tgt < g_prev - 1e-7)
                )
                if is_intraday_derisk:
                    k_bar = 1
                    n_emergency_bypasses += 1
                elif mode == 'fixed':
                    k_bar = max(1, min(int(cfg.fixed_k), bars_left))
                else:
                    dw_abs = np.abs(wt - w_prev)
                    part = (float(cfg.ref_aum) * dw_abs) / np.maximum(v1[t], 2.5e4)
                    max_part = float(np.max(part))
                    if max_part >= float(cfg.part_k4):
                        k_des = 4
                    elif max_part >= float(cfg.part_k2):
                        k_des = 2
                    else:
                        k_des = 1
                    k_bar = max(1, min(k_des, bars_left))
                k_hist[k_bar] = k_hist.get(k_bar, 0) + 1
                anchor_w = w_prev.copy()
                parent_tgt = wt.copy()
                k_slices.fill(k_bar)
                step_done.fill(1)
                if k_bar == 1:
                    w_raw = parent_tgt.copy()
                else:
                    w_raw = anchor_w + (1.0 / float(k_bar)) * (parent_tgt - anchor_w)
            else:
                if int(step_done[0]) < int(k_slices[0]):
                    step_done += 1
                    if int(step_done[0]) >= int(k_slices[0]):
                        w_raw = parent_tgt.copy()
                    else:
                        frac = float(step_done[0]) / float(k_slices[0])
                        w_raw = anchor_w + frac * (parent_tgt - anchor_w)
                else:
                    w_raw = wt.copy()
        else:
            # Coin-wise adaptive TWAP: liquid coins K=1, bottleneck coins K=2/4
            changed_mask = np.abs(wt - parent_tgt) > 1e-7
            if bool(np.any(changed_mask)):
                n_parent_events += 1
            w_raw = np.empty(N, dtype=np.float64)
            dw_abs = np.abs(wt - w_prev)
            part = (float(cfg.ref_aum) * dw_abs) / np.maximum(v1[t], 2.5e4)
            for i in range(N):
                if changed_mask[i]:
                    is_coin_derisk = (
                        bool(cfg.allow_intraday_derisk_immediate)
                        and (hr % 4 != 3)
                        and (abs(wt[i]) < 0.85 * abs(w_prev[i]))
                    )
                    if is_coin_derisk:
                        ki = 1
                    elif part[i] >= float(cfg.part_k4):
                        ki = max(1, min(4, bars_left))
                    elif part[i] >= float(cfg.part_k2):
                        ki = max(1, min(2, bars_left))
                    else:
                        ki = 1
                    k_hist[ki] = k_hist.get(ki, 0) + 1
                    anchor_w[i] = w_prev[i]
                    parent_tgt[i] = wt[i]
                    k_slices[i] = ki
                    step_done[i] = 1
                    if ki == 1:
                        w_raw[i] = parent_tgt[i]
                    else:
                        w_raw[i] = anchor_w[i] + (1.0 / float(ki)) * (parent_tgt[i] - anchor_w[i])
                else:
                    if int(step_done[i]) < int(k_slices[i]):
                        step_done[i] += 1
                        if int(step_done[i]) >= int(k_slices[i]):
                            w_raw[i] = parent_tgt[i]
                        else:
                            frac = float(step_done[i]) / float(k_slices[i])
                            w_raw[i] = anchor_w[i] + frac * (parent_tgt[i] - anchor_w[i])
                    else:
                        w_raw[i] = wt[i]

        # Enforce strict Hard C0 (heavy_side preserves exact FP32 sign-odd equivariance)
        net_before = abs(float(np.sum(w_raw)))
        if net_before > float(cfg.max_net) + 1e-9:
            c0_trigger_bars += 1
        w_proj = project_c0_strict(
            w_raw,
            al_t,
            max_coin=float(cfg.max_coin),
            max_gross=float(cfg.max_gross),
            max_net=float(cfg.max_net),
            net_proj_mode=str(cfg.net_proj_mode),
        )
        w32 = w_proj.astype(np.float32)
        out[t] = w32
        w_prev = w32.astype(np.float64)

    if return_diagnostics:
        diag = {
            'slice_mode': mode,
            'n_parent_events': int(n_parent_events),
            'n_emergency_bypasses': int(n_emergency_bypasses),
            'k_histogram': {str(k): int(v) for k, v in sorted(k_hist.items()) if v > 0},
            'c0_net_proj_bars': int(c0_trigger_bars),
        }
        return out, diag
    return out


def verify_twap_slicer_invariants(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h_target: np.ndarray,
    cfg: TwapSlicerConfig = LOCKED_ADAPTIVE_TWAP_PORT_CFG,
    *,
    start: str = '2024-01-01',
) -> dict[str, Any]:
    """Verify 0.00e+00 prefix causality, 0.00e+00 FP32 sign-odd, <1e-5 coin-perm, and Hard C0."""
    oos4 = int(bundle_4h.timestamps.searchsorted(pd.Timestamp(start), side='left'))
    s4_0 = max(0, oos4 - 40)
    s4_1 = min(len(bundle_4h.timestamps), oos4 + 300)
    cut4 = 180

    t0_ts = bundle_4h.timestamps[s4_0]
    t1_ts = bundle_4h.timestamps[s4_1 - 1] + pd.Timedelta(hours=3)
    s1_0 = int(bundle_1h.timestamps.searchsorted(t0_ts, side='left'))
    s1_1 = int(bundle_1h.timestamps.searchsorted(t1_ts, side='right'))
    cut1_ts = bundle_4h.timestamps[s4_0 + cut4] + pd.Timedelta(hours=3)
    cut1 = int(bundle_1h.timestamps[s1_0:s1_1].searchsorted(cut1_ts, side='left'))

    sub_b4 = dataclasses.replace(
        bundle_4h,
        timestamps=bundle_4h.timestamps[s4_0:s4_1],
        alive=bundle_4h.alive[s4_0:s4_1].copy(),
    )
    sub_b1 = dataclasses.replace(
        bundle_1h,
        timestamps=bundle_1h.timestamps[s1_0:s1_1],
        alive=bundle_1h.alive[s1_0:s1_1].copy(),
    )
    sub_qv = quote_vol_4h[s4_0:s4_1].copy()
    sub_w1 = weights_1h_target[s1_0:s1_1].copy()

    # 1. Clean
    w_clean = apply_1h_causal_twap_slicer(sub_b4, sub_b1, sub_qv, sub_w1, cfg)

    # 2. Prefix causality (corrupt strictly after cut4 / cut1)
    sub_qv_p = sub_qv.copy()
    sub_qv_p[cut4 + 1:] *= 0.02
    sub_w1_p = sub_w1.copy()
    sub_w1_p[cut1 + 1:] = -2.0 * sub_w1_p[cut1 + 1:] + 0.05
    w_poison = apply_1h_causal_twap_slicer(sub_b4, sub_b1, sub_qv_p, sub_w1_p, cfg)
    causal_err = float(np.max(np.abs(w_clean[:cut1 + 1] - w_poison[:cut1 + 1])))

    # 3. Exact FP32 sign-odd equivariance
    w_flip = apply_1h_causal_twap_slicer(sub_b4, sub_b1, sub_qv, (-sub_w1).astype(np.float32), cfg)
    sign_odd_err = float(np.max(np.abs(w_clean + w_flip)))

    # 4. Coin-permutation equivariance
    N = sub_w1.shape[1]
    perm = np.array([11, 2, 14, 0, 9, 5, 15, 3, 12, 1, 8, 6, 13, 4, 10, 7][:N], dtype=np.int64)
    inv_perm = np.argsort(perm)
    sub_b4_pm = dataclasses.replace(sub_b4, alive=sub_b4.alive[:, perm].copy())
    sub_b1_pm = dataclasses.replace(sub_b1, alive=sub_b1.alive[:, perm].copy())
    w_perm = apply_1h_causal_twap_slicer(sub_b4_pm, sub_b1_pm, sub_qv[:, perm], sub_w1[:, perm], cfg)
    perm_err = float(np.max(np.abs(w_clean - w_perm[:, inv_perm])))

    # 5. Full-series Hard C0
    w_full = apply_1h_causal_twap_slicer(bundle_4h, bundle_1h, quote_vol_4h, weights_1h_target, cfg)
    dead_max = float(np.max(np.abs(w_full[~bundle_1h.alive]))) if np.any(~bundle_1h.alive) else 0.0
    pre_oos_max = float(np.max(np.abs(w_full[bundle_1h.timestamps < pd.Timestamp(start)])))
    max_coin = float(np.max(np.abs(w_full)))
    max_gross = float(np.max(np.sum(np.abs(w_full), axis=1)))
    max_abs_net = float(np.max(np.abs(np.sum(w_full, axis=1))))

    passed = (
        causal_err == 0.0
        and sign_odd_err == 0.0
        and perm_err < 1e-5
        and dead_max == 0.0
        and pre_oos_max == 0.0
        and max_coin <= cfg.max_coin + 1e-6
        and max_gross <= cfg.max_gross + 1e-6
        and max_abs_net <= cfg.max_net + 1e-5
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


def eval_1h_metaorder_aum_capacity(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_1h: np.ndarray,
    *,
    aum_grid: tuple[float, ...] = (1e6, 2.5e7, 5e7, 1e8, 1.5e8),
    y_total: float = 0.70,
    y_temp: float = 0.45,
    y_perm: float = 0.25,
    fee_rate: float = 0.0004,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Dual Almgren-Chriss AUM capacity benchmark:

    1. `bar_level_ac` (`Y_temp=0.70, Y_perm=0.00`): canonical 1h bar-level AC (exact parity with R4).
    2. `metaorder_split_ac` (`Y_temp=0.45` per 1h child slice + `Y_perm=0.25` on net 4h parent
       metaorder `[hour%4==3 .. +3h]`): strictly prevents permanent-impact gaming under TWAP!
       Note: when all trading happens at `hour%4==3` (`K=1`), `metaorder_split_ac == bar_level_ac`
       EXACTLY (`0.45 + 0.25 == 0.70`).
    """
    v_1h_eff = map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, quote_vol_4h)
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)

    we = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_1h = np.abs(we - wp)

    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    v_prev = v_1h_eff[prev_idx]
    ts_oos = ts[oix]
    T_o, N = we.shape
    years = float(T_o) / float(BARS_PER_YEAR_1H)

    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    fee_bar = float(fee_rate) * np.sum(dw_1h, axis=1)
    ann_to_x = float(np.sum(dw_1h) / max(years, 1e-4))

    # Build exact 4h parent-cycle metaorder displacement aligned to decision bars (prev_idx hour % 4 == 3)
    prev_hrs = ts[prev_idx].hour.to_numpy(dtype=np.int32)
    cycle_starts = np.flatnonzero(prev_hrs % 4 == 3)
    if len(cycle_starts) == 0 or cycle_starts[0] != 0:
        cycle_starts = np.concatenate([[0], cycle_starts])

    # Precompute per-bar normalized permanent-impact unit factor (scaled by sqrt(AUM) at eval time!)
    # At cycle c spanning [s0, s1), net parent displacement is dw_parent = |we[s1-1] - wp[s0]|,
    # anchored to (sig_oos[s0], v_prev[s0]) so K=1 matches bar-level AC bit-for-bit!
    perm_unit_bar = np.zeros(T_o, dtype=np.float64)
    for ci, s0 in enumerate(cycle_starts):
        s1 = int(cycle_starts[ci + 1]) if ci + 1 < len(cycle_starts) else T_o
        dw_parent = np.abs(we[s1 - 1] - wp[s0])
        # Charge permanent impact at s0 (same bar where K=1 pays it)
        perm_unit_bar[s0] = float(
            np.sum(dw_parent * float(y_perm) * sig_oos[s0] * np.sqrt(dw_parent / v_prev[s0]))
        )

    # Precompute bar-level temporary-impact unit factor (scaled by sqrt(AUM))
    temp_unit_mat = dw_1h * sig_oos * np.sqrt(dw_1h / v_prev)
    temp_unit_bar = np.sum(temp_unit_mat, axis=1)

    def _eval_model(aum: float, model_kind: str) -> tuple[dict[str, Any], float]:
        rt_aum = math.sqrt(float(aum))
        if model_kind == 'bar_level_ac':
            imp_bar = float(y_total) * rt_aum * temp_unit_bar
        else:
            imp_bar = float(y_temp) * rt_aum * temp_unit_bar + rt_aum * perm_unit_bar
        nr = gross - fee_bar - imp_bar
        perf = _eval_1h_return_series(nr, ts_oos)
        part = (float(aum) * dw_1h) / v_prev
        info = {
            'aum_usd': float(aum),
            **perf,
            'ann_impact_drag_pct': round(float(np.sum(imp_bar) / max(years, 1e-4) * 100.0), 3),
            'max_1h_part_pct': round(float(np.max(part) * 100.0), 2),
        }
        return info, perf['sr_1h']

    def _find_ceiling(model_kind: str, target_sr: float) -> float:
        _, sr0 = _eval_model(1e5, model_kind)
        if sr0 < target_sr:
            return 0.0
        lo, hi = 1e5, 1e9
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            _, srm = _eval_model(mid, model_kind)
            if srm >= target_sr:
                lo = mid
            else:
                hi = mid
        return round(lo / 1e6, 2)

    out: dict[str, Any] = {'ann_to_x': round(ann_to_x, 2)}
    for mk in ('bar_level_ac', 'metaorder_split_ac'):
        curve = {}
        for aum in aum_grid:
            lbl = f'${aum / 1e6:g}M'
            info, _ = _eval_model(aum, mk)
            curve[lbl] = info
        out[mk] = {
            'aum_curve': curve,
            'aum_ceiling_sr_ge_2p0_usd_m': _find_ceiling(mk, 2.0),
            'aum_ceiling_sr_ge_1p5_usd_m': _find_ceiling(mk, 1.5),
        }
    return out
