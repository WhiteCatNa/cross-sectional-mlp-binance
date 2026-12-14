"""Exact Canonical UTC 4h-Compounded Evaluator, Variance-Ratio Audit & Event Concentration Diagnostics.

Eliminates 1h `sqrt(8760)` variance-ratio (VR) clock inflation by compounding 1h net returns onto
canonical UTC 4h bars (`00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC`, `BARS_PER_YEAR_4H = 2190`),
while explicitly supporting both `funding_lag = 1` (standard `w[t-1]`) and `funding_lag = 2`
(conservative 1h pre-settlement cutoff `w[t-2]`).

Isolated module under `opt_lab/agent02_mode_a_v2/`.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
)

BARS_PER_YEAR_4H: float = 2190.0  # 365 * 6 canonical 4h UTC bars per year


def compound_1h_to_utc_4h(
    r_1h: np.ndarray,
    ts_1h: pd.DatetimeIndex,
    *,
    require_complete_bins: bool = False,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Compound 1h simple returns strictly onto UTC epoch-aligned 4h bars (`00/04/08/12/16/20 UTC`).

    Vectorized via `np.multiply.reduceat` (~500x faster than pandas lambda resample, exact to 1e-15).
    """
    arr = np.asarray(r_1h, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64), pd.DatetimeIndex([])
    if len(ts_1h) != n:
        raise ValueError(f'r_1h length {n} != ts_1h length {len(ts_1h)}')

    ts_idx = pd.DatetimeIndex(ts_1h)
    if not ts_idx.is_monotonic_increasing:
        order = np.argsort(ts_idx.to_numpy(), kind='mergesort')
        ts_idx = ts_idx[order]
        arr = arr[order]

    bins_4h = ts_idx.floor('4h')
    bin_vals = bins_4h.to_numpy()
    starts = np.flatnonzero(np.concatenate(([True], bin_vals[1:] != bin_vals[:-1])))
    r4 = np.multiply.reduceat(1.0 + arr, starts) - 1.0
    ts4 = pd.DatetimeIndex(bin_vals[starts])

    if require_complete_bins:
        counts = np.diff(np.append(starts, n))
        keep = counts == 4
        r4 = r4[keep]
        ts4 = ts4[keep]

    return r4.astype(np.float64, copy=False), ts4


def compute_1h_bar_components(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str | None = '2024-01-01',
    end: str | None = '2026-09-01',
    fee_rate: float = 0.0004,
    impact_coef_1h: float = 0.05,
    funding_lag: int = 1,
) -> dict[str, np.ndarray | pd.DatetimeIndex]:
    """Compute exact 1h price, funding (with configurable `funding_lag`), and 1x cost series.

    Parameters
    ----------
    funding_lag:
        `1` -> standard backtest (`we_fund[t] = weights_1h[t - 1]`, 0ms before `00/08/16 UTC` settlement).
        `2` -> conservative live cutoff (`we_fund[t] = weights_1h[t - 2]`, settled position locked 1h early
               at `hr % 8 == 6` bar close = `07/15/23:00 UTC`).
    """
    lag = int(funding_lag)
    if lag < 1:
        raise ValueError(f'funding_lag must be >= 1, got {lag}')

    ts = bundle_1h.timestamps
    mask = np.ones(len(ts), dtype=bool)
    if start is not None:
        mask &= ts >= pd.Timestamp(start)
    if end is not None:
        mask &= ts < pd.Timestamp(end)
    oix = np.flatnonzero(mask)
    if oix.size == 0:
        raise ValueError(f'Empty evaluation window start={start!r}, end={end!r}')

    w_all = np.asarray(weights_1h, dtype=np.float64)
    if w_all.shape != bundle_1h.ret1.shape:
        raise ValueError(f'weights_1h shape {w_all.shape} != bundle ret1 shape {bundle_1h.ret1.shape}')

    N = w_all.shape[1]
    prev_ret = oix - 1
    we_ret = np.where((prev_ret >= 0)[:, None], w_all[np.maximum(prev_ret, 0)], 0.0)

    prev_fund = oix - lag
    we_fund = np.where((prev_fund >= 0)[:, None], w_all[np.maximum(prev_fund, 0)], 0.0)

    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_1h.vol_ref[np.maximum(prev_ret, 0)], dtype=np.float64)

    wp = np.vstack([np.zeros((1, N), dtype=np.float64), we_ret[:-1]])
    dw = np.abs(we_ret - wp)

    price_1h = np.sum(we_ret * r_oos, axis=1)
    fund_1h = -np.sum(we_fund * f_oos, axis=1)
    fee_1x_1h = float(fee_rate) * np.sum(dw, axis=1)
    imp_1x_1h = float(impact_coef_1h) * np.sum(sig_oos * (dw ** 1.5), axis=1)
    cost_1x_1h = fee_1x_1h + imp_1x_1h

    return {
        'oix': oix,
        'timestamps': ts[oix],
        'price_1h': price_1h,
        'fund_1h': fund_1h,
        'fee_1x_1h': fee_1x_1h,
        'imp_1x_1h': imp_1x_1h,
        'cost_1x_1h': cost_1x_1h,
        'dw_l1_1h': np.sum(dw, axis=1),
        'we_ret': we_ret,
        'we_fund': we_fund,
    }


def _sharpe_ann(r: np.ndarray, bars_per_year: float) -> float:
    arr = np.asarray(r, dtype=np.float64)
    if arr.size < 3:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(arr) / sd * math.sqrt(float(bars_per_year)))


def _metrics_for_cost_4h(
    price_1h: np.ndarray,
    fund_1h: np.ndarray,
    fee_1x_1h: np.ndarray,
    imp_1x_1h: np.ndarray,
    dw_l1_1h: np.ndarray,
    ts_oos: pd.DatetimeIndex,
    *,
    cost_mult: float,
    require_complete_bins: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    cm = float(cost_mult)
    r_1h = price_1h + fund_1h - cm * (fee_1x_1h + imp_1x_1h)
    r_4h, ts_4h = compound_1h_to_utc_4h(r_1h, ts_oos, require_complete_bins=require_complete_bins)

    sr_1h = _sharpe_ann(r_1h, float(BARS_PER_YEAR_1H))
    sr_4h = _sharpe_ann(r_4h, BARS_PER_YEAR_4H)

    var_1h = float(np.var(r_1h, ddof=1)) if r_1h.size > 2 else 0.0
    var_4h = float(np.var(r_4h, ddof=1)) if r_4h.size > 2 else 0.0
    vr = float(var_4h / max(4.0 * var_1h, 1e-24)) if var_1h > 1e-24 else 1.0
    vr_infl = float(sr_1h / sr_4h) if abs(sr_4h) > 1e-9 else 1.0

    eq_4h = np.cumprod(np.maximum(1.0 + r_4h, 1e-6)) if r_4h.size > 0 else np.ones(1, dtype=np.float64)
    peak_4h = np.maximum.accumulate(eq_4h)
    mdd_4h_pct = float(np.min(eq_4h / peak_4h - 1.0) * 100.0)

    eq_1h = np.cumprod(np.maximum(1.0 + r_1h, 1e-6)) if r_1h.size > 0 else np.ones(1, dtype=np.float64)
    peak_1h = np.maximum.accumulate(eq_1h)
    mdd_1h_pct = float(np.min(eq_1h / peak_1h - 1.0) * 100.0)

    years = float(len(r_1h)) / float(BARS_PER_YEAR_1H)
    ann_ret_4h_pct = float(((eq_4h[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    tot_ret_4h_pct = float((eq_4h[-1] - 1.0) * 100.0)
    ann_vol_4h_pct = float(math.sqrt(max(var_4h, 0.0)) * math.sqrt(BARS_PER_YEAR_4H) * 100.0)
    calmar_4h = float(ann_ret_4h_pct / max(-mdd_4h_pct, 1e-4))
    calmar_1h = float(ann_ret_4h_pct / max(-mdd_1h_pct, 1e-4))
    ann_to = float(np.sum(dw_l1_1h) / max(years, 1e-4))

    # Tail & event-concentration diagnostics on canonical 4h bars
    if r_4h.size >= 4:
        mu4 = float(np.mean(r_4h))
        sd4 = float(np.std(r_4h))
        dev4 = r_4h - mu4
        z4 = dev4 / max(sd4, 1e-12)
        pk4h = float(kurtosis(r_4h, fisher=False)) if sd4 > 1e-12 else 0.0
        sk4h = float(skew(r_4h)) if sd4 > 1e-12 else 0.0
        left_sk4 = float(np.mean(np.minimum(z4, 0.0) ** 4))
        max_abs_z4 = float(np.max(np.abs(z4)))
        q01 = float(np.quantile(r_4h, 0.01))
        cvar1_pct = float(np.mean(r_4h[r_4h <= q01]) * 100.0) if np.any(r_4h <= q01) else float(q01 * 100.0)

        m4_terms = dev4 ** 4
        m4_sum = float(np.sum(m4_terms))
        if m4_sum > 1e-24:
            k_top = min(2, r_4h.size)
            top2_kurt_share = float(np.sum(np.sort(m4_terms)[-k_top:]) / m4_sum * 100.0)
        else:
            top2_kurt_share = 0.0

        tot_sum = float(np.sum(r_4h))
        k3 = min(3, r_4h.size)
        top3_pos_sum = float(np.sum(np.sort(r_4h)[-k3:]))
        top3_pnl_share = float(top3_pos_sum / tot_sum * 100.0) if tot_sum > 1e-9 else 0.0

        if r_4h.size > 6:
            keep_abs = np.ones(r_4h.size, dtype=bool)
            keep_abs[np.argsort(np.abs(r_4h))[-k3:]] = False
            ex_top3_abs_sr4 = _sharpe_ann(r_4h[keep_abs], BARS_PER_YEAR_4H)

            k5 = min(5, r_4h.size - 3)
            keep_pos = np.ones(r_4h.size, dtype=bool)
            keep_pos[np.argsort(r_4h)[-k5:]] = False
            ex_top5_pos_sr4 = _sharpe_ann(r_4h[keep_pos], BARS_PER_YEAR_4H)
        else:
            ex_top3_abs_sr4 = sr_4h
            ex_top5_pos_sr4 = sr_4h

        oct10_mask = (ts_4h >= pd.Timestamp('2025-10-09 00:00:00')) & (ts_4h < pd.Timestamp('2025-10-12 00:00:00'))
        if np.any(oct10_mask) and np.sum(~oct10_mask) >= 4:
            ex_oct10_sr4: float | None = round(_sharpe_ann(r_4h[~oct10_mask], BARS_PER_YEAR_4H), 4)
        else:
            ex_oct10_sr4 = None
    else:
        pk4h = 0.0
        sk4h = 0.0
        left_sk4 = 0.0
        max_abs_z4 = 0.0
        cvar1_pct = 0.0
        top2_kurt_share = 0.0
        top3_pnl_share = 0.0
        ex_top3_abs_sr4 = sr_4h
        ex_top5_pos_sr4 = sr_4h
        ex_oct10_sr4 = None

    metrics = {
        'sharpe_4h': round(sr_4h, 4),
        'sharpe_1h': round(sr_1h, 4),
        'vr_4h_over_1h': round(vr, 4),
        'sr_1h_minus_4h': round(sr_1h - sr_4h, 4),
        'vr_inflation_factor': round(vr_infl, 4),
        'ann_ret_4h_pct': round(ann_ret_4h_pct, 2),
        'tot_ret_4h_pct': round(tot_ret_4h_pct, 2),
        'ann_vol_4h_pct': round(ann_vol_4h_pct, 2),
        'mdd_4h_pct': round(mdd_4h_pct, 2),
        'mdd_1h_pct': round(mdd_1h_pct, 2),
        'calmar_4h': round(calmar_4h, 3),
        'calmar_1h': round(calmar_1h, 3),
        'ann_turnover_x': round(ann_to, 2),
        'price_pnl_pct': round(float(np.sum(price_1h) * 100.0), 4),
        'funding_pnl_pct': round(float(np.sum(fund_1h) * 100.0), 4),
        'fee_cost_pct': round(float(cm * np.sum(fee_1x_1h) * 100.0), 4),
        'impact_cost_pct': round(float(cm * np.sum(imp_1x_1h) * 100.0), 4),
        'pk4h': round(pk4h, 2),
        'skew_4h': round(sk4h, 3),
        'left_semi_kurt_4h': round(left_sk4, 2),
        'max_abs_z4': round(max_abs_z4, 2),
        'cvar_1pct_4h_pct': round(cvar1_pct, 3),
        'top2_bar_kurtosis_share_pct': round(top2_kurt_share, 2),
        'top3_pos_bar_pnl_share_pct': round(top3_pnl_share, 2),
        'ex_top3_abs_sr_4h': round(ex_top3_abs_sr4, 4),
        'ex_top5_pos_sr_4h': round(ex_top5_pos_sr4, 4),
        'ex_oct10_sr_4h': ex_oct10_sr4,
        'bars_1h': int(len(r_1h)),
        'bars_4h': int(len(r_4h)),
    }
    return metrics, r_1h, r_4h, ts_4h


def eval_1h_as_utc_4h_compounded(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str | None = '2024-01-01',
    end: str | None = '2026-09-01',
    fee_rate: float = 0.0004,
    impact_coef_1h: float = 0.05,
    funding_lag: int = 1,
    cost_mults: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
    require_complete_bins: bool = False,
    return_series: bool = False,
) -> dict:
    """Evaluate a 1h weight matrix on the canonical UTC 4h-compounded clock (zero 1h VR inflation)."""
    comp = compute_1h_bar_components(
        bundle_1h,
        weights_1h,
        start=start,
        end=end,
        fee_rate=fee_rate,
        impact_coef_1h=impact_coef_1h,
        funding_lag=funding_lag,
    )
    price_1h = comp['price_1h']
    fund_1h = comp['fund_1h']
    fee_1x_1h = comp['fee_1x_1h']
    imp_1x_1h = comp['imp_1x_1h']
    dw_l1_1h = comp['dw_l1_1h']
    ts_oos = comp['timestamps']

    costs_out: dict[str, dict] = {}
    r1h_by_cost: dict[str, np.ndarray] = {}
    r4h_by_cost: dict[str, np.ndarray] = {}
    ts_4h_ref: pd.DatetimeIndex = pd.DatetimeIndex([])

    for cm in cost_mults:
        key = f'{int(cm)}x' if float(cm).is_integer() else f'{cm:g}x'
        m_dict, r1h, r4h, ts_4h = _metrics_for_cost_4h(
            price_1h,
            fund_1h,
            fee_1x_1h,
            imp_1x_1h,
            dw_l1_1h,
            ts_oos,
            cost_mult=cm,
            require_complete_bins=require_complete_bins,
        )
        costs_out[key] = m_dict
        if return_series:
            r1h_by_cost[key] = r1h
            r4h_by_cost[key] = r4h
        ts_4h_ref = ts_4h

    # Break-even cost multiple on linear 1h/4h sum: gross_pnl / cost_1x
    gross_sum = float(np.sum(price_1h + fund_1h))
    cost1_sum = float(np.sum(fee_1x_1h + imp_1x_1h))
    be_x = float(gross_sum / cost1_sum) if (gross_sum > 0.0 and cost1_sum > 1e-12) else 0.0

    # Expose 1x headline fields at top level for concise downstream access
    m1 = costs_out.get('1x') or next(iter(costs_out.values()))
    out = {
        'clock': 'utc_4h_compounded',
        'bars_per_year_4h': BARS_PER_YEAR_4H,
        'funding_lag': int(funding_lag),
        'break_even_cost_x': round(be_x, 3),
        'sharpe_4h_1x': m1['sharpe_4h'],
        'sharpe_1h_1x': m1['sharpe_1h'],
        'vr_4h_over_1h_1x': m1['vr_4h_over_1h'],
        'vr_inflation_factor_1x': m1['vr_inflation_factor'],
        'mdd_4h_pct_1x': m1['mdd_4h_pct'],
        'calmar_4h_1x': m1['calmar_4h'],
        'pk4h_1x': m1['pk4h'],
        'funding_pnl_pct': m1['funding_pnl_pct'],
        'costs': costs_out,
    }
    if return_series:
        out['r1h_by_cost'] = r1h_by_cost
        out['r4h_by_cost'] = r4h_by_cost
        out['timestamps_1h'] = ts_oos
        out['timestamps_4h'] = ts_4h_ref
    return out


def eval_overlay_concentration_vs_base(
    r4_base: np.ndarray,
    r4_cand: np.ndarray,
    ts_4h: pd.DatetimeIndex | None = None,
) -> dict:
    """Measure whether a candidate overlay's 4h-clock edge is broad or concentrated in 1–3 shocks."""
    rb = np.asarray(r4_base, dtype=np.float64)
    rc = np.asarray(r4_cand, dtype=np.float64)
    if rb.shape != rc.shape:
        raise ValueError(f'r4_base shape {rb.shape} != r4_cand shape {rc.shape}')
    delta = rc - rb
    abs_d = np.abs(delta)
    pos_d = np.maximum(delta, 0.0)
    tot_pos = float(np.sum(pos_d))
    tot_abs = float(np.sum(abs_d))
    net_d = float(np.sum(delta))

    if tot_pos > 1e-12:
        p_shares = pos_d / tot_pos
        hhi_pos = float(np.sum(p_shares ** 2))
        n_eff_pos = float(1.0 / max(hhi_pos, 1e-12))
    else:
        hhi_pos = 0.0
        n_eff_pos = 0.0

    def _top_k_share(arr: np.ndarray, denom: float, k: int) -> float:
        if arr.size == 0 or denom <= 1e-12:
            return 0.0
        kk = min(k, arr.size)
        return float(np.sum(np.sort(arr)[-kk:]) / denom * 100.0)

    sr_b = _sharpe_ann(rb, BARS_PER_YEAR_4H)
    sr_c = _sharpe_ann(rc, BARS_PER_YEAR_4H)
    if rb.size > 6:
        k3 = min(3, rb.size - 3)
        keep = np.ones(rb.size, dtype=bool)
        keep[np.argsort(delta)[-k3:]] = False
        ex_top3_delta_sr = _sharpe_ann(rc[keep], BARS_PER_YEAR_4H) - _sharpe_ann(rb[keep], BARS_PER_YEAR_4H)
    else:
        ex_top3_delta_sr = sr_c - sr_b

    ex_oct10_delta_sr: float | None = None
    if ts_4h is not None and len(ts_4h) == len(rb):
        oct10 = (ts_4h >= pd.Timestamp('2025-10-09 00:00:00')) & (ts_4h < pd.Timestamp('2025-10-12 00:00:00'))
        if np.any(oct10) and np.sum(~oct10) >= 4:
            ex_oct10_delta_sr = round(
                _sharpe_ann(rc[~oct10], BARS_PER_YEAR_4H) - _sharpe_ann(rb[~oct10], BARS_PER_YEAR_4H),
                4,
            )

    return {
        'delta_sr_4h': round(sr_c - sr_b, 4),
        'ex_top3_pos_delta_bars_delta_sr_4h': round(ex_top3_delta_sr, 4),
        'ex_oct10_delta_sr_4h': ex_oct10_delta_sr,
        'net_delta_pnl_pct': round(net_d * 100.0, 4),
        'top1_pos_delta_share_pct': round(_top_k_share(pos_d, tot_pos, 1), 2),
        'top3_pos_delta_share_pct': round(_top_k_share(pos_d, tot_pos, 3), 2),
        'top5_pos_delta_share_pct': round(_top_k_share(pos_d, tot_pos, 5), 2),
        'top3_abs_delta_share_pct': round(_top_k_share(abs_d, tot_abs, 3), 2),
        'hhi_pos_delta': round(hhi_pos, 5),
        'eff_num_pos_delta_bars': round(n_eff_pos, 2),
        'active_changed_4h_bars_pct': round(float(np.mean(abs_d > 1e-6) * 100.0), 3),
    }


def compare_funding_lag_1_vs_2(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str | None = '2024-01-01',
    end: str | None = '2026-09-01',
    fee_rate: float = 0.0004,
    impact_coef_1h: float = 0.05,
    cost_mults: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
) -> dict:
    """Direct side-by-side audit of `funding_lag = 1` (`w[t-1]`) vs `funding_lag = 2` (`w[t-2]`).

    Quantifies both return/Sharpe/funding-PnL sensitivity and mean L1 weight jump inside the
    0ms `hr % 8 == 7` pre-settlement race bar (`||w[t_settle - 1] - w[t_settle - 2]||_1`).
    """
    ev1 = eval_1h_as_utc_4h_compounded(
        bundle_1h,
        weights_1h,
        start=start,
        end=end,
        fee_rate=fee_rate,
        impact_coef_1h=impact_coef_1h,
        funding_lag=1,
        cost_mults=cost_mults,
        return_series=True,
    )
    ev2 = eval_1h_as_utc_4h_compounded(
        bundle_1h,
        weights_1h,
        start=start,
        end=end,
        fee_rate=fee_rate,
        impact_coef_1h=impact_coef_1h,
        funding_lag=2,
        cost_mults=cost_mults,
        return_series=True,
    )
    r1_l1 = ev1['r1h_by_cost']['1x']
    r1_l2 = ev2['r1h_by_cost']['1x']
    r4_l1 = ev1['r4h_by_cost']['1x']
    r4_l2 = ev2['r4h_by_cost']['1x']

    # Measure mean & max L1 weight jump during hr % 8 == 7 race bar immediately preceding settlements
    ts = bundle_1h.timestamps
    mask = np.ones(len(ts), dtype=bool)
    if start is not None:
        mask &= ts >= pd.Timestamp(start)
    if end is not None:
        mask &= ts < pd.Timestamp(end)
    oix = np.flatnonzero(mask)
    settle_oix = oix[(ts[oix].hour.to_numpy(np.int64) % 8) == 0]
    valid_settle = settle_oix[settle_oix >= 2]
    if valid_settle.size > 0:
        w64 = np.asarray(weights_1h, dtype=np.float64)
        jumps = np.sum(np.abs(w64[valid_settle - 1] - w64[valid_settle - 2]), axis=1)
        jump_mean = float(np.mean(jumps))
        jump_max = float(np.max(jumps))
    else:
        jump_mean = 0.0
        jump_max = 0.0

    # Strip raw numpy series from nested lag summaries to keep return dict JSON-serializable
    lag1_clean = {k: v for k, v in ev1.items() if k not in ('r1h_by_cost', 'r4h_by_cost', 'timestamps_1h', 'timestamps_4h')}
    lag2_clean = {k: v for k, v in ev2.items() if k not in ('r1h_by_cost', 'r4h_by_cost', 'timestamps_1h', 'timestamps_4h')}
    return {
        'exact_parity_1x': bool(float(np.max(np.abs(r1_l1 - r1_l2))) == 0.0),
        'max_abs_r1h_diff_1x': float(np.max(np.abs(r1_l1 - r1_l2))),
        'max_abs_r4h_diff_1x': float(np.max(np.abs(r4_l1 - r4_l2))),
        'delta_sr4_1x_lag2_minus_lag1': round(ev2['sharpe_4h_1x'] - ev1['sharpe_4h_1x'], 5),
        'delta_funding_pnl_pct_lag2_minus_lag1': round(ev2['funding_pnl_pct'] - ev1['funding_pnl_pct'], 5),
        'hr7_settlement_weight_jump_l1_mean': round(jump_mean, 6),
        'hr7_settlement_weight_jump_l1_max': round(jump_max, 6),
        'lag1': lag1_clean,
        'lag2': lag2_clean,
    }


def deflated_sharpe_ratio_4h(r_4h: np.ndarray, *, n_trials: int = 20) -> dict:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio strictly on canonical UTC 4h returns."""
    arr = np.asarray(r_4h, dtype=np.float64)
    T = arr.size
    if T < 12:
        return {'dsr_4h': 0.0, 'z_dsr_4h': 0.0, 'n_trials': int(n_trials), 'bars_4h': int(T)}
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return {'dsr_4h': 0.0, 'z_dsr_4h': 0.0, 'n_trials': int(n_trials), 'bars_4h': int(T)}
    sr_bar = float(np.mean(arr) / sd)
    sk = float(skew(arr))
    kt = float(kurtosis(arr, fisher=False))
    euler_gamma = 0.5772156649
    sr_var = (1.0 - sk * sr_bar + ((kt - 1.0) / 4.0) * (sr_bar ** 2)) / float(T - 1)
    sr_std = math.sqrt(max(sr_var, 1e-12))
    nt = max(int(n_trials), 2)
    z1 = float(norm.ppf(1.0 - 1.0 / float(nt)))
    z2 = float(norm.ppf(1.0 - 1.0 / (float(nt) * math.e)))
    sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(float(T - 1))
    z_dsr = (sr_bar - sr_star) / sr_std
    return {
        'dsr_4h': round(float(norm.cdf(z_dsr)), 6),
        'z_dsr_4h': round(float(z_dsr), 3),
        'n_trials': int(n_trials),
        'bars_4h': int(T),
    }


def paired_block_bootstrap_delta_sr_4h(
    r4_base: np.ndarray,
    r4_cand: np.ndarray,
    *,
    block_bars_4h: int = 42,
    n_boot: int = 1000,
    seed: int = 20261215,
) -> dict:
    """Paired circular block bootstrap for `SR_4h(cand) - SR_4h(base)` (42 4h bars = 7 days)."""
    rb_arr = np.asarray(r4_base, dtype=np.float64)
    rc_arr = np.asarray(r4_cand, dtype=np.float64)
    if rb_arr.shape != rc_arr.shape:
        raise ValueError(f'r4_base shape {rb_arr.shape} != r4_cand shape {rc_arr.shape}')
    T = rb_arr.size
    if T < 6:
        return {
            'delta_sr4_point': round(_sharpe_ann(rc_arr, BARS_PER_YEAR_4H) - _sharpe_ann(rb_arr, BARS_PER_YEAR_4H), 4),
            'ci95_lo': 0.0,
            'ci95_hi': 0.0,
            'prob_positive': 0.0,
            'block_bars_4h': int(block_bars_4h),
            'n_boot': int(n_boot),
        }
    blk = max(1, min(int(block_bars_4h), T))
    nb = max(int(n_boot), 10)
    n_blk = (T + blk - 1) // blk
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, T, size=(nb, n_blk))
    offsets = np.arange(blk)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % T).reshape(nb, -1)[:, :T]
    rb = rb_arr[idx]
    rc = rc_arr[idx]
    ann = math.sqrt(BARS_PER_YEAR_4H)
    sb = np.mean(rb, axis=1) / np.maximum(np.std(rb, axis=1, ddof=1), 1e-12) * ann
    sc = np.mean(rc, axis=1) / np.maximum(np.std(rc, axis=1, ddof=1), 1e-12) * ann
    deltas = sc - sb
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        'delta_sr4_point': round(_sharpe_ann(rc_arr, BARS_PER_YEAR_4H) - _sharpe_ann(rb_arr, BARS_PER_YEAR_4H), 4),
        'ci95_lo': round(float(lo), 4),
        'ci95_hi': round(float(hi), 4),
        'prob_positive': round(float(np.mean(deltas > 0.0)), 4),
        'block_bars_4h': int(blk),
        'n_boot': int(nb),
    }
