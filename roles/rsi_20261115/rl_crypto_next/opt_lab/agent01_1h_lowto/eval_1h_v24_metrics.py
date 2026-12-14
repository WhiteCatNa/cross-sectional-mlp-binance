"""Mode B v2.4 Canonical Evaluator: 1h Native + Apples-to-Apples UTC 4h-Compounded Sharpe, HAC & Concentration Audit.

Strictly read-only evaluation utilities (zero global state, zero lookahead).
Reports side-by-side:
  1. Native 1h metrics (`bars_per_year = 8760`): 0x/1x/2x/3x Sharpe, BE, AnnRet, AnnVol, MDD, Calmar, TO.
  2. Canonical UTC 4h-compounded metrics (`bars_per_year = 2190`): exact compounding inside UTC 4h blocks
     (`floor('4h')`), 0x/1x/2x/3x Sharpe, BE, MDD, Calmar, Newey-West HAC (lag=6) Sharpe & t-stat, `exK4h`, `exK1d`.
  3. Anti-Concentration & Squeeze Breadth Audit: Top-10-Day PnL share & Ex-Top-10-Day Sharpe, Top-1 coin /
     ETH / TRX concentration & Ex-Top1 / Ex-ETH / Ex-TRX Sharpe, Ex-Ante Risk-Share Effective-N & Max Risk Share,
     and 6-subperiod consistency (`24H1..26JulAug` + `25SepDec` Bear).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    DEFAULT_FEE_RATE_1H,
    DEFAULT_IMPACT_COEF_1H,
)

BARS_PER_YEAR_4H = 2190
BARS_PER_YEAR_1D = 365


def _excess_kurtosis(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 4:
        return 0.0
    m = float(np.mean(x))
    s = float(np.std(x, ddof=0))
    if s < 1e-12:
        return 0.0
    return float(np.mean(((x - m) / s) ** 4) - 3.0)


def _newey_west_tstat_and_sr(r: np.ndarray, *, max_lag: int = 6, bars_per_year: int = BARS_PER_YEAR_4H) -> dict[str, float]:
    """Bartlett-kernel Newey-West HAC t-stat and HAC-adjusted annualized Sharpe."""
    x = np.asarray(r, dtype=np.float64)
    n = len(x)
    if n < 8:
        return {'nw_tstat': 0.0, 'nw_sharpe': 0.0, 'lrv_ratio': 1.0}
    mu = float(np.mean(x))
    xc = x - mu
    gamma0 = float(np.dot(xc, xc) / float(n))
    if gamma0 <= 1e-18:
        return {'nw_tstat': 0.0, 'nw_sharpe': 0.0, 'lrv_ratio': 1.0}
    lrv = gamma0
    L = min(int(max_lag), n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - float(lag) / float(L + 1)
        g_l = float(np.dot(xc[lag:], xc[:-lag]) / float(n))
        lrv += 2.0 * w * g_l
    lrv = max(lrv, 1e-18)
    se_mean = math.sqrt(lrv / float(n))
    tstat = mu / max(se_mean, 1e-18)
    nw_sr = mu / math.sqrt(lrv) * math.sqrt(float(bars_per_year))
    return {
        'nw_tstat': round(float(tstat), 4),
        'nw_sharpe': round(float(nw_sr), 4),
        'lrv_ratio': round(float(lrv / gamma0), 4),
    }


def compound_1h_returns_to_utc_freq(
    rets_1h: np.ndarray,
    ts_1h: pd.DatetimeIndex,
    freq: str = '4h',
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Exactly compound 1h arithmetic returns into canonical UTC `4h` or `1d` buckets."""
    arr = np.asarray(rets_1h, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64), pd.DatetimeIndex([])
    buckets = ts_1h.floor(freq)
    # Vectorized contiguous group compounding via pandas Series (exact product of 1 + r_t minus 1)
    log_g = np.log(np.maximum(1.0 + arr, 1e-9))
    s = pd.Series(log_g, index=buckets).groupby(level=0, sort=True).sum()
    comp = np.expm1(s.to_numpy(dtype=np.float64))
    return comp, pd.DatetimeIndex(s.index)


def _series_perf(r: np.ndarray, *, bars_per_year: int) -> dict[str, float]:
    x = np.asarray(r, dtype=np.float64)
    n = len(x)
    if n < 3:
        return {'sharpe': 0.0, 'ann_ret_pct': 0.0, 'ann_vol_pct': 0.0, 'mdd_pct': 0.0, 'calmar': 0.0}
    sd = float(np.std(x, ddof=1))
    sr = float(np.mean(x) / sd * math.sqrt(float(bars_per_year))) if sd > 1e-12 else 0.0
    eq = np.cumprod(np.maximum(1.0 + x, 1e-6))
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1.0) * 100.0)
    years = float(n) / float(bars_per_year)
    ann_ret = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    ann_vol = float(sd * math.sqrt(float(bars_per_year)) * 100.0)
    calmar = float(ann_ret / max(-mdd, 1e-4))
    return {
        'sharpe': round(sr, 4),
        'ann_ret_pct': round(ann_ret, 2),
        'ann_vol_pct': round(ann_vol, 2),
        'mdd_pct': round(mdd, 2),
        'calmar': round(calmar, 3),
    }


def eval_1h_v24_apples_to_apples(
    bundle: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
    top_days_k: int = 10,
) -> dict[str, Any]:
    """Compute unified 1h + UTC 4h-compounded + concentration/breadth diagnostics for any 1h weight matrix."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    if len(oix) < 4:
        oix = np.arange(1, len(ts))
    prev_ix = np.maximum(oix - 1, 0)
    ts_oos = ts[oix]

    we = np.asarray(weights_1h[prev_ix], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_ix], dtype=np.float64)
    v6_oos = np.asarray(bundle.v6[prev_ix], dtype=np.float64)
    al_oos = np.asarray(bundle.alive[prev_ix], dtype=np.float64)

    coin_gross = we * r_oos - we * f_oos
    coin_c1 = float(fee_rate) * dw + float(impact_coef_1h) * sig_oos * (dw ** 1.5)
    coin_net1 = coin_gross - coin_c1

    gr_1h = np.sum(coin_gross, axis=1)
    c1_1h = np.sum(coin_c1, axis=1)
    years = float(len(oix)) / float(BARS_PER_YEAR_1H)
    ann_to = float(np.sum(dw) / max(years, 1e-6))

    # 1. Native 1h and UTC 4h-compounded performance across 0x/1x/2x/3x costs
    perf_1h: dict[str, Any] = {}
    perf_4h: dict[str, Any] = {}
    r1_1h = gr_1h - c1_1h
    r1_4h, ts_4h = compound_1h_returns_to_utc_freq(r1_1h, ts_oos, freq='4h')
    r1_1d, ts_1d = compound_1h_returns_to_utc_freq(r1_1h, ts_oos, freq='1D')

    for mult_i, mult in [(0, 0.0), (1, 1.0), (2, 2.0), (3, 3.0)]:
        r_m_1h = gr_1h - mult * c1_1h
        r_m_4h, _ = compound_1h_returns_to_utc_freq(r_m_1h, ts_oos, freq='4h')
        perf_1h[f'cost{mult_i}'] = _series_perf(r_m_1h, bars_per_year=BARS_PER_YEAR_1H)
        perf_4h[f'cost{mult_i}'] = _series_perf(r_m_4h, bars_per_year=BARS_PER_YEAR_4H)

    sr0_4h = perf_4h['cost0']['sharpe']
    sr1_4h = perf_4h['cost1']['sharpe']
    be_4h = round(sr0_4h / max(sr0_4h - sr1_4h, 1e-6), 3) if sr0_4h > 0 and sr0_4h > sr1_4h else (99.0 if sr1_4h > 0 else 0.0)
    sr0_1h = perf_1h['cost0']['sharpe']
    sr1_1h = perf_1h['cost1']['sharpe']
    be_1h = round(sr0_1h / max(sr0_1h - sr1_1h, 1e-6), 3) if sr0_1h > 0 and sr0_1h > sr1_1h else (99.0 if sr1_1h > 0 else 0.0)

    hac_4h = _newey_west_tstat_and_sr(r1_4h, max_lag=6, bars_per_year=BARS_PER_YEAR_4H)
    exk_4h = round(_excess_kurtosis(r1_4h), 3)
    exk_1d = round(_excess_kurtosis(r1_1d), 3)

    # 1b. Lo-MacKinlay Variance Ratio (Var(r_4h) / (4 * Var(r_1h))) & Conservative funding_lag=2 Audit
    var_1h = float(np.var(r1_1h, ddof=1)) if len(r1_1h) > 2 else 0.0
    var_4h = float(np.var(r1_4h, ddof=1)) if len(r1_4h) > 2 else 0.0
    vr_4h_over_1h = round(var_4h / max(4.0 * var_1h, 1e-18), 4) if var_1h > 1e-18 else 1.0

    prev2_ix = np.maximum(oix - 2, 0)
    we_lag2 = np.asarray(weights_1h[prev2_ix], dtype=np.float64)
    coin_gross_lag2 = we * r_oos - we_lag2 * f_oos
    r1_1h_lag2 = np.sum(coin_gross_lag2 - coin_c1, axis=1)
    r1_4h_lag2, _ = compound_1h_returns_to_utc_freq(r1_1h_lag2, ts_oos, freq='4h')
    sr1_4h_lag2 = _series_perf(r1_4h_lag2, bars_per_year=BARS_PER_YEAR_4H)['sharpe']
    is_settle = (np.abs(f_oos).sum(axis=1) > 1e-12) | ((ts_oos.hour % 8) == 0)
    funding_hr7_delta_l1 = (
        round(float(np.mean(np.sum(np.abs(we[is_settle] - we_lag2[is_settle]), axis=1))), 6)
        if bool(np.any(is_settle))
        else 0.0
    )

    # 2. Top-K-Day PnL Concentration & Ex-Top-K-Day Sharpe (UTC daily returns)
    k_eff = min(int(top_days_k), max(len(r1_1d) - 3, 0))
    if k_eff > 0 and len(r1_1d) > k_eff + 2:
        order_d = np.argsort(r1_1d)[::-1]
        top_idx = order_d[:k_eff]
        tot_day_pnl = float(np.sum(r1_1d))
        top_k_pnl = float(np.sum(r1_1d[top_idx]))
        top_k_share = round(top_k_pnl / max(abs(tot_day_pnl), 1e-9), 4)
        mask_ex_top = np.ones(len(r1_1d), dtype=bool)
        mask_ex_top[top_idx] = False
        ex_top_k_sr_1d = _series_perf(r1_1d[mask_ex_top], bars_per_year=BARS_PER_YEAR_1D)['sharpe']
    else:
        top_k_share = 0.0
        ex_top_k_sr_1d = 0.0

    # 3. Single-Coin Concentration (Top-1, ETH, TRX) + Ex-Ante Risk-Share Breadth (Effective-N)
    coin_pnl = np.sum(coin_net1, axis=0)
    tot_coin_pnl = float(np.sum(coin_pnl))
    top1_j = int(np.argmax(coin_pnl))
    top1_sym = str(bundle.symbols[top1_j])
    top1_share = round(float(coin_pnl[top1_j]) / max(abs(tot_coin_pnl), 1e-9), 4)

    def _ex_coin_sr_4h(drop_j: int) -> float:
        r_ex = r1_1h - coin_net1[:, drop_j]
        r_ex_4h, _ = compound_1h_returns_to_utc_freq(r_ex, ts_oos, freq='4h')
        return _series_perf(r_ex_4h, bars_per_year=BARS_PER_YEAR_4H)['sharpe']

    ex_top1_sr_4h = _ex_coin_sr_4h(top1_j)
    sym_to_j = {str(s): j for j, s in enumerate(bundle.symbols)}
    ex_eth_sr_4h = _ex_coin_sr_4h(sym_to_j['ETHUSDT']) if 'ETHUSDT' in sym_to_j else None
    ex_trx_sr_4h = _ex_coin_sr_4h(sym_to_j['TRXUSDT']) if 'TRXUSDT' in sym_to_j else None

    # Ex-ante risk-share breadth across active bars
    risk_raw = np.abs(we) * np.maximum(sig_oos, v6_oos) * al_oos
    risk_sum = np.sum(risk_raw, axis=1, keepdims=True)
    act_rows = risk_sum[:, 0] > 1e-12
    if np.any(act_rows):
        r_sh = risk_raw[act_rows] / risk_sum[act_rows]
        hhi_r = np.sum(r_sh * r_sh, axis=1)
        eff_n_mean = round(float(np.mean(1.0 / np.maximum(hhi_r, 1e-9))), 3)
        max_coin_risk_share_p95 = round(float(np.percentile(np.max(r_sh, axis=1), 95)), 4)
        max_coin_risk_share_max = round(float(np.max(r_sh)), 4)
    else:
        eff_n_mean, max_coin_risk_share_p95, max_coin_risk_share_max = 0.0, 0.0, 0.0

    # 4. Canonical 6-Subperiod Consistency (UTC 4h-compounded Sharpe) + 25SepDec Bear
    subperiods_def = [
        ('24H1', '2024-01-01', '2024-07-01'),
        ('24H2', '2024-07-01', '2025-01-01'),
        ('25H1', '2025-01-01', '2025-07-01'),
        ('25H2', '2025-07-01', '2026-01-01'),
        ('26H1', '2026-01-01', '2026-07-01'),
        ('26JulAug', '2026-07-01', '2026-09-01'),
    ]
    sp_4h: dict[str, float] = {}
    for sp_name, s0, s1 in subperiods_def:
        m_sp = (ts_4h >= pd.Timestamp(s0)) & (ts_4h < pd.Timestamp(s1))
        if int(np.sum(m_sp)) >= 6:
            sp_4h[sp_name] = _series_perf(r1_4h[m_sp], bars_per_year=BARS_PER_YEAR_4H)['sharpe']
    m_bear = (ts_4h >= pd.Timestamp('2025-09-01')) & (ts_4h < pd.Timestamp('2026-01-01'))
    bear_4h = _series_perf(r1_4h[m_bear], bars_per_year=BARS_PER_YEAR_4H)['sharpe'] if int(np.sum(m_bear)) >= 6 else 0.0

    # 5. Hard C0 Compliance Check
    dead_max = float(np.max(np.abs(weights_1h[~bundle.alive]))) if np.any(~bundle.alive) else 0.0
    max_coin = float(np.max(np.abs(we)))
    max_gross = float(np.max(np.sum(np.abs(we), axis=1)))
    max_abs_net = float(np.max(np.abs(np.sum(we, axis=1))))

    return {
        'ann_turnover_x': round(ann_to, 2),
        'native_1h': {**perf_1h, 'break_even_x': be_1h},
        'utc_4h_compounded': {
            **perf_4h,
            'break_even_x': be_4h,
            'hac_lag6': hac_4h,
            'vr_4h_over_1h': vr_4h_over_1h,
            'funding_lag2_4h_1x': sr1_4h_lag2,
            'funding_lag_delta_sr_4h': round(float(sr1_4h_lag2 - sr1_4h), 4),
            'funding_hr7_delta_l1_mean': funding_hr7_delta_l1,
            'ex_kurtosis_4h': exk_4h,
            'ex_kurtosis_1d': exk_1d,
            'subperiods_4h_1x': sp_4h,
            'pos_subperiods': sum(1 for v in sp_4h.values() if v > 0.0),
            'total_subperiods': len(sp_4h),
            'bear_25sepdec_4h_1x': bear_4h,
        },
        'concentration_and_breadth': {
            'top_days_k': int(k_eff),
            'top_k_days_pnl_share': top_k_share,
            'ex_top_k_days_sr_1d': ex_top_k_sr_1d,
            'top1_coin': top1_sym,
            'top1_coin_pnl_share': top1_share,
            'ex_top1_coin_4h_1x': ex_top1_sr_4h,
            'ex_eth_4h_1x': ex_eth_sr_4h,
            'ex_trx_4h_1x': ex_trx_sr_4h,
            'pos_coins': int(np.sum(coin_pnl > 0.0)),
            'total_coins': int(len(bundle.symbols)),
            'risk_share_eff_n_mean': eff_n_mean,
            'max_coin_risk_share_p95': max_coin_risk_share_p95,
            'max_coin_risk_share_max': max_coin_risk_share_max,
        },
        'hard_c0': {
            'dead_coin_max_abs_w': dead_max,
            'max_coin_abs': round(max_coin, 6),
            'max_gross': round(max_gross, 6),
            'max_abs_net': round(max_abs_net, 6),
            'c0_pass': bool(
                dead_max == 0.0
                and max_coin <= 0.18 + 1e-6
                and max_gross <= 2.0 + 1e-6
                and max_abs_net <= 0.05 + 1e-5
            ),
        },
    }
