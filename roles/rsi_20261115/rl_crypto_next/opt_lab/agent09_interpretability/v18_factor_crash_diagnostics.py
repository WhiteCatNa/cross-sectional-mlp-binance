"""Opt-09 V18 Mechanistic Interpretability & Factor-Crash Diagnostic Suite.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent09_interpretability/`.
Designed under Cloud Rule V4:
- Lightweight pure-NumPy/SciPy diagnostic primitives verifiable locally on tiny synthetic
  tensors (`T <= 96, N <= 8`, `< 2s`).
- Heavy historical multi-checkpoint audits run strictly on Colab CPU via `colab_bench_spec.json`
  (`python3 -m ...v18_factor_crash_diagnostics --spec colab_bench_spec.json --out-dir ...`).
- ZERO access to held-out blind or external audit directories; operates strictly on frozen
  `<= 2026-09-01` bundles and pre-2024 train/val splits for seed-selection diagnostics.

Three Core Mechanistic Pillars:
1. Dynamic Timing Alpha vs Static Coin-Bias Drift (`W_t = W_static_causal(t) + W_dynamic(t)`)
   with orthogonal split of static drift into Cross-Sectional Coin Tilt vs Net-Exposure Drift,
   plus causal debiasing counterfactuals and bias-concentration alarms.
2. Canonical 4-Law Factor Loadings (`Carry`, `Basis`, `Crowd`, `IdioMom`) + Contamination Guards
   (`Rev24h_Micro4`, `BTC_MKT`, `LowVol_Beta`), rolling `IdioMom` over-loading & momentum-crash
   vulnerability radar, and matched-execution `Lin_Equal4Laws` head-to-head across regimes.
3. Strictly Pre-2024 / Train-Val Seed-Selection vs Equal-Bagging Diagnostics via correlation-
   adjusted Intraclass Skill Reliability (`ICC_seed`), James-Stein optimal shrinkage `lambda_js*`,
   degenerate-seed outlier detection, and nested pre-2024 CV policy comparison.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BARS_PER_YEAR_4H: float = 2190.0
DAYS_PER_YEAR: float = 365.0
DEFAULT_FEE_RATE: float = 0.0004
DEFAULT_IMPACT_COEF_4H: float = 0.025
PRE_OOS_HARD_CUTOFF: str = '2024-01-01'

FOUR_LAW_NAMES: tuple[str, ...] = (
    'LAW_CARRY',
    'LAW_BASIS',
    'LAW_CROWD',
    'LAW_IDIOMOM',
)
EXTENDED_LAW_NAMES: tuple[str, ...] = (
    'LAW_CARRY',
    'LAW_BASIS',
    'LAW_CROWD',
    'LAW_IDIOMOM',
    'GUARD_REV24H',
    'GUARD_BTC_MKT',
    'GUARD_LOWVOL',
)

# Canonical 40-channel X_odd & 24-channel X_even index recipes (aligned with core_env & R1-R15)
CANONICAL_4LAW_ODD_RECIPES: dict[str, dict[int, float]] = {
    'LAW_CARRY': {21: -1.0 / 3.0, 24: -1.0 / 3.0, 25: -1.0 / 3.0},
    'LAW_BASIS': {27: -0.5, 29: -0.5},
    'LAW_CROWD': {32: -0.5, 34: -0.5},
    'LAW_IDIOMOM': {5: 0.25, 12: 0.25, 17: 0.25, 18: 0.25},
    'GUARD_REV24H': {0: -0.25, 1: -0.25, 2: -0.25, 14: -0.25},
}

# Canonical 24-channel X_even FiLM regime drivers (aligned with R9 mech_audit_r9.py)
CANONICAL_FILM_EVEN_SPECS: tuple[tuple[str, int], ...] = (
    ('E_VOL_ABS', 2),       # v_abs (coin volatility level)
    ('E_LIQ_RANK', 6),      # qv_rk (liquidity rank: MegaCap vs MidCap)
    ('E_FUND_ABS', 10),     # f_abs (magnitude of funding stress)
    ('E_DISP_MOM', 14),     # disp_m42 (cross-sectional momentum dispersion)
)


# ---------------------------------------------------------------------------
# 0. Pure-NumPy Self-Contained Primitives (C0, Newey-West HAC, Memmel, PnL)
# ---------------------------------------------------------------------------

def project_c0_heavy_side(
    w_bar: np.ndarray,
    alive_bar: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
) -> np.ndarray:
    """Exact sign-odd, coin-permutation-equivariant Heavy-Side Hard C0 projection.

    Shrinks ONLY the heavier side (longs if net > max_net, shorts if net < -max_net) so zero
    opposite-side positions are fabricated and `w(-x) == -w(x)` holds to FP32 `0.00e+00`.
    """
    al = np.asarray(alive_bar, dtype=bool)
    w = np.where(al, np.asarray(w_bar, dtype=np.float64), 0.0)
    w = np.clip(w, -float(max_coin), float(max_coin))

    # Iteratively enforce gross & heavy-side net (converges in <= 2 passes; cap at 4 for safety)
    for _ in range(4):
        gross = float(np.sum(np.abs(w)))
        if gross > float(max_gross) and gross > 1e-12:
            w = w * (float(max_gross) / gross)
        net = float(np.sum(w))
        if abs(net) <= float(max_net) + 1e-12:
            break
        if net > float(max_net):
            pos_mask = w > 0.0
            sum_pos = float(np.sum(w[pos_mask]))
            sum_neg = float(-np.sum(w[w < 0.0]))
            target_pos = sum_neg + float(max_net)
            scale = max(0.0, min(1.0, target_pos / max(sum_pos, 1e-12)))
            w = np.where(pos_mask, w * scale, w)
        else:
            neg_mask = w < 0.0
            sum_pos = float(np.sum(w[w > 0.0]))
            sum_neg = float(-np.sum(w[neg_mask]))
            target_neg = sum_pos + float(max_net)
            scale = max(0.0, min(1.0, target_neg / max(sum_neg, 1e-12)))
            w = np.where(neg_mask, w * scale, w)
        w = np.clip(w, -float(max_coin), float(max_coin))

    w = np.where(al, w, 0.0)
    return w


def newey_west_hac_ols(
    y: np.ndarray,
    X: np.ndarray,
    factor_names: list[str] | tuple[str, ...],
    *,
    periods_per_year: float = BARS_PER_YEAR_4H,
    lags: int | None = None,
) -> dict[str, Any]:
    """Multivariate OLS with Bartlett-kernel Newey-West (1987) HAC standard errors."""
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    Xv = np.asarray(X, dtype=np.float64)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    T, K = Xv.shape
    if T < max(K + 4, 8):
        raise ValueError(f'Insufficient observations T={T} for K={K} factors')
    if lags is None:
        lags = max(1, min(int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0)))), max(1, T // 4)))

    Z = np.column_stack([np.ones(T, dtype=np.float64), Xv])
    ztz = Z.T @ Z
    ztz_inv = np.linalg.pinv(ztz, rcond=1e-10)
    beta = ztz_inv @ (Z.T @ yv)
    resid = yv - Z @ beta

    # Newey-West meat matrix S_hat
    U = Z * resid[:, None]
    S_hat = U.T @ U
    for lag in range(1, lags + 1):
        weight = 1.0 - float(lag) / float(lags + 1)
        gamma_l = U[lag:].T @ U[:-lag]
        S_hat = S_hat + weight * (gamma_l + gamma_l.T)

    cov_beta = ztz_inv @ S_hat @ ztz_inv
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-18))
    t_stats = beta / se
    p_vals = 2.0 * stats.norm.sf(np.abs(t_stats))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yv - float(np.mean(yv))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-18) if ss_tot > 1e-18 else 0.0
    r2 = float(np.clip(r2, 0.0, 1.0))

    alpha_bar = float(beta[0])
    alpha_ann_pct = alpha_bar * float(periods_per_year) * 100.0
    resid_sd = float(np.std(resid, ddof=max(1, min(K + 1, T - 1))))
    ir_ann = (alpha_bar / max(resid_sd, 1e-12)) * math.sqrt(float(periods_per_year))

    fac_dict: dict[str, dict[str, float]] = {}
    for j, name in enumerate(factor_names):
        bj = float(beta[j + 1])
        mean_contrib_ann_pct = bj * float(np.mean(Xv[:, j])) * float(periods_per_year) * 100.0
        fac_dict[str(name)] = {
            'beta': round(bj, 4),
            'se_nw': round(float(se[j + 1]), 5),
            't_stat': round(float(t_stats[j + 1]), 3),
            'p_val': round(float(p_vals[j + 1]), 5),
            'mean_contrib_ann_pct': round(mean_contrib_ann_pct, 2),
        }

    return {
        'n_obs': int(T),
        'n_factors': int(K),
        'nw_lags': int(lags),
        'r2': round(r2, 4),
        'alpha_ann_pct': round(alpha_ann_pct, 2),
        'alpha_t_nw': round(float(t_stats[0]), 3),
        'alpha_p_nw': round(float(p_vals[0]), 5),
        'info_ratio_ann': round(float(ir_ann), 4),
        'factors': fac_dict,
    }


def memmel_paired_sharpe_test(
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    periods_per_year: float = BARS_PER_YEAR_4H,
) -> dict[str, float]:
    """Memmel (2003) asymptotic test for H0: SR(A) == SR(B) on paired return series."""
    a = np.asarray(r_a, dtype=np.float64).reshape(-1)
    b = np.asarray(r_b, dtype=np.float64).reshape(-1)
    T = len(a)
    if T < 6:
        return {'sr_a': 0.0, 'sr_b': 0.0, 'delta_sr': 0.0, 'corr': 0.0, 'z_stat': 0.0, 'p_val': 1.0}
    sd_a = float(np.std(a, ddof=1))
    sd_b = float(np.std(b, ddof=1))
    sr_a = float(np.mean(a)) / max(sd_a, 1e-12)
    sr_b = float(np.mean(b)) / max(sd_b, 1e-12)
    rho = float(np.corrcoef(a, b)[0, 1]) if (sd_a > 1e-12 and sd_b > 1e-12) else 0.0
    theta = (1.0 / float(T)) * (2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2)))
    se = math.sqrt(max(theta, 1e-12))
    z = (sr_a - sr_b) / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    scale = math.sqrt(float(periods_per_year))
    return {
        'sr_a': round(sr_a * scale, 4),
        'sr_b': round(sr_b * scale, 4),
        'delta_sr': round((sr_a - sr_b) * scale, 4),
        'corr': round(rho, 4),
        'z_stat': round(float(z), 3),
        'p_val': round(p, 5),
    }


def eval_weight_returns_4h(
    weights: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    *,
    eval_slice: slice | None = None,
    fee_rate: float = DEFAULT_FEE_RATE,
    impact_coef: float = DEFAULT_IMPACT_COEF_4H,
    periods_per_year: float = BARS_PER_YEAR_4H,
) -> dict[str, Any]:
    """Strictly causal bar-by-bar PnL evaluation: `weights[t-1]` earns `ret1[t] - funding[t]`."""
    W = np.asarray(weights, dtype=np.float64)
    R = np.asarray(ret1, dtype=np.float64)
    F = np.asarray(funding, dtype=np.float64)
    V = np.asarray(vol_ref, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    T, N = W.shape

    if eval_slice is None:
        idx = np.arange(1, T, dtype=np.int64)
    else:
        idx = np.arange(T, dtype=np.int64)[eval_slice]
        idx = idx[idx >= 1]
    prev_idx = idx - 1

    we = np.where(AL[prev_idx], W[prev_idx], 0.0)
    wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r_bar = R[idx]
    f_bar = F[idx]
    v_prev = V[prev_idx]

    price_bar = np.sum(we * r_bar, axis=1)
    fund_bar = -np.sum(we * f_bar, axis=1)
    gross_0x = price_bar + fund_bar
    fee_bar = float(fee_rate) * np.sum(dw, axis=1)
    imp_bar = float(impact_coef) * np.sum(v_prev * (dw ** 1.5), axis=1)
    cost_1x = fee_bar + imp_bar
    net_1x = gross_0x - cost_1x
    net_2x = gross_0x - 2.0 * cost_1x

    def _sr(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return float(np.mean(arr) / sd * math.sqrt(float(periods_per_year))) if sd > 1e-12 else 0.0

    sr_0x = _sr(gross_0x)
    sr_1x = _sr(net_1x)
    sr_2x = _sr(net_2x)
    yrs = max(float(len(idx)) / float(periods_per_year), 1e-9)
    to_yr = float(np.sum(dw) / yrs)
    eq = np.cumprod(np.maximum(1.0 + net_1x, 1e-6))
    dd = eq / np.maximum.accumulate(eq) - 1.0
    mdd_pct = float(np.min(dd) * 100.0) if len(dd) > 0 else 0.0
    ann_ret_pct = float((eq[-1] ** (1.0 / yrs) - 1.0) * 100.0) if len(eq) > 0 else 0.0
    calmar = ann_ret_pct / max(abs(mdd_pct), 1e-6) if abs(mdd_pct) > 1e-9 else 0.0
    coin_net_pct = np.sum(
        we * (r_bar - f_bar) - float(fee_rate) * dw - float(impact_coef) * v_prev * (dw ** 1.5),
        axis=0,
    ) * 100.0

    return {
        'eval_idx': idx,
        'gross_0x': gross_0x,
        'net_1x': net_1x,
        'net_2x': net_2x,
        'cost_1x': cost_1x,
        'price_bar': price_bar,
        'fund_bar': fund_bar,
        'coin_net_pct': coin_net_pct,
        'sr_0x': round(sr_0x, 4),
        'sr_1x': round(sr_1x, 4),
        'sr_2x': round(sr_2x, 4),
        'ann_ret_1x_pct': round(ann_ret_pct, 2),
        'mdd_1x_pct': round(mdd_pct, 2),
        'calmar_1x': round(calmar, 3),
        'to_yr': round(to_yr, 2),
        'mean_gross': round(float(np.mean(np.sum(np.abs(we), axis=1))), 4),
        'max_abs_net': round(float(np.max(np.abs(np.sum(we, axis=1)))) if len(we) else 0.0, 4),
        'price_ann_simple_pct': round(float(np.sum(price_bar) / yrs * 100.0), 2),
        'fund_ann_simple_pct': round(float(np.sum(fund_bar) / yrs * 100.0), 2),
        'cost_ann_simple_pct': round(float(-np.sum(cost_1x) / yrs * 100.0), 2),
    }


# ---------------------------------------------------------------------------
# PILLAR 1: Dynamic Timing Alpha vs Static Coin-Bias Drift Decomposition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StaticDriftConfig:
    """Configuration for strictly causal Dynamic Timing vs Static Coin-Bias decomposition."""

    estimator: str = 'ewma'            # 'ewma' | 'expanding'
    ewma_span: int = 180               # 30 days on 4h bars (for synthetic T<=96, override e.g. 12)
    min_obs_for_bias: int = 12         # Warmup bars before static drift is non-zero
    static_var_alert_pct: float = 30.0
    static_pnl_share_alert_pct: float = 35.0
    single_coin_bias_alert: float = 0.65
    net_drift_alert_abs: float = 0.025


def decompose_weights_static_vs_dynamic_causal(
    weights: np.ndarray,
    alive: np.ndarray,
    cfg: StaticDriftConfig = StaticDriftConfig(),
) -> dict[str, np.ndarray]:
    """Strictly causal, 0.00e+00 FP32 sign-odd decomposition:

        W[t] = W_static_causal[t] + W_dynamic_causal[t]
        W_static_causal[t] = W_static_cs_bias[t] + W_static_net_bias[t]

    At decision bar `t`, `W_static_causal[t, j]` uses ONLY strictly past weights `W[:t, j]`
    (zero same-bar or future leakage!). Because EWMA/expanding mean is linear and zero-centered
    at `W=0`, flipping `W -> -W` negates EVERY output tensor to exact `0.00e+00` in FP32.
    """
    W = np.asarray(weights, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    T, N = W.shape
    w_stat = np.zeros((T, N), dtype=np.float64)
    w_stat_cs = np.zeros((T, N), dtype=np.float64)
    w_stat_net = np.zeros((T, N), dtype=np.float64)

    decay = 2.0 / (float(max(cfg.ewma_span, 2)) + 1.0)
    running_sum = np.zeros(N, dtype=np.float64)
    running_ewma = np.zeros(N, dtype=np.float64)
    running_cnt = np.zeros(N, dtype=np.int64)

    for t in range(T):
        al = AL[t]
        # 1. Estimate W_static_causal[t] strictly from history < t
        ready = al & (running_cnt >= int(cfg.min_obs_for_bias))
        if np.any(ready):
            if cfg.estimator == 'expanding':
                mu = np.divide(
                    running_sum,
                    np.maximum(running_cnt, 1),
                    out=np.zeros(N, dtype=np.float64),
                    where=ready,
                )
            elif cfg.estimator == 'ewma':
                mu = np.where(ready, running_ewma, 0.0)
            else:
                raise ValueError(f'Unknown estimator={cfg.estimator!r}')
            w_stat[t] = np.where(al, mu, 0.0)
            n_al = int(np.sum(al))
            if n_al > 0:
                net_mean = float(np.sum(w_stat[t])) / float(n_al)
                w_stat_net[t] = np.where(al, net_mean, 0.0)
                w_stat_cs[t] = np.where(al, w_stat[t] - w_stat_net[t], 0.0)

        # 2. Update running causal state with W[t] AFTER emitting W_static_causal[t]
        wt = np.where(al, W[t], 0.0)
        active_bar = float(np.sum(np.abs(wt))) > 1e-12
        if active_bar:
            for j in range(N):
                if al[j]:
                    c = int(running_cnt[j])
                    running_sum[j] += wt[j]
                    running_ewma[j] = wt[j] if c == 0 else (1.0 - decay) * running_ewma[j] + decay * wt[j]
                    running_cnt[j] = c + 1

    w_clean = np.where(AL, W, 0.0)
    w_dyn = w_clean - w_stat

    # Exact 3-way Pythagorean static-scaling separation (non-negative gamma_pos >= 0!):
    #   W_t = W_static_aligned + W_ortho_timing
    #   W_static_aligned = gamma_pos * W_static_causal = W_static_causal + W_static_scaling
    # where gamma_pos = max(<W_t, W_static_causal> / ||W_static_causal||^2, 0) is EXACTLY SIGN-EVEN!
    # Contrarian flips (gamma < 0) stay 100% inside W_ortho_timing, while positive vol-scaled static
    # drift (W_t = m_t * c, m_t > 0) puts 100% in W_static_aligned and 0% in W_ortho_timing!
    # Satisfies ||W_static_aligned||^2 + ||W_ortho_timing||^2 == ||W_t||^2 on EVERY bar!
    stat_norm_sq = np.sum(w_stat ** 2, axis=1, keepdims=True)
    dot_ws = np.sum(w_clean * w_stat, axis=1, keepdims=True)
    has_stat = stat_norm_sq > 1e-16
    gamma = np.divide(dot_ws, np.maximum(stat_norm_sq, 1e-16), out=np.zeros_like(dot_ws), where=has_stat)
    gamma_pos = np.maximum(gamma, 0.0)
    w_stat_proj = np.where(has_stat, gamma_pos * w_stat, 0.0)
    w_stat_scale = np.where(has_stat, w_stat_proj - w_stat, 0.0)
    w_ortho = w_clean - w_stat_proj

    return {
        'W_static_causal': w_stat.astype(np.float32),
        'W_static_cs_bias': w_stat_cs.astype(np.float32),
        'W_static_net_bias': w_stat_net.astype(np.float32),
        'W_dynamic_causal': w_dyn.astype(np.float32),
        'W_static_scaling': w_stat_scale.astype(np.float32),
        'W_ortho_timing': w_ortho.astype(np.float32),
    }


def diagnose_dynamic_vs_static_coin_bias(
    weights: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    symbols: list[str] | tuple[str, ...],
    *,
    eval_slice: slice | None = None,
    cfg: StaticDriftConfig = StaticDriftConfig(),
    periods_per_year: float = BARS_PER_YEAR_4H,
) -> dict[str, Any]:
    """Audit Dynamic Timing Alpha vs Static Coin-Bias Drift + Causal Debiasing Counterfactual."""
    parts = decompose_weights_static_vs_dynamic_causal(weights, alive, cfg=cfg)
    W_tot = np.where(alive, np.asarray(weights, dtype=np.float32), 0.0)
    W_stat = parts['W_static_causal']
    W_stat_cs = parts['W_static_cs_bias']
    W_stat_net = parts['W_static_net_bias']
    W_dyn = parts['W_dynamic_causal']
    W_stat_scale = parts['W_static_scaling']
    W_ortho = parts['W_ortho_timing']

    # Causal debiased counterfactual projected strictly back to C0
    T, N = W_tot.shape
    W_debiased_c0 = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        if float(np.sum(np.abs(W_dyn[t]))) > 1e-12:
            W_debiased_c0[t] = project_c0_heavy_side(W_dyn[t], alive[t]).astype(np.float32)

    ev_tot = eval_weight_returns_4h(W_tot, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_stat = eval_weight_returns_4h(W_stat, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_stat_cs = eval_weight_returns_4h(W_stat_cs, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_stat_net = eval_weight_returns_4h(W_stat_net, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_dyn = eval_weight_returns_4h(W_dyn, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_stat_scale = eval_weight_returns_4h(W_stat_scale, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_ortho = eval_weight_returns_4h(W_ortho, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)
    ev_deb = eval_weight_returns_4h(W_debiased_c0, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year)

    prev_idx = ev_tot['eval_idx'] - 1
    wt_e = W_tot[prev_idx].astype(np.float64)
    ws_e = W_stat[prev_idx].astype(np.float64)
    wd_e = W_dyn[prev_idx].astype(np.float64)
    wsc_e = W_stat_scale[prev_idx].astype(np.float64)
    wo_e = W_ortho[prev_idx].astype(np.float64)
    tot_energy = max(float(np.sum(wt_e ** 2)), 1e-18)
    stat_var_share_pct = float(np.sum(ws_e ** 2) / tot_energy * 100.0)
    dyn_var_share_pct = float(np.sum(wd_e ** 2) / tot_energy * 100.0)
    cross_cov_share_pct = float(2.0 * np.sum(ws_e * wd_e) / tot_energy * 100.0)
    stat_dir_total_energy_pct = float(np.sum((ws_e + wsc_e) ** 2) / tot_energy * 100.0)
    ortho_var_share_pct = float(np.sum(wo_e ** 2) / tot_energy * 100.0)

    # Gross PnL attribution identity: gross_0x(W_tot) == gross_0x(W_stat) + gross_0x(W_stat_scale) + gross_0x(W_ortho)
    tot_gross_sum = float(np.sum(ev_tot['gross_0x']))
    stat_gross_sum = float(np.sum(ev_stat['gross_0x']))
    dyn_gross_sum = float(np.sum(ev_dyn['gross_0x']))
    stat_scale_gross_sum = float(np.sum(ev_stat_scale['gross_0x']))
    ortho_gross_sum = float(np.sum(ev_ortho['gross_0x']))
    if abs(tot_gross_sum) > 1e-10:
        stat_pnl_share_pct = float(stat_gross_sum / tot_gross_sum * 100.0)
        dyn_pnl_share_pct = float(dyn_gross_sum / tot_gross_sum * 100.0)
        stat_scale_pnl_share_pct = float(stat_scale_gross_sum / tot_gross_sum * 100.0)
        ortho_pnl_share_pct = float(ortho_gross_sum / tot_gross_sum * 100.0)
    else:
        stat_pnl_share_pct = 0.0
        dyn_pnl_share_pct = 0.0
        stat_scale_pnl_share_pct = 0.0
        ortho_pnl_share_pct = 0.0

    # Newey-West spanning: does Dynamic have significant alpha OVER Static, and vice versa?
    if float(np.std(ev_stat['gross_0x'])) > 1e-10 and float(np.std(ev_dyn['gross_0x'])) > 1e-10:
        dyn_on_stat = newey_west_hac_ols(
            ev_dyn['gross_0x'], ev_stat['gross_0x'][:, None], ['W_static_causal'], periods_per_year=periods_per_year
        )
        stat_on_dyn = newey_west_hac_ols(
            ev_stat['gross_0x'], ev_dyn['gross_0x'][:, None], ['W_dynamic_causal'], periods_per_year=periods_per_year
        )
        dyn_over_stat_t = dyn_on_stat['alpha_t_nw']
        dyn_over_stat_a = dyn_on_stat['alpha_ann_pct']
        stat_over_dyn_t = stat_on_dyn['alpha_t_nw']
        stat_over_dyn_a = stat_on_dyn['alpha_ann_pct']
    else:
        dyn_over_stat_t = 0.0
        dyn_over_stat_a = 0.0
        stat_over_dyn_t = 0.0
        stat_over_dyn_a = 0.0

    # Per-coin directional persistence (sign bias ratio = mean(w_j) / mean(|w_j|) in [-1, 1])
    coin_bias_rows: dict[str, dict[str, float]] = {}
    max_abs_coin_bias = 0.0
    worst_biased_coin = ''
    for j, sym in enumerate(symbols):
        wj = wt_e[:, j]
        mean_abs = float(np.mean(np.abs(wj)))
        mean_signed = float(np.mean(wj))
        persist = mean_signed / max(mean_abs, 1e-12) if mean_abs > 1e-8 else 0.0
        if abs(persist) > max_abs_coin_bias:
            max_abs_coin_bias = abs(persist)
            worst_biased_coin = str(sym)
        coin_bias_rows[str(sym)] = {
            'mean_w': round(mean_signed, 5),
            'mean_abs_w': round(mean_abs, 5),
            'sign_persistence': round(persist, 4),
            'total_net_pnl_pct': round(float(ev_tot['coin_net_pct'][j]), 2),
            'static_net_pnl_pct': round(float(ev_stat['coin_net_pct'][j]), 2),
            'dynamic_net_pnl_pct': round(float(ev_dyn['coin_net_pct'][j]), 2),
        }

    mean_abs_net_bias = float(np.mean(np.abs(np.sum(W_stat_net[prev_idx].astype(np.float64), axis=1))))

    alerts: list[str] = []
    if stat_var_share_pct >= cfg.static_var_alert_pct:
        alerts.append(f'STATIC_VARIANCE_DOMINANCE({stat_var_share_pct:.1f}%>={cfg.static_var_alert_pct:.0f}%)')
    if stat_dir_total_energy_pct >= cfg.static_var_alert_pct + 15.0 and ortho_var_share_pct < 55.0:
        alerts.append(
            f'STATIC_SCALING_ILLUSION_ALERT(stat_plus_scale={stat_dir_total_energy_pct:.1f}%, pure_ortho={ortho_var_share_pct:.1f}%)'
        )
    if stat_pnl_share_pct >= cfg.static_pnl_share_alert_pct and tot_gross_sum > 0:
        alerts.append(f'STATIC_COIN_BIAS_PNL_ALERT({stat_pnl_share_pct:.1f}%>={cfg.static_pnl_share_alert_pct:.0f}%)')
    if max_abs_coin_bias >= cfg.single_coin_bias_alert:
        alerts.append(f'PERSISTENT_SINGLE_COIN_TILT({worst_biased_coin}:{max_abs_coin_bias:.2f})')
    if mean_abs_net_bias >= cfg.net_drift_alert_abs:
        alerts.append(f'PERSISTENT_NET_DRIFT_ALERT(mean|net_bias|={mean_abs_net_bias:.4f})')

    def _slim(ev: dict[str, Any]) -> dict[str, Any]:
        return {
            k: ev[k]
            for k in ('sr_0x', 'sr_1x', 'sr_2x', 'ann_ret_1x_pct', 'mdd_1x_pct', 'calmar_1x', 'to_yr', 'mean_gross', 'max_abs_net')
        }

    return {
        'config': {
            'estimator': cfg.estimator,
            'ewma_span': cfg.ewma_span,
            'min_obs_for_bias': cfg.min_obs_for_bias,
        },
        'weight_energy_partition': {
            'static_var_share_pct': round(stat_var_share_pct, 2),
            'dynamic_var_share_pct': round(dyn_var_share_pct, 2),
            'cross_cov_share_pct': round(cross_cov_share_pct, 2),
            'static_plus_scaling_var_share_pct': round(stat_dir_total_energy_pct, 2),
            'pure_ortho_timing_var_share_pct': round(ortho_var_share_pct, 2),
            'mean_abs_static_net_bias': round(mean_abs_net_bias, 5),
            'max_abs_coin_sign_persistence': round(max_abs_coin_bias, 4),
            'most_biased_coin': worst_biased_coin,
        },
        'gross_pnl_partition': {
            'static_pnl_share_pct': round(stat_pnl_share_pct, 2),
            'dynamic_pnl_share_pct': round(dyn_pnl_share_pct, 2),
            'static_scaling_pnl_share_pct': round(stat_scale_pnl_share_pct, 2),
            'pure_ortho_timing_pnl_share_pct': round(ortho_pnl_share_pct, 2),
            'dynamic_over_static_alpha_ann_pct': round(dyn_over_stat_a, 2),
            'dynamic_over_static_t_nw': round(dyn_over_stat_t, 3),
            'static_over_dynamic_alpha_ann_pct': round(stat_over_dyn_a, 2),
            'static_over_dynamic_t_nw': round(stat_over_dyn_t, 3),
        },
        'components': {
            'Total_W': _slim(ev_tot),
            'Static_Causal_Total': _slim(ev_stat),
            'Static_CS_CoinTilt': _slim(ev_stat_cs),
            'Static_Net_Drift': _slim(ev_stat_net),
            'Static_Direction_Scaling': _slim(ev_stat_scale),
            'Dynamic_Timing_Raw': _slim(ev_dyn),
            'Pure_Ortho_Timing': _slim(ev_ortho),
            'Dynamic_Debiased_C0': _slim(ev_deb),
        },
        'per_coin_bias': coin_bias_rows,
        'alerts': alerts,
        'clean_dynamic_alpha_pass': len(alerts) == 0 and ev_ortho['sr_0x'] > 0.0,
    }


# ---------------------------------------------------------------------------
# PILLAR 2: Canonical 4-Law Factor Loadings, IdioMom Overload & Crash Radar
# ---------------------------------------------------------------------------

def _cs_vol_scaled_ls_weights(
    signal: np.ndarray,
    alive: np.ndarray,
    vol_ref: np.ndarray,
    *,
    target_gross: float = 1.0,
) -> np.ndarray:
    """Vectorized strictly causal, sign-odd cross-sectional zero-net, inverse-vol long-short weights."""
    S = np.asarray(signal, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    V = np.maximum(np.asarray(vol_ref, dtype=np.float64), 0.002)

    cnt = np.sum(AL, axis=1, keepdims=True).astype(np.float64)
    valid_row = cnt[:, 0] >= 2.0
    s_al = np.where(AL, S, 0.0)
    mu = np.divide(np.sum(s_al, axis=1, keepdims=True), np.maximum(cnt, 1.0), out=np.zeros_like(cnt), where=(cnt >= 2.0))
    diff = np.where(AL, S - mu, 0.0)
    var = np.divide(np.sum(diff ** 2, axis=1, keepdims=True), np.maximum(cnt, 1.0), out=np.zeros_like(cnt), where=(cnt >= 2.0))
    sd = np.sqrt(np.maximum(var, 0.0))

    good_sd = (sd > 1e-12) & valid_row[:, None]
    z = np.divide(diff, np.maximum(sd, 1e-12), out=np.zeros_like(S), where=good_sd & AL)
    raw = np.where(AL & good_sd, z / V, 0.0)
    raw_mu = np.divide(np.sum(raw, axis=1, keepdims=True), np.maximum(cnt, 1.0), out=np.zeros_like(cnt), where=(cnt >= 2.0))
    raw_c = np.where(AL & good_sd, raw - raw_mu, 0.0)
    gross = np.sum(np.abs(raw_c), axis=1, keepdims=True)
    W = np.divide(raw_c * float(target_gross), np.maximum(gross, 1e-12), out=np.zeros_like(S), where=(gross > 1e-12))
    return W


def build_canonical_4law_signals_and_factors(
    X_odd: np.ndarray,
    X_even: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    btc_idx: int = 0,
    *,
    odd_recipes: dict[str, dict[int, float]] | None = None,
    lowvol_even_indices: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Construct strictly causal 4-Law signals (`Carry`, `Basis`, `Crowd`, `IdioMom`) + 3 Guard factors.

    Works seamlessly on BOTH canonical 40-channel bundles AND tiny synthetic `X_odd[:, :, >=5]` tensors!
    """
    Xo = np.asarray(X_odd, dtype=np.float64)
    Xe = np.asarray(X_even, dtype=np.float64)
    T, N, C_odd = Xo.shape
    C_even = Xe.shape[2]

    if odd_recipes is None:
        if C_odd >= 35:
            recipes = CANONICAL_4LAW_ODD_RECIPES
        elif C_odd >= 5:
            # Compact synthetic layout: ch0=Carry, ch1=Basis, ch2=Crowd, ch3=IdioMom, ch4=Rev24h
            recipes = {
                'LAW_CARRY': {0: 1.0},
                'LAW_BASIS': {1: 1.0},
                'LAW_CROWD': {2: 1.0},
                'LAW_IDIOMOM': {3: 1.0},
                'GUARD_REV24H': {4: 1.0},
            }
        else:
            raise ValueError(f'X_odd must have >= 5 channels (or provide odd_recipes), got {C_odd}')
    else:
        recipes = odd_recipes

    if lowvol_even_indices is None:
        lv_idx = (3, 17) if C_even >= 18 else (0,)
    else:
        lv_idx = lowvol_even_indices

    raw_signals: dict[str, np.ndarray] = {}
    for lname, coef_map in recipes.items():
        sig = np.zeros((T, N), dtype=np.float64)
        for ch, c in coef_map.items():
            sig += float(c) * Xo[:, :, int(ch)]
        raw_signals[lname] = sig

    lv_sig = np.zeros((T, N), dtype=np.float64)
    for ch in lv_idx:
        lv_sig += (-1.0 / float(len(lv_idx))) * Xe[:, :, int(ch)]
    raw_signals['GUARD_LOWVOL'] = lv_sig

    factor_weights: dict[str, np.ndarray] = {}
    for name in ('LAW_CARRY', 'LAW_BASIS', 'LAW_CROWD', 'LAW_IDIOMOM', 'GUARD_REV24H', 'GUARD_LOWVOL'):
        factor_weights[name] = _cs_vol_scaled_ls_weights(raw_signals[name], alive, vol_ref, target_gross=1.0)

    w_btc = np.zeros((T, N), dtype=np.float64)
    w_btc[:, btc_idx] = np.where(alive[:, btc_idx], 1.0, 0.0)
    factor_weights['GUARD_BTC_MKT'] = w_btc

    # Matched-execution zero-parameter `Lin_Equal4Laws` weight tensor (strictly causal, sign-odd, C0)
    w_eq4_raw = 0.25 * (
        factor_weights['LAW_CARRY']
        + factor_weights['LAW_BASIS']
        + factor_weights['LAW_CROWD']
        + factor_weights['LAW_IDIOMOM']
    )
    return {
        'raw_signals': raw_signals,
        'factor_weights': factor_weights,
        'w_lin_eq4_unit': w_eq4_raw,
    }


def build_matched_execution_lin_eq4(
    w_lin_eq4_unit: np.ndarray,
    alive: np.ndarray,
    *,
    target_gross: float = 1.0,
    ema_alpha: float = 0.25,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 FP32 sign-odd, Hard-C0 matched-execution `Lin_Equal4Laws` benchmark."""
    W_u = np.asarray(w_lin_eq4_unit, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    T, N = W_u.shape
    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    a = float(np.clip(ema_alpha, 0.01, 1.0))

    for t in range(T):
        al = AL[t]
        wt = np.where(al, W_u[t], 0.0)
        g = float(np.sum(np.abs(wt)))
        if g > 1e-12:
            wt = wt * (float(target_gross) / g)
        w_sm = (1.0 - a) * np.where(al, w_prev, 0.0) + a * wt
        if float(np.sum(np.abs(w_sm))) <= 1e-12:
            w_prev.fill(0.0)
            continue
        w_c0 = project_c0_heavy_side(w_sm, al, max_coin=max_coin, max_gross=max_gross, max_net=max_net)
        w32 = w_c0.astype(np.float32)
        out[t] = w32
        w_prev = w32.astype(np.float64)
    return out


@dataclass(frozen=True)
class FourLawCrashConfig:
    """Thresholds & rolling window settings for 4-Law Overload & Crash-Vulnerability Radar."""

    rolling_window: int = 180              # 30d on 4h bars (for synthetic T<=96, override e.g. 24)
    idiomom_share_warn: float = 0.55       # Flag if IdioMom > 55% of 4-Law weight budget
    idiomom_share_critical: float = 0.65   # Critical crash exposure if > 65%
    rev24h_t_warn: float = 2.0             # Short-term reversal noise leak alarm
    btc_beta_warn: float = 0.05            # Market beta smuggling alarm
    lowvol_beta_warn: float = 0.08         # Low-vol beta smuggling alarm
    crash_tail_quantile: float = 0.10      # Worst-10% Mom-Crash / BTC-Crash / Alt-Squeeze bars


def diagnose_drawdown_factor_attribution(
    r_strat: np.ndarray,
    fac_ret: dict[str, np.ndarray],
    reg_7law: dict[str, Any],
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Extract top-k non-overlapping worst drawdowns and attribute each loss to canonical factors vs RL residual."""
    r = np.asarray(r_strat, dtype=np.float64)
    T = len(r)
    if T < 4:
        return []
    eq = np.cumprod(np.maximum(1.0 + r, 1e-6))
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0

    # Segment distinct underwater episodes
    episodes: list[tuple[float, int, int]] = []
    in_dd = False
    p_idx = 0
    tr_idx = 0
    tr_dd = 0.0
    for t in range(T):
        if dd[t] < -1e-9:
            if not in_dd:
                in_dd = True
                p_idx = max(0, t - 1)
                tr_idx = t
                tr_dd = float(dd[t])
            elif dd[t] < tr_dd:
                tr_idx = t
                tr_dd = float(dd[t])
        else:
            if in_dd:
                episodes.append((tr_dd, p_idx, tr_idx))
                in_dd = False
    if in_dd:
        episodes.append((tr_dd, p_idx, tr_idx))

    episodes.sort(key=lambda x: x[0])
    out: list[dict[str, Any]] = []
    fac_betas = {fn: float(reg_7law['factors'][fn]['beta']) for fn in EXTENDED_LAW_NAMES if fn in reg_7law['factors']}
    for rank_i, (depth, pi, ti) in enumerate(episodes[: int(top_k)], 1):
        sl = slice(pi + 1, ti + 1)
        tot_sum_pct = float(np.sum(r[sl]) * 100.0)
        contribs: dict[str, float] = {}
        explained_pct = 0.0
        for fn in ('LAW_CARRY', 'LAW_BASIS', 'LAW_CROWD', 'LAW_IDIOMOM', 'GUARD_REV24H'):
            c_pct = float(fac_betas.get(fn, 0.0) * np.sum(fac_ret[fn][sl]) * 100.0)
            contribs[fn] = round(c_pct, 3)
            explained_pct += c_pct
        resid_pct = tot_sum_pct - explained_pct
        contribs['RESIDUAL_RL'] = round(resid_pct, 3)
        culprit = min(contribs.items(), key=lambda kv: kv[1])[0]
        out.append({
            'rank': rank_i,
            'peak_bar': int(pi),
            'trough_bar': int(ti),
            'bars_to_trough': int(ti - pi),
            'depth_pct': round(depth * 100.0, 2),
            'simple_loss_pct': round(tot_sum_pct, 3),
            'factor_contribs_pct': contribs,
            'primary_culprit': culprit,
        })
    return out


def diagnose_4law_loadings_and_crash_risk(
    weights: np.ndarray,
    X_odd: np.ndarray,
    X_even: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    btc_idx: int = 0,
    *,
    eval_slice: slice | None = None,
    cfg: FourLawCrashConfig = FourLawCrashConfig(),
    odd_recipes: dict[str, dict[int, float]] | None = None,
    lowvol_even_indices: tuple[int, ...] | None = None,
    lin_ema_alpha: float = 0.25,
    periods_per_year: float = BARS_PER_YEAR_4H,
    precomputed_fac: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Comprehensive 4-Law weight-space + return-space spanning, IdioMom-overload & crash radar."""
    fac = (
        precomputed_fac
        if precomputed_fac is not None
        else build_canonical_4law_signals_and_factors(
            X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx,
            odd_recipes=odd_recipes, lowvol_even_indices=lowvol_even_indices,
        )
    )
    ev_strat = eval_weight_returns_4h(
        weights, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year
    )
    idx = ev_strat['eval_idx']
    prev_idx = idx - 1
    T_e = len(idx)

    # 1. Factor bar-return matrix [T_e, 7] (0x gross canonical factors)
    fac_ret: dict[str, np.ndarray] = {}
    for fname in EXTENDED_LAW_NAMES:
        fw = fac['factor_weights'][fname]
        fev = eval_weight_returns_4h(
            fw, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year
        )
        fac_ret[fname] = fev['gross_0x']

    X_4law = np.column_stack([fac_ret[n] for n in FOUR_LAW_NAMES])
    X_7law = np.column_stack([fac_ret[n] for n in EXTENDED_LAW_NAMES])

    reg_4law_net = newey_west_hac_ols(
        ev_strat['net_1x'], X_4law, list(FOUR_LAW_NAMES), periods_per_year=periods_per_year
    )
    reg_7law_net = newey_west_hac_ols(
        ev_strat['net_1x'], X_7law, list(EXTENDED_LAW_NAMES), periods_per_year=periods_per_year
    )

    # 2. Weight-Space 4-Law Projection (Full & Strictly Causal Rolling!)
    W_e = np.where(alive[prev_idx], np.asarray(weights[prev_idx], dtype=np.float64), 0.0)
    F_mats = [fac['factor_weights'][n][prev_idx] for n in FOUR_LAW_NAMES]
    N = W_e.shape[1]

    # Full-window weight-space regression: vec(W_e) ~ sum_k b_k vec(F_k)
    y_w = W_e.reshape(-1)
    X_w = np.column_stack([fm.reshape(-1) for fm in F_mats])
    b_w, _, _, _ = np.linalg.lstsq(X_w, y_w, rcond=None)
    w_hat = X_w @ b_w
    w_r2_4law = float(np.clip(1.0 - np.sum((y_w - w_hat) ** 2) / max(float(np.sum(y_w ** 2)), 1e-18), 0.0, 1.0))

    abs_b = np.abs(b_w)
    sum_abs_b = max(float(np.sum(abs_b)), 1e-12)
    law_weight_shares = {FOUR_LAW_NAMES[k]: round(float(abs_b[k] / sum_abs_b), 4) for k in range(4)}
    idiomom_weight_share = float(abs_b[3] / sum_abs_b)
    carry_block_share = float((abs_b[0] + abs_b[1] + abs_b[2]) / sum_abs_b)
    mom_to_carry_ratio = idiomom_weight_share / max(carry_block_share, 1e-6)

    # Strictly causal O(T) vectorized rolling 4-Law weight share (`<= t`) via prefix Gram & cross-moments
    win = max(6, min(int(cfg.rolling_window), T_e))
    F_e_stack = np.stack(F_mats, axis=-1)  # [T_e, N, 4]
    G_bar = np.einsum('tni,tnj->tij', F_e_stack, F_e_stack)  # [T_e, 4, 4]
    c_bar = np.einsum('tni,tn->ti', F_e_stack, W_e)          # [T_e, 4]
    e_bar = np.sum(W_e ** 2, axis=1)                         # [T_e]

    G_cs = np.concatenate([np.zeros((1, 4, 4), dtype=np.float64), np.cumsum(G_bar, axis=0)], axis=0)
    c_cs = np.concatenate([np.zeros((1, 4), dtype=np.float64), np.cumsum(c_bar, axis=0)], axis=0)
    e_cs = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(e_bar, axis=0)], axis=0)

    G_win = G_cs[win:] - G_cs[:-win]  # [M, 4, 4]
    c_win = c_cs[win:] - c_cs[:-win]  # [M, 4]
    e_win = e_cs[win:] - e_cs[:-win]  # [M]

    valid_w = e_win > 1e-14
    if np.any(valid_w):
        Gv = G_win[valid_w] + 1e-12 * np.eye(4, dtype=np.float64)[None, :, :]
        cv = c_win[valid_w]
        b_roll = np.linalg.solve(Gv, cv[:, :, None])[:, :, 0]  # [M_v, 4]
        ab_roll = np.abs(b_roll)
        roll_arr = ab_roll[:, 3] / np.maximum(np.sum(ab_roll, axis=1), 1e-12)
    else:
        roll_arr = np.array([idiomom_weight_share], dtype=np.float64)
    peak_roll_mom_share = float(np.max(roll_arr))
    frac_above_warn = float(np.mean(roll_arr > float(cfg.idiomom_share_warn)))
    frac_above_crit = float(np.mean(roll_arr > float(cfg.idiomom_share_critical)))

    # 3. Matched-Execution `Lin_Equal4Laws` Head-to-Head (Full & Across Regimes)
    target_g = max(float(ev_strat['mean_gross']), 0.25)
    w_lin4 = build_matched_execution_lin_eq4(
        fac['w_lin_eq4_unit'], alive, target_gross=target_g, ema_alpha=lin_ema_alpha
    )
    ev_lin4 = eval_weight_returns_4h(
        w_lin4, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year
    )

    r_strat = ev_strat['net_1x']
    r_lin4 = ev_lin4['net_1x']
    rl_on_lin4 = newey_west_hac_ols(r_strat, r_lin4[:, None], ['Lin_Equal4Laws'], periods_per_year=periods_per_year)
    lin4_on_rl = newey_west_hac_ols(r_lin4, r_strat[:, None], ['Strategy'], periods_per_year=periods_per_year)
    mem_full = memmel_paired_sharpe_test(r_strat, r_lin4, periods_per_year=periods_per_year)

    # 4. Regime & Momentum-Crash Vulnerability X-Ray
    r_mom = fac_ret['LAW_IDIOMOM']
    r_btc = fac_ret['GUARD_BTC_MKT']
    alt_mask = np.ones(N, dtype=bool)
    alt_mask[btc_idx] = False
    r_alt_ex_btc = (
        np.mean(np.asarray(ret1[idx][:, alt_mask], dtype=np.float64), axis=1) - r_btc
        if np.any(alt_mask) else np.zeros(T_e, dtype=np.float64)
    )
    # Causal trailing BTC trend & vol (strictly `< t`!)
    btc_full = np.asarray(ret1[:, btc_idx], dtype=np.float64)
    trend_win = max(6, min(42, T_e // 2))
    btc_trail = np.array([float(np.sum(btc_full[max(0, t - trend_win):t])) for t in idx], dtype=np.float64)
    mkt_v = np.median(np.where(alive[prev_idx], np.asarray(vol_ref[prev_idx], dtype=np.float64), np.nan), axis=1)
    mkt_v = np.nan_to_num(mkt_v, nan=0.01)

    q = float(cfg.crash_tail_quantile)
    regimes: dict[str, np.ndarray] = {
        'Bull_BTC_TrailPos': btc_trail >= 0.0,
        'Bear_BTC_TrailNeg': btc_trail < 0.0,
        'HighVol_Top25pct': mkt_v >= float(np.quantile(mkt_v, 0.75)),
        'MomCrash_Worst10pct': r_mom <= float(np.quantile(r_mom, q)),
        'BTCCrash_Worst10pct': r_btc <= float(np.quantile(r_btc, q)),
        'AltSqueeze_Top10pct': r_alt_ex_btc >= float(np.quantile(r_alt_ex_btc, 1.0 - q)),
    }

    regime_table: dict[str, dict[str, Any]] = {}
    for rname, mask in regimes.items():
        n_m = int(np.sum(mask))
        if n_m < 3:
            regime_table[rname] = {'n_bars': n_m}
            continue
        rs = r_strat[mask]
        rl = r_lin4[mask]
        sd_s = float(np.std(rs, ddof=1))
        sd_l = float(np.std(rl, ddof=1))
        sr_s = float(np.mean(rs) / sd_s * math.sqrt(float(periods_per_year))) if sd_s > 1e-12 else 0.0
        sr_l = float(np.mean(rl) / sd_l * math.sqrt(float(periods_per_year))) if sd_l > 1e-12 else 0.0
        regime_table[rname] = {
            'n_bars': n_m,
            'strat_mean_bps': round(float(np.mean(rs) * 1e4), 2),
            'lin4_mean_bps': round(float(np.mean(rl) * 1e4), 2),
            'strat_sr_1x': round(sr_s, 3),
            'lin4_sr_1x': round(sr_l, 3),
            'edge_over_lin4_bps': round(float((np.mean(rs) - np.mean(rl)) * 1e4), 2),
            'strat_win_rate_pct': round(float(np.mean(rs > 0.0) * 100.0), 1),
        }

    # Conditional IdioMom beta during Momentum-Crash bars vs Calm bars (crash concavity check!)
    mc_mask = regimes['MomCrash_Worst10pct']
    calm_mask = ~mc_mask
    def _simple_beta(y_sub: np.ndarray, x_sub: np.ndarray) -> float:
        vx = float(np.var(x_sub))
        if len(y_sub) < 3 or vx <= 1e-14:
            return 0.0
        return float(np.cov(y_sub, x_sub, ddof=0)[0, 1] / vx)

    beta_mom_crash = _simple_beta(r_strat[mc_mask], r_mom[mc_mask])
    beta_mom_calm = _simple_beta(r_strat[calm_mask], r_mom[calm_mask])
    corr_mom_crash = (
        float(np.corrcoef(r_strat[mc_mask], r_mom[mc_mask])[0, 1])
        if (int(np.sum(mc_mask)) >= 3 and float(np.std(r_strat[mc_mask])) > 1e-12 and float(np.std(r_mom[mc_mask])) > 1e-12)
        else 0.0
    )
    mom_crash_mean_bps = float(np.mean(r_strat[mc_mask]) * 1e4) if np.any(mc_mask) else 0.0
    strat_sd = max(float(np.std(r_strat, ddof=1)), 1e-12)
    mom_crash_z = float(np.mean(r_strat[mc_mask]) / strat_sd) if np.any(mc_mask) else 0.0

    # Alerts
    alerts: list[str] = []
    if idiomom_weight_share >= cfg.idiomom_share_critical or peak_roll_mom_share >= cfg.idiomom_share_critical + 0.05:
        alerts.append(
            f'IDIOMOM_OVERLOAD_CRITICAL(full={idiomom_weight_share:.2f}, peak_roll={peak_roll_mom_share:.2f})'
        )
    elif idiomom_weight_share >= cfg.idiomom_share_warn:
        alerts.append(
            f'IDIOMOM_OVERLOAD_WARN(full={idiomom_weight_share:.2f}, peak_roll={peak_roll_mom_share:.2f})'
        )
    if mom_crash_z < -0.50 and (beta_mom_crash > 0.35 or corr_mom_crash > 0.50):
        alerts.append(
            f'MOM_CRASH_VULNERABILITY(crash_z={mom_crash_z:.2f}, crash_bps={mom_crash_mean_bps:.1f}, beta_crash={beta_mom_crash:.2f})'
        )
    t_rev24 = float(reg_7law_net['factors']['GUARD_REV24H']['t_stat'])
    if abs(t_rev24) >= cfg.rev24h_t_warn:
        alerts.append(f'REV24H_NOISE_LEAK(t_NW={t_rev24:+.2f})')
    b_btc = float(reg_7law_net['factors']['GUARD_BTC_MKT']['beta'])
    if abs(b_btc) >= cfg.btc_beta_warn:
        alerts.append(f'BTC_BETA_SMUGGLING(beta={b_btc:+.4f})')
    b_lv = float(reg_7law_net['factors']['GUARD_LOWVOL']['beta'])
    if abs(b_lv) >= cfg.lowvol_beta_warn:
        alerts.append(f'LOWVOL_BETA_SMUGGLING(beta={b_lv:+.4f})')

    # 5. Worst-3 Non-Overlapping Drawdown Factor-Return Attribution
    dd_episodes = diagnose_drawdown_factor_attribution(
        r_strat, fac_ret, reg_7law_net, top_k=3
    )

    return {
        'strategy_1x': {
            'sr_0x': ev_strat['sr_0x'],
            'sr_1x': ev_strat['sr_1x'],
            'sr_2x': ev_strat['sr_2x'],
            'ann_ret_1x_pct': ev_strat['ann_ret_1x_pct'],
            'mdd_1x_pct': ev_strat['mdd_1x_pct'],
            'calmar_1x': ev_strat['calmar_1x'],
            'to_yr': ev_strat['to_yr'],
        },
        'weight_space_4law': {
            'weight_r2_4law': round(w_r2_4law, 4),
            'raw_weight_betas': {FOUR_LAW_NAMES[k]: round(float(b_w[k]), 4) for k in range(4)},
            'abs_weight_shares': law_weight_shares,
            'idiomom_weight_share': round(idiomom_weight_share, 4),
            'carry_basis_crowd_share': round(carry_block_share, 4),
            'idiomom_to_carry_block_ratio': round(mom_to_carry_ratio, 3),
            'rolling_idiomom_share_peak': round(peak_roll_mom_share, 4),
            'rolling_idiomom_frac_above_warn': round(frac_above_warn, 4),
            'rolling_idiomom_frac_above_crit': round(frac_above_crit, 4),
        },
        'return_space_4law_hac': reg_4law_net,
        'return_space_7law_guards_hac': reg_7law_net,
        'crash_concavity': {
            'beta_idiomom_during_crash': round(beta_mom_crash, 4),
            'beta_idiomom_during_calm': round(beta_mom_calm, 4),
            'corr_idiomom_during_crash': round(corr_mom_crash, 4),
            'crash_minus_calm_beta': round(beta_mom_crash - beta_mom_calm, 4),
            'mom_crash10_mean_bps': round(mom_crash_mean_bps, 2),
            'mom_crash10_z': round(mom_crash_z, 3),
        },
        'worst_drawdown_factor_attribution': dd_episodes,
        'matched_exec_lin4_head_to_head': {
            'lin4_sr_1x': ev_lin4['sr_1x'],
            'lin4_sr_2x': ev_lin4['sr_2x'],
            'lin4_to_yr': ev_lin4['to_yr'],
            'rl_over_lin4_alpha_ann_pct': rl_on_lin4['alpha_ann_pct'],
            'rl_over_lin4_t_nw': rl_on_lin4['alpha_t_nw'],
            'lin4_over_rl_alpha_ann_pct': lin4_on_rl['alpha_ann_pct'],
            'lin4_over_rl_t_nw': lin4_on_rl['alpha_t_nw'],
            'memmel_vs_lin4': mem_full,
        },
        'regime_attribution': regime_table,
        'alerts': alerts,
    }


# ---------------------------------------------------------------------------
# PILLAR 3: Strictly Pre-2024 Seed-Selection vs Equal-Bagging Diagnostics
# ---------------------------------------------------------------------------

def _validate_strictly_pre_oos_timestamps(
    timestamps: pd.DatetimeIndex | list[str] | tuple[str, ...] | None,
    *,
    hard_cutoff: str = PRE_OOS_HARD_CUTOFF,
) -> None:
    """Enforce zero OOS/blind leakage: seed-selection diagnostics MUST run strictly `< 2024-01-01`."""
    if timestamps is None:
        return
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    cutoff = pd.Timestamp(hard_cutoff, tz='UTC')
    if len(ts) > 0 and ts.max() >= cutoff:
        raise ValueError(
            f'STRICT PRE-OOS GUARD VIOLATION: max timestamp {ts.max()} >= cutoff {cutoff}. '
            'Seed-selection diagnostics must use ONLY pre-2024 train/val splits!'
        )


def _sharpe_ann(r: np.ndarray, periods_per_year: float) -> float:
    arr = np.asarray(r, dtype=np.float64).reshape(-1)
    if len(arr) < 3:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    return float(np.mean(arr) / sd * math.sqrt(float(periods_per_year))) if sd > 1e-12 else 0.0


def _softmax_weights(scores: np.ndarray, temperature: float = 0.5) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    z = (s - float(np.max(s))) / max(float(temperature), 1e-6)
    e = np.exp(np.clip(z, -40.0, 0.0))
    return e / max(float(np.sum(e)), 1e-12)


def diagnose_seed_selection_vs_bagging(
    R_val: np.ndarray,
    R_next_val: np.ndarray,
    *,
    val_timestamps: pd.DatetimeIndex | list[str] | None = None,
    next_val_timestamps: pd.DatetimeIndex | list[str] | None = None,
    W_seeds_val: np.ndarray | None = None,
    periods_per_year: float = BARS_PER_YEAR_4H,
    softmax_temp: float = 0.5,
    top_k: int | None = None,
    trim_bottom_k: int = 2,
    hard_cutoff: str = PRE_OOS_HARD_CUTOFF,
) -> dict[str, Any]:
    """Quantify WHEN & WHY causal Val-Gating outperforms vs underperforms Equal-Seed Bagging.

    Strictly operates on pre-2024 train/val splits ONLY (`val_timestamps` & `next_val_timestamps`
    must be `< 2024-01-01`).

    Inputs:
      - `R_val`: shape `[F, S, T_val]` (or `[S, T_val]` for 1 fold) — per-seed validation returns.
      - `R_next_val`: shape `[F, S, T_next]` (or `[S, T_next]`) — subsequent purged validation-block
        returns strictly BEFORE `2024-01-01` (never OOS!).
      - `W_seeds_val` (optional): shape `[S, T_w, N]` — seed weight tensors for cosine diversity.

    Theory (Correlation-Adjusted James-Stein Variance Components):
      Across `S` seeds evaluated over `T_val` bars with average pairwise return correlation `rho_bar`:
        Var_obs(SR_bar) = sigma_true^2 + SE_rel^2
        SE_rel^2 ≈ ((1 + 0.5 * SR_mean^2) / T_val) * (1 - rho_bar)
        ICC_seed = lambda_js* = clip(max(0, Var_obs - SE_rel^2) / max(Var_obs, 1e-12), 0, 1)
      When `lambda_js*` is low (< 0.25) and no degenerate left-tail outliers exist, Val-Gating
      overfits pure estimation noise -> `USE_EQWT` dominates!
      When `dead_seed_count >= 1` (robust MAD z < -2.5), `USE_TRIMMED_MEAN` dominates!
      When `lambda_js* >= 0.60`, true cross-seed skill dispersion dominates noise -> `USE_VALGATED`
      or `USE_SHRINK_JS` dominates!
    """
    _validate_strictly_pre_oos_timestamps(val_timestamps, hard_cutoff=hard_cutoff)
    _validate_strictly_pre_oos_timestamps(next_val_timestamps, hard_cutoff=hard_cutoff)

    rv = np.asarray(R_val, dtype=np.float64)
    rn = np.asarray(R_next_val, dtype=np.float64)
    if rv.ndim == 2:
        rv = rv[None, :, :]
        rn = rn[None, :, :]
    if rv.ndim != 3 or rn.ndim != 3 or rv.shape[:2] != rn.shape[:2]:
        raise ValueError(f'Shape mismatch: R_val={rv.shape}, R_next_val={rn.shape}')

    F, S, T_val = rv.shape
    T_next = rn.shape[2]
    if S < 3 or T_val < 6 or T_next < 6:
        raise ValueError(f'Need S>=3, T_val>=6, T_next>=6; got F={F}, S={S}, T_val={T_val}, T_next={T_next}')

    k_top = top_k if top_k is not None else max(2, S // 3)
    k_trim = max(1, min(int(trim_bottom_k), S - 2))

    icc_list: list[float] = []
    rho_bar_list: list[float] = []
    neff_list: list[float] = []
    spearman_list: list[float] = []
    dead_seed_counts: list[int] = []
    winners_curse_gaps: list[float] = []

    agg_names = ('EqWt', 'ValGated_Softmax', 'ValGated_TopK', 'Shrink_JS', 'TrimmedMean')
    agg_next_srs: dict[str, list[float]] = {k: [] for k in agg_names}
    agg_next_concat: dict[str, list[np.ndarray]] = {k: [] for k in agg_names}
    fold_details: list[dict[str, Any]] = []

    for f in range(F):
        rf = rv[f]  # [S, T_val]
        nf = rn[f]  # [S, T_next]

        # Per-bar Sharpe (non-annualized) & annualized Sharpe on val and next_val
        sr_val_bar = np.array(
            [float(np.mean(rf[s]) / max(float(np.std(rf[s], ddof=1)), 1e-12)) for s in range(S)],
            dtype=np.float64,
        )
        sr_val_ann = sr_val_bar * math.sqrt(float(periods_per_year))
        sr_next_ann = np.array([_sharpe_ann(nf[s], periods_per_year) for s in range(S)], dtype=np.float64)

        # Pairwise inter-seed return correlation
        corr_mat = np.corrcoef(rf)
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        off_diag = corr_mat[~np.eye(S, dtype=bool)]
        rho_bar = float(np.clip(np.mean(off_diag), -0.99, 0.999)) if len(off_diag) else 0.0
        n_eff = float(S / (1.0 + (S - 1.0) * max(rho_bar, 0.0)))

        # Correlation-adjusted variance-components / James-Stein optimal shrinkage
        var_obs = float(np.var(sr_val_bar, ddof=1))
        sr_mean_bar = float(np.mean(sr_val_bar))
        se_rel_sq = ((1.0 + 0.5 * (sr_mean_bar ** 2)) / float(T_val)) * max(1.0 - rho_bar, 0.01)
        var_true = max(0.0, var_obs - se_rel_sq)
        lambda_js = float(np.clip(var_true / max(var_obs, 1e-12), 0.0, 1.0))

        # Left-tail degenerate/collapsed seed detection (calibrated against analytical SE_rel_ann!)
        se_rel_ann = math.sqrt(max(se_rel_sq * float(periods_per_year), 1e-12))
        med_sr = float(np.median(sr_val_ann))
        mad = float(np.median(np.abs(sr_val_ann - med_sr)))
        q75, q25 = np.percentile(sr_val_ann, [75.0, 25.0])
        iqr_sd = float(q75 - q25) / 1.3489795
        robust_sd = max(1.4826 * mad, 0.75 * iqr_sd, 1.25 * se_rel_ann, 0.30)
        z_robust = (sr_val_ann - med_sr) / robust_sd
        dead_mask = (z_robust < -3.0) & (sr_val_ann < med_sr - max(1.5, 2.0 * se_rel_ann))
        n_dead = int(np.sum(dead_mask))

        # Val -> NextVal rank stability & Winner's Curse Gap
        sp_rho, _ = stats.spearmanr(sr_val_ann, sr_next_ann)
        sp_rho = 0.0 if not np.isfinite(sp_rho) else float(sp_rho)
        best_s = int(np.argmax(sr_val_ann))
        wc_gap = float(sr_val_ann[best_s] - sr_next_ann[best_s])

        # Build the 5 strictly causal seed weight vectors from R_val ONLY
        w_eq = np.full(S, 1.0 / float(S), dtype=np.float64)
        w_sm = _softmax_weights(sr_val_ann, temperature=softmax_temp)
        w_topk = np.zeros(S, dtype=np.float64)
        w_topk[np.argsort(sr_val_ann)[::-1][:k_top]] = 1.0 / float(k_top)
        w_js = lambda_js * w_sm + (1.0 - lambda_js) * w_eq
        w_trim = np.zeros(S, dtype=np.float64)
        w_trim[np.argsort(sr_val_ann)[k_trim:]] = 1.0 / float(S - k_trim)

        weights_map = {
            'EqWt': w_eq,
            'ValGated_Softmax': w_sm,
            'ValGated_TopK': w_topk,
            'Shrink_JS': w_js,
            'TrimmedMean': w_trim,
        }
        fold_sr_map: dict[str, float] = {}
        for aname, aw in weights_map.items():
            r_port_next = aw @ nf
            sr_p = _sharpe_ann(r_port_next, periods_per_year)
            agg_next_srs[aname].append(sr_p)
            agg_next_concat[aname].append(r_port_next)
            fold_sr_map[aname] = round(sr_p, 4)

        icc_list.append(lambda_js)
        rho_bar_list.append(rho_bar)
        neff_list.append(n_eff)
        spearman_list.append(sp_rho)
        dead_seed_counts.append(n_dead)
        winners_curse_gaps.append(wc_gap)
        fold_details.append({
            'fold': int(f),
            'mean_val_sr': round(float(np.mean(sr_val_ann)), 3),
            'std_val_sr': round(float(np.std(sr_val_ann, ddof=1)), 3),
            'mean_seed_corr': round(rho_bar, 4),
            'n_eff_seeds': round(n_eff, 2),
            'lambda_js_star': round(lambda_js, 4),
            'n_degenerate_seeds': n_dead,
            'val_to_next_spearman': round(sp_rho, 4),
            'winners_curse_gap_sr': round(wc_gap, 3),
            'next_val_sr': fold_sr_map,
        })

    # Optional seed weight-space cosine diversity
    weight_cos_div: dict[str, float] | None = None
    if W_seeds_val is not None:
        Ws = np.asarray(W_seeds_val, dtype=np.float64)
        flat = Ws.reshape(Ws.shape[0], -1)
        norms = np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
        cos_mat = (flat / norms) @ (flat / norms).T
        off_c = cos_mat[~np.eye(Ws.shape[0], dtype=bool)]
        weight_cos_div = {
            'mean_pairwise_weight_cosine': round(float(np.mean(off_c)), 4),
            'min_pairwise_weight_cosine': round(float(np.min(off_c)), 4),
            'max_pairwise_weight_cosine': round(float(np.max(off_c)), 4),
        }

    mean_lambda_js = float(np.mean(icc_list))
    mean_dead = float(np.mean(dead_seed_counts))
    mean_spearman = float(np.mean(spearman_list))
    agg_summary = {
        aname: {
            'mean_fold_next_sr': round(float(np.mean(agg_next_srs[aname])), 4),
            'pooled_next_sr': round(_sharpe_ann(np.concatenate(agg_next_concat[aname]), periods_per_year), 4),
            'win_rate_vs_eqwt_pct': round(
                float(np.mean(np.array(agg_next_srs[aname]) > np.array(agg_next_srs['EqWt'])) * 100.0), 1
            ),
        }
        for aname in agg_names
    }

    # Deterministic, transparent pre-2024 policy recommendation (purely from pre-OOS telemetry!)
    if mean_dead >= 0.5 and mean_lambda_js < 0.70:
        recommendation = 'USE_TRIMMED_MEAN'
        rationale = (
            f'Degenerate left-tail seeds detected (avg {mean_dead:.2f}/fold) with moderate skill '
            f'reliability (lambda_js*={mean_lambda_js:.2f}); TrimmedMean removes dead seeds without chasing top-seed noise.'
        )
    elif mean_lambda_js < 0.25:
        recommendation = 'USE_EQWT'
        rationale = (
            f'Low validation skill reliability (lambda_js*={mean_lambda_js:.2f} < 0.25, '
            f'Spearman={mean_spearman:+.2f}); ValGating mostly chases estimation noise -> Equal-Seed Bagging dominates.'
        )
    elif mean_lambda_js < 0.60:
        recommendation = 'USE_SHRINK_JS'
        rationale = (
            f'Intermediate skill reliability (lambda_js*={mean_lambda_js:.2f} in [0.25, 0.60]); '
            'James-Stein Shrink50 balances skill selection against estimation noise.'
        )
    else:
        recommendation = 'USE_VALGATED'
        rationale = (
            f'High cross-seed skill reliability (lambda_js*={mean_lambda_js:.2f} >= 0.60, '
            f'Spearman={mean_spearman:+.2f}); causal ValGating adds genuine selection alpha.'
        )

    return {
        'n_folds': int(F),
        'n_seeds': int(S),
        't_val_bars': int(T_val),
        't_next_val_bars': int(T_next),
        'summary': {
            'mean_seed_corr': round(float(np.mean(rho_bar_list)), 4),
            'mean_n_eff_seeds': round(float(np.mean(neff_list)), 2),
            'mean_icc_lambda_js_star': round(mean_lambda_js, 4),
            'mean_degenerate_seeds_per_fold': round(mean_dead, 2),
            'mean_val_to_next_spearman': round(mean_spearman, 4),
            'mean_winners_curse_gap_sr': round(float(np.mean(winners_curse_gaps)), 3),
            'recommended_aggregator': recommendation,
            'rationale': rationale,
        },
        'aggregator_comparison_pre2024': agg_summary,
        'weight_cosine_diversity': weight_cos_div,
        'folds': fold_details,
    }


def audit_v18_trainer_pre2024_val_weights(
    val_weights_by_fold: list[np.ndarray],
    ret1_by_fold: list[np.ndarray],
    funding_by_fold: list[np.ndarray],
    vol_ref_by_fold: list[np.ndarray],
    alive_by_fold: list[np.ndarray],
    timestamps_by_fold: list[pd.DatetimeIndex],
    *,
    purge_bars: int = 6,
    select_frac: float = 0.50,
    periods_per_year: float = BARS_PER_YEAR_4H,
    hard_cutoff: str = PRE_OOS_HARD_CUTOFF,
) -> dict[str, Any]:
    """Plug-and-play Pillar 3 adapter for `Opt-11` (`train_v18_gpu.py`) pre-2024 fold validation weights.

    Each fold's pre-2024 validation window `[S, T_val, N]` is strictly verified `< 2024-01-01`,
    evaluated to costed 1x net bar returns per seed, split chronologically into a `val_select`
    prefix and a purged `val_holdout` suffix separated by `purge_bars >= 1`, and passed directly
    into `diagnose_seed_selection_vs_bagging` alongside inter-seed weight cosine diversity!
    """
    if len(val_weights_by_fold) == 0:
        raise ValueError('val_weights_by_fold must be non-empty')
    if int(purge_bars) < 1:
        raise ValueError(f'purge_bars must be >= 1 for purged nested pre-2024 CV, got {purge_bars}')

    rv_list: list[np.ndarray] = []
    rn_list: list[np.ndarray] = []
    min_tv = 10**9
    min_tn = 10**9
    for fi in range(len(val_weights_by_fold)):
        _validate_strictly_pre_oos_timestamps(timestamps_by_fold[fi], hard_cutoff=hard_cutoff)
        W_s = np.asarray(val_weights_by_fold[fi], dtype=np.float64)  # [S, T_f, N]
        S, T_f, _ = W_s.shape
        seed_rets = []
        for s in range(S):
            ev_s = eval_weight_returns_4h(
                W_s[s], ret1_by_fold[fi], funding_by_fold[fi], vol_ref_by_fold[fi], alive_by_fold[fi],
                periods_per_year=periods_per_year,
            )
            seed_rets.append(ev_s['net_1x'])
        R_mat = np.stack(seed_rets, axis=0)  # [S, T_f - 1]
        T_r = R_mat.shape[1]
        cut = int(round(float(select_frac) * float(T_r - int(purge_bars))))
        if cut < 6 or (T_r - cut - int(purge_bars)) < 6:
            raise ValueError(f'Fold {fi} validation length T_r={T_r} too short for purge_bars={purge_bars}')
        rv_f = R_mat[:, :cut]
        rn_f = R_mat[:, cut + int(purge_bars) :]
        min_tv = min(min_tv, rv_f.shape[1])
        min_tn = min(min_tn, rn_f.shape[1])
        rv_list.append(rv_f)
        rn_list.append(rn_f)

    # Align across folds to common tail lengths for clean [F, S, T] tensor
    R_val = np.stack([x[:, -min_tv:] for x in rv_list], axis=0)
    R_next = np.stack([x[:, :min_tn] for x in rn_list], axis=0)
    rep = diagnose_seed_selection_vs_bagging(
        R_val,
        R_next,
        W_seeds_val=np.asarray(val_weights_by_fold[-1], dtype=np.float64),
        periods_per_year=periods_per_year,
        hard_cutoff=hard_cutoff,
    )
    rep['adapter_meta'] = {
        'purge_bars': int(purge_bars),
        'select_frac': float(select_frac),
        'hard_cutoff': str(hard_cutoff),
    }
    return rep


def compare_v18_vs_v16_mechanistic_delta(
    baseline_rep: dict[str, Any],
    candidate_rep: dict[str, Any],
) -> dict[str, Any]:
    """Structured promotion delta comparing a V18 candidate against a V16/V17 mechanistic baseline."""
    b1 = baseline_rep['pillar1_dynamic_vs_static_bias']
    c1 = candidate_rep['pillar1_dynamic_vs_static_bias']
    b2 = baseline_rep['pillar2_four_law_and_crash_radar']
    c2 = candidate_rep['pillar2_four_law_and_crash_radar']
    b4a = baseline_rep['pillar4a_film_crash_gating']
    c4a = candidate_rep['pillar4a_film_crash_gating']
    bg = baseline_rep['v18_mechanistic_gates']
    cg = candidate_rep['v18_mechanistic_gates']

    deltas = {
        'delta_sr_1x': round(c2['strategy_1x']['sr_1x'] - b2['strategy_1x']['sr_1x'], 4),
        'delta_sr_2x': round(c2['strategy_1x']['sr_2x'] - b2['strategy_1x']['sr_2x'], 4),
        'delta_mdd_pct': round(c2['strategy_1x']['mdd_1x_pct'] - b2['strategy_1x']['mdd_1x_pct'], 2),
        'delta_static_var_pct': round(
            c1['weight_energy_partition']['static_var_share_pct'] - b1['weight_energy_partition']['static_var_share_pct'], 2
        ),
        'delta_pure_ortho_var_pct': round(
            c1['weight_energy_partition']['pure_ortho_timing_var_share_pct']
            - b1['weight_energy_partition']['pure_ortho_timing_var_share_pct'], 2
        ),
        'delta_idiomom_share': round(
            c2['weight_space_4law']['idiomom_weight_share'] - b2['weight_space_4law']['idiomom_weight_share'], 4
        ),
        'delta_mom_crash10_z': round(
            c2['crash_concavity']['mom_crash10_z'] - b2['crash_concavity']['mom_crash10_z'], 3
        ),
        'delta_abs_t_rev24h': round(
            abs(c2['return_space_7law_guards_hac']['factors']['GUARD_REV24H']['t_stat'])
            - abs(b2['return_space_7law_guards_hac']['factors']['GUARD_REV24H']['t_stat']), 3
        ),
        'delta_rl_over_lin4_t': round(
            c2['matched_exec_lin4_head_to_head']['rl_over_lin4_t_nw']
            - b2['matched_exec_lin4_head_to_head']['rl_over_lin4_t_nw'], 3
        ),
        'delta_film_mom_vol': round(
            c4a['film_key_interactions']['gamma_IdioMom_x_Vol']
            - b4a['film_key_interactions']['gamma_IdioMom_x_Vol'], 4
        ),
        'delta_gates_passed': int(cg['gates_passed'] - bg['gates_passed']),
    }

    new_blockers = [g for g in cg['blocker_failures'] if g not in bg['blocker_failures']]
    resolved_blockers = [g for g in bg['blocker_failures'] if g not in cg['blocker_failures']]

    if cg['blocker_failures'] and (new_blockers or not resolved_blockers):
        verdict = 'REJECT_V18_BLOCKER'
    elif (not cg['blocker_failures']) and (resolved_blockers or deltas['delta_gates_passed'] > 0 or deltas['delta_sr_1x'] >= 0.0):
        verdict = 'PROMOTE_V18'
    else:
        verdict = 'HOLD_V18_NEUTRAL'

    return {
        'baseline_name': baseline_rep.get('name', 'baseline'),
        'candidate_name': candidate_rep.get('name', 'candidate'),
        'baseline_status': bg['status'],
        'candidate_status': cg['status'],
        'new_blocker_regressions': new_blockers,
        'resolved_blockers': resolved_blockers,
        'deltas': deltas,
        'promotion_verdict': verdict,
    }


# ---------------------------------------------------------------------------
# PILLAR 4: Crash-Regime FiLM Interaction Probe & Causal 4-Law Budget Guard
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FourLawBudgetGuardConfig:
    """Strictly causal, 0.00e+00 FP32 sign-odd Soft 4-Law Factor-Budget Guard config."""

    ewma_span: int = 36              # 6-day causal EWMA on 4h Gram/cross-moment matrices
    min_obs: int = 6                 # Warmup bars before guard activates
    max_idiomom_share: float = 0.55  # Zero intervention whenever causal IdioMom share <= 55%
    max_trim_frac: float = 0.75      # Cap single-bar IdioMom projection trim fraction
    ridge_reg: float = 1e-4          # Tikhonov stabilization on 4x4 Gram matrix
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05


def apply_causal_4law_budget_guard(
    weights: np.ndarray,
    X_odd: np.ndarray,
    X_even: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    btc_idx: int = 0,
    *,
    cfg: FourLawBudgetGuardConfig = FourLawBudgetGuardConfig(),
    odd_recipes: dict[str, dict[int, float]] | None = None,
    return_diagnostics: bool = False,
    precomputed_fac: dict[str, Any] | None = None,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Strictly causal, 0.00e+00 FP32 sign-odd, Hard-C0 Soft 4-Law Factor-Budget Guard.

    Mathematical Symmetry Proof:
      Let F[t] in R^{N x 4} be the strictly causal sign-odd 4-Law weight basis at bar t.
      Under sign-flip `(X_odd, W) -> (-X_odd, -W)`:
        - `F[t] -> -F[t]` (sign-odd)
        - `G[t] = F[t]^T F[t]` is SIGN-EVEN (`(-F)^T(-F) = +F^T F`)
        - `c[t] = F[t]^T W[t]` is SIGN-EVEN (`(-F)^T(-W) = +F^T W`)
      Therefore the causal EWMA regression loadings `b[t] = (G_ewma[t] + reg*I)^{-1} c_ewma[t]`
      and IdioMom budget share `s_mom[t] = |b_mom[t]| / sum_k |b_k[t]|` are EXACTLY SIGN-EVEN!
      Whenever `s_mom[t] > max_idiomom_share`, we trim ONLY the excess IdioMom component:
        `W_guard[t] = W[t] - excess_frac[t] * b_mom[t] * F_idiomom[t]`
      which is EXACTLY SIGN-ODD (`even * even * odd = odd`), followed by Heavy-Side Hard C0!
      On balanced bars (`s_mom[t] <= max_idiomom_share`), `excess_frac == 0` -> ZERO distortion!
    """
    fac = (
        precomputed_fac
        if precomputed_fac is not None
        else build_canonical_4law_signals_and_factors(
            X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx, odd_recipes=odd_recipes
        )
    )
    W = np.asarray(weights, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    T, N = W.shape

    F_stack = np.stack([fac['factor_weights'][n] for n in FOUR_LAW_NAMES], axis=-1)  # [T, N, 4]
    out = np.zeros((T, N), dtype=np.float32)

    decay = 2.0 / (float(max(cfg.ewma_span, 2)) + 1.0)
    G_ewma = np.zeros((4, 4), dtype=np.float64)
    c_ewma = np.zeros(4, dtype=np.float64)
    n_obs = 0
    reg_eye = float(cfg.ridge_reg) * np.eye(4, dtype=np.float64)

    triggered_bars = 0
    active_bars = 0
    max_s_mom = 0.0
    trim_fracs: list[float] = []

    for t in range(T):
        al = AL[t]
        wt = np.where(al, W[t], 0.0)
        if float(np.sum(np.abs(wt))) <= 1e-12:
            continue
        active_bars += 1
        Ft = np.where(al[:, None], F_stack[t], 0.0)  # [N, 4]
        Gt = Ft.T @ Ft
        ct = Ft.T @ wt
        n_obs += 1
        if n_obs == 1:
            G_ewma = Gt
            c_ewma = ct
        else:
            G_ewma = (1.0 - decay) * G_ewma + decay * Gt
            c_ewma = (1.0 - decay) * c_ewma + decay * ct

        w_adj = wt
        if n_obs >= int(cfg.min_obs):
            b_t = np.linalg.solve(G_ewma + reg_eye, c_ewma)
            abs_b = np.abs(b_t)
            denom = float(np.sum(abs_b))
            if denom > 1e-10:
                s_mom = float(abs_b[3] / denom)
                max_s_mom = max(max_s_mom, s_mom)
                cap = float(cfg.max_idiomom_share)
                if s_mom > cap and abs_b[3] > 1e-10:
                    other = float(abs_b[0] + abs_b[1] + abs_b[2])
                    # Target |b_mom_new| such that |b_mom_new| / (other + |b_mom_new|) == cap
                    b_mom_target = (cap / max(1.0 - cap, 1e-6)) * other
                    excess_frac = float(np.clip(1.0 - b_mom_target / abs_b[3], 0.0, float(cfg.max_trim_frac)))
                    if excess_frac > 1e-9:
                        triggered_bars += 1
                        trim_fracs.append(excess_frac)
                        w_adj = wt - excess_frac * float(b_t[3]) * Ft[:, 3]

        w_c0 = project_c0_heavy_side(
            w_adj, al, max_coin=cfg.max_coin, max_gross=cfg.max_gross, max_net=cfg.max_net
        )
        out[t] = w_c0.astype(np.float32)

    if return_diagnostics:
        diag = {
            'active_bars': int(active_bars),
            'triggered_bars': int(triggered_bars),
            'trigger_rate_pct': round(float(triggered_bars / max(active_bars, 1) * 100.0), 2),
            'max_causal_idiomom_share': round(max_s_mom, 4),
            'mean_trim_frac_when_triggered': round(float(np.mean(trim_fracs)) if trim_fracs else 0.0, 4),
        }
        return out, diag
    return out


def diagnose_film_crash_gating(
    weights: np.ndarray,
    X_odd: np.ndarray,
    X_even: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    btc_idx: int = 0,
    *,
    eval_slice: slice | None = None,
    odd_recipes: dict[str, dict[int, float]] | None = None,
    even_specs: tuple[tuple[str, int], ...] | None = None,
    procyclical_mom_vol_warn: float = 0.08,
    precomputed_fac: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Open the FiLM black box via sign-odd bilinear `4-Law x Even` interactions + Lag-1 MDP memory.

    Checks whether the policy learned economically sound risk-gating (e.g., shrinking Momentum/Basis
    in vol spikes, tilting Momentum to MegaCaps & Carry to MidCaps) vs dangerous pro-cyclical
    `IdioMom x Vol` crash amplification!
    """
    fac = (
        precomputed_fac
        if precomputed_fac is not None
        else build_canonical_4law_signals_and_factors(
            X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx, odd_recipes=odd_recipes
        )
    )
    W = np.asarray(weights, dtype=np.float64)
    Xe = np.asarray(X_even, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    T, N = W.shape
    C_even = Xe.shape[2]

    if even_specs is None:
        if C_even >= 15:
            e_specs = CANONICAL_FILM_EVEN_SPECS
        else:
            fallback_names = ('E_VOL_ABS', 'E_LIQ_RANK', 'E_FUND_ABS', 'E_DISP_MOM')
            e_specs = tuple((fallback_names[i], i) for i in range(min(C_even, 4)))
    else:
        e_specs = even_specs

    if eval_slice is None:
        idx = np.arange(1, T, dtype=np.int64)
    else:
        idx = np.arange(T, dtype=np.int64)[eval_slice]
        idx = idx[idx >= 1]
    prev_idx = idx - 1

    al_e = AL[prev_idx]
    w_e = np.where(al_e, W[prev_idx], 0.0)
    w_lag1 = np.where(al_e, W[np.maximum(prev_idx - 1, 0)], 0.0)
    mask_flat = al_e.reshape(-1)
    y = w_e.reshape(-1)[mask_flat]
    y_norm_sq = max(float(np.sum(y ** 2)), 1e-18)

    # Standardize 4-Law odd signals on alive entries (strictly sign-odd)
    odd_cols: list[np.ndarray] = []
    for lname in FOUR_LAW_NAMES:
        fm = fac['factor_weights'][lname][prev_idx]
        v = fm.reshape(-1)[mask_flat]
        sd = max(float(np.std(v)), 1e-8)
        odd_cols.append(v / sd)
    X_lin = np.column_stack(odd_cols)  # [M, 4]

    # Standardize Even conditioning states (strictly sign-even!)
    even_cols: dict[str, np.ndarray] = {}
    for ename, ech in e_specs:
        ev = Xe[prev_idx, :, int(ech)].reshape(-1)[mask_flat]
        ev_c = ev - float(np.mean(ev))
        sd = max(float(np.std(ev_c)), 1e-8)
        even_cols[ename] = ev_c / sd

    # Sign-odd bilinear FiLM features: Odd_k * Even_m
    bilin_cols: list[np.ndarray] = []
    bilin_names: list[str] = []
    for k, lname in enumerate(FOUR_LAW_NAMES):
        for ename, _ in e_specs:
            prod = odd_cols[k] * even_cols[ename]
            sd = max(float(np.std(prod)), 1e-8)
            bilin_cols.append(prod / sd)
            bilin_names.append(f'{lname}__x__{ename}')

    # Stage 1: Linear 4-Law R²
    b1, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    r2_lin = float(np.clip(1.0 - np.sum((y - X_lin @ b1) ** 2) / y_norm_sq, 0.0, 1.0))

    # Stage 2: Linear 4-Law + FiLM Bilinear R² (standardized coefficients in units of std(y))
    y_sd = max(float(np.std(y)), 1e-12)
    X_s2 = np.column_stack([X_lin] + bilin_cols) if bilin_cols else X_lin
    b2, _, _, _ = np.linalg.lstsq(X_s2, y, rcond=None)
    r2_film = float(np.clip(1.0 - np.sum((y - X_s2 @ b2) ** 2) / y_norm_sq, 0.0, 1.0))
    film_delta_r2 = max(0.0, r2_film - r2_lin)

    # Extract normalized FiLM interaction loadings (beta / std(y))
    film_coefs: dict[str, float] = {}
    for j, bname in enumerate(bilin_names):
        film_coefs[bname] = round(float(b2[4 + j] / y_sd), 4)

    # Stage 3: Add Lag-1 MDP Portfolio Memory `W_{t-1}`
    w_l1_flat = w_lag1.reshape(-1)[mask_flat]
    X_s3 = np.column_stack([X_s2, w_l1_flat])
    b3, _, _, _ = np.linalg.lstsq(X_s3, y, rcond=None)
    r2_mdp = float(np.clip(1.0 - np.sum((y - X_s3 @ b3) ** 2) / y_norm_sq, 0.0, 1.0))
    mdp_delta_r2 = max(0.0, r2_mdp - r2_film)
    mdp_beta_lag1 = float(b3[-1])

    # Mechanistic crash-gating health checks
    mom_vol_gamma = film_coefs.get('LAW_IDIOMOM__x__E_VOL_ABS', 0.0)
    basis_vol_gamma = film_coefs.get('LAW_BASIS__x__E_VOL_ABS', 0.0)
    crowd_fund_gamma = film_coefs.get('LAW_CROWD__x__E_FUND_ABS', 0.0)
    mom_liq_gamma = film_coefs.get('LAW_IDIOMOM__x__E_LIQ_RANK', 0.0)
    carry_liq_gamma = film_coefs.get('LAW_CARRY__x__E_LIQ_RANK', 0.0)
    liq_tilt_sep = mom_liq_gamma - carry_liq_gamma

    alerts: list[str] = []
    if mom_vol_gamma > float(procyclical_mom_vol_warn):
        alerts.append(f'PROCYCLICAL_MOM_VOL_AMPLIFIER(gamma={mom_vol_gamma:+.3f}>+{procyclical_mom_vol_warn:.2f})')

    return {
        'r2_partition': {
            'stage1_4law_linear_r2': round(r2_lin, 4),
            'stage2_plus_film_bilinear_r2': round(r2_film, 4),
            'film_incremental_r2': round(film_delta_r2, 4),
            'stage3_plus_mdp_lag1_r2': round(r2_mdp, 4),
            'mdp_memory_incremental_r2': round(mdp_delta_r2, 4),
            'mdp_beta_lag1': round(mdp_beta_lag1, 4),
        },
        'film_key_interactions': {
            'gamma_IdioMom_x_Vol': round(mom_vol_gamma, 4),
            'gamma_Basis_x_Vol': round(basis_vol_gamma, 4),
            'gamma_Crowd_x_FundAbs': round(crowd_fund_gamma, 4),
            'gamma_IdioMom_x_LiqRank': round(mom_liq_gamma, 4),
            'gamma_Carry_x_LiqRank': round(carry_liq_gamma, 4),
            'liq_tilt_separation_Mom_minus_Carry': round(liq_tilt_sep, 4),
        },
        'all_film_bilinear_loadings': film_coefs,
        'alerts': alerts,
    }


# ---------------------------------------------------------------------------
# PILLAR 5: Pre-2024 Transfer Sign-Stability & 8-Gate V18 Mechanistic Scorecard
# ---------------------------------------------------------------------------

def _cross_sectional_ic_series(
    X_ch: np.ndarray,
    fwd_ret: np.ndarray,
    alive: np.ndarray,
) -> np.ndarray:
    """Vectorized bar-by-bar cross-sectional Pearson IC on alive finite coins (`[M]` array)."""
    X = np.asarray(X_ch, dtype=np.float64)
    Y = np.asarray(fwd_ret, dtype=np.float64)
    mask = np.asarray(alive, dtype=bool) & np.isfinite(X) & np.isfinite(Y)
    cnt = np.sum(mask, axis=1, keepdims=True).astype(np.float64)
    valid_t = cnt[:, 0] >= 4.0
    if not np.any(valid_t):
        return np.empty(0, dtype=np.float64)

    xm = np.where(mask, X, 0.0)
    ym = np.where(mask, Y, 0.0)
    mx = np.divide(np.sum(xm, axis=1, keepdims=True), np.maximum(cnt, 1.0), out=np.zeros_like(cnt), where=(cnt >= 4.0))
    my = np.divide(np.sum(ym, axis=1, keepdims=True), np.maximum(cnt, 1.0), out=np.zeros_like(cnt), where=(cnt >= 4.0))
    dx = np.where(mask, X - mx, 0.0)
    dy = np.where(mask, Y - my, 0.0)
    vx = np.sum(dx ** 2, axis=1)
    vy = np.sum(dy ** 2, axis=1)
    denom = np.sqrt(np.maximum(vx * vy, 0.0))
    ok = valid_t & (denom > 1e-24)
    if not np.any(ok):
        return np.empty(0, dtype=np.float64)
    return (np.sum(dx[ok] * dy[ok], axis=1) / denom[ok]).astype(np.float64)


def _forward_cum_return(ret1: np.ndarray, horizon: int) -> np.ndarray:
    """Compute forward `horizon`-bar compounded return starting at `t+1`: prod_{k=1..h}(1+r_{t+k}) - 1."""
    R = np.asarray(ret1, dtype=np.float64)
    T, N = R.shape
    h = max(1, int(horizon))
    out = np.full((T, N), np.nan, dtype=np.float64)
    if T <= h:
        return out
    log1p = np.log1p(np.clip(R, -0.95, 10.0))
    cs = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(log1p, axis=0)])
    # At decision bar t, forward return over bars t+1 .. t+h is exp(cs[t+h+1] - cs[t+1]) - 1
    out[: T - h] = np.expm1(cs[h + 1 :] - cs[1 : T - h + 1])
    return out


def diagnose_transfer_factor_sign_stability(
    X_odd_src: np.ndarray,
    ret1_src: np.ndarray,
    alive_src: np.ndarray,
    X_odd_tgt: np.ndarray,
    ret1_tgt: np.ndarray,
    alive_tgt: np.ndarray,
    *,
    timestamps: pd.DatetimeIndex | list[str] | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
    horizons: tuple[int, ...] = (1, 6, 42),
    t_sig_thresh: float = 1.5,
    hard_cutoff: str = PRE_OOS_HARD_CUTOFF,
) -> dict[str, Any]:
    """Strictly pre-2024 cross-universe (`U44 -> U16`) channel IC & sign-flip transfer audit.

    Enforces `timestamps < hard_cutoff` (`2024-01-01`). Quantifies which odd channels flip sign
    between source and target universes at short horizons (e.g., `Micro4`) vs longer horizons (`7d`),
    and emits `OVERPRUNING_TRAP_WARNING` if naive auto-masking would strip > 40% of channels.
    """
    _validate_strictly_pre_oos_timestamps(timestamps, hard_cutoff=hard_cutoff)
    Xs = np.asarray(X_odd_src, dtype=np.float64)
    Xt = np.asarray(X_odd_tgt, dtype=np.float64)
    if Xs.shape[2] != Xt.shape[2]:
        raise ValueError(f'Channel mismatch: src={Xs.shape[2]} vs tgt={Xt.shape[2]}')
    C = Xs.shape[2]
    names = [str(n) for n in channel_names] if channel_names is not None else [f'ch_{c}' for c in range(C)]

    horizon_reports: dict[str, Any] = {}
    for h in horizons:
        fwd_s = _forward_cum_return(ret1_src, int(h))
        fwd_t = _forward_cum_return(ret1_tgt, int(h))
        ic_s_vec = np.zeros(C, dtype=np.float64)
        ic_t_vec = np.zeros(C, dtype=np.float64)
        flip_channels: list[dict[str, Any]] = []
        agree_channels: list[str] = []

        # Effective independent sample adjustment for overlapping horizon `h`
        eff_div = math.sqrt(float(max(int(h), 1)))
        for c in range(C):
            ics = _cross_sectional_ic_series(Xs[:, :, c], fwd_s, alive_src)
            ict = _cross_sectional_ic_series(Xt[:, :, c], fwd_t, alive_tgt)
            ms = float(np.mean(ics)) if len(ics) else 0.0
            mt = float(np.mean(ict)) if len(ict) else 0.0
            ts_c = (ms / max(float(np.std(ics, ddof=1)), 1e-12)) * math.sqrt(len(ics)) / eff_div if len(ics) > 3 else 0.0
            tt_c = (mt / max(float(np.std(ict, ddof=1)), 1e-12)) * math.sqrt(len(ict)) / eff_div if len(ict) > 3 else 0.0
            ic_s_vec[c] = ms
            ic_t_vec[c] = mt

            if (ms * mt < 0.0) and (abs(ts_c) >= t_sig_thresh) and (abs(tt_c) >= t_sig_thresh):
                flip_channels.append({
                    'channel': int(c),
                    'name': names[c],
                    'ic_src': round(ms, 4),
                    't_src': round(ts_c, 2),
                    'ic_tgt': round(mt, 4),
                    't_tgt': round(tt_c, 2),
                })
            elif (ms * mt > 0.0) and (abs(ts_c) >= t_sig_thresh) and (abs(tt_c) >= t_sig_thresh):
                agree_channels.append(names[c])

        ic_corr = (
            float(np.corrcoef(ic_s_vec, ic_t_vec)[0, 1])
            if (C >= 3 and float(np.std(ic_s_vec)) > 1e-12 and float(np.std(ic_t_vec)) > 1e-12)
            else 0.0
        )
        flip_frac = float(len(flip_channels)) / float(max(C, 1))
        warnings: list[str] = []
        if flip_frac > 0.40:
            warnings.append(
                f'OVERPRUNING_TRAP_WARNING({len(flip_channels)}/{C} channels flipped — do NOT blindly auto-mask; use pre-reg Micro4 + >=7d horizon!)'
            )

        horizon_reports[f'H_{int(h)}_bars'] = {
            'horizon_bars': int(h),
            'cross_universe_ic_corr': round(ic_corr, 4),
            'n_significant_sign_flips': len(flip_channels),
            'n_significant_sign_agreements': len(agree_channels),
            'flip_fraction': round(flip_frac, 4),
            'sign_flip_channels': flip_channels,
            'agree_channels': agree_channels,
            'warnings': warnings,
        }

    # Recommend best horizon by highest cross-universe IC correlation & fewest flips
    best_h = max(
        horizon_reports.values(),
        key=lambda r: (r['cross_universe_ic_corr'], -r['n_significant_sign_flips']),
    )
    return {
        'n_channels': int(C),
        'horizons': horizon_reports,
        'recommended_transfer_horizon_bars': int(best_h['horizon_bars']),
        'recommended_horizon_ic_corr': best_h['cross_universe_ic_corr'],
    }


def evaluate_v18_mechanistic_gates(
    audit_report: dict[str, Any],
    *,
    rl_over_lin4_t_min: float = 1.96,
) -> dict[str, Any]:
    """Convert `audit_weight_matrix_full` into an 8-gate machine-readable V18 Go/No-Go Scorecard.

    Hard Blockers (`M2`, `M3`, `M4`, `M5`, `M7`): structural violations (net drift, IdioMom crash
    overload, momentum-crash concavity, Rev24h/BTC/LowVol smuggling, pro-cyclical FiLM blowup).
    Advisory Gates (`M1`, `M6`, `M8`): quality / economic-dominance checks.
    """
    p1 = audit_report['pillar1_dynamic_vs_static_bias']
    p2 = audit_report['pillar2_four_law_and_crash_radar']
    p4a = audit_report['pillar4a_film_crash_gating']

    w_part = p1['weight_energy_partition']
    g_part = p1['gross_pnl_partition']
    tot_c = p1['components']['Total_W']
    dyn_c = p1['components']['Dynamic_Timing_Raw']
    ws4 = p2['weight_space_4law']
    cc = p2['crash_concavity']
    g7 = p2['return_space_7law_guards_hac']['factors']
    h2h = p2['matched_exec_lin4_head_to_head']
    fk = p4a['film_key_interactions']

    gates: dict[str, dict[str, Any]] = {
        'M1_DYNAMIC_DOMINANCE': {
            'tier': 'ADVISORY',
            'passed': bool(
                w_part['static_var_share_pct'] < 30.0
                and w_part['pure_ortho_timing_var_share_pct'] >= 55.0
                and g_part['static_pnl_share_pct'] < 35.0
                and dyn_c['sr_0x'] > 0.0
            ),
            'evidence': (
                f"static_var={w_part['static_var_share_pct']:.1f}%, "
                f"pure_ortho_var={w_part['pure_ortho_timing_var_share_pct']:.1f}%, "
                f"static_pnl={g_part['static_pnl_share_pct']:.1f}%, dyn_sr0x={dyn_c['sr_0x']:.2f}"
            ),
        },
        'M2_ZERO_NET_DRIFT_AND_C0': {
            'tier': 'BLOCKER',
            'passed': bool(w_part['mean_abs_static_net_bias'] < 0.025 and tot_c['max_abs_net'] <= 0.0505),
            'evidence': f"mean|net_bias|={w_part['mean_abs_static_net_bias']:.4f}, max_abs_net={tot_c['max_abs_net']:.4f}",
        },
        'M3_4LAW_BALANCE_NO_IDIOMOM_OVERLOAD': {
            'tier': 'BLOCKER',
            'passed': bool(ws4['idiomom_weight_share'] < 0.55 and ws4['rolling_idiomom_share_peak'] < 0.70),
            'evidence': f"mom_share={ws4['idiomom_weight_share']:.3f}, roll_peak={ws4['rolling_idiomom_share_peak']:.3f}",
        },
        'M4_MOM_CRASH_RESILIENCE': {
            'tier': 'BLOCKER',
            'passed': not (
                cc['mom_crash10_z'] < -0.50
                and (cc['beta_idiomom_during_crash'] > 0.35 or cc['corr_idiomom_during_crash'] > 0.50)
            ),
            'evidence': f"crash_z={cc['mom_crash10_z']:.2f}, beta_crash={cc['beta_idiomom_during_crash']:.2f}, corr_crash={cc['corr_idiomom_during_crash']:.2f}",
        },
        'M5_CLEAN_FACTOR_HYGIENE': {
            'tier': 'BLOCKER',
            'passed': bool(
                abs(g7['GUARD_REV24H']['t_stat']) < 2.0
                and abs(g7['GUARD_BTC_MKT']['beta']) < 0.05
                and abs(g7['GUARD_LOWVOL']['beta']) < 0.08
            ),
            'evidence': f"t_rev24={g7['GUARD_REV24H']['t_stat']:+.2f}, b_btc={g7['GUARD_BTC_MKT']['beta']:+.4f}, b_lv={g7['GUARD_LOWVOL']['beta']:+.4f}",
        },
        'M6_RL_BEATS_MATCHED_LIN4': {
            'tier': 'ADVISORY',
            'passed': bool(h2h['rl_over_lin4_t_nw'] >= float(rl_over_lin4_t_min)),
            'evidence': f"rl>lin4_t={h2h['rl_over_lin4_t_nw']:+.2f}, memmel_z={h2h['memmel_vs_lin4']['z_stat']:+.2f}",
        },
        'M7_NON_PROCYCLICAL_FILM': {
            'tier': 'BLOCKER',
            'passed': bool(fk['gamma_IdioMom_x_Vol'] <= 0.08),
            'evidence': f"gamma_Mom_x_Vol={fk['gamma_IdioMom_x_Vol']:+.4f}, liq_sep={fk['liq_tilt_separation_Mom_minus_Carry']:+.4f}",
        },
        'M8_SINGLE_COIN_TILT_CAP': {
            'tier': 'ADVISORY',
            'passed': bool(w_part['max_abs_coin_sign_persistence'] < 0.65),
            'evidence': f"max_persist={w_part['max_abs_coin_sign_persistence']:.3f} ({w_part['most_biased_coin']})",
        },
    }

    blocker_fails = [k for k, v in gates.items() if v['tier'] == 'BLOCKER' and not v['passed']]
    advisory_fails = [k for k, v in gates.items() if v['tier'] == 'ADVISORY' and not v['passed']]
    n_passed = sum(1 for v in gates.values() if v['passed'])

    if blocker_fails:
        status = 'FAIL_MECHANISTIC_BLOCKER'
    elif advisory_fails:
        status = 'PASS_WITH_ADVISORIES'
    else:
        status = 'STRONG_PASS'

    return {
        'status': status,
        'gates_passed': int(n_passed),
        'gates_total': len(gates),
        'blocker_failures': blocker_fails,
        'advisory_failures': advisory_fails,
        'gates': gates,
    }


def render_v18_colab_markdown_summary(report: dict[str, Any]) -> str:
    """Render a compact, high-signal Markdown leaderboard from a Colab V18 diagnostics JSON report."""
    lines: list[str] = [
        f"# Opt-09 V18 Mechanistic & Factor-Crash Colab Audit (`{report.get('spec_version', 'v18.3')}`)",
        '',
        f"- **Bundle**: `{report.get('bundle_rel_path', '')}` | **OOS Window**: `{report['oos_window']['start']} .. {report['oos_window']['end_exclusive']}` | **Candidates Audited**: `{report['n_candidates']}`",
        '',
        '## 1. Master 8-Gate Mechanistic Scorecard',
        '',
        '| Candidate | Agent | Status | Gates | 1x SR | StaticVar% | OrthoVar% | StaticPnL% | IdioMom% | MomCrash z | t_Rev24h | RL>Lin4 t | FiLM Mom×Vol | Guard Δ1x | Edge/Turn | +4h Ret% | OI-Free% |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in report.get('results', []):
        if r.get('status') != 'OK':
            lines.append(f"| {r.get('name')} | {r.get('agent', '')} | MISSING | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        sc = r['v18_mechanistic_gates']
        p1 = r['pillar1_dynamic_vs_static_bias']
        p2 = r['pillar2_four_law_and_crash_radar']
        p4a = r['pillar4a_film_crash_gating']
        p4b = r['pillar4b_causal_4law_budget_guard']
        p6 = r.get('pillar6_horizon_decay_and_oi_fragility', {})
        lines.append(
            f"| {r['name']} | {r.get('agent', '')} | {sc['status']} | {sc['gates_passed']}/{sc['gates_total']} | "
            f"{p2['strategy_1x']['sr_1x']:.2f} | {p1['weight_energy_partition']['static_var_share_pct']:.1f}% | "
            f"{p1['weight_energy_partition']['pure_ortho_timing_var_share_pct']:.1f}% | "
            f"{p1['gross_pnl_partition']['static_pnl_share_pct']:.1f}% | "
            f"{p2['weight_space_4law']['idiomom_weight_share'] * 100.0:.1f}% | "
            f"{p2['crash_concavity']['mom_crash10_z']:+.2f} | "
            f"{p2['return_space_7law_guards_hac']['factors']['GUARD_REV24H']['t_stat']:+.2f} | "
            f"{p2['matched_exec_lin4_head_to_head']['rl_over_lin4_t_nw']:+.2f} | "
            f"{p4a['film_key_interactions']['gamma_IdioMom_x_Vol']:+.3f} | "
            f"{p4b['delta_sr_1x']:+.3f} | {p6.get('edge_per_turn_bps', 0.0):.1f}bp | "
            f"{p6.get('delay_1bar_sr1x_retention_pct', 0.0):.0f}% | {p6.get('oi_free_law_share_pct', 100.0):.0f}% |"
        )

    if report.get('pre2024_transfer_stability'):
        tr = report['pre2024_transfer_stability']
        lines += [
            '',
            '## 2. Pre-2024 Cross-Universe Transfer Sign-Stability (`U44 -> U16`, strictly `< 2024-01-01`)',
            '',
            '| Horizon | Cross-Univ IC Corr | Sign Flips | Sign Agreements | Warnings |',
            '|---|---:|---:|---:|---|',
        ]
        for hkey, hr in tr.get('horizons', {}).items():
            wstr = '; '.join(hr.get('warnings', [])) or 'NONE'
            lines.append(
                f"| {hkey} | {hr['cross_universe_ic_corr']:+.3f} | {hr['n_significant_sign_flips']} | "
                f"{hr['n_significant_sign_agreements']} | {wstr} |"
            )

    if report.get('pre2024_seed_diagnostics'):
        lines += [
            '',
            '## 3. Pre-2024 Seed-Selection vs Equal-Bagging Diagnostics (`< 2024-01-01`)',
            '',
            '| Family | ICC λ_JS* | Mean Seed Corr | Degenerate Seeds | Val→Next ρ | EqWt SR | ShrinkJS SR | Trim SR | ValGated SR | Recommendation |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
        ]
        for sr in report['pre2024_seed_diagnostics']:
            if sr.get('status') != 'OK':
                continue
            sm = sr['summary']
            ac = sr['aggregator_comparison_pre2024']
            lines.append(
                f"| {sr['name']} | {sm['mean_icc_lambda_js_star']:.2f} | {sm['mean_seed_corr']:.3f} | "
                f"{sm['mean_degenerate_seeds_per_fold']:.2f} | {sm['mean_val_to_next_spearman']:+.2f} | "
                f"{ac['EqWt']['pooled_next_sr']:.2f} | {ac['Shrink_JS']['pooled_next_sr']:.2f} | "
                f"{ac['TrimmedMean']['pooled_next_sr']:.2f} | {ac['ValGated_Softmax']['pooled_next_sr']:.2f} | "
                f"{sm['recommended_aggregator']} |"
            )

    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# PILLAR 6: Holding-Horizon Decay, Edge-per-Turn & OI-Feed Fragility Audit
# ---------------------------------------------------------------------------

def diagnose_horizon_decay_and_oi_fragility(
    weights: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    *,
    p2_report: dict[str, Any] | None = None,
    eval_slice: slice | None = None,
    lags_bars: tuple[int, ...] = (0, 1, 2, 3, 6, 12),
    bar_hours: float = 4.0,
    periods_per_year: float = BARS_PER_YEAR_4H,
) -> dict[str, Any]:
    """Quantify holding period, multi-lag execution-delay alpha decay, edge/turnover, and OI dependency."""
    W = np.asarray(weights, dtype=np.float64)
    R = np.asarray(ret1, dtype=np.float64)
    F = np.asarray(funding, dtype=np.float64)
    V = np.asarray(vol_ref, dtype=np.float64)
    AL = np.asarray(alive, dtype=bool)
    T, N = W.shape

    ev0 = eval_weight_returns_4h(
        W, R, F, V, AL, eval_slice=eval_slice, periods_per_year=periods_per_year
    )
    idx = ev0['eval_idx']
    prev_idx = idx - 1
    we = np.where(AL[prev_idx], W[prev_idx], 0.0)
    wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    dw_tot = float(np.sum(np.abs(we - wp)))
    mean_bar_to = dw_tot / max(float(len(idx)), 1.0)
    mean_gross = float(ev0['mean_gross'])
    to_implied_hold_hours = (
        (2.0 * mean_gross / max(mean_bar_to, 1e-12)) * float(bar_hours)
        if mean_bar_to > 1e-12 else 0.0
    )

    # Lag-1 position autocorrelation
    if len(we) >= 3:
        a_f = we[1:].reshape(-1)
        b_f = we[:-1].reshape(-1)
        sa, sb = float(np.std(a_f)), float(np.std(b_f))
        pos_autocorr_1 = float(np.corrcoef(a_f, b_f)[0, 1]) if (sa > 1e-12 and sb > 1e-12) else 0.0
    else:
        pos_autocorr_1 = 0.0
    ac_implied_hold_hours = float(bar_hours) / max(1.0 - min(pos_autocorr_1, 0.999), 1e-3)

    # Edge per dollar traded (bps) & breakeven cost multiple
    tot_gross_pnl = float(np.sum(ev0['gross_0x']))
    edge_per_turn_bps = (tot_gross_pnl / max(dw_tot, 1e-12)) * 1e4 if dw_tot > 1e-12 else 0.0
    sr0 = float(ev0['sr_0x'])
    sr1 = float(ev0['sr_1x'])
    slope = sr0 - sr1
    be_x = (sr0 / max(slope, 1e-8)) if (sr0 > 0.0 and slope > 1e-8) else (99.0 if sr0 > 0.0 else 0.0)
    cost_drag_pct = (float(np.sum(ev0['cost_1x'])) / max(abs(tot_gross_pnl), 1e-12) * 100.0) if abs(tot_gross_pnl) > 1e-12 else 0.0

    # Multi-lag execution delay alpha decay curve (W shifted by `lag` extra bars strictly causally)
    decay_curve: dict[str, dict[str, float]] = {}
    valid_lags: list[tuple[int, float]] = []
    for lg in lags_bars:
        lg_i = int(lg)
        if lg_i == 0:
            s0_l, s1_l = sr0, sr1
        else:
            if lg_i >= T - 4:
                continue
            W_shift = np.zeros_like(W)
            W_shift[lg_i:] = W[:-lg_i]
            ev_l = eval_weight_returns_4h(
                W_shift, R, F, V, AL, eval_slice=eval_slice, periods_per_year=periods_per_year
            )
            s0_l, s1_l = float(ev_l['sr_0x']), float(ev_l['sr_1x'])
        decay_curve[f'lag_{lg_i}_bars'] = {
            'delay_hours': round(lg_i * float(bar_hours), 1),
            'sr_0x': round(s0_l, 4),
            'sr_1x': round(s1_l, 4),
        }
        valid_lags.append((lg_i, s0_l))

    # Interpolated alpha half-life (hours) where sr_0x drops below 0.5 * sr_0x(lag=0)
    halflife_hours: float | None = None
    if sr0 > 1e-6 and len(valid_lags) >= 2:
        half_target = 0.5 * sr0
        prev_lg, prev_sr = valid_lags[0]
        for lg_i, s0_l in valid_lags[1:]:
            if s0_l <= half_target:
                denom = max(prev_sr - s0_l, 1e-12)
                frac = float(np.clip((prev_sr - half_target) / denom, 0.0, 1.0))
                halflife_hours = round((prev_lg + frac * (lg_i - prev_lg)) * float(bar_hours), 1)
                break
            prev_lg, prev_sr = lg_i, s0_l
        if halflife_hours is None:
            halflife_hours = round(float(valid_lags[-1][0]) * float(bar_hours), 1)

    lag1_sr1 = decay_curve.get('lag_1_bars', {}).get('sr_1x', sr1)
    delay_1bar_ret_pct = (lag1_sr1 / sr1 * 100.0) if sr1 > 1e-6 else 0.0

    # OI/Crowding dependency share (aligned with Opt-13 missing-OI resilience)
    crowd_share = 0.0
    if p2_report is not None:
        crowd_share = float(p2_report['weight_space_4law']['abs_weight_shares'].get('LAW_CROWD', 0.0))
    oi_free_law_share_pct = round((1.0 - crowd_share) * 100.0, 2)

    alerts: list[str] = []
    if sr0 > 0.5 and halflife_hours is not None and halflife_hours < 2.0 * float(bar_hours):
        alerts.append(f'FAST_ALPHA_DECAY_FRAGILITY(halflife={halflife_hours:.1f}h<{2.0*bar_hours:.0f}h)')
    if sr0 > 0.5 and edge_per_turn_bps < 10.0:
        alerts.append(f'LOW_EDGE_PER_TURN(edge={edge_per_turn_bps:.1f}bps<10bps, be_x={be_x:.2f}x)')
    if crowd_share > 0.45:
        alerts.append(f'HIGH_OI_FEED_DEPENDENCY(crowd_share={crowd_share*100.0:.1f}%>45%)')

    return {
        'pos_autocorr_lag1': round(pos_autocorr_1, 4),
        'autocorr_implied_hold_hours': round(ac_implied_hold_hours, 1),
        'turnover_implied_hold_hours': round(to_implied_hold_hours, 1),
        'edge_per_turn_bps': round(edge_per_turn_bps, 2),
        'breakeven_cost_mult': round(be_x, 2),
        'cost_drag_pct_of_gross': round(cost_drag_pct, 2),
        'delay_1bar_sr1x_retention_pct': round(delay_1bar_ret_pct, 1),
        'alpha_halflife_hours': halflife_hours,
        'crowd_oi_weight_share_pct': round(crowd_share * 100.0, 2),
        'oi_free_law_share_pct': oi_free_law_share_pct,
        'decay_curve': decay_curve,
        'alerts': alerts,
    }


# ---------------------------------------------------------------------------
# 6. Unified Full-Diagnostic Entry Point & Colab Spec Runner (For Opt-16 CPU)
# ---------------------------------------------------------------------------

def audit_weight_matrix_full(
    name: str,
    weights: np.ndarray,
    X_odd: np.ndarray,
    X_even: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    alive: np.ndarray,
    symbols: list[str] | tuple[str, ...],
    btc_idx: int = 0,
    *,
    eval_slice: slice | None = None,
    static_cfg: StaticDriftConfig = StaticDriftConfig(),
    law_cfg: FourLawCrashConfig = FourLawCrashConfig(),
    guard_cfg: FourLawBudgetGuardConfig = FourLawBudgetGuardConfig(),
    odd_recipes: dict[str, dict[int, float]] | None = None,
    lowvol_even_indices: tuple[int, ...] | None = None,
    periods_per_year: float = BARS_PER_YEAR_4H,
    precomputed_fac: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Pillars 1, 2, 4A (FiLM Crash Gating), 4B (Causal 4-Law Budget Guard) & 5B (8-Gate Scorecard)."""
    fac = (
        precomputed_fac
        if precomputed_fac is not None
        else build_canonical_4law_signals_and_factors(
            X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx,
            odd_recipes=odd_recipes, lowvol_even_indices=lowvol_even_indices,
        )
    )
    p1 = diagnose_dynamic_vs_static_coin_bias(
        weights, ret1, funding, vol_ref, alive, symbols,
        eval_slice=eval_slice, cfg=static_cfg, periods_per_year=periods_per_year,
    )
    p2 = diagnose_4law_loadings_and_crash_risk(
        weights, X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx,
        eval_slice=eval_slice, cfg=law_cfg, odd_recipes=odd_recipes,
        lowvol_even_indices=lowvol_even_indices, periods_per_year=periods_per_year,
        precomputed_fac=fac,
    )
    p4_film = diagnose_film_crash_gating(
        weights, X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx,
        eval_slice=eval_slice, odd_recipes=odd_recipes, precomputed_fac=fac,
    )
    w_guard, guard_diag = apply_causal_4law_budget_guard(
        weights, X_odd, X_even, ret1, funding, vol_ref, alive, btc_idx=btc_idx,
        cfg=guard_cfg, odd_recipes=odd_recipes, return_diagnostics=True, precomputed_fac=fac,
    )
    ev_guard = eval_weight_returns_4h(
        w_guard, ret1, funding, vol_ref, alive, eval_slice=eval_slice, periods_per_year=periods_per_year
    )
    p6_decay = diagnose_horizon_decay_and_oi_fragility(
        weights, ret1, funding, vol_ref, alive,
        p2_report=p2, eval_slice=eval_slice, periods_per_year=periods_per_year,
    )
    all_alerts = list(p1['alerts']) + list(p2['alerts']) + list(p4_film['alerts']) + list(p6_decay['alerts'])
    out = {
        'name': str(name),
        'pillar1_dynamic_vs_static_bias': p1,
        'pillar2_four_law_and_crash_radar': p2,
        'pillar4a_film_crash_gating': p4_film,
        'pillar4b_causal_4law_budget_guard': {
            'diagnostics': guard_diag,
            'guarded_sr_1x': ev_guard['sr_1x'],
            'guarded_sr_2x': ev_guard['sr_2x'],
            'guarded_mdd_1x_pct': ev_guard['mdd_1x_pct'],
            'guarded_calmar_1x': ev_guard['calmar_1x'],
            'guarded_to_yr': ev_guard['to_yr'],
            'delta_sr_1x': round(ev_guard['sr_1x'] - p2['strategy_1x']['sr_1x'], 4),
            'delta_mdd_pct': round(ev_guard['mdd_1x_pct'] - p2['strategy_1x']['mdd_1x_pct'], 2),
        },
        'pillar6_horizon_decay_and_oi_fragility': p6_decay,
        'all_alerts': all_alerts,
    }
    gates = evaluate_v18_mechanistic_gates(out)
    out['v18_mechanistic_gates'] = gates
    out['overall_mechanistic_verdict'] = gates['status']
    return out


def run_colab_spec(spec_path: Path, out_dir: Path) -> dict[str, Any]:
    """Execute full historical audit specified in `colab_bench_spec.json` (RUN ON COLAB CPU ONLY!)."""
    from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle

    spec = json.loads(Path(spec_path).read_text())
    repo_root = Path(spec.get('repo_root', '.')).resolve()
    bundle_path = repo_root / spec['bundle_rel_path']
    b4 = load_crypto_bundle(cache_path=bundle_path)

    ts = pd.DatetimeIndex(b4.timestamps)
    tz = ts.tz
    start = pd.Timestamp(spec.get('oos_start', '2024-01-01'), tz=tz) if tz is not None else pd.Timestamp(spec.get('oos_start', '2024-01-01'))
    end = pd.Timestamp(spec.get('oos_end', '2026-09-01'), tz=tz) if tz is not None else pd.Timestamp(spec.get('oos_end', '2026-09-01'))
    oix = np.flatnonzero((ts >= start) & (ts < end))
    eval_sl = slice(int(oix[0]), int(oix[-1]) + 1)

    static_cfg = StaticDriftConfig(**spec.get('static_drift_config', {}))
    law_cfg = FourLawCrashConfig(**spec.get('four_law_config', {}))
    guard_cfg = FourLawBudgetGuardConfig(**spec.get('budget_guard_config', {}))

    # Precompute 4-Law factor panel ONCE across all candidates (~45x fewer factor builds!)
    shared_fac = build_canonical_4law_signals_and_factors(
        b4.X_odd, b4.X_even, b4.ret1, b4.funding, b4.vol_ref, b4.alive, btc_idx=b4.btc_idx
    )

    results: list[dict[str, Any]] = []
    for item in spec.get('candidates', []):
        w_path = repo_root / item['rel_path']
        if not w_path.exists():
            results.append({'name': item['name'], 'status': 'MISSING', 'path': str(w_path)})
            continue
        data = np.load(w_path, allow_pickle=False)
        key = item.get('key', 'weights_4h')
        W = np.asarray(data[key], dtype=np.float32)
        res = audit_weight_matrix_full(
            item['name'], W,
            b4.X_odd, b4.X_even, b4.ret1, b4.funding, b4.vol_ref, b4.alive, b4.symbols, b4.btc_idx,
            eval_slice=eval_sl, static_cfg=static_cfg, law_cfg=law_cfg, guard_cfg=guard_cfg,
            precomputed_fac=shared_fac,
        )
        res['status'] = 'OK'
        res['agent'] = item.get('agent', 'unknown')
        results.append(res)

    # Optional Pillar 5A Pre-2024 Cross-Universe Transfer Audit (`U44 -> U16`, strictly `< 2024-01-01`)
    transfer_rep: dict[str, Any] | None = None
    u60_rel = spec.get('u60_transfer_bundle_rel_path')
    if u60_rel:
        u60_path = repo_root / u60_rel
        if u60_path.exists():
            b60 = load_crypto_bundle(cache_path=u60_path)
            cutoff_str = spec.get('pre_oos_seed_audit_hard_cutoff', PRE_OOS_HARD_CUTOFF)
            cutoff_ts = pd.Timestamp(cutoff_str, tz=tz) if tz is not None else pd.Timestamp(cutoff_str)
            common_pre = ts.intersection(pd.DatetimeIndex(b60.timestamps))
            common_pre = common_pre[common_pre < cutoff_ts]
            idx4 = ts.get_indexer(common_pre)
            idx60 = pd.DatetimeIndex(b60.timestamps).get_indexer(common_pre)
            u16_set = set(b4.symbols)
            u44_cols = [j for j, s in enumerate(b60.symbols) if s not in u16_set]
            transfer_rep = diagnose_transfer_factor_sign_stability(
                b60.X_odd[idx60][:, u44_cols, :],
                b60.ret1[idx60][:, u44_cols],
                b60.alive[idx60][:, u44_cols],
                b4.X_odd[idx4],
                b4.ret1[idx4],
                b4.alive[idx4],
                timestamps=common_pre,
                horizons=tuple(spec.get('transfer_horizons_bars', [1, 6, 42])),
                hard_cutoff=cutoff_str,
            )

    # Optional Pillar 3 Pre-2024 Seed-Selection Jobs (strictly enforced < 2024-01-01!)
    seed_results: list[dict[str, Any]] = []
    for sjob in spec.get('pre2024_seed_jobs', []):
        sp = repo_root / sjob['rel_path']
        if not sp.exists():
            seed_results.append({'name': sjob['name'], 'status': 'MISSING', 'path': str(sp)})
            continue
        sd = np.load(sp, allow_pickle=False)
        val_ts = pd.to_datetime(sd['val_timestamps'], unit='ns', utc=True) if 'val_timestamps' in sd else None
        next_ts = pd.to_datetime(sd['next_val_timestamps'], unit='ns', utc=True) if 'next_val_timestamps' in sd else None
        sres = diagnose_seed_selection_vs_bagging(
            sd['R_val'],
            sd['R_next_val'],
            val_timestamps=val_ts,
            next_val_timestamps=next_ts,
            W_seeds_val=sd['W_seeds_val'] if 'W_seeds_val' in sd else None,
            hard_cutoff=spec.get('pre_oos_seed_audit_hard_cutoff', PRE_OOS_HARD_CUTOFF),
        )
        sres['name'] = sjob['name']
        sres['status'] = 'OK'
        seed_results.append(sres)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'spec_version': spec.get('spec_version', 'v18.3'),
        'bundle_rel_path': spec['bundle_rel_path'],
        'oos_window': {'start': str(start.date()), 'end_exclusive': str(end.date())},
        'n_candidates': len(results),
        'results': results,
        'pre2024_transfer_stability': transfer_rep,
        'pre2024_seed_diagnostics': seed_results,
    }
    out_json = out_dir / spec.get('output_json_name', 'COLAB_V18_DIAGNOSTICS_REPORT.json')
    out_json.write_text(json.dumps(report, indent=2))
    out_md = out_dir / spec.get('output_md_name', 'COLAB_V18_DIAGNOSTICS_SUMMARY.md')
    out_md.write_text(render_v18_colab_markdown_summary(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='Opt-09 V18 Mechanistic & Factor-Crash Diagnostics (Colab Runner)')
    parser.add_argument('--spec', type=Path, required=True, help='Path to colab_bench_spec.json')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output directory for JSON report')
    args = parser.parse_args()
    rep = run_colab_spec(args.spec, args.out_dir)
    print(f"Completed V18 Colab audit for {rep['n_candidates']} candidates.")


if __name__ == '__main__':
    main()
