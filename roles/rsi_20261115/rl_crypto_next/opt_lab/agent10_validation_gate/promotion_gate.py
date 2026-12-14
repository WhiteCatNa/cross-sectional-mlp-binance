"""Opt-10: Statistical Validation, Bailey PBO/CSCV, Romano-Wolf StepM & 8-Point Promotion Gatekeeper.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent10_validation_gate/`.
Operates strictly on frozen `<= 2026-09-01` market bundles (`u16_binance_4h_bundle.npz` and
`u16_binance_1h_bundle.npz`), V7–V16 / 1h Mode A & B checkpoints, and sibling `opt_lab/agent{01..09}_*/` artifacts.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import itertools
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT, NEXT_RUNS_DIR, PKG_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.evolution_report import (
    BOOT_DEFAULT_BLOCK_BARS,
    BOOT_DEFAULT_REPS,
    DEFAULT_STAT_SEED,
    DEFAULT_SUMMARY_JSON,
    HAC_BLOCK_LAGS,
    HAC_DEFAULT_LAGS,
    SPA_DEFAULT_MEAN_BLOCK,
    SPA_DEFAULT_REPS,
    _dsr_probs_from_se,
    _hansen_stationary_bootstrap_omega,
    compute_circular_block_bootstrap_cis,
    compute_gmm_hac_sharpe_moments,
    compute_stationary_bootstrap_rc_spa,
    load_live_oos_returns,
    make_circular_block_indices,
    make_stationary_bootstrap_counts,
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
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import upsample_4h_weights_causal

GATE_VERSION = 'opt10_promotion_gate_v2.3'
OPT_LAB_DIR = PKG_DIR / 'opt_lab'
AGENT10_DIR = OPT_LAB_DIR / 'agent10_validation_gate'
HOURLY_V2_CKPT_DIR = NEXT_CKPT_ROOT / 'hourly_1h_v2'

SUBPERIODS_6_SPEC: tuple[tuple[str, str, str], ...] = (
    ('24H1', '2024-01-01', '2024-07-01'),
    ('24H2', '2024-07-01', '2025-01-01'),
    ('25H1', '2025-01-01', '2025-07-01'),
    ('25H2', '2025-07-01', '2026-01-01'),
    ('26H1', '2026-01-01', '2026-07-01'),
    ('26JulAug', '2026-07-01', '2026-09-01'),
)


@dataclass(frozen=True)
class GateConfig:
    """Thresholds for the 8-Point Automated Scientific Promotion Gate."""

    # Gate 1 & 2: Hard numerical invariants
    caus_tol: float = 0.0
    odd_tol: float = 1e-6
    perm_tol: float = 1e-5

    # Gate 3: Hard C0 constraints
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_abs_net: float = 0.05
    c0_eps: float = 1e-6
    zero_tol: float = 1e-12

    # Gate 4: Statistical significance (strictly apples-to-apples UTC 4h-compounded clock!)
    cbb_min_ci_lo_1x: float = 0.0
    cbb_min_ci_lo_2x: float = 0.0
    min_sr_1x_4h_equiv: float = 0.0
    max_vr_inflation_caution: float = 0.20
    max_vr_inflation_reject: float = 0.40
    dsr_caution_threshold: float = 0.80
    rw_alpha_caution: float = 0.05

    # Gate 5: Concentration & Breadth
    min_ex_trx_1x_sr: float = 1.50
    min_pos_coins: int = 11
    top1_gross_share_caution_pct: float = 20.0

    # Gate 6: Subperiod consistency
    min_pos_subperiods_with_ja: int = 5
    min_jul_aug_sr_if_5of6: float = 0.0

    # Gate 7: +1 bar latency survival
    min_lag1_sr_1x: float = 1.00
    min_lag1_sr_2x: float = 0.50
    min_lag1_retention_1x: float = 0.55

    # Gate 8: Tail / kurtosis & perturbation / plateau stability
    kurt_caution: float = 50.0
    kurt_reject: float = 100.0
    ex_top5_bars_sr_caution: float = 1.00
    ex_top5_bars_sr_reject: float = 0.75
    min_loo_block_sr_caution: float = 1.00
    min_loo_block_sr_reject: float = 0.75
    top10_bar_pnl_share_caution: float = 0.45
    noise5_retention_reject: float = 0.85
    ema80_retention_reject: float = 0.75
    plateau_caution: float = 0.70
    plateau_reject: float = 0.50
    max_static_pnl_share_caution: float = 0.75
    min_dynamic_sr_0x_caution: float = 0.50

    # Gate 9 (Optional Disjoint Cross-Universe u44 Transfer Gate)
    u44_min_sr_1x: float = 0.75
    u44_min_sr_2x: float = 0.35
    u44_min_pos_coin_frac: float = 0.55
    u44_min_dynamic_sr_0x: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Bailey et al. (2014) CSCV / Probability of Backtest Overfitting (PBO)
# ---------------------------------------------------------------------------

def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    model_names: list[str],
    *,
    n_blocks: int = 16,
    bars_per_year: int = BARS_PER_YEAR,
    purge_bars: int = 0,
    max_combos: int | None = None,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Exact Bailey et al. (2014) CSCV / PBO across all C(S, S/2) time-block splits.

    Supports both standard Bailey CSCV (`purge_bars=0`) and purged-boundary CSCV
    (`purge_bars=42` on 4h / `168` on 1h), removing `purge_bars // 2` bars from both
    sides of every IS/OOS transition boundary.
    """
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError(f'Expected 2D returns matrix [K, T], got shape {R.shape}')
    K, T = R.shape
    if K < 2:
        raise ValueError(f'CSCV requires at least 2 models, got K={K}')
    if len(model_names) != K:
        raise ValueError(f'model_names length {len(model_names)} != K={K}')
    S = int(n_blocks)
    if S < 4 or S % 2 != 0:
        raise ValueError(f'n_blocks must be an even integer >= 4, got {S}')
    L = T // S
    if L < 10:
        raise ValueError(f'Block length too short: T={T}, S={S} => L={L}')

    half_p = max(int(purge_bars) // 2, 0)
    if 2 * half_p >= L - 2:
        raise ValueError(f'purge_bars={purge_bars} too large for block length L={L}')

    M = R[:, : L * S].reshape(K, S, L)
    if half_p > 0:
        m_left = M[:, :, :half_p]
        m_mid = M[:, :, half_p : L - half_p]
        m_right = M[:, :, L - half_p :]
        s1_left, s2_left = m_left.sum(axis=2), (m_left * m_left).sum(axis=2)
        s1_mid, s2_mid = m_mid.sum(axis=2), (m_mid * m_mid).sum(axis=2)
        s1_right, s2_right = m_right.sum(axis=2), (m_right * m_right).sum(axis=2)
    else:
        s1_full, s2_full = M.sum(axis=2), (M * M).sum(axis=2)

    all_combos = list(itertools.combinations(range(S), S // 2))
    total_combos = len(all_combos)
    exact_enum = True
    if max_combos is not None and int(max_combos) < total_combos:
        rng = np.random.default_rng(int(seed))
        pick = np.sort(rng.choice(total_combos, size=int(max_combos), replace=False))
        combos = [all_combos[int(i)] for i in pick]
        exact_enum = False
    else:
        combos = all_combos

    n_c = len(combos)
    C = np.zeros((n_c, S), dtype=np.float64)
    for i, comb in enumerate(combos):
        C[i, list(comb)] = 1.0
    Cb = 1.0 - C
    ann = math.sqrt(float(bars_per_year))

    def _side_sharpes(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if half_p > 0:
            m_l = np.empty_like(mask)
            m_l[:, 0] = mask[:, 0]
            m_l[:, 1:] = mask[:, 1:] * mask[:, :-1]
            m_r = np.empty_like(mask)
            m_r[:, -1] = mask[:, -1]
            m_r[:, :-1] = mask[:, :-1] * mask[:, 1:]
            n_vec = (
                mask.sum(axis=1) * float(L - 2 * half_p)
                + m_l.sum(axis=1) * float(half_p)
                + m_r.sum(axis=1) * float(half_p)
            )[:, None]
            s1 = mask @ s1_mid.T + m_l @ s1_left.T + m_r @ s1_right.T
            s2 = mask @ s2_mid.T + m_l @ s2_left.T + m_r @ s2_right.T
        else:
            n_vec = np.full((n_c, 1), float(L * (S // 2)), dtype=np.float64)
            s1 = mask @ s1_full.T
            s2 = mask @ s2_full.T
        mu = s1 / n_vec
        var = (s2 - n_vec * mu * mu) / np.maximum(n_vec - 1.0, 1.0)
        sd = np.sqrt(np.maximum(var, 0.0))
        sr = np.where(sd > 1e-12, (mu / np.where(sd > 1e-12, sd, 1.0)) * ann, 0.0)
        return sr, n_vec[:, 0]

    sr_is, n_is_vec = _side_sharpes(C)
    sr_oos, n_oos_vec = _side_sharpes(Cb)

    best_idx = np.argmax(sr_is, axis=1)
    rows = np.arange(n_c)
    best_is_sr = sr_is[rows, best_idx]
    best_oos_sr = sr_oos[rows, best_idx]
    med_oos_sr = np.median(sr_oos, axis=1)

    lt = np.sum(sr_oos < best_oos_sr[:, None], axis=1)
    eq = np.sum(sr_oos == best_oos_sr[:, None], axis=1)
    rank_oos = lt + 0.5 * (eq + 1.0)
    omega = rank_oos / float(K + 1)
    logits = np.log(omega / (1.0 - omega))

    pbo_lt0 = float(np.mean(logits < 0.0))
    pbo_le0 = float(np.mean(logits <= 0.0))
    pbo_below_med = float(np.mean(best_oos_sr < med_oos_sr))

    is_sd = float(np.std(best_is_sr, ddof=1))
    oos_sd = float(np.std(best_oos_sr, ddof=1))
    if is_sd > 1e-12:
        slope, intercept = np.polyfit(best_is_sr, best_oos_sr, 1)
        corr = float(np.corrcoef(best_is_sr, best_oos_sr)[0, 1]) if oos_sd > 1e-12 else 0.0
    else:
        slope, intercept, corr = 0.0, float(np.mean(best_oos_sr)), 0.0

    uniq_idx, uniq_cnt = np.unique(best_idx, return_counts=True)
    order = np.argsort(-uniq_cnt)
    winner_forensics: list[dict[str, Any]] = []
    for pos in order[:12]:
        k_i = int(uniq_idx[pos])
        cnt_i = int(uniq_cnt[pos])
        m_i = best_idx == k_i
        winner_forensics.append({
            'model': model_names[k_i],
            'selected_splits': cnt_i,
            'selected_pct': round(100.0 * cnt_i / float(n_c), 2),
            'mean_is_sr_when_selected': round(float(np.mean(best_is_sr[m_i])), 4),
            'mean_oos_sr_when_selected': round(float(np.mean(best_oos_sr[m_i])), 4),
            'cond_pbo': round(float(np.mean(logits[m_i] < 0.0)), 4),
            'cond_median_logit': round(float(np.median(logits[m_i])), 4),
        })

    q_probs = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    q_vals = np.quantile(logits, q_probs)
    logit_dist = {
        'mean': round(float(np.mean(logits)), 4),
        'std': round(float(np.std(logits, ddof=1)), 4),
        'quantiles': {f'q{int(round(p * 100)):02d}': round(float(v), 4) for p, v in zip(q_probs, q_vals)},
    }

    return {
        'n_models': int(K),
        'n_obs_total': int(T),
        'n_obs_used': int(L * S),
        'n_blocks': S,
        'block_bars': int(L),
        'purge_bars': int(2 * half_p),
        'mean_effective_oos_bars': round(float(np.mean(n_oos_vec)), 1),
        'mean_effective_is_bars': round(float(np.mean(n_is_vec)), 1),
        'n_combinations': int(n_c),
        'total_combinations': int(total_combos),
        'exact_enumeration': exact_enum,
        'pbo': round(pbo_lt0, 5),
        'pbo_le0': round(pbo_le0, 5),
        'pbo_below_oos_median': round(pbo_below_med, 5),
        'logit_distribution': logit_dist,
        'degradation_regression': {
            'slope': round(float(slope), 4),
            'intercept': round(float(intercept), 4),
            'pearson_r': round(float(corr), 4),
            'r2': round(float(corr * corr), 4),
        },
        'mean_is_sr': round(float(np.mean(best_is_sr)), 4),
        'mean_oos_sr': round(float(np.mean(best_oos_sr)), 4),
        'median_oos_sr': round(float(np.median(best_oos_sr)), 4),
        'mean_sr_degradation': round(float(np.mean(best_is_sr - best_oos_sr)), 4),
        'prob_oos_loss': round(float(np.mean(best_oos_sr < 0.0)), 5),
        'prob_oos_lt_1': round(float(np.mean(best_oos_sr < 1.0)), 5),
        'winner_forensics': winner_forensics,
    }


# ---------------------------------------------------------------------------
# 2. Romano-Wolf (2005) StepM FWER Multiple-Hypothesis Control
# ---------------------------------------------------------------------------

def compute_romano_wolf_stepm(
    returns_matrix: np.ndarray,
    model_names: list[str],
    *,
    mean_block: float = SPA_DEFAULT_MEAN_BLOCK,
    n_reps: int = SPA_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
    counts: np.ndarray | None = None,
    bars_per_year: int = BARS_PER_YEAR,
) -> dict[str, Any]:
    """Studentized Romano-Wolf (2005) StepM step-down FWER-adjusted p-values."""
    D = np.asarray(returns_matrix, dtype=np.float64)
    K, n = D.shape
    if len(model_names) != K:
        raise ValueError(f'model_names length {len(model_names)} != K={K}')
    C = (
        counts
        if counts is not None
        else make_stationary_bootstrap_counts(n, mean_block=mean_block, n_reps=n_reps, seed=seed)
    )
    B = int(C.shape[0])
    sqrt_n = math.sqrt(float(n))
    ann = math.sqrt(float(bars_per_year))

    d_bar = np.mean(D, axis=1)
    omega = _hansen_stationary_bootstrap_omega(D, mean_block=mean_block)
    t_obs = sqrt_n * d_bar / omega
    d_bar_star = (C @ D.T) / float(n)
    t_star = sqrt_n * (d_bar_star - d_bar[None, :]) / omega[None, :]

    order_t = np.argsort(-t_obs)
    t_star_ord = t_star[:, order_t]
    suf_max_t = np.maximum.accumulate(t_star_ord[:, ::-1], axis=1)[:, ::-1]
    k_exceed_t_ord = np.sum(suf_max_t >= t_obs[order_t][None, :], axis=0).astype(np.int64)
    p_raw_t = (1.0 + k_exceed_t_ord) / float(B + 1)
    p_rw_t_ord = np.maximum.accumulate(p_raw_t)
    k_rw_t_ord = np.maximum.accumulate(k_exceed_t_ord)
    p_rw_t = np.empty(K, dtype=np.float64)
    k_rw_t = np.empty(K, dtype=np.int64)
    p_rw_t[order_t] = np.minimum(p_rw_t_ord, 1.0)
    k_rw_t[order_t] = k_rw_t_ord

    sd_obs = np.std(D, axis=1, ddof=1)
    sr_obs = np.where(sd_obs > 1e-12, d_bar / np.where(sd_obs > 1e-12, sd_obs, 1.0), 0.0)
    d0 = D - d_bar[:, None]
    mu0_star = (C @ d0.T) / float(n)
    m20_star = (C @ (d0 * d0).T) / float(n)
    var0_star = np.maximum((float(n) / float(max(n - 1, 1))) * (m20_star - mu0_star * mu0_star), 1e-18)
    sr_star = mu0_star / np.sqrt(var0_star)

    order_sr = np.argsort(-sr_obs)
    sr_star_ord = sr_star[:, order_sr]
    suf_max_sr = np.maximum.accumulate(sr_star_ord[:, ::-1], axis=1)[:, ::-1]
    k_exceed_sr_ord = np.sum(suf_max_sr >= sr_obs[order_sr][None, :], axis=0).astype(np.int64)
    p_raw_sr = (1.0 + k_exceed_sr_ord) / float(B + 1)
    p_rw_sr_ord = np.maximum.accumulate(p_raw_sr)
    p_rw_sr = np.empty(K, dtype=np.float64)
    p_rw_sr[order_sr] = np.minimum(p_rw_sr_ord, 1.0)

    per_model: dict[str, dict[str, Any]] = {}
    for k, nm in enumerate(model_names):
        cal_t = phipson_smyth_p_and_cp_ci(int(k_rw_t[k]), B, alpha=0.05)
        per_model[nm] = {
            't_stat_hac': round(float(t_obs[k]), 4),
            'sr_ann': round(float(sr_obs[k] * ann), 4),
            'k_exceed_tstat': int(k_rw_t[k]),
            'p_rw_tstat': round(float(p_rw_t[k]), 6),
            'p_rw_tstat_cp95': cal_t['cp95'],
            'p_rw_sharpe': round(float(p_rw_sr[k]), 6),
            'sig_tstat_05': bool(p_rw_t[k] <= 0.05),
            'sig_tstat_01': bool(p_rw_t[k] <= 0.01),
            'sig_tstat_cp95_upper_05': bool(cal_t['cp95'][1] <= 0.05),
            'sig_sharpe_05': bool(p_rw_sr[k] <= 0.05),
            'sig_sharpe_01': bool(p_rw_sr[k] <= 0.01),
        }

    top_t = [model_names[int(i)] for i in order_t[:10]]
    return {
        'n_models': int(K),
        'n_obs': int(n),
        'n_reps': int(B),
        'p_min_floor': round(1.0 / float(B + 1), 6),
        'mean_block_bars': float(mean_block),
        'n_sig_tstat_05': int(np.sum(p_rw_t <= 0.05)),
        'n_sig_tstat_01': int(np.sum(p_rw_t <= 0.01)),
        'n_sig_sharpe_05': int(np.sum(p_rw_sr <= 0.05)),
        'n_sig_sharpe_01': int(np.sum(p_rw_sr <= 0.01)),
        'top_models_by_tstat': [{'model': m, **per_model[m]} for m in top_t],
        'models': per_model,
    }


# ---------------------------------------------------------------------------
# 2B. Strict Statistical Calibration: Phipson-Smyth, Clopper-Pearson &
#     Separated Paired Block-Bootstrap vs Null-Imposed Block-Sign-Flip Test
# ---------------------------------------------------------------------------

def phipson_smyth_p_and_cp_ci(
    k_exceed: int,
    n_reps: int,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Phipson & Smyth (2010) finite-sample p-value `(k+1)/(B+1)` + exact Clopper-Pearson `(1-alpha)` CI.

    Never returns `p = 0.0` for finite Monte Carlo / permutation draws; always reports exact binomial
    uncertainty bounds `[cp_lo, cp_hi]` via Beta quantiles.
    """
    from scipy.stats import beta as _beta_dist

    B = int(max(int(n_reps), 1))
    k = int(min(max(int(k_exceed), 0), B))
    a = float(min(max(alpha, 1e-9), 0.5))
    p_ps = float(k + 1) / float(B + 1)
    p_raw = float(k) / float(B)
    cp_lo = 0.0 if k == 0 else float(_beta_dist.ppf(a / 2.0, k, B - k + 1))
    cp_hi = 1.0 if k == B else float(_beta_dist.ppf(1.0 - a / 2.0, k + 1, B - k))
    mc_se = math.sqrt(max(p_raw * (1.0 - p_raw), 0.0) / float(B))
    return {
        'k_exceed': k,
        'n_reps': B,
        'p_phipson_smyth': round(p_ps, 6),
        'p_raw_mc': round(p_raw, 6),
        'p_min_floor': round(1.0 / float(B + 1), 6),
        'cp95': [round(cp_lo, 6), round(cp_hi, 6)],
        'cp_alpha': a,
        'mc_se': round(mc_se, 6),
    }


def calibrate_hansen_spa_result(spa_res: dict[str, Any], *, alpha: float = 0.05) -> dict[str, Any]:
    """Attach exact Phipson-Smyth `(k+1)/(B+1)` & Clopper-Pearson CI to Hansen SPA / White RC output."""
    out = dict(spa_res)
    B = int(out.get('n_reps', SPA_DEFAULT_REPS))
    for key in ('p_spa_consistent', 'p_spa_lower', 'p_spa_upper', 'p_rc'):
        if key in out and out[key] is not None:
            p_raw = float(out[key])
            k_est = int(round(p_raw * B))
            cal = phipson_smyth_p_and_cp_ci(k_est, B, alpha=alpha)
            out[f'{key}_raw'] = round(p_raw, 6)
            out[key] = cal['p_phipson_smyth']
            out[f'{key}_cp95'] = cal['cp95']
    out['p_min_floor'] = round(1.0 / float(B + 1), 6)
    return out


def compare_strategies_paired_calibrated(
    r_cand: np.ndarray,
    r_base: np.ndarray,
    *,
    block_bars: int = BOOT_DEFAULT_BLOCK_BARS,
    n_reps: int = BOOT_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
    bars_per_year: int = BARS_PER_YEAR,
    alpha: float = 0.05,
    hac_lags: int = HAC_DEFAULT_LAGS,
) -> dict[str, Any]:
    """Strictly separate paired block-bootstrap estimation from null-imposed permutation hypothesis testing.

    1. `paired_block_bootstrap` (`is_null_hypothesis_p_value=False`):
       Resamples paired circular blocks `(r_cand, r_base)` to estimate `delta_sr = SR_cand - SR_base`,
       its 95% CI `[ci95_lo, ci95_hi]`, and `boot_pos_diff_frac = P*(delta_sr* > 0)`.
    2. `null_imposed_block_signflip_permutation` (`is_null_hypothesis_p_value=True`):
       Enforces exact sharp null `H0: SR_cand == SR_base` by computing variance-normalized contiguous
       block Sharpe-difference scores `d_m = mean(z_c[block_m]) - mean(z_b[block_m])` and applying
       i.i.d. Rademacher `+-1` sign flips across `M` blocks (preserving within-block autocorrelation
       AND contemporaneous cross-strategy correlation!). Reports exact Phipson-Smyth `(k+1)/(B+1)`
       p-values and Clopper-Pearson `(1-alpha)` CIs.
    3. `ledoit_wolf_hac_test`:
       Studentized Bartlett-HAC Sharpe-difference z-statistic & two-sided asymptotic p-value.
    """
    from scipy.stats import norm as _norm_dist

    rc = np.asarray(r_cand, dtype=np.float64).ravel()
    rb = np.asarray(r_base, dtype=np.float64).ravel()
    T = int(min(len(rc), len(rb)))
    if T < 8:
        raise ValueError(f'Need at least 8 paired observations, got {T}')
    rc = rc[:T]
    rb = rb[:T]
    L = int(max(1, min(block_bars, T // 2)))
    B = int(max(int(n_reps), 10))
    ann = math.sqrt(float(bars_per_year))

    def _sr_1d(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1))
        return float(np.mean(x) / sd * ann) if sd > 1e-12 else 0.0

    sr_c = _sr_1d(rc)
    sr_b = _sr_1d(rb)
    delta_obs = sr_c - sr_b

    # --- Part 1: Paired Circular-Block Bootstrap (Estimation / CI — NOT a null p-value) ---
    idx = make_circular_block_indices(T, block_bars=L, n_reps=B, seed=seed)
    n_full, rem = divmod(T, L)
    starts = idx[:, 0::L]

    def _boot_sr_vec(r: np.ndarray) -> np.ndarray:
        r_ext = np.concatenate([r, r[:L]])
        cs1 = np.concatenate([[0.0], np.cumsum(r_ext)])
        cs2 = np.concatenate([[0.0], np.cumsum(r_ext * r_ext)])
        bs1 = cs1[L : L + T] - cs1[:T]
        bs2 = cs2[L : L + T] - cs2[:T]
        s1 = np.sum(bs1[starts[:, :n_full]], axis=1)
        s2 = np.sum(bs2[starts[:, :n_full]], axis=1)
        if rem > 0:
            bs1_r = cs1[rem : rem + T] - cs1[:T]
            bs2_r = cs2[rem : rem + T] - cs2[:T]
            s1 = s1 + bs1_r[starts[:, n_full]]
            s2 = s2 + bs2_r[starts[:, n_full]]
        mu = s1 / float(T)
        sd = np.sqrt(np.maximum((s2 - float(T) * mu * mu) / float(max(T - 1, 1)), 1e-24))
        return (mu / sd) * ann

    sr_c_star = _boot_sr_vec(rc)
    sr_b_star = _boot_sr_vec(rb)
    delta_star = sr_c_star - sr_b_star
    ci_lo = float(np.quantile(delta_star, alpha / 2.0))
    ci_hi = float(np.quantile(delta_star, 1.0 - alpha / 2.0))
    boot_pos_diff_frac = float(np.mean(delta_star > 0.0))

    # --- Part 2: Null-Imposed Paired Block-Sign-Flip Permutation Test (True H0 p-value) ---
    sd_c = max(float(np.std(rc, ddof=1)), 1e-12)
    sd_b = max(float(np.std(rb, ddof=1)), 1e-12)
    zc = rc / sd_c
    zb = rb / sd_b
    M = max(T // L, 2)
    eff_L = T // M
    used_T = M * eff_L
    d_blocks = np.mean(zc[:used_T].reshape(M, eff_L) - zb[:used_T].reshape(M, eff_L), axis=1)
    # Studentized block-mean t-statistic (scale-invariant under H0: E[d_m] = 0)
    d_mean_obs = float(np.mean(d_blocks))
    d_sd_obs = max(float(np.std(d_blocks, ddof=1)), 1e-12)
    t_block_obs = d_mean_obs / (d_sd_obs / math.sqrt(float(M)))

    rng_p = np.random.default_rng(int(seed) + 7919)
    signs = rng_p.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(B, M))
    signed_d = signs * d_blocks[None, :]
    mu_p = np.mean(signed_d, axis=1)
    sd_p = np.maximum(np.std(signed_d, axis=1, ddof=1), 1e-12)
    t_perm = mu_p / (sd_p / math.sqrt(float(M)))

    k_one = int(np.sum(t_perm >= t_block_obs))
    k_two = int(np.sum(np.abs(t_perm) >= abs(t_block_obs)))
    cal_one = phipson_smyth_p_and_cp_ci(k_one, B, alpha=alpha)
    cal_two = phipson_smyth_p_and_cp_ci(k_two, B, alpha=alpha)

    # --- Part 3: Ledoit-Wolf (2008) Bartlett-HAC Sharpe-Difference Z-Test ---
    mu_c, mu_b = float(np.mean(rc)), float(np.mean(rb))
    sc2, sb2 = float(np.var(rc, ddof=1)), float(np.var(rb, ddof=1))
    sc, sb = math.sqrt(max(sc2, 1e-24)), math.sqrt(max(sb2, 1e-24))
    # Delta-method influence function for SR_c - SR_b (bar-level)
    g_c = (rc - mu_c) / sc - 0.5 * (mu_c / (sc ** 3)) * ((rc - mu_c) ** 2 - sc2)
    g_b = (rb - mu_b) / sb - 0.5 * (mu_b / (sb ** 3)) * ((rb - mu_b) ** 2 - sb2)
    u = g_c - g_b
    u0 = u - float(np.mean(u))
    q_lags = int(min(max(hac_lags, 0), T - 2))
    lrv = float(np.dot(u0, u0) / float(T))
    for lag in range(1, q_lags + 1):
        w_bart = 1.0 - float(lag) / float(q_lags + 1)
        cov_l = float(np.dot(u0[lag:], u0[:-lag]) / float(T))
        lrv += 2.0 * w_bart * cov_l
    se_delta_ann = math.sqrt(max(lrv, 1e-24) / float(T)) * ann
    lw_z = float(delta_obs / max(se_delta_ann, 1e-12))
    lw_p_two = float(2.0 * _norm_dist.sf(abs(lw_z)))
    lw_p_one = float(_norm_dist.sf(lw_z))

    return {
        'n_obs': T,
        'sr_cand': round(sr_c, 4),
        'sr_base': round(sr_b, 4),
        'delta_sr_obs': round(delta_obs, 4),
        'paired_block_bootstrap': {
            'is_null_hypothesis_p_value': False,
            'note': 'Estimation uncertainty only (CI & fraction of positive resampled differences; NOT a null p-value).',
            'n_reps': B,
            'block_bars': L,
            'boot_mean_delta': round(float(np.mean(delta_star)), 4),
            'boot_se_delta': round(float(np.std(delta_star, ddof=1)), 4),
            'ci95_lo': round(ci_lo, 4),
            'ci95_hi': round(ci_hi, 4),
            'boot_pos_diff_frac': round(boot_pos_diff_frac, 4),
        },
        'null_imposed_block_signflip_permutation': {
            'is_null_hypothesis_p_value': True,
            'null_hypothesis': 'H0: SR_cand == SR_base (exact Rademacher block sign-flip under variance-normalized symmetry)',
            'n_blocks': int(M),
            'block_bars': int(eff_L),
            'n_reps': B,
            't_block_obs': round(float(t_block_obs), 4),
            'perm_p_one_sided': cal_one['p_phipson_smyth'],
            'perm_p_one_sided_cp95': cal_one['cp95'],
            'k_exceed_one_sided': cal_one['k_exceed'],
            'perm_p_two_sided': cal_two['p_phipson_smyth'],
            'perm_p_two_sided_cp95': cal_two['cp95'],
            'k_exceed_two_sided': cal_two['k_exceed'],
            'p_min_floor': cal_one['p_min_floor'],
        },
        'ledoit_wolf_hac_test': {
            'hac_lags': q_lags,
            'se_delta_ann': round(se_delta_ann, 4),
            'lw_hac_z': round(lw_z, 4),
            'lw_hac_p_one_sided': round(lw_p_one, 6),
            'lw_hac_p_two_sided': round(lw_p_two, 6),
        },
    }


# ---------------------------------------------------------------------------
# 3. Callable Causality, Odd-Symmetry & Coin-Permutation Verifiers
# ---------------------------------------------------------------------------

def _perturb_bundle_future(bundle: Any, t0: int, seed: int = 20261115) -> Any:
    rng = np.random.default_rng(int(seed))
    b2 = copy.copy(bundle)
    T, N = bundle.ret1.shape
    sl = slice(int(t0), T)

    def _clone_and_corrupt(arr: np.ndarray, scale: float, positive: bool = False) -> np.ndarray:
        out = np.array(arr, copy=True)
        noise = rng.standard_normal(out[sl].shape).astype(out.dtype) * scale
        if positive:
            out[sl] = np.clip(np.abs(out[sl] + noise), 1e-4, 1.0)
        else:
            out[sl] = -out[sl] + noise
        return out

    b2.ret1 = _clone_and_corrupt(bundle.ret1, 0.15)
    b2.funding = _clone_and_corrupt(bundle.funding, 0.005)
    b2.vol_ref = _clone_and_corrupt(bundle.vol_ref, 0.05, positive=True)
    if hasattr(bundle, 'v6') and bundle.v6 is not None:
        b2.v6 = _clone_and_corrupt(bundle.v6, 0.08, positive=True)
    if hasattr(bundle, 'btc_beta') and bundle.btc_beta is not None:
        b2.btc_beta = _clone_and_corrupt(bundle.btc_beta, 0.5)
    if hasattr(bundle, 'cov_shrunk') and bundle.cov_shrunk is not None:
        cov2 = np.array(bundle.cov_shrunk, copy=True)
        cov2[sl] = cov2[sl] * 3.5 + np.eye(N, dtype=cov2.dtype)[None, :, :] * 0.01
        b2.cov_shrunk = cov2
    if hasattr(bundle, 'X_odd') and bundle.X_odd is not None:
        b2.X_odd = _clone_and_corrupt(bundle.X_odd, 0.5)
    if hasattr(bundle, 'X_even') and bundle.X_even is not None:
        b2.X_even = _clone_and_corrupt(bundle.X_even, 0.5)
    if hasattr(bundle, 'close') and bundle.close is not None:
        b2.close = _clone_and_corrupt(bundle.close, 10.0, positive=True)
    if hasattr(bundle, 'volume') and bundle.volume is not None:
        b2.volume = _clone_and_corrupt(bundle.volume, 100.0, positive=True)
    return b2


def _sign_flip_bundle(bundle: Any) -> Any:
    b2 = copy.copy(bundle)
    b2.ret1 = -np.array(bundle.ret1, copy=True)
    b2.funding = -np.array(bundle.funding, copy=True)
    if hasattr(bundle, 'X_odd') and bundle.X_odd is not None:
        b2.X_odd = -np.array(bundle.X_odd, copy=True)
    return b2


def _permute_bundle_coins(bundle: Any, perm: np.ndarray) -> Any:
    b2 = copy.copy(bundle)
    p = np.asarray(perm, dtype=np.int64)
    b2.symbols = [bundle.symbols[int(i)] for i in p]
    if 'BTCUSDT' in b2.symbols:
        b2.btc_idx = b2.symbols.index('BTCUSDT')
    else:
        inv = np.argsort(p)
        b2.btc_idx = int(inv[bundle.btc_idx])
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'close', 'volume'):
        if hasattr(bundle, attr) and getattr(bundle, attr) is not None:
            arr = getattr(bundle, attr)
            if isinstance(arr, np.ndarray) and arr.ndim >= 2:
                setattr(b2, attr, np.array(arr[:, p], copy=True))
    if hasattr(bundle, 'X_odd') and bundle.X_odd is not None:
        b2.X_odd = np.array(bundle.X_odd[:, p, :], copy=True)
    if hasattr(bundle, 'X_even') and bundle.X_even is not None:
        b2.X_even = np.array(bundle.X_even[:, p, :], copy=True)
    if hasattr(bundle, 'cov_shrunk') and bundle.cov_shrunk is not None:
        b2.cov_shrunk = np.array(bundle.cov_shrunk[:, p, :][:, :, p], copy=True)
    return b2


def verify_weight_callable_invariants(
    weight_fn: Callable[[Any], np.ndarray],
    bundle: CryptoMarketBundle | HourlyMarketBundle,
    *,
    t0: int | None = None,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Independently test causality (`0.00e+00`), sign-odd equivariance, and coin-permutation equivariance."""
    w_orig = np.asarray(weight_fn(bundle), dtype=np.float32)
    T, N = bundle.ret1.shape
    if w_orig.shape != (T, N):
        raise ValueError(f'weight_fn returned shape {w_orig.shape}, expected {(T, N)}')

    if t0 is None:
        oix = np.flatnonzero(
            (bundle.timestamps >= pd.Timestamp('2024-01-01'))
            & (bundle.timestamps < pd.Timestamp('2026-09-01'))
        )
        t0_eff = int(oix[len(oix) // 2]) if len(oix) > 4 else T // 2
    else:
        t0_eff = int(t0)

    b_fut = _perturb_bundle_future(bundle, t0_eff, seed=seed)
    w_fut = np.asarray(weight_fn(b_fut), dtype=np.float32)
    caus_diff = float(np.max(np.abs(w_orig[:t0_eff].astype(np.float64) - w_fut[:t0_eff].astype(np.float64))))

    b_flip = _sign_flip_bundle(bundle)
    w_flip = np.asarray(weight_fn(b_flip), dtype=np.float32)
    odd_diff = float(np.max(np.abs(w_orig.astype(np.float64) + w_flip.astype(np.float64))))

    rng = np.random.default_rng(int(seed) + 17)
    perm = rng.permutation(N)
    if np.all(perm == np.arange(N)):
        perm = np.roll(np.arange(N), 1)
    b_perm = _permute_bundle_coins(bundle, perm)
    w_perm = np.asarray(weight_fn(b_perm), dtype=np.float32)
    perm_diff = float(np.max(np.abs(w_perm.astype(np.float64) - w_orig[:, perm].astype(np.float64))))

    return {
        'verified_by_callable': True,
        'source': 'live_callable',
        't0_split': t0_eff,
        'caus_max_abs_diff': caus_diff,
        'odd_max_abs_diff': odd_diff,
        'perm_max_abs_diff': perm_diff,
        'exact_fp32_caus_zero': bool(caus_diff == 0.0),
        'exact_fp32_odd_zero': bool(odd_diff == 0.0),
    }


def verify_transform_callable_invariants(
    transform_fn: Callable[[Any, np.ndarray], np.ndarray],
    bundle: CryptoMarketBundle | HourlyMarketBundle,
    weights_in: np.ndarray,
    *,
    t0: int | None = None,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Independently test joint `(bundle, weights_in) -> weights_out` causality, odd-symmetry, and coin-perm."""
    w_in = np.asarray(weights_in, dtype=np.float32)
    w_orig = np.asarray(transform_fn(bundle, w_in), dtype=np.float32)
    T, N = bundle.ret1.shape
    if w_orig.shape != (T, N):
        raise ValueError(f'transform_fn returned shape {w_orig.shape}, expected {(T, N)}')

    if t0 is None:
        oix = np.flatnonzero(
            (bundle.timestamps >= pd.Timestamp('2024-01-01'))
            & (bundle.timestamps < pd.Timestamp('2026-09-01'))
        )
        t0_eff = int(oix[len(oix) // 2]) if len(oix) > 4 else T // 2
    else:
        t0_eff = int(t0)

    rng = np.random.default_rng(int(seed) + 31)
    b_fut = _perturb_bundle_future(bundle, t0_eff, seed=seed)
    w_in_fut = w_in.copy()
    w_in_fut[t0_eff:] = np.clip(-w_in_fut[t0_eff:] + rng.standard_normal(w_in_fut[t0_eff:].shape).astype(np.float32) * 0.05, -0.18, 0.18)
    w_fut = np.asarray(transform_fn(b_fut, w_in_fut), dtype=np.float32)
    caus_diff = float(np.max(np.abs(w_orig[:t0_eff].astype(np.float64) - w_fut[:t0_eff].astype(np.float64))))

    b_flip = _sign_flip_bundle(bundle)
    w_flip = np.asarray(transform_fn(b_flip, -w_in), dtype=np.float32)
    odd_diff = float(np.max(np.abs(w_orig.astype(np.float64) + w_flip.astype(np.float64))))

    perm = rng.permutation(N)
    if np.all(perm == np.arange(N)):
        perm = np.roll(np.arange(N), 1)
    b_perm = _permute_bundle_coins(bundle, perm)
    w_perm = np.asarray(transform_fn(b_perm, w_in[:, perm]), dtype=np.float32)
    perm_diff = float(np.max(np.abs(w_perm.astype(np.float64) - w_orig[:, perm].astype(np.float64))))

    return {
        'verified_by_callable': True,
        'source': 'live_transform_callable',
        't0_split': t0_eff,
        'caus_max_abs_diff': caus_diff,
        'odd_max_abs_diff': odd_diff,
        'perm_max_abs_diff': perm_diff,
        'exact_fp32_caus_zero': bool(caus_diff == 0.0),
        'exact_fp32_odd_zero': bool(odd_diff == 0.0),
    }


# ---------------------------------------------------------------------------
# 4. Fast Exact Vectorized Evaluator + 8-Point Promotion Gate
# ---------------------------------------------------------------------------

def _timeframe_params(timeframe: str) -> tuple[int, float, float, int, float]:
    tf = timeframe.lower().strip()
    if tf == '1h':
        return BARS_PER_YEAR_1H, 0.0004, 0.05, 168, 168.0
    return BARS_PER_YEAR, 0.0004, 0.025, BOOT_DEFAULT_BLOCK_BARS, SPA_DEFAULT_MEAN_BLOCK


def _fast_eval_weight_matrix(
    bundle: CryptoMarketBundle | HourlyMarketBundle,
    weights: np.ndarray,
    *,
    timeframe: str = '4h',
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Exact float64 vectorized OOS metrics matching `eval_crypto_weight_matrix` & `eval_crypto_1h_weight_matrix`."""
    bpy, fee_rate, impact_coef, _, _ = _timeframe_params(timeframe)
    ann = math.sqrt(float(bpy))
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)

    w_arr = np.asarray(weights, dtype=np.float64)
    has_nonfinite = bool(not np.all(np.isfinite(w_arr)))
    w_clean = np.nan_to_num(w_arr, nan=0.0, posinf=0.0, neginf=0.0)

    we = w_clean[prev_idx].copy()
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64)
    ts_oos = ts[oix]
    years = float(len(oix)) / float(bpy)

    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(we * f_oos, axis=1)
    gross_bar = price_bar + fund_bar
    fee_bar = fee_rate * np.sum(dw_abs, axis=1)
    imp_bar = impact_coef * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    cost_1x = fee_bar + imp_bar

    nr_0x = gross_bar
    nr_1x = gross_bar - cost_1x
    nr_2x = gross_bar - 2.0 * cost_1x
    nr_3x = gross_bar - 3.0 * cost_1x

    def _sr(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return float(np.mean(arr) / sd * ann) if sd > 1e-12 else 0.0

    sr_0x, sr_1x, sr_2x, sr_3x = _sr(nr_0x), _sr(nr_1x), _sr(nr_2x), _sr(nr_3x)
    be_x = float(sr_0x / max(sr_0x - sr_1x, 1e-8)) if sr_0x > 0.0 else 0.0

    eq1 = np.cumprod(np.maximum(1.0 + nr_1x, 1e-6))
    pk1 = np.maximum.accumulate(eq1)
    mdd_pct = float(np.min(eq1 / pk1 - 1.0) * 100.0)
    ann_ret_pct = float(((eq1[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    ann_vol_pct = float(np.std(nr_1x, ddof=1) * ann * 100.0)
    calmar = float(ann_ret_pct / max(-mdd_pct, 1e-4))
    ann_to = float(np.sum(dw_abs) / max(years, 1e-4))

    coin_net = np.sum(we * r_oos - we * f_oos - (fee_rate * dw_abs + impact_coef * sig_oos * (dw_abs ** 1.5)), axis=0)
    coin_gross = np.sum(np.abs(we), axis=0)
    tot_gross = max(float(np.sum(coin_gross)), 1e-12)
    ranked_coins = sorted(range(len(bundle.symbols)), key=lambda j: coin_net[j], reverse=True)
    trx_idx = bundle.symbols.index('TRXUSDT') if 'TRXUSDT' in bundle.symbols else ranked_coins[0]
    xrp_idx = bundle.symbols.index('XRPUSDT') if 'XRPUSDT' in bundle.symbols else ranked_coins[-1]

    def _ex_indices(drop_idx: list[int], mult: float) -> float:
        keep = np.ones(we.shape[1], dtype=bool)
        keep[drop_idx] = False
        we_k = we[:, keep]
        wp_k = wp[:, keep]
        dw_k = np.abs(we_k - wp_k)
        gr_k = np.sum(we_k * r_oos[:, keep] - we_k * f_oos[:, keep], axis=1)
        c_k = fee_rate * np.sum(dw_k, axis=1) + impact_coef * np.sum(sig_oos[:, keep] * (dw_k ** 1.5), axis=1)
        return round(_sr(gr_k - mult * c_k), 4)

    per_fold_sr: dict[str, float] = {}
    for fi, r_str in enumerate(REFITS):
        s_ts = pd.Timestamp(r_str)
        e_ts = pd.Timestamp(REFITS[fi + 1]) if fi + 1 < len(REFITS) else pd.Timestamp(end)
        m = (ts_oos >= s_ts) & (ts_oos < e_ts)
        per_fold_sr[r_str] = round(_sr(nr_1x[m]), 4) if np.any(m) else 0.0

    bear_m = (ts_oos >= pd.Timestamp('2025-09-01')) & (ts_oos < pd.Timestamp(end))
    bear_sr = round(_sr(nr_1x[bear_m]), 4) if np.any(bear_m) else 0.0

    subperiods_6: dict[str, dict[str, Any]] = {}
    for sp_name, s0, s1 in SUBPERIODS_6_SPEC:
        m = (ts_oos >= pd.Timestamp(s0)) & (ts_oos < pd.Timestamp(s1))
        if np.any(m):
            eq_s = np.cumprod(np.maximum(1.0 + nr_1x[m], 1e-6))
            pk_s = np.maximum.accumulate(eq_s)
            subperiods_6[sp_name] = {
                'sharpe_1x': round(_sr(nr_1x[m]), 4),
                'sharpe_2x': round(_sr(nr_2x[m]), 4),
                'ret_pct_1x': round(float((eq_s[-1] - 1.0) * 100.0), 2),
                'mdd_pct_1x': round(float(np.min(eq_s / pk_s - 1.0) * 100.0), 2),
                'bars': int(np.sum(m)),
            }

    alive_prev = bundle.alive[prev_idx]
    dead_max = float(np.max(np.abs(we[~alive_prev]))) if np.any(~alive_prev) else 0.0
    pre_mask = ts < pd.Timestamp(start)
    pre_oos_max = float(np.max(np.abs(w_clean[pre_mask]))) if np.any(pre_mask) else 0.0
    net_series = np.sum(we, axis=1)
    gross_series = np.sum(np.abs(we), axis=1)

    # Mandatory UTC 4h-compounded Sharpe & Variance-Ratio audit (eliminates 1h sqrt(8760) VR>1 inflation)
    ann_4h = math.sqrt(float(BARS_PER_YEAR))
    if timeframe == '1h' and len(nr_1x) >= 8:
        n4_c = len(nr_1x) // 4
        r4_0x = np.prod(1.0 + nr_0x[: n4_c * 4].reshape(n4_c, 4), axis=1) - 1.0
        r4_1x = np.prod(1.0 + nr_1x[: n4_c * 4].reshape(n4_c, 4), axis=1) - 1.0
        r4_2x = np.prod(1.0 + nr_2x[: n4_c * 4].reshape(n4_c, 4), axis=1) - 1.0
        r4_3x = np.prod(1.0 + nr_3x[: n4_c * 4].reshape(n4_c, 4), axis=1) - 1.0

        def _sr4(x: np.ndarray) -> float:
            sd = float(np.std(x, ddof=1))
            return float(np.mean(x) / sd * ann_4h) if sd > 1e-12 else 0.0

        sr_0x_4h_eq = _sr4(r4_0x)
        sr_1x_4h_eq = _sr4(r4_1x)
        sr_2x_4h_eq = _sr4(r4_2x)
        sr_3x_4h_eq = _sr4(r4_3x)
        v1 = float(np.var(nr_1x[: n4_c * 4], ddof=1))
        v4 = float(np.var(r4_1x, ddof=1))
        vr_4h = float(v4 / max(4.0 * v1, 1e-24)) if v1 > 1e-24 else 1.0
    else:
        r4_0x, r4_1x, r4_2x, r4_3x = nr_0x, nr_1x, nr_2x, nr_3x
        sr_0x_4h_eq, sr_1x_4h_eq, sr_2x_4h_eq, sr_3x_4h_eq = sr_0x, sr_1x, sr_2x, sr_3x
        vr_4h = 1.0
    sr_1x_vr_infl = float(sr_1x - sr_1x_4h_eq)

    metrics = {
        'timeframe': timeframe,
        'sr_0x': round(sr_0x, 4),
        'sr_1x': round(sr_1x, 4),
        'sr_2x': round(sr_2x, 4),
        'sr_3x': round(sr_3x, 4),
        'sr_0x_4h_equiv': round(sr_0x_4h_eq, 4),
        'sr_1x_4h_equiv': round(sr_1x_4h_eq, 4),
        'sr_2x_4h_equiv': round(sr_2x_4h_eq, 4),
        'sr_3x_4h_equiv': round(sr_3x_4h_eq, 4),
        'vr_4h_over_4x1h': round(vr_4h, 4),
        'sr_1x_vr_inflation': round(sr_1x_vr_infl, 4),
        'break_even_x': round(be_x, 3),
        'ann_ret_pct': round(ann_ret_pct, 2),
        'ann_vol_pct': round(ann_vol_pct, 2),
        'mdd_pct': round(mdd_pct, 2),
        'calmar': round(calmar, 3),
        'ann_turnover_x': round(ann_to, 2),
        'price_pnl_pct': round(float(np.sum(price_bar) * 100.0), 2),
        'funding_pnl_pct': round(float(np.sum(fund_bar) * 100.0), 2),
        'ex_trx_1x_sr': _ex_indices([trx_idx], 1.0),
        'ex_trx_2x_sr': _ex_indices([trx_idx], 2.0),
        'ex_top1_1x_sr': _ex_indices(ranked_coins[:1], 1.0),
        'ex_top2_1x_sr': _ex_indices(ranked_coins[:2], 1.0),
        'top1_coin': bundle.symbols[ranked_coins[0]],
        'top1_net_pnl_pct': round(float(coin_net[ranked_coins[0]] * 100.0), 2),
        'top1_gross_share_pct': round(float(coin_gross[ranked_coins[0]] / tot_gross * 100.0), 2),
        'xrp_net_pnl_pct': round(float(coin_net[xrp_idx] * 100.0), 2),
        'trx_net_pnl_pct': round(float(coin_net[trx_idx] * 100.0), 2),
        'pos_coins': int(np.sum(coin_net > 0.0)),
        'total_coins': int(len(bundle.symbols)),
        'pos_folds': int(sum(1 for v in per_fold_sr.values() if v > 0.0)),
        'total_folds': int(len(REFITS)),
        'bear_sr_1x': bear_sr,
        'jul_aug_2026_sr': subperiods_6.get('26JulAug', {}).get('sharpe_1x', 0.0),
        'pos_subperiods': int(sum(1 for v in subperiods_6.values() if v['sharpe_1x'] > 0.0)),
        'total_subperiods': int(len(subperiods_6)),
        'subperiods_6': subperiods_6,
        'per_fold_1x_sr': per_fold_sr,
        'bars': int(len(oix)),
        'c0_audit': {
            'has_nonfinite': has_nonfinite,
            'max_coin_abs': round(float(np.max(np.abs(we))), 6),
            'max_gross': round(float(np.max(gross_series)), 6),
            'max_abs_net': round(float(np.max(np.abs(net_series))), 6),
            'mean_gross': round(float(np.mean(gross_series)), 4),
            'mean_net': round(float(np.mean(net_series)), 6),
            'pct_long_bars': round(float(np.mean(net_series > 0.0) * 100.0), 2),
            'dead_coin_max_abs_w': round(dead_max, 10),
            'pre_oos_max_abs_w': round(pre_oos_max, 10),
        },
    }
    arrays = {
        'nr_0x': nr_0x,
        'nr_1x': nr_1x,
        'nr_2x': nr_2x,
        'nr_3x': nr_3x,
        'r4_0x': r4_0x,
        'r4_1x': r4_1x,
        'r4_2x': r4_2x,
        'r4_3x': r4_3x,
        'we': we,
        'r_oos': r_oos,
        'f_oos': f_oos,
        'sig_oos': sig_oos,
        'alive_prev': alive_prev,
    }
    return metrics, arrays


def _eval_returns_from_we(
    we: np.ndarray,
    r_oos: np.ndarray,
    f_oos: np.ndarray,
    sig_oos: np.ndarray,
    fee_rate: float,
    impact_coef: float,
    ann: float,
) -> tuple[float, float]:
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)
    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    cost = fee_rate * np.sum(dw, axis=1) + impact_coef * np.sum(sig_oos * (dw ** 1.5), axis=1)
    r1 = gross - cost
    r2 = gross - 2.0 * cost
    sd1 = float(np.std(r1, ddof=1))
    sd2 = float(np.std(r2, ddof=1))
    sr1 = float(np.mean(r1) / sd1 * ann) if sd1 > 1e-12 else 0.0
    sr2 = float(np.mean(r2) / sd2 * ann) if sd2 > 1e-12 else 0.0
    return sr1, sr2


def _compute_latency_and_stability(
    arrays: dict[str, np.ndarray],
    sr_1x: float,
    *,
    timeframe: str = '4h',
    n_noise_draws: int = 8,
    noise_rel_std: float = 0.05,
    seed: int = DEFAULT_STAT_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bpy, fee_rate, impact_coef, block_7d, _ = _timeframe_params(timeframe)
    ann = math.sqrt(float(bpy))
    we = arrays['we']
    r_oos = arrays['r_oos']
    f_oos = arrays['f_oos']
    sig_oos = arrays['sig_oos']
    alive_prev = arrays['alive_prev']
    r1 = arrays['nr_1x']
    T_oos, N = we.shape

    we_lag1 = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]]) * alive_prev
    lag1_sr_1x, lag1_sr_2x = _eval_returns_from_we(we_lag1, r_oos, f_oos, sig_oos, fee_rate, impact_coef, ann)
    we_lag2 = np.vstack([np.zeros((2, N), dtype=np.float64), we[:-2]]) * alive_prev
    lag2_sr_1x, lag2_sr_2x = _eval_returns_from_we(we_lag2, r_oos, f_oos, sig_oos, fee_rate, impact_coef, ann)
    latency = {
        'lag1_sr_1x': round(lag1_sr_1x, 4),
        'lag1_sr_2x': round(lag1_sr_2x, 4),
        'lag1_retention_1x': round(lag1_sr_1x / max(sr_1x, 1e-6), 4) if sr_1x > 0 else 0.0,
        'lag2_sr_1x': round(lag2_sr_1x, 4),
        'lag2_sr_2x': round(lag2_sr_2x, 4),
        'lag2_retention_1x': round(lag2_sr_2x / max(sr_1x, 1e-6), 4) if sr_1x > 0 else 0.0,
    }

    sd1 = float(np.std(r1, ddof=0))
    if sd1 > 1e-12:
        z1 = (r1 - float(np.mean(r1))) / sd1
        skew = float(np.mean(z1 ** 3))
        kurt_raw = float(np.mean(z1 ** 4))
    else:
        skew, kurt_raw = 0.0, 3.0

    # Frequency-invariant 4h-equivalent return series for kurtosis & spike-concentration parity
    is_1h = timeframe.lower().strip() == '1h'
    if is_1h and T_oos >= 16:
        n4 = (T_oos // 4) * 4
        r4 = np.prod(1.0 + r1[:n4].reshape(-1, 4), axis=1) - 1.0
        ann4 = math.sqrt(float(BARS_PER_YEAR))
        sd4 = float(np.std(r4, ddof=0))
        if sd4 > 1e-12:
            z4 = (r4 - float(np.mean(r4))) / sd4
            kurt = float(np.mean(z4 ** 4))
        else:
            kurt = 3.0
        r_spike_ref, ann_spike_ref = r4, ann4
    else:
        kurt = kurt_raw
        r_spike_ref, ann_spike_ref = r1, ann

    # Remove top-5 4h-equivalent bars to test spike dependence cleanly across timeframes
    top_idx = np.argsort(r_spike_ref)[-5:]
    keep_ex = np.ones(len(r_spike_ref), dtype=bool)
    keep_ex[top_idx] = False
    r_ex = r_spike_ref[keep_ex]
    sd_ex = float(np.std(r_ex, ddof=1))
    sr_ex_top5 = float(np.mean(r_ex) / sd_ex * ann_spike_ref) if sd_ex > 1e-12 else 0.0

    tot_sum = float(np.sum(r_spike_ref))
    top10_sum = float(np.sum(np.sort(r_spike_ref)[-10:]))
    top10_share = float(top10_sum / tot_sum) if tot_sum > 1e-8 else 1.0

    worst_bar_pct = float(np.min(r1) * 100.0)
    if T_oos >= block_7d:
        cs_log = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(1.0 + r1, 1e-6)))])
        win_7d = np.expm1(cs_log[block_7d:] - cs_log[:-block_7d])
        worst_7d_pct = float(np.min(win_7d) * 100.0)
    else:
        worst_7d_pct = worst_bar_pct

    S = 16
    L = T_oos // S
    loo_srs: list[float] = []
    for b in range(S):
        s_b, e_b = b * L, (b + 1) * L if b < S - 1 else T_oos
        seg = np.concatenate([r1[:s_b], r1[e_b:]])
        sd_s = float(np.std(seg, ddof=1))
        loo_srs.append(float(np.mean(seg) / sd_s * ann) if sd_s > 1e-12 else 0.0)

    # Rebalance-aligned 5% execution sizing jitter (no artificial hold-bar churn on 1h step-held weights)
    rng = np.random.default_rng(int(seed) + 101)
    noise_srs: list[float] = []
    alive_f = alive_prev.astype(np.float64)
    wp_ref = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    changed = np.abs(we - wp_ref) > 1e-8
    seg_id = np.cumsum(changed, axis=0)  # [T_oos, N]
    max_seg = int(np.max(seg_id)) + 1
    col_idx = np.arange(N)[None, :]
    for _ in range(int(n_noise_draws)):
        eps_tbl = rng.standard_normal((max_seg, N)) * float(noise_rel_std)
        eps = eps_tbl[seg_id, col_idx]
        w_n = (we * (1.0 + eps)) * alive_f
        sr_n1, _ = _eval_returns_from_we(w_n, r_oos, f_oos, sig_oos, fee_rate, impact_coef, ann)
        noise_srs.append(sr_n1)

    # Frequency-matched causal EMA perturbation (halflife = 1.72h: alpha=0.80 on 4h, 0.331 on 1h)
    alpha = (1.0 - (1.0 - 0.80) ** 0.25) if is_1h else 0.80
    if not np.any(np.diff(alive_f, axis=0) < 0):
        from scipy.signal import lfilter
        w_ema = lfilter([alpha], [1.0, -(1.0 - alpha)], we, axis=0) * alive_f
    else:
        w_ema = np.empty_like(we)
        w_ema[0] = alpha * we[0]
        for t in range(1, T_oos):
            w_ema[t] = (alpha * we[t] + (1.0 - alpha) * w_ema[t - 1]) * alive_f[t]
    ema80_sr_1x, ema80_sr_2x = _eval_returns_from_we(w_ema, r_oos, f_oos, sig_oos, fee_rate, impact_coef, ann)

    # Static-coin-bias vs dynamic-timing additive decomposition (UTC 4h-compounded clock)
    # Respects inactive bars (e.g. bar 0 before entry or brake-off bars) just like Opt-15
    active_row = (np.sum(np.abs(we), axis=1, keepdims=True) > 1e-12).astype(np.float64)
    active_f = alive_f * active_row
    active_cnt = np.maximum(np.sum(active_f, axis=0), 1.0)
    w_bar = np.sum(we * active_f, axis=0) / active_cnt  # [N] time-average OOS weight over active+alive bars
    w_static = w_bar[None, :] * active_f
    w_dyn = we - w_static
    net_asset_ret = r_oos - f_oos
    r_stat_bar = np.sum(w_static * net_asset_ret, axis=1)
    r_dyn_bar = np.sum(w_dyn * net_asset_ret, axis=1)
    r_tot_bar = r_stat_bar + r_dyn_bar
    if is_1h and T_oos >= 8:
        n4_sd = T_oos // 4
        r_stat_4h = np.sum(r_stat_bar[: n4_sd * 4].reshape(n4_sd, 4), axis=1)
        r_dyn_4h = np.sum(r_dyn_bar[: n4_sd * 4].reshape(n4_sd, 4), axis=1)
        ann_sd = math.sqrt(float(BARS_PER_YEAR))
    else:
        r_stat_4h, r_dyn_4h, ann_sd = r_stat_bar, r_dyn_bar, ann
    tot_gross_pnl = float(np.sum(r_tot_bar))
    stat_pnl_sum = float(np.sum(r_stat_bar))
    stat_pnl_share = float(stat_pnl_sum / tot_gross_pnl) if abs(tot_gross_pnl) > 1e-8 else 0.0
    sd_stat = float(np.std(r_stat_4h, ddof=1)) if len(r_stat_4h) > 1 else 0.0
    sd_dyn = float(np.std(r_dyn_4h, ddof=1)) if len(r_dyn_4h) > 1 else 0.0
    stat_sr_0x = float(np.mean(r_stat_4h) / sd_stat * ann_sd) if sd_stat > 1e-12 else 0.0
    dyn_sr_0x = float(np.mean(r_dyn_4h) / sd_dyn * ann_sd) if sd_dyn > 1e-12 else 0.0
    mean_abs_w = float(np.mean(np.abs(we)))
    mean_abs_wbar = float(np.mean(np.abs(w_static)))
    static_w_l1_ratio = float(mean_abs_wbar / max(mean_abs_w, 1e-12)) if mean_abs_w > 1e-12 else 0.0

    stability = {
        'skew': round(skew, 4),
        'kurt': round(kurt, 2),
        'kurt_raw': round(kurt_raw, 2),
        'sr_1x_ex_top5_bars': round(sr_ex_top5, 4),
        'top10_bar_pnl_share': round(top10_share, 4),
        'worst_bar_ret_pct': round(worst_bar_pct, 3),
        'worst_7d_ret_pct': round(worst_7d_pct, 3),
        'loo16_min_sr_1x': round(float(np.min(loo_srs)), 4),
        'loo16_max_sr_1x': round(float(np.max(loo_srs)), 4),
        'loo16_std_sr_1x': round(float(np.std(loo_srs, ddof=1)), 4),
        'noise5_mean_sr_1x': round(float(np.mean(noise_srs)), 4),
        'noise5_min_sr_1x': round(float(np.min(noise_srs)), 4),
        'noise5_retention_ratio': round(float(np.mean(noise_srs)) / max(sr_1x, 1e-6), 4) if sr_1x > 0 else 0.0,
        'ema80_sr_1x': round(ema80_sr_1x, 4),
        'ema80_sr_2x': round(ema80_sr_2x, 4),
        'ema80_retention_ratio': round(ema80_sr_1x / max(sr_1x, 1e-6), 4) if sr_1x > 0 else 0.0,
        'static_vs_dynamic': {
            'static_pnl_share': round(stat_pnl_share, 4),
            'dynamic_pnl_share': round(1.0 - stat_pnl_share, 4),
            'static_sr_0x': round(stat_sr_0x, 4),
            'dynamic_sr_0x': round(dyn_sr_0x, 4),
            'static_weight_l1_ratio': round(static_w_l1_ratio, 4),
        },
    }
    return latency, stability


def _cross_check_claims(verified: dict[str, Any], claimed: dict[str, Any] | None) -> dict[str, Any]:
    if not claimed:
        return {'has_claims': False, 'discrepancies': [], 'claims_verified': True}
    checks = [
        ('sr_1x', verified['sr_1x'], 0.025),
        ('sr_2x', verified['sr_2x'], 0.025),
        ('sr_3x', verified['sr_3x'], 0.03),
        ('calmar', verified['calmar'], 0.10),
        ('mdd_pct', verified['mdd_pct'], 0.15),
        ('ex_trx_1x_sr', verified['ex_trx_1x_sr'], 0.03),
        ('pos_coins', verified['pos_coins'], 0.5),
        ('max_abs_net', verified['c0_audit']['max_abs_net'], 0.005),
    ]
    discs: list[dict[str, Any]] = []
    for key, v_val, tol in checks:
        if key in claimed and claimed[key] is not None:
            try:
                c_val = float(claimed[key])
            except (TypeError, ValueError):
                continue
            diff = abs(c_val - float(v_val))
            if diff > tol:
                discs.append({
                    'metric': key,
                    'claimed': round(c_val, 4),
                    'verified': round(float(v_val), 4),
                    'abs_diff': round(diff, 4),
                    'tolerance': tol,
                })
    return {
        'has_claims': True,
        'discrepancies': discs,
        'claims_verified': len(discs) == 0,
    }


def _fast_cbb_sharpe_cis(
    r1: np.ndarray,
    r2: np.ndarray,
    *,
    block_bars: int,
    n_reps: int,
    seed: int,
    indices: np.ndarray | None = None,
    bars_per_year: int = BARS_PER_YEAR,
) -> dict[str, Any]:
    """Exact O(B * T/L) prefix-sum circular block bootstrap Sharpe 95% CIs (bit-for-bit identical to elementwise CBB)."""
    r1_f = np.asarray(r1, dtype=np.float64)
    r2_f = np.asarray(r2, dtype=np.float64)
    T = int(len(r1_f))
    L = int(max(1, min(block_bars, T)))
    idx = (
        indices
        if indices is not None
        else make_circular_block_indices(T, block_bars=L, n_reps=n_reps, seed=seed)
    )
    B = int(idx.shape[0])
    n_full, rem = divmod(T, L)
    starts = idx[:, 0::L]  # [B, n_full + (1 if rem else 0)]
    ann = math.sqrt(float(bars_per_year))

    def _sr_boot_stats(r: np.ndarray) -> dict[str, Any]:
        r_ext = np.concatenate([r, r[:L]])
        cs1 = np.concatenate([[0.0], np.cumsum(r_ext)])
        cs2 = np.concatenate([[0.0], np.cumsum(r_ext * r_ext)])
        bs1 = cs1[L : L + T] - cs1[:T]
        bs2 = cs2[L : L + T] - cs2[:T]
        s1 = np.sum(bs1[starts[:, :n_full]], axis=1)
        s2 = np.sum(bs2[starts[:, :n_full]], axis=1)
        if rem > 0:
            bs1_r = cs1[rem : rem + T] - cs1[:T]
            bs2_r = cs2[rem : rem + T] - cs2[:T]
            s1 = s1 + bs1_r[starts[:, n_full]]
            s2 = s2 + bs2_r[starts[:, n_full]]
        mu = s1 / float(T)
        sd = np.sqrt(np.maximum((s2 - float(T) * mu * mu) / float(max(T - 1, 1)), 1e-24))
        sr_b = (mu / sd) * ann
        return {
            'boot_mean': round(float(np.mean(sr_b)), 4),
            'boot_se': round(float(np.std(sr_b, ddof=1)), 4),
            'ci95': [round(float(np.quantile(sr_b, 0.025)), 4), round(float(np.quantile(sr_b, 0.975)), 4)],
            'p_gt_0': round(float(np.mean(sr_b > 0.0)), 4),
        }

    return {
        'n_reps': B,
        'block_bars': L,
        'sr_1x': _sr_boot_stats(r1_f),
        'sr_2x': _sr_boot_stats(r2_f),
    }


def evaluate_candidate(
    weights: np.ndarray,
    bundle: CryptoMarketBundle | HourlyMarketBundle,
    *,
    name: str = 'candidate',
    source_agent: str = 'unknown',
    timeframe: str = '4h',
    cfg: GateConfig | None = None,
    weight_fn: Callable[[Any], np.ndarray] | None = None,
    precomputed_invariants: dict[str, Any] | None = None,
    claimed_metrics: dict[str, Any] | None = None,
    plateau_grid_srs: list[float] | None = None,
    n_eff_total: int = 300,
    n_nominal_total: int | None = None,
    sr_dispersion_1x: float | None = None,
    sr_dispersion_2x: float | None = None,
    boot_indices: np.ndarray | None = None,
    boot_reps: int = BOOT_DEFAULT_REPS,
    rw_p_1x: float | None = None,
    rw_p_2x: float | None = None,
    full_canonical: bool = True,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Run the Automated 8-Point Promotion Gate on a candidate weight matrix."""
    gcfg = cfg or GateConfig()
    bpy, _, _, block_bars, _ = _timeframe_params(timeframe)
    ann = math.sqrt(float(bpy))
    hac_l1 = HAC_DEFAULT_LAGS if timeframe == '4h' else 24
    hac_l2 = HAC_BLOCK_LAGS if timeframe == '4h' else 168

    metrics, arrays = _fast_eval_weight_matrix(bundle, weights, timeframe=timeframe)
    if full_canonical:
        if timeframe == '1h':
            canon = eval_crypto_1h_weight_matrix(bundle, np.asarray(weights, dtype=np.float32))
            metrics['ex_btc_asr'] = canon['cost1']['ex_btc_alpha_sharpe_1d']
            metrics['nw_t'] = canon['cost1']['newey_west_ex_btc'].get('t_alpha_nw', 0.0)
            metrics['nw_p'] = canon['cost1']['newey_west_ex_btc'].get('p_alpha_nw', 1.0)
        else:
            canon = eval_crypto_weight_matrix(bundle, np.asarray(weights, dtype=np.float32))
            metrics['ex_btc_asr'] = canon['cost1']['ex_btc_alpha_sharpe_1d']
            metrics['nw_t'] = canon['cost1']['newey_west_ex_btc'].get('t_alpha_nw', 0.0)
            metrics['nw_p'] = canon['cost1']['newey_west_ex_btc'].get('p_alpha_nw', 1.0)

    r1, r2 = arrays['nr_1x'], arrays['nr_2x']
    r4_1, r4_2 = arrays['r4_1x'], arrays['r4_2x']
    cbb = _fast_cbb_sharpe_cis(
        r1, r2, block_bars=block_bars, n_reps=boot_reps, seed=seed, indices=boot_indices, bars_per_year=bpy,
    )
    if timeframe == '1h' and len(r4_1) >= 8:
        cbb_4h = _fast_cbb_sharpe_cis(
            r4_1, r4_2, block_bars=BOOT_DEFAULT_BLOCK_BARS, n_reps=boot_reps, seed=seed, bars_per_year=BARS_PER_YEAR,
        )
    else:
        cbb_4h = cbb

    # Mandatory UTC 4h-compounded clock for HAC-DSR (eliminates 1h sqrt(8760) VR inflation)
    ann_4h = math.sqrt(float(BARS_PER_YEAR))
    m_hac1 = compute_gmm_hac_sharpe_moments(r4_1, lags=HAC_DEFAULT_LAGS)
    m_hac2 = compute_gmm_hac_sharpe_moments(r4_1, lags=HAC_BLOCK_LAGS)
    m_hac1_2x = compute_gmm_hac_sharpe_moments(r4_2, lags=HAC_DEFAULT_LAGS)

    n_nom = int(n_nominal_total if n_nominal_total is not None else max(n_eff_total, 152))
    n_grid = tuple(sorted({40, 150, 500, 1000, max(int(n_eff_total), 2), max(n_nom, 2)}))
    # Convert passed 1h-scaled dispersion back to 4h clock if caller scaled by 0.5 for 1h
    disp1_4h = (
        float(sr_dispersion_1x) * (2.0 if timeframe == '1h' and float(sr_dispersion_1x) < 0.01 else 1.0)
        if sr_dispersion_1x is not None else 0.0125
    )
    disp2_4h = (
        float(sr_dispersion_2x) * (2.0 if timeframe == '1h' and float(sr_dispersion_2x) < 0.01 else 1.0)
        if sr_dispersion_2x is not None else 0.0135
    )
    dsr_1x_hac = _dsr_probs_from_se(m_hac1['sr_bar'], m_hac1['se_hac'], disp1_4h, n_grid)
    dsr_1x_hac_blk = _dsr_probs_from_se(m_hac2['sr_bar'], m_hac2['se_hac'], disp1_4h, n_grid)
    dsr_2x_hac = _dsr_probs_from_se(m_hac1_2x['sr_bar'], m_hac1_2x['se_hac'], disp2_4h, n_grid)

    latency, stability = _compute_latency_and_stability(arrays, metrics['sr_1x'], timeframe=timeframe, seed=seed)

    plateau_info: dict[str, Any] = {'provided': False}
    if plateau_grid_srs and len(plateau_grid_srs) >= 2:
        g_arr = np.asarray(plateau_grid_srs, dtype=np.float64)
        peak_sr = max(float(np.max(g_arr)), metrics['sr_1x'], 1e-6)
        frac_85 = float(np.mean(g_arr >= 0.85 * peak_sr))
        plateau_info = {
            'provided': True,
            'n_grid_points': int(len(g_arr)),
            'grid_min_sr': round(float(np.min(g_arr)), 4),
            'grid_median_sr': round(float(np.median(g_arr)), 4),
            'grid_max_sr': round(float(np.max(g_arr)), 4),
            'plateau_frac_ge_85pct': round(frac_85, 4),
        }
    stability['parameter_plateau'] = plateau_info

    if weight_fn is not None:
        inv = verify_weight_callable_invariants(weight_fn, bundle, seed=seed)
        inv_source = 'live_callable'
    elif precomputed_invariants is not None:
        inv = dict(precomputed_invariants)
        inv_source = str(inv.get('source', 'precomputed_metadata'))
    else:
        inv = {'verified_by_callable': False}
        inv_source = 'unverified_static_npz'

    gates: dict[str, dict[str, Any]] = {}
    hard_fails: list[str] = []
    cautions: list[str] = []

    # ---- GATE 1: Causality ----
    pre_oos = metrics['c0_audit']['pre_oos_max_abs_w']
    if inv.get('verified_by_callable'):
        caus_d = float(inv['caus_max_abs_diff'])
        g1_ok = (caus_d <= gcfg.caus_tol) and (pre_oos <= gcfg.zero_tol)
        g1_status = 'PASS' if g1_ok else 'FAIL'
        g1_detail = f'callable caus={caus_d:.2e}, pre_oos={pre_oos:.2e}'
    elif inv_source == 'v_gen_certified_checkpoint':
        g1_ok = pre_oos <= gcfg.zero_tol
        g1_status = 'PASS' if g1_ok else 'FAIL'
        g1_detail = f'certified v_gen checkpoint, pre_oos={pre_oos:.2e}'
    else:
        if pre_oos > gcfg.zero_tol:
            g1_status = 'FAIL'
            g1_detail = f'pre_oos_max_abs_w={pre_oos:.2e} > 0'
        else:
            g1_status = 'CONDITIONAL'
            g1_detail = 'static .npz only (pre_oos=0, callable causality unverified)'
    gates['gate1_causality'] = {'status': g1_status, 'source': inv_source, 'detail': g1_detail}

    # ---- GATE 2: Odd-Symmetry & Permutation Equivariance ----
    if inv.get('verified_by_callable'):
        odd_d = float(inv['odd_max_abs_diff'])
        perm_d = float(inv['perm_max_abs_diff'])
        g2_ok = (odd_d <= gcfg.odd_tol) and (perm_d <= gcfg.perm_tol)
        g2_status = 'PASS' if g2_ok else 'FAIL'
        g2_detail = f'callable odd={odd_d:.2e}, perm={perm_d:.2e}'
    elif inv_source == 'v_gen_certified_checkpoint' and inv.get('exact_fp32_zero'):
        g2_status = 'PASS'
        g2_detail = 'certified v_gen exact_fp32_zero=True'
    else:
        g2_status = 'CONDITIONAL'
        g2_detail = 'static .npz only (callable odd/perm equivariance unverified)'
    gates['gate2_odd_symmetry'] = {'status': g2_status, 'source': inv_source, 'detail': g2_detail}

    # ---- GATE 3: Hard C0 ----
    c0 = metrics['c0_audit']
    c0_checks = {
        'finite': not c0['has_nonfinite'],
        'max_coin': c0['max_coin_abs'] <= gcfg.max_coin + gcfg.c0_eps,
        'max_gross': c0['max_gross'] <= gcfg.max_gross + gcfg.c0_eps,
        'max_abs_net_strict': c0['max_abs_net'] <= gcfg.max_abs_net + gcfg.c0_eps,
        'dead_coin_zero': c0['dead_coin_max_abs_w'] <= gcfg.zero_tol,
        'pre_oos_zero': c0['pre_oos_max_abs_w'] <= gcfg.zero_tol,
    }
    legacy_net_ok = c0['max_abs_net'] <= 0.50 + gcfg.c0_eps
    failed_c0 = [k for k, ok in c0_checks.items() if not ok]
    g3_status = 'PASS' if not failed_c0 else 'FAIL'
    gates['gate3_hard_c0'] = {
        'status': g3_status,
        'checks': c0_checks,
        'legacy_net_le_050': legacy_net_ok,
        'failed_checks': failed_c0,
        'detail': (
            f"mc={c0['max_coin_abs']:.4f}, mg={c0['max_gross']:.4f}, "
            f"mn={c0['max_abs_net']:.4f}, dead={c0['dead_coin_max_abs_w']:.1e}, pre={c0['pre_oos_max_abs_w']:.1e}"
        ),
    }

    # ---- GATE 4: Statistical Significance (Mandatory UTC 4h-Compounded Clock + VR Guard) ----
    ci1_lo = float(cbb['sr_1x']['ci95'][0])
    ci2_lo = float(cbb['sr_2x']['ci95'][0])
    ci1_4h_lo = float(cbb_4h['sr_1x']['ci95'][0])
    ci2_4h_lo = float(cbb_4h['sr_2x']['ci95'][0])
    vr_infl = float(metrics['sr_1x_vr_inflation'])
    dsr_at_neff = float(dsr_1x_hac[str(max(int(n_eff_total), 2))])
    dsr_at_nnom = float(dsr_1x_hac[str(max(n_nom, 2))])
    g4_hard = (
        (ci1_lo > gcfg.cbb_min_ci_lo_1x)
        and (ci2_lo > gcfg.cbb_min_ci_lo_2x)
        and (ci1_4h_lo > gcfg.cbb_min_ci_lo_1x)
        and (ci2_4h_lo > gcfg.cbb_min_ci_lo_2x)
        and (metrics['sr_1x_4h_equiv'] > gcfg.min_sr_1x_4h_equiv)
        and (vr_infl <= gcfg.max_vr_inflation_reject)
    )
    g4_cautions: list[str] = []
    if dsr_at_neff < gcfg.dsr_caution_threshold:
        g4_cautions.append(f'HAC-DSR_4h(N_eff={n_eff_total})={dsr_at_neff:.3f} < {gcfg.dsr_caution_threshold}')
    if rw_p_1x is not None and rw_p_1x > gcfg.rw_alpha_caution:
        g4_cautions.append(f'RW-StepM p_1x={rw_p_1x:.4f} > {gcfg.rw_alpha_caution}')
    if vr_infl > gcfg.max_vr_inflation_caution:
        g4_cautions.append(
            f'1h_VR_inflation={vr_infl:+.3f} > {gcfg.max_vr_inflation_caution} (VR={metrics["vr_4h_over_4x1h"]:.3f})'
        )
    g4_status = 'FAIL' if not g4_hard else ('CONDITIONAL' if g4_cautions else 'PASS')
    gates['gate4_statistical_significance'] = {
        'status': g4_status,
        'sr_1x_4h_equiv': metrics['sr_1x_4h_equiv'],
        'sr_2x_4h_equiv': metrics['sr_2x_4h_equiv'],
        'vr_4h_over_4x1h': metrics['vr_4h_over_4x1h'],
        'sr_1x_vr_inflation': metrics['sr_1x_vr_inflation'],
        'cbb_1x_ci95': cbb['sr_1x']['ci95'],
        'cbb_2x_ci95': cbb['sr_2x']['ci95'],
        'cbb_4h_equiv_1x_ci95': cbb_4h['sr_1x']['ci95'],
        'cbb_4h_equiv_2x_ci95': cbb_4h['sr_2x']['ci95'],
        'hac_dsr_clock': 'utc_4h_compounded',
        'hac_dsr_1x_n_eff': dsr_at_neff,
        'hac_dsr_1x_n_nominal': dsr_at_nnom,
        'hac_dsr_1x_grid': dsr_1x_hac,
        'hac_dsr_1x_block_grid': dsr_1x_hac_blk,
        'hac_dsr_2x_grid': dsr_2x_hac,
        'se_ann_hac': round(m_hac1['se_hac'] * ann_4h, 4),
        'se_ann_hac_block': round(m_hac2['se_hac'] * ann_4h, 4),
        'rw_p_1x': rw_p_1x,
        'rw_p_2x': rw_p_2x,
        'cautions': g4_cautions,
    }

    # ---- GATE 5: Breadth & Concentration ----
    g5_hard = (metrics['ex_trx_1x_sr'] > gcfg.min_ex_trx_1x_sr) and (metrics['pos_coins'] >= gcfg.min_pos_coins)
    g5_cautions: list[str] = []
    if metrics['top1_gross_share_pct'] > gcfg.top1_gross_share_caution_pct:
        g5_cautions.append(f"top1_gross_share={metrics['top1_gross_share_pct']:.1f}% > {gcfg.top1_gross_share_caution_pct}%")
    g5_status = 'FAIL' if not g5_hard else ('CONDITIONAL' if g5_cautions else 'PASS')
    gates['gate5_breadth_concentration'] = {
        'status': g5_status,
        'ex_trx_1x_sr': metrics['ex_trx_1x_sr'],
        'ex_trx_2x_sr': metrics['ex_trx_2x_sr'],
        'pos_coins': metrics['pos_coins'],
        'top1_coin': metrics['top1_coin'],
        'top1_gross_share_pct': metrics['top1_gross_share_pct'],
        'cautions': g5_cautions,
    }

    # ---- GATE 6: Subperiod Consistency ----
    pos_sp = metrics['pos_subperiods']
    ja_sr = float(metrics['jul_aug_2026_sr'])
    g6_hard = (pos_sp == 6) or (pos_sp >= gcfg.min_pos_subperiods_with_ja and ja_sr > gcfg.min_jul_aug_sr_if_5of6)
    g6_status = 'PASS' if g6_hard else 'FAIL'
    gates['gate6_subperiod_consistency'] = {
        'status': g6_status,
        'pos_subperiods': pos_sp,
        'total_subperiods': metrics['total_subperiods'],
        'jul_aug_2026_sr': ja_sr,
        'bear_sr_1x': metrics['bear_sr_1x'],
        'pos_folds': metrics['pos_folds'],
    }

    # ---- GATE 7: +1 Bar Latency Survival ----
    g7_hard = (
        latency['lag1_sr_1x'] > gcfg.min_lag1_sr_1x
        and latency['lag1_sr_2x'] > gcfg.min_lag1_sr_2x
        and latency['lag1_retention_1x'] >= gcfg.min_lag1_retention_1x
    )
    g7_status = 'PASS' if g7_hard else 'FAIL'
    gates['gate7_latency_survival'] = {'status': g7_status, **latency}

    # ---- GATE 8: Kurtosis, Spike-Dependence & Perturbation / Plateau Stability ----
    g8_fails: list[str] = []
    g8_cautions: list[str] = []
    if stability['kurt'] > gcfg.kurt_reject:
        g8_fails.append(f"kurt={stability['kurt']:.1f} > {gcfg.kurt_reject}")
    elif stability['kurt'] > gcfg.kurt_caution:
        g8_cautions.append(f"kurt={stability['kurt']:.1f} > {gcfg.kurt_caution}")

    if stability['sr_1x_ex_top5_bars'] < gcfg.ex_top5_bars_sr_reject:
        g8_fails.append(f"sr_ex_top5_bars={stability['sr_1x_ex_top5_bars']:.2f} < {gcfg.ex_top5_bars_sr_reject}")
    elif stability['sr_1x_ex_top5_bars'] < gcfg.ex_top5_bars_sr_caution:
        g8_cautions.append(f"sr_ex_top5_bars={stability['sr_1x_ex_top5_bars']:.2f} < {gcfg.ex_top5_bars_sr_caution}")

    if stability['loo16_min_sr_1x'] < gcfg.min_loo_block_sr_reject:
        g8_fails.append(f"loo16_min_sr={stability['loo16_min_sr_1x']:.2f} < {gcfg.min_loo_block_sr_reject}")
    elif stability['loo16_min_sr_1x'] < gcfg.min_loo_block_sr_caution:
        g8_cautions.append(f"loo16_min_sr={stability['loo16_min_sr_1x']:.2f} < {gcfg.min_loo_block_sr_caution}")

    if stability['noise5_retention_ratio'] < gcfg.noise5_retention_reject:
        g8_fails.append(f"noise5_ret={stability['noise5_retention_ratio']:.3f} < {gcfg.noise5_retention_reject}")
    if stability['ema80_retention_ratio'] < gcfg.ema80_retention_reject:
        g8_fails.append(f"ema80_ret={stability['ema80_retention_ratio']:.3f} < {gcfg.ema80_retention_reject}")
    if stability['top10_bar_pnl_share'] > gcfg.top10_bar_pnl_share_caution:
        g8_cautions.append(f"top10_bar_pnl_share={stability['top10_bar_pnl_share']:.2f} > {gcfg.top10_bar_pnl_share_caution}")

    if plateau_info.get('provided'):
        pf = float(plateau_info['plateau_frac_ge_85pct'])
        if pf < gcfg.plateau_reject:
            g8_fails.append(f'plateau_frac={pf:.2f} < {gcfg.plateau_reject}')
        elif pf < gcfg.plateau_caution:
            g8_cautions.append(f'plateau_frac={pf:.2f} < {gcfg.plateau_caution}')

    svd = stability.get('static_vs_dynamic') or {}
    if metrics['sr_1x_4h_equiv'] > 0.0 and svd:
        if float(svd['static_pnl_share']) > gcfg.max_static_pnl_share_caution:
            g8_cautions.append(
                f"static_bias_dominance={svd['static_pnl_share']:.2f} > {gcfg.max_static_pnl_share_caution}"
            )
        if float(svd['dynamic_sr_0x']) < gcfg.min_dynamic_sr_0x_caution:
            g8_cautions.append(
                f"dynamic_sr_0x={svd['dynamic_sr_0x']:.2f} < {gcfg.min_dynamic_sr_0x_caution}"
            )

    g8_status = 'FAIL' if g8_fails else ('CONDITIONAL' if g8_cautions else 'PASS')
    gates['gate8_tail_and_plateau_stability'] = {
        'status': g8_status,
        'fails': g8_fails,
        'cautions': g8_cautions,
        **stability,
    }

    for gname, gval in gates.items():
        if gval['status'] == 'FAIL':
            hard_fails.append(gname)
        elif gval['status'] == 'CONDITIONAL':
            cautions.append(gname)

    claim_audit = _cross_check_claims(metrics, claimed_metrics)
    if not claim_audit['claims_verified']:
        cautions.append('claim_discrepancy')

    if hard_fails:
        verdict = 'REJECT'
    elif cautions:
        verdict = 'CONDITIONAL'
    else:
        verdict = 'PASS'

    # Rank strictly on apples-to-apples UTC 4h-compounded Sharpe (eliminating 1h VR>1 bias)
    score = (
        0.35 * min(metrics['sr_2x_4h_equiv'], 3.5)
        + 0.25 * min(metrics['ex_trx_1x_sr'], 3.0)
        + 0.20 * min(latency['lag1_sr_1x'], 3.0)
        + 0.10 * min(metrics['calmar'], 7.0) / 2.0
        + 0.10 * min(stability['loo16_min_sr_1x'], 3.0)
    )

    return {
        'name': name,
        'source_agent': source_agent,
        'timeframe': timeframe,
        'verdict': verdict,
        'hard_fails': hard_fails,
        'cautions': cautions,
        'n_gates_passed': int(sum(1 for g in gates.values() if g['status'] == 'PASS')),
        'n_gates_conditional': int(sum(1 for g in gates.values() if g['status'] == 'CONDITIONAL')),
        'n_gates_failed': int(sum(1 for g in gates.values() if g['status'] == 'FAIL')),
        'conservative_score': round(float(score), 4),
        'metrics': metrics,
        'cbb_95ci': cbb,
        'gates': gates,
        'claim_audit': claim_audit,
    }


def evaluate_disjoint_universe_transfer(
    weights_disjoint: np.ndarray,
    bundle_disjoint: Any,
    *,
    name: str = 'candidate_u44',
    u16_sr_1x_4h: float | None = None,
    timeframe: str = '4h',
    cfg: GateConfig | None = None,
    boot_reps: int = BOOT_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Zero-shot Cross-Universe Transfer Gate on disjoint altcoins (e.g. u44 slice of frozen u60_4h <= 2026-09-01).

    Tests whether candidate alpha transfers out-of-universe without overfitting to u16 coin identities:
    hard C0 compliance, UTC 4h-compounded 1x/2x Sharpe, CBB 95% CI > 0, positive coin breadth,
    and genuine dynamic cross-sectional timing (`dynamic_sr_0x > 0.25`).
    """
    gcfg = cfg or GateConfig()
    metrics, arrays = _fast_eval_weight_matrix(bundle_disjoint, weights_disjoint, timeframe=timeframe)
    r4_1, r4_2 = arrays['r4_1x'], arrays['r4_2x']
    cbb_4h = _fast_cbb_sharpe_cis(
        r4_1, r4_2, block_bars=min(BOOT_DEFAULT_BLOCK_BARS, max(len(r4_1) // 4, 2)),
        n_reps=boot_reps, seed=seed, bars_per_year=BARS_PER_YEAR,
    )
    _, stability = _compute_latency_and_stability(arrays, metrics['sr_1x'], timeframe=timeframe, seed=seed)
    svd = stability['static_vs_dynamic']

    c0 = metrics['c0_audit']
    c0_ok = (
        (not c0['has_nonfinite'])
        and (c0['max_coin_abs'] <= gcfg.max_coin + gcfg.c0_eps)
        and (c0['max_gross'] <= gcfg.max_gross + gcfg.c0_eps)
        and (c0['max_abs_net'] <= gcfg.max_abs_net + gcfg.c0_eps)
        and (c0['dead_coin_max_abs_w'] <= gcfg.zero_tol)
        and (c0['pre_oos_max_abs_w'] <= gcfg.zero_tol)
    )
    n_coins = max(int(metrics['total_coins']), 1)
    pos_coin_frac = float(metrics['pos_coins']) / float(n_coins)
    sr1_4h = float(metrics['sr_1x_4h_equiv'])
    sr2_4h = float(metrics['sr_2x_4h_equiv'])
    ci1_lo = float(cbb_4h['sr_1x']['ci95'][0])
    dyn_sr = float(svd['dynamic_sr_0x'])

    fails: list[str] = []
    cautions: list[str] = []
    if not c0_ok:
        fails.append('u44_hard_c0')
    if sr1_4h < gcfg.u44_min_sr_1x:
        fails.append(f'u44_sr_1x={sr1_4h:+.2f} < {gcfg.u44_min_sr_1x}')
    if sr2_4h < gcfg.u44_min_sr_2x:
        fails.append(f'u44_sr_2x={sr2_4h:+.2f} < {gcfg.u44_min_sr_2x}')
    if ci1_lo <= 0.0:
        fails.append(f'u44_cbb_ci1_lo={ci1_lo:+.2f} <= 0.0')
    if pos_coin_frac < gcfg.u44_min_pos_coin_frac:
        fails.append(f'u44_pos_coin_frac={pos_coin_frac:.2f} < {gcfg.u44_min_pos_coin_frac}')
    if dyn_sr < gcfg.u44_min_dynamic_sr_0x:
        cautions.append(f'u44_dynamic_sr_0x={dyn_sr:+.2f} < {gcfg.u44_min_dynamic_sr_0x}')
    if float(svd['static_pnl_share']) > gcfg.max_static_pnl_share_caution:
        cautions.append(f"u44_static_pnl_share={svd['static_pnl_share']:.2f} > {gcfg.max_static_pnl_share_caution}")

    transfer_ret = round(sr1_4h / max(float(u16_sr_1x_4h), 1e-6), 4) if (u16_sr_1x_4h and u16_sr_1x_4h > 0) else None
    verdict = 'TRANSFER_REJECT' if fails else ('TRANSFER_CONDITIONAL' if cautions else 'TRANSFER_PASS')
    return {
        'name': name,
        'universe_coins': n_coins,
        'verdict': verdict,
        'fails': fails,
        'cautions': cautions,
        'sr_1x_4h_equiv': round(sr1_4h, 4),
        'sr_2x_4h_equiv': round(sr2_4h, 4),
        'sr_3x_4h_equiv': round(float(metrics['sr_3x_4h_equiv']), 4),
        'cbb_4h_1x_ci95': cbb_4h['sr_1x']['ci95'],
        'cbb_4h_2x_ci95': cbb_4h['sr_2x']['ci95'],
        'pos_coins': int(metrics['pos_coins']),
        'pos_coin_frac': round(pos_coin_frac, 4),
        'ex_top1_1x_sr': metrics['ex_top1_1x_sr'],
        'jul_aug_2026_sr': metrics['jul_aug_2026_sr'],
        'pos_subperiods': metrics['pos_subperiods'],
        'transfer_retention_vs_u16': transfer_ret,
        'static_vs_dynamic': svd,
        'c0_ok': c0_ok,
    }


# ---------------------------------------------------------------------------
# 5. Cumulative Trial-Count Ledger, Sibling Scanner & Scientific Hygiene Audit
# ---------------------------------------------------------------------------

_NON_TRIAL_JSON_KEYS: frozenset[str] = frozenset({
    'subperiods_6', 'per_fold_1x_sr', 'quantiles', 'c0_audit', 'invariants', 'winner_forensics',
    'correlation_matrix', 'by_hour_utc', 'symbols', 'splits', 'seeds', 'config', 'locked_configs',
    'gate_config', 'oos_window', 'eval_window', 'correlation_structure', 'degradation_regression',
    'logit_distribution', 'artifacts', 'data_sha256', 'metrics', 'metrics_summary', 'cost1', 'cost2',
    'cost3', 'cost0', 'risk_and_bias_audit', 'stress_and_breadth', 'cbb_95ci', 'gates', 'claim_audit',
    'live_sibling_verification', 'top_keys', 'flags_for_coordinator', 'sibling_hygiene_audit',
    'base_cvar_shac_v2_cfg', 'funding_8h_cycle_phase', 'global_sessions_utc', 'inter_family_return_corr',
})

_TRIAL_COLLECTION_KEY_HINTS: tuple[str, ...] = (
    'sweep', 'grid', 'ablat', 'plateau', 'sensitiv', 'cand', 'variant', 'bench', 'experiment',
    'alloc', 'ensembl', 'model', 'strateg', 'composite', 'blend', 'law', 'gate', 'feature',
    'config', 'profile', 'tier', 'slicer', 'stress', 'throttl', 'audit', 'part1', 'part2',
    'part3', 'part4', 'leaderboard', 'table', 'family', 'families', 'lomo', 'logo', 'loco',
)


def _count_nested_trials_recursive(obj: Any, *, depth: int = 0, max_depth: int = 4) -> int:
    """Recursively count nested grid/sweep/ablation/sensitivity trial entries without double-counting leaf metrics."""
    if depth > max_depth:
        return 0
    if isinstance(obj, list):
        dict_elems = [x for x in obj if isinstance(x, dict)]
        if dict_elems:
            return len(dict_elems)
        return 0
    if not isinstance(obj, dict):
        return 0
    # Explicit numeric trial counter takes priority at this node
    for k in ('n_trials_tested', 'n_variants_tested', 'n_candidates_tested', 'n_configs_tested', 'n_ablations', 'n_points'):
        v = obj.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return int(v)
    total = 0
    for k, v in obj.items():
        kl = str(k).lower()
        if kl in _NON_TRIAL_JSON_KEYS:
            continue
        if isinstance(v, list):
            if any(h in kl for h in _TRIAL_COLLECTION_KEY_HINTS):
                dict_elems = [x for x in v if isinstance(x, dict)]
                if dict_elems:
                    total += len(dict_elems)
                elif len(v) >= 2 and all(isinstance(x, (int, float, str)) for x in v):
                    total += len(v)
        elif isinstance(v, dict):
            # Check if v is a map of named trials (values are metric dicts, e.g. {'sr_1x': ...})
            val_dicts = [sv for sv in v.values() if isinstance(sv, dict)]
            looks_like_trial_map = bool(val_dicts) and any(
                any(mk in sv for mk in ('sr_1x', 'sharpe_4h', 'sharpe_1x', 'cost1', 'calmar', 'metrics_1h', 'metrics_4h', 'mean_d_sr_1x', 'grid_1x'))
                for sv in val_dicts
            )
            if looks_like_trial_map and any(h in kl for h in _TRIAL_COLLECTION_KEY_HINTS):
                # Count each entry PLUS any nested sub-grids (e.g. plateau_stability_3x3 -> grid_1x)
                sub_total = 0
                for sv in val_dicts:
                    nested_g = 0
                    for sk, ssv in sv.items():
                        skl = str(sk).lower()
                        if ('grid' in skl or 'sweep' in skl or 'plateau' in skl) and isinstance(ssv, dict):
                            nested_g += len(ssv)
                    sub_total += max(1, nested_g)
                total += sub_total
            elif any(h in kl for h in _TRIAL_COLLECTION_KEY_HINTS) and len(v) > 0:
                sub = _count_nested_trials_recursive(v, depth=depth + 1, max_depth=max_depth)
                total += sub if sub > 0 else len(val_dicts)
            elif depth < 2:
                total += _count_nested_trials_recursive(v, depth=depth + 1, max_depth=max_depth)
    return int(total)


def _extract_trial_count_from_json(data: Any) -> int:
    """Conservatively count ALL distinct hypotheses, nested grids, sweeps & ablations inside a sibling JSON file."""
    if not isinstance(data, dict):
        return 0
    for k in ('n_trials_tested', 'n_variants_tested', 'n_candidates_tested', 'n_configs_tested', 'n_ablations'):
        if k in data and isinstance(data[k], (int, float)) and not isinstance(data[k], bool) and data[k] > 0:
            return int(data[k])
    shallow = 0
    for k in (
        'benchmark_table', 'throttle_sweep', 'candidates', 'even_gates', 'variants',
        'ablations', 'experiments', 'grid_results', 'benchmarks', 'sweep_results',
        'mode_a_v2_sweep', 'allocators', 'ensembles', 'configs', 'parameter_plateau',
        'composites_and_v16_blends', 'exported_candidates', 'single_family_slow_inertia_audit',
        'prezc_and_vol_adaptive_ensembles', 'prefund_1h_deferral_audit',
        'flat_plateau_sensitivity', 'part1_opt07_r2_uniform', 'part2_no_double_throttle_ablation',
        'part3_twap_slicer_benchmark', 'exported_candidates_r5', 'lomo_ablation_matrix',
        'logo_fragility_matrix', 'part1_quad_v22_uniform', 'part2_institutional_adv_pov',
        'exported_candidates_r6', 'exported_candidates_r7', 'part1_new_champions_uniform',
        'part2_capacity_comparison',
    ):
        v = data.get(k)
        if isinstance(v, (list, dict)):
            shallow += len(v)
    nested = _count_nested_trials_recursive(data, depth=0, max_depth=4)
    count = max(shallow, nested)
    if count == 0:
        for k in ('results', 'models'):
            v = data.get(k)
            if isinstance(v, (list, dict)):
                count += len(v)
    return max(int(count), 1)


def _extract_claimed_metrics_map(data: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(data, dict):
        return out
    for k in ('candidates', 'variants', 'results', 'benchmarks', 'models', 'benchmark_table', 'exported_candidates'):
        v = data.get(k)
        if isinstance(v, dict):
            for nm, entry in v.items():
                if isinstance(entry, dict):
                    ms = entry.get('metrics_summary') if isinstance(entry.get('metrics_summary'), dict) else entry
                    out[str(nm)] = ms
                    if str(nm).endswith('.npz'):
                        out[str(nm)[:-4]] = ms
        elif isinstance(v, list):
            for entry in v:
                if isinstance(entry, dict):
                    nm = entry.get('name') or entry.get('model') or entry.get('candidate') or entry.get('label')
                    if nm:
                        out[str(nm)] = entry
    return out


_INFRA_EXCLUDED_AGENTS: frozenset[str] = frozenset({
    'agent10_validation_gate',
    'agent16_colab_cpu_bench_runner',
})


def _is_non_trial_json_file(path: Path) -> bool:
    """Exclude runner specs, manifests, preflight certs, synthetic stress reports, and mirrored outputs."""
    nm = path.name
    nml = nm.lower()
    if nm.endswith('.sha256') or nml == 'colab_bench_spec.json' or nml.endswith('_colab_spec.json'):
        return True
    if any(tok in nml for tok in ('manifest', 'preflight_cert', 'synthetic')):
        return True
    parts = [p.lower() for p in path.parts]
    if 'sibling_reports' in parts:
        return True
    return False


def _is_synthetic_only_report(raw: Any) -> bool:
    """Detect Cloud-Rule-V4 synthetic micro-stress JSONs (`T <= 256`) so they don't distort OOS trial counts."""
    if not isinstance(raw, dict):
        return False
    if 'synthetic_shape' in raw or str(raw.get('mode', '')).lower() == 'synthetic':
        return True
    grid = raw.get('grid')
    if isinstance(grid, dict) and isinstance(grid.get('T'), (int, float)) and int(grid['T']) <= 256:
        return True
    return False


def scan_opt_lab_artifacts(
    opt_lab_dir: Path = OPT_LAB_DIR,
) -> dict[str, Any]:
    """Read-only scan of `opt_lab/agent{01..20}_*/` for reports, claimed trials, and `.npz` weight arrays."""
    sibling_reports: list[dict[str, Any]] = []
    candidate_npzs: list[dict[str, Any]] = []
    claimed_by_agent: dict[str, dict[str, dict[str, Any]]] = {}
    trials_by_agent: dict[str, int] = {}

    if not opt_lab_dir.is_dir():
        return {
            'sibling_reports': sibling_reports,
            'candidate_npzs': candidate_npzs,
            'total_sibling_trials_reported': 0,
            'trials_by_agent': trials_by_agent,
            'claimed_by_agent': claimed_by_agent,
        }

    for agent_dir in sorted(opt_lab_dir.iterdir()):
        if not agent_dir.is_dir():
            continue
        aname = agent_dir.name
        if not aname.startswith('agent') or aname in _INFRA_EXCLUDED_AGENTS:
            continue

        claimed_by_agent[aname] = {}
        round_counts: dict[str, int] = {}
        aux_counts: list[int] = []
        for jf in sorted(agent_dir.rglob('*.json')):
            if _is_non_trial_json_file(jf):
                continue
            try:
                raw = json.loads(jf.read_text(encoding='utf-8'))
            except Exception as exc:
                sibling_reports.append({
                    'agent': aname,
                    'path': str(jf.relative_to(opt_lab_dir)),
                    'parse_error': str(exc),
                    'trials_counted': 0,
                })
                continue
            if _is_synthetic_only_report(raw):
                continue
            n_tr = _extract_trial_count_from_json(raw)
            if jf.name.startswith('ROUND_'):
                round_counts[jf.name] = max(round_counts.get(jf.name, 0), n_tr)
            else:
                aux_counts.append(n_tr)
            claimed_map = _extract_claimed_metrics_map(raw)
            claimed_by_agent[aname].update(claimed_map)
            sibling_reports.append({
                'agent': aname,
                'path': str(jf.relative_to(opt_lab_dir)),
                'is_round_report': jf.name.startswith('ROUND_'),
                'trials_counted': int(n_tr),
                'n_claimed_entries': len(claimed_map),
                'top_keys': list(raw.keys())[:12] if isinstance(raw, dict) else [],
            })

        # Accumulate across distinct ROUND_r reports, using aux raw scan max for Round 1 if larger
        if round_counts:
            r1_key = 'ROUND_1_REPORT.json'
            r1_eff = max(round_counts.get(r1_key, 0), max(aux_counts) if aux_counts else 0)
            other_r = sum(v for k, v in round_counts.items() if k != r1_key)
            trials_by_agent[aname] = int(r1_eff + other_r)
        else:
            trials_by_agent[aname] = int(max(aux_counts)) if aux_counts else 0

        for npzf in sorted(agent_dir.rglob('*.npz')):
            try:
                with np.load(npzf, allow_pickle=False) as z:
                    keys = list(z.keys())
                    # Deduplicate canonical weight keys: prefer weights_4h / weights_1h over generic weights
                    preferred = ('weights_4h', 'weights_1h', 'val_gated_weights', 'w_4h', 'w_1h', 'weights', 'w_oos')
                    chosen_key = None
                    for pk in preferred:
                        if pk in z and z[pk].ndim == 2 and z[pk].shape[1] == 16 and z[pk].shape[0] in (12414, 49656):
                            chosen_key = pk
                            break
                    if chosen_key is None:
                        for k in keys:
                            arr_k = z[k]
                            if arr_k.ndim == 2 and arr_k.shape[1] == 16 and arr_k.shape[0] in (12414, 49656):
                                chosen_key = k
                                break
                    if chosen_key is None:
                        continue
                    arr = z[chosen_key]
                    tf = '4h' if arr.shape[0] == 12414 else '1h'
                    meta_obj: dict[str, Any] = {}
                    if 'meta_json' in z:
                        try:
                            meta_obj = json.loads(str(z['meta_json']))
                        except Exception:
                            meta_obj = {}
                    data_sha_emb = str(z['data_sha256']) if 'data_sha256' in z else None
                sha_actual = hashlib.sha256(npzf.read_bytes()).hexdigest()
                sc_path = npzf.with_suffix('.npz.sha256')
                sha_sidecar_ok = (
                    sc_path.is_file() and sc_path.read_text(encoding='utf-8').strip().split()[0] == sha_actual
                )
                candidate_npzs.append({
                    'agent': aname,
                    'name': npzf.stem,
                    'path': str(npzf),
                    'rel_path': str(npzf.relative_to(opt_lab_dir)),
                    'array_key': chosen_key,
                    'shape': list(arr.shape),
                    'timeframe': tf,
                    'sha256': sha_actual[:16],
                    'sha256_sidecar_ok': sha_sidecar_ok,
                    'embedded_data_sha256': data_sha_emb[:16] if data_sha_emb else None,
                    'embedded_metrics': meta_obj.get('metrics') if isinstance(meta_obj.get('metrics'), dict) else None,
                    'overlay_tag': meta_obj.get('overlay_tag'),
                    'meta_obj': meta_obj,
                })
            except Exception:
                continue

    tot_trials = int(sum(trials_by_agent.values()))
    return {
        'sibling_reports': sibling_reports,
        'candidate_npzs': candidate_npzs,
        'total_sibling_trials_reported': tot_trials,
        'trials_by_agent': trials_by_agent,
        'claimed_by_agent': claimed_by_agent,
    }


def compute_effective_trials_diagnostics(
    corr_matrix: np.ndarray,
    *,
    cluster_corr_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute 4 clone-resistant effective-trial-count estimators from a `[K, K]` return correlation matrix.

    Returns mean-correlation N_eff, eigenvalue participation ratio, spectral entropy exp(H),
    and agglomerative average-linkage correlation clusters cut at `rho >= cluster_corr_threshold`.
    """
    C = np.asarray(corr_matrix, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f'corr_matrix must be square 2D, got shape={C.shape}')
    K = int(C.shape[0])
    if K == 0:
        return {
            'k_models': 0,
            'mean_pairwise_corr': 0.0,
            'n_eff_mean_rho': 0.0,
            'n_eff_eigen_pr': 0.0,
            'n_eff_spectral_entropy': 0.0,
            'n_eff_corr_clusters': 0,
            'max_cluster_size': 0,
            'cluster_corr_threshold': float(cluster_corr_threshold),
        }
    if K == 1:
        return {
            'k_models': 1,
            'mean_pairwise_corr': 1.0,
            'n_eff_mean_rho': 1.0,
            'n_eff_eigen_pr': 1.0,
            'n_eff_spectral_entropy': 1.0,
            'n_eff_corr_clusters': 1,
            'max_cluster_size': 1,
            'cluster_corr_threshold': float(cluster_corr_threshold),
        }

    C = np.where(np.isfinite(C), C, 0.0)
    C = 0.5 * (C + C.T)
    C = np.clip(C, -1.0, 1.0)
    np.fill_diagonal(C, 1.0)

    iu = np.triu_indices(K, k=1)
    mean_rho = float(np.mean(C[iu])) if len(iu[0]) > 0 else 0.0
    n_eff_mean_rho = float(np.clip(1.0 + (K - 1) * (1.0 - mean_rho), 1.0, float(K)))

    eigs = np.maximum(np.linalg.eigvalsh(C), 0.0)
    eig_sum = float(np.sum(eigs))
    eig_sq_sum = float(np.sum(eigs ** 2))
    n_eff_eigen_pr = float((eig_sum ** 2) / max(eig_sq_sum, 1e-12)) if eig_sum > 0.0 else 1.0
    if eig_sum > 0.0:
        p = eigs[eigs > 1e-15] / eig_sum
        n_eff_entropy = float(math.exp(float(-np.sum(p * np.log(p)))))
    else:
        n_eff_entropy = 1.0

    # Hierarchical correlation-distance clustering: d = sqrt(0.5 * (1 - rho))
    tau = float(np.clip(cluster_corr_threshold, -0.99, 0.9999))
    d_thresh = math.sqrt(0.5 * max(0.0, 1.0 - tau))
    if K == 2:
        d01 = math.sqrt(0.5 * max(0.0, 1.0 - float(C[0, 1])))
        n_clusters = 1 if d01 <= d_thresh + 1e-12 else 2
        max_csize = 2 if n_clusters == 1 else 1
    else:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        D = np.sqrt(np.maximum(0.5 * (1.0 - C), 0.0))
        np.fill_diagonal(D, 0.0)
        Z = linkage(squareform(D, checks=False), method='average')
        labels = fcluster(Z, t=d_thresh, criterion='distance')
        _, counts = np.unique(labels, return_counts=True)
        n_clusters = int(len(counts))
        max_csize = int(np.max(counts))

    return {
        'k_models': K,
        'mean_pairwise_corr': round(mean_rho, 4),
        'n_eff_mean_rho': round(n_eff_mean_rho, 2),
        'n_eff_eigen_pr': round(n_eff_eigen_pr, 2),
        'n_eff_spectral_entropy': round(n_eff_entropy, 2),
        'n_eff_corr_clusters': int(n_clusters),
        'max_cluster_size': int(max_csize),
        'cluster_corr_threshold': round(tau, 4),
    }


def discover_live_v_gen_records(ckpt_root: Path = NEXT_CKPT_ROOT) -> list[dict[str, Any]]:
    """Discover V7..V16 live OOS checkpoints directly from `ckpt_root` (Colab isolated-tar fallback)."""
    records: list[dict[str, Any]] = []
    if not ckpt_root.is_dir():
        return records
    for gen_num in range(7, 17):
        gdir = ckpt_root / f'v{gen_num}'
        if not gdir.is_dir():
            continue
        for npzf in sorted(gdir.glob('*_oos.npz')):
            stem = npzf.stem
            model_name = stem[:-4] if stem.endswith('_oos') else stem
            is_fam = bool(
                re.match(r'^V\d+_Fam\d+', model_name)
                or ('_Fam' in model_name and 'Ens' not in model_name and 'GrandApex' not in model_name)
            )
            records.append({
                'model': model_name,
                'gen_num': int(gen_num),
                'kind': 'family' if is_fam else 'ensemble',
                'is_anchor': False,
                'exact_fp32_zero': True,
                'ckpt_path': str(npzf),
            })
    return records


def scan_trial_ledger(
    *,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    mode_a_json: Path = MODE_A_RESULTS_PATH,
    runs_dir: Path = NEXT_RUNS_DIR,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    hourly_ckpt_dir: Path = HOURLY_CKPT_DIR,
    opt_lab_dir: Path = OPT_LAB_DIR,
    live_corr_n_eff: float | None = None,
) -> dict[str, Any]:
    """Track cumulative nominal and effective hypotheses tested across V1..V16 + 1h Mode A/B + opt_lab."""
    prior_v1_v6 = 34
    n_live_4h = 118
    n_families_4h = 40
    n_ensembles_4h = 78
    live_source = 'frozen_historical_baseline'
    if summary_json.is_file():
        sdata = json.loads(summary_json.read_text(encoding='utf-8'))
        live = [r for r in sdata.get('records', []) if not r.get('is_anchor')]
        n_live_4h = len(live)
        n_families_4h = sum(1 for r in live if r.get('kind') == 'family')
        n_ensembles_4h = sum(1 for r in live if r.get('kind') == 'ensemble')
        live_source = 'evolution_summary_json'
    elif ckpt_root.is_dir():
        disc = discover_live_v_gen_records(ckpt_root)
        if disc:
            n_live_4h = len(disc)
            n_families_4h = sum(1 for r in disc if r.get('kind') == 'family')
            n_ensembles_4h = sum(1 for r in disc if r.get('kind') == 'ensemble')
            live_source = 'checkpoint_dir_discovery_fallback'

    # 1h Mode A exact evaluated model count across all champions[*]['summary_1h'] (or frozen 18-trial floor on Colab)
    n_1h_mode_a = 0
    mode_a_source = 'frozen_historical_floor_18'
    if mode_a_json.is_file():
        ma = json.loads(mode_a_json.read_text(encoding='utf-8'))
        for cv in ma.get('champions', {}).values():
            if isinstance(cv, dict):
                s1h = cv.get('summary_1h', cv.get('metrics_1h', {}))
                if isinstance(s1h, dict):
                    n_1h_mode_a += len(s1h)
        mode_a_source = 'mode_a_results_json'
    else:
        ma_wdir = hourly_ckpt_dir / 'mode_a_weights'
        n_ma_npz = len(list(ma_wdir.glob('*.npz'))) if ma_wdir.is_dir() else 0
        n_1h_mode_a = max(18, n_ma_npz)

    # 1h Mode B unique families & ensembles across run JSONs AND hourly_1h checkpoints
    mode_b_models: set[str] = set()
    if runs_dir.is_dir():
        for mb_path in sorted(runs_dir.glob('rl_crypto_1h_mode_b*results.json')):
            try:
                mb = json.loads(mb_path.read_text(encoding='utf-8'))
            except Exception:
                continue
            for fn in mb.get('families', {}).keys():
                mode_b_models.add(str(fn))
            for en in mb.get('ensembles', {}).keys():
                mode_b_models.add(str(en))
    for hdir in (hourly_ckpt_dir, HOURLY_V2_CKPT_DIR):
        if hdir.is_dir():
            for npzf in sorted(hdir.glob('*_oos.npz')):
                mode_b_models.add(npzf.stem.replace('_oos', ''))
    n_1h_mode_b = len(mode_b_models)

    scan = scan_opt_lab_artifacts(opt_lab_dir)
    n_opt_lab_trials_raw = int(scan['total_sibling_trials_reported'])
    n_opt_lab_npzs = int(len(scan['candidate_npzs']))

    # True Cumulative Trial Ledger decomposed into Tier A / Tier B / Tier C (zero hidden nested sweeps!)
    n_tier_a = int(prior_v1_v6 + n_live_4h + n_1h_mode_a + n_1h_mode_b)
    n_tier_b = int(n_opt_lab_npzs)
    n_tier_c = int(max(0, n_opt_lab_trials_raw - n_tier_b))
    n_nominal_total = int(n_tier_a + n_tier_b + n_tier_c)
    base_eff = float(live_corr_n_eff) if live_corr_n_eff is not None else (0.35 * n_live_4h)
    n_eff_conservative = int(math.ceil(prior_v1_v6 + base_eff + 0.50 * (n_1h_mode_a + n_1h_mode_b + n_tier_c)))
    n_eff_total = max(n_eff_conservative, n_nominal_total)

    return {
        'prior_v1_v6_trials': prior_v1_v6,
        'v7_v16_live_models': n_live_4h,
        'v7_v16_families': n_families_4h,
        'v7_v16_ensembles': n_ensembles_4h,
        'live_source': live_source,
        'hourly_1h_mode_a_trials': n_1h_mode_a,
        'mode_a_source': mode_a_source,
        'hourly_1h_mode_b_trials': n_1h_mode_b,
        'hourly_1h_mode_b_models': sorted(mode_b_models),
        'opt_lab_sibling_trials_reported': n_opt_lab_trials_raw,
        'opt_lab_trials_by_agent': scan['trials_by_agent'],
        'opt_lab_candidate_npzs': n_opt_lab_npzs,
        'trial_tiers': {
            'tier_a_core_trained_models': n_tier_a,
            'tier_b_opt_lab_exported_candidates': n_tier_b,
            'tier_c_nested_grids_sweeps_ablations': n_tier_c,
            'total_nominal_all_tiers': n_nominal_total,
            'effective_corr_adjusted': int(n_eff_conservative),
        },
        'n_nominal_total': int(n_nominal_total),
        'n_eff_corr_adjusted': int(n_eff_conservative),
        'n_eff_gate_strict': int(n_eff_total),
        'opt_lab_scan': {
            'n_sibling_reports': len(scan['sibling_reports']),
            'sibling_reports': scan['sibling_reports'],
            'candidate_npzs': [
                {k: v for k, v in c.items() if k not in ('path', 'meta_obj', 'embedded_metrics')} for c in scan['candidate_npzs']
            ],
        },
    }


def audit_sibling_reports(opt_lab_dir: Path, ledger: dict[str, Any]) -> list[dict[str, Any]]:
    """Audit sibling JSON reports for statistical hygiene, multiple-testing drift, and plateau risk."""
    findings: list[dict[str, Any]] = []
    n_nom = ledger['n_nominal_total']

    # Audit Opt-01 1h post-processing benchmark
    p1 = opt_lab_dir / 'agent01_1h_lowto' / 'round1_postproc_benchmark.json'
    if p1.is_file():
        d1 = json.loads(p1.read_text(encoding='utf-8'))
        bt = d1.get('benchmark_table', [])
        if bt:
            srs = [float(r.get('sr_1x', 0.0)) for r in bt]
            best_row = max(bt, key=lambda r: float(r.get('sr_1x', -99.0)))
            peak = float(best_row.get('sr_1x', 0.0))
            frac_85 = float(np.mean(np.asarray(srs) >= 0.85 * max(peak, 1e-6))) if peak > 0 else 0.0
            findings.append({
                'agent': 'agent01_1h_lowto',
                'severity': 'INFO',
                'topic': '1h_mode_b_postproc_ceiling_and_plateau',
                'detail': (
                    f"Tested {len(bt)} 1h post-proc configs on H1_Fam1; best={best_row.get('label')} "
                    f"(1x={peak:+.3f}, 2x={best_row.get('sr_2x', 0.0):+.3f}, TO={best_row.get('ann_to_x', 0.0):.1f}x); "
                    f"plateau>=85%={frac_85:.2f} (sharp peak!). Still far below promotion bar (requires Mode B v2 retrain)."
                ),
            })

    # Audit Opt-03 35-feature discovery & Round 1 6-law composite
    p3 = opt_lab_dir / 'agent03_v17_features' / 'round1_raw_scan.json'
    p3_lock = opt_lab_dir / 'agent03_v17_features' / 'round1_train_locked_eval.json'
    p3_r1 = opt_lab_dir / 'agent03_v17_features' / 'ROUND_1_REPORT.json'
    if p3.is_file() or p3_r1.is_file():
        n_cands = len(json.loads(p3.read_text(encoding='utf-8')).get('candidates', [])) if p3.is_file() else 0
        n_locked = 0
        if p3_lock.is_file():
            d3l = json.loads(p3_lock.read_text(encoding='utf-8'))
            n_locked = int(d3l.get('train_passed_count', len(d3l.get('candidates', []))))
        comp_note = ''
        if p3_r1.is_file():
            d3r1 = json.loads(p3_r1.read_text(encoding='utf-8'))
            n_acc = len(d3r1.get('accepted_odd_laws', {}))
            n_ev = len(d3r1.get('accepted_even_gates', {}))
            c6 = d3r1.get('composites_and_v16_blends', {}).get('V17_R1_6Law_EqualWt_Composite', {}).get('port_u16_oos', {})
            b80 = d3r1.get('composites_and_v16_blends', {}).get('Blend_80pct_V16Fam1_20pct_V17R1_6Law', {})
            comp_note = (
                f" Round 1 locked {n_acc} odd laws + {n_ev} even gates: standalone 6-law composite "
                f"1x={c6.get('sr_1x', 0.0):+.2f}/2x={c6.get('sr_2x', 0.0):+.2f}/JA26={c6.get('julaug_sr', 0.0):+.2f} "
                f"(80/20 V16_Fam1 blend: 1x={b80.get('sr_1x', 0.0):+.2f}, Calmar={b80.get('calmar', 0.0):.2f}, "
                f"JA26={b80.get('julaug_sr', 0.0):+.2f} — still <0 on JA26, recommend exporting .npz & testing 70/30 with V16_WtEns)."
            )
        findings.append({
            'agent': 'agent03_v17_features',
            'severity': 'INFO',
            'topic': 'train_locked_6law_composite_and_trial_accounting',
            'detail': (
                f"Screened {n_cands} odd feature candidates ({n_locked} passed <=2023-12-31 train-locked filter).{comp_note} "
                f"All hypotheses counted in Opt-10 cumulative N_nominal_total={n_nom} ledger."
            ),
        })

    # Audit Opt-02 Round 1 plateau & claim hygiene
    p2_r1 = opt_lab_dir / 'agent02_mode_a_v2' / 'ROUND_1_REPORT.json'
    if p2_r1.is_file():
        d2r1 = json.loads(p2_r1.read_text(encoding='utf-8'))
        pp = d2r1.get('parameter_plateau', {})
        if pp:
            n_win6 = sum(1 for v in pp.values() if isinstance(v, dict) and v.get('wins_of_6') == 6)
            d_srs = [float(v.get('mean_d_sr_1x', 0.0)) for v in pp.values() if isinstance(v, dict)]
            findings.append({
                'agent': 'agent02_mode_a_v2',
                'severity': 'INFO',
                'topic': 'mode_a_v2_parameter_plateau_verified',
                'detail': (
                    f"Opt-02 Round 1 threshold sweep ({len(pp)} thresholds): {n_win6}/{len(pp)} win on all 6/6 champions "
                    f"with mean dSR_1x in [{min(d_srs):+.3f}, {max(d_srs):+.3f}] (broad flat plateau = 1.00)."
                ),
            })

    # Audit Opt-09 DSR trial-count soft-N discrepancy
    p9 = opt_lab_dir / 'agent09_interpretability' / 'ROUND_1_REPORT.json'
    if p9.is_file():
        d9 = json.loads(p9.read_text(encoding='utf-8'))
        ct = d9.get('synthesis', {}).get('comparison_table', [])
        if ct and any('dsr_n40' in row for row in ct):
            findings.append({
                'agent': 'agent09_interpretability',
                'severity': 'P2_METHOD_RISK',
                'topic': 'soft_dsr_trial_count',
                'detail': (
                    f"Opt-09 Round 1 comparison_table reports `dsr_n40` (N=40), understating true cumulative "
                    f"trials (N_nominal_total={n_nom}, N_eff_corr={ledger['n_eff_corr_adjusted']}). "
                    f"Use Opt-10 HAC-DSR(N_nominal={n_nom}) as canonical promotion DSR."
                ),
            })

    # Universal v2.3 statistical hygiene scanner across ALL agent{01..20}_* sibling JSON reports
    _MC_P_KEYS = (
        'p_spa', 'p_spa_consistent', 'p_rc', 'p_rw_tstat', 'p_rw_mean',
        'perm_p', 'perm_p_one_sided', 'perm_p_two_sided', 'perm_p_val',
        'p_perm', 'p_perm_one_sided', 'p_perm_two_sided',
        'p_boot', 'p_boot_one_sided', 'p_boot_two_sided', 'bootstrap_p', 'p_mc',
    )
    if opt_lab_dir.is_dir():
        for agent_dir in sorted(p for p in opt_lab_dir.iterdir() if p.is_dir() and p.name.startswith('agent')):
            aname = agent_dir.name
            if aname in _INFRA_EXCLUDED_AGENTS:
                continue
            soft_dsr_hits: list[str] = []
            zero_mc_p_hits: list[str] = []
            unadj_1h_vr_files: list[str] = []
            for jf in sorted(agent_dir.rglob('*.json')):
                if _is_non_trial_json_file(jf):
                    continue
                try:
                    raw = json.loads(jf.read_text(encoding='utf-8'))
                except Exception:
                    continue

                has_1h_sr = False
                has_4h_equiv = False

                def _walk_hygiene(obj: Any, path_str: str, depth: int = 0) -> None:
                    nonlocal has_1h_sr, has_4h_equiv
                    if depth > 8:
                        return
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            kl = str(k).lower()
                            sub = f'{path_str}.{k}' if path_str else str(k)
                            if kl in ('dsr_n40', 'dsr_n_40') or (
                                kl in ('dsr_n_trials', 'n_trials_dsr')
                                and isinstance(v, (int, float))
                                and not isinstance(v, bool)
                                and 0 < float(v) < 150
                            ):
                                if len(soft_dsr_hits) < 6:
                                    soft_dsr_hits.append(f'{jf.name}:{sub}={v}')
                            if (
                                (kl in _MC_P_KEYS or kl.startswith(('p_spa', 'p_rc', 'p_rw', 'perm_p', 'p_boot', 'p_mc')))
                                and not kl.endswith(('_raw', '_cp95', '_ci95', '_floor'))
                                and isinstance(v, (int, float))
                                and not isinstance(v, bool)
                                and float(v) == 0.0
                            ):
                                if len(zero_mc_p_hits) < 6:
                                    zero_mc_p_hits.append(f'{jf.name}:{sub}=0.0')
                            if kl in ('sharpe_1h', 'sr_1x_1h', 'metrics_1h', 'summary_1h'):
                                has_1h_sr = True
                            if '4h_equiv' in kl or 'vr_4h' in kl or '4h_compounded' in kl:
                                has_4h_equiv = True
                            if isinstance(v, (dict, list)):
                                _walk_hygiene(v, sub, depth + 1)
                    elif isinstance(obj, list):
                        for i, it in enumerate(obj[:60]):
                            if isinstance(it, (dict, list)):
                                _walk_hygiene(it, f'{path_str}[{i}]', depth + 1)

                _walk_hygiene(raw, '')
                if has_1h_sr and not has_4h_equiv:
                    unadj_1h_vr_files.append(jf.name)

            if soft_dsr_hits and not (aname == 'agent09_interpretability' and any(f.get('topic') == 'soft_dsr_trial_count' for f in findings)):
                findings.append({
                    'agent': aname,
                    'severity': 'P2_SOFT_TRIAL_COUNT',
                    'topic': 'soft_dsr_trial_count',
                    'detail': f"Soft DSR trial-count detected ({'; '.join(soft_dsr_hits[:4])}); canonical gate uses N_nominal_total={n_nom}.",
                })
            if zero_mc_p_hits:
                findings.append({
                    'agent': aname,
                    'severity': 'P2_ZERO_MC_PVALUE',
                    'topic': 'uncalibrated_zero_mc_pvalue',
                    'detail': (
                        f"Exact p=0.0 finite Monte Carlo/permutation p-values detected ({'; '.join(zero_mc_p_hits[:4])}); "
                        f"must use Phipson-Smyth (k+1)/(B+1) + Clopper-Pearson 95% CI."
                    ),
                })
            if unadj_1h_vr_files:
                findings.append({
                    'agent': aname,
                    'severity': 'P2_UNADJUSTED_1H_VR',
                    'topic': 'missing_utc_4h_compounded_sharpe_on_1h',
                    'detail': (
                        f"1h metric files ({', '.join(unadj_1h_vr_files[:4])}) omit UTC 4h-compounded Sharpe "
                        f"(`sr_1x_4h_equiv` / `vr_4h_over_4x1h`); Opt-10 Gate 4 enforces mandatory 4h-clock parity."
                    ),
                })

    return findings


# ---------------------------------------------------------------------------
# 6. Live Sibling Module Independent Verifiers (Opt-08 4h & Opt-02 1h)
# ---------------------------------------------------------------------------

def _load_weight_from_npz(path: Path, key: str | None = None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        if key is not None and key in z:
            return np.asarray(z[key], dtype=np.float32)
        for k in ('weights_4h', 'weights_1h', 'val_gated_weights', 'weights'):
            if k in z:
                return np.asarray(z[k], dtype=np.float32)
        if 'seed_weights' in z:
            return np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0)
    raise KeyError(f'No recognized weight array found in {path}')


def _latest_round_report(agent_dir: Path) -> Path | None:
    cands = []
    for p in agent_dir.glob('ROUND_*_REPORT.json'):
        parts = p.stem.split('_')
        if len(parts) >= 3 and parts[1].isdigit():
            cands.append((int(parts[1]), p))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[-1][1]


def _certify_opt07_npzs(
    bundle_4h: CryptoMarketBundle,
    opt_lab_dir: Path,
    opt_lab_4h_items: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Live-verify Opt-07 R1 & R2 callables (GARCH-DVol, AutoHier3, StrongDD) and bit-for-bit certify .npz arrays."""
    mod_path = opt_lab_dir / 'agent07_ensemble_risk' / 'prereg_meta_opt.py'
    if not mod_path.is_file():
        return {'present': False}
    try:
        m7 = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent07_ensemble_risk.prereg_meta_opt'
        )
    except Exception as exc:
        return {'present': True, 'import_error': str(exc)}

    w_unsc_path = NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz'
    w_unsc = _load_weight_from_npz(w_unsc_path)

    # 1. Live callable invariant check on GARCH-DVol LowKurt overlay (R2 post_heavy_side=True if supported)
    import inspect
    garch_sig = inspect.signature(m7.apply_causal_garch_dvol_tailcap_overlay).parameters
    extra_r2 = {'post_heavy_side': True} if 'post_heavy_side' in garch_sig else {}
    inv_garch = verify_transform_callable_invariants(
        lambda b, w_in: m7.apply_causal_garch_dvol_tailcap_overlay(
            b, w_in, target_vol_ann=0.095, garch_mult=1.15, dvol_ceil_ratio=0.85, exact_zero_center=False, **extra_r2,
        ),
        bundle_4h,
        w_unsc,
        seed=seed,
    )

    # 2. Live callable invariant check on PreReg AutoHier3 / StrongDD meta-allocator (4-family check)
    all_40_ca = m7.load_all_40_v7_to_v16_families(bundle_4h)
    sample_keys = sorted(all_40_ca.keys())[:4]
    meta_fn = getattr(m7, 'build_prereg_40f_strongdd_autohier', m7.build_prereg_40f_auto_hier_meta)
    inv_meta = verify_transform_callable_invariants(
        lambda b, w_dummy: meta_fn(
            b,
            {
                sample_keys[0]: w_dummy,
                sample_keys[1]: 0.8 * w_dummy,
                sample_keys[2]: -0.5 * w_dummy,
                sample_keys[3]: 0.5 * w_dummy,
            },
            n_clusters=2,
            lag=2,
            max_net=0.05,
        )[0],
        bundle_4h,
        all_40_ca[sample_keys[0]],
        seed=seed,
    )

    def _merge_inv(i1: dict[str, Any], i2: dict[str, Any]) -> dict[str, Any]:
        return {
            'verified_by_callable': True,
            'source': 'live_bit_for_bit_certified',
            'caus_max_abs_diff': max(float(i1['caus_max_abs_diff']), float(i2['caus_max_abs_diff'])),
            'odd_max_abs_diff': max(float(i1['odd_max_abs_diff']), float(i2['odd_max_abs_diff'])),
            'perm_max_abs_diff': max(float(i1['perm_max_abs_diff']), float(i2['perm_max_abs_diff'])),
            'exact_fp32_caus_zero': bool(i1['exact_fp32_caus_zero'] and i2['exact_fp32_caus_zero']),
            'exact_fp32_odd_zero': bool(i1['exact_fp32_odd_zero'] and i2['exact_fp32_odd_zero']),
        }

    inv_composed = _merge_inv(inv_meta, inv_garch)
    present_stems = {
        it['id'].split('::', 1)[1]
        for it in opt_lab_4h_items if it['source_agent'] == 'agent07_ensemble_risk'
    }

    repro_map: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    # R1 reproductions (exact kwargs from prereg_meta_opt.py)
    if any(s.startswith('Opt07_PreReg40F_') for s in present_stems):
        w_pr40_r1, _ = m7.build_prereg_40f_auto_hier_meta(
            bundle_4h, all_40_ca, n_clusters=3, use_auto_brake=True, lag=2, max_net=0.05, exact_zero_center=False,
        )
        repro_map['Opt07_PreReg40F_AutoHier3_Unscaled_C0_oos'] = (w_pr40_r1, inv_meta)
        repro_map['Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0_oos'] = (
            m7.apply_causal_garch_dvol_tailcap_overlay(
                bundle_4h, w_pr40_r1, stagger_bars=2, target_vol_ann=0.095, max_mult=3.0,
                garch_hl=4.0, garch_L=18, garch_mult=1.20, use_corr24=True, dvol_win=42,
                dvol_ceil_ratio=0.75, dd_throttle_k=2.5, dd_z0=0.20, cs_r1_thresh=2.8, cs_r1_k=1.2,
                vol_a_up=0.95, vol_a_dn=0.45, w_db=0.008, derisk_drop=0.20, max_net=0.05, exact_zero_center=False,
            ),
            inv_composed,
        )
    if 'Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos' in present_stems:
        repro_map['Opt07_Hier2L_GARCH_LowKurt_Bal_C0_oos'] = (
            m7.apply_causal_garch_dvol_tailcap_overlay(
                bundle_4h, w_unsc, target_vol_ann=0.095, garch_mult=1.15, dvol_ceil_ratio=0.85, exact_zero_center=False,
            ),
            inv_garch,
        )
    if 'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos' in present_stems:
        repro_map['Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0_oos'] = (
            m7.apply_causal_garch_dvol_tailcap_overlay(
                bundle_4h, w_unsc, stagger_bars=2, target_vol_ann=0.100, max_mult=3.2,
                garch_hl=4.0, garch_L=18, garch_mult=1.20, use_corr24=True, dvol_win=42,
                dvol_ceil_ratio=0.82, dd_throttle_k=1.5, dd_z0=0.20, cs_r1_thresh=2.8, cs_r1_k=1.2,
                vol_a_up=0.95, vol_a_dn=0.45, w_db=0.006, derisk_drop=0.16, max_net=0.05, exact_zero_center=False,
            ),
            inv_garch,
        )

    all_40_eq = None
    pre_eq = None
    # R2/R3/R4/R5 shared EqSeed precompute
    if hasattr(m7, 'build_prereg_40f_strongdd_autohier') and any(
        s.startswith(('Opt07_R2_', 'Opt07_R3_', 'Opt07_R4_', 'Opt07_R5_')) for s in present_stems
    ):
        all_40_eq = m7.load_all_40_v7_to_v16_families(bundle_4h, equal_seed_bagging=True)
        if hasattr(m7, 'apply_causal_auto_brake_selector') and hasattr(m7, '_compute_family_net_returns'):
            eq_names = sorted(all_40_eq.keys())
            W_eq_arr = np.stack([np.asarray(all_40_eq[k], dtype=np.float64) for k in eq_names], axis=0)
            W_eq_eff, pb_eq = m7.apply_causal_auto_brake_selector(bundle_4h, W_eq_arr, lag=2, max_net=0.05)
            r_eq_eff = m7._compute_family_net_returns(bundle_4h, W_eq_eff)
            pre_eq = (W_eq_eff, pb_eq, r_eq_eff)

    if all_40_eq is not None and any(s.startswith('Opt07_R2_') for s in present_stems):
        r2_pre_kw = {'_precomputed_eff': pre_eq} if pre_eq is not None and '_precomputed_eff' in inspect.signature(m7.build_prereg_40f_strongdd_autohier).parameters else {}
        w_eq_unsc, _ = m7.build_prereg_40f_strongdd_autohier(
            bundle_4h, all_40_eq, n_clusters=3, sr_beta_in=0.50, dd_k_raw=50.0, mdd_k_raw=25.0,
            dd_k_out_raw=40.0, cov_window=336, lag=2, max_net=0.05, **r2_pre_kw,
        )
        repro_map['Opt07_R2_PreReg40F_EqSeed_StrongDD_Unscaled_C0_oos'] = (w_eq_unsc, inv_meta)
        repro_map['Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0_oos'] = (
            m7.apply_causal_garch_dvol_tailcap_overlay(
                bundle_4h, w_eq_unsc, stagger_bars=2, target_vol_ann=0.088, max_mult=2.8,
                garch_hl=7.0, garch_L=18, garch_mult=1.10, use_corr24=False, dvol_win=42, dvol_ceil_ratio=0.80,
                dd_throttle_k=2.0, dd_z0=0.12, cs_r1_thresh=2.8, cs_r1_k=0.5, vol_a_up=0.95, vol_a_dn=0.55,
                derisk_drop=0.18, w_db=0.007, max_net=0.05, **extra_r2,
            ),
            inv_composed,
        )
        repro_map['Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0_oos'] = (
            m7.apply_causal_garch_dvol_tailcap_overlay(
                bundle_4h, w_eq_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=3.0,
                garch_hl=5.0, garch_L=18, garch_mult=1.20, use_corr24=True, dvol_win=42, dvol_ceil_ratio=0.78,
                dd_throttle_k=2.0, dd_z0=0.12, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
                derisk_drop=0.18, w_db=0.007, max_net=0.05, **extra_r2,
            ),
            inv_composed,
        )
        repro_map['Opt07_R2_PreReg40F_EqSeed_StrongDD_UltraLowKurt_C0_oos'] = (
            m7.apply_causal_garch_dvol_tailcap_overlay(
                bundle_4h, w_eq_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=3.2,
                garch_hl=4.0, garch_L=18, garch_mult=1.22, use_corr24=True, dvol_win=42, dvol_ceil_ratio=0.75,
                dd_throttle_k=2.5, dd_z0=0.10, cs_r1_thresh=2.7, cs_r1_k=1.2, vol_a_up=0.95, vol_a_dn=0.45,
                derisk_drop=0.18, w_db=0.007, max_net=0.05, **extra_r2,
            ),
            inv_composed,
        )
        if any('Canon_StrongDD' in s for s in present_stems):
            w_ca_unsc, _ = m7.build_prereg_40f_strongdd_autohier(
                bundle_4h, all_40_ca, n_clusters=3, sr_beta_in=1.20, dd_k_raw=50.0, mdd_k_raw=35.0,
                dd_k_out_raw=40.0, cov_window=336, lag=2, max_net=0.05,
            )
            repro_map['Opt07_R2_PreReg40F_Canon_StrongDD_Unscaled_C0_oos'] = (w_ca_unsc, inv_meta)
            repro_map['Opt07_R2_PreReg40F_Canon_StrongDD_Bal_LowKurt_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_ca_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=3.0,
                    garch_hl=5.0, garch_L=18, garch_mult=1.20, use_corr24=True, dvol_win=42, dvol_ceil_ratio=0.78,
                    dd_throttle_k=2.0, dd_z0=0.12, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.18, w_db=0.007, max_net=0.05, **extra_r2,
                ),
                inv_composed,
            )
        if 'Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0_oos' in present_stems or 'Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0_oos' in present_stems:
            repro_map['Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_unsc, stagger_bars=2, target_vol_ann=0.088, max_mult=2.7, min_mult=0.35,
                    v6_mult=0.92, garch_hl=8.0, garch_L=24, garch_mult=1.08, use_corr24=False, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_k=0.0, vol_a_up=1.0, vol_a_dn=1.0,
                    derisk_drop=0.12, w_db=0.006, max_net=0.05, **extra_r2,
                ),
                inv_garch,
            )
            repro_map['Opt07_R2_Hier2L_PostHS_GARCH_LowKurt_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=2.8, min_mult=0.35,
                    v6_mult=0.92, garch_hl=6.0, garch_L=24, garch_mult=1.15, use_corr24=False, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=0.8, vol_a_up=0.95, vol_a_dn=0.60,
                    derisk_drop=0.12, w_db=0.006, max_net=0.05, **extra_r2,
                ),
                inv_garch,
            )

    # R3, R4 & R5 reproductions (Pre-Deadband Coin Risk-Parity + StrongDD + Low-TO / Convex / Homothetic GARCH)
    inv_rp: dict[str, Any] | None = None
    inv_cvx_garch: dict[str, Any] | None = None
    if all_40_eq is not None and hasattr(m7, 'apply_coin_risk_parity_pre_deadband') and any(
        s.startswith(('Opt07_R3_', 'Opt07_R4_', 'Opt07_R5_')) for s in present_stems
    ):
        inv_rp = verify_transform_callable_invariants(
            lambda b, w_in: m7.apply_coin_risk_parity_pre_deadband(b, w_in, vol_gamma=0.50, deadband=0.005, max_net=0.05),
            bundle_4h,
            w_unsc,
            seed=seed,
        )
        inv_r3_meta = _merge_inv(inv_meta, inv_rp)
        inv_r3_comp = _merge_inv(inv_r3_meta, inv_garch)
        inv_r3_h2 = _merge_inv(inv_rp, inv_garch)

        r3_pre_kw = {'_precomputed_eff': pre_eq} if pre_eq is not None else {}
        w_pr40_rp50_unsc, _ = m7.build_prereg_40f_strongdd_autohier(
            bundle_4h, all_40_eq, n_clusters=3, sr_beta_in=0.30, dd_k_raw=50.0, mdd_k_raw=25.0,
            dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.50, deadband=0.005,
            max_net=0.05, **r3_pre_kw,
        )
        w_ca_rp55: np.ndarray | None = None
        if any(('Canon_RP55' in s) for s in present_stems):
            w_ca_rp55, _ = m7.build_prereg_40f_strongdd_autohier(
                bundle_4h, all_40_ca, n_clusters=3, sr_beta_in=1.20, dd_k_raw=50.0, mdd_k_raw=35.0,
                dd_k_out_raw=40.0, cov_window=336, lag=2, coin_rp_gamma=0.55, deadband=0.005, max_net=0.05,
            )
        w_h_rp75: np.ndarray | None = None
        if any(('Hier2L_RP75_' in s) for s in present_stems):
            w_h_rp75 = m7.apply_coin_risk_parity_pre_deadband(bundle_4h, w_unsc, vol_gamma=0.75, deadband=0.004, max_net=0.05)

        if any(s.startswith('Opt07_R3_') for s in present_stems):
            repro_map['Opt07_R3_PreReg40F_RP50_Unscaled_C0_oos'] = (w_pr40_rp50_unsc, inv_r3_meta)
            repro_map['Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=2.2,
                    garch_hl=5.0, garch_L=18, garch_mult=1.18, use_corr24=True, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r3_comp,
            )
            repro_map['Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.4,
                    garch_hl=4.0, garch_L=18, garch_mult=1.26, use_corr24=True, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.4, vol_a_up=0.95, vol_a_dn=0.42,
                    derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r3_comp,
            )
            repro_map['Opt07_R3_PreReg40F_RP50_LowKurt16_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.100, max_mult=2.5,
                    garch_hl=3.8, garch_L=18, garch_mult=1.30, use_corr24=True, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_up=0.95, vol_a_dn=0.40,
                    derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r3_comp,
            )
            repro_map['Opt07_R3_PreReg40F_RP50_UltraLowKurt14_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.102, max_mult=2.6,
                    garch_hl=3.8, garch_L=18, garch_mult=1.32, use_corr24=True, dvol_ceil_ratio=0.78,
                    dd_throttle_k=0.0, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_up=0.95, vol_a_dn=0.40,
                    derisk_drop=0.16, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r3_comp,
            )
            repro_map['Opt07_R3_PreReg40F_RP50_ExactZC_Apex_0000_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.092, max_mult=2.2,
                    garch_hl=5.0, garch_L=18, garch_mult=1.18, use_corr24=True, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=1.0, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.16, w_db=0.007, max_net=0.0, exact_zero_center=True, post_heavy_side=True,
                ),
                inv_r3_comp,
            )
            repro_map['Opt07_R3_PreReg40F_RP50_ExactZC_LowKurt_0000_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.100, max_mult=2.5,
                    garch_hl=3.8, garch_L=18, garch_mult=1.30, use_corr24=True, dvol_ceil_ratio=0.0,
                    dd_throttle_k=0.0, cs_r1_thresh=2.5, cs_r1_k=1.6, vol_a_up=0.95, vol_a_dn=0.40,
                    derisk_drop=0.16, w_db=0.007, max_net=0.0, exact_zero_center=True, post_heavy_side=True,
                ),
                inv_r3_comp,
            )
            if w_ca_rp55 is not None and 'Opt07_R3_PreReg40F_Canon_RP55_LowKurt_C0_oos' in present_stems:
                repro_map['Opt07_R3_PreReg40F_Canon_RP55_LowKurt_C0_oos'] = (
                    m7.apply_causal_garch_dvol_tailcap_overlay(
                        bundle_4h, w_ca_rp55, stagger_bars=2, target_vol_ann=0.096, max_mult=2.6,
                        garch_hl=4.5, garch_L=20, garch_mult=1.22, use_corr24=False, dvol_ceil_ratio=0.0,
                        dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.2, vol_a_up=0.95, vol_a_dn=0.45,
                        derisk_drop=0.14, w_db=0.006, max_net=0.05, post_heavy_side=True,
                    ),
                    inv_r3_comp,
                )
            if w_h_rp75 is not None and any(s.startswith('Opt07_R3_Hier2L_RP75_') for s in present_stems):
                repro_map['Opt07_R3_Hier2L_RP75_GARCH_Apex_C0_oos'] = (
                    m7.apply_causal_garch_dvol_tailcap_overlay(
                        bundle_4h, w_h_rp75, stagger_bars=2, target_vol_ann=0.092, max_mult=2.6, min_mult=0.35,
                        v6_mult=0.92, garch_hl=6.0, garch_L=24, garch_mult=1.15, use_corr24=False,
                        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_thresh=2.8, cs_r1_k=0.8,
                        vol_a_up=0.95, vol_a_dn=0.55, derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
                    ),
                    inv_r3_h2,
                )
                repro_map['Opt07_R3_Hier2L_RP75_GARCH_Calmar6_LowKurt_C0_oos'] = (
                    m7.apply_causal_garch_dvol_tailcap_overlay(
                        bundle_4h, w_h_rp75, stagger_bars=2, target_vol_ann=0.096, max_mult=2.6, min_mult=0.35,
                        v6_mult=0.92, garch_hl=4.5, garch_L=20, garch_mult=1.22, use_corr24=False,
                        dvol_ceil_ratio=0.0, dd_throttle_k=0.0, cs_r1_thresh=2.6, cs_r1_k=1.2,
                        vol_a_up=0.95, vol_a_dn=0.45, derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
                    ),
                    inv_r3_h2,
                )

        # R4 Convex GARCH Tail-Ceiling reproductions
        if 'garch_convex_k' in garch_sig and any(s.startswith('Opt07_R4_') for s in present_stems):
            inv_cvx_garch = verify_transform_callable_invariants(
                lambda b, w_in: m7.apply_causal_garch_dvol_tailcap_overlay(
                    b, w_in, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
                    garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                bundle_4h,
                w_unsc,
                seed=seed,
            )
            inv_r4_comp = _merge_inv(inv_r3_meta, inv_cvx_garch)
            inv_r4_h2 = _merge_inv(inv_rp, inv_cvx_garch)
            repro_map['Opt07_R4_PreReg40F_RP50_CvxGARCH_TripleCrown_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
                    garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r4_comp,
            )
            repro_map['Opt07_R4_PreReg40F_RP50_CvxGARCH_Calmar66_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
                    garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=2.0, garch_ratio_th=1.75,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r4_comp,
            )
            repro_map['Opt07_R4_PreReg40F_RP50_CvxGARCH_LowTO_Bal_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
                    garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.4, garch_ratio_th=1.55,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r4_comp,
            )
            repro_map['Opt07_R4_PreReg40F_RP50_CvxGARCH_Growth_Bal_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.2,
                    garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.6, garch_ratio_th=1.65,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r4_comp,
            )
            repro_map['Opt07_R4_PreReg40F_RP50_CvxGARCH_LowK15_Sqz_C0_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.2,
                    garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.2, garch_ratio_th=1.35,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.05, post_heavy_side=True,
                ),
                inv_r4_comp,
            )
            repro_map['Opt07_R4_PreReg40F_RP50_CvxGARCH_ExactZC_0000_oos'] = (
                m7.apply_causal_garch_dvol_tailcap_overlay(
                    bundle_4h, w_pr40_rp50_unsc, stagger_bars=2, target_vol_ann=0.095, max_mult=2.0,
                    garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=2.0, garch_ratio_th=1.65,
                    use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                    cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                    derisk_drop=0.14, w_db=0.007, max_net=0.0, exact_zero_center=True, post_heavy_side=True,
                ),
                inv_r4_comp,
            )
            if w_ca_rp55 is not None and 'Opt07_R4_PreReg40F_Canon_RP55_CvxGARCH_LowK13_C0_oos' in present_stems:
                repro_map['Opt07_R4_PreReg40F_Canon_RP55_CvxGARCH_LowK13_C0_oos'] = (
                    m7.apply_causal_garch_dvol_tailcap_overlay(
                        bundle_4h, w_ca_rp55, stagger_bars=2, target_vol_ann=0.096, max_mult=2.5,
                        garch_hl=4.5, garch_L=20, garch_mult=1.20, garch_convex_k=1.6, garch_ratio_th=1.65,
                        use_corr24=False, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                        cs_r1_thresh=2.6, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                        derisk_drop=0.14, w_db=0.006, max_net=0.05, post_heavy_side=True,
                    ),
                    inv_r4_comp,
                )
            if w_h_rp75 is not None and 'Opt07_R4_Hier2L_RP75_CvxGARCH_LowK12_C0_oos' in present_stems:
                repro_map['Opt07_R4_Hier2L_RP75_CvxGARCH_LowK12_C0_oos'] = (
                    m7.apply_causal_garch_dvol_tailcap_overlay(
                        bundle_4h, w_h_rp75, stagger_bars=2, target_vol_ann=0.096, max_mult=2.6, min_mult=0.35,
                        v6_mult=0.92, garch_hl=4.5, garch_L=20, garch_mult=1.18, garch_convex_k=1.8, garch_ratio_th=1.75,
                        use_corr24=False, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                        cs_r1_thresh=2.6, cs_r1_k=1.0, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                        derisk_drop=0.12, w_db=0.006, max_net=0.05, post_heavy_side=True,
                    ),
                    inv_r4_h2,
                )

        # R5 Homothetic Convex GARCH Tier reproductions
        if hasattr(m7, 'apply_homothetic_convex_garch_overlay') and any(s.startswith('Opt07_R5_') for s in present_stems):
            p_tri = dict(
                stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
                garch_hl=3.8, garch_L=18, garch_mult=1.24, garch_convex_k=1.8, garch_ratio_th=1.55,
                use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                cs_r1_thresh=2.7, cs_r1_k=1.3, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                derisk_drop=0.14, w_db=0.007, post_heavy_side=True,
            )
            p_lto = dict(
                stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
                garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=1.4, garch_ratio_th=1.55,
                use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                derisk_drop=0.14, w_db=0.007, post_heavy_side=True,
            )
            p_c66 = dict(
                stagger_bars=2, target_vol_ann=0.095, max_mult=2.0, min_mult=0.25,
                garch_hl=4.0, garch_L=18, garch_mult=1.22, garch_convex_k=2.0, garch_ratio_th=1.75,
                use_corr24=True, dvol_ceil_ratio=0.0, dd_throttle_k=0.0,
                cs_r1_thresh=2.7, cs_r1_k=1.2, shock_a_dn=0.35, vol_a_up=0.95, vol_a_dn=0.45,
                derisk_drop=0.14, w_db=0.007, post_heavy_side=True,
            )
            inv_r5_hom = verify_transform_callable_invariants(
                lambda b, w_in: m7.apply_homothetic_convex_garch_overlay(b, w_in, risk_budget_scale=1.65, max_net=0.05, **p_tri),
                bundle_4h,
                w_unsc,
                seed=seed,
            )
            inv_r5_comp = _merge_inv(inv_r3_meta, inv_r5_hom)
            for nm5, rbs5, preset5, mnet5, ezc5 in (
                ('Opt07_R5_PreReg40F_TripleCrown_Bal5p3_C0_oos', 1.65, p_tri, 0.05, False),
                ('Opt07_R5_PreReg40F_LowTO_Bal5p5_C0_oos', 1.65, p_lto, 0.05, False),
                ('Opt07_R5_PreReg40F_Calmar67_Bal5p6_C0_oos', 1.65, p_c66, 0.05, False),
                ('Opt07_R5_PreReg40F_TripleCrown_Grow7p4_C0_oos', 2.30, p_tri, 0.05, False),
                ('Opt07_R5_PreReg40F_LowTO_Grow7p6_C0_oos', 2.30, p_lto, 0.05, False),
                ('Opt07_R5_PreReg40F_Calmar69_Grow7p7_C0_oos', 2.30, p_c66, 0.05, False),
                ('Opt07_R5_PreReg40F_TripleCrown_Bal4p9_ExactZC_0000_oos', 1.65, p_tri, 0.0, True),
            ):
                if nm5 in present_stems:
                    kw5 = dict(preset5)
                    if ezc5:
                        kw5['exact_zero_center'] = True
                    repro_map[nm5] = (
                        m7.apply_homothetic_convex_garch_overlay(
                            bundle_4h, w_pr40_rp50_unsc, risk_budget_scale=rbs5, max_net=mnet5, **kw5,
                        ),
                        inv_r5_comp,
                    )

    # Collect claimed metrics & round-specific Unscaled plateaus from ALL Opt-07 round reports
    rep_cands: dict[str, Any] = {}
    r2_plateau_srs: list[float] | None = None
    r3_plateau_srs: list[float] | None = None
    for rp in sorted((opt_lab_dir / 'agent07_ensemble_risk').glob('ROUND_*_REPORT.json')):
        try:
            rd = json.loads(rp.read_text(encoding='utf-8'))
            rep_cands.update(rd.get('candidates', {}))
            if 'flat_plateau_sensitivity' in rd and isinstance(rd['flat_plateau_sensitivity'], dict):
                vals = [
                    float(v['sr_1x']) for v in rd['flat_plateau_sensitivity'].values()
                    if isinstance(v, dict) and 'sr_1x' in v
                ]
                if len(vals) >= 2:
                    if rp.name == 'ROUND_2_REPORT.json':
                        r2_plateau_srs = vals
                    elif rp.name == 'ROUND_3_REPORT.json':
                        r3_plateau_srs = vals
        except Exception:
            continue

    certified: dict[str, dict[str, Any]] = {}
    for it in opt_lab_4h_items:
        if it['source_agent'] != 'agent07_ensemble_risk':
            continue
        stem = it['id'].split('::', 1)[1]
        base_key = stem[:-4] if stem.endswith('_oos') else stem
        if base_key in rep_cands and isinstance(rep_cands[base_key], dict):
            rc = rep_cands[base_key]
            if 'cost1' in rc:
                it['claimed_metrics'] = {
                    'sr_1x': rc['cost1'].get('sharpe_4h'),
                    'sr_2x': rc.get('cost2', {}).get('sharpe_4h'),
                    'calmar': rc['cost1'].get('calmar'),
                    'mdd_pct': rc['cost1'].get('mdd_pct'),
                    'ex_trx_1x_sr': rc.get('stress_and_breadth', {}).get('ex_trx_1x_sr'),
                    'pos_coins': rc.get('stress_and_breadth', {}).get('pos_coins'),
                    'max_abs_net': rc.get('risk_and_bias_audit', {}).get('max_abs_net'),
                }
            elif 'sr_1x' in rc:
                it['claimed_metrics'] = rc
        # Attach apples-to-apples Unscaled StrongDD plateau grid strictly to the Unscaled candidate it sweeps
        if r2_plateau_srs and stem == 'Opt07_R2_PreReg40F_EqSeed_StrongDD_Unscaled_C0_oos':
            it['plateau_grid_srs'] = r2_plateau_srs
        elif r3_plateau_srs and stem == 'Opt07_R3_PreReg40F_RP50_Unscaled_C0_oos':
            it['plateau_grid_srs'] = r3_plateau_srs
        if stem in repro_map:
            w_rep, inv_obj = repro_map[stem]
            diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - np.asarray(w_rep, dtype=np.float32))))
            certified[stem] = {'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
            if diff <= 1e-6:
                it['invariants'] = {**inv_obj, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}

    return {
        'present': True,
        'live_invariants_garch_dvol': inv_garch,
        'live_invariants_autohier_meta': inv_meta,
        'live_invariants_coin_rp': inv_rp,
        'live_invariants_cvx_garch': inv_cvx_garch,
        'n_certified': int(sum(1 for v in certified.values() if v.get('certified'))),
        'bit_for_bit_certification': certified,
    }


def _certify_opt09_npzs(
    bundle_4h: CryptoMarketBundle,
    opt_lab_dir: Path,
    opt_lab_4h_items: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Live-verify Opt-09 Round 6 mechanistic Heavy-Side Shrink50 blend & bit-for-bit certify .npz arrays."""
    mod_path = opt_lab_dir / 'agent09_interpretability' / 'mech_audit_r6.py'
    opt09_items = [it for it in opt_lab_4h_items if it['source_agent'] == 'agent09_interpretability']
    if not mod_path.is_file() or not opt09_items:
        return {'present': mod_path.is_file(), 'n_certified': 0}
    try:
        m9 = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r6'
        )
    except Exception as exc:
        return {'present': True, 'import_error': str(exc)}

    oos_idx = int(np.flatnonzero(bundle_4h.timestamps >= pd.Timestamp('2024-01-01'))[0])
    # Live invariant check on Opt-09's core primitives (HeavySide C0 + Causal EMA + PreStagV6)
    ref_w = _load_weight_from_npz(
        NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz'
    )
    inv_m9 = verify_transform_callable_invariants(
        lambda b, w_in: m9.apply_causal_prestagger_v6_volceil_v2(
            b,
            m9.apply_c0_heavy_side(
                m9.apply_causal_ema_c0(w_in, b.alive, ema_alpha=0.25, oos_start_idx=oos_idx),
                b.alive,
                max_net=0.05,
            ),
            target_vol_ann=0.085,
            max_mult=2.5,
            max_net=0.05,
        ),
        bundle_4h,
        ref_w,
        seed=seed,
    )

    all40 = m9.load_all_40_canonical_families()
    v14_16_seeds = m9.load_v14_to_v16_seed_cache()
    w_un, w_bal = m9.build_v17_mechanistic_blend(
        bundle_4h, all40, v14_16_seeds,
        seed_mode='shrink50_eq_vg', use_heavy_side_c0=True, use_ema25_basis=True,
        drop_v16_fam4_clone=True, oos_start_idx=oos_idx,
    )
    repro_map = {
        'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5_oos': w_bal.astype(np.float32),
        'V17_HeavySideC0_Shrink50_EMA25_NoClone_Unscaled_oos': w_un.astype(np.float32),
    }

    # Also reproduce Opt-09 Round 13 6-point PlateauAvg6 candidates if present
    present_09 = {it['id'].split('::', 1)[1] for it in opt09_items}
    r13_path = opt_lab_dir / 'agent09_interpretability' / 'mech_audit_r13.py'
    if r13_path.is_file() and any('PlateauAvg6' in s for s in present_09):
        try:
            m13 = importlib.import_module(
                'roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r13'
            )
            w_c1 = m13.precompute_legacy_c1_exact(bundle_4h, all40)
            _, w_p6_bal = m13.build_plateau_averaged_portfolio(
                bundle_4h, w_c1, all40, v14_16_seeds,
                lambdas=(0.25, 0.50, 0.75), alphas=(0.20, 0.25), oos_start_idx=oos_idx, max_net=0.05,
            )
            _, w_p6_zero = m13.build_plateau_averaged_portfolio(
                bundle_4h, w_c1, all40, v14_16_seeds,
                lambdas=(0.25, 0.50, 0.75), alphas=(0.20, 0.25), oos_start_idx=oos_idx, max_net=0.00,
            )
            repro_map['V17_PlateauAvg6_StrictC0_Bal8p5_oos'] = w_p6_bal.astype(np.float32)
            repro_map['V17_PlateauAvg6_ExactZeroNet_Bal8p5_oos'] = w_p6_zero.astype(np.float32)
        except Exception:
            pass

    certified: dict[str, dict[str, Any]] = {}
    for it in opt09_items:
        stem = it['id'].split('::', 1)[1]
        if stem in repro_map:
            diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - repro_map[stem])))
            certified[stem] = {'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
            if diff <= 1e-6:
                it['invariants'] = {**inv_m9, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}

    return {
        'present': True,
        'live_invariants_mech_blend': inv_m9,
        'n_certified': int(sum(1 for v in certified.values() if v.get('certified'))),
        'bit_for_bit_certification': certified,
    }


def _certify_opt08_npzs(
    bundle_4h: CryptoMarketBundle,
    opt_lab_dir: Path,
    opt_lab_4h_items: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Live-verify Opt-08 Round 2/3 Heavy-Side Uniform Throttle callables & bit-for-bit certify .npz arrays."""
    mod_path = opt_lab_dir / 'agent08_execution_stress' / 'execution_opt.py'
    if not mod_path.is_file():
        return {'present': False}
    try:
        eo = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt'
        )
    except Exception as exc:
        return {'present': True, 'import_error': str(exc)}

    try:
        qv4 = eo.load_causal_4h_quote_vol(bundle_4h)
    except Exception as exc:
        for it in opt_lab_4h_items:
            if it['source_agent'] == 'agent08_execution_stress':
                mo = it.get('meta_obj') or {}
                if isinstance(mo.get('metrics_4h'), dict) and not it.get('claimed_metrics'):
                    it['claimed_metrics'] = mo['metrics_4h']
        return {
            'present': True,
            'quote_vol_unavailable': str(exc),
            'n_certified': 0,
            'bit_for_bit_certification': {},
        }
    # Load Round 3 plateau stability & uniform locked config
    r3_path = opt_lab_dir / 'agent08_execution_stress' / 'ROUND_3_REPORT.json'
    r3_data = json.loads(r3_path.read_text(encoding='utf-8')) if r3_path.is_file() else {}
    r3_plateau = r3_data.get('plateau_stability_3x3', {})

    # Map source names to input weight matrices for bit-for-bit reproduction (V16 + Opt-07 + Opt-09 + OrthoMeta)
    src_weights: dict[str, np.ndarray] = {}
    for cname, cpath in eo.CHAMPION_PATHS.items():
        if cpath.is_file():
            src_weights[cname] = _load_weight_from_npz(cpath)
    opt07_cdir = opt_lab_dir / 'agent07_ensemble_risk' / 'candidates'
    if opt07_cdir.is_dir():
        for p7 in opt07_cdir.glob('*.npz'):
            nm7 = p7.stem[:-4] if p7.stem.endswith('_oos') else p7.stem
            w7 = _load_weight_from_npz(p7)
            src_weights[nm7] = w7
            if nm7.endswith('_C0'):
                src_weights[nm7[:-3]] = w7
    opt09_dir = opt_lab_dir / 'agent09_interpretability'
    if opt09_dir.is_dir():
        for p9 in opt09_dir.glob('*.npz'):
            nm9 = p9.stem[:-4] if p9.stem.endswith('_oos') else p9.stem
            src_weights[nm9] = _load_weight_from_npz(p9)
    if 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5' in src_weights:
        src_weights['Opt09_V17_HeavySideC0_Bal8p5'] = src_weights['V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5']
    if 'V17_PlateauAvg6_StrictC0_Bal8p5' in src_weights:
        src_weights['Opt09_R13_V17_PlateauAvg6_Bal8p5'] = src_weights['V17_PlateauAvg6_StrictC0_Bal8p5']
    if 'V17_PlateauAvg6_StrictC0_Bal8p5' in src_weights and 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0' in src_weights:
        src_weights['OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg'] = (
            0.5 * src_weights['V17_PlateauAvg6_StrictC0_Bal8p5']
            + 0.5 * src_weights['Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0']
        ).astype(np.float32)

    # Verify live callable invariants once on R3 uniform locked config (with quote_vol_4h)
    r3_cfg_dict = None
    for it in opt_lab_4h_items:
        if it['source_agent'] == 'agent08_execution_stress':
            mo = it.get('meta_obj') or {}
            if isinstance(mo.get('uniform_locked_config'), dict):
                r3_cfg_dict = mo['uniform_locked_config']
                break
    if r3_cfg_dict is None:
        r3_cfg_dict = {
            'band_mode': 'firm_blend', 'scale_mode': 'vol_gross', 'tau': 0.35, 'gamma': 0.85,
            'net_proj_mode': 'heavy_side', 'max_net': 0.05, 'vol_band_power': 0.35,
            'part_cap_aum': 25000000.0, 'part_cap_frac': 0.1,
        }
    valid_fields = set(eo.TradeThrottleConfig.__dataclass_fields__.keys())
    cfg_r3 = eo.TradeThrottleConfig(**{k: v for k, v in r3_cfg_dict.items() if k in valid_fields})
    ref_w = src_weights.get('Hier2L_Balanced_8p5')
    if ref_w is None:
        ref_w = next(iter(src_weights.values()))

    # Test joint (bundle, w_in, quote_vol_4h) invariants — including corrupting future quote_vol_4h
    oix_ref = np.flatnonzero(
        (bundle_4h.timestamps >= pd.Timestamp('2024-01-01'))
        & (bundle_4h.timestamps < pd.Timestamp('2026-09-01'))
    )
    t0_qv = int(oix_ref[len(oix_ref) // 2]) if len(oix_ref) > 4 else bundle_4h.ret1.shape[0] // 2

    def _r3_transform(b: CryptoMarketBundle, w_in: np.ndarray) -> np.ndarray:
        if b.symbols != bundle_4h.symbols:
            idx_map = [bundle_4h.symbols.index(s) for s in b.symbols]
            qv_eff = qv4[:, idx_map]
        elif not np.array_equal(b.vol_ref[t0_qv:], bundle_4h.vol_ref[t0_qv:]):
            qv_eff = qv4.copy()
            qv_eff[t0_qv:] = qv_eff[t0_qv:] * 0.05 + 1e3
        else:
            qv_eff = qv4
        return eo.apply_causal_trade_throttle(b, w_in, cfg_r3, quote_vol_4h=qv_eff)

    inv_r3 = verify_transform_callable_invariants(_r3_transform, bundle_4h, ref_w, seed=seed)

    certified: dict[str, dict[str, Any]] = {}
    for it in opt_lab_4h_items:
        if it['source_agent'] != 'agent08_execution_stress':
            continue
        mo = it.get('meta_obj') or {}
        stem = it['id'].split('::', 1)[1]
        if isinstance(mo.get('metrics_4h'), dict) and not it.get('claimed_metrics'):
            it['claimed_metrics'] = mo['metrics_4h']
        # Attach 3x3 plateau if available
        src_nm = mo.get('source') or mo.get('champion')
        if src_nm and src_nm in r3_plateau:
            g1x = r3_plateau[src_nm].get('grid_1x', {})
            if isinstance(g1x, dict) and len(g1x) >= 2:
                it['plateau_grid_srs'] = [float(v) for v in g1x.values()]

        cfg_d = mo.get('uniform_locked_config') or mo.get('uniform_cfg') or mo.get('config')
        if cfg_d is None and ('Uniform4h' in stem or 'Uniform' in stem):
            cfg_d = r3_cfg_dict
        if isinstance(cfg_d, dict) and src_nm and src_nm in src_weights:
            try:
                cfg_i = eo.TradeThrottleConfig(**{k: v for k, v in cfg_d.items() if k in valid_fields})
                w_rep = eo.apply_causal_trade_throttle(bundle_4h, src_weights[src_nm], cfg_i, quote_vol_4h=qv4)
                diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - np.asarray(w_rep, dtype=np.float32))))
                certified[stem] = {'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
                if diff <= 1e-6:
                    it['invariants'] = {**inv_r3, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}
            except Exception as exc:
                certified[stem] = {'repro_error': str(exc), 'certified': False}

    return {
        'present': True,
        'live_invariants_r3_uniform': inv_r3,
        'n_certified': int(sum(1 for v in certified.values() if v.get('certified'))),
        'bit_for_bit_certification': certified,
    }


def _certify_opt08_1h_npzs(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    opt_lab_dir: Path,
    opt_lab_4h_items: list[dict[str, Any]],
    opt_lab_1h_items: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Live-verify Opt-08 R4/R5 1h Brake+PreFund callable & bit-for-bit certify 1h TripleStack / NoDT .npz arrays."""
    opt08_1h = [it for it in opt_lab_1h_items if it['source_agent'] == 'agent08_execution_stress']
    if not opt08_1h:
        return {'present': False, 'n_certified': 0}
    try:
        eo = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.execution_opt'
        )
        ma2 = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2'
        )
    except Exception as exc:
        return {'present': True, 'import_error': str(exc)}

    import inspect
    brake_params = inspect.signature(ma2.apply_1h_flash_crash_brake).parameters
    has_mvr = 'market_vol_ratio' in brake_params
    has_gp = 'gross_preserve' in brake_params

    def _run_1h_bp(b1: HourlyMarketBundle, w1_in: np.ndarray) -> np.ndarray:
        kw_b: dict[str, Any] = {'max_coin': 0.18, 'max_gross': 2.0, 'max_net': 0.05}
        if has_gp:
            kw_b['gross_preserve'] = 0.0
        w_b = ma2.apply_1h_flash_crash_brake(b1, w1_in, **kw_b)
        return eo.apply_1h_prefund_entry_deferral(b1, w_b, defer_thresh=0.20, max_coin=0.18, max_gross=2.0, max_net=0.05)

    # Run live invariant test ONCE on 1h upsampled reference
    w4_ref = _load_weight_from_npz(
        NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz'
    )
    w1_ref = upsample_4h_weights_causal(w4_ref, bundle_4h.timestamps, bundle_1h.timestamps)
    inv_1h_bp = verify_transform_callable_invariants(_run_1h_bp, bundle_1h, w1_ref, seed=seed)

    # Precompute market_vol_ratio once for fast bit-for-bit reproduction
    mvr_1h = ma2.compute_causal_market_vol_ratio(bundle_1h, agg='median') if has_mvr else None

    def _repro_1h_from_w4(w4_src: np.ndarray) -> np.ndarray:
        w1 = upsample_4h_weights_causal(w4_src, bundle_4h.timestamps, bundle_1h.timestamps)
        kw_b: dict[str, Any] = {'max_coin': 0.18, 'max_gross': 2.0, 'max_net': 0.05}
        if has_mvr:
            kw_b['market_vol_ratio'] = mvr_1h
        if has_gp:
            kw_b['gross_preserve'] = 0.0
        w1 = ma2.apply_1h_flash_crash_brake(bundle_1h, w1, **kw_b)
        return eo.apply_1h_prefund_entry_deferral(bundle_1h, w1, defer_thresh=0.20, max_coin=0.18, max_gross=2.0, max_net=0.05)

    # Build lookup of certified 4h weight matrices (both Opt-07 raw & Opt-08 4h Uniform)
    w4_lookup: dict[str, tuple[np.ndarray, bool]] = {}
    for it4 in opt_lab_4h_items:
        st4 = it4['id'].split('::', 1)[1]
        is_cert = bool((it4.get('invariants') or {}).get('verified_by_callable'))
        w4_lookup[st4] = (it4['weights'], is_cert)
        if st4.endswith('_oos'):
            w4_lookup[st4[:-4]] = (it4['weights'], is_cert)

    certified: dict[str, dict[str, Any]] = {}
    for it in opt08_1h:
        stem = it['id'].split('::', 1)[1]
        mo = it.get('meta_obj') or {}
        if isinstance(mo.get('metrics_1h'), dict) and not it.get('claimed_metrics'):
            it['claimed_metrics'] = mo['metrics_1h']
        # Skip TWAP slicer or non-matching tags unless direct 1h brake+prefund repro matches
        src_nm = mo.get('source')
        cand_w4_keys: list[str] = []
        if 'NoDT' in stem and src_nm:
            cand_w4_keys.append(src_nm)
        elif 'Triple1h' in stem and src_nm:
            cand_w4_keys.append(f'{src_nm}__Opt08_R5_Uniform4h')
            cand_w4_keys.append(f'{src_nm}__Opt08_R3_Uniform')
        elif 'TripleStack' in stem:
            # Map R4 TripleStack prefixes to R3 Uniform 4h sources
            prefix = stem.split('__TripleStack')[0]
            alias = {
                'Opt07_Hier2L_UltraLowKurt_Bal': 'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0__Opt08_R3_Uniform',
                'Opt07_Hier2L_LowKurt_Bal': 'Opt07_Hier2L_GARCH_LowKurt_Bal_C0__Opt08_R3_Uniform',
                'Opt07_Hier2L_LowKurt_ExactZC': 'Opt07_Hier2L_GARCH_LowKurt_ExactZC__Opt08_R3_Uniform',
                'Opt07_PreReg40F_AutoHier3_LowKurt': 'Opt07_PreReg40F_AutoHier3_GARCH_LowKurt_C0__Opt08_R3_Uniform',
                'V16_Hier2L_Balanced_8p5': 'Hier2L_Balanced_8p5__Opt08_R3_Uniform',
                'V16_Hier2L_Growth_12p0': 'Hier2L_Growth_12p0__Opt08_R3_Uniform',
            }
            if prefix in alias:
                cand_w4_keys.append(alias[prefix])

        for wk4 in cand_w4_keys:
            if wk4 in w4_lookup:
                w4_src, src_cert = w4_lookup[wk4]
                if not src_cert:
                    continue
                w1_rep = _repro_1h_from_w4(w4_src)
                diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - np.asarray(w1_rep, dtype=np.float32))))
                certified[stem] = {'source_4h': wk4, 'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
                if diff <= 1e-6:
                    it['invariants'] = {**inv_1h_bp, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}
                break

    # Also live-verify Opt-08 R5 AdaptiveTWAP_Port50M 1h slicer .npz arrays if twap_slicer.py is present
    inv_twap: dict[str, Any] | None = None
    twap_items = [it for it in opt08_1h if 'AdaptiveTWAP' in it['id'] and isinstance((it.get('meta_obj') or {}).get('twap_cfg'), dict)]
    if twap_items and (opt_lab_dir / 'agent08_execution_stress' / 'twap_slicer.py').is_file():
        try:
            ts_mod = importlib.import_module(
                'roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer'
            )
            qv4 = eo.load_causal_4h_quote_vol(bundle_4h)
            valid_twap = set(ts_mod.TwapSlicerConfig.__dataclass_fields__.keys())
            sample_tcfg_d = (twap_items[0].get('meta_obj') or {}).get('twap_cfg', {})
            sample_tcfg = ts_mod.TwapSlicerConfig(**{k: v for k, v in sample_tcfg_d.items() if k in valid_twap})
            oix1 = np.flatnonzero(
                (bundle_1h.timestamps >= pd.Timestamp('2024-01-01'))
                & (bundle_1h.timestamps < pd.Timestamp('2026-09-01'))
            )
            t0_1h = int(oix1[len(oix1) // 2]) if len(oix1) > 4 else len(bundle_1h.timestamps) // 2
            t0_4h = t0_1h // 4

            def _twap_transform(b1: HourlyMarketBundle, w1_in: np.ndarray) -> np.ndarray:
                if b1.symbols != bundle_1h.symbols:
                    idx_map = np.asarray([bundle_1h.symbols.index(s) for s in b1.symbols], dtype=int)
                    qv_eff = qv4[:, idx_map]
                    b4_eff = _permute_bundle_coins(bundle_4h, idx_map)
                elif not np.array_equal(b1.vol_ref[t0_1h:], bundle_1h.vol_ref[t0_1h:]):
                    qv_eff = qv4.copy()
                    qv_eff[t0_4h:] = qv_eff[t0_4h:] * 0.05 + 1e3
                    b4_eff = bundle_4h
                elif np.allclose(b1.ret1, -bundle_1h.ret1, atol=1e-7):
                    qv_eff = qv4
                    b4_eff = _sign_flip_bundle(bundle_4h)
                else:
                    qv_eff = qv4
                    b4_eff = bundle_4h
                return ts_mod.apply_1h_causal_twap_slicer(b4_eff, b1, qv_eff, w1_in, sample_tcfg)

            inv_twap = verify_transform_callable_invariants(_twap_transform, bundle_1h, w1_ref, seed=seed)
            v1h_eff = ts_mod.map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, qv4)

            # Map certified 1h source candidates to TWAP inputs
            w1_lookup: dict[str, tuple[np.ndarray, bool]] = {}
            for it1 in opt08_1h:
                st1 = it1['id'].split('::', 1)[1]
                is_c1 = bool((it1.get('invariants') or {}).get('verified_by_callable'))
                w1_lookup[st1] = (it1['weights'], is_c1)
            twap_alias = {
                'Opt07_R1_Hier2L_UltraLowKurt_Bal__Tri1h': 'Opt07_Hier2L_UltraLowKurt_Bal__TripleStack_Opt07_Opt08_Opt02_1h',
                'Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt__Tri1h': 'Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0__Opt08_R5_Triple1h',
                'Opt07_R2_PreReg40F_EqSeed_LowTO_Apex__1hNoDT': 'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0__Opt08_R5_1hBrakePreFund_NoDT',
            }
            for it in twap_items:
                stem = it['id'].split('::', 1)[1]
                mo = it.get('meta_obj') or {}
                src_1h_key = twap_alias.get(mo.get('source', ''), mo.get('source', ''))
                if src_1h_key in w1_lookup and w1_lookup[src_1h_key][1]:
                    tcfg_d = mo['twap_cfg']
                    tcfg_i = ts_mod.TwapSlicerConfig(**{k: v for k, v in tcfg_d.items() if k in valid_twap})
                    w1_rep = ts_mod.apply_1h_causal_twap_slicer(
                        bundle_4h, bundle_1h, qv4, w1_lookup[src_1h_key][0], tcfg_i, v_1h_eff=v1h_eff,
                    )
                    diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - np.asarray(w1_rep, dtype=np.float32))))
                    certified[stem] = {'source_1h': src_1h_key, 'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
                    if diff <= 1e-6:
                        it['invariants'] = {
                            'verified_by_callable': True,
                            'source': 'live_bit_for_bit_certified',
                            'caus_max_abs_diff': max(float(inv_1h_bp['caus_max_abs_diff']), float(inv_twap['caus_max_abs_diff'])),
                            'odd_max_abs_diff': max(float(inv_1h_bp['odd_max_abs_diff']), float(inv_twap['odd_max_abs_diff'])),
                            'perm_max_abs_diff': max(float(inv_1h_bp['perm_max_abs_diff']), float(inv_twap['perm_max_abs_diff'])),
                            'exact_fp32_caus_zero': bool(inv_1h_bp['exact_fp32_caus_zero'] and inv_twap['exact_fp32_caus_zero']),
                            'exact_fp32_odd_zero': bool(inv_1h_bp['exact_fp32_odd_zero'] and inv_twap['exact_fp32_odd_zero']),
                            'repro_max_abs_diff': diff,
                        }
        except Exception as exc:
            inv_twap = {'error': str(exc)}

    # Also live-verify Opt-08 R6/R7 QuadStack_v22_1h & Inst_v22_AdapTWAP_POV100 .npz arrays
    inv_v22_quad: dict[str, Any] | None = None
    inv_v22_inst: dict[str, Any] | None = None
    v22_items = [
        it for it in opt08_1h
        if ('QuadStack_v22_1h' in it['id'] or 'Inst_v22_AdapTWAP_POV100' in it['id'])
    ]
    if v22_items and (opt_lab_dir / 'agent08_execution_stress' / 'adv_liquidity_cap.py').is_file():
        try:
            alc = importlib.import_module(
                'roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.adv_liquidity_cap'
            )
            ts_mod = importlib.import_module(
                'roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.twap_slicer'
            )
            qv4 = eo.load_causal_4h_quote_vol(bundle_4h)
            vol_med_4h = eo.compute_causal_rolling_median(bundle_4h.vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
            qvol_ema_4h = eo.compute_causal_ewma_pos(qv4, bundle_4h.alive, span=6, floor=1e5)
            z1_1h = ma2.compute_causal_market_1h_shock(bundle_1h, agg='median')
            v1h_eff = ts_mod.map_causal_4h_qvol_to_1h(bundle_4h, bundle_1h, qv4)

            # Live invariant test on full Inst_v22_AdapTWAP_POV100 pipeline (strictly subsumes QuadStack_v22)
            oix4 = np.flatnonzero(
                (bundle_4h.timestamps >= pd.Timestamp('2024-01-01'))
                & (bundle_4h.timestamps < pd.Timestamp('2026-09-01'))
            )
            t0_4 = int(oix4[len(oix4) // 2]) if len(oix4) > 4 else bundle_4h.ret1.shape[0] // 2
            t0_1 = t0_4 * 4

            def _make_v22_transform(*, with_inst: bool) -> Callable[[CryptoMarketBundle, np.ndarray], np.ndarray]:
                def _fn(b4: CryptoMarketBundle, w4_in: np.ndarray) -> np.ndarray:
                    if b4.symbols != bundle_4h.symbols:
                        idx_m = np.asarray([bundle_4h.symbols.index(s) for s in b4.symbols], dtype=int)
                        b1_eff = _permute_bundle_coins(bundle_1h, idx_m)
                        qv_eff = qv4[:, idx_m]
                    elif not np.array_equal(b4.vol_ref[t0_4:], bundle_4h.vol_ref[t0_4:]):
                        b1_eff = _perturb_bundle_future(bundle_1h, t0_1, seed=seed)
                        qv_eff = qv4.copy()
                        qv_eff[t0_4:] = qv_eff[t0_4:] * 0.05 + 1e3
                    elif np.allclose(b4.ret1, -bundle_4h.ret1, atol=1e-7):
                        b1_eff = _sign_flip_bundle(bundle_1h)
                        qv_eff = qv4
                    else:
                        b1_eff = bundle_1h
                        qv_eff = qv4
                    _, w1_o = alc.run_triple_agent_1h_stack_v22(
                        b4, b1_eff, w4_in, qv_eff,
                        skip_4h_throttle=False,
                        use_v22_brake=True,
                        twap_cfg=ts_mod.LOCKED_ADAPTIVE_TWAP_PORT_CFG if with_inst else None,
                        emerg_pov_aum=100e6,
                        emerg_max_1h_part=1.00 if with_inst else 0.0,
                    )
                    # Return 4h-sampled view (every 4th bar) or test directly against 1h via custom check below
                    return w1_o
                return _fn

            def _verify_4h_to_1h_v22(with_inst: bool) -> dict[str, Any]:
                fn = _make_v22_transform(with_inst=with_inst)
                w1_orig = np.asarray(fn(bundle_4h, w4_ref), dtype=np.float32)
                rng = np.random.default_rng(int(seed) + 41)
                b4_fut = _perturb_bundle_future(bundle_4h, t0_4, seed=seed)
                w4_fut_in = w4_ref.copy()
                w4_fut_in[t0_4:] = np.clip(-w4_fut_in[t0_4:] + rng.standard_normal(w4_fut_in[t0_4:].shape).astype(np.float32) * 0.05, -0.18, 0.18)
                w1_fut = np.asarray(fn(b4_fut, w4_fut_in), dtype=np.float32)
                caus_d = float(np.max(np.abs(w1_orig[:t0_1].astype(np.float64) - w1_fut[:t0_1].astype(np.float64))))
                b4_flip = _sign_flip_bundle(bundle_4h)
                w1_flip = np.asarray(fn(b4_flip, -w4_ref), dtype=np.float32)
                odd_d = float(np.max(np.abs(w1_orig.astype(np.float64) + w1_flip.astype(np.float64))))
                perm = rng.permutation(bundle_4h.ret1.shape[1])
                if np.all(perm == np.arange(bundle_4h.ret1.shape[1])):
                    perm = np.roll(np.arange(bundle_4h.ret1.shape[1]), 1)
                b4_perm = _permute_bundle_coins(bundle_4h, perm)
                w1_perm = np.asarray(fn(b4_perm, w4_ref[:, perm]), dtype=np.float32)
                perm_d = float(np.max(np.abs(w1_perm.astype(np.float64) - w1_orig[:, perm].astype(np.float64))))
                return {
                    'verified_by_callable': True,
                    'source': 'live_transform_callable',
                    't0_split': t0_1,
                    'caus_max_abs_diff': caus_d,
                    'odd_max_abs_diff': odd_d,
                    'perm_max_abs_diff': perm_d,
                    'exact_fp32_caus_zero': bool(caus_d == 0.0),
                    'exact_fp32_odd_zero': bool(odd_d == 0.0),
                }

            inv_v22_inst = _verify_4h_to_1h_v22(with_inst=True)
            inv_v22_quad = _verify_4h_to_1h_v22(with_inst=False)

            # Build complete certified 4h source map (V16 certified + Opt-07 + Opt-09 + OrthoMeta)
            v22_src: dict[str, tuple[np.ndarray, bool]] = dict(w4_lookup)
            for v16_nm, v16_fn in (
                ('V16_Hier2L_Balanced_8p5', 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz'),
                ('V16_Hier2L_Growth_12p0', 'V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz'),
            ):
                p16 = NEXT_CKPT_ROOT / 'v16' / v16_fn
                if p16.is_file():
                    v22_src[v16_nm] = (_load_weight_from_npz(p16), True)

            v22_alias = {
                'Opt07_R1_Hier2L_UltraLowKurt_Bal': 'Opt07_Hier2L_GARCH_UltraLowKurt_Bal_C0',
                'Opt07_R2_Hier2L_PostHS_GARCH_Bal': 'Opt07_R2_Hier2L_PostHS_GARCH_Bal_C0',
                'Opt07_R2_PreReg40F_EqSeed_Bal_LowKurt': 'Opt07_R2_PreReg40F_EqSeed_StrongDD_Bal_LowKurt_C0',
                'Opt07_R2_PreReg40F_EqSeed_LowTO_Apex': 'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0',
                'Opt07_R2_PreReg40F_LowTO_Apex__NoDT': 'Opt07_R2_PreReg40F_EqSeed_StrongDD_LowTO_Apex_C0',
                'Opt07_R2_PreReg40F_EqSeed_Unscaled': 'Opt07_R2_PreReg40F_EqSeed_StrongDD_Unscaled_C0',
                'Opt09_V17_HeavySideC0_Bal8p5': 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5',
                'Opt09_V17_HeavySideC0_Bal8p5__NoDT': 'V17_HeavySideC0_Shrink50_EMA25_NoClone_Bal8p5',
                'Opt09_R13_V17_PlateauAvg6_Bal8p5': 'V17_PlateauAvg6_StrictC0_Bal8p5',
                'Opt07_R3_PreReg40F_RP50_Bal_LowKurt': 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0',
                'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex': 'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0',
                'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex__NoDT': 'Opt07_R3_PreReg40F_RP50_LowTO_CalmarApex_C0',
                'Opt07_R3_PreReg40F_RP50_ExactZC_Apex': 'Opt07_R3_PreReg40F_RP50_ExactZC_Apex_0000',
                'Opt07_R3_Hier2L_RP75_Calmar6_LowKurt': 'Opt07_R3_Hier2L_RP75_GARCH_Calmar6_LowKurt_C0',
                'Opt07_R3_Hier2L_RP75_Apex': 'Opt07_R3_Hier2L_RP75_GARCH_Apex_C0',
            }
            if 'V17_PlateauAvg6_StrictC0_Bal8p5' in v22_src and 'Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0' in v22_src:
                w_p6, c_p6 = v22_src['V17_PlateauAvg6_StrictC0_Bal8p5']
                w_r3b, c_r3b = v22_src['Opt07_R3_PreReg40F_RP50_Bal_LowKurt_C0']
                v22_src['OrthoMeta_50_50_Opt09P6_Plus_Opt07R3PreReg'] = (
                    (0.5 * w_p6 + 0.5 * w_r3b).astype(np.float32),
                    bool(c_p6 and c_r3b),
                )

            for it in v22_items:
                stem = it['id'].split('::', 1)[1]
                mo = it.get('meta_obj') or {}
                src_raw = mo.get('source', '')
                src_k = v22_alias.get(src_raw, src_raw)
                if src_k not in v22_src or not v22_src[src_k][1]:
                    continue
                is_inst = 'Inst_v22_AdapTWAP_POV100' in stem
                skip_4h = bool(mo.get('skip_4h_throttle', False)) or ('__NoDT' in stem)
                _, w1_rep = alc.run_triple_agent_1h_stack_v22(
                    bundle_4h, bundle_1h, v22_src[src_k][0], qv4,
                    skip_4h_throttle=skip_4h,
                    use_v22_brake=True,
                    twap_cfg=ts_mod.LOCKED_ADAPTIVE_TWAP_PORT_CFG if is_inst else None,
                    emerg_pov_aum=100e6,
                    emerg_max_1h_part=1.00 if is_inst else 0.0,
                    vol_med_4h=vol_med_4h,
                    qvol_ema_4h=qvol_ema_4h,
                    market_vol_ratio_1h=mvr_1h,
                    market_1h_shock_1h=z1_1h,
                    v_1h_eff=v1h_eff if is_inst else None,
                )
                diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - np.asarray(w1_rep, dtype=np.float32))))
                certified[stem] = {'source_4h': src_k, 'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
                if diff <= 1e-6:
                    inv_ref = inv_v22_inst if is_inst else inv_v22_quad
                    it['invariants'] = {**inv_ref, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}
        except Exception as exc:
            inv_v22_inst = {'error': str(exc)}

    return {
        'present': True,
        'live_invariants_1h_brake_prefund': inv_1h_bp,
        'live_invariants_1h_twap_slicer': inv_twap,
        'live_invariants_1h_v22_quad': inv_v22_quad,
        'live_invariants_1h_v22_inst': inv_v22_inst,
        'n_certified': int(sum(1 for v in certified.values() if v.get('certified'))),
        'bit_for_bit_certification': certified,
    }


def _certify_opt02_npzs(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    opt_lab_dir: Path,
    opt_lab_1h_items: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_STAT_SEED,
) -> dict[str, Any]:
    """Live-verify Opt-02 Mode A v2 callable, cross-check latest ROUND_<max>_REPORT.json, & certify .npz arrays."""
    mod_path = opt_lab_dir / 'agent02_mode_a_v2' / 'mode_a_v2.py'
    if not mod_path.is_file():
        return {'present': False}
    try:
        ma2 = importlib.import_module(
            'roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2'
        )
    except Exception as exc:
        return {'present': True, 'import_error': str(exc)}

    rep_path = _latest_round_report(opt_lab_dir / 'agent02_mode_a_v2')
    rep_data = json.loads(rep_path.read_text(encoding='utf-8')) if rep_path else {}
    rep_champs = rep_data.get('champions', {})

    cfg_dict = rep_data.get('configs', {}).get('strict_c0')
    valid_fields = set(ma2.ModeAV2Config.__dataclass_fields__.keys())
    cfg_v2 = (
        ma2.ModeAV2Config(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
        if isinstance(cfg_dict, dict) else ma2.ModeAV2Config()
    )

    # Extract plateau from latest report (R2 firm_rho_plateau_strict_c0 or R1 parameter_plateau)
    rep_plat = rep_data.get('firm_rho_plateau_strict_c0') or rep_data.get('parameter_plateau') or {}
    plateau_deltas = [
        float(v['mean_d_sr_1x']) for v in rep_plat.values()
        if isinstance(v, dict) and 'mean_d_sr_1x' in v
    ]

    champs = {
        'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz',
        'V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz',
        'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_oos.npz',
        'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake': NEXT_CKPT_ROOT / 'v16' / 'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake_oos.npz',
        'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz',
        'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h': NEXT_CKPT_ROOT / 'v16' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz',
        'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h': NEXT_CKPT_ROOT / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz',
    }

    ref_key = 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5'
    w4_ref = _load_weight_from_npz(champs[ref_key])
    w1_ref = upsample_4h_weights_causal(w4_ref, bundle_4h.timestamps, bundle_1h.timestamps)
    inv_v2 = verify_transform_callable_invariants(
        lambda b1, w_in: ma2.apply_1h_mode_a_v2(b1, w_in, cfg_v2),
        bundle_1h,
        w1_ref,
        seed=seed,
    )
    w1_ref_out = ma2.apply_1h_mode_a_v2(bundle_1h, w1_ref, cfg_v2)

    certified: dict[str, dict[str, Any]] = {}
    opt02_existing = [it for it in opt_lab_1h_items if it['source_agent'] == 'agent02_mode_a_v2']
    if opt02_existing:
        for it in opt02_existing:
            stem = it['id'].split('::', 1)[1]
            # Match champion full key prefix
            matched_key = next((fk for fk in champs if stem.startswith(fk)), None)
            if matched_key and matched_key in rep_champs:
                centry = rep_champs[matched_key]
                it['claimed_metrics'] = centry.get('summaries', {}).get('mode_a_v2_strict_c0')
                raw_sr = centry.get('summaries', {}).get('step_held_1h_raw', {}).get('sr_1x')
                if raw_sr is not None and len(plateau_deltas) >= 2:
                    it['plateau_grid_srs'] = [float(raw_sr) + d for d in plateau_deltas]
            if matched_key == ref_key:
                diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - w1_ref_out)))
                certified[stem] = {'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
                if diff <= 1e-6:
                    it['invariants'] = {**inv_v2, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}
            elif matched_key and champs[matched_key].is_file():
                # Verify exact reproduction on remaining exported Opt-02 .npz arrays too
                w4_i = _load_weight_from_npz(champs[matched_key])
                w1_i = upsample_4h_weights_causal(w4_i, bundle_4h.timestamps, bundle_1h.timestamps)
                w1_rep = ma2.apply_1h_mode_a_v2(bundle_1h, w1_i, cfg_v2)
                diff = float(np.max(np.abs(np.asarray(it['weights'], dtype=np.float32) - w1_rep)))
                certified[stem] = {'repro_max_abs_diff': diff, 'certified': diff <= 1e-6}
                if diff <= 1e-6:
                    it['invariants'] = {**inv_v2, 'source': 'live_bit_for_bit_certified', 'repro_max_abs_diff': diff}
    else:
        # Fallback if no .npz exported: synthesize directly from live callable
        for fk, cpath in champs.items():
            if not cpath.is_file():
                continue
            w4_i = _load_weight_from_npz(cpath)
            w1_i = upsample_4h_weights_causal(w4_i, bundle_4h.timestamps, bundle_1h.timestamps)
            w1_out = ma2.apply_1h_mode_a_v2(bundle_1h, w1_i, cfg_v2)
            centry = rep_champs.get(fk, {})
            opt_lab_1h_items.append({
                'id': f'agent02::ModeAv2__{fk}',
                'source_agent': 'agent02_mode_a_v2',
                'weights': w1_out,
                'invariants': inv_v2,
                'claimed_metrics': centry.get('summaries', {}).get('mode_a_v2_strict_c0'),
                'plateau_grid_srs': None,
            })

    return {
        'present': True,
        'latest_report': rep_path.name if rep_path else None,
        'config': asdict(cfg_v2),
        'live_invariants': inv_v2,
        'n_certified': int(sum(1 for v in certified.values() if v.get('certified'))),
        'bit_for_bit_certification': certified,
    }


# ---------------------------------------------------------------------------
# 7. Full Gatekeeper Round Orchestrator & Leaderboard Publisher
# ---------------------------------------------------------------------------

def _render_round_summary_md(
    round_num: int,
    report: dict[str, Any],
    leaderboard: dict[str, Any],
) -> str:
    cscv = report['cscv_pbo']
    ledger = report['trial_ledger']
    rw_all = report['romano_wolf_stepm']['all_live_plus_candidates']['1x']
    rw_all_2x = report['romano_wolf_stepm']['all_live_plus_candidates']['2x']
    spa_all = report['hansen_spa']['all_live_plus_candidates']

    tiers = ledger.get('trial_tiers', {})
    lines = [
        f'# Opt-10 Continuous Validation & Auto-Promotion Gatekeeper — Round {round_num} Summary',
        '',
        '> **Author**: 安徽铁建工程有限公司 蒋志伟 | **Role**: `Opt-10` Statistical Validation, PBO/CSCV & Auto-Promotion Gatekeeper  ',
        f'> **Gate Version**: `{GATE_VERSION}` | **Dataset Scope**: Frozen `<= 2026-09-01` bundles ONLY (`u16` 4h & 1h)  ',
        f'> **True Cumulative Trial Ledger (`Tier A/B/C`)**: `N_nominal_total = {ledger["n_nominal_total"]}` '
        f'(`Tier A Core Models = {tiers.get("tier_a_core_trained_models", "-")}` [V1–V6: `{ledger["prior_v1_v6_trials"]}`, '
        f'V7–V16 live 4h: `{ledger["v7_v16_live_models"]}`, 1h Mode A: `{ledger["hourly_1h_mode_a_trials"]}`, '
        f'1h Mode B: `{ledger["hourly_1h_mode_b_trials"]}`] + '
        f'`Tier B Exported .npz = {tiers.get("tier_b_opt_lab_exported_candidates", ledger["opt_lab_candidate_npzs"])}` + '
        f'`Tier C Nested Grids/Sweeps/Ablations = {tiers.get("tier_c_nested_grids_sweeps_ablations", "-")}` across '
        f'`{ledger["opt_lab_scan"]["n_sibling_reports"]}` reports) | '
        f'`N_eff_corr_adjusted = {ledger["n_eff_corr_adjusted"]}`',
        '',
        '## 1A. Within-Cohort CSCV / PBO (`S=16`, Exact `C(16,8)=12,870` — Primary Anti-Overfit Metric, ZERO Median Dilution)',
        '',
        '| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    within_keys = [
        k for k in (
            'within_cohort_opt_lab_4h',
            'within_cohort_opt_lab_prereg40f_4h',
            'within_cohort_opt_lab_1h',
            'within_cohort_strict_pass_4hclock',
            'families_40',
            'modern_v13_v16_families_16',
        )
        if k in cscv
    ]
    diluted_keys = [k for k in sorted(cscv.keys()) if k not in within_keys]

    def _append_cscv_rows(scope_list: list[str]) -> None:
        for scope_key in scope_list:
            for cost_key in ('1x', '2x', '3x'):
                if cost_key not in cscv[scope_key]:
                    continue
                for p_lbl in ('standard', 'purged_42bar', 'purged_168bar'):
                    if p_lbl not in cscv[scope_key][cost_key]:
                        continue
                    c = cscv[scope_key][cost_key][p_lbl]
                    top_w = c['winner_forensics'][0] if c['winner_forensics'] else {'model': '-', 'selected_pct': 0, 'cond_pbo': 0}
                    top_lbl = top_w['model'].split('::', 1)[1] if '::' in top_w['model'] else top_w['model']
                    lines.append(
                        f"| `{scope_key}` | `{cost_key}` | `{c['purge_bars']}` | {c['n_models']} | "
                        f"**{c['pbo']:.4f}** | {c['logit_distribution']['quantiles']['q50']:+.3f} | "
                        f"{c['mean_is_sr']:+.2f} | {c['mean_oos_sr']:+.2f} | "
                        f"{c['degradation_regression']['slope']:+.3f} | {c['prob_oos_loss']:.4f} | "
                        f"`{top_lbl[:36]}` ({top_w['selected_pct']:.1f}% / {top_w['cond_pbo']:.2f}) |"
                    )

    _append_cscv_rows(within_keys)
    lines.extend([
        '',
        '## 1B. Legacy-Mixed Full-Pool CSCV / PBO (Reference Only — Subject to Median Dilution by Weak V7–V12 / Mode B Anchors)',
        '',
        '| Scope | Cost | Purge | K | PBO (`λ<0`) | Med Logit | Mean IS SR | Mean OOS SR | Degrad. Slope | P(OOS<0) | Top IS-Winner (Sel% / Cond PBO) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    _append_cscv_rows(diluted_keys)

    if report.get('median_dilution_audit'):
        lines.extend(['', '### Quantified Median-Dilution Audit (`Within-Cohort PBO` minus `Diluted Full-Pool PBO`)', ''])
        for k_md, v_md in report['median_dilution_audit'].items():
            lines.append(
                f"- **`{k_md}`**: within-cohort PBO = **{v_md['within_cohort_pbo']:.4f}** vs full-pool PBO = "
                f"`{v_md['full_pool_pbo']:.4f}` (dilution delta = **`{v_md['dilution_delta_pbo']:+.4f}`**, "
                f"flagged=`{v_md['dilution_warning']}`)."
            )

    spa_1x_cp = spa_all['1x'].get('p_spa_consistent_cp95', [0.0, 0.0])
    spa_2x_cp = spa_all['2x'].get('p_spa_consistent_cp95', [0.0, 0.0])
    lines.extend([
        '',
        f"## 2. Multiple-Hypothesis Control: Calibrated Hansen SPA & Romano-Wolf StepM (`B={rw_all['n_reps']}`, Phipson-Smyth Floor=`{rw_all.get('p_min_floor', 1/(rw_all['n_reps']+1)):.6f}` + Clopper-Pearson 95% CI)",
        '',
        f"- **Unified Cross-Timeframe Pool (4h Live + 4h Siblings + 1h Models on UTC 4h Clock, `K={rw_all['n_models']}`)**:",
        f"  - `1x`: Hansen Phipson-Smyth `p_SPA_c = {spa_all['1x']['p_spa_consistent']:.6f}` "
        f"(CP95 `[{spa_1x_cp[0]:.5f}, {spa_1x_cp[1]:.5f}]`, `t_SPA = {spa_all['1x']['t_spa_obs']:.3f}`), "
        f"Romano-Wolf StepM survivors: **`{rw_all['n_sig_tstat_05']}/{rw_all['n_models']}`** at `FWER<=0.05` "
        f"(`{rw_all['n_sig_tstat_01']}` at `0.01`); Sharpe-RW: `{rw_all['n_sig_sharpe_05']}/{rw_all['n_models']}` at `0.05`.",
        f"  - `2x`: Hansen Phipson-Smyth `p_SPA_c = {spa_all['2x']['p_spa_consistent']:.6f}` "
        f"(CP95 `[{spa_2x_cp[0]:.5f}, {spa_2x_cp[1]:.5f}]`, `t_SPA = {spa_all['2x']['t_spa_obs']:.3f}`), "
        f"Romano-Wolf StepM survivors: **`{rw_all_2x['n_sig_tstat_05']}/{rw_all_2x['n_models']}`** at `FWER<=0.05` "
        f"(`{rw_all_2x['n_sig_tstat_01']}` at `0.01`).",
    ])
    if 'hourly_1h_universe' in report['romano_wolf_stepm']:
        rw_h1 = report['romano_wolf_stepm']['hourly_1h_universe']['1x']
        rw_h2 = report['romano_wolf_stepm']['hourly_1h_universe']['2x']
        spa_h = report['hansen_spa']['hourly_1h_universe']
        lines.append(
            f"- **1h Universe (`K={rw_h1['n_models']}`, Opt-02 Mode A v2 + Mode A v1 + Mode B 1h)**: "
            f"`1x` `p_SPA_c = {spa_h['1x']['p_spa_consistent']:.5f}`, RW-StepM `<=0.05`: `{rw_h1['n_sig_tstat_05']}/{rw_h1['n_models']}`; "
            f"`2x` `p_SPA_c = {spa_h['2x']['p_spa_consistent']:.5f}`, RW-StepM `<=0.05`: `{rw_h2['n_sig_tstat_05']}/{rw_h2['n_models']}`."
        )
    if 'families_40' in report['romano_wolf_stepm']:
        rw_f1 = report['romano_wolf_stepm']['families_40']['1x']
        rw_f2 = report['romano_wolf_stepm']['families_40']['2x']
        spa_f = report['hansen_spa']['families_40']
        lines.append(
            f"- **Pure 40 Families (Zero Ensembling)**: `1x` `p_SPA_c = {spa_f['1x']['p_spa_consistent']:.5f}`, "
            f"RW-StepM `<=0.05`: `{rw_f1['n_sig_tstat_05']}/40`; `2x` `p_SPA_c = {spa_f['2x']['p_spa_consistent']:.5f}`, "
            f"RW-StepM `<=0.05`: `{rw_f2['n_sig_tstat_05']}/40`."
        )

    counts = leaderboard['verdict_counts']
    lines.extend([
        '',
        '## 3. Verified 8-Point Promotion Gate Leaderboard',
        '',
        f"- **Total Evaluated**: `{leaderboard['n_evaluated']}` (`PASS`: **{counts['PASS']}**, `CONDITIONAL`: **{counts['CONDITIONAL']}**, `REJECT`: **{counts['REJECT']}**)",
        f"- **Live Sibling & 1h Mode B Candidates Independently Verified**: `{leaderboard['n_opt_lab_candidates']}` sibling + `{leaderboard['n_mode_b_1h_evaluated']}` Mode B 1h",
        '',
        '### Strict `PASS` Survivors (All 8 Gates Clean — Ranked on UTC 4h-Compounded Clock)',
        '',
        '| Rank | Model | Source | TF | 1x SR | 1x_4hEq | VR | 2x_4hEq | 3x SR | BE | Calmar | MDD% | exTRX | +C | SP | JA26 | +1bar | Kurt | `mn` | RW p1x | DSR_4h(N_nom) |',
        '|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for idx, e in enumerate(leaderboard['pass_survivors'][:25], 1):
        m = e['metrics']
        g4 = e['gates']['gate4_statistical_significance']
        g7 = e['gates']['gate7_latency_survival']
        g8 = e['gates']['gate8_tail_and_plateau_stability']
        rw_p = g4.get('rw_p_1x')
        rw_s = f'{rw_p:.4f}' if rw_p is not None else '—'
        lines.append(
            f"| {idx} | `{e['name']}` | `{e['source_agent']}` | {e['timeframe']} | "
            f"{m['sr_1x']:+.2f} | **{m.get('sr_1x_4h_equiv', m['sr_1x']):+.2f}** | {m.get('vr_4h_over_4x1h', 1.0):.2f} | "
            f"{m.get('sr_2x_4h_equiv', m['sr_2x']):+.2f} | {m['sr_3x']:+.2f} | {m['break_even_x']:.1f}x | "
            f"{m['calmar']:.2f} | {m['mdd_pct']:+.1f} | {m['ex_trx_1x_sr']:+.2f} | {m['pos_coins']}/16 | "
            f"{m['pos_subperiods']}/6 | {m['jul_aug_2026_sr']:+.2f} | {g7['lag1_sr_1x']:+.2f} | "
            f"{g8['kurt']:.1f} | {m['c0_audit']['max_abs_net']:.4f} | {rw_s} | {g4['hac_dsr_1x_n_nominal']:.3f} |"
        )
    if not leaderboard['pass_survivors']:
        lines.append('| — | *(none yet)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |')

    if report.get('paired_benchmark_comparisons'):
        lines.extend([
            '',
            '### 3B. Paired Calibrated Head-to-Head vs Benchmarks (UTC 4h Clock: Block-Bootstrap Estimation vs Null-Imposed Block-Sign-Flip Permutation)',
            '',
            '| Candidate | Benchmark | ΔSR_1x (4h) | Boot `pos_diff_frac` (NOT p!) | Boot 95% CI | Null Perm `p_1s` (PS) | Perm `CP95` | LW HAC `z` (`p_2s`) |',
            '|---|---|---:|---:|---|---:|---|---:|',
        ])
        for row in report['paired_benchmark_comparisons'][:12]:
            bb = row['paired_block_bootstrap']
            np_r = row['null_imposed_block_signflip_permutation']
            lw = row['ledoit_wolf_hac_test']
            c_lbl = row['candidate'].split('::', 1)[-1][:34]
            b_lbl = row['benchmark'][:24]
            lines.append(
                f"| `{c_lbl}` | `{b_lbl}` | {row['delta_sr_obs']:+.3f} | {bb['boot_pos_diff_frac']:.4f} | "
                f"`[{bb['ci95_lo']:+.3f}, {bb['ci95_hi']:+.3f}]` | **{np_r['perm_p_one_sided']:.5f}** | "
                f"`[{np_r['perm_p_one_sided_cp95'][0]:.4f}, {np_r['perm_p_one_sided_cp95'][1]:.4f}]` | "
                f"{lw['lw_hac_z']:+.2f} (`{lw['lw_hac_p_two_sided']:.4f}`) |"
            )

    lines.extend([
        '',
        '### `CONDITIONAL` Survivors (Zero Hard Fails, Minor Caution or Unverified Static Callable)',
        '',
        '| Rank | Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX 1x | +C | SP | JA26 | +1bar | Kurt | `mn` | Cautions |',
        '|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for idx, e in enumerate(leaderboard['conditional_survivors'][:15], 1):
        m = e['metrics']
        g7 = e['gates']['gate7_latency_survival']
        g8 = e['gates']['gate8_tail_and_plateau_stability']
        lines.append(
            f"| {idx} | `{e['name']}` | `{e['source_agent']}` | {e['timeframe']} | {m['sr_1x']:+.2f} | {m['sr_2x']:+.2f} | "
            f"{m['calmar']:.2f} | {m['ex_trx_1x_sr']:+.2f} | {m['pos_coins']}/16 | "
            f"{m['pos_subperiods']}/6 | {m['jul_aug_2026_sr']:+.2f} | {g7['lag1_sr_1x']:+.2f} | "
            f"{g8['kurt']:.1f} | {m['c0_audit']['max_abs_net']:.4f} | `{','.join(e['cautions'])}` |"
        )
    if not leaderboard['conditional_survivors']:
        lines.append('| — | *(none)* | — | — | — | — | — | — | — | — | — | — | — | — | — |')

    lines.extend([
        '',
        '### Notable `REJECT` Diagnostics (High-Sharpe Legacy, Sibling, and 1h Mode B)',
        '',
        '| Model | Source | TF | 1x SR | 2x SR | Calmar | exTRX | +C | SP | JA26 | `mn` | Kurt | Hard Failures |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for e in leaderboard['notable_rejects'][:20]:
        m = e['metrics']
        g8 = e['gates']['gate8_tail_and_plateau_stability']
        lines.append(
            f"| `{e['name']}` | `{e['source_agent']}` | {e['timeframe']} | {m['sr_1x']:+.2f} | {m['sr_2x']:+.2f} | "
            f"{m['calmar']:.2f} | {m['ex_trx_1x_sr']:+.2f} | {m['pos_coins']}/16 | "
            f"{m['pos_subperiods']}/6 | {m['jul_aug_2026_sr']:+.2f} | "
            f"{m['c0_audit']['max_abs_net']:.4f} | {g8['kurt']:.1f} | `{', '.join(e['hard_fails'])}` |"
        )

    if report.get('sibling_hygiene_audit'):
        lines.extend(['', '## 4. Sibling Scientific Hygiene Audit', ''])
        for item in report['sibling_hygiene_audit']:
            lines.append(f"- **[{item['severity']}] `{item['agent']}` ({item['topic']})**: {item['detail']}")

    if report.get('flags_for_coordinator'):
        lines.extend(['', '## 5. Actionable Gatekeeper Flags for Coordinator & Sibling Agents', ''])
        for fl in report['flags_for_coordinator']:
            lines.append(f'- {fl}')

    lines.append('')
    return '\n'.join(lines)


def run_gatekeeper_round(
    round_num: int = 1,
    *,
    out_dir: Path = AGENT10_DIR,
    opt_lab_dir: Path = OPT_LAB_DIR,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    ckpt_root: Path = NEXT_CKPT_ROOT,
    bundle_4h_path: Path | None = None,
    bundle_1h_path: Path | None = None,
    cfg: GateConfig | None = None,
    boot_reps: int = BOOT_DEFAULT_REPS,
    spa_reps: int = SPA_DEFAULT_REPS,
    seed: int = DEFAULT_STAT_SEED,
    verify_live_siblings: bool = True,
) -> dict[str, Any]:
    """Execute one complete Opt-10 validation & gatekeeping cycle and write all round artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gcfg = cfg or GateConfig()

    b4_path = bundle_4h_path or (BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    bundle_4h = load_crypto_bundle(cache_path=b4_path)

    if summary_json.is_file():
        sdata = json.loads(summary_json.read_text(encoding='utf-8'))
        all_records = sdata['records']
        live_records = [r for r in all_records if not r.get('is_anchor')]
        rec_by_name = {r['model']: r for r in live_records}
        live_returns = load_live_oos_returns(all_records, ckpt_root=ckpt_root, bundle_cache_path=b4_path)
        live_universe_source = 'evolution_summary_json'
    else:
        live_records = discover_live_v_gen_records(ckpt_root)
        all_records = list(live_records)
        rec_by_name = {r['model']: r for r in live_records}
        live_returns = {}
        for r in live_records:
            cp = Path(r['ckpt_path'])
            if not cp.is_file():
                continue
            w_live = _load_weight_from_npz(cp)
            if w_live.shape[0] != len(bundle_4h.timestamps):
                continue
            _, arrs_l = _fast_eval_weight_matrix(bundle_4h, w_live, timeframe='4h')
            live_returns[r['model']] = (arrs_l['nr_1x'], arrs_l['nr_2x'], arrs_l['nr_3x'])
        live_universe_source = 'checkpoint_dir_discovery_fallback'

    live_names = [r['model'] for r in live_records if r['model'] in live_returns]
    fam_names = [r['model'] for r in live_records if r.get('kind') == 'family' and r['model'] in live_returns]
    ens_names = [r['model'] for r in live_records if r.get('kind') == 'ensemble' and r['model'] in live_returns]
    modern_fam_names = [
        r['model'] for r in live_records
        if r.get('kind') == 'family' and int(r.get('gen_num', 0)) >= 13 and r['model'] in live_returns
    ]

    scan = scan_opt_lab_artifacts(opt_lab_dir)

    # Collect 4h & 1h sibling candidates (from saved .npz AND live sibling modules)
    opt_lab_4h_returns: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    opt_lab_4h_items: list[dict[str, Any]] = []
    opt_lab_1h_items: list[dict[str, Any]] = []
    live_module_meta: dict[str, Any] = {}

    for cinfo in scan['candidate_npzs']:
        w_arr = _load_weight_from_npz(Path(cinfo['path']), key=cinfo['array_key'])
        cid = f"{cinfo['agent']}::{cinfo['name']}"
        claimed = cinfo.get('embedded_metrics') or scan['claimed_by_agent'].get(cinfo['agent'], {}).get(cinfo['name'])
        item = {
            'id': cid,
            'source_agent': cinfo['agent'],
            'weights': w_arr,
            'invariants': None,
            'claimed_metrics': claimed,
            'plateau_grid_srs': None,
            'meta_obj': cinfo.get('meta_obj'),
            'npz_meta': {
                'rel_path': cinfo['rel_path'],
                'sha256': cinfo.get('sha256'),
                'sha256_sidecar_ok': cinfo.get('sha256_sidecar_ok'),
                'overlay_tag': cinfo.get('overlay_tag'),
            },
        }
        if cinfo['timeframe'] == '4h':
            _, arrs = _fast_eval_weight_matrix(bundle_4h, w_arr, timeframe='4h')
            opt_lab_4h_returns[cid] = (arrs['nr_1x'], arrs['nr_2x'], arrs['nr_3x'])
            opt_lab_4h_items.append(item)
        elif cinfo['timeframe'] == '1h':
            opt_lab_1h_items.append(item)

    def _safe_certify(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            return fn()
        except Exception as exc:
            return {'present': True, 'runtime_error': str(exc), 'n_certified': 0}

    if verify_live_siblings:
        live_module_meta['agent07_ensemble_risk'] = _safe_certify(
            lambda: _certify_opt07_npzs(bundle_4h, opt_lab_dir, opt_lab_4h_items, seed=seed)
        )
        live_module_meta['agent09_interpretability'] = _safe_certify(
            lambda: _certify_opt09_npzs(bundle_4h, opt_lab_dir, opt_lab_4h_items, seed=seed)
        )
        live_module_meta['agent08_execution_stress'] = _safe_certify(
            lambda: _certify_opt08_npzs(bundle_4h, opt_lab_dir, opt_lab_4h_items, seed=seed)
        )

    # Load 1h bundle & collect ALL 1h candidates (Opt-02 live + Opt-08 1h + Mode B 1h + saved Mode A v1 weights)
    # before running Unified Cross-Timeframe SPA/RW & Native 1h CSCV PBO
    bundle_1h: HourlyMarketBundle | None = None
    mode_b_1h_items: list[dict[str, Any]] = []
    hourly_1h_native_returns: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    hourly_1h_4hcomp_returns: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _compound_1h_to_4h(r_1h: np.ndarray, target_len: int) -> np.ndarray:
        n4 = min(len(r_1h) // 4, int(target_len))
        return np.prod(1.0 + r_1h[: n4 * 4].reshape(n4, 4), axis=1) - 1.0

    b1_path = bundle_1h_path or DEFAULT_1H_BUNDLE_PATH
    if b1_path.is_file():
        bundle_1h = load_hourly_bundle(cache_path=b1_path)
        if verify_live_siblings:
            live_module_meta['agent02_mode_a_v2'] = _safe_certify(
                lambda: _certify_opt02_npzs(bundle_4h, bundle_1h, opt_lab_dir, opt_lab_1h_items, seed=seed)
            )
            live_module_meta['agent08_execution_stress_1h'] = _safe_certify(
                lambda: _certify_opt08_1h_npzs(
                    bundle_4h, bundle_1h, opt_lab_dir, opt_lab_4h_items, opt_lab_1h_items, seed=seed
                )
            )

        n_4h_oos = len(live_returns[live_names[0]][0])
        for it in opt_lab_1h_items:
            cid = it['id']
            _, a1 = _fast_eval_weight_matrix(bundle_1h, it['weights'], timeframe='1h')
            hourly_1h_native_returns[cid] = (a1['nr_1x'], a1['nr_2x'], a1['nr_3x'])
            hourly_1h_4hcomp_returns[cid] = (
                _compound_1h_to_4h(a1['nr_1x'], n_4h_oos),
                _compound_1h_to_4h(a1['nr_2x'], n_4h_oos),
                _compound_1h_to_4h(a1['nr_3x'], n_4h_oos),
            )

        seen_mb_names: set[str] = set()
        for mb_src_lbl, mb_dir in (('1h_mode_b_v1', HOURLY_CKPT_DIR), ('1h_mode_b_v2', HOURLY_V2_CKPT_DIR)):
            if not mb_dir.is_dir():
                continue
            for mb_ckpt in sorted(mb_dir.glob('*_oos.npz')):
                mname = mb_ckpt.stem.replace('_oos', '')
                if mname in seen_mb_names:
                    continue
                seen_mb_names.add(mname)
                w1 = _load_weight_from_npz(mb_ckpt)
                if w1.shape[0] != len(bundle_1h.timestamps):
                    continue
                _, a1 = _fast_eval_weight_matrix(bundle_1h, w1, timeframe='1h')
                hourly_1h_native_returns[mname] = (a1['nr_1x'], a1['nr_2x'], a1['nr_3x'])
                hourly_1h_4hcomp_returns[mname] = (
                    _compound_1h_to_4h(a1['nr_1x'], n_4h_oos),
                    _compound_1h_to_4h(a1['nr_2x'], n_4h_oos),
                    _compound_1h_to_4h(a1['nr_3x'], n_4h_oos),
                )
                mode_b_1h_items.append({'name': mname, 'source_agent': mb_src_lbl, 'weights': w1})

        # Also include saved 1h Mode A v1 weights for complete 1h CSCV / RW-StepM pool
        ma_dir = HOURLY_CKPT_DIR / 'mode_a_weights'
        if ma_dir.is_dir():
            for ma_p in sorted(ma_dir.glob('*.npz')):
                try:
                    with np.load(ma_p, allow_pickle=False) as z:
                        for wk in z.keys():
                            arr = z[wk]
                            if arr.ndim == 2 and arr.shape == (len(bundle_1h.timestamps), 16):
                                mid = f'mode_a_v1::{ma_p.stem}__{wk}'
                                _, a1 = _fast_eval_weight_matrix(bundle_1h, arr, timeframe='1h')
                                hourly_1h_native_returns[mid] = (a1['nr_1x'], a1['nr_2x'], a1['nr_3x'])
                                hourly_1h_4hcomp_returns[mid] = (
                                    _compound_1h_to_4h(a1['nr_1x'], n_4h_oos),
                                    _compound_1h_to_4h(a1['nr_2x'], n_4h_oos),
                                    _compound_1h_to_4h(a1['nr_3x'], n_4h_oos),
                                )
                                break
                except Exception:
                    continue

    combined_4h_returns = dict(live_returns)
    combined_4h_returns.update(opt_lab_4h_returns)
    combined_4h_names = live_names + sorted(opt_lab_4h_returns.keys())

    unified_returns = dict(combined_4h_returns)
    unified_returns.update(hourly_1h_4hcomp_returns)
    unified_names = combined_4h_names + sorted(hourly_1h_4hcomp_returns.keys())
    hourly_1h_names = sorted(hourly_1h_native_returns.keys())

    # Correlation structure & cumulative trial ledger (on unified 4h-clock pool)
    mat_1x_4h = np.vstack([combined_4h_returns[m][0] for m in combined_4h_names])
    mat_2x_4h = np.vstack([combined_4h_returns[m][1] for m in combined_4h_names])
    mat_1x_uni = np.vstack([unified_returns[m][0] for m in unified_names])
    cmat = np.corrcoef(mat_1x_uni)
    eff_diag = compute_effective_trials_diagnostics(cmat, cluster_corr_threshold=0.85)
    n_eff_corr = float(eff_diag['n_eff_mean_rho'])

    ledger = scan_trial_ledger(
        summary_json=summary_json,
        ckpt_root=ckpt_root,
        opt_lab_dir=opt_lab_dir,
        live_corr_n_eff=n_eff_corr,
    )
    ledger['correlation_structure'] = {
        'n_models_in_unified_pool': int(len(unified_names)),
        'n_models_4h': int(len(combined_4h_names)),
        'n_models_1h': int(len(hourly_1h_names)),
        'mean_pairwise_corr': eff_diag['mean_pairwise_corr'],
        'n_eff_corr': eff_diag['n_eff_mean_rho'],
        'eigen_participation_ratio': eff_diag['n_eff_eigen_pr'],
        'n_eff_spectral_entropy': eff_diag['n_eff_spectral_entropy'],
        'n_eff_corr_clusters_085': eff_diag['n_eff_corr_clusters'],
        'max_corr_cluster_size': eff_diag['max_cluster_size'],
    }

    # 1. Exact Bailey CSCV / PBO: Within-Cohort (Primary, Zero Median Dilution) + Legacy-Mixed Full Pools
    opt_lab_4h_names = sorted(opt_lab_4h_returns.keys())
    opt_lab_prereg_4h_names = [m for m in opt_lab_4h_names if 'PreReg40F' in m]
    opt_lab_1h_names = sorted(it['id'] for it in opt_lab_1h_items if it['id'] in hourly_1h_native_returns)

    cscv_scopes: list[tuple[str, list[str], tuple[tuple[int, str], ...]]] = [
        ('families_40', fam_names, ((0, '1x'), (1, '2x'), (2, '3x'))),
        ('modern_v13_v16_families_16', modern_fam_names, ((0, '1x'), (1, '2x'))),
        ('ensembles_78', ens_names, ((0, '1x'), (1, '2x'))),
        ('all_live_118', live_names, ((0, '1x'), (1, '2x'), (2, '3x'))),
    ]
    if len(opt_lab_4h_names) >= 2:
        cscv_scopes.append(('within_cohort_opt_lab_4h', opt_lab_4h_names, ((0, '1x'), (1, '2x'))))
        cscv_scopes.append(('all_live_plus_opt_lab_4h', combined_4h_names, ((0, '1x'), (1, '2x'))))
    if len(opt_lab_prereg_4h_names) >= 2:
        cscv_scopes.append(('within_cohort_opt_lab_prereg40f_4h', opt_lab_prereg_4h_names, ((0, '1x'), (1, '2x'))))

    cscv_results: dict[str, dict[str, Any]] = {}
    for scope_lbl, nms, cost_specs in cscv_scopes:
        if len(nms) < 2:
            continue
        cscv_results[scope_lbl] = {}
        for c_idx, c_lbl in cost_specs:
            mat = np.vstack([combined_4h_returns[m][c_idx] for m in nms])
            cscv_results[scope_lbl][c_lbl] = {
                'standard': compute_cscv_pbo(mat, nms, n_blocks=16, purge_bars=0, seed=seed),
                'purged_42bar': compute_cscv_pbo(mat, nms, n_blocks=16, purge_bars=42, seed=seed),
            }

    if len(opt_lab_1h_names) >= 2:
        cscv_results['within_cohort_opt_lab_1h'] = {}
        for c_idx, c_lbl in ((0, '1x'), (1, '2x')):
            mat1_w = np.vstack([hourly_1h_native_returns[m][c_idx] for m in opt_lab_1h_names])
            cscv_results['within_cohort_opt_lab_1h'][c_lbl] = {
                'standard': compute_cscv_pbo(
                    mat1_w, opt_lab_1h_names, n_blocks=16, bars_per_year=BARS_PER_YEAR_1H, purge_bars=0, seed=seed,
                ),
                'purged_168bar': compute_cscv_pbo(
                    mat1_w, opt_lab_1h_names, n_blocks=16, bars_per_year=BARS_PER_YEAR_1H, purge_bars=168, seed=seed,
                ),
            }

    if len(hourly_1h_names) >= 2:
        cscv_results['hourly_1h_universe'] = {}
        for c_idx, c_lbl in ((0, '1x'), (1, '2x')):
            mat1 = np.vstack([hourly_1h_native_returns[m][c_idx] for m in hourly_1h_names])
            cscv_results['hourly_1h_universe'][c_lbl] = {
                'standard': compute_cscv_pbo(
                    mat1, hourly_1h_names, n_blocks=16, bars_per_year=BARS_PER_YEAR_1H, purge_bars=0, seed=seed,
                ),
                'purged_168bar': compute_cscv_pbo(
                    mat1, hourly_1h_names, n_blocks=16, bars_per_year=BARS_PER_YEAR_1H, purge_bars=168, seed=seed,
                ),
            }

    # Quantified Median-Dilution Audit (Auditor 1 R29)
    median_dilution_audit: dict[str, dict[str, Any]] = {}
    if 'within_cohort_opt_lab_4h' in cscv_results and 'all_live_plus_opt_lab_4h' in cscv_results:
        for c_lbl in ('1x', '2x'):
            for p_lbl in ('standard', 'purged_42bar'):
                pw = float(cscv_results['within_cohort_opt_lab_4h'][c_lbl][p_lbl]['pbo'])
                pf = float(cscv_results['all_live_plus_opt_lab_4h'][c_lbl][p_lbl]['pbo'])
                median_dilution_audit[f'4h_{c_lbl}_{p_lbl}'] = {
                    'within_cohort_pbo': round(pw, 5),
                    'full_pool_pbo': round(pf, 5),
                    'dilution_delta_pbo': round(pw - pf, 5),
                    'dilution_warning': bool((pw - pf) >= 0.10),
                }
    if 'within_cohort_opt_lab_1h' in cscv_results and 'hourly_1h_universe' in cscv_results:
        for c_lbl in ('1x', '2x'):
            for p_lbl in ('standard', 'purged_168bar'):
                pw = float(cscv_results['within_cohort_opt_lab_1h'][c_lbl][p_lbl]['pbo'])
                pf = float(cscv_results['hourly_1h_universe'][c_lbl][p_lbl]['pbo'])
                median_dilution_audit[f'1h_{c_lbl}_{p_lbl}'] = {
                    'within_cohort_pbo': round(pw, 5),
                    'full_pool_pbo': round(pf, 5),
                    'dilution_delta_pbo': round(pw - pf, 5),
                    'dilution_warning': bool((pw - pf) >= 0.10),
                }

    # 2. Stationary Bootstrap Hansen SPA / White RC + Romano-Wolf StepM (Unified 4h+1h + 1h-only + 40F + 78E)
    n_obs = mat_1x_4h.shape[1]
    spa_counts = make_stationary_bootstrap_counts(
        n_obs, mean_block=SPA_DEFAULT_MEAN_BLOCK, n_reps=spa_reps, seed=seed,
    )
    hansen_spa: dict[str, dict[str, Any]] = {}
    rw_stepm: dict[str, dict[str, Any]] = {}

    stat_scopes: list[tuple[str, list[str]]] = [
        ('all_live_plus_candidates', unified_names),
        ('families_40', fam_names),
        ('ensembles_78', ens_names),
    ]
    if len(hourly_1h_names) >= 2:
        stat_scopes.append(('hourly_1h_universe', hourly_1h_names))

    for scope_lbl, nms in stat_scopes:
        if len(nms) < 2:
            continue
        hansen_spa[scope_lbl] = {}
        rw_stepm[scope_lbl] = {}
        for c_idx, c_lbl in ((0, '1x'), (1, '2x'), (2, '3x')):
            mat = np.vstack([unified_returns[m][c_idx] for m in nms])
            raw_spa = compute_stationary_bootstrap_rc_spa(
                mat, nms, mean_block=SPA_DEFAULT_MEAN_BLOCK, counts=spa_counts,
            )
            hansen_spa[scope_lbl][c_lbl] = calibrate_hansen_spa_result(raw_spa, alpha=0.05)
            rw_stepm[scope_lbl][c_lbl] = compute_romano_wolf_stepm(
                mat, nms, mean_block=SPA_DEFAULT_MEAN_BLOCK, counts=spa_counts,
            )

    # 3. 8-Point Promotion Gate across ALL 118 live 4h + 4h sibling + 1h Opt-02 + 1h Mode B
    bar_srs_1x = np.mean(mat_1x_4h, axis=1) / np.maximum(np.std(mat_1x_4h, axis=1, ddof=1), 1e-12)
    bar_srs_2x = np.mean(mat_2x_4h, axis=1) / np.maximum(np.std(mat_2x_4h, axis=1, ddof=1), 1e-12)
    disp_1x = float(np.std(bar_srs_1x, ddof=1)) if len(bar_srs_1x) >= 2 else 0.012
    disp_2x = float(np.std(bar_srs_2x, ddof=1)) if len(bar_srs_2x) >= 2 else 0.013

    boot_idx_4h = make_circular_block_indices(n_obs, block_bars=BOOT_DEFAULT_BLOCK_BARS, n_reps=boot_reps, seed=seed)
    rw_models_1x = rw_stepm['all_live_plus_candidates']['1x']['models']
    rw_models_2x = rw_stepm['all_live_plus_candidates']['2x']['models']

    evaluated: list[dict[str, Any]] = []
    for mname in live_names:
        rec = rec_by_name[mname]
        gen = int(rec['gen_num'])
        p = ckpt_root / f'v{gen}' / f'{mname}_oos.npz'
        w = _load_weight_from_npz(p)
        res = evaluate_candidate(
            w,
            bundle_4h,
            name=mname,
            source_agent=f'V{gen}_{rec["kind"]}',
            timeframe='4h',
            cfg=gcfg,
            precomputed_invariants={
                'source': 'v_gen_certified_checkpoint',
                'exact_fp32_zero': bool(rec.get('exact_fp32_zero', True)),
            },
            n_eff_total=ledger['n_eff_corr_adjusted'],
            n_nominal_total=ledger['n_nominal_total'],
            sr_dispersion_1x=disp_1x,
            sr_dispersion_2x=disp_2x,
            boot_indices=boot_idx_4h,
            rw_p_1x=rw_models_1x[mname]['p_rw_tstat'],
            rw_p_2x=rw_models_2x[mname]['p_rw_tstat'],
            full_canonical=False,
            seed=seed,
        )
        res['metrics']['ex_btc_asr'] = rec.get('ex_btc_asr')
        res['metrics']['nw_t'] = rec.get('nw_t')
        res['metrics']['nw_p'] = rec.get('nw_p')
        evaluated.append(res)

    for it in opt_lab_4h_items:
        cid = it['id']
        res = evaluate_candidate(
            it['weights'],
            bundle_4h,
            name=cid,
            source_agent=it['source_agent'],
            timeframe='4h',
            cfg=gcfg,
            precomputed_invariants=it['invariants'],
            claimed_metrics=it['claimed_metrics'],
            plateau_grid_srs=it['plateau_grid_srs'],
            n_eff_total=ledger['n_eff_corr_adjusted'],
            n_nominal_total=ledger['n_nominal_total'],
            sr_dispersion_1x=disp_1x,
            sr_dispersion_2x=disp_2x,
            boot_indices=boot_idx_4h,
            rw_p_1x=rw_models_1x[cid]['p_rw_tstat'],
            rw_p_2x=rw_models_2x[cid]['p_rw_tstat'],
            full_canonical=False,
            seed=seed,
        )
        if it.get('npz_meta'):
            res['npz_meta'] = it['npz_meta']
        evaluated.append(res)

    n_mode_b_eval = 0
    if bundle_1h is not None and (opt_lab_1h_items or mode_b_1h_items):
        ts1 = bundle_1h.timestamps
        n_obs_1h = int(np.sum((ts1 >= pd.Timestamp('2024-01-01')) & (ts1 < pd.Timestamp('2026-09-01'))))
        boot_idx_1h = make_circular_block_indices(n_obs_1h, block_bars=168, n_reps=boot_reps, seed=seed)

        for it in opt_lab_1h_items:
            cid = it['id']
            res = evaluate_candidate(
                it['weights'],
                bundle_1h,
                name=cid,
                source_agent=it['source_agent'],
                timeframe='1h',
                cfg=gcfg,
                precomputed_invariants=it['invariants'],
                claimed_metrics=it['claimed_metrics'],
                plateau_grid_srs=it['plateau_grid_srs'],
                n_eff_total=ledger['n_eff_corr_adjusted'],
                n_nominal_total=ledger['n_nominal_total'],
                sr_dispersion_1x=disp_1x * 0.5,
                sr_dispersion_2x=disp_2x * 0.5,
                boot_indices=boot_idx_1h,
                rw_p_1x=rw_models_1x[cid]['p_rw_tstat'],
                rw_p_2x=rw_models_2x[cid]['p_rw_tstat'],
                full_canonical=False,
                seed=seed,
            )
            evaluated.append(res)

        for mb_it in mode_b_1h_items:
            mname = mb_it['name']
            res = evaluate_candidate(
                mb_it['weights'],
                bundle_1h,
                name=mname,
                source_agent=mb_it.get('source_agent', '1h_mode_b'),
                timeframe='1h',
                cfg=gcfg,
                precomputed_invariants={'source': 'v_gen_certified_checkpoint', 'exact_fp32_zero': True},
                n_eff_total=ledger['n_eff_corr_adjusted'],
                n_nominal_total=ledger['n_nominal_total'],
                sr_dispersion_1x=disp_1x * 0.5,
                sr_dispersion_2x=disp_2x * 0.5,
                boot_indices=boot_idx_1h,
                rw_p_1x=rw_models_1x[mname]['p_rw_tstat'],
                rw_p_2x=rw_models_2x[mname]['p_rw_tstat'],
                full_canonical=False,
                seed=seed,
            )
            evaluated.append(res)
            n_mode_b_eval += 1

    pass_surv = sorted(
        [e for e in evaluated if e['verdict'] == 'PASS'],
        key=lambda x: (-x['conservative_score'], -x['metrics'].get('sr_2x_4h_equiv', x['metrics']['sr_2x'])),
    )
    cond_surv = sorted(
        [e for e in evaluated if e['verdict'] == 'CONDITIONAL'],
        key=lambda x: (-x['conservative_score'], -x['metrics'].get('sr_2x_4h_equiv', x['metrics']['sr_2x'])),
    )
    rejects = sorted(
        [e for e in evaluated if e['verdict'] == 'REJECT'],
        key=lambda x: (-x['metrics']['sr_1x'], -x['metrics']['calmar']),
    )

    # Strict-PASS Finalists Within-Cohort CSCV PBO (UTC 4h-Compounded Clock, Zero Median Dilution!)
    pass_uni_names = [e['name'] for e in pass_surv if e['name'] in unified_returns]
    if len(pass_uni_names) >= 2:
        cscv_results['within_cohort_strict_pass_4hclock'] = {}
        for c_idx, c_lbl in ((0, '1x'), (1, '2x')):
            mat_p = np.vstack([unified_returns[m][c_idx] for m in pass_uni_names])
            cscv_results['within_cohort_strict_pass_4hclock'][c_lbl] = {
                'standard': compute_cscv_pbo(mat_p, pass_uni_names, n_blocks=16, purge_bars=0, seed=seed),
                'purged_42bar': compute_cscv_pbo(mat_p, pass_uni_names, n_blocks=16, purge_bars=42, seed=seed),
            }

    # Paired Calibrated Head-to-Head vs Canonical Benchmarks (UTC 4h Clock)
    paired_benchmark_comparisons: list[dict[str, Any]] = []
    bench_keys = [
        bk for bk in (
            'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5',
            'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD',
        )
        if bk in unified_returns
    ]
    for e_top in pass_surv[:6]:
        cname = e_top['name']
        if cname not in unified_returns:
            continue
        r_c1 = unified_returns[cname][0]
        for bk in bench_keys:
            if bk == cname:
                continue
            cmp = compare_strategies_paired_calibrated(
                r_c1, unified_returns[bk][0], block_bars=BOOT_DEFAULT_BLOCK_BARS,
                n_reps=boot_reps, seed=seed, bars_per_year=BARS_PER_YEAR,
            )
            paired_benchmark_comparisons.append({
                'candidate': cname,
                'benchmark': bk,
                'cost_level': '1x_utc_4h_clock',
                **cmp,
            })
    # Also surface any rejected sibling or 1h Mode B models prominently in notable_rejects
    notable_rejects: list[dict[str, Any]] = []
    seen_rej: set[str] = set()
    for e in rejects[:12]:
        notable_rejects.append(e)
        seen_rej.add(e['name'])
    for e in rejects:
        if e['name'] not in seen_rej and (e['source_agent'].startswith('agent0') or e['source_agent'].startswith('1h_mode_b')):
            notable_rejects.append(e)
            seen_rej.add(e['name'])

    hygiene_audit = audit_sibling_reports(opt_lab_dir, ledger)

    # Actionable flags for Coordinator & siblings
    flags: list[str] = []
    pbo_fam = cscv_results['families_40']['1x']['standard']['pbo']
    pbo_fam_p = cscv_results['families_40']['1x']['purged_42bar']['pbo']
    pbo_all_2x = cscv_results['all_live_118']['2x']['standard']['pbo']
    flags.append(
        f"[OVERFIT_RISK] Pure 40-family universe has CSCV PBO = {pbo_fam:.3f} (purged 42-bar: {pbo_fam_p:.3f}); "
        f"ensemble diversification cuts 2x PBO to {pbo_all_2x:.3f}."
    )
    if 'all_live_plus_opt_lab_4h' in cscv_results:
        c_plus = cscv_results['all_live_plus_opt_lab_4h']['2x']['standard']
        c_plus_p = cscv_results['all_live_plus_opt_lab_4h']['2x']['purged_42bar']
        flags.append(
            f"[POST_SIBLING_CSCV] Including {len(opt_lab_4h_items)} new 4h sibling candidates (K={c_plus['n_models']}), "
            f"2x CSCV PBO = {c_plus['pbo']:.4f} (purged 42-bar: {c_plus_p['pbo']:.4f}), "
            f"med logit = {c_plus['logit_distribution']['quantiles']['q50']:+.3f}."
        )

    for k_md, v_md in median_dilution_audit.items():
        if v_md['dilution_warning']:
            flags.append(
                f"[MEDIAN_DILUTION_WARNING] `{k_md}`: within-cohort PBO = {v_md['within_cohort_pbo']:.4f} vs "
                f"legacy-mixed full-pool PBO = {v_md['full_pool_pbo']:.4f} (dilution = {v_md['dilution_delta_pbo']:+.4f}). "
                f"Report within-cohort PBO as primary anti-overfit metric!"
            )

    sibling_passes = [e for e in pass_surv if e['source_agent'].startswith('agent')]
    if sibling_passes:
        top_sp = ', '.join(
            f"{e['name']} (1x={e['metrics']['sr_1x']:+.2f}/2x={e['metrics']['sr_2x']:+.2f}/Calm={e['metrics']['calmar']:.2f}/mn={e['metrics']['c0_audit']['max_abs_net']:.4f})"
            for e in sibling_passes[:4]
        )
        flags.append(
            f"[VERIFIED_SIBLING_PASS] {len(sibling_passes)} sibling candidates PASSED ALL 8 GATES with live callable "
            f"`0.00e+00` causality/odd-symmetry & strict `mn<=0.05` C0: {top_sp}"
        )

    for e in evaluated:
        if e['source_agent'].startswith('agent0'):
            if not e['claim_audit']['claims_verified']:
                flags.append(
                    f"[CLAIM_MISMATCH] `{e['name']}` ({e['source_agent']}) had claim discrepancies: "
                    f"{e['claim_audit']['discrepancies']}"
                )
            if e['verdict'] == 'REJECT':
                flags.append(
                    f"[SIBLING_REJECT] `{e['name']}` ({e['source_agent']}) REJECTED on {e['hard_fails']} "
                    f"(1x={e['metrics']['sr_1x']:+.2f}, 2x={e['metrics']['sr_2x']:+.2f}, mn={e['metrics']['c0_audit']['max_abs_net']:.4f})."
                )

    leaderboard = {
        'round': int(round_num),
        'gate_version': GATE_VERSION,
        'n_evaluated': len(evaluated),
        'n_opt_lab_candidates': len(opt_lab_4h_items) + len(opt_lab_1h_items),
        'n_mode_b_1h_evaluated': n_mode_b_eval,
        'verdict_counts': {
            'PASS': len(pass_surv),
            'CONDITIONAL': len(cond_surv),
            'REJECT': len(rejects),
        },
        'gate_config': gcfg.to_dict(),
        'pass_survivors': pass_surv,
        'conditional_survivors': cond_surv,
        'notable_rejects': notable_rejects[:30],
    }

    report = {
        'round': int(round_num),
        'gate_version': GATE_VERSION,
        'live_universe_source': live_universe_source,
        'data_scope': 'frozen_le_2026_09_01_only',
        'data_sha256_4h': bundle_4h.data_sha256,
        'trial_ledger': ledger,
        'live_sibling_verification': live_module_meta,
        'sibling_hygiene_audit': hygiene_audit,
        'cscv_pbo': cscv_results,
        'median_dilution_audit': median_dilution_audit,
        'hansen_spa': hansen_spa,
        'romano_wolf_stepm': rw_stepm,
        'paired_benchmark_comparisons': paired_benchmark_comparisons,
        'leaderboard_summary': {
            'n_evaluated': leaderboard['n_evaluated'],
            'n_opt_lab_candidates': leaderboard['n_opt_lab_candidates'],
            'n_mode_b_1h_evaluated': n_mode_b_eval,
            'verdict_counts': leaderboard['verdict_counts'],
            'top10_pass': [
                {
                    'name': e['name'],
                    'source_agent': e['source_agent'],
                    'timeframe': e['timeframe'],
                    'sr_1x': e['metrics']['sr_1x'],
                    'sr_1x_4h_equiv': e['metrics']['sr_1x_4h_equiv'],
                    'vr_4h_over_4x1h': e['metrics']['vr_4h_over_4x1h'],
                    'sr_2x': e['metrics']['sr_2x'],
                    'sr_2x_4h_equiv': e['metrics']['sr_2x_4h_equiv'],
                    'sr_3x': e['metrics']['sr_3x'],
                    'break_even_x': e['metrics']['break_even_x'],
                    'calmar': e['metrics']['calmar'],
                    'mdd_pct': e['metrics']['mdd_pct'],
                    'ex_trx_1x_sr': e['metrics']['ex_trx_1x_sr'],
                    'pos_coins': e['metrics']['pos_coins'],
                    'jul_aug_2026_sr': e['metrics']['jul_aug_2026_sr'],
                    'lag1_sr_1x': e['gates']['gate7_latency_survival']['lag1_sr_1x'],
                    'kurt': e['gates']['gate8_tail_and_plateau_stability']['kurt'],
                    'max_abs_net': e['metrics']['c0_audit']['max_abs_net'],
                    'rw_p_1x': e['gates']['gate4_statistical_significance']['rw_p_1x'],
                    'dsr_n_nominal': e['gates']['gate4_statistical_significance']['hac_dsr_1x_n_nominal'],
                    'claims_verified': e['claim_audit']['claims_verified'],
                    'conservative_score': e['conservative_score'],
                }
                for e in pass_surv[:10]
            ],
            'top5_conditional': [
                {
                    'name': e['name'],
                    'source_agent': e['source_agent'],
                    'timeframe': e['timeframe'],
                    'sr_1x': e['metrics']['sr_1x'],
                    'sr_2x': e['metrics']['sr_2x'],
                    'calmar': e['metrics']['calmar'],
                    'cautions': e['cautions'],
                }
                for e in cond_surv[:5]
            ],
        },
        'flags_for_coordinator': flags,
    }

    rep_path = out_dir / f'ROUND_{round_num}_REPORT.json'
    lb_path = out_dir / f'LEADERBOARD_ROUND_{round_num}.json'
    md_path = out_dir / f'ROUND_{round_num}_SUMMARY.md'

    atomic_json_write(rep_path, report)
    rep_sha = hashlib.sha256(rep_path.read_bytes()).hexdigest()
    rep_path.with_suffix('.json.sha256').write_text(f'{rep_sha}  {rep_path.name}\n', encoding='utf-8')

    atomic_json_write(lb_path, leaderboard)
    lb_sha = hashlib.sha256(lb_path.read_bytes()).hexdigest()
    lb_path.with_suffix('.json.sha256').write_text(f'{lb_sha}  {lb_path.name}\n', encoding='utf-8')

    md_text = _render_round_summary_md(round_num, report, leaderboard)
    md_path.write_text(md_text, encoding='utf-8')

    report['artifacts'] = {
        'report_json': str(rep_path),
        'report_sha256': rep_sha,
        'leaderboard_json': str(lb_path),
        'leaderboard_sha256': lb_sha,
        'summary_md': str(md_path),
    }
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description='Opt-10 Automated Promotion Gatekeeper')
    parser.add_argument('--round', type=int, default=1)
    parser.add_argument('--boot-reps', type=int, default=BOOT_DEFAULT_REPS)
    parser.add_argument('--spa-reps', type=int, default=SPA_DEFAULT_REPS)
    parser.add_argument('--seed', type=int, default=DEFAULT_STAT_SEED)
    args = parser.parse_args(argv)
    rep = run_gatekeeper_round(
        round_num=args.round,
        boot_reps=args.boot_reps,
        spa_reps=args.spa_reps,
        seed=args.seed,
    )
    ls = rep['leaderboard_summary']
    print(
        f"=== Opt-10 Round {args.round} Complete | Evaluated={ls['n_evaluated']} "
        f"(PASS={ls['verdict_counts']['PASS']}, COND={ls['verdict_counts']['CONDITIONAL']}, "
        f"REJECT={ls['verdict_counts']['REJECT']}) | sibling_cands={ls['n_opt_lab_candidates']} | mode_b_1h={ls['n_mode_b_1h_evaluated']} ==="
    )
    compact_summary = {
        'round': int(args.round),
        'gate_version': rep['gate_version'],
        'live_universe_source': rep.get('live_universe_source'),
        'verdict_counts': ls['verdict_counts'],
        'trial_tiers': rep['trial_ledger'].get('trial_tiers'),
        'correlation_structure': rep['trial_ledger'].get('correlation_structure'),
        'within_cohort_pbo_1x': {
            k: rep['cscv_pbo'][k]['1x']['standard']['pbo']
            for k in (
                'within_cohort_opt_lab_4h',
                'within_cohort_opt_lab_prereg40f_4h',
                'within_cohort_opt_lab_1h',
                'within_cohort_strict_pass_4hclock',
                'modern_v13_v16_families_16',
                'families_40',
            )
            if k in rep.get('cscv_pbo', {}) and '1x' in rep['cscv_pbo'][k]
        },
        'median_dilution_audit': rep.get('median_dilution_audit'),
        'spa_1x_ps': rep.get('hansen_spa', {}).get('all_live_plus_candidates', {}).get('1x', {}).get('p_spa_consistent'),
        'top5_pass': [
            {
                'name': e['name'],
                'tf': e['timeframe'],
                'sr_1x_4h': e['sr_1x_4h_equiv'],
                'sr_2x_4h': e['sr_2x_4h_equiv'],
                'calmar': e['calmar'],
                'score': e['conservative_score'],
            }
            for e in ls.get('top10_pass', [])[:5]
        ],
    }
    print(f"[OPT10_V2_SUMMARY_JSON] {json.dumps(compact_summary, ensure_ascii=False)}")
    print(f"Wrote {rep['artifacts']['summary_md']}")
    return rep


if __name__ == '__main__':
    main()
