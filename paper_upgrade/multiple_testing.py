"""Multiple-testing & data-snooping correction suite (PSR, DSR, WRC, Hansen SPA, MCS).

Implements standard econometric tests for evaluating strategy families under multiple
comparisons:
  - Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR)
    (Bailey & Lopez de Prado, 2014, Journal of Portfolio Management)
  - White's Reality Check (WRC) (White, 2000, Econometrica)
  - Hansen's Superior Predictive Ability (SPA) test (Hansen, 2005, JBES)
  - Model Confidence Set (MCS) via T_max elimination (Hansen, Lunde & Nason, 2011, Econometrica)

All resampling procedures use the Politis & Romano (1994) stationary block bootstrap
with fixed random seeds for strict reproducibility.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from paper_upgrade import DEFAULT_SEED, OUT_DIR, ROOT

EULER_GAMMA = 0.5772156649015329


def _clean_returns(arr: np.ndarray | pd.Series) -> np.ndarray:
    x = np.asarray(arr, dtype=float).ravel()
    return x[np.isfinite(x)]


def sharpe_moments(returns: np.ndarray | pd.Series, periods_per_year: float = 365.0) -> dict:
    """Compute annualized Sharpe, per-step Sharpe, skewness, kurtosis, and non-normal SE."""
    r = _clean_returns(returns)
    n = len(r)
    if n < 5:
        return {
            'n': n, 'sr_step': np.nan, 'sr_ann': np.nan,
            'skew': np.nan, 'kurt': np.nan, 'sr_step_se': np.nan, 'sr_ann_se': np.nan,
        }
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {
            'n': n, 'sr_step': 0.0, 'sr_ann': 0.0,
            'skew': 0.0, 'kurt': 3.0, 'sr_step_se': np.nan, 'sr_ann_se': np.nan,
        }
    sr_step = mu / sd
    sr_ann = sr_step * math.sqrt(periods_per_year)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (normal = 3)
    # Bailey & Lopez de Prado (2014) Eq. (2) non-normal variance of Sharpe ratio estimator
    var_num = max(1e-12, 1.0 - skew * sr_step + ((kurt - 1.0) / 4.0) * (sr_step ** 2))
    sr_step_se = math.sqrt(var_num / max(n - 1, 1))
    sr_ann_se = sr_step_se * math.sqrt(periods_per_year)
    return {
        'n': int(n),
        'sr_step': float(sr_step),
        'sr_ann': float(sr_ann),
        'skew': float(skew),
        'kurt': float(kurt),
        'sr_step_se': float(sr_step_se),
        'sr_ann_se': float(sr_ann_se),
    }


def probabilistic_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    sr_benchmark_ann: float = 0.0,
    periods_per_year: float = 365.0,
) -> float:
    """PSR(SR*) = Phi((SR_hat - SR*) / SE(SR_hat)) under non-normal skewness and kurtosis."""
    m = sharpe_moments(returns, periods_per_year=periods_per_year)
    if not np.isfinite(m['sr_step']) or not np.isfinite(m['sr_step_se']) or m['sr_step_se'] <= 1e-12:
        return float('nan')
    sr_bench_step = sr_benchmark_ann / math.sqrt(periods_per_year)
    z = (m['sr_step'] - sr_bench_step) / m['sr_step_se']
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: float, sr_std: float) -> float:
    """Expected maximum Sharpe across K independent trials with cross-trial std = sr_std.

    Uses Bailey & Lopez de Prado (2014) Proposition 1 asymptotic extreme value approximation.
    """
    if n_trials <= 1.0 or sr_std <= 0.0:
        return 0.0
    k = float(n_trials)
    z1 = float(stats.norm.ppf(1.0 - 1.0 / k))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (k * math.e)))
    return float(sr_std * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def effective_num_trials(returns_df: pd.DataFrame) -> dict:
    """Estimate effective number of independent trials N_eff from strategy correlation matrix.

    Reports two standard estimators:
      - participation_ratio (Meucci / eigenvalue entropy): (sum lambda_i)^2 / sum(lambda_i^2)
      - avg_corr_adjusted (Lopez de Prado): 1 + (M - 1) * (1 - max(rho_bar, 0))
    """
    mat = returns_df.dropna(how='any').to_numpy(dtype=float)
    m = mat.shape[1]
    if m <= 1 or mat.shape[0] < 10:
        return {'m_raw': int(m), 'n_eff_eig': float(m), 'n_eff_corr': float(m), 'mean_offdiag_corr': 0.0}
    # Drop zero-variance columns if any
    sds = np.std(mat, axis=0, ddof=1)
    valid = sds > 1e-12
    mat = mat[:, valid]
    m_v = mat.shape[1]
    if m_v <= 1:
        return {'m_raw': int(m), 'n_eff_eig': 1.0, 'n_eff_corr': 1.0, 'mean_offdiag_corr': 1.0}
    corr = np.corrcoef(mat, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    n_eff_eig = float((eigvals.sum() ** 2) / max(float((eigvals ** 2).sum()), 1e-12))
    off = corr[~np.eye(m_v, dtype=bool)]
    rho_bar = float(np.mean(off))
    n_eff_corr = float(1.0 + (m_v - 1.0) * (1.0 - max(rho_bar, 0.0)))
    return {
        'm_raw': int(m),
        'n_eff_eig': round(n_eff_eig, 3),
        'n_eff_corr': round(n_eff_corr, 3),
        'mean_offdiag_corr': round(rho_bar, 4),
    }


def deflated_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    n_trials: float,
    sr_std_ann: float,
    periods_per_year: float = 365.0,
) -> dict:
    """Compute Deflated Sharpe Ratio (DSR) given number of trials K and cross-trial SR std."""
    sr_star_ann = expected_max_sharpe(n_trials, sr_std_ann)
    dsr = probabilistic_sharpe_ratio(returns, sr_benchmark_ann=sr_star_ann, periods_per_year=periods_per_year)
    return {
        'n_trials': float(n_trials),
        'sr_star_ann': float(sr_star_ann),
        'dsr': float(dsr),
    }


def stationary_block_bootstrap_indices(
    n_obs: int,
    block_len: float = 20.0,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index matrix [n_boot, n_obs].

    At each time step, a new random block starts with probability q = 1 / block_len;
    otherwise the index increments by +1 modulo n_obs.
    """
    rng = np.random.default_rng(seed)
    q = 1.0 / max(float(block_len), 1.0)
    idx = np.empty((n_boot, n_obs), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n_obs, size=n_boot, dtype=np.int32)
    jumps = rng.random((n_boot, n_obs - 1)) < q
    rand_starts = rng.integers(0, n_obs, size=(n_boot, n_obs - 1), dtype=np.int32)
    for t in range(1, n_obs):
        cont = (idx[:, t - 1] + 1) % n_obs
        idx[:, t] = np.where(jumps[:, t - 1], rand_starts[:, t - 1], cont)
    return idx


def _politis_romano_hac_var(x: np.ndarray, block_len: float = 20.0) -> np.ndarray:
    """Long-run HAC variance estimator matching stationary bootstrap (Hansen 2005 Eq. 9)."""
    # x: [T, M]
    T, M = x.shape
    xc = x - np.mean(x, axis=0, keepdims=True)
    gamma0 = np.mean(xc * xc, axis=0)
    q = 1.0 / max(float(block_len), 1.0)
    max_lag = min(T - 1, max(1, int(round(4.0 * block_len))))
    var = gamma0.copy()
    for lag in range(1, max_lag + 1):
        # Stationary bootstrap exact autocovariance kernel weight
        w = ((T - lag) / T) * ((1.0 - q) ** lag) + (lag / T) * ((1.0 - q) ** (T - lag))
        cov_lag = np.mean(xc[lag:] * xc[:-lag], axis=0)
        var += 2.0 * w * cov_lag
    return np.maximum(var, 1e-12)


def white_reality_check(
    returns_df: pd.DataFrame,
    benchmark: np.ndarray | pd.Series | None = None,
    block_len: float = 20.0,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    boot_idx: np.ndarray | None = None,
) -> dict:
    """White (2000, Econometrica) Reality Check for Data Snooping.

    Tests H0: max_{k=1..M} E[r_k - r_0] <= 0.
    """
    df = returns_df.dropna(how='any')
    mat = df.to_numpy(dtype=float)
    T, M = mat.shape
    if benchmark is not None:
        b = np.asarray(benchmark, dtype=float).ravel()
        if len(b) != T:
            raise ValueError(f'Benchmark length {len(b)} != {T}')
        f = mat - b[:, None]
    else:
        f = mat.copy()

    f_bar = np.mean(f, axis=0)  # [M]
    t_obs = float(math.sqrt(T) * np.max(f_bar))
    best_model = str(df.columns[int(np.argmax(f_bar))])

    if boot_idx is None:
        boot_idx = stationary_block_bootstrap_indices(T, block_len=block_len, n_boot=n_boot, seed=seed)
    # Chunk bootstrap evaluation to control peak memory
    boot_max = np.empty(boot_idx.shape[0], dtype=float)
    chunk = 250
    for s in range(0, boot_idx.shape[0], chunk):
        e = min(s + chunk, boot_idx.shape[0])
        fb = f[boot_idx[s:e]].mean(axis=1)  # [B_chunk, M]
        boot_max[s:e] = math.sqrt(T) * np.max(fb - f_bar[None, :], axis=1)

    p_wrc = float(np.mean(boot_max >= t_obs))
    return {
        'n_obs': int(T),
        'n_models': int(M),
        'best_model': best_model,
        'best_mean_diff_daily': float(np.max(f_bar)),
        't_stat': float(t_obs),
        'p_wrc': float(p_wrc),
        'block_len': float(block_len),
        'n_boot': int(boot_idx.shape[0]),
    }


def hansen_spa_test(
    returns_df: pd.DataFrame,
    benchmark: np.ndarray | pd.Series | None = None,
    block_len: float = 20.0,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    boot_idx: np.ndarray | None = None,
) -> dict:
    """Hansen (2005, JBES) Superior Predictive Ability (SPA) test.

    Computes studentized T_SPA = max(0, max_k sqrt(T) * f_bar_k / omega_hat_k) and
    returns all three canonical p-value bounds: p_lower, p_consistent, and p_upper.
    """
    df = returns_df.dropna(how='any')
    mat = df.to_numpy(dtype=float)
    T, M = mat.shape
    if benchmark is not None:
        b = np.asarray(benchmark, dtype=float).ravel()
        if len(b) != T:
            raise ValueError(f'Benchmark length {len(b)} != {T}')
        f = mat - b[:, None]
    else:
        f = mat.copy()

    f_bar = np.mean(f, axis=0)
    omega = np.sqrt(_politis_romano_hac_var(f, block_len=block_len))
    t_vec = math.sqrt(T) * f_bar / omega
    t_obs = float(max(0.0, float(np.max(t_vec))))
    best_model = str(df.columns[int(np.argmax(t_vec))])

    # Hansen (2005) recentering vectors mu_l, mu_c, mu_u
    thresh = -omega * math.sqrt(2.0 * math.log(max(math.log(max(T, 3)), 1.0001)))
    mu_lower = np.minimum(f_bar, 0.0)
    mu_consistent = np.where(math.sqrt(T) * f_bar <= thresh, f_bar, 0.0)
    mu_upper = np.zeros_like(f_bar)

    if boot_idx is None:
        boot_idx = stationary_block_bootstrap_indices(T, block_len=block_len, n_boot=n_boot, seed=seed)

    n_b = boot_idx.shape[0]
    tb_l = np.empty(n_b, dtype=float)
    tb_c = np.empty(n_b, dtype=float)
    tb_u = np.empty(n_b, dtype=float)
    chunk = 250
    for s in range(0, n_b, chunk):
        e = min(s + chunk, n_b)
        fb = f[boot_idx[s:e]].mean(axis=1)  # [B_chunk, M]
        z_base = fb - f_bar[None, :]
        tb_l[s:e] = np.maximum(0.0, np.max(math.sqrt(T) * (z_base + mu_lower[None, :]) / omega[None, :], axis=1))
        tb_c[s:e] = np.maximum(0.0, np.max(math.sqrt(T) * (z_base + mu_consistent[None, :]) / omega[None, :], axis=1))
        tb_u[s:e] = np.maximum(0.0, np.max(math.sqrt(T) * (z_base + mu_upper[None, :]) / omega[None, :], axis=1))

    return {
        'n_obs': int(T),
        'n_models': int(M),
        'best_model_studentized': best_model,
        't_spa': float(t_obs),
        'p_lower': float(np.mean(tb_l >= t_obs)),
        'p_consistent': float(np.mean(tb_c >= t_obs)),
        'p_upper': float(np.mean(tb_u >= t_obs)),
        'block_len': float(block_len),
        'n_boot': int(n_b),
    }


def model_confidence_set(
    returns_df: pd.DataFrame,
    block_len: float = 20.0,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    loss_mode: str = 'neg_return',
    boot_idx: np.ndarray | None = None,
) -> pd.DataFrame:
    """Hansen, Lunde & Nason (2011, Econometrica) Model Confidence Set (T_max algorithm).

    Parameters
    ----------
    loss_mode : 'neg_return' (L_{i,t} = -r_{i,t}) or 'neg_sharpe_util' (L_{i,t} = -r_{i,t} / sd_i)
    """
    df = returns_df.dropna(how='any')
    names = list(df.columns)
    mat = df.to_numpy(dtype=float)
    T, M = mat.shape
    if loss_mode == 'neg_return':
        loss = -mat
    elif loss_mode == 'neg_sharpe_util':
        sds = np.maximum(np.std(mat, axis=0, ddof=1), 1e-8)
        loss = -(mat / sds[None, :])
    else:
        raise ValueError(f'Unknown loss_mode: {loss_mode}')

    if boot_idx is None:
        boot_idx = stationary_block_bootstrap_indices(T, block_len=block_len, n_boot=n_boot, seed=seed)
    n_b = boot_idx.shape[0]

    # Precompute bootstrapped loss means [n_boot, M] once (fast & consistent across eliminations)
    boot_lbar = np.empty((n_b, M), dtype=float)
    chunk = 250
    for s in range(0, n_b, chunk):
        e = min(s + chunk, n_b)
        boot_lbar[s:e] = loss[boot_idx[s:e]].mean(axis=1)
    lbar = np.mean(loss, axis=0)

    alive = list(range(M))
    elim_order: list[int] = []
    raw_pvals: list[float] = []

    while len(alive) > 1:
        idx = np.array(alive, dtype=int)
        d_bar = lbar[idx] - np.mean(lbar[idx])
        boot_d = boot_lbar[:, idx] - np.mean(boot_lbar[:, idx], axis=1, keepdims=True)
        # Bootstrap variance of d_bar_i (Hansen et al. 2011 Eq. 8)
        se = np.sqrt(np.maximum(np.mean((boot_d - d_bar[None, :]) ** 2, axis=0), 1e-18))
        t_i = d_bar / se
        t_max = float(np.max(t_i))
        t_boot = np.max((boot_d - d_bar[None, :]) / se[None, :], axis=1)
        pval = float(np.mean(t_boot >= t_max))
        worst_pos = int(np.argmax(t_i))
        elim_order.append(alive.pop(worst_pos))
        raw_pvals.append(pval)

    # Last surviving model gets p-value = 1.0
    elim_order.append(alive[0])
    raw_pvals.append(1.0)

    # Monotone MCS p-values: p_MCS(e_k) = max_{j <= k} p_step(j)
    mcs_p = np.maximum.accumulate(np.array(raw_pvals, dtype=float))
    rows = []
    for rank_rev, (m_idx, p_val) in enumerate(zip(elim_order, mcs_p)):
        r = mat[:, m_idx]
        mm = sharpe_moments(r)
        rows.append({
            'model': names[m_idx],
            'elim_order': rank_rev + 1,
            'ann_sharpe': round(mm['sr_ann'], 4),
            'mean_daily_bps': round(float(np.mean(r) * 1e4), 3),
            'mcs_p_value': round(float(p_val), 4),
            'in_mcs_90': bool(p_val >= 0.10),
            'in_mcs_95': bool(p_val >= 0.05),
        })
    return pd.DataFrame(rows).sort_values(['mcs_p_value', 'ann_sharpe'], ascending=[False, False]).reset_index(drop=True)


def evaluate_family(
    name: str,
    returns_df: pd.DataFrame,
    *,
    benchmark_col: str | None = None,
    periods_per_year: float = 365.0,
    block_len: float = 20.0,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    k_sensitivity: Iterable[int] = (50, 100, 200),
) -> dict:
    """Run complete multiple-testing battery (PSR, DSR, WRC, SPA, MCS) on a return panel."""
    df = returns_df.dropna(how='any').copy()
    T = len(df)
    boot_idx = stationary_block_bootstrap_indices(T, block_len=block_len, n_boot=n_boot, seed=seed)

    eff = effective_num_trials(df)
    sr_list = [sharpe_moments(df[c], periods_per_year=periods_per_year)['sr_ann'] for c in df.columns]
    sr_std_ann = float(np.std(sr_list, ddof=1)) if len(sr_list) > 1 else 0.5

    # Per-model PSR & DSR across N_eff, M_raw, and historical trial counts K
    k_grid = [('N_eff_eig', eff['n_eff_eig']), ('M_family', float(len(df.columns)))]
    for k in k_sensitivity:
        k_grid.append((f'K={k}', float(k)))

    per_model_rows = []
    for c in df.columns:
        mm = sharpe_moments(df[c], periods_per_year=periods_per_year)
        psr0 = probabilistic_sharpe_ratio(df[c], sr_benchmark_ann=0.0, periods_per_year=periods_per_year)
        row = {
            'model': c,
            'n_obs': mm['n'],
            'sr_ann': round(mm['sr_ann'], 4),
            'sr_ann_se': round(mm['sr_ann_se'], 4),
            'skew': round(mm['skew'], 3),
            'kurt': round(mm['kurt'], 2),
            'psr_vs_0': round(psr0, 4),
        }
        for label, kval in k_grid:
            d = deflated_sharpe_ratio(df[c], n_trials=kval, sr_std_ann=sr_std_ann, periods_per_year=periods_per_year)
            row[f'dsr_{label}'] = round(d['dsr'], 4)
            row[f'sr_star_{label}'] = round(d['sr_star_ann'], 4)
        per_model_rows.append(row)
    per_model_df = pd.DataFrame(per_model_rows).sort_values('sr_ann', ascending=False).reset_index(drop=True)

    # WRC & SPA vs zero benchmark
    wrc_zero = white_reality_check(df, benchmark=None, block_len=block_len, boot_idx=boot_idx)
    spa_zero = hansen_spa_test(df, benchmark=None, block_len=block_len, boot_idx=boot_idx)

    # WRC & SPA vs designated baseline model (if provided)
    wrc_bench = None
    spa_bench = None
    if benchmark_col is not None and benchmark_col in df.columns:
        others = df.drop(columns=[benchmark_col])
        if others.shape[1] >= 1:
            wrc_bench = white_reality_check(others, benchmark=df[benchmark_col], block_len=block_len, boot_idx=boot_idx)
            spa_bench = hansen_spa_test(others, benchmark=df[benchmark_col], block_len=block_len, boot_idx=boot_idx)

    mcs_ret = model_confidence_set(df, block_len=block_len, loss_mode='neg_return', boot_idx=boot_idx)
    mcs_sr = model_confidence_set(df, block_len=block_len, loss_mode='neg_sharpe_util', boot_idx=boot_idx)

    return {
        'family': name,
        'n_obs': int(T),
        'n_models': int(df.shape[1]),
        'sr_cross_std_ann': round(sr_std_ann, 4),
        'effective_trials': eff,
        'wrc_vs_zero': wrc_zero,
        'spa_vs_zero': spa_zero,
        'benchmark_col': benchmark_col,
        'wrc_vs_benchmark': wrc_bench,
        'spa_vs_benchmark': spa_bench,
        'per_model': per_model_df,
        'mcs_return': mcs_ret,
        'mcs_sharpe_util': mcs_sr,
    }


def _cumret_to_daily(cum_df: pd.DataFrame) -> pd.DataFrame:
    """Convert cumulative net return curves E_t = prod(1+r_s) - 1 back to daily returns r_t."""
    wealth = 1.0 + cum_df.astype(float)
    daily = wealth.pct_change()
    daily.iloc[0] = cum_df.iloc[0].astype(float)
    return daily


def load_repo_return_families() -> dict[str, tuple[pd.DataFrame, str | None]]:
    """Load frozen empirical return matrices from repository experiment directories."""
    families: dict[str, tuple[pd.DataFrame, str | None]] = {}

    mc_path = ROOT / 'results' / 'model_compare' / 'curves_tv0.045.csv'
    if mc_path.is_file():
        df_mc_cum = pd.read_csv(mc_path, parse_dates=['timestamp']).set_index('timestamp')
        df_mc = _cumret_to_daily(df_mc_cum)
        families['model_compare_16_full_2022_2025'] = (df_mc, 'round5')
        df_mc_val = df_mc.loc[df_mc.index >= '2024-07-01']
        if len(df_mc_val) >= 60:
            families['model_compare_16_val_2024_2025'] = (df_mc_val, 'round5')

    xn_path = ROOT / 'results' / 'xs_new' / 'solo_returns.csv'
    if xn_path.is_file():
        df_xn = pd.read_csv(xn_path, parse_dates=['timestamp']).set_index('timestamp')
        families['xs_new_12_full_2022_2025'] = (df_xn, 'tft')

    return families


def run_multiple_testing_suite(
    extra_families: dict[str, tuple[pd.DataFrame, str | None]] | None = None,
    out_dir: Path = OUT_DIR,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Execute full multiple-testing analysis across all repo families and persist artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    families = load_repo_return_families()
    if extra_families:
        families.update(extra_families)

    summary = {}
    for fam_name, (df, bench) in families.items():
        res = evaluate_family(
            fam_name, df, benchmark_col=bench, periods_per_year=365.0,
            block_len=20.0, n_boot=n_boot, seed=seed,
        )
        res['per_model'].to_csv(out_dir / f'mt_{fam_name}_dsr.csv', index=False)
        res['mcs_return'].to_csv(out_dir / f'mt_{fam_name}_mcs_return.csv', index=False)
        res['mcs_sharpe_util'].to_csv(out_dir / f'mt_{fam_name}_mcs_sharpe.csv', index=False)
        summary[fam_name] = {
            'n_obs': res['n_obs'],
            'n_models': res['n_models'],
            'sr_cross_std_ann': res['sr_cross_std_ann'],
            'effective_trials': res['effective_trials'],
            'wrc_vs_zero': res['wrc_vs_zero'],
            'spa_vs_zero': res['spa_vs_zero'],
            'benchmark_col': res['benchmark_col'],
            'wrc_vs_benchmark': res['wrc_vs_benchmark'],
            'spa_vs_benchmark': res['spa_vs_benchmark'],
            'top3_dsr': res['per_model'].head(3).to_dict(orient='records'),
            'mcs_90_return_models': res['mcs_return'].loc[res['mcs_return']['in_mcs_90'], 'model'].tolist(),
            'mcs_90_sharpe_models': res['mcs_sharpe_util'].loc[res['mcs_sharpe_util']['in_mcs_90'], 'model'].tolist(),
        }

    (out_dir / 'multiple_testing_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8',
    )
    return summary


if __name__ == '__main__':
    res = run_multiple_testing_suite()
    for k, v in res.items():
        print(f'[{k}] T={v["n_obs"]}, M={v["n_models"]}, N_eff={v["effective_trials"]["n_eff_eig"]}, '
              f'WRC_0 p={v["wrc_vs_zero"]["p_wrc"]:.4f}, SPA_0 p_c={v["spa_vs_zero"]["p_consistent"]:.4f}')
        if v['spa_vs_benchmark']:
            print(f'   vs {v["benchmark_col"]}: WRC p={v["wrc_vs_benchmark"]["p_wrc"]:.4f}, '
                  f'SPA p_c={v["spa_vs_benchmark"]["p_consistent"]:.4f}')
