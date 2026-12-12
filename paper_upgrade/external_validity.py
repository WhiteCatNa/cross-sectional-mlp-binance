"""Cross-market external validity & controlled-SNR Monte Carlo theoretical verification.

Three independent validation tracks:
  Track A (Traditional Finance 10-Year US ETF Panel, 2016-2026):
    - Downloads and caches daily close prices for 20 liquid cross-asset ETFs
      (Equities, Bonds, Credit, Commodities, Sectors) from the public Yahoo Finance API.
    - Replicates strictly causally:
        (A1) Anti-Conviction Leverage Blowup & zero-parameter no_reinflate / conviction_gate
        (A2) Hidden Net-Long Bias under 1/vol weighting & dollar-neutral elimination
        (A3) Anti-Anchor Residual Artefact & orthogonal complement projection fix
  Track B (Crypto Liquidity Stratification & Local Binance TradFi Perpetuals):
    - Validates structural mechanisms separately on Binance Tier-1 (16 majors) vs Tier-2
      (44 non-Tier-1 perps) and on the local 21 TradFi perpetual contracts.
  Track C (Controlled-SNR Monte Carlo Theorem Verification):
    - Verifies closed-form predictions of Proposition 1 (c(rho) blowup) and Proposition 2
      (anti-anchor regression slope gamma* and spurious residual correlation) to <1% error.
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from paper_upgrade import DEFAULT_SEED, EXTERNAL_DATA_DIR, OUT_DIR, ROOT
from paper_upgrade.structural_significance import (
    _calmar_from_returns,
    _mdd_from_returns,
    ledoit_wolf_sharpe_test,
    paired_structural_bootstrap,
)

US_ETF_UNIVERSE = [
    'SPY', 'QQQ', 'IWM', 'EFA', 'EEM',
    'TLT', 'IEF', 'HYG', 'GLD', 'SLV', 'USO',
    'XLK', 'XLF', 'XLE', 'XLV', 'XLI', 'XLP', 'XLU', 'XLY', 'XLB',
]


def fetch_or_load_us_etf_panel(cache_path: Path | None = None, range_str: str = '10y') -> pd.DataFrame:
    """Download 10y daily adjusted close panel for 20 liquid US ETFs (cached locally)."""
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = cache_path or (EXTERNAL_DATA_DIR / 'us_etf_daily_close.csv')
    if path.is_file():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df.shape[0] >= 1500 and df.shape[1] >= 15:
            return df

    series = {}
    for sym in US_ETF_UNIVERSE:
        url = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={range_str}&interval=1d'
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode('utf-8'))
        res = payload['chart']['result'][0]
        ts = pd.to_datetime(res['timestamp'], unit='s', utc=True).tz_convert(None).normalize()
        adj = res['indicators'].get('adjclose', [{}])[0].get('adjclose')
        close = adj if adj is not None else res['indicators']['quote'][0]['close']
        s = pd.Series(close, index=ts, name=sym, dtype=float)
        s = s[~s.index.duplicated(keep='last')].dropna()
        series[sym] = s
        time.sleep(0.08)

    df = pd.DataFrame(series).sort_index().dropna(how='all').ffill(limit=3)
    df = df.dropna(how='any')
    df.to_csv(path)
    return df


def _xs_rank_norm(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly cross-sectional rank scaled to [-1, 1] per date (zero future info)."""
    r = df.rank(axis=1, pct=True)
    return 2.0 * r - 1.0


def _build_sleeve_weights(score_row: np.ndarray, vol_row: np.ndarray, q: float = 0.30, dollar_neutral: bool = False) -> np.ndarray:
    """Map cross-sectional scores to 1/vol-weighted long-short sleeve weights (strictly causal)."""
    n = len(score_row)
    w = np.zeros(n, dtype=float)
    ok = np.isfinite(score_row) & np.isfinite(vol_row) & (vol_row > 1e-8)
    idx = np.where(ok)[0]
    if len(idx) < 6:
        return w
    k = max(2, int(round(len(idx) * q)))
    order = idx[np.argsort(score_row[idx])]
    short_ix = order[:k]
    long_ix = order[-k:]
    inv_v = 1.0 / vol_row
    w[long_ix] = inv_v[long_ix]
    w[short_ix] = -inv_v[short_ix]
    gross = float(np.abs(w).sum())
    if gross > 1e-12:
        w /= gross
    if dollar_neutral:
        w[idx] -= float(np.mean(w[idx]))
        g2 = float(np.abs(w).sum())
        if g2 > 1e-12:
            w /= g2
    return w


def simulate_two_sleeve_cross_market(
    close_df: pd.DataFrame,
    *,
    periods_per_year: float = 252.0,
    target_vol: float = 0.08,
    cost_bps_1x: float = 5.0,
    sleeve_frac: float = 0.50,
    smooth: float = 0.30,
    band: float = 0.005,
    cov_window: int = 60,
    max_gross: float = 3.0,
    q: float = 0.30,
    modes: tuple[tuple[str, str, bool], ...] = (
        ('canonical_unhedged', 'canonical', False),
        ('no_reinflate_unhedged', 'no_reinflate', False),
        ('conviction_gate_unhedged', 'conviction_gate', False),
        ('canonical_dollar_neutral', 'canonical', True),
        ('no_reinflate_dollar_neutral', 'no_reinflate', True),
        ('conviction_gate_dollar_neutral', 'conviction_gate', True),
    ),
    return_series: bool = False,
) -> dict:
    """Strictly causal next-day cross-sectional two-sleeve backtest on any daily price panel.

    Sleeve 1: Medium-horizon cross-sectional momentum (63d skip 5d, vol-adjusted).
    Sleeve 2: Short-horizon defensive / mean-reversion (-5d return - 0.5 * 20d vol rank).
    """
    rets = close_df.pct_change()
    vol20 = rets.rolling(20, min_periods=15).std() * math.sqrt(periods_per_year)
    mom_raw = (close_df.shift(5) / close_df.shift(68) - 1.0) / vol20.clip(lower=1e-4)
    rev_raw = -(close_df / close_df.shift(5) - 1.0) / vol20.clip(lower=1e-4)

    s1 = _xs_rank_norm(mom_raw)
    s2 = 0.5 * _xs_rank_norm(rev_raw) - 0.5 * _xs_rank_norm(vol20)

    r_mat = rets.to_numpy(dtype=float)
    v_mat = vol20.to_numpy(dtype=float)
    s1_mat = s1.to_numpy(dtype=float)
    s2_mat = s2.to_numpy(dtype=float)
    T, N = r_mat.shape
    start_ix = max(cov_window + 10, 75)

    out_modes = {}
    for label, combine_mode, dn in modes:
        w_prev = np.zeros(N, dtype=float)
        r_1x = []
        r_2x = []
        to_list = []
        net_list = []
        gross_list = []
        rho_list = []
        infl_list = []
        dates = []

        for t in range(start_ix, T - 1):
            # Strict causality: signal and covariance estimated strictly up to close t,
            # applied to next-day return r_mat[t + 1].
            win = r_mat[t - cov_window + 1:t + 1]
            if not np.isfinite(win).all():
                win = np.nan_to_num(win, nan=0.0)
            cov = np.cov(win, rowvar=False) * periods_per_year
            diag = np.diag(np.diag(cov))
            cov = 0.75 * cov + 0.25 * diag + 1e-8 * np.eye(N)

            w1 = _build_sleeve_weights(s1_mat[t], v_mat[t], q=q, dollar_neutral=dn)
            w2 = _build_sleeve_weights(s2_mat[t], v_mat[t], q=q, dollar_neutral=dn)
            v1 = math.sqrt(max(float(w1 @ cov @ w1), 1e-12))
            v2 = math.sqrt(max(float(w2 @ cov @ w2), 1e-12))
            w1s = w1 * (target_vol / v1)
            w2s = w2 * (target_vol / v2)

            rho_12 = float((w1s @ cov @ w2s) / max(target_vol * target_vol, 1e-12))
            rho_12 = float(np.clip(rho_12, -0.999, 0.999))
            w_raw = sleeve_frac * w1s + (1.0 - sleeve_frac) * w2s
            v_raw = math.sqrt(max(float(w_raw @ cov @ w_raw), 1e-12))
            theo_infl = target_vol / v_raw

            if combine_mode == 'canonical':
                w_tgt = w_raw * theo_infl
                actual_infl = theo_infl
            elif combine_mode == 'no_reinflate':
                scale = min(1.0, target_vol / v_raw)
                w_tgt = w_raw * scale
                actual_infl = scale
            elif combine_mode == 'conviction_gate':
                damp = float(np.clip(1.0 + 0.5 * min(rho_12, 0.0), 0.5, 1.0))
                w_tgt = w_raw * (target_vol * damp / v_raw)
                actual_infl = (target_vol * damp / v_raw)
            else:
                raise ValueError(combine_mode)

            # Cap gross leverage
            g = float(np.abs(w_tgt).sum())
            if g > max_gross:
                w_tgt *= max_gross / g

            # Smooth + no-trade band
            w_sm = (1.0 - smooth) * w_prev + smooth * w_tgt
            dw = w_sm - w_prev
            w_new = np.where(np.abs(dw) < band, w_prev, w_sm)
            if dn:
                w_new -= float(np.mean(w_new))

            turnover = float(np.abs(w_new - w_prev).sum())
            next_r = np.nan_to_num(r_mat[t + 1], nan=0.0)
            gross_ret = float(w_new @ next_r)
            c1 = turnover * (cost_bps_1x / 1e4)
            c2 = turnover * (2.0 * cost_bps_1x / 1e4)

            r_1x.append(gross_ret - c1)
            r_2x.append(gross_ret - c2)
            to_list.append(turnover)
            net_list.append(float(np.sum(w_new)))
            gross_list.append(float(np.abs(w_new).sum()))
            rho_list.append(rho_12)
            infl_list.append(actual_infl)
            dates.append(close_df.index[t + 1])
            w_prev = w_new

        r1 = np.array(r_1x, dtype=float)
        r2 = np.array(r_2x, dtype=float)
        to_arr = np.array(to_list, dtype=float)
        net_arr = np.array(net_list, dtype=float)
        gr_arr = np.array(gross_list, dtype=float)
        rho_arr = np.array(rho_list, dtype=float)
        infl_arr = np.array(infl_list, dtype=float)

        conflict = rho_arr < 0.0
        ann_sr1 = float(np.mean(r1) / max(np.std(r1, ddof=1), 1e-12) * math.sqrt(periods_per_year))
        ann_sr2 = float(np.mean(r2) / max(np.std(r2, ddof=1), 1e-12) * math.sqrt(periods_per_year))
        out_modes[label] = {
            'r1': r1, 'r2': r2, 'to': to_arr, 'net': net_arr, 'gross': gr_arr,
            'rho': rho_arr, 'infl': infl_arr, 'dates': dates,
            'metrics': {
                'n_days': int(len(r1)),
                'sharpe_1x': round(ann_sr1, 4),
                'sharpe_2x': round(ann_sr2, 4),
                'mdd_1x': round(_mdd_from_returns(r1), 4),
                'calmar_1x': round(_calmar_from_returns(r1, periods_per_year), 3),
                'realized_vol': round(float(np.std(r1, ddof=1) * math.sqrt(periods_per_year)), 4),
                'mean_daily_to': round(float(np.mean(to_arr)), 5),
                'mean_net': round(float(np.mean(net_arr)), 4),
                'mean_gross': round(float(np.mean(gr_arr)), 4),
                'conflict_day_share': round(float(np.mean(conflict)), 4),
                'mean_gross_conflict_days': round(float(np.mean(gr_arr[conflict])) if conflict.any() else 0.0, 4),
                'mean_infl_conflict_days': round(float(np.mean(infl_arr[conflict])) if conflict.any() else 1.0, 4),
            },
        }

    # Paired inference: no_reinflate & conviction_gate vs canonical (both unhedged & DN)
    comparisons = {}
    for cmp_name, b_lbl, c_lbl in [
        ('no_reinflate_vs_canon_unhedged', 'canonical_unhedged', 'no_reinflate_unhedged'),
        ('conv_gate_vs_canon_unhedged', 'canonical_unhedged', 'conviction_gate_unhedged'),
        ('no_reinflate_vs_canon_dn', 'canonical_dollar_neutral', 'no_reinflate_dollar_neutral'),
        ('conv_gate_vs_canon_dn', 'canonical_dollar_neutral', 'conviction_gate_dollar_neutral'),
        ('dn_vs_unhedged_canon', 'canonical_unhedged', 'canonical_dollar_neutral'),
    ]:
        if b_lbl not in out_modes or c_lbl not in out_modes:
            continue
        mb, mc = out_modes[b_lbl], out_modes[c_lbl]
        comparisons[cmp_name] = paired_structural_bootstrap(
            mb['r1'], mc['r1'],
            base_1d_2x=mb['r2'], cand_1d_2x=mc['r2'],
            base_to_1d=mb['to'], cand_to_1d=mc['to'],
            base_net_1d=mb['net'], cand_net_1d=mc['net'],
            periods_per_year=periods_per_year, block_len=14, n_boot=1500, seed=DEFAULT_SEED,
        )

    res = {
        'metrics': {k: v['metrics'] for k, v in out_modes.items()},
        'comparisons': comparisons,
    }
    if return_series:
        res['series'] = {k: {'r1': v['r1'], 'dates': v['dates']} for k, v in out_modes.items()}
    return res


def replicate_anti_anchor_on_real_panel(close_df: pd.DataFrame, *, periods_per_year: float = 252.0) -> dict:
    """Empirical replication of the Anti-Anchor Residual Artefact on a real price panel.

    1. Builds two simple causal cross-sectional predictors (63d momentum z_a, 20d low-vol z_b_alt)
       and a base standardized score z_base = zscore(z_a), plus disagreement d = |z_a - z_b_alt|.
    2. Fits a causal rolling ridge residual corrector targeting raw residual r = y_z - z_base
       with state feature g = z_base * d (and compares with orthogonalized target/feature P_perp).
    3. Measures: mean regression slope gamma_hat, spurious residual correlation Corr(r_hat, y_z - z_base),
       and true innovation correlation Corr(r_hat, y_z - beta_0 * z_base) and OOS L/S Sharpe.
    """
    rets = close_df.pct_change()
    fwd1 = close_df.shift(-1) / close_df - 1.0
    vol20 = rets.rolling(20, min_periods=15).std()
    f1 = (close_df.shift(5) / close_df.shift(68) - 1.0) / vol20.clip(lower=1e-4)
    f2 = -vol20

    def _xs_z(df: pd.DataFrame) -> np.ndarray:
        arr = df.to_numpy(dtype=float)
        out = np.full_like(arr, np.nan)
        for i in range(arr.shape[0]):
            row = arr[i]
            ok = np.isfinite(row)
            if ok.sum() >= 2:
                vals = row[ok]
                sd = float(np.std(vals, ddof=0))
                if sd > 1e-8:
                    out[i, ok] = (vals - float(np.mean(vals))) / sd
        return out

    zb = _xs_z(f1)
    za = _xs_z(f2)
    yz = _xs_z(fwd1)
    raw_fwd = fwd1.to_numpy(dtype=float)
    disagree = np.abs(zb - za)
    g_raw = zb * disagree

    T, N = zb.shape
    start_t = 120
    window = 126
    ridge_lam = 10.0

    gammas_raw, gammas_ortho = [], []
    rhat_raw_list, rraw_true_list = [], []
    rhat_ortho_list, rortho_true_list = [], []
    ls_base, ls_raw_corr, ls_ortho_corr = [], [], []
    base_ics = []

    for t in range(start_t, T - 2):
        # Training slice uses strictly settled labels [t - window, t - 1]
        sl = slice(t - window, t)
        zb_tr = zb[sl].ravel()
        g_tr = g_raw[sl].ravel()
        y_tr = yz[sl].ravel()
        ok = np.isfinite(zb_tr) & np.isfinite(g_tr) & np.isfinite(y_tr)
        if ok.sum() < 100:
            continue
        zb_tr, g_tr, y_tr = zb_tr[ok], g_tr[ok], y_tr[ok]

        # Raw residual target r = y_z - z_b
        r_tr = y_tr - zb_tr
        gamma_raw = float((g_tr @ r_tr) / (g_tr @ g_tr + ridge_lam))
        gammas_raw.append(gamma_raw)

        # Orthogonalized projection onto complement of z_b
        beta_y = float((zb_tr @ y_tr) / max(float(zb_tr @ zb_tr), 1e-12))
        beta_g = float((zb_tr @ g_tr) / max(float(zb_tr @ zb_tr), 1e-12))
        y_perp = y_tr - beta_y * zb_tr
        g_perp = g_tr - beta_g * zb_tr
        gamma_ortho = float((g_perp @ y_perp) / (g_perp @ g_perp + ridge_lam))
        gammas_ortho.append(gamma_ortho)

        # OOS day t evaluation
        ok_t = np.isfinite(zb[t]) & np.isfinite(g_raw[t]) & np.isfinite(yz[t]) & np.isfinite(raw_fwd[t])
        if ok_t.sum() < 6:
            continue
        zbt = zb[t, ok_t]
        gt = g_raw[t, ok_t]
        yt = yz[t, ok_t]
        rt_fwd = raw_fwd[t, ok_t]

        rhat_raw = gamma_raw * gt
        g_perp_t = gt - beta_g * zbt
        rhat_ortho = gamma_ortho * g_perp_t

        rhat_raw_list.append(rhat_raw)
        rraw_true_list.append(yt - zbt)
        rhat_ortho_list.append(rhat_ortho)
        rortho_true_list.append(yt - beta_y * zbt)
        base_ics.append(float(np.corrcoef(zbt, yt)[0, 1]))

        def _ls(score_vec: np.ndarray) -> float:
            s = score_vec - np.mean(score_vec)
            denom = float(np.abs(s).sum())
            return float((s / denom) @ rt_fwd) if denom > 1e-12 else 0.0

        ls_base.append(_ls(zbt))
        ls_raw_corr.append(_ls(zbt + rhat_raw))
        ls_ortho_corr.append(_ls(zbt + rhat_ortho))

    rh_raw = np.concatenate(rhat_raw_list)
    rt_raw = np.concatenate(rraw_true_list)
    rh_or = np.concatenate(rhat_ortho_list)
    rt_or = np.concatenate(rortho_true_list)

    sr = lambda arr: float(np.mean(arr) / max(np.std(arr, ddof=1), 1e-12) * math.sqrt(periods_per_year))
    return {
        'n_oos_days': int(len(ls_base)),
        'mean_base_ic': round(float(np.mean(base_ics)), 4),
        'raw_residual_corrector': {
            'mean_gamma_hat': round(float(np.mean(gammas_raw)), 4),
            'share_negative_gamma': round(float(np.mean(np.array(gammas_raw) < 0.0)), 4),
            'spurious_corr_rhat_vs_y_minus_zb': round(float(np.corrcoef(rh_raw, rt_raw)[0, 1]), 4),
            'oos_ls_sharpe': round(sr(np.array(ls_raw_corr)), 4),
        },
        'orthogonalized_corrector': {
            'mean_gamma_hat': round(float(np.mean(gammas_ortho)), 4),
            'true_corr_rhat_vs_y_perp': round(float(np.corrcoef(rh_or, rt_or)[0, 1]), 4),
            'oos_ls_sharpe': round(sr(np.array(ls_ortho_corr)), 4),
        },
        'base_oos_ls_sharpe': round(sr(np.array(ls_base)), 4),
    }


def run_monte_carlo_theorem_verification(seed: int = DEFAULT_SEED) -> dict:
    """Controlled-SNR Monte Carlo verification of Proposition 1 & Proposition 2 closed-form laws."""
    rng = np.random.default_rng(seed)

    # --- Proposition 1: Anti-Conviction Leverage Blowup c(rho) ---
    # Two equal-weight sleeves (alpha=0.5), each scaled to target vol sigma_0 = 0.05.
    # Verify exact blowup factor c(rho) = 1 / sqrt(0.5 + 0.5 * rho) and estimation-error variance scaling.
    alpha = 0.5
    sigma0 = 0.05
    err_sd = 0.01  # sleeve estimation error std
    prop1_rows = []
    for rho in (-0.8, -0.5, -0.2, 0.0, 0.3, 0.6):
        theo_c = 1.0 / math.sqrt(alpha ** 2 + (1.0 - alpha) ** 2 + 2.0 * alpha * (1.0 - alpha) * rho)
        # Simulate 50,000 draws of correlated sleeve returns + independent estimation noise
        cov = np.array([[sigma0 ** 2, rho * sigma0 ** 2], [rho * sigma0 ** 2, sigma0 ** 2]])
        L = np.linalg.cholesky(cov)
        z = rng.standard_normal((50000, 2)) @ L.T
        comb_raw = alpha * z[:, 0] + (1.0 - alpha) * z[:, 1]
        emp_vol_raw = float(np.std(comb_raw, ddof=1))
        emp_c = sigma0 / emp_vol_raw

        # Independent estimation error in each sleeve weight vector
        e1 = rng.normal(0.0, err_sd, size=50000)
        e2 = rng.normal(0.0, err_sd, size=50000)
        err_raw = alpha * e1 + (1.0 - alpha) * e2
        err_reinflated = emp_c * err_raw
        err_no_reinflate = min(1.0, emp_c) * err_raw

        theo_err_var_ratio = (theo_c ** 2) / (min(1.0, theo_c) ** 2)
        emp_err_var_ratio = float(np.var(err_reinflated) / np.var(err_no_reinflate))
        prop1_rows.append({
            'rho': rho,
            'theo_c_rho': round(theo_c, 4),
            'emp_c_rho': round(emp_c, 4),
            'rel_err_c_pct': round(100.0 * abs(emp_c - theo_c) / theo_c, 3),
            'no_reinflate_vol': round(emp_vol_raw * min(1.0, emp_c), 5),
            'theo_error_var_inflation': round(theo_err_var_ratio, 4),
            'emp_error_var_inflation': round(emp_err_var_ratio, 4),
        })

    # --- Proposition 2: Anti-Anchor Residual Artefact under Zero True Residual Alpha ---
    # DGP: z_b ~ N(0,1), d ~ HalfNormal(|N(0,1)|), g = z_b * d (zero skill on eps!),
    #      y = beta_0 * z_b + sqrt(1 - beta_0^2) * eps, eps ~ N(0,1) independent of (z_b, d).
    # Exact moments: E[d] = sqrt(2/pi), E[d^2] = 1, Var(g) = E[z_b^2] E[d^2] = 1,
    #                Cov(g, z_b) = E[z_b^2] E[d] = sqrt(2/pi) ≈ 0.797885.
    # Target r = y - z_b = -(1 - beta_0) z_b + sqrt(1 - beta_0^2) eps, Var(r) = 2(1 - beta_0).
    # Exact OLS slope: gamma* = -(1 - beta_0) * sqrt(2/pi) < 0.
    # Exact spurious corr(r_hat, r) = |gamma*| / sqrt(Var(r)) = sqrt((1 - beta_0) / pi) > 0!
    prop2_rows = []
    n_mc = 300
    n_samples = 4000
    ed = math.sqrt(2.0 / math.pi)

    for beta0 in (0.01, 0.03, 0.07, 0.14):
        theo_gamma = -(1.0 - beta0) * ed
        theo_spurious_corr = math.sqrt((1.0 - beta0) / math.pi)
        mc_gammas, mc_spurious, mc_ortho_corr = [], [], []
        for _ in range(n_mc):
            zb = rng.standard_normal(n_samples)
            d = np.abs(rng.standard_normal(n_samples))
            g = zb * d
            eps = rng.standard_normal(n_samples)
            y = beta0 * zb + math.sqrt(1.0 - beta0 ** 2) * eps
            r = y - zb

            # Raw residual OLS fit on first half, evaluate on second half (strictly OOS)
            half = n_samples // 2
            g_tr, r_tr, z_tr, y_tr = g[:half], r[:half], zb[:half], y[:half]
            g_te, r_te, z_te, y_te = g[half:], r[half:], zb[half:], y[half:]

            ghat = float((g_tr @ r_tr) / (g_tr @ g_tr))
            mc_gammas.append(ghat)
            rhat_te = ghat * g_te
            mc_spurious.append(float(np.corrcoef(rhat_te, r_te)[0, 1]))

            # Orthogonal complement projection fix
            by = float((z_tr @ y_tr) / (z_tr @ z_tr))
            bg = float((z_tr @ g_tr) / (z_tr @ z_tr))
            y_p_tr = y_tr - by * z_tr
            g_p_tr = g_tr - bg * z_tr
            ghat_o = float((g_p_tr @ y_p_tr) / (g_p_tr @ g_p_tr))
            rhat_o_te = ghat_o * (g_te - bg * z_te)
            y_p_te = y_te - by * z_te
            mc_ortho_corr.append(float(np.corrcoef(rhat_o_te, y_p_te)[0, 1]))

        emp_g = float(np.mean(mc_gammas))
        emp_sp = float(np.mean(mc_spurious))
        emp_or = float(np.mean(mc_ortho_corr))
        prop2_rows.append({
            'true_base_ic_beta0': beta0,
            'true_residual_ic': 0.0,
            'theo_gamma_star': round(theo_gamma, 4),
            'emp_gamma_hat': round(emp_g, 4),
            'rel_err_gamma_pct': round(100.0 * abs(emp_g - theo_gamma) / abs(theo_gamma), 3),
            'theo_spurious_corr': round(theo_spurious_corr, 4),
            'emp_spurious_corr': round(emp_sp, 4),
            'rel_err_corr_pct': round(100.0 * abs(emp_sp - theo_spurious_corr) / theo_spurious_corr, 3),
            'emp_ortho_corr_mean': round(emp_or, 4),
            'emp_ortho_corr_sd': round(float(np.std(mc_ortho_corr, ddof=1)), 4),
        })

    return {
        'proposition_1_blowup': prop1_rows,
        'proposition_2_anti_anchor': prop2_rows,
    }


def run_crypto_tier_and_tradfi_replication() -> dict:
    """Validate mechanisms across Binance Tier-1 (16), Tier-2 (44), and local TradFi (21) perps."""
    from config import SYMBOLS as TIER1_SYMBOLS
    from download import SYMBOLS as ALL60_SYMBOLS, TRADFI_SYMBOLS
    from universe import DynamicMarket

    tier1 = list(TIER1_SYMBOLS)
    tier2 = [s for s in ALL60_SYMBOLS if s not in set(tier1)]

    def _daily_close_df(syms: list[str], start: str | None = None) -> pd.DataFrame:
        mkt = DynamicMarket(syms)
        df = pd.DataFrame(mkt.close, index=mkt.index, columns=mkt.symbols).resample('1D').last()
        if start is not None:
            df = df.loc[df.index >= start]
        # Keep symbols with >= 60% non-null history in the slice
        keep = df.columns[df.notna().mean() >= 0.60]
        return df[keep].ffill(limit=2)

    out = {}
    for tag, syms, start_dt, cost_bps in [
        ('crypto_tier1_16_2021_2026', tier1, '2021-01-01', 9.0),
        ('crypto_tier2_44_2021_2026', tier2, '2021-01-01', 15.0),
    ]:
        cdf = _daily_close_df(syms, start=start_dt)
        out[tag] = {
            'n_assets': int(cdf.shape[1]),
            'n_days': int(cdf.shape[0]),
            'two_sleeve': simulate_two_sleeve_cross_market(
                cdf, periods_per_year=365.0, target_vol=0.05, cost_bps_1x=cost_bps,
            ),
            'anti_anchor': replicate_anti_anchor_on_real_panel(cdf, periods_per_year=365.0),
        }

    # Local 21 TradFi perpetual contracts (Binance, 2026-02..2026-08 active overlap)
    tf_mkt = DynamicMarket(list(TRADFI_SYMBOLS))
    tf_df = pd.DataFrame(tf_mkt.close, index=tf_mkt.index, columns=tf_mkt.symbols).resample('1D').last()
    # Select the dense active TradFi window where >= 10 assets trade simultaneously
    active_days = tf_df.notna().sum(axis=1) >= 10
    tf_active = tf_df.loc[active_days]
    if len(tf_active) >= 90:
        out['binance_tradfi_perps_2026'] = {
            'n_assets': int(tf_active.shape[1]),
            'n_days': int(tf_active.shape[0]),
            'start': str(tf_active.index.min().date()),
            'end': str(tf_active.index.max().date()),
            'two_sleeve': simulate_two_sleeve_cross_market(
                tf_active, periods_per_year=365.0, target_vol=0.05, cost_bps_1x=9.0, cov_window=30,
            ),
        }
    return out


def run_external_validity_suite(out_dir: Path = OUT_DIR) -> dict:
    """Execute all three external validity tracks and save structured results."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Track A: 10-year US cross-asset ETF panel
    etf_close = fetch_or_load_us_etf_panel()
    track_a = {
        'n_assets': int(etf_close.shape[1]),
        'n_days': int(etf_close.shape[0]),
        'start': str(etf_close.index.min().date()),
        'end': str(etf_close.index.max().date()),
        'assets': list(etf_close.columns),
        'two_sleeve': simulate_two_sleeve_cross_market(
            etf_close, periods_per_year=252.0, target_vol=0.08, cost_bps_1x=5.0,
        ),
        'anti_anchor': replicate_anti_anchor_on_real_panel(etf_close, periods_per_year=252.0),
    }

    # Track B: Binance crypto Tier-1 vs Tier-2 + TradFi perps
    track_b = run_crypto_tier_and_tradfi_replication()

    # Track C: Controlled-SNR Monte Carlo verification of Propositions 1 & 2
    track_c = run_monte_carlo_theorem_verification()

    payload = {
        'track_a_us_etf_10y': track_a,
        'track_b_crypto_tiers_and_tradfi': track_b,
        'track_c_monte_carlo_theorems': track_c,
    }
    (out_dir / 'external_validity_summary.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8',
    )
    pd.DataFrame(track_c['proposition_1_blowup']).to_csv(out_dir / 'mc_proposition1_blowup.csv', index=False)
    pd.DataFrame(track_c['proposition_2_anti_anchor']).to_csv(out_dir / 'mc_proposition2_anti_anchor.csv', index=False)
    return payload


if __name__ == '__main__':
    res = run_external_validity_suite()
    print('=== Track A: US ETF 10Y ===')
    print(pd.DataFrame(res['track_a_us_etf_10y']['two_sleeve']['metrics']).T.to_string())
    print('Anti-Anchor ETF:', res['track_a_us_etf_10y']['anti_anchor'])
    print('=== Track C: MC Prop 2 ===')
    print(pd.DataFrame(res['track_c_monte_carlo_theorems']['proposition_2_anti_anchor']).to_string(index=False))
