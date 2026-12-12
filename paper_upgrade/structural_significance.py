"""Multi-dimensional structural significance & Ledoit-Wolf (2008) HAC Sharpe inference.

Moves statistical evaluation beyond single-metric Sharpe comparisons by testing the
structural risk-engineering claims jointly across:
  1. Ledoit & Wolf (2008, JEF) studentized circular block bootstrap Sharpe difference (1x & 2x cost)
  2. Maximum drawdown (MDD) reduction (paired stationary block bootstrap)
  3. Calmar ratio & Sortino ratio improvement
  4. Daily turnover reduction (cost resilience)
  5. Hidden net-long exposure elimination (|mean(net)| reduction)
  6. Realized vs ex-ante volatility tracking error
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from paper_upgrade import DEFAULT_SEED, OUT_DIR, ROOT
from paper_upgrade.multiple_testing import stationary_block_bootstrap_indices


def _parzen_kernel(x: float) -> float:
    ax = abs(x)
    if ax <= 0.5:
        return 1.0 - 6.0 * ax * ax + 6.0 * (ax ** 3)
    if ax <= 1.0:
        return 2.0 * ((1.0 - ax) ** 3)
    return 0.0


def _hac_cov_matrix(y: np.ndarray, bandwidth: int | None = None) -> np.ndarray:
    """Parzen-kernel HAC covariance estimator for 4D moment vector y [T, 4]."""
    T, d = y.shape
    yc = y - np.mean(y, axis=0, keepdims=True)
    bw = bandwidth if bandwidth is not None else max(1, int(round(4.0 * (T / 100.0) ** (2.0 / 9.0))))
    psi = (yc.T @ yc) / T
    for lag in range(1, min(bw, T - 1) + 1):
        w = _parzen_kernel(lag / (bw + 1.0))
        if w <= 0.0:
            continue
        gam = (yc[lag:].T @ yc[:-lag]) / T
        psi += w * (gam + gam.T)
    return psi


def _sharpe_diff_and_grad(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (SR_y - SR_x) in per-step units, 4D moment matrix V, and gradient nabla_f."""
    m1 = float(np.mean(x))
    m2 = float(np.mean(y))
    g1 = float(np.mean(x * x))
    g2 = float(np.mean(y * y))
    v1 = max(g1 - m1 * m1, 1e-16)
    v2 = max(g2 - m2 * m2, 1e-16)
    s1 = math.sqrt(v1)
    s2 = math.sqrt(v2)
    diff = m2 / s2 - m1 / s1
    # Gradient of f(m1, m2, g1, g2) = m2/(g2-m2^2)^(1/2) - m1/(g1-m1^2)^(1/2)
    df_dm1 = -g1 / (v1 ** 1.5)
    df_dm2 = g2 / (v2 ** 1.5)
    df_dg1 = 0.5 * m1 / (v1 ** 1.5)
    df_dg2 = -0.5 * m2 / (v2 ** 1.5)
    grad = np.array([df_dm1, df_dm2, df_dg1, df_dg2], dtype=float)
    v_mat = np.column_stack([x - m1, y - m2, x * x - g1, y * y - g2])
    return diff, v_mat, grad


def ledoit_wolf_sharpe_test(
    r_base: np.ndarray,
    r_cand: np.ndarray,
    *,
    periods_per_year: float = 365.0,
    block_len: int = 14,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Ledoit & Wolf (2008, J. Empirical Finance) studentized circular block bootstrap test.

    Tests H0: SR(r_cand) == SR(r_base) with HAC standard error and studentized bootstrap p-values.
    """
    x = np.asarray(r_base, dtype=float).ravel()
    y = np.asarray(r_cand, dtype=float).ravel()
    if len(x) != len(y):
        raise ValueError(f'Length mismatch: {len(x)} vs {len(y)}')
    T = len(x)
    scale = math.sqrt(periods_per_year)

    diff_step, v_mat, grad = _sharpe_diff_and_grad(x, y)
    psi_hat = _hac_cov_matrix(v_mat)
    se_step = math.sqrt(max(float(grad @ psi_hat @ grad) / T, 1e-18))
    t_signed = diff_step / se_step
    d_obs = abs(t_signed)

    # Circular block bootstrap with exact block-level HAC variance (Ledoit-Wolf Section 3.2)
    b = max(2, int(block_len))
    k_blocks = (T + b - 1) // b
    T_eff = k_blocks * b
    rng = np.random.default_rng(seed)

    t_boot_abs = np.empty(n_boot, dtype=float)
    t_boot_signed = np.empty(n_boot, dtype=float)
    diff_boot_ann = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        starts = rng.integers(0, T, size=k_blocks)
        idx = np.concatenate([np.arange(s, s + b) % T for s in starts])[:T_eff]
        xb = x[idx]
        yb = y[idx]
        db, vb, gb = _sharpe_diff_and_grad(xb, yb)
        # Exact covariance across the k_blocks independent resampled blocks
        vb_blk = vb.reshape(k_blocks, b, 4).sum(axis=1) / math.sqrt(b)
        psi_b = (vb_blk.T @ vb_blk) / k_blocks
        se_b = math.sqrt(max(float(gb @ psi_b @ gb) / T_eff, 1e-18))
        tb = (db - diff_step) / se_b
        t_boot_signed[i] = tb
        t_boot_abs[i] = abs(tb)
        diff_boot_ann[i] = db * scale

    p_two_sided = float((np.sum(t_boot_abs >= d_obs) + 1.0) / (n_boot + 1.0))
    p_one_sided_gt = float((np.sum(t_boot_signed >= t_signed) + 1.0) / (n_boot + 1.0))
    return {
        'delta_sharpe_ann': round(float(diff_step * scale), 4),
        'hac_se_ann': round(float(se_step * scale), 4),
        't_stat_hac': round(float(t_signed), 4),
        'p_two_sided_lw': round(p_two_sided, 4),
        'p_one_sided_lw': round(p_one_sided_gt, 4),
        'ci95_delta_sharpe_ann': [
            round(float(np.quantile(diff_boot_ann, 0.025)), 4),
            round(float(np.quantile(diff_boot_ann, 0.975)), 4),
        ],
    }


def _mdd_from_returns(r: np.ndarray) -> float:
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    return float(np.min(dd))


def _calmar_from_returns(r: np.ndarray, periods_per_year: float = 365.0) -> float:
    n = len(r)
    if n < 2:
        return 0.0
    total = float(np.prod(1.0 + r))
    ann_ret = total ** (periods_per_year / n) - 1.0 if total > 0 else -1.0
    mdd = abs(_mdd_from_returns(r))
    return float(ann_ret / max(mdd, 1e-6))


def _sortino_from_returns(r: np.ndarray, periods_per_year: float = 365.0) -> float:
    down = r[r < 0.0]
    if len(down) < 2:
        return float('nan')
    dd_std = float(np.sqrt(np.mean(down * down)))
    return float(np.mean(r) / max(dd_std, 1e-12) * math.sqrt(periods_per_year))


def _daily_turnover_from_replay(rep, start: str, n_days: int, initial_capital: float = 10000.0) -> np.ndarray:
    """Align daily traded notional / initial_capital to the n_days continuous decision series."""
    start_ts = pd.Timestamp(start)
    to = np.zeros(n_days, dtype=float)
    for t in rep.result.trades:
        day_ix = int((pd.Timestamp(t['timestamp']) - start_ts).total_seconds() // 86400)
        if 0 <= day_ix < n_days:
            to[day_ix] += float(t['value']) / initial_capital
    return to


def paired_structural_bootstrap(
    base_1d_1x: np.ndarray,
    cand_1d_1x: np.ndarray,
    *,
    base_1d_2x: np.ndarray | None = None,
    cand_1d_2x: np.ndarray | None = None,
    base_to_1d: np.ndarray | None = None,
    cand_to_1d: np.ndarray | None = None,
    base_net_1d: np.ndarray | None = None,
    cand_net_1d: np.ndarray | None = None,
    periods_per_year: float = 365.0,
    block_len: int = 14,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Joint paired stationary block bootstrap across risk, drawdown, friction, and bias metrics."""
    rb1 = np.asarray(base_1d_1x, dtype=float)
    rc1 = np.asarray(cand_1d_1x, dtype=float)
    T = len(rb1)
    boot_idx = stationary_block_bootstrap_indices(T, block_len=block_len, n_boot=n_boot, seed=seed)

    lw_1x = ledoit_wolf_sharpe_test(rb1, rc1, periods_per_year=periods_per_year, block_len=block_len, n_boot=n_boot, seed=seed)
    out: dict = {
        'n_days': int(T),
        'sharpe_1x_lw': lw_1x,
    }

    if base_1d_2x is not None and cand_1d_2x is not None:
        rb2 = np.asarray(base_1d_2x, dtype=float)
        rc2 = np.asarray(cand_1d_2x, dtype=float)
        out['sharpe_2x_lw'] = ledoit_wolf_sharpe_test(
            rb2, rc2, periods_per_year=periods_per_year, block_len=block_len, n_boot=n_boot, seed=seed + 1,
        )

    # Point estimates for MDD, Calmar, Sortino
    mdd_b, mdd_c = _mdd_from_returns(rb1), _mdd_from_returns(rc1)
    cal_b, cal_c = _calmar_from_returns(rb1, periods_per_year), _calmar_from_returns(rc1, periods_per_year)
    sor_b, sor_c = _sortino_from_returns(rb1, periods_per_year), _sortino_from_returns(rc1, periods_per_year)

    mdd_red_boot = np.empty(n_boot, dtype=float)
    cal_diff_boot = np.empty(n_boot, dtype=float)
    sor_diff_boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ix = boot_idx[b]
        r_b = rb1[ix]
        r_c = rc1[ix]
        mdd_red_boot[b] = abs(_mdd_from_returns(r_b)) - abs(_mdd_from_returns(r_c))
        cal_diff_boot[b] = _calmar_from_returns(r_c, periods_per_year) - _calmar_from_returns(r_b, periods_per_year)
        sor_diff_boot[b] = _sortino_from_returns(r_c, periods_per_year) - _sortino_from_returns(r_b, periods_per_year)

    out['mdd_reduction'] = {
        'base_mdd': round(mdd_b, 4),
        'cand_mdd': round(mdd_c, 4),
        'point_abs_mdd_reduction': round(abs(mdd_b) - abs(mdd_c), 4),
        'rel_mdd_reduction_pct': round(100.0 * (abs(mdd_b) - abs(mdd_c)) / max(abs(mdd_b), 1e-8), 2),
        'p_one_sided_improved': round(float(np.mean(mdd_red_boot <= 0.0)), 4),
        'ci95': [round(float(np.quantile(mdd_red_boot, 0.025)), 4), round(float(np.quantile(mdd_red_boot, 0.975)), 4)],
    }
    out['calmar_diff'] = {
        'base_calmar': round(cal_b, 3),
        'cand_calmar': round(cal_c, 3),
        'point_diff': round(cal_c - cal_b, 3),
        'p_one_sided_improved': round(float(np.mean(cal_diff_boot <= 0.0)), 4),
        'ci95': [round(float(np.quantile(cal_diff_boot, 0.025)), 3), round(float(np.quantile(cal_diff_boot, 0.975)), 3)],
    }
    out['sortino_diff'] = {
        'base_sortino': round(sor_b, 3),
        'cand_sortino': round(sor_c, 3),
        'point_diff': round(sor_c - sor_b, 3),
        'p_one_sided_improved': round(float(np.mean(sor_diff_boot <= 0.0)), 4),
        'ci95': [round(float(np.quantile(sor_diff_boot, 0.025)), 3), round(float(np.quantile(sor_diff_boot, 0.975)), 3)],
    }

    if base_to_1d is not None and cand_to_1d is not None:
        tb = np.asarray(base_to_1d, dtype=float)
        tc = np.asarray(cand_to_1d, dtype=float)
        to_diff = tb - tc  # positive means candidate reduced turnover
        to_boot = np.mean(to_diff[boot_idx], axis=1)
        out['turnover_reduction'] = {
            'base_mean_daily_to': round(float(np.mean(tb)), 5),
            'cand_mean_daily_to': round(float(np.mean(tc)), 5),
            'rel_reduction_pct': round(100.0 * float(np.mean(tb) - np.mean(tc)) / max(float(np.mean(tb)), 1e-12), 2),
            'p_one_sided_reduced': round(float(np.mean(to_boot <= 0.0)), 4),
            'ci95_daily_reduction': [round(float(np.quantile(to_boot, 0.025)), 5), round(float(np.quantile(to_boot, 0.975)), 5)],
        }

    if base_net_1d is not None and cand_net_1d is not None:
        nb = np.asarray(base_net_1d, dtype=float)
        nc = np.asarray(cand_net_1d, dtype=float)
        # Align lengths in case decision count differs by 1
        m = min(len(nb), len(nc))
        nb, nc = nb[:m], nc[:m]
        b_idx_n = stationary_block_bootstrap_indices(m, block_len=block_len, n_boot=n_boot, seed=seed + 2)
        bias_red_boot = np.abs(np.mean(nb[b_idx_n], axis=1)) - np.abs(np.mean(nc[b_idx_n], axis=1))
        out['net_bias_reduction'] = {
            'base_mean_net': round(float(np.mean(nb)), 4),
            'cand_mean_net': round(float(np.mean(nc)), 4),
            'abs_bias_reduction': round(float(abs(np.mean(nb)) - abs(np.mean(nc))), 4),
            'p_one_sided_reduced': round(float(np.mean(bias_red_boot <= 0.0)), 4),
        }

    return out


def run_rsi_structural_significance(out_dir: Path = OUT_DIR, n_boot: int = 2000, seed: int = DEFAULT_SEED) -> dict:
    """Replay key RSI structural mechanisms on the canonical M-window and run full paired inference.

    Returns both the structural comparison JSON and the daily return DataFrame (1x & 2x)
    for downstream multiple-testing evaluation.
    """
    from institutional_signals import structured_carry_momentum_scores
    from roles.rsi_20261115 import RSI_DIR
    from roles.rsi_20261115.causal_data import build_or_load_cache, load_execution_market, map_panel_to_exec, protocol_metadata
    from roles.rsi_20261115.evaluators import ExecutionHarness, evaluate_dual_universe_on_m, evaluate_score_grid_on_m

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = build_or_load_cache(forward=False)
    harness = ExecutionHarness(cache)
    scores_dir = RSI_DIR / 'runs' / 'scores'
    w16_g10 = np.load(scores_dir / 'width16_g10.npy')
    w16_g08 = np.load(scores_dir / 'width16_g08.npy')
    base = harness.ensure_baseline(w16_g10, w16_g08)

    w16_e08 = harness.to_exec(w16_g08)
    sc_ex = {'w16': w16_e08, 'w16_s': w16_e08, 'struct': harness.struct_exec}
    spec_ex = {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60}
    spec_ex_50 = {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.50}
    emas_ex = {'w16': 0.45, 'w16_s': 0.25}

    replays = {
        'baseline_w16_neural': base['neural_base'],
        'baseline_iter7_vhl15': base['iter7_base'],
        'baseline_iter8_multiscale': base['iter8_base'],
    }

    # Gen 10 Pure Neural (dual_ma + dd_corr throttle)
    replays['gen10_pn_dual_ma_dd_corr'] = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data,
        {'w16': w16_e08, 'w16_s': w16_e08},
        {'neural_weights': {'w16': 2.0, 'w16_s': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=emas_ex,
        dd_trigger=-0.015, dd_tvol_min=0.035, dd_slope=0.5,
        corr_trigger=0.65, corr_tvol_min=0.032, corr_slope=0.12,
        net_neutral_mode='dual_ma_neutral', bear_ma_days=50,
    )

    # Gen 9 16-coin Dollar-Neutral reference
    replays['gen9_dn16_canonical'] = evaluate_score_grid_on_m(
        harness.exec_market, harness.exec_data, sc_ex, spec_ex,
        harness.canon, harness.saved_decisions,
        cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
        score_ema_alphas=emas_ex, net_neutral_mode='dollar_neutral',
    )

    # Gen 10 structural execution mechanisms
    for name, sp, kw in [
        ('gen10_dn_no_reinflate', spec_ex_50, dict(net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate')),
        ('gen10_cont_trend_no_reinflate', spec_ex, dict(net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='no_reinflate')),
        ('gen10_cont_trend_conv_gate', spec_ex, dict(net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate')),
    ]:
        replays[name] = evaluate_score_grid_on_m(
            harness.exec_market, harness.exec_data, sc_ex, sp,
            harness.canon, harness.saved_decisions,
            cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
            score_ema_alphas=emas_ex, bear_ma_days=50, **kw,
        )

    # Gen 11 Dual-Universe Sleeve Matching (w16@16c + struct@60c)
    proto = protocol_metadata()
    tr_syms = list(proto['training_symbols'])
    td_syms = list(proto['trading_symbols'])
    mkt60, data60 = load_execution_market(tr_syms, ROOT / 'data', '2026-09-01')
    w16_60 = map_panel_to_exec(cache['timestamps'], tr_syms, mkt60, w16_g08)
    struct_60 = structured_carry_momentum_scores(mkt60)

    for name, kw in [
        ('gen11_du20m_dn_no_reinflate', dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='no_reinflate')),
        ('gen11_du20m_dn_conv_gate', dict(min_dqv=20e6, net_neutral_mode='dollar_neutral', sleeve_combine_mode='conviction_gate')),
        ('gen11_du20m_dual_ma_no_reinflate', dict(min_dqv=20e6, net_neutral_mode='dual_ma_neutral', sleeve_combine_mode='no_reinflate')),
        ('gen11_du50m_cont_conv_gate', dict(min_dqv=50e6, net_neutral_mode='cont_trend_neutral', sleeve_combine_mode='conviction_gate')),
    ]:
        replays[name] = evaluate_dual_universe_on_m(
            mkt60, data60, w16_60, struct_60, td_syms, harness.canon,
            neural_fraction=0.60, non_tier1_slippage=0.0009, **kw,
        )

    # Optional Gen 14 SOTA saved score panels (pure neural + exec blend) for RSI family completeness
    for sota_tag in ('gen14_tabm', 'gen14_timemixer', 'gen14_ridge', 'gen13_smooth_cross_mamba'):
        p = scores_dir / f'{sota_tag}_g08.npy'
        if p.is_file():
            sc = harness.to_exec(np.load(p))
            replays[f'{sota_tag}_pn'] = evaluate_score_grid_on_m(
                harness.exec_market, harness.exec_data, {'cand': sc},
                {'neural_weights': {'cand': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
                harness.canon, harness.saved_decisions,
            )

    def _pack(key: str) -> dict:
        ev = replays[key]
        c1 = ev['continuous_series'][1]
        c2 = ev['continuous_series'][2]
        r1_1x = c1['rets_1d']
        r1_2x = c2['rets_1d']
        to_1d = _daily_turnover_from_replay(c1['rep'], '2024-01-01', len(r1_1x))
        net_1d = c1['rep'].decisions['net'].to_numpy(dtype=float)
        return {'r1_1x': r1_1x, 'r1_2x': r1_2x, 'to_1d': to_1d, 'net_1d': net_1d, 'metrics': ev['metrics']}

    packs = {k: _pack(k) for k in replays}

    pairs = [
        ('PN_risk_fix_vs_w16', 'baseline_w16_neural', 'gen10_pn_dual_ma_dd_corr'),
        ('ContTrend_NoReinflate_vs_Iter8', 'baseline_iter8_multiscale', 'gen10_cont_trend_no_reinflate'),
        ('ContTrend_ConvGate_vs_Iter8', 'baseline_iter8_multiscale', 'gen10_cont_trend_conv_gate'),
        ('DN16_NoReinflate_vs_DN16_Canon', 'gen9_dn16_canonical', 'gen10_dn_no_reinflate'),
        ('DU20m_DN_NoReinflate_vs_DN16_Canon', 'gen9_dn16_canonical', 'gen11_du20m_dn_no_reinflate'),
        ('DU20m_DN_ConvGate_vs_DN16_Canon', 'gen9_dn16_canonical', 'gen11_du20m_dn_conv_gate'),
        ('DU20m_DualMA_NoReinflate_vs_Iter8', 'baseline_iter8_multiscale', 'gen11_du20m_dual_ma_no_reinflate'),
        ('DU50m_Cont_ConvGate_vs_Iter8', 'baseline_iter8_multiscale', 'gen11_du50m_cont_conv_gate'),
    ]

    pair_results = {}
    rows = []
    for label, b_key, c_key in pairs:
        pb, pc = packs[b_key], packs[c_key]
        st = paired_structural_bootstrap(
            pb['r1_1x'], pc['r1_1x'],
            base_1d_2x=pb['r1_2x'], cand_1d_2x=pc['r1_2x'],
            base_to_1d=pb['to_1d'], cand_to_1d=pc['to_1d'],
            base_net_1d=pb['net_1d'], cand_net_1d=pc['net_1d'],
            periods_per_year=365.0, block_len=14, n_boot=n_boot, seed=seed,
        )
        pair_results[label] = {'base': b_key, 'cand': c_key, 'tests': st}
        rows.append({
            'comparison': label,
            'base': b_key,
            'cand': c_key,
            'dSR_1x': st['sharpe_1x_lw']['delta_sharpe_ann'],
            'p_LW_1x_1s': st['sharpe_1x_lw']['p_one_sided_lw'],
            'dSR_2x': st['sharpe_2x_lw']['delta_sharpe_ann'],
            'p_LW_2x_1s': st['sharpe_2x_lw']['p_one_sided_lw'],
            'base_mdd': st['mdd_reduction']['base_mdd'],
            'cand_mdd': st['mdd_reduction']['cand_mdd'],
            'mdd_red_pct': st['mdd_reduction']['rel_mdd_reduction_pct'],
            'p_mdd_1s': st['mdd_reduction']['p_one_sided_improved'],
            'dCalmar': st['calmar_diff']['point_diff'],
            'p_calmar_1s': st['calmar_diff']['p_one_sided_improved'],
            'to_red_pct': st['turnover_reduction']['rel_reduction_pct'],
            'p_to_1s': st['turnover_reduction']['p_one_sided_reduced'],
            'base_net': st['net_bias_reduction']['base_mean_net'],
            'cand_net': st['net_bias_reduction']['cand_mean_net'],
            'p_net_1s': st['net_bias_reduction']['p_one_sided_reduced'],
        })

    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(out_dir / 'structural_significance_table.csv', index=False)

    # Save RSI daily returns (1x & 2x) for multiple-testing Family C
    dates = pd.date_range('2024-01-01', periods=len(packs['baseline_w16_neural']['r1_1x']), freq='1D')
    ret_1x_df = pd.DataFrame({k: v['r1_1x'] for k, v in packs.items()}, index=dates)
    ret_2x_df = pd.DataFrame({k: v['r1_2x'] for k, v in packs.items()}, index=dates)
    ret_1x_df.to_csv(out_dir / 'rsi_m_returns_1x.csv')
    ret_2x_df.to_csv(out_dir / 'rsi_m_returns_2x.csv')

    payload = {
        'pairs': pair_results,
        'summary_table': rows,
    }
    (out_dir / 'structural_significance_summary.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8',
    )
    return {
        'payload': payload,
        'ret_1x_df': ret_1x_df,
        'ret_2x_df': ret_2x_df,
    }


if __name__ == '__main__':
    res = run_rsi_structural_significance()
    print(pd.DataFrame(res['payload']['summary_table']).to_string(index=False))
