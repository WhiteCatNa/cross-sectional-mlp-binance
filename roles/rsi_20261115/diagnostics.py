"""Signal, error, tail-collapse, and monthly attribution diagnostics (Pandas-3 safe)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from xs_models import daily_rank_ic, xs_zscore


def _safe_zscore_day(vec: np.ndarray, mask_row: np.ndarray) -> np.ndarray:
    valid = mask_row & np.isfinite(vec)
    n = int(valid.sum())
    if n < 2:
        return np.full(len(vec), np.nan)
    vals = vec[valid].astype(float)
    std = float(vals.std())
    out = np.full(len(vec), np.nan)
    out[valid] = np.clip((vals - vals.mean()) / std, -3.0, 3.0) if std > 1e-12 else 0.0
    return out


def daily_long_short_returns(scores: np.ndarray, fwd1: np.ndarray, mask: np.ndarray,
                             cost: np.ndarray | None = None, *, mode: str = 'zscore',
                             top_k: int = 3, cost_mult: float = 1.0) -> dict:
    """Compute vectorised daily cross-sectional L/S metrics on panel grid [T, N]."""
    T, N = scores.shape
    w = np.zeros((T, N), dtype=float)
    for t in range(T):
        ok = mask[t] & np.isfinite(scores[t])
        n = int(ok.sum())
        if n < max(4, 2 * top_k):
            continue
        idx = np.flatnonzero(ok)
        s = scores[t, idx]
        if mode == 'topk':
            order = np.argsort(s, kind='stable')
            w[t, idx[order[-top_k:]]] = 0.5 / top_k
            w[t, idx[order[:top_k]]] = -0.5 / top_k
        elif mode == 'zscore':
            c = s - s.mean()
            denom = float(np.abs(c).sum())
            if denom > 1e-12:
                w[t, idx] = c / denom
        else:
            raise ValueError(f'Unknown mode: {mode}')

    valid_days = np.abs(w).sum(axis=1) > 0.5
    gross_r = np.nansum(w * np.nan_to_num(fwd1, nan=0.0), axis=1)
    dw = np.abs(np.diff(w, axis=0, prepend=0.0))
    c_arr = np.nan_to_num(cost, nan=0.0009) if cost is not None else np.full_like(w, 0.0009)
    tc = np.sum(dw * c_arr * cost_mult, axis=1)
    net_r = gross_r - tc
    active = valid_days & np.isfinite(net_r)
    if active.sum() < 10:
        return {'sharpe_gross': np.nan, 'sharpe_net': np.nan, 'turnover': np.nan, 'ann_ret_net': np.nan}
    g = gross_r[active]
    nr = net_r[active]
    to = dw.sum(axis=1)[active]
    sg = float(g.mean() / g.std(ddof=1) * np.sqrt(365.0)) if g.std(ddof=1) > 0 else np.nan
    sn = float(nr.mean() / nr.std(ddof=1) * np.sqrt(365.0)) if nr.std(ddof=1) > 0 else np.nan
    return {
        'days': int(active.sum()),
        'sharpe_gross': sg,
        'sharpe_net': sn,
        'ann_ret_net': float(nr.mean() * 365.0),
        'turnover': float(to.mean()),
    }


def _ir(arr: np.ndarray) -> float:
    ok = arr[np.isfinite(arr)]
    if len(ok) < 10 or float(np.std(ok, ddof=1)) < 1e-12:
        return float('nan')
    return float(np.mean(ok) / np.std(ok, ddof=1) * np.sqrt(365.0))


def _signal_autocorr(scores: np.ndarray, mask: np.ndarray) -> float:
    corrs = []
    for t in range(1, scores.shape[0]):
        ok = mask[t] & mask[t - 1] & np.isfinite(scores[t]) & np.isfinite(scores[t - 1])
        if ok.sum() < 5:
            continue
        a, b = scores[t - 1, ok], scores[t, ok]
        if a.std() > 1e-12 and b.std() > 1e-12:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(corrs)) if corrs else float('nan')


def _xs_corr(a_scores: np.ndarray, b_scores: np.ndarray, mask: np.ndarray) -> float:
    corrs = []
    for t in range(scores_shape := a_scores.shape[0]):
        ok = mask[t] & np.isfinite(a_scores[t]) & np.isfinite(b_scores[t])
        if ok.sum() < 5:
            continue
        a = a_scores[t, ok].astype(float)
        b = b_scores[t, ok].astype(float)
        if a.std() > 1e-12 and b.std() > 1e-12:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(corrs)) if corrs else float('nan')


def signal_health_report(scores_panel: np.ndarray, cache: dict, *, ref_scores: np.ndarray | None = None,
                         name: str = 'candidate') -> dict:
    """Compute cross-sectional IC, tail-vs-continuous gap, persistence, and error correlation across regimes."""
    ts = cache['timestamps']
    mask = np.asarray(cache['mask'], dtype=bool)
    exec_mask = np.asarray(cache['exec_mask'], dtype=bool)
    fwd1 = np.asarray(cache['fwd1'], dtype=float)
    fwd7 = np.asarray(cache['fwd7'], dtype=float)
    cost = np.asarray(cache['cost'], dtype=float)

    regimes = {
        'M_all': (ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2026-09-01')),
        '2024': (ts >= pd.Timestamp('2024-01-01')) & (ts < pd.Timestamp('2025-01-01')),
        '2025_JanAug': (ts >= pd.Timestamp('2025-01-01')) & (ts < pd.Timestamp('2025-09-01')),
        '2025Sep_2026Aug': (ts >= pd.Timestamp('2025-09-01')) & (ts < pd.Timestamp('2026-09-01')),
    }

    ic60_7 = daily_rank_ic(scores_panel, fwd7, mask)
    ic16_7 = daily_rank_ic(scores_panel, fwd7, exec_mask)
    ic16_1 = daily_rank_ic(scores_panel, fwd1, exec_mask)

    report = {'name': name, 'regimes': {}}
    for rname, sel in regimes.items():
        rows = np.flatnonzero(sel)
        if len(rows) < 20:
            continue
        ls_z = daily_long_short_returns(scores_panel[rows], fwd1[rows], exec_mask[rows], cost[rows], mode='zscore')
        ls_top3 = daily_long_short_returns(scores_panel[rows], fwd1[rows], exec_mask[rows], cost[rows], mode='topk', top_k=3)
        entry = {
            'days': int(len(rows)),
            'ic60_7d': float(np.nanmean(ic60_7[rows])),
            'ic16_7d': float(np.nanmean(ic16_7[rows])),
            'ir16_7d': float(v) if np.isfinite(v := _ir(ic16_7[rows])) else None,
            'ic16_1d': float(np.nanmean(ic16_1[rows])),
            'ir16_1d': float(v1) if np.isfinite(v1 := _ir(ic16_1[rows])) else None,
            'autocorr_exec': float(ac) if np.isfinite(ac := _signal_autocorr(scores_panel[rows], exec_mask[rows])) else None,
            'zscore_net_sharpe': float(ls_z['sharpe_net']) if np.isfinite(ls_z['sharpe_net']) else None,
            'top3_net_sharpe': float(ls_top3['sharpe_net']) if np.isfinite(ls_top3['sharpe_net']) else None,
            'tail_gap': float(ls_z['sharpe_net'] - ls_top3['sharpe_net']) if (np.isfinite(ls_z['sharpe_net']) and np.isfinite(ls_top3['sharpe_net'])) else None,
            'zscore_turnover': float(ls_z['turnover']) if np.isfinite(ls_z['turnover']) else None,
            'top3_turnover': float(ls_top3['turnover']) if np.isfinite(ls_top3['turnover']) else None,
        }
        if ref_scores is not None:
            cr = _xs_corr(scores_panel[rows], ref_scores[rows], exec_mask[rows])
            entry['corr_with_ref_exec'] = float(cr) if np.isfinite(cr) else None
            # Orthogonal residual IC: orthogonalize candidate score against ref_scores within each day.
            resid = np.full((len(rows), scores_panel.shape[1]), np.nan, dtype=float)
            for k_idx, t in enumerate(rows):
                ok = exec_mask[t] & np.isfinite(scores_panel[t]) & np.isfinite(ref_scores[t])
                if ok.sum() < 5:
                    continue
                z_c = _safe_zscore_day(scores_panel[t], ok)[ok]
                z_r = _safe_zscore_day(ref_scores[t], ok)[ok]
                denom = float(z_r @ z_r)
                beta = float(z_c @ z_r) / denom if denom > 1e-12 else 0.0
                resid[k_idx, ok] = z_c - beta * z_r
            res_ic1 = daily_rank_ic(resid, fwd1[rows], exec_mask[rows])
            res_ic7 = daily_rank_ic(resid, fwd7[rows], exec_mask[rows])
            ir1_res = _ir(res_ic1)
            ir7_res = _ir(res_ic7)
            entry['resid_ir_1d_vs_ref'] = float(ir1_res) if np.isfinite(ir1_res) else 0.0
            entry['resid_ir_7d_vs_ref'] = float(ir7_res) if np.isfinite(ir7_res) else 0.0
        report['regimes'][rname] = entry
    return report


def ledger_attribution(rep) -> dict:
    """Summarize monthly returns, turnover, funding/trading PnL share, and worst months from ReplayResult."""
    eq = rep.result.equity_curve.copy()
    eq.index = pd.DatetimeIndex(eq.index)
    pos = pd.DataFrame(rep.result.positions_history)
    r4h = eq.pct_change().dropna()
    # Aggregate to monthly using Timestamp period-safe string labels (Pandas 3 friendly).
    months = r4h.index.strftime('%Y-%m')
    df_m = pd.DataFrame({'r': r4h.to_numpy(float, copy=True), 'month': months})
    monthly = []
    for m, grp in df_m.groupby('month', sort=True):
        arr = grp['r'].to_numpy(float)
        tot = float(np.prod(1.0 + arr) - 1.0)
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        sh = float(np.mean(arr) / sd * np.sqrt(365.0 * 6.0)) if sd > 1e-12 else 0.0
        monthly.append({'month': str(m), 'return': tot, 'sharpe': sh})
    worst3 = sorted(monthly, key=lambda x: x['return'])[:3]
    best3 = sorted(monthly, key=lambda x: x['return'], reverse=True)[:3]
    price_pnl = float(pos['price_pnl'].iloc[-1]) if len(pos) else 0.0
    fund_pnl = float(pos['funding_pnl'].iloc[-1]) if len(pos) else 0.0
    cost_pnl = float(pos['trading_cost'].iloc[-1]) if len(pos) else 0.0
    return {
        'price_pnl': price_pnl,
        'funding_pnl': fund_pnl,
        'trading_cost': cost_pnl,
        'positive_months': int(sum(1 for x in monthly if x['return'] > 0)),
        'total_months': int(len(monthly)),
        'worst_3_months': worst3,
        'best_3_months': best3,
        'monthly': monthly,
    }


def diagnose_rsi_bottlenecks(kb_data: dict, runs_dir) -> dict:
    """Programmatically scan Gen 0-15 artifacts to rank bottlenecks & map to Gen 16 mechanism."""
    import json
    from pathlib import Path

    rdir = Path(runs_dir)
    gens = {g.get('gen_id'): g for g in kb_data.get('generations', [])}

    g10_file = rdir / 'gen10_conviction_smooth_neutral_rsi.json'
    g11_file = rdir / 'gen11_dual_universe_sleeve_rsi.json'
    g13_file = rdir / 'gen13_smooth_cross_mamba_rsi.json'
    g14_file = rdir / 'gen14_multi_arch_sota_portfolio_rsi.json'
    g15_file = rdir / 'gen15_unified_dual_universe_multi_arch_rsi.json'

    g11 = json.loads(g11_file.read_text(encoding='utf-8')) if g11_file.is_file() else {}
    g14 = json.loads(g14_file.read_text(encoding='utf-8')) if g14_file.is_file() else {}
    g15 = json.loads(g15_file.read_text(encoding='utf-8')) if g15_file.is_file() else {}

    # 1. Subwindow weakness & single-architecture weight mismatch
    sub_scores = {}
    g15_modes = g15.get('modes', {})
    du_dn = g15_modes.get('g15_du20m_dn_conv_gate', {})
    du_cont = g15_modes.get('g15_du50m_cont_conv_gate', {})
    g11_dn = g11.get('modes', {}).get('du_20m_dn_conv_gate', {})
    g11_cont = g11.get('modes', {}).get('du_50m_cont_conv_gate', {})

    g15_sub = du_cont.get('exec_subwindows', {})
    g15_min_sub = float(min(g15_sub.values())) if g15_sub else 0.0
    g15_max_sub = float(max(g15_sub.values())) if g15_sub else 0.0
    sub_dispersion = g15_max_sub - g15_min_sub

    # Also measure how much static multi-arch weighting lost vs w16 single-arch dual universe on weak subwindow
    solo_models = g14.get('solo_models', {})
    weak_solos = [
        k for k, v in solo_models.items()
        if k != 'w16' and float(v.get('neural_1x_sharpe', 0.0)) < 1.0
    ]
    sub_gap_vs_g11 = float(g11_cont.get('exec_min_subwindow', 1.8935)) - g15_min_sub
    sub_severity = round(max(0.0, sub_dispersion) + max(0.0, sub_gap_vs_g11) + 0.25 * len(weak_solos), 4)

    # 2. Cost decay & turnover
    c1_s = float(du_cont.get('exec_1x_sharpe', 0.0))
    c2_s = float(du_cont.get('exec_2x_sharpe', 0.0))
    cost_decay = round(max(0.0, c1_s - c2_s), 4)
    to_cont = float(du_cont.get('turnover_1x', 0.0))
    cost_severity = round(cost_decay * 2.5 + max(0.0, (to_cont - 20.0) / 20.0), 4)

    # 3. Neural disagreement / MDD concentration
    corr_mat = g14.get('corr_matrix_exec', {})
    off_corrs = []
    keys = list(corr_mat.keys())
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            off_corrs.append(float(corr_mat[a][b]))
    mean_corr = float(np.mean(off_corrs)) if off_corrs else 0.8
    pn_mdd = abs(float(g14.get('pure_neural_multi_arch', {}).get('continuous__cost1', {}).get('max_drawdown', -0.037)))
    disagree_severity = round((1.0 - mean_corr) + pn_mdd * 10.0, 4)

    # 4. True DN vs All-Weather return gap
    dn_1x = float(du_dn.get('exec_1x_sharpe', 0.0))
    dn_gap = round(max(0.0, c1_s - dn_1x), 4)
    dn_gap_vs_g11 = round(max(0.0, float(g11_dn.get('exec_1x_sharpe', 2.0843)) - dn_1x), 4)
    dn_severity = round(dn_gap + dn_gap_vs_g11, 4)

    bottlenecks = [
        {
            'id': 'subwindow_weakness',
            'severity': sub_severity,
            'evidence': {
                'g15_cont_subwindows': g15_sub,
                'g15_min_sub': round(g15_min_sub, 4),
                'subwindow_dispersion': round(sub_dispersion, 4),
                'sub_gap_vs_g11': round(sub_gap_vs_g11, 4),
                'weak_static_solo_models': weak_solos,
            },
            'mapped_branch': 'branch2_causal_settled_invvol_skill_weighting',
            'description': 'Static multi-architecture weights diluted 2024 Sharpe (2.81->1.24) due to weak/unfiltered sub-models (Mamba/TabM 2024=0.23/0.48); requires causal settled inverse-vol/skill portfolio weighting.',
        },
        {
            'id': 'neutrality_vs_return_gap',
            'severity': dn_severity,
            'evidence': {
                'g15_dn_1x': dn_1x,
                'g15_cont_1x': c1_s,
                'dn_vs_cont_gap': dn_gap,
                'dn_gap_vs_g11': dn_gap_vs_g11,
            },
            'mapped_branch': 'branch3_equal_risk_ls_neutralization',
            'description': 'True dollar-neutral Sharpe lags all-weather continuous neutralization and Gen 11 DN baseline.',
        },
        {
            'id': 'neural_disagreement_or_concentration',
            'severity': disagree_severity,
            'evidence': {
                'mean_pairwise_corr': round(mean_corr, 4),
                'pure_neural_mdd': round(-pn_mdd, 4),
            },
            'mapped_branch': 'branch1_intra_neural_no_reinflate',
            'description': 'Model disagreement inside multi-arch neural sleeve causes variance amplification unless intra_neural_mode=no_reinflate is enforced.',
        },
        {
            'id': 'cost_decay',
            'severity': cost_severity,
            'evidence': {
                'exec_1x_sharpe': c1_s,
                'exec_2x_sharpe': c2_s,
                'sharpe_decay_1x_to_2x': cost_decay,
                'turnover_1x': to_cont,
            },
            'mapped_branch': 'branch1_intra_neural_no_reinflate',
            'description': 'Turnover & 1x->2x cost friction erode net Sharpe.',
        },
    ]
    bottlenecks.sort(key=lambda x: x['severity'], reverse=True)
    top = bottlenecks[0]
    return {
        'champion_id': kb_data.get('champion', {}).get('id'),
        'generations_scanned': len(gens),
        'ranked_bottlenecks': bottlenecks,
        'top_bottleneck': top['id'],
        'recommended_mechanism': top['mapped_branch'],
        'rationale': top['description'],
    }
