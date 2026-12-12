"""Canonical institutional replay evaluator, C0 risk guard audit, paired bootstrap, and gated forward OOS check."""
from __future__ import annotations

import contextlib
import importlib.util
import socket
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from roles.rsi_20261115 import (
    COST_MULTIPLIERS,
    FORWARD_WINDOW,
    FROZEN_ROOT,
    ROOT,
    RSI_DIR,
    WINDOWS_M,
)
from roles.rsi_20261115.causal_data import atomic_json_write, load_execution_market, map_panel_to_exec, protocol_metadata
import institutional_execution as ie
from institutional_signals import structured_carry_momentum_scores


def load_canonical_metrics():
    """Import canonical account equity metrics module cleanly."""
    path = FROZEN_ROOT / 'roles/continuous_account_20261109/run_02/source_final/metrics.py'
    if not path.is_file():
        path = RSI_DIR / 'canonical_metrics.py'
    spec = importlib.util.spec_from_file_location('rsi_canonical_metrics', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['rsi_canonical_metrics'] = mod
    spec.loader.exec_module(mod)
    return mod


def load_saved_baseline_decisions(span_name: str, cost_mult: int) -> pd.DataFrame | None:
    """Load frozen baseline decisions for exact common-eligibility E_s parity checks."""
    if span_name == 'continuous':
        folder = FROZEN_ROOT / 'roles/continuous_account_20261109/run_02/runs' / f'legacy__cost{cost_mult}__tft_rank_cost_state'
    elif span_name == 'forward_oos':
        folder = ROOT / 'roles/forward_oos_20261114/ledgers' / f'baseline_16w__cost{cost_mult}'
    else:
        folder = FROZEN_ROOT / 'local_runs/tft_ablation_20261108_02/evaluation/runs' / f'{span_name}__cost{cost_mult}__tft_rank_cost_state'
    path = folder / 'decisions.csv.gz'
    if not path.is_file():
        return None
    return pd.read_csv(path, parse_dates=['signal_time'])


def audit_replay(rep: ie.ReplayResult, cost_mult: int, symbols: list[str], canon_mod, start: str,
                 saved_decisions: pd.DataFrame | None = None) -> dict:
    """Enforce C0 risk caps, cash identity, delay=4h, flat terminal weights, and E_s parity."""
    pos = pd.DataFrame(rep.result.positions_history)
    trades = pd.DataFrame(rep.result.trades)
    funding = rep.result.funding_history
    dec = rep.decisions

    cash_err = float(np.abs(pos['equity'] - (10000.0 + pos['price_pnl'] + pos['funding_pnl'] - pos['trading_cost'])).max())
    if cash_err > 1e-6:
        raise ValueError(f'Cash identity failed: {cash_err}')
    if len(trades):
        if not np.allclose(trades['cost'], trades['value'] * 0.0009 * cost_mult, atol=1e-9, rtol=1e-10):
            raise ValueError('Trading cost rate mismatch')
        if abs(float(trades['cost'].sum()) - float(pos['trading_cost'].iloc[-1])) > 1e-6:
            raise ValueError('Trading cost sum mismatch')
        if float(trades.groupby('symbol')['units_change'].sum().abs().max()) > 1e-7:
            raise ValueError('Terminal units not flat')
    if len(funding):
        if abs(float(funding['pnl'].sum()) - float(pos['funding_pnl'].iloc[-1])) > 1e-6:
            raise ValueError('Funding PnL sum mismatch')
    if float(np.abs(pos[symbols].iloc[-1]).max()) > 1e-12:
        raise ValueError('Terminal position weights not flat')
    if not ((dec['execution_time'] - dec['signal_time']) == pd.Timedelta(hours=4)).all():
        raise ValueError('Execution delay != 4h')

    e_parity = None
    if saved_decisions is not None:
        e_cols = [f'E_{s}' for s in symbols]
        ts_ok = (pd.to_datetime(dec['signal_time']).reset_index(drop=True)
                 == pd.to_datetime(saved_decisions['signal_time']).reset_index(drop=True)).all()
        e_ok = dec[e_cols].reset_index(drop=True).equals(saved_decisions[e_cols].reset_index(drop=True))
        if not (ts_ok and e_ok):
            raise ValueError('Common eligibility E_s diverged from frozen baseline decisions')
        e_parity = True

    w_mat = dec[[f'w_{s}' for s in symbols]].to_numpy(dtype=float)
    max_gross = float(np.abs(w_mat).sum(axis=1).max())
    mean_gross = float(np.abs(w_mat).sum(axis=1).mean())
    max_net = float(np.abs(w_mat.sum(axis=1)).max())
    max_coin = float(np.abs(w_mat).max())
    max_vol = float(dec['ex_ante_vol'].max())
    if max_gross > 3.0 + 1e-9 or max_net > 0.5 + 1e-9 or max_coin > 0.2 + 1e-9 or max_vol > 0.05 + 1e-9:
        raise ValueError(f'C0 risk cap violated: gross={max_gross}, net={max_net}, coin={max_coin}, vol={max_vol}')

    c_stats, _ = canon_mod.equity_stats(rep.result.equity_curve, start, 10000.0)
    sharpe_diff = abs(float(rep.result.metrics['sharpe_ratio']) - float(c_stats['sharpe_ratio']))
    if sharpe_diff > 1e-9:
        raise ValueError(f'Canonical Sharpe mismatch: {sharpe_diff}')
    return {
        'status': 'passed',
        'common_eligibility_parity': e_parity,
        'decision_days': int(len(dec)),
        'mean_gross': mean_gross,
        'max_gross': max_gross,
        'max_net': max_net,
        'max_coin': max_coin,
        'max_ex_ante_vol': max_vol,
        'canonical_stats': {k: float(v) if isinstance(v, (int, float, np.number)) else v for k, v in c_stats.items()},
    }


def extract_daily_and_4h_returns(rep: ie.ReplayResult, start: str, canon_mod) -> tuple[np.ndarray, np.ndarray]:
    """Return (rets_4h [n_days, 6], rets_1d [n_days]) aligned with continuous equity."""
    full_eq = canon_mod.with_initial(rep.result.equity_curve, start, 10000.0)
    r4 = full_eq.pct_change().iloc[1:].to_numpy(dtype=float)
    if len(r4) % 6 != 0:
        raise ValueError(f'Expected multiple of 6 4h bars, got {len(r4)}')
    rets_4h = r4.reshape(-1, 6)
    rets_1d = np.prod(1.0 + rets_4h, axis=1) - 1.0
    return rets_4h, rets_1d


def paired_block_bootstrap(base_4h: np.ndarray, cand_4h: np.ndarray,
                           base_1d: np.ndarray, cand_1d: np.ndarray,
                           block_days: int = 14, replicates: int = 2000,
                           seed: int = 20261115) -> dict:
    """Stationary circular paired block bootstrap comparing candidate vs baseline."""
    T = len(base_1d)
    if base_4h.shape != (T, 6) or cand_4h.shape != (T, 6) or len(cand_1d) != T:
        raise ValueError('Mismatched shapes in paired_block_bootstrap')
    n_blocks = (T + block_days - 1) // block_days
    rng = np.random.default_rng(seed)

    def _s4(arr, ix):
        r = arr[ix].reshape(-1)
        sd = float(np.std(r, ddof=1))
        return float(np.mean(r) / sd * np.sqrt(365.0 * 6.0)) if sd > 1e-12 else np.nan

    def _s1(arr, ix):
        r = arr[ix]
        sd = float(np.std(r, ddof=1))
        return float(np.mean(r) / sd * np.sqrt(365.0)) if sd > 1e-12 else np.nan

    d4 = np.empty(replicates, dtype=float)
    d1 = np.empty(replicates, dtype=float)
    for b in range(replicates):
        starts = rng.integers(0, T, size=n_blocks)
        ix = np.concatenate([np.arange(s, s + block_days) % T for s in starts])[:T]
        d4[b] = _s4(cand_4h, ix) - _s4(base_4h, ix)
        d1[b] = _s1(cand_1d, ix) - _s1(base_1d, ix)
    v4 = d4[np.isfinite(d4)]
    v1 = d1[np.isfinite(d1)]
    return {
        'block_days': int(block_days),
        'replicates': int(replicates),
        'mean_delta_sharpe_4h': float(np.mean(v4)),
        'ci95_delta_sharpe_4h': [float(np.quantile(v4, 0.025)), float(np.quantile(v4, 0.975))],
        'p_cand_gt_base_4h': float(np.mean(v4 > 0.0)),
        'p_one_sided_4h': float(np.mean(v4 <= 0.0)),
        'mean_delta_sharpe_1d': float(np.mean(v1)),
        'p_one_sided_1d': float(np.mean(v1 <= 0.0)),
    }


def _scale_intra_neural(neural_acc: np.ndarray, cov: np.ndarray, mode: str) -> np.ndarray:
    """Normalize blended neural vector, preserving natural orthogonal disagreement when mode='no_reinflate'."""
    if mode == 'canonical':
        return ie.scale(neural_acc, cov, 0.1)
    if mode == 'no_reinflate':
        if not np.any(neural_acc):
            return neural_acc.copy()
        v_in = float(np.sqrt(max(float(neural_acc @ cov @ neural_acc), 1e-12)))
        return neural_acc * (0.1 / v_in) if v_in > 0.1 else neural_acc
    raise ValueError(f'Unknown intra_neural_mode: {mode}')


def _cap_vol_gross(w: np.ndarray, cov: np.ndarray, max_vol: float, max_gross: float = 3.0) -> tuple[np.ndarray, float]:
    """Scale weights down only if natural volatility or gross leverage exceeds caps."""
    w = np.asarray(w, dtype=float)
    if not np.any(w):
        return w.copy(), 0.0
    v_nat = float(np.sqrt(max(float(w @ cov @ w), 1e-12)))
    eff_vol = min(v_nat, float(max_vol))
    out = w * (float(max_vol) / v_nat) if v_nat > float(max_vol) else w.copy()
    g_nat = float(np.abs(out).sum())
    if g_nat > float(max_gross):
        out = out * (float(max_gross) / g_nat)
    return out, eff_vol


def _combine_sleeves(
    slv_neural: np.ndarray,
    slv_fac: np.ndarray,
    cov: np.ndarray,
    nf: float,
    has_both: bool,
    tvol: float,
    eff_tvol: float,
    sleeve_combine_mode: str,
    intra_neural_mode: str,
) -> tuple[np.ndarray, float]:
    """Combine neural and factor sleeves while optionally preserving intra- and inter-sleeve disagreement cancellation."""
    if not has_both:
        raw = nf * slv_neural + (1.0 - nf) * slv_fac
        if intra_neural_mode == 'no_reinflate':
            return _cap_vol_gross(raw * (eff_tvol / 0.1), cov, eff_tvol, max_gross=3.0)
        return ie.scale(raw, cov, eff_tvol, max_gross=3.0), eff_tvol
    if sleeve_combine_mode == 'canonical':
        raw = nf * slv_neural + (1.0 - nf) * slv_fac
        if intra_neural_mode == 'no_reinflate':
            return _cap_vol_gross(raw * (eff_tvol / 0.1), cov, eff_tvol, max_gross=3.0)
        return ie.scale(raw, cov, eff_tvol, max_gross=3.0), eff_tvol
    if sleeve_combine_mode == 'no_reinflate':
        if intra_neural_mode == 'no_reinflate':
            w_n, _ = _cap_vol_gross(slv_neural * (tvol / 0.1), cov, tvol, max_gross=3.0)
        else:
            w_n = ie.scale(slv_neural, cov, tvol, max_gross=3.0)
        w_f = ie.scale(slv_fac, cov, tvol, max_gross=3.0)
        return _cap_vol_gross(nf * w_n + (1.0 - nf) * w_f, cov, tvol, max_gross=3.0)
    if sleeve_combine_mode == 'conviction_gate':
        denom = float(np.sqrt(max(float((slv_neural @ cov @ slv_neural) * (slv_fac @ cov @ slv_fac)), 1e-12)))
        rho_nf = float((slv_neural @ cov @ slv_fac) / denom)
        eff_out = tvol * float(np.clip(1.0 + 0.5 * min(rho_nf, 0.0), 0.5, 1.0))
        raw = nf * slv_neural + (1.0 - nf) * slv_fac
        if intra_neural_mode == 'no_reinflate':
            return _cap_vol_gross(raw * (eff_out / 0.1), cov, eff_out, max_gross=3.0)
        return ie.scale(raw, cov, eff_out, max_gross=3.0), eff_out
    raise ValueError(f'Unknown sleeve_combine_mode: {sleeve_combine_mode}')


def replay_with_risk_controls(
    market, data, scores, spec, start, end, cost_multiplier=1, initial_capital=10000.0, *,
    cov_halflife=None, cov_shrink=0.0, diag_shrink=0.0, vol_halflife=None,
    smooth=0.3, band=0.005, score_ema_alphas=None,
    dd_trigger: float | None = None, dd_tvol_min: float = 0.035, dd_slope: float = 0.5,
    corr_trigger: float | None = None, corr_tvol_min: float = 0.032, corr_slope: float = 0.12,
    net_neutral_mode: str | None = None, bear_ma_days: int = 50, bear_tvol: float = 0.030,
    sleeve_combine_mode: str = 'canonical',
    intra_neural_mode: str = 'canonical',
    dynamic_neural_weights: dict[str, np.ndarray] | None = None,
):
    """Canonical next-open replay augmented with strictly causal risk controls."""
    if (
        dd_trigger is None
        and corr_trigger is None
        and net_neutral_mode is None
        and sleeve_combine_mode == 'canonical'
        and intra_neural_mode == 'canonical'
        and dynamic_neural_weights is None
    ):
        return ie.replay(
            market, data, scores, spec, start, end, cost_multiplier=cost_multiplier,
            initial_capital=initial_capital, cov_halflife=cov_halflife, cov_shrink=cov_shrink,
            diag_shrink=diag_shrink, vol_halflife=vol_halflife, smooth=smooth, band=band,
            score_ema_alphas=score_ema_alphas,
        )
    index = market.index
    symbols = list(market.symbols)
    btc_idx = symbols.index('BTCUSDT') if 'BTCUSDT' in symbols else None
    close_full = np.asarray(market.close, dtype=float)
    if score_ema_alphas:
        scores = dict(scores)
        for k, alpha in score_ema_alphas.items():
            if k in scores and alpha is not None and float(alpha) < 1.0:
                scores[k] = ie.causal_score_ema(scores[k], alpha=float(alpha), index=index, start=start)
    a, b = index.searchsorted(pd.Timestamp(start)), index.searchsorted(pd.Timestamp(end))
    subindex = index[a:b]
    opens = np.column_stack([data[s]['open'].reindex(subindex).to_numpy(float) for s in symbols])
    closes = np.column_stack([data[s]['close'].reindex(subindex).to_numpy(float) for s in symbols])
    boundary, inside = ie.Backtester._funding_arrays(data, symbols, subindex)
    bt = ie.Backtester(
        initial_capital=initial_capital,
        trading_fee=0.0004 * cost_multiplier,
        slippage=0.0005 * cost_multiplier,
    )
    previous = None
    decisions = []
    eq_peak = float(initial_capital)
    for p, ts in enumerate(subindex):
        i = a + p
        op = dict(zip(symbols, opens[p]))
        cl = dict(zip(symbols, closes[p]))
        bt.mark_to_market(op)
        bt._settle_funding(ts, symbols, boundary[p], op)
        if bt.capital <= 0:
            bt._liquidate(ts, op)
            bt._record(ts)
            break
        j = i - 1
        if index[j].hour == 0 and index[j] >= pd.Timestamp(start):
            c = ie.context(
                market, scores, j, cov_halflife=cov_halflife, cov_shrink=cov_shrink,
                diag_shrink=diag_shrink, vol_halflife=vol_halflife,
            )
            tvol = 0.05
            if corr_trigger is not None and len(c['idx']) >= 2:
                cov = c['cov']
                std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
                corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
                n_c = len(c['idx'])
                avg_c = float((corr.sum() - n_c) / max(n_c * (n_c - 1), 1))
                if avg_c > float(corr_trigger):
                    tvol = min(tvol, float(np.clip(0.05 - float(corr_slope) * (avg_c - float(corr_trigger)), float(corr_tvol_min), 0.05)))
            if dd_trigger is not None:
                eq_peak = max(eq_peak, float(bt.capital))
                dd_cur = float(bt.capital) / eq_peak - 1.0
                if dd_cur < float(dd_trigger):
                    tvol = min(tvol, float(np.clip(0.05 + float(dd_slope) * (dd_cur - float(dd_trigger)), float(dd_tvol_min), 0.05)))

            # Strictly causal neutralization strength alpha_neut in [0, 1] using closes strictly <= j
            alpha_neut = 0.0
            if net_neutral_mode == 'dollar_neutral':
                alpha_neut = 1.0
            elif net_neutral_mode in ('bear_dollar_neutral', 'bear_vol_cut', 'dual_ma_neutral', 'cont_trend_neutral') and btc_idx is not None:
                btc_hist = close_full[max(0, j - int(bear_ma_days) * 6):j + 1:6, btc_idx]
                btc_hist = btc_hist[np.isfinite(btc_hist)]
                if net_neutral_mode in ('bear_dollar_neutral', 'bear_vol_cut'):
                    btc_bear = (len(btc_hist) >= 10) and (float(btc_hist[-1]) < float(np.mean(btc_hist)))
                    alpha_neut = 1.0 if btc_bear else 0.0
                    if net_neutral_mode == 'bear_vol_cut' and btc_bear:
                        tvol = min(tvol, float(bear_tvol))
                elif net_neutral_mode == 'dual_ma_neutral':
                    btc_20 = close_full[max(0, j - 20 * 6):j + 1:6, btc_idx]
                    btc_20 = btc_20[np.isfinite(btc_20)]
                    b20 = 1.0 if (len(btc_20) >= 10 and float(btc_20[-1]) < float(np.mean(btc_20))) else 0.0
                    b50 = 1.0 if (len(btc_hist) >= 10 and float(btc_hist[-1]) < float(np.mean(btc_hist))) else 0.0
                    alpha_neut = 0.5 * b20 + 0.5 * b50
                elif net_neutral_mode == 'cont_trend_neutral':
                    if len(btc_hist) >= 20:
                        rets = np.diff(np.log(btc_hist))
                        z = (float(btc_hist[-1]) / float(np.mean(btc_hist)) - 1.0) / max(float(np.std(rets)) * np.sqrt(10.0), 1e-4)
                        alpha_neut = float(np.clip((0.5 - z) / 1.5, 0.0, 1.0))

            current = np.array([bt.units.get(s, 0.0) * op[s] / bt.capital for s in symbols])
            eff_tvol = tvol
            eff_nw = {
                nm: (float(dynamic_neural_weights[nm][j]) if (dynamic_neural_weights is not None and nm in dynamic_neural_weights) else float(wt))
                for nm, wt in spec['neural_weights'].items()
            }
            eff_nw = {nm: max(wt, 0.0) for nm, wt in eff_nw.items()}
            if sum(eff_nw.values()) <= 0.0:
                eff_nw = dict(spec['neural_weights'])
            eff_spec = {**spec, 'neural_weights': eff_nw}
            if sleeve_combine_mode == 'canonical' and intra_neural_mode == 'canonical':
                target = ie.target_weights(j, c, scores, eff_spec, len(symbols), target_vol=tvol)
            else:
                target = np.zeros(len(symbols))
                ix = c['idx']
                if len(ix) >= 2:
                    cov = c['cov']
                    weights = eff_nw
                    neural = np.zeros(len(ix))
                    w_sum = 0.0
                    for nm, wt in weights.items():
                        if wt > 0.0:
                            neural += float(wt) * ie.scale(ie.rank_portfolio(scores[nm][j], c), cov, 0.1)
                            w_sum += float(wt)
                    if w_sum > 0.0:
                        neural = _scale_intra_neural(neural / w_sum, cov, intra_neural_mode)
                    factor = np.zeros(len(ix))
                    if spec['factor_key'] is not None:
                        factor = ie.scale(ie.rank_portfolio(scores[spec['factor_key']][j], c), cov, 0.1)
                    frac = float(spec['neural_fraction'])
                    has_both = bool(weights) and (spec['factor_key'] is not None) and (0.0 < frac < 1.0)
                    w_sub, eff_tvol = _combine_sleeves(
                        neural, factor, cov, frac, has_both,
                        tvol, eff_tvol, sleeve_combine_mode, intra_neural_mode,
                    )
                    target[ix] = w_sub

            if len(c['idx']) >= 2 and alpha_neut > 0.0:
                ix = c['idx']
                w_sub = target[ix].copy()
                pos, neg = w_sub > 0, w_sub < 0
                if pos.any() and neg.any():
                    ps, ns = float(w_sub[pos].sum()), float(-w_sub[neg].sum())
                    w_dn = w_sub.copy()
                    avg = 0.5 * (ps + ns)
                    w_dn[pos] *= avg / ps
                    w_dn[neg] *= avg / ns
                    w_mix = (1.0 - alpha_neut) * w_sub + alpha_neut * w_dn
                    target[ix] = ie.scale(w_mix, c['cov'], eff_tvol, max_gross=3.0)
            w = ie.decide(target, previous, current, c, smooth=smooth, band=band)
            actual = ie.batch_rebalance(bt, symbols, w, op, ts)
            previous = actual.copy()
            row = {
                'signal_time': index[j], 'execution_time': ts, 'eligible_count': int(c['E'].sum()),
                'gross': float(np.abs(actual).sum()), 'net': float(actual.sum()),
                'ex_ante_vol': float(np.sqrt(max(actual[c['idx']] @ c['cov'] @ actual[c['idx']], 0.0))),
            }
            row.update({f'w_{s}': actual[k] for k, s in enumerate(symbols)})
            row.update({f'E_{s}': bool(c['E'][k]) for k, s in enumerate(symbols)})
            decisions.append(row)
        bt._settle_funding(ts, symbols, inside[p], op)
        bt.mark_to_market(cl)
        if bt.capital <= 0:
            bt._liquidate(ts + pd.Timedelta(hours=4), cl)
        elif p == len(subindex) - 1:
            for s, units in list(bt.units.items()):
                if units:
                    bt.execute_trade(s, 0.0, cl[s], ts + pd.Timedelta(hours=4), reason='fold_end')
        bt._record(ts + pd.Timedelta(hours=4))
        if bt.bankrupt_at is not None:
            break
    eq = pd.Series([v for _, v in bt.equity_curve], index=pd.DatetimeIndex([t for t, _ in bt.equity_curve]), name='equity')
    if not np.isclose(bt.capital, initial_capital + bt.price_pnl + bt.funding_pnl - bt.trading_cost, atol=1e-7, rtol=1e-10):
        raise AssertionError('ledger identity failed')
    result = ie.BacktestResult(eq, pd.DataFrame(bt.positions_history), bt.trades, bt.calculate_metrics(eq), bt.bankrupt_at, pd.DataFrame(bt.funding_history))
    return ie.ReplayResult(result, pd.DataFrame(decisions))


def evaluate_score_grid_on_m(exec_market, exec_data, scores_map: dict[str, np.ndarray], spec: dict,
                             canon_mod, saved_decisions: dict, *,
                             cov_halflife=None, cov_shrink=0.0, vol_halflife=None,
                             band=0.005, smooth=0.3, score_ema_alphas=None,
                             require_e_parity: bool = True,
                             dd_trigger: float | None = None, dd_tvol_min: float = 0.035, dd_slope: float = 0.5,
                             corr_trigger: float | None = None, corr_tvol_min: float = 0.032, corr_slope: float = 0.12,
                             net_neutral_mode: str | None = None, bear_ma_days: int = 50, bear_tvol: float = 0.030,
                             sleeve_combine_mode: str = 'canonical',
                             intra_neural_mode: str = 'canonical',
                             dynamic_neural_weights: dict[str, np.ndarray] | None = None) -> dict:
    """Run all 4 canonical M windows x {1x, 2x} cost with strict C0 audit & continuous return vectors."""
    summary = {}
    cont_series = {}
    symbols = list(exec_market.symbols)
    for label, start, end in WINDOWS_M:
        for cost in COST_MULTIPLIERS:
            rep = replay_with_risk_controls(
                exec_market, exec_data, scores_map, spec, start, end,
                cost_multiplier=cost,
                cov_halflife=cov_halflife,
                cov_shrink=cov_shrink,
                vol_halflife=vol_halflife,
                smooth=smooth,
                band=band,
                score_ema_alphas=score_ema_alphas,
                dd_trigger=dd_trigger,
                dd_tvol_min=dd_tvol_min,
                dd_slope=dd_slope,
                corr_trigger=corr_trigger,
                corr_tvol_min=corr_tvol_min,
                corr_slope=corr_slope,
                net_neutral_mode=net_neutral_mode,
                bear_ma_days=bear_ma_days,
                bear_tvol=bear_tvol,
                sleeve_combine_mode=sleeve_combine_mode,
                intra_neural_mode=intra_neural_mode,
                dynamic_neural_weights=dynamic_neural_weights,
            )
            saved = saved_decisions.get((label, cost)) if require_e_parity else None
            aud = audit_replay(rep, cost, symbols, canon_mod, start, saved_decisions=saved)
            turnover = float(sum(t['value'] for t in rep.result.trades) / 10000.0)
            cs = aud['canonical_stats']
            summary[f'{label}__cost{cost}'] = {
                'sharpe': round(float(cs['sharpe_ratio']), 4),
                'total_return': round(float(cs['total_return']), 4),
                'annual_return': round(float(cs['annual_return']), 4),
                'max_drawdown': round(float(cs['max_drawdown']), 4),
                'turnover_x': round(turnover, 2),
                'mean_gross': round(aud['mean_gross'], 4),
                'max_ex_ante_vol': round(aud['max_ex_ante_vol'], 6),
                'price_pnl': round(float(rep.result.positions_history['price_pnl'].iloc[-1]), 2),
                'funding_pnl': round(float(rep.result.positions_history['funding_pnl'].iloc[-1]), 2),
                'trading_cost': round(float(rep.result.positions_history['trading_cost'].iloc[-1]), 2),
            }
            if label == 'continuous':
                r4, r1 = extract_daily_and_4h_returns(rep, start, canon_mod)
                cont_series[cost] = {'rets_4h': r4, 'rets_1d': r1, 'rep': rep}
    return {'metrics': summary, 'continuous_series': cont_series}


class ExecutionHarness:
    """Shared M-window market & baseline return cache so RSI generations run fast without reloading CSVs."""

    def __init__(self, cache_m: dict):
        proto = protocol_metadata()
        self.training_symbols = list(proto['training_symbols'])
        self.trading_symbols = list(proto['trading_symbols'])
        self.canon = load_canonical_metrics()
        self.exec_market, self.exec_data = load_execution_market(self.trading_symbols, ROOT / 'data', '2026-09-01')
        self.saved_decisions = {
            (lbl, cost): load_saved_baseline_decisions(lbl, cost)
            for lbl, _, _ in WINDOWS_M for cost in COST_MULTIPLIERS
        }
        self.struct_exec = structured_carry_momentum_scores(self.exec_market)
        self.timestamps = cache_m['timestamps']
        self.baseline_w16_cont = None

    def to_exec(self, panel_scores: np.ndarray) -> np.ndarray:
        return map_panel_to_exec(self.timestamps, self.training_symbols, self.exec_market, panel_scores)

    def ensure_baseline(self, width16_scores_g10: np.ndarray, width16_scores_g08: np.ndarray) -> dict:
        if self.baseline_w16_cont is None:
            w16_ex = self.to_exec(width16_scores_g10)
            w16_g08_ex = self.to_exec(width16_scores_g08)
            neural_base = evaluate_score_grid_on_m(
                self.exec_market, self.exec_data, {'tft': w16_ex},
                {'neural_weights': {'tft': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
                self.canon, self.saved_decisions,
            )
            iter7_base = evaluate_score_grid_on_m(
                self.exec_market, self.exec_data, {'tft': w16_g08_ex, 'struct': self.struct_exec},
                {'neural_weights': {'tft': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
                self.canon, self.saved_decisions,
                cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
                score_ema_alphas={'tft': 0.42},
            )
            iter8_base = evaluate_score_grid_on_m(
                self.exec_market, self.exec_data,
                {'tft': w16_g08_ex, 'tft_slow': w16_g08_ex, 'struct': self.struct_exec},
                {'neural_weights': {'tft': 2.0, 'tft_slow': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
                self.canon, self.saved_decisions,
                cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
                score_ema_alphas={'tft': 0.45, 'tft_slow': 0.25},
            )
            self.baseline_w16_cont = {
                'neural_base': neural_base,
                'iter7_base': iter7_base,
                'iter8_base': iter8_base,
            }
        return self.baseline_w16_cont

    def evaluate_candidate(self, cand_panel_scores: np.ndarray, *, label: str = 'cand',
                           cand_exec_override: np.ndarray | None = None,
                           iter7_mode: bool = True, iter8_mode: bool = True) -> dict:
        """Evaluate candidate cleanly in BOTH Pure-Neural mode and Iter7/Iter8 Execution modes + Bootstrap."""
        cand_ex = cand_exec_override if cand_exec_override is not None else self.to_exec(cand_panel_scores)
        pure_neural = evaluate_score_grid_on_m(
            self.exec_market, self.exec_data, {'cand': cand_ex},
            {'neural_weights': {'cand': 1.0}, 'factor_key': None, 'neural_fraction': 1.0},
            self.canon, self.saved_decisions,
        )
        out = {'label': label, 'pure_neural': pure_neural['metrics']}
        if self.baseline_w16_cont is not None:
            b = self.baseline_w16_cont['neural_base']['continuous_series'][1]
            c = pure_neural['continuous_series'][1]
            out['bootstrap_neural_vs_w16_1x'] = paired_block_bootstrap(
                b['rets_4h'], c['rets_4h'], b['rets_1d'], c['rets_1d'],
            )
        if iter7_mode:
            exec_vhl15 = evaluate_score_grid_on_m(
                self.exec_market, self.exec_data, {'cand': cand_ex, 'struct': self.struct_exec},
                {'neural_weights': {'cand': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
                self.canon, self.saved_decisions,
                cov_halflife=25, cov_shrink=0.25, vol_halflife=15, band=0.007,
                score_ema_alphas={'cand': 0.42},
            )
            out['exec_vhl15'] = exec_vhl15['metrics']
            if self.baseline_w16_cont is not None:
                bi7 = self.baseline_w16_cont['iter7_base']['continuous_series'][1]
                ci7 = exec_vhl15['continuous_series'][1]
                out['bootstrap_vhl15_vs_iter7_1x'] = paired_block_bootstrap(
                    bi7['rets_4h'], ci7['rets_4h'], bi7['rets_1d'], ci7['rets_1d'],
                )
        if iter8_mode:
            exec_ms = evaluate_score_grid_on_m(
                self.exec_market, self.exec_data,
                {'cand': cand_ex, 'cand_slow': cand_ex, 'struct': self.struct_exec},
                {'neural_weights': {'cand': 2.0, 'cand_slow': 1.0}, 'factor_key': 'struct', 'neural_fraction': 0.60},
                self.canon, self.saved_decisions,
                cov_halflife=25, cov_shrink=0.25, vol_halflife=None, band=0.007,
                score_ema_alphas={'cand': 0.45, 'cand_slow': 0.25},
            )
            out['exec_multiscale'] = exec_ms['metrics']
            if self.baseline_w16_cont is not None:
                bi8 = self.baseline_w16_cont['iter8_base']['continuous_series'][1]
                ci8 = exec_ms['continuous_series'][1]
                out['bootstrap_ms_vs_iter8_1x'] = paired_block_bootstrap(
                    bi8['rets_4h'], ci8['rets_4h'], bi8['rets_1d'], ci8['rets_1d'],
                )
        return out


@contextlib.contextmanager
def _no_network_no_training():
    def deny(name):
        def _fail(*args, **kwargs):
            raise RuntimeError(f'Forbidden in one-shot forward OOS verification: {name}')
        return _fail
    import torch
    with patch.object(socket.socket, 'connect', deny('network')), \
         patch.object(socket, 'create_connection', deny('network')), \
         patch.object(torch.Tensor, 'backward', deny('backward')):
        yield


def one_shot_forward_eval(configs: dict[str, dict], forward_timestamps: pd.DatetimeIndex,
                          training_symbols: list[str], trading_symbols: list[str]) -> dict:
    """Strictly zero-tuning one-shot evaluation on forward_oos (2026-09-01..2026-11-14)."""
    _, f_start, f_end = FORWARD_WINDOW
    canon = load_canonical_metrics()
    with _no_network_no_training():
        exec_market, exec_data = load_execution_market(trading_symbols, ROOT / 'data_live', f_end)
        struct_exec = structured_carry_momentum_scores(exec_market)
        saved = {cost: load_saved_baseline_decisions('forward_oos', cost) for cost in COST_MULTIPLIERS}
        results = {}
        for name, cfg in configs.items():
            panel_sc = cfg['panel_scores']
            ex_sc = map_panel_to_exec(forward_timestamps, training_symbols, exec_market, panel_sc)
            sc_map = {'cand': ex_sc}
            if cfg.get('uses_multiscale'):
                sc_map['cand_slow'] = ex_sc
            if cfg['spec'].get('factor_key') == 'struct':
                sc_map['struct'] = struct_exec
            per_cost = {}
            for cost in COST_MULTIPLIERS:
                rep = ie.replay(
                    exec_market, exec_data, sc_map, cfg['spec'], f_start, f_end,
                    cost_multiplier=cost,
                    cov_halflife=cfg.get('cov_halflife'),
                    cov_shrink=cfg.get('cov_shrink', 0.0),
                    vol_halflife=cfg.get('vol_halflife'),
                    smooth=cfg.get('smooth', 0.3),
                    band=cfg.get('band', 0.005),
                    score_ema_alphas=cfg.get('score_ema_alphas'),
                )
                aud = audit_replay(rep, cost, list(exec_market.symbols), canon, f_start, saved_decisions=saved.get(cost))
                cs = aud['canonical_stats']
                per_cost[f'cost{cost}'] = {
                    'sharpe': round(float(cs['sharpe_ratio']), 4),
                    'total_return': round(float(cs['total_return']), 4),
                    'max_drawdown': round(float(cs['max_drawdown']), 4),
                    'max_ex_ante_vol': round(aud['max_ex_ante_vol'], 6),
                }
            results[name] = per_cost
    out = {'window': FORWARD_WINDOW, 'zero_tuning_enforced': True, 'results': results}
    atomic_json_write(RSI_DIR / 'forward_oos_eval.json', out)
    return out


def replay_dual_universe(
    market_broad, data_broad, w16_t1_scores: np.ndarray | dict[str, np.ndarray], struct_broad_scores: np.ndarray,
    tier1_symbols: list[str], start: str, end: str, *,
    cost_multiplier: int = 1, initial_capital: float = 10000.0,
    min_dqv: float = 20e6, neural_fraction: float = 0.60,
    cov_halflife: int = 25, cov_shrink: float = 0.25,
    smooth: float = 0.3, band: float = 0.007,
    net_neutral_mode: str | None = 'dollar_neutral', bear_ma_days: int = 50,
    sleeve_combine_mode: str = 'conviction_gate',
    non_tier1_slippage: float = 0.0009,
    broad_struct_weight: float = 1.0,
    neural_weights: dict[str, float] | None = None,
    neural_ema_alphas: dict[str, float] | None = None,
    dd_trigger: float | None = None, dd_tvol_min: float = 0.035, dd_slope: float = 0.5,
    corr_trigger: float | None = None, corr_tvol_min: float = 0.032, corr_slope: float = 0.12,
    intra_neural_mode: str = 'canonical',
    dynamic_neural_weights: dict[str, np.ndarray] | None = None,
) -> ie.ReplayResult:
    """Survivorship-free Dual-Universe Sleeve Matching replay (Gen 11 / Gen 15).

    Matches each sleeve to its economically native universe:
      - Neural sleeve (single w16 multiscale OR multi-architecture dict restricted strictly to Tier-1
        16 majors to avoid mid-cap short-squeeze blowups).
      - Factor sleeve (``structured_carry_momentum``) trades across all causally eligible liquid perps
        in the 60-coin pool (``min_dqv``), unlocking Grinold cross-sectional breadth while charging
        conservative tiered slippage (5 bps Tier-1, ``non_tier1_slippage`` on non-Tier-1 mid-caps)
        and liquidating delisted coins immediately at last valid price (zero survivorship bias).
      - Optional causal DD/Corr risk throttles and ``intra_neural_mode='no_reinflate'``.
    """
    index = market_broad.index
    syms = list(market_broad.symbols)
    n_syms = len(syms)
    tier1_set = set(tier1_symbols)
    is_tier1 = np.array([s in tier1_set for s in syms], dtype=bool)
    btc_idx = syms.index('BTCUSDT') if 'BTCUSDT' in syms else None
    close_full = np.asarray(market_broad.close, dtype=float)

    if isinstance(w16_t1_scores, dict):
        alphas = neural_ema_alphas or {}
        n_weights = dict(neural_weights) if neural_weights is not None else {k: 1.0 for k in w16_t1_scores}
        n_panels = {}
        for nm, arr in w16_t1_scores.items():
            masked = np.where(is_tier1[None, :], np.asarray(arr, dtype=float), np.nan)
            alpha = alphas.get(nm)
            if alpha is not None and float(alpha) < 1.0:
                n_panels[nm] = ie.causal_score_ema(masked, alpha=float(alpha), index=index, start=start)
            else:
                n_panels[nm] = masked
    else:
        w16_masked = np.where(is_tier1[None, :], np.asarray(w16_t1_scores, dtype=float), np.nan)
        n_panels = {
            'w16_f': ie.causal_score_ema(w16_masked, alpha=0.45, index=index, start=start),
            'w16_s': ie.causal_score_ema(w16_masked, alpha=0.25, index=index, start=start),
        }
        n_weights = {'w16_f': 2.0, 'w16_s': 1.0}

    a, b = index.searchsorted(pd.Timestamp(start)), index.searchsorted(pd.Timestamp(end))
    subindex = index[a:b]
    opens = np.column_stack([data_broad[s]['open'].reindex(subindex).to_numpy(float) for s in syms])
    closes = np.column_stack([data_broad[s]['close'].reindex(subindex).to_numpy(float) for s in syms])
    boundary, inside = ie.Backtester._funding_arrays(data_broad, syms, subindex)

    bt = ie.Backtester(
        initial_capital=initial_capital,
        trading_fee=0.0004 * cost_multiplier,
        slippage=0.0005 * cost_multiplier,
    )
    extra_slip = np.array(
        [max(0.0, (0.0005 if s in tier1_set else float(non_tier1_slippage)) - 0.0005) * cost_multiplier for s in syms],
        dtype=float,
    )
    last_px = np.full(n_syms, np.nan)
    previous = None
    decisions = []
    eq_peak = float(initial_capital)

    def _rank_sub(score_row, mask_sub, cov_full, ix_full, vol_full, frac=0.20):
        sub_local = np.flatnonzero(mask_sub[ix_full] & np.isfinite(score_row[ix_full]))
        w_full_sub = np.zeros(len(ix_full))
        n_loc = len(sub_local)
        k_loc = max(1, int(round(frac * n_loc)))
        if n_loc >= 2 * k_loc:
            order = np.argsort(score_row[ix_full[sub_local]], kind='stable')
            w_loc = np.zeros(n_loc)
            w_loc[order[:k_loc]] = -1.0
            w_loc[order[-k_loc:]] = 1.0
            w_loc /= vol_full[sub_local]
            w_full_sub[sub_local] = w_loc
        return ie.scale(w_full_sub, cov_full, 0.1)

    for p, ts in enumerate(subindex):
        i = a + p
        op_arr = opens[p].copy()
        cl_arr = closes[p].copy()
        for k in range(n_syms):
            if np.isfinite(op_arr[k]) and op_arr[k] > 0:
                last_px[k] = op_arr[k]
            elif bt.units.get(syms[k], 0.0) != 0.0 and np.isfinite(last_px[k]):
                bt.execute_trade(syms[k], 0.0, float(last_px[k]), ts, reason='delist_liq')
                op_arr[k] = last_px[k]
            elif np.isfinite(last_px[k]):
                op_arr[k] = last_px[k]
            else:
                op_arr[k] = 1.0
            if np.isfinite(cl_arr[k]) and cl_arr[k] > 0:
                last_px[k] = cl_arr[k]
            else:
                cl_arr[k] = op_arr[k]

        op = dict(zip(syms, op_arr))
        cl = dict(zip(syms, cl_arr))
        bt.mark_to_market(op)
        bt._settle_funding(ts, syms, boundary[p], op)
        if bt.capital <= 0:
            bt._liquidate(ts, op)
            bt._record(ts)
            break
        j = i - 1
        if index[j].hour == 0 and index[j] >= pd.Timestamp(start):
            c = ie.context(
                market_broad, {'s60': struct_broad_scores}, j,
                min_dqv=min_dqv, cov_halflife=cov_halflife, cov_shrink=cov_shrink, vol_halflife=None,
            )
            valid_open = np.isfinite(opens[p]) & (opens[p] > 0)
            if not valid_open[c['idx']].all():
                c['E'] = c['E'] & valid_open
                km = valid_open[c['idx']]
                c['idx'] = c['idx'][km]
                c['cov'] = c['cov'][np.ix_(km, km)]
                c['vol30'] = c['vol30'][km]

            tvol = 0.05
            if corr_trigger is not None and len(c['idx']) >= 2:
                cov_c = c['cov']
                std_c = np.sqrt(np.maximum(np.diag(cov_c), 1e-12))
                corr_m = np.clip(cov_c / np.outer(std_c, std_c), -1.0, 1.0)
                n_c = len(c['idx'])
                avg_c = float((corr_m.sum() - n_c) / max(n_c * (n_c - 1), 1))
                if avg_c > float(corr_trigger):
                    tvol = min(tvol, float(np.clip(0.05 - float(corr_slope) * (avg_c - float(corr_trigger)), float(corr_tvol_min), 0.05)))
            if dd_trigger is not None:
                eq_peak = max(eq_peak, float(bt.capital))
                dd_cur = float(bt.capital) / eq_peak - 1.0
                if dd_cur < float(dd_trigger):
                    tvol = min(tvol, float(np.clip(0.05 + float(dd_slope) * (dd_cur - float(dd_trigger)), float(dd_tvol_min), 0.05)))

            alpha_neut = 0.0
            if net_neutral_mode == 'dollar_neutral':
                alpha_neut = 1.0
            elif net_neutral_mode in ('dual_ma_neutral', 'cont_trend_neutral') and btc_idx is not None:
                btc_50 = close_full[max(0, j - int(bear_ma_days) * 6):j + 1:6, btc_idx]
                btc_50 = btc_50[np.isfinite(btc_50)]
                if net_neutral_mode == 'dual_ma_neutral':
                    btc_20 = close_full[max(0, j - 20 * 6):j + 1:6, btc_idx]
                    btc_20 = btc_20[np.isfinite(btc_20)]
                    b20 = 1.0 if (len(btc_20) >= 10 and float(btc_20[-1]) < float(np.mean(btc_20))) else 0.0
                    b50 = 1.0 if (len(btc_50) >= 10 and float(btc_50[-1]) < float(np.mean(btc_50))) else 0.0
                    alpha_neut = 0.5 * b20 + 0.5 * b50
                elif len(btc_50) >= 20:
                    rets = np.diff(np.log(btc_50))
                    z = (float(btc_50[-1]) / float(np.mean(btc_50)) - 1.0) / max(float(np.std(rets)) * np.sqrt(10.0), 1e-4)
                    alpha_neut = float(np.clip((0.5 - z) / 1.5, 0.0, 1.0))

            current = np.array([bt.units.get(s, 0.0) * op[s] / bt.capital for s in syms])
            target = np.zeros(n_syms)
            ix = c['idx']
            eff_tvol = tvol
            if len(ix) >= 2:
                cov = c['cov']
                vol = c['vol30']
                neural_acc = np.zeros(len(ix))
                w_tot = 0.0
                for nm, wt in n_weights.items():
                    eff_w = float(dynamic_neural_weights[nm][j]) if (dynamic_neural_weights is not None and nm in dynamic_neural_weights) else float(wt)
                    if eff_w > 0.0 and nm in n_panels:
                        neural_acc += eff_w * _rank_sub(n_panels[nm][j], is_tier1, cov, ix, vol)
                        w_tot += eff_w
                if w_tot > 0.0:
                    neural_acc /= w_tot
                slv_neural = _scale_intra_neural(neural_acc, cov, intra_neural_mode)

                if broad_struct_weight > 0.0:
                    slv_fac = _rank_sub(struct_broad_scores[j], np.ones(n_syms, dtype=bool), cov, ix, vol)
                else:
                    slv_fac = np.zeros(len(ix))
                nf = float(neural_fraction)
                has_both = (broad_struct_weight > 0.0) and (0.0 < nf < 1.0)
                w_sub, eff_tvol = _combine_sleeves(
                    slv_neural, slv_fac, cov, nf, has_both,
                    tvol, eff_tvol, sleeve_combine_mode, intra_neural_mode,
                )

                if alpha_neut > 0.0:
                    pos, neg = w_sub > 0, w_sub < 0
                    if pos.any() and neg.any():
                        w_dn = w_sub.copy()
                        ps, nsv = float(w_dn[pos].sum()), float(-w_dn[neg].sum())
                        avg = 0.5 * (ps + nsv)
                        w_dn[pos] *= avg / ps
                        w_dn[neg] *= avg / nsv
                        w_sub = ie.scale((1.0 - alpha_neut) * w_sub + alpha_neut * w_dn, cov, eff_tvol, max_gross=3.0)
                target[ix] = w_sub

            w = ie.decide(target, previous, current, c, smooth=smooth, band=band)
            n_tr_before = len(bt.trades)
            actual = ie.batch_rebalance(bt, syms, w, op, ts)
            for tr in bt.trades[n_tr_before:]:
                ex_c = tr['value'] * extra_slip[syms.index(tr['symbol'])]
                if ex_c > 0.0:
                    bt.capital -= ex_c
                    bt.trading_cost += ex_c
            previous = actual.copy()
            row = {
                'signal_time': index[j], 'execution_time': ts, 'eligible_count': int(len(ix)),
                'gross': float(np.abs(actual).sum()), 'net': float(actual.sum()),
                'ex_ante_vol': float(np.sqrt(max(actual[ix] @ c['cov'] @ actual[ix], 0.0))) if len(ix) else 0.0,
            }
            row.update({f'w_{s}': actual[k] for k, s in enumerate(syms)})
            row.update({f'E_{s}': bool(c['E'][k]) for k, s in enumerate(syms)})
            decisions.append(row)
        bt._settle_funding(ts, syms, inside[p], op)
        bt.mark_to_market(cl)
        if bt.capital <= 0:
            bt._liquidate(ts + pd.Timedelta(hours=4), cl)
        elif p == len(subindex) - 1:
            for s, units in list(bt.units.items()):
                if units:
                    bt.execute_trade(s, 0.0, cl[s], ts + pd.Timedelta(hours=4), reason='fold_end')
        bt._record(ts + pd.Timedelta(hours=4))
        if bt.bankrupt_at is not None:
            break
    eq = pd.Series([v for _, v in bt.equity_curve], index=pd.DatetimeIndex([t for t, _ in bt.equity_curve]), name='equity')
    if not np.isclose(bt.capital, initial_capital + bt.price_pnl + bt.funding_pnl - bt.trading_cost, atol=1e-6, rtol=1e-9):
        raise AssertionError('Dual-universe ledger cash identity failed')
    result = ie.BacktestResult(eq, pd.DataFrame(bt.positions_history), bt.trades, bt.calculate_metrics(eq), bt.bankrupt_at, pd.DataFrame(bt.funding_history))
    return ie.ReplayResult(result, pd.DataFrame(decisions))


def evaluate_dual_universe_on_m(
    market_broad, data_broad, w16_t1_scores: np.ndarray | dict[str, np.ndarray], struct_broad_scores: np.ndarray,
    tier1_symbols: list[str], canon_mod, *,
    min_dqv: float = 20e6, neural_fraction: float = 0.60,
    net_neutral_mode: str | None = 'dollar_neutral',
    sleeve_combine_mode: str = 'conviction_gate',
    non_tier1_slippage: float = 0.0009,
    neural_weights: dict[str, float] | None = None,
    neural_ema_alphas: dict[str, float] | None = None,
    dd_trigger: float | None = None, dd_tvol_min: float = 0.035, dd_slope: float = 0.5,
    corr_trigger: float | None = None, corr_tvol_min: float = 0.032, corr_slope: float = 0.12,
    intra_neural_mode: str = 'canonical',
    dynamic_neural_weights: dict[str, np.ndarray] | None = None,
) -> dict:
    """Run all 4 canonical M windows x {1x, 2x} cost on Dual-Universe replay with strict C0 cap audit."""
    summary = {}
    cont_series = {}
    syms = list(market_broad.symbols)
    for label, start, end in WINDOWS_M:
        for cost in COST_MULTIPLIERS:
            rep = replay_dual_universe(
                market_broad, data_broad, w16_t1_scores, struct_broad_scores,
                tier1_symbols, start, end,
                cost_multiplier=cost, min_dqv=min_dqv, neural_fraction=neural_fraction,
                net_neutral_mode=net_neutral_mode, sleeve_combine_mode=sleeve_combine_mode,
                non_tier1_slippage=non_tier1_slippage,
                neural_weights=neural_weights, neural_ema_alphas=neural_ema_alphas,
                dd_trigger=dd_trigger, dd_tvol_min=dd_tvol_min, dd_slope=dd_slope,
                corr_trigger=corr_trigger, corr_tvol_min=corr_tvol_min, corr_slope=corr_slope,
                intra_neural_mode=intra_neural_mode,
                dynamic_neural_weights=dynamic_neural_weights,
            )
            dec = rep.decisions
            w_mat = dec[[f'w_{s}' for s in syms]].to_numpy(dtype=float)
            max_gross = float(np.abs(w_mat).sum(axis=1).max())
            max_net = float(np.abs(w_mat.sum(axis=1)).max())
            max_coin = float(np.abs(w_mat).max())
            max_vol = float(dec['ex_ante_vol'].max())
            if max_gross > 3.0 + 1e-9 or max_net > 0.5 + 1e-9 or max_coin > 0.2 + 1e-9 or max_vol > 0.05 + 1e-9:
                raise ValueError(f'C0 cap violated in dual-universe replay: {max_gross}, {max_net}, {max_coin}, {max_vol}')
            if not ((dec['execution_time'] - dec['signal_time']) == pd.Timedelta(hours=4)).all():
                raise ValueError('Execution delay != 4h')
            cs, _ = canon_mod.equity_stats(rep.result.equity_curve, start, 10000.0)
            turnover = float(sum(t['value'] for t in rep.result.trades) / 10000.0)
            summary[f'{label}__cost{cost}'] = {
                'sharpe': round(float(cs['sharpe_ratio']), 4),
                'total_return': round(float(cs['total_return']), 4),
                'annual_return': round(float(cs['annual_return']), 4),
                'max_drawdown': round(float(cs['max_drawdown']), 4),
                'turnover_x': round(turnover, 2),
                'mean_eligible': round(float(dec['eligible_count'].mean()), 2),
                'mean_gross': round(float(np.abs(w_mat).sum(axis=1).mean()), 4),
                'mean_net': round(float(w_mat.sum(axis=1).mean()), 4),
                'max_ex_ante_vol': round(max_vol, 6),
            }
            if label == 'continuous':
                r4, r1 = extract_daily_and_4h_returns(rep, start, canon_mod)
                cont_series[cost] = {'rets_4h': r4, 'rets_1d': r1, 'rep': rep}
    return {'metrics': summary, 'continuous_series': cont_series}
