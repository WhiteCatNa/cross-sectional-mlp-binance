"""Protocol-specific, next-open replay using Backtester's accounting ledger."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from backtest import Backtester, BacktestResult
from accounting import funding_buckets
from universe import align_funding

D = 6


def const_corr_shrink(cov, shrink=0.0, diag_shrink=0.0):
    """Shrink sample/EWMA covariance toward constant-correlation target (Ledoit-Wolf 2004).

    Unlike pure diagonal shrinkage, constant-correlation shrinkage preserves the average
    cross-asset market correlation so long-short beta hedging is not artificially penalized.
    """
    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    n = cov.shape[0]
    if n <= 1 or (shrink <= 0 and diag_shrink <= 0):
        return cov
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    outer = np.outer(std, std)
    corr = np.clip(cov / outer, -1.0, 1.0)
    avg_corr = (corr.sum() - n) / max(n * (n - 1), 1)
    cc_target = avg_corr * outer
    np.fill_diagonal(cc_target, np.diag(cov))
    diag_target = np.diag(np.diag(cov))
    return (1.0 - shrink - diag_shrink) * cov + shrink * cc_target + diag_shrink * diag_target


def horizon_weighted_scores(path, gamma=0.80, weights=None):
    """Aggregate H-step predicted path [..., N, H] with geometric decay gamma**(h-1)."""
    p = np.asarray(path, dtype=float)
    H = p.shape[-1]
    w = np.asarray([gamma ** h for h in range(H)] if weights is None else weights, dtype=float)
    if w.shape != (H,):
        raise ValueError(f'horizon weights must have length {H}')
    valid = np.isfinite(p).all(axis=-1)
    clean = np.where(valid[..., None], p, 0.0)
    s = np.tensordot(clean, w, axes=([-1], [0]))
    return np.where(valid, s, np.nan)


def causal_score_ema(scores, alpha=1.0, index=None, start=None):
    """Strictly causal decision-bar EWMA filter in cross-sectional score space.

    Smooths day-to-day rank boundary jitter before top/bottom quintile truncation in
    ``rank_portfolio`` while strictly preserving current-bar NaN eligibility masks and
    optional independent-window start resets.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 2:
        raise ValueError('scores must be a 2D array [T, N]')
    if alpha >= 1.0:
        if start is None or index is None:
            return arr.copy()
        out = arr.copy()
        out[index < pd.Timestamp(start)] = np.nan
        return out
    if alpha <= 0.0:
        raise ValueError('alpha must be in (0, 1]')
    out = np.full_like(arr, np.nan, dtype=float)
    state = np.full(arr.shape[1], np.nan, dtype=float)
    start_ts = pd.Timestamp(start) if start is not None else None
    if index is not None:
        bars = np.flatnonzero(np.asarray(index.hour) == 0)
    else:
        bars = np.flatnonzero(np.isfinite(arr).any(axis=1))
    for t in bars:
        if start_ts is not None and index is not None and index[t] < start_ts:
            continue
        cur = arr[t]
        valid = np.isfinite(cur)
        has_state = np.isfinite(state)
        blended = np.where(has_state, alpha * cur + (1.0 - alpha) * state, cur)
        out[t] = np.where(valid, blended, np.nan)
        state = np.where(valid, blended, state)
    return out


def context(market, scores, t, min_dqv=50e6, *, cov_halflife=None, cov_shrink=0.0,
            diag_shrink=0.0, vol_halflife=None):
    """One common eligibility mask and strictly historical covariance for every arm."""
    n = len(market.symbols)
    e = np.asarray(market.eligible(t), dtype=bool).copy()
    e &= np.asarray(market.daily_quote_volume(t)) >= min_dqv
    for arr in scores.values():
        if np.shape(arr) != (len(market.index), n):
            raise ValueError('score shape does not match market')
        e &= np.isfinite(arr[t])
    if t < 60 * D:
        e[:] = False
        return {'E': e, 'idx': np.flatnonzero(e), 'cov': np.empty((0, 0)), 'vol30': np.empty(0)}
    prices = np.asarray(market.close)[t - 60 * D:t + 1:D]
    with np.errstate(divide='ignore', invalid='ignore'):
        daily = np.diff(np.log(prices), axis=0)
    e &= np.isfinite(daily).all(axis=0) & np.isfinite(prices[-1])
    idx = np.flatnonzero(e)
    d = daily[:, idx]
    if vol_halflife is None or len(idx) == 0:
        vol = np.maximum(np.std(d[-30:], axis=0) * np.sqrt(365), .05)
    else:
        lam_v = np.exp(-np.log(2.0) / float(vol_halflife))
        d30 = d[-30:]
        wv = lam_v ** np.arange(len(d30) - 1, -1, -1)
        wv /= wv.sum()
        mv = (wv[:, None] * d30).sum(axis=0)
        vv = (wv[:, None] * (d30 - mv) ** 2).sum(axis=0) / max(1.0 - (wv ** 2).sum(), 1e-12)
        vol = np.maximum(np.sqrt(vv * 365.0), .05)
    if len(idx) <= 1:
        cov = np.eye(len(idx)) * 1e-4
    else:
        if cov_halflife is None:
            cov = np.atleast_2d(np.cov(d, rowvar=False)) * 365
        else:
            lam_c = np.exp(-np.log(2.0) / float(cov_halflife))
            wc = lam_c ** np.arange(len(d) - 1, -1, -1)
            wc /= wc.sum()
            mc = (wc[:, None] * d).sum(axis=0)
            dc = np.asarray(d - mc, dtype=np.float64)
            cov = np.einsum('ti,t,tj->ij', dc, wc, dc) / max(1.0 - (wc ** 2).sum(), 1e-12) * 365.0
        if cov_shrink > 0 or diag_shrink > 0:
            cov = const_corr_shrink(cov, shrink=cov_shrink, diag_shrink=diag_shrink)
    return {'E': e, 'idx': idx, 'cov': cov, 'vol30': vol}


def scale(w, cov, target, max_gross=10.):
    w = np.asarray(w, dtype=float)
    if not np.any(w):
        return w.copy()
    v = np.sqrt(max(float(w @ cov @ w), 1e-12))
    x = w * target / v
    return x * min(1., max_gross / max(np.abs(x).sum(), 1e-30))


def rank_portfolio(score, c, frac=.2):
    idx = c['idx']
    n = len(idx)
    w = np.zeros(n)
    k = max(1, int(round(frac * n)))
    if n >= 2 * k:
        order = np.argsort(np.asarray(score)[idx], kind='stable')
        w[order[:k]], w[order[-k:]] = -1., 1.
        w /= c['vol30']
    return w


def target_weights(t, c, scores, spec, n, unit_vol=.1, target_vol=.05):
    """Normalize each model, then neural blend, then mix factor and neural sleeves."""
    idx = c['idx']
    out = np.zeros(n)
    if len(idx) < 2:
        return out
    cov = c['cov']
    weights = spec['neural_weights']
    neural = np.zeros(len(idx))
    for name, weight in weights.items():
        neural += float(weight) * scale(rank_portfolio(scores[name][t], c), cov, unit_vol)
    if weights:
        neural = scale(neural / sum(weights.values()), cov, unit_vol)
    factor = np.zeros(len(idx))
    if spec['factor_key'] is not None:
        factor = scale(rank_portfolio(scores[spec['factor_key']][t], c), cov, unit_vol)
    fraction = float(spec['neural_fraction'])
    combined = fraction * neural + (1 - fraction) * factor
    out[idx] = scale(combined, cov, target_vol, max_gross=3.)
    return out


def constrain(w, c, max_coin=.2, max_gross=3., max_net=.5, target_vol=.05):
    """Only reduce exposures; a final global scale preserves all earlier caps."""
    w = np.clip(np.asarray(w, dtype=float), -max_coin, max_coin)
    w[~c['E']] = 0.
    gross, net = np.abs(w).sum(), abs(w.sum())
    risk = np.sqrt(max(float(w[c['idx']] @ c['cov'] @ w[c['idx']]), 0.)) if len(c['idx']) else 0.
    ratio = min(1., max_gross / gross if gross else 1., max_net / net if net else 1.,
                target_vol / risk if risk else 1.)
    return w * ratio


def decide(target, previous, current, c, smooth=.3, band=.005):
    """Smooth targets; band never blocks exits, reversals or later cap reductions."""
    w = target.copy() if previous is None else smooth * target + (1 - smooth) * previous
    keep = (np.abs(w-current) < band) & (w * current > 0) & (target * current > 0)
    w[keep] = current[keep]
    w[(target == 0) | ~c['E']] = 0.
    return constrain(w, c)


def batch_rebalance(bt, symbols, target, prices, timestamp):
    """Solve post-cost equity jointly; use existing ledger trades at fixed notionals."""
    equity = bt.capital
    if equity <= 0:
        raise ValueError('non-positive equity before rebalance')
    current = np.array([bt.units.get(s, 0.) * prices[s] for s in symbols])
    rate = bt.trading_fee + bt.slippage
    target = np.asarray(target, dtype=float)
    lo, hi = 0., equity
    for _ in range(80):
        mid = (lo + hi) / 2
        residual = mid + rate * np.abs(target * mid - current).sum() - equity
        if residual > 0:
            hi = mid
        else:
            lo = mid
    post = (lo + hi) / 2
    if post <= 0 or abs(post + rate * np.abs(target * post - current).sum() - equity) > 1e-7 * equity:
        raise ValueError('transaction costs exhaust equity')
    # Execute reductions before increases; all notionals reference the same post-cost equity.
    desired = target * post
    order = np.argsort(np.abs(desired) - np.abs(current), kind='stable')
    bt.MIN_TRADE_FRACTION = 0.
    for j in order:
        s = symbols[j]
        if abs(desired[j] - current[j]) <= 1e-12:
            continue
        bt.execute_trade(s, desired[j] / bt.capital if desired[j] else 0., prices[s], timestamp)
    actual = np.array([bt.units.get(s, 0.) * prices[s] / bt.capital for s in symbols])
    if not np.allclose(actual, target, atol=1e-10, rtol=1e-10):
        raise AssertionError('post-cost actual weights differ from intended weights')
    return actual


@dataclass
class ReplayResult:
    result: BacktestResult
    decisions: pd.DataFrame


def replay(market, data, scores, spec, start, end, cost_multiplier=1, initial_capital=10000., *,
           cov_halflife=None, cov_shrink=0.0, diag_shrink=0.0, vol_halflife=None,
           smooth=.3, band=.005, score_ema_alphas=None):
    """Run one independent window. [start,end) contains execution bars, UTC naive."""
    index = market.index
    symbols = list(market.symbols)
    if score_ema_alphas:
        scores = dict(scores)
        for k, alpha in score_ema_alphas.items():
            if k in scores and alpha is not None and float(alpha) < 1.0:
                scores[k] = causal_score_ema(scores[k], alpha=float(alpha), index=index, start=start)
    if not index.is_unique or not index.is_monotonic_increasing or index.tz is not None:
        raise ValueError('market index must be unique, ordered and UTC naive')
    a, b = index.searchsorted(pd.Timestamp(start)), index.searchsorted(pd.Timestamp(end))
    if (a < 1 or b <= a or a >= len(index) or index[a] != pd.Timestamp(start)
            or (b < len(index) and index[b] != pd.Timestamp(end))
            or (b == len(index) and index[-1] + pd.Timedelta(hours=4) != pd.Timestamp(end))):
        raise ValueError('evaluation boundaries or preceding candle missing')
    subindex = index[a:b]
    if len(subindex) and ((index[a-1:b+1].to_series().diff().dropna() != pd.Timedelta(hours=4)).any()):
        raise ValueError('evaluation contains missing candle')
    opens = np.column_stack([data[s]['open'].reindex(subindex).to_numpy(float) for s in symbols])
    closes = np.column_stack([data[s]['close'].reindex(subindex).to_numpy(float) for s in symbols])
    if not np.isfinite(opens).all() or not np.isfinite(closes).all() or (opens <= 0).any() or (closes <= 0).any():
        raise ValueError('evaluation candle missing or invalid')
    if a < 60 * D or not np.isfinite(market.funding[a - 60 * D:b]).all():
        raise ValueError('lookback or evaluation funding missing')
    # Independently check event-derived coverage: a finite market array alone is
    # insufficient if a synthetic or inconsistent input invents zero funding.
    for s in symbols:
        events = data[s].attrs.get('funding_events')
        if not events:
            raise ValueError(f'{s}: raw funding events missing')
        times = np.array([int(t) for t, _ in events], dtype=np.int64)
        rates = np.array([float(r) for _, r in events])
        if len(np.unique(times)) != len(times) or not np.isfinite(rates).all():
            raise ValueError(f'{s}: duplicate or invalid funding events')
        coverage = align_funding(funding_buckets(times, rates), index[a - 60 * D:b])
        if not np.isfinite(coverage).all():
            raise ValueError(f'{s}: raw funding coverage missing in lookback or evaluation')
    boundary, inside = Backtester._funding_arrays(data, symbols, subindex)
    bt = Backtester(initial_capital=initial_capital, trading_fee=.0004*cost_multiplier, slippage=.0005*cost_multiplier)
    previous = None
    decisions = []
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
        # No signals from before the start of this independent window.
        if index[j].hour == 0 and index[j] >= pd.Timestamp(start):
            c = context(market, scores, j, cov_halflife=cov_halflife, cov_shrink=cov_shrink,
                        diag_shrink=diag_shrink, vol_halflife=vol_halflife)
            current = np.array([bt.units.get(s, 0.) * op[s] / bt.capital for s in symbols])
            target = target_weights(j, c, scores, spec, len(symbols))
            w = decide(target, previous, current, c, smooth=smooth, band=band)
            actual = batch_rebalance(bt, symbols, w, op, ts)
            previous = actual.copy()
            row = {'signal_time': index[j], 'execution_time': ts, 'eligible_count': int(c['E'].sum()),
                   'gross': float(np.abs(actual).sum()), 'net': float(actual.sum()),
                   'ex_ante_vol': float(np.sqrt(max(actual[c['idx']] @ c['cov'] @ actual[c['idx']], 0.)))}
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
                    bt.execute_trade(s, 0., cl[s], ts + pd.Timedelta(hours=4), reason='fold_end')
        bt._record(ts + pd.Timedelta(hours=4))
        if bt.bankrupt_at is not None:
            break
    eq = pd.Series([v for _, v in bt.equity_curve], index=pd.DatetimeIndex([t for t, _ in bt.equity_curve]), name='equity')
    if not np.isclose(bt.capital, initial_capital + bt.price_pnl + bt.funding_pnl - bt.trading_cost, atol=1e-7, rtol=1e-10):
        raise AssertionError('ledger identity failed')
    result = BacktestResult(eq, pd.DataFrame(bt.positions_history), bt.trades, bt.calculate_metrics(eq), bt.bankrupt_at, pd.DataFrame(bt.funding_history))
    return ReplayResult(result, pd.DataFrame(decisions))
