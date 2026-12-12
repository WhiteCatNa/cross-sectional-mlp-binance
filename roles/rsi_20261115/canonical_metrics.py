"""Initial-capital-aware, continuous-equity statistics and calendar months."""
import numpy as np
import pandas as pd


def with_initial(equity, start, initial=10000.):
    if not equity.index.is_unique or not equity.index.is_monotonic_increasing:
        raise ValueError('equity timestamps must be unique and ordered')
    if len(equity) == 0 or not np.isfinite(equity).all() or (equity <= 0).any():
        raise ValueError('equity must be finite, positive and nonempty')
    start = pd.Timestamp(start)
    if equity.index[0] <= start:
        raise ValueError('recorded equity must start after initial capital timestamp')
    return pd.concat([pd.Series([initial], index=[start]), equity])


def equity_stats(equity, start, initial=10000.):
    full = with_initial(equity, start, initial)
    dt = full.index.to_series().diff().dropna()
    if not (dt == pd.Timedelta(hours=4)).all():
        raise ValueError('expected uninterrupted 4h equity grid')
    returns = full.pct_change().iloc[1:]
    std = float(returns.std())
    years = (full.index[-1] - full.index[0]).total_seconds() / (365 * 86400)
    episodes, peak_i, trough_i = [], 0, None
    vals = full.to_numpy(float)
    for i in range(1, len(vals)):
        if vals[i] >= vals[peak_i]:
            if trough_i is not None:
                episodes.append((peak_i, trough_i, i))
            peak_i, trough_i = i, None
        elif trough_i is None or vals[i] < vals[trough_i]:
            trough_i = i
    if trough_i is not None:
        episodes.append((peak_i, trough_i, None))
    detail = []
    for p, t, recovery in episodes:
        until = len(vals)-1 if recovery is None else recovery
        detail.append({'peak': str(full.index[p]), 'trough': str(full.index[t]),
                       'recovery': str(full.index[recovery]) if recovery is not None else None,
                       'depth': float(vals[t] / vals[p] - 1),
                       'underwater_days': (full.index[until] - full.index[p]).total_seconds()/86400,
                       'recovered': recovery is not None})
    worst = min(detail, key=lambda x: x['depth']) if detail else None
    return {'total_return': float(vals[-1]/initial-1),
            'annual_return': float((vals[-1]/initial)**(1/years)-1),
            'volatility': std*np.sqrt(365*6),
            'sharpe_ratio': float(returns.mean()/std*np.sqrt(365*6)) if std else 0.,
            'max_drawdown': float((vals/np.maximum.accumulate(vals)-1).min()),
            'final_equity': float(vals[-1]), 'equity_points': len(equity),
            'longest_underwater_days': max((x['underwater_days'] for x in detail), default=0.),
            'max_dd_peak': worst['peak'] if worst else None,
            'max_dd_trough': worst['trough'] if worst else None,
            'max_dd_recovery': worst['recovery'] if worst else None,
            'max_dd_recovered': worst['recovered'] if worst else True}, detail


def monthly_returns(equity, start, initial=10000.):
    full = with_initial(equity, start, initial)
    boundaries = pd.date_range(full.index[0], full.index[-1], freq='MS')
    if boundaries[0] != full.index[0] or boundaries[-1] != full.index[-1]:
        raise ValueError('monthly report requires whole calendar months')
    rows = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if a not in full.index or b not in full.index:
            raise ValueError('month boundary equity missing')
        rows.append({'month': str(a.to_period('M')), 'start_equity': float(full.loc[a]),
                     'end_equity': float(full.loc[b]), 'return': float(full.loc[b]/full.loc[a]-1)})
    return pd.DataFrame(rows)
