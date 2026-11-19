"""Frozen data inputs for the three-arm TFT ablation; no model training here."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from accounting import BARS_PER_DAY, funding_buckets
from nn_core import zscore_paths
from xs_features import build_panel, xs_rank
from xs_seq import CHANNELS, HORIZON, path_returns, step_features

ADDED_CHANNELS = [
    'fund28_rank', 'fund28_abs_clip', 'fund_accel_clip',
    'lowfund_momentum_interaction', 'market_mean_nr28_clip',
    'market_mean_vol28_annualized_clip', 'market_dispersion_nr1_clip',
    'market_breadth_nr28', 'fund28_missing_indicator', 'nr28_missing_indicator',
]

ADDED_CHANNELS_V2 = [
    'fund28_rank', 'fund7_right_tail_crowding', 'fund_accel_clip',
    'crowded_oi_unwind', 'market_mean_nr28_clip',
    'market_mean_vol28_annualized_clip', 'market_dispersion_nr1_clip',
    'market_breadth_nr28', 'idio28_rank', 'amihud28_rank',
]



def causal_funding_grid(index, buckets):
    """4h events and known-empty buckets, determined using only past buckets.

    Events are already bucketed into their completed 4h candle. A bucket with
    no event is zero only less than eight hours after the latest event bucket.
    """
    result = np.full(len(index), np.nan, dtype=float)
    if buckets is None or len(buckets) == 0 or len(index) == 0:
        return result
    buckets = buckets.sort_index()
    if buckets.index.has_duplicates:
        raise ValueError('funding event buckets must be unique')
    values = np.asarray(buckets, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('funding event rate must be finite')
    grid = pd.DatetimeIndex(index).to_numpy(dtype='datetime64[ns]')
    events = pd.DatetimeIndex(buckets.index).to_numpy(dtype='datetime64[ns]')
    pos = np.searchsorted(events, grid, side='right') - 1
    has_past = pos >= 0
    elapsed = np.full(len(grid), np.timedelta64('NaT'), dtype='timedelta64[ns]')
    elapsed[has_past] = grid[has_past] - events[pos[has_past]]
    result[has_past & (elapsed < np.timedelta64(8, 'h'))] = 0.0
    exact = has_past & (elapsed == np.timedelta64(0, 'ns'))
    result[exact] = values[pos[exact]]
    return result


def _load_causal_funding(market, data_dir):
    columns = []
    for symbol in market.symbols:
        path = data_dir / f'{symbol}_funding.csv.gz'
        if not path.exists():
            columns.append(causal_funding_grid(market.index, None))
            continue
        data = pd.read_csv(path, usecols=['calc_time', 'last_funding_rate'])
        if data.empty:
            columns.append(causal_funding_grid(market.index, None))
            continue
        timestamps = pd.to_numeric(data['calc_time'], errors='raise').to_numpy(dtype=float)
        rates = pd.to_numeric(data['last_funding_rate'], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(timestamps).all() or not np.isfinite(rates).all():
            raise ValueError(f'{path}: nonfinite funding timestamp or rate')
        buckets = funding_buckets(timestamps, rates)
        columns.append(causal_funding_grid(market.index, buckets))
    return np.column_stack(columns)


def _changed_stats(old, new, timestamps=None):
    """Count changed cells, treating NaN in both arrays as equal."""
    same = (old == new) | (np.isnan(old) & np.isnan(new))
    changed = ~same
    result = {'changed_cells': int(changed.sum())}
    if timestamps is not None:
        rows = np.flatnonzero(changed.any(axis=tuple(range(1, changed.ndim))))
        result['first_changed_timestamp'] = str(timestamps[rows[0]]) if len(rows) else None
        result['last_changed_timestamp'] = str(timestamps[rows[-1]]) if len(rows) else None
    return result

def _market_moments(values, mask):
    """Per-day mean, population standard deviation and positive fraction."""
    valid = mask & np.isfinite(values)
    n = valid.sum(axis=1)
    clean = np.where(valid, values, 0.0)
    mean = np.divide(clean.sum(axis=1), n, out=np.zeros(len(n)), where=n > 0)
    diff = np.where(valid, values - mean[:, None], 0.0)
    variance = np.divide((diff * diff).sum(axis=1), n, out=np.zeros(len(n)), where=n > 0)
    breadth = np.divide((valid & (values > 0)).sum(axis=1), n,
                        out=np.zeros(len(n)), where=n > 0)
    return mean, np.sqrt(variance), np.where(n > 0, 2 * breadth - 1, 0.0)


def enhanced_features(panel, base=None):
    """Append protocol-defined causal-at-panel-time state features to base.

    Cross-sectional ranks use the existing average-tie rank convention over
    current panel.mask. Market moments use only eligible finite raw values.
    Missing additions are zero and the two requested indicators remain explicit.
    """
    if base is None:
        base = step_features(panel)
    finite_or_nan = lambda x: np.where(np.isfinite(x), x, np.nan)
    fund28 = finite_or_nan(panel.feature('fund_28d'))
    fund7 = finite_or_nan(panel.feature('fund_7d'))
    nr28 = finite_or_nan(panel.feature('nr_28d'))
    nr1 = finite_or_nan(panel.feature('nr_1d'))
    vol28 = finite_or_nan(panel.feature('vol_28'))
    rank_values = np.stack([fund28, nr28], axis=2)
    ranks = xs_rank(np.where(np.isfinite(rank_values), rank_values, np.nan), panel.mask)
    mean_nr28, _, breadth = _market_moments(nr28, panel.mask)
    mean_vol, _, _ = _market_moments(vol28 * np.sqrt(365.0), panel.mask)
    _, dispersion_nr1, _ = _market_moments(nr1, panel.mask)
    broadcast = lambda v: np.broadcast_to(v[:, None], panel.mask.shape)
    additions = [
        ranks[:, :, 0],
        np.clip(fund28 / 0.01, -5, 5),
        np.clip((fund7 / 7 - fund28 / 28) / 0.001, -5, 5),
        -ranks[:, :, 0] * ranks[:, :, 1],
        broadcast(np.clip(mean_nr28, -5, 5)),
        broadcast(np.clip(mean_vol, 0, 5)),
        broadcast(np.clip(dispersion_nr1, 0, 5)),
        broadcast(breadth),
        (~np.isfinite(fund28)).astype(float),
        (~np.isfinite(nr28)).astype(float),
    ]
    extra = np.stack(additions, axis=2)
    extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.concatenate([base, extra], axis=2)


def enhanced_features_v2(panel, base=None):
    """Append V2 causal state features (asymmetric funding crowding, OI unwind, idio_28 & amihud_28 ranks).

    Preserves the 24-channel layout and keeps the 4 market-state channels at
    indices 18..21 for ContextConditionedTFT compatibility.
    """
    if base is None:
        base = step_features(panel)
    finite_or_nan = lambda x: np.where(np.isfinite(x), x, np.nan)
    fund28 = finite_or_nan(panel.feature('fund_28d'))
    fund7 = finite_or_nan(panel.feature('fund_7d'))
    nr28 = finite_or_nan(panel.feature('nr_28d'))
    nr1 = finite_or_nan(panel.feature('nr_1d'))
    vol28 = finite_or_nan(panel.feature('vol_28'))
    oi7 = finite_or_nan(panel.feature('oi_chg_7d'))
    idio28 = finite_or_nan(panel.feature('idio_28'))
    amihud28 = finite_or_nan(panel.feature('amihud_28'))
    rank_values = np.stack([fund28, fund7, oi7, idio28, amihud28], axis=2)
    ranks = xs_rank(rank_values, panel.mask)
    r_fund28, r_fund7, r_oi7, r_idio28, r_amihud28 = [ranks[:, :, i] for i in range(5)]
    mean_nr28, _, breadth = _market_moments(nr28, panel.mask)
    mean_vol, _, _ = _market_moments(vol28 * np.sqrt(365.0), panel.mask)
    _, dispersion_nr1, _ = _market_moments(nr1, panel.mask)
    broadcast = lambda v: np.broadcast_to(v[:, None], panel.mask.shape)
    additions = [
        r_fund28,
        np.maximum(r_fund7 - 0.5, 0.0) * 2.0,
        np.clip((fund7 / 7 - fund28 / 28) / 0.001, -5, 5),
        -np.maximum(r_fund28 - 0.5, 0.0) * np.maximum(r_oi7, 0.0),
        broadcast(np.clip(mean_nr28, -5, 5)),
        broadcast(np.clip(mean_vol, 0, 5)),
        broadcast(np.clip(dispersion_nr1, 0, 5)),
        broadcast(breadth),
        r_idio28,
        r_amihud28,
    ]
    extra = np.stack(additions, axis=2)
    extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.concatenate([base, extra], axis=2)


def _funding_horizon_valid(market, bars, horizon=HORIZON):
    """Valid iff every bucket in (start close, end close] is finite."""
    bars = np.asarray(bars, dtype=np.int64)
    missing = ~np.isfinite(market.funding)
    prefix = np.vstack([np.zeros((1, market.N), dtype=np.int64),
                        np.cumsum(missing, axis=0, dtype=np.int64)])
    valid = np.zeros((len(bars), market.N, horizon), dtype=bool)
    for h in range(1, horizon + 1):
        start = bars + (h - 1) * BARS_PER_DAY
        end = bars + h * BARS_PER_DAY
        within = end < market.T
        if within.any():
            valid[within, :, h - 1] = (
                prefix[end[within] + 1] - prefix[start[within] + 1] == 0
            )
    return valid


def strict_path_targets(market, panel):
    """Return z-scored daily path targets, protecting missing funding buckets.

    Also ensure panel.fwd[1] and panel.fwd[7] reflect coverage for split_rows;
    panel.mask and label_end are deliberately never modified.
    """
    if np.isinf(market.funding).any():
        raise ValueError('funding contains infinite values; cannot safely accumulate path labels')
    Y, _ = path_returns(market, panel.bars, H=HORIZON)
    coverage = _funding_horizon_valid(market, panel.bars)
    invalidated = np.isfinite(Y) & ~coverage
    Y[~coverage] = np.nan
    for horizon in (1, HORIZON):
        if horizon in panel.fwd:
            fwd = panel.fwd[horizon].copy()
            fwd[~coverage[:, :, :horizon].all(axis=2)] = np.nan
            panel.fwd[horizon] = fwd
    yz = zscore_paths(Y, panel.mask)
    stats = {
        'path_shape': list(Y.shape),
        'finite_price_minus_funding_labels_invalidated_by_missing_coverage': int(invalidated.sum()),
        'eligible_finite_labels_invalidated_by_missing_coverage': int((invalidated & panel.mask[:, :, None]).sum()),
        'coverage_invalid_cells_by_horizon': [int((~coverage[:, :, h]).sum()) for h in range(HORIZON)],
        'finite_zscore_labels_by_horizon': [int(np.isfinite(yz[:, :, h]).sum()) for h in range(HORIZON)],
        'coverage_rule': 'all 4h funding buckets from start+1 through end inclusive are finite; out-of-range is invalid',
        'split_rule': 'panel.fwd[1] and panel.fwd[7] are NaN when any corresponding funding interval lacks coverage; panel.mask is unchanged',
    }
    return yz, stats


def prepare(root: Path) -> dict:
    """Load the frozen 60-coin market and return panel, inputs and path labels."""
    from universe import DynamicMarket

    root = Path(root)
    protocol = json.loads((root / 'docs/tft_ablation_20261108/protocol.json').read_text(encoding='utf-8'))
    symbols = protocol['training_symbols']
    if len(symbols) != 60 or len(set(symbols)) != 60:
        raise ValueError('the frozen training universe must have 60 unique symbols')
    market = DynamicMarket(symbols, data_dir=root / 'data', extras=True,
                           extras_lag_days=2, end='2026-09-01')
    if market.symbols != symbols:
        missing = [s for s in symbols if s not in market.symbols]
        raise ValueError(f'60-symbol market incomplete or out of order; missing={missing}')
    # Construct both panels only for a pre-result data-difference audit.  All
    # returned arrays and the market itself use the same causal funding grid.
    old_funding = market.funding
    old_panel = build_panel(market)
    old_base = step_features(old_panel)
    old_enhanced = enhanced_features(old_panel, old_base)
    market.funding = _load_causal_funding(market, root / 'data')
    funding_changed = ~((old_funding == market.funding) |
                        (np.isnan(old_funding) & np.isnan(market.funding)))
    funding_audit = _changed_stats(old_funding, market.funding, market.index)
    funding_audit['changed_symbols'] = [s for s, hit in zip(market.symbols, funding_changed.any(axis=0)) if hit]
    funding_audit['changed_buckets_by_symbol'] = {s: int(funding_changed[:, i].sum())
                                                   for i, s in enumerate(market.symbols)
                                                   if funding_changed[:, i].any()}
    funding_audit['old_nan_new_zero'] = int((np.isnan(old_funding) & (market.funding == 0)).sum())
    funding_audit['old_zero_new_nan'] = int(((old_funding == 0) & np.isnan(market.funding)).sum())
    panel = build_panel(market)
    base = step_features(panel)
    enhanced = enhanced_features(panel, base)
    eligible_feature_diff = (old_enhanced != enhanced) & panel.mask[:, :, None]
    feature_audit = {
        'eligible_changed_coin_days': int(eligible_feature_diff.any(axis=2).sum()),
        'eligible_changed_symbols': [s for s, hit in zip(market.symbols, eligible_feature_diff.any(axis=(0, 2))) if hit],
        'base': _changed_stats(old_base, base, panel.timestamps),
        'enhanced': _changed_stats(old_enhanced, enhanced, panel.timestamps),
        'eligible_changed_cells_by_channel': {
            name: int(eligible_feature_diff[:, :, i].sum())
            for i, name in enumerate(list(CHANNELS) + ADDED_CHANNELS)
        },
        'mask_changed_cells': int((old_panel.mask != panel.mask).sum()),
    }
    del old_funding, old_panel, old_base, old_enhanced, funding_changed, eligible_feature_diff
    mask_before = panel.mask.copy()
    yz, label_audit = strict_path_targets(market, panel)
    if not np.array_equal(mask_before, panel.mask):
        raise RuntimeError('label handling must not alter inference mask')
    if base.shape[2] != 14 or enhanced.shape[2] != 24 or yz.shape != (*panel.mask.shape, HORIZON):
        raise ValueError('unexpected feature or target shape')
    if not np.isfinite(base).all() or not np.isfinite(enhanced).all():
        raise ValueError('nonfinite input features')
    audit = {
        'protocol_status': protocol.get('status'),
        'causality_status': 'funding grid rebuilt using past buckets only; raw-file real-time availability and revisions remain unverified',
        'training_target_proxy': 'legacy close-to-close price minus bucket funding, with complete per-horizon coverage; not exact millisecond execution PnL',
        'funding_grid_comparison_to_original': funding_audit,
        'feature_comparison_to_original_grid': feature_audit,
        'training_symbols': list(market.symbols),
        'market_range': [str(market.index[0]), str(market.index[-1])],
        'market_shape': [market.T, market.N],
        'panel_shape': list(panel.mask.shape),
        'panel_range': [str(panel.timestamps[0]), str(panel.timestamps[-1])],
        'extras_lag_days': market.extras_lag_days,
        'feature_shapes': {'base': list(base.shape), 'enhanced': list(enhanced.shape)},
        'channels': {'base': list(CHANNELS), 'enhanced': list(CHANNELS) + ADDED_CHANNELS},
        'labels': label_audit,
        'feature_definitions': {
            'annualized_volatility': 'raw daily vol_28 * sqrt(365), averaged over eligible finite coins then clipped to [0,5]',
            'market_dispersion': 'population standard deviation (ddof=0) of eligible finite nr_1d, clipped to [0,5]',
            'market_breadth': '2 * fraction strictly positive among eligible finite nr_28d - 1; zero if no valid observations',
            'missing': 'nonfinite additions zero-filled, with fund_28d and nr_28d nonfinite indicators',
            'ranks': 'xs_features.xs_rank using current panel.mask, mean ties, zero for fewer than two finite observations',
        },
        'limitations': [
            'Funding grid is rebuilt from raw event buckets without consulting later event buckets; this changes the data underlying all three arms relative to the original alignment. The protocol records this as a pre-result data-correctness clarification shared by all arms.',
            'Daily funding feature windows inherit raw_features minimum-observation conventions and do not require complete funding coverage.',
            'Raw file availability, revisions and historical training chronology cannot be proven by this in-memory audit.',
        ],
    }
    return {'market': market, 'panel': panel, 'features': {'base': base, 'enhanced': enhanced},
            'Yz': yz, 'channels': audit['channels'], 'data_audit': audit}
