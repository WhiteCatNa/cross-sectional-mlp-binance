"""Frozen factor signals and portfolio specifications for the institutional replay."""

import numpy as np

from xs_features import raw_features, xs_rank


def structured_carry_momentum_scores(market, use_eligible_mask=False):
    """Return causal pre-2024 structural carry + risk-normalized momentum scores.

    Motivated strictly by the pre-2024 (2021-05-31 to 2023-06-12) cross-sectional
    IC and quintile analysis in ``roles/feature_relations_20261114/relationships.json``:
      - ``fund_28d``: linear negative carry (IC = -0.0275, Q5 = -52.3 bps)
      - ``fund_7d``: right-tail crowding cliff above rank > 0.1 (Q4 = -23.3 bps, Q5 = -55.0 bps)
      - ``fund_accel``: right-tail funding acceleration cliff above rank > 0.0 (Q5 = -47.1 bps)
      - ``nr_28d``: 28-day risk-normalized momentum (Q5 = +114.0 bps pool / +308.6 bps val)
      - ``vol_28``: high-volatility penalty above rank > 0.2 (IC = -0.1158, Q3..Q5 negative)
    """
    if getattr(market, 'extras_lag_days', None) != 2:
        raise ValueError('market must use extras_lag_days=2')
    bars = np.flatnonzero(np.asarray(market.index.hour) == 0)
    raw = raw_features(market, bars)
    f28 = raw['fund_28d'].to_numpy()
    f7 = raw['fund_7d'].to_numpy()
    values = np.stack([
        f28,
        f7,
        raw['nr_28d'].to_numpy(),
        raw['vol_28'].to_numpy(),
        (f7 / 7.0) - (f28 / 28.0),
    ], axis=2)
    if use_eligible_mask:
        mask = np.array([market.eligible(int(b)) for b in bars], dtype=bool)
    else:
        mask = np.ones(values.shape[:2], dtype=bool)
    finite = np.isfinite(values) & mask[:, :, None]
    values = np.where(finite, values, np.nan)
    ranks = xs_rank(values, mask)
    valid = finite & (finite.sum(axis=1, keepdims=True) >= 2)
    ranks = np.where(valid, ranks, np.nan)
    rf28 = ranks[:, :, 0]
    rf7 = ranks[:, :, 1]
    rnr28 = ranks[:, :, 2]
    rvol28 = ranks[:, :, 3]
    rfaccel = ranks[:, :, 4]
    scores = (
        -0.55 * rf28
        - 0.45 * np.maximum(rf7 - 0.1, 0.0)
        - 0.20 * np.maximum(rfaccel, 0.0)
        + 0.55 * rnr28
        - 0.20 * np.maximum(rvol28 - 0.2, 0.0)
    )
    aligned = np.full((len(market.index), len(market.symbols)), np.nan)
    aligned[bars] = scores
    return aligned


def factor_scores(market, include_extended=False):
    """Return causal factor scores on the market's full 4-hour grid.

    Only 00:00 UTC source candles have scores. Cross-sectional ranks use all
    finite values in the supplied universe, with average ranks for ties, as in
    ``xs_features.xs_rank``. Missing values and ranks with fewer than two
    observations stay NaN; the execution engine applies the common eligibility
    mask separately. The caller must construct the market with extras lagged
    two days; funding and price features retain their existing raw definitions.
    """
    if getattr(market, 'extras_lag_days', None) != 2:
        raise ValueError('market must use extras_lag_days=2')
    bars = np.flatnonzero(np.asarray(market.index.hour) == 0)
    raw = raw_features(market, bars)
    values = np.stack([raw['fund_28d'].to_numpy(), raw['nr_28d'].to_numpy()], axis=2)
    finite = np.isfinite(values)
    values = np.where(finite, values, np.nan)
    ranks = xs_rank(values, np.ones(values.shape[:2], dtype=bool))
    valid = finite & (finite.sum(axis=1, keepdims=True) >= 2)
    ranks = np.where(valid, ranks, np.nan)
    low = -ranks[:, :, 0]
    momentum = (low + ranks[:, :, 1]) / 2.0
    out = {}
    for name, scores in (('low_funding', low), ('funding_momentum', momentum)):
        aligned = np.full((len(market.index), len(market.symbols)), np.nan)
        aligned[bars] = scores
        out[name] = aligned
    if include_extended:
        out['structured_carry_momentum'] = structured_carry_momentum_scores(market)
    return out


def variant_specs(include_extended=False):
    """Return all 11 fixed arms; weights describe the neural sleeve only.

    Execution must risk-normalize each neural portfolio, blend using the
    normalized neural weights, and re-normalize that sleeve before combining
    it with the independently risk-normalized factor sleeve.
    """
    neural = {
        'tft': {'tft': 1.0},
        'stec_tft': {'stec_tft': 1.0},
        'five_tft2': {'stec_tft': 1.0, 'tft': 2.0, 'listnet_h7': 1.0,
                      'attn_listnet_h1': 1.0, 'sharpe_net_h1': 1.0},
    }
    specs = {}
    for name, weights in neural.items():
        specs[name] = {'neural_weights': dict(weights), 'factor_key': None,
                       'neural_fraction': 1.0}
        for factor in ('low_funding', 'funding_momentum'):
            specs[f'{name}_plus_{factor}'] = {
                'neural_weights': dict(weights), 'factor_key': factor,
                'neural_fraction': 0.5,
            }
    for factor in ('low_funding', 'funding_momentum'):
        specs[factor] = {'neural_weights': {}, 'factor_key': factor,
                         'neural_fraction': 0.0}
    if include_extended:
        specs['tft_plus_structured_carry_momentum'] = {
            'neural_weights': {'tft': 1.0},
            'factor_key': 'structured_carry_momentum',
            'neural_fraction': 0.6,
        }
        specs['structured_carry_momentum'] = {
            'neural_weights': {},
            'factor_key': 'structured_carry_momentum',
            'neural_fraction': 0.0,
        }
    return specs
