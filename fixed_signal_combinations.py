"""Predeclared signed-rank combinations; no fitting or window-dependent weights."""
from types import MappingProxyType
import numpy as np

COMBINATIONS = MappingProxyType({
    'funding_28d': MappingProxyType({'fund_28d': -1.0}),
    'momentum_28d': MappingProxyType({'nr_28d': 1.0}),
    'funding_momentum_equal': MappingProxyType({'fund_28d': -.5, 'nr_28d': .5}),
    'top3_equal': MappingProxyType({'fund_28d': -1/3, 'nr_28d': 1/3, 'max_28': 1/3}),
})
PRIMARY = 'funding_momentum_equal'


def combination_scores(factors, name):
    weights = COMBINATIONS[name]
    result = None
    first = factors[next(iter(weights))]
    for feature, weight in weights.items():
        frame = factors[feature]
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError('Factor axes must match; do not silently change the universe')
        if not np.isfinite(weight):
            raise ValueError('Weights must be finite')
        term = weight * frame
        result = term if result is None else result + term
    # Arithmetic propagates missing components: never redistribute their weight.
    return result
