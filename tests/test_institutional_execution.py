import numpy as np
import pandas as pd
import pytest

from backtest import Backtester
from institutional_execution import batch_rebalance, constrain, context, decide, replay, target_weights


def test_batch_post_cost_weights_and_exit():
    bt = Backtester(initial_capital=10000, trading_fee=.004, slippage=.005)
    names = ['A', 'B']
    prices = {'A': 100., 'B': 100.}
    actual = batch_rebalance(bt, names, np.array([.2, -.2]), prices, pd.Timestamp('2024-01-01'))
    assert np.allclose(actual, [.2, -.2])
    assert bt.capital == pytest.approx(10000 / (1 + .009 * .4))
    assert max(map(abs, bt.position_weights().values())) <= .2 + 1e-12
    batch_rebalance(bt, names, np.zeros(2), prices, pd.Timestamp('2024-01-02'))
    assert not any(bt.units.values())
    assert bt.capital == pytest.approx(10000 - bt.trading_cost)


def test_band_exits_caps_and_risk_scale_down():
    c = {'E': np.array([True, False, True]), 'idx': np.array([0, 2]), 'cov': np.eye(2)}
    previous = np.array([.21, .1, -.2])
    current = np.array([.21, .1, -.2])
    target = np.array([.21, 0., -.2])
    w = decide(target, previous, current, c)
    assert w[1] == 0
    assert np.max(np.abs(w)) <= .2
    assert np.linalg.norm(w[[0, 2]]) <= .05 + 1e-12
    assert np.all(np.abs(w) <= np.abs(previous))
    c2 = {'E': np.ones(4, dtype=bool), 'idx': np.arange(4), 'cov': np.zeros((4, 4))}
    out = constrain(np.array([.3, .3, .3, -.1]), c2)
    assert max(abs(out)) <= .2 and abs(sum(out)) <= .5 + 1e-12 and sum(abs(out)) <= 3


def test_sleeves_normalized_separately_before_mixing():
    c = {'E': np.ones(4, dtype=bool), 'idx': np.arange(4), 'cov': np.eye(4), 'vol30': np.ones(4)}
    scores = {'a': np.array([[0., 1., 2., 3.]]), 'b': np.array([[3., 2., 1., 0.]]),
              'f': np.array([[0., 2., 3., 1.]])}
    a = target_weights(0, c, scores, {'neural_weights': {'a': 1, 'b': 2}, 'factor_key': None, 'neural_fraction': 1.}, 4)
    f = target_weights(0, c, scores, {'neural_weights': {}, 'factor_key': 'f', 'neural_fraction': 0.}, 4)
    mix = target_weights(0, c, scores, {'neural_weights': {'a': 1, 'b': 2}, 'factor_key': 'f', 'neural_fraction': .5}, 4)
    assert np.linalg.norm(a) == pytest.approx(.05)
    assert np.linalg.norm(f) == pytest.approx(.05)
    combined = .5 * (a + f)
    assert np.allclose(mix, combined * .05 / np.linalg.norm(combined))
    assert np.linalg.norm(mix) == pytest.approx(.05)


class Market:
    def __init__(self):
        self.index = pd.date_range('2023-10-01', '2024-01-03 20:00', freq='4h')
        self.symbols = ['A', 'B']
        self.close = np.full((len(self.index), 2), 100.)
        self.funding = np.zeros_like(self.close)
    def eligible(self, t):
        return np.ones(2, dtype=bool)
    def daily_quote_volume(self, t):
        return np.full(2, 1e9)


def test_replay_next_open_raw_funding_and_ledger():
    m = Market()
    data = {}
    # The first decision at Jan 1 00:00 executes at 04:00. 04:00 exact is old
    # (flat), while 04:00:00.001 and 06:00 are charged to the new units.
    for name in m.symbols:
        frame = pd.DataFrame({'open': 100., 'close': 100.}, index=m.index)
        frame.attrs['funding_events'] = tuple((int(pd.Timestamp(t).timestamp()*1000), r) for t, r in [
            ('2024-01-01 04:00:00', .02), ('2024-01-01 04:00:00.001', .01), ('2024-01-01 06:00:00', .01)])
        data[name] = frame
    a = np.tile(np.array([1., 2.]), (len(m.index), 1))
    # B long, A short; different funding makes hand calculation nonzero.
    for s in m.symbols:
        regular = [(int(t.value // 10**6), 0.) for t in pd.date_range('2023-10-30 16:00', '2024-01-02 08:00', freq='8h')]
        events = list(data[s].attrs['funding_events']) if s == 'B' else [(int(pd.Timestamp('2024-01-01 06:00').value // 10**6), .005)]
        occupied = {t for t, _ in events}
        data[s].attrs['funding_events'] = tuple(events + [x for x in regular if x[0] not in occupied])
    spec = {'neural_weights': {'model': 1.}, 'factor_key': None, 'neural_fraction': 1.}
    result = replay(m, data, {'model': a, 'factor': a}, spec, '2024-01-01', '2024-01-02')
    row = result.decisions.iloc[0]
    assert row.execution_time == pd.Timestamp('2024-01-01 04:00')
    assert row.signal_time == pd.Timestamp('2024-01-01 00:00')
    fund = result.result.funding_history
    assert fund['rate_sum'].sum() == pytest.approx(.025)
    assert result.result.metrics['funding_pnl'] == pytest.approx(sum(fund.pnl))
    metrics = result.result.metrics
    assert metrics['final_equity'] == pytest.approx(10000 + metrics['price_pnl'] + metrics['funding_pnl'] - metrics['trading_cost'])
    assert result.result.trades[-1]['reason'] == 'fold_end'


def test_context_common_mask_and_past_only():
    m = Market()
    t = m.index.get_loc(pd.Timestamp('2024-01-01'))
    score = np.ones((len(m.index), 2))
    score[t, 1] = np.nan
    c = context(m, {'model': score, 'factor': np.ones_like(score)}, t)
    assert c['E'].tolist() == [True, False]
    before = c['cov'].copy()
    m.close[t+1:] = 900
    assert np.array_equal(before, context(m, {'model': score, 'factor': np.ones_like(score)}, t)['cov'])


def test_missing_funding_rejected():
    m = Market()
    m.funding[m.index.get_loc(pd.Timestamp('2024-01-01')), 0] = np.nan
    data = {s: pd.DataFrame({'open': 100., 'close': 100., 'funding_settle': 0.}, index=m.index) for s in m.symbols}
    scores = {'model': np.ones((len(m.index), 2))}
    with pytest.raises(ValueError, match='funding missing'):
        replay(m, data, scores, {'neural_weights': {}, 'factor_key': None, 'neural_fraction': 0.}, '2024-01-01', '2024-01-02')


def test_band_cannot_block_movement_toward_reversed_target():
    c = {'E': np.ones(2, dtype=bool), 'idx': np.arange(2), 'cov': np.zeros((2, 2))}
    current = np.array([.002, -.002])
    target = -current
    w = decide(target, current, current, c)
    assert np.allclose(w, .4 * current)


def test_raw_funding_coverage_and_duplicate_events_rejected():
    m = Market()
    scores = {'model': np.ones((len(m.index), 2))}
    spec = {'neural_weights': {'model': 1.}, 'factor_key': None, 'neural_fraction': 1.}
    data = {}
    for s in m.symbols:
        frame = pd.DataFrame({'open': 100., 'close': 100.}, index=m.index)
        frame.attrs['funding_events'] = ((int(m.index[0].value // 10**6), .01),)
        data[s] = frame
    with pytest.raises(ValueError, match='funding coverage'):
        replay(m, data, scores, spec, '2024-01-01', '2024-01-02')
    for s in m.symbols:
        data[s].attrs['funding_events'] = ((1, .01), (1, .01))
    with pytest.raises(ValueError, match='duplicate'):
        replay(m, data, scores, spec, '2024-01-01', '2024-01-02')
