"""Deterministic execution, funding and turnover-policy regressions."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from backtest import Backtester
from position_manager import allocate_portfolio


def book():
    index = pd.date_range("2024-01-01", periods=5, freq="4h")
    frames = {s: pd.DataFrame({"open": 100., "close": 100., "volatility": .01,
                               "funding_settle": 0.}, index=index) for s in ("AAA", "BBB")}
    predictions = {"AAA": pd.Series(1., index=index), "BBB": pd.Series(-1., index=index)}
    return index, frames, predictions


def run(frames, predictions, target=None, **kw):
    symbols = list(frames)
    with patch.object(config, "SYMBOLS", symbols), patch.object(config, "LOOKBACK_BARS", 0), \
         patch("backtest.allocate_portfolio", return_value=target or {"AAA": .1, "BBB": -.1}):
        return Backtester(trading_fee=0, slippage=0, **kw).run(frames, predictions, rebalance_interval=100)


def test_signal_uses_previous_close_and_executes_at_next_open():
    index, frames, pp = book()
    frames['AAA'].loc[index[1]:, 'open'] = 120.
    frames['AAA'].loc[index[1]:, 'close'] = 120.
    res = run(frames, pp)
    assert res.trades[0]['timestamp'] == index[1]
    assert res.trades[0]['price'] == 120
    assert res.metrics['price_pnl'] == 0  # no fictitious profit from the pre-entry gap
    pp['AAA'].iloc[1:] = -999
    other = run(frames, pp)
    pd.testing.assert_series_equal(res.equity_curve, other.equity_curve)


def test_exact_open_funding_goes_to_old_holdings_inside_to_new():
    index, frames, pp = book()
    # 04:00 event sees flat book; +1ms and 08:00 events see long AAA, short BBB.
    for s in frames:
        frames[s].attrs['funding_events'] = tuple((int(t.value // 10**6), rate) for t, rate in [
            (index[1], .9), (index[1] + pd.Timedelta(milliseconds=1), .01), (index[2], .02)])
    res = run(frames, pp, target={'AAA': .1, 'BBB': -.05})
    assert res.metrics['funding_pnl'] == pytest.approx(-15.)
    assert res.metrics['final_equity'] == pytest.approx(9985.)
    assert len(res.funding_history) == 4
    assert res.funding_history.query("symbol == 'BBB'").pnl.sum() == pytest.approx(15.)


def test_funding_paid_before_same_open_exit_and_no_double_charge():
    index, frames, pp = book()
    frames['AAA'].loc[index[1]:, 'close'] = 90.  # stop observed at close, exits 08:00
    frames['AAA'].loc[index[2]:, 'open'] = 90.
    frames['AAA'].attrs['funding_events'] = ((int(index[2].value // 10**6), .01),)
    frames['BBB'].attrs['funding_events'] = ((int(index[2].value // 10**6), .01),)
    res = run(frames, pp)
    assert next(t for t in res.trades if t['reason'] == 'stop_loss')['timestamp'] == index[2]
    assert res.metrics['funding_pnl'] == pytest.approx(1.)  # long pays 9, short receives 10


def test_initial_entry_cost_included_in_drawdown_and_accounting():
    _, frames, pp = book()
    with patch.object(config,'SYMBOLS', list(frames)), patch.object(config,'LOOKBACK_BARS',0), \
         patch('backtest.allocate_portfolio',return_value={'AAA': .1}):
        res = Backtester(trading_fee=.01,slippage=0).run(frames,pp,rebalance_interval=100)
    assert res.metrics['max_drawdown'] == pytest.approx(-.001)
    assert res.metrics['final_equity'] == pytest.approx(10000 + res.metrics['price_pnl']
        + res.metrics['funding_pnl'] - res.metrics['trading_cost'])


def test_missing_funding_and_gap_fail_closed():
    index, frames, pp = book()
    frames['AAA'].attrs['funding_missing'] = True
    with pytest.raises(ValueError, match='funding file missing'):
        run(frames,pp)
    frames['AAA'].attrs.clear()
    frames={s:f.drop(index[2]) for s,f in frames.items()}
    with pytest.raises(ValueError, match='missing 4h'):
        run(frames,pp)


def test_rank_buffer_retains_incumbent_and_caps_count_and_direction():
    pred = {str(k): float(10-k) for k in range(20)}
    base = allocate_portfolio(pred,{},0,top_n_long=5,top_n_short=5)
    buffered = allocate_portfolio(pred,{},0,top_n_long=5,top_n_short=5,
                                 current_positions={'5':.05,'6':.04,'19':.05}, retain_rank=8)
    assert '5' not in base and buffered['5'] > 0 and buffered['6'] > 0
    assert buffered['19'] < 0  # an old long cannot survive a direction reversal
    assert sum(w>0 for w in buffered.values()) == 5
    assert sum(w<0 for w in buffered.values()) == 5
    assert sum(map(abs,buffered.values())) <= 1.00000001


def test_band_keeps_small_adjustment_but_allows_exit_flip_and_risk_cut():
    e = Backtester(trading_fee=0,slippage=0,no_trade_band=.005)
    e.execute_trade('AAA', .10,100,pd.Timestamp('2024-01-01'))
    def rebalance(target,vol=.01):
        with patch('backtest.allocate_portfolio',return_value=target):
            e.rebalance(pd.Timestamp('2024-01-02'), {'AAA':1}, {'AAA':vol}, {'AAA':100})
    rebalance({'AAA':.103})
    assert len(e.trades)==1
    rebalance({'AAA':.098},vol=.2)  # risk cap below current position overrides band
    assert len(e.trades)==2
    rebalance({'AAA':-.098})
    assert e.units['AAA'] < 0
    rebalance({})
    assert e.units['AAA']==0


def test_first_signal_candle_is_not_executed_until_following_open():
    index, frames, pp = book()
    with patch.object(config,'SYMBOLS',list(frames)), patch.object(config,'LOOKBACK_BARS',0), \
         patch('backtest.allocate_portfolio',return_value={'AAA':.1}):
        res=Backtester(trading_fee=0,slippage=0).run(frames,pp,rebalance_interval=1,start=index[2])
    assert res.trades[0]['timestamp']==index[3]


def test_terminal_close_is_charged_and_leaves_flat_book():
    index, frames, pp = book()
    with patch.object(config,'SYMBOLS',list(frames)), patch.object(config,'LOOKBACK_BARS',0), \
         patch('backtest.allocate_portfolio',return_value={'AAA':.1}):
        res=Backtester(trading_fee=.01,slippage=0,liquidate_at_end=True).run(frames,pp,rebalance_interval=100)
    assert res.trades[-1]['reason']=='fold_end'
    assert res.trades[-1]['timestamp']==index[-1]+pd.Timedelta(hours=4)
    assert res.metrics['trading_cost']==pytest.approx(20.)
    assert res.positions_history.iloc[-1].leverage==0


def test_absolute_daily_grid_survives_slicing():
    index=pd.date_range('2023-12-31 20:00',periods=9,freq='4h')
    _, frames, pp=book()
    frames={s:f.reindex(index).fillna({'open':100.,'close':100.,'volatility':.01,'funding_settle':0.})
            for s,f in frames.items()}
    pp={s:p.reindex(index).ffill().bfill() for s,p in pp.items()}
    with patch.object(config,'SYMBOLS',list(frames)), patch.object(config,'LOOKBACK_BARS',0), \
         patch('backtest.allocate_portfolio',return_value={'AAA':.1}):
        res=Backtester(trading_fee=0,slippage=0,decision_hour=0).run(frames,pp,start=index[0])
    assert res.trades[0]['timestamp']==pd.Timestamp('2024-01-01 04:00')


def test_duplicate_funding_events_rejected():
    index, frames, pp=book()
    t=int(index[2].value//10**6)
    frames['AAA'].attrs['funding_events']=((t,.01),(t,.02))
    with pytest.raises(ValueError,match='duplicate funding'):
        run(frames,pp)
