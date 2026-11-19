"""Offline regressions for liquidation, account isolation and equity peaks."""
import copy
import fcntl
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import nn_ew_live as L
from test_nn_ew_live_trading import FakeExchange, client, SYMS


class Account:
    mode = 'live'
    dry_run = False

    def __init__(self, equity=1000., quantity=1., fill=1.):
        self.equity, self.fill = equity, fill
        self.held = {'R1USDT': {'qty': quantity, 'mark': 100.}} if quantity else {}
        self.universe = {'R1USDT'}
        self.queries, self.closes, self.tags, self.latched_before_send = 0, 0, [], []
        self.fail_read = False
        self.fail_after_close = False

    def strategy_equity(self, paths=None):
        self.queries += 1
        if self.fail_read:
            raise ConnectionError('simulated unavailable position query')
        return self.equity

    def check_unexpected(self, paths):
        pass

    def flatten_all(self, tag, paths):
        self.closes += 1
        self.tags.append(tag)
        self.latched_before_send.append(L.load_state(paths)['status'])
        for symbol in list(self.held):
            self.held[symbol]['qty'] *= 1 - self.fill
            if self.held[symbol]['qty'] == 0:
                del self.held[symbol]
        if self.fail_after_close:
            self.fail_read = True
        return pd.DataFrame([{'symbol': 'R1USDT', 'status': 'PARTIAL' if self.held else 'FILLED'}])


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv('NN_EW_NO_NOTIFY', '1')
    monkeypatch.delenv('NN_EW_ALERT_WEBHOOK', raising=False)
    paths = L.Paths(tmp_path / 'state')
    state = copy.deepcopy(L.DEFAULT_STATE)
    state.update(status='on', mode='live', capital=1000., equity=1000., peak_equity=1000.,
                 last_decision_time='2026-11-12 00:00:00', positions={'R1USDT': .1})
    L.save_state(state, paths)
    account = Account()
    monkeypatch.setattr(L, 'make_account', lambda state, dry_run=False: account)
    args = lambda *words: L.parser().parse_args([*words, '--skip-update', '--out', str(paths.root), '--workers', '1'])
    return SimpleNamespace(paths=paths, state=state, account=account, args=args)


def update_state(case, **updates):
    state = L.load_state(case.paths)
    state.update(updates)
    L.save_state(state, case.paths)


def test_partial_liquidation_survives_restart_then_confirms_flat(case):
    case.account.equity, case.account.fill = 900., .5
    first = L.cmd_run(case.args('run'), case.paths, account=case.account)
    pending = L.load_state(case.paths)
    assert first['status'] == pending['status'] == 'liquidating'
    assert pending['live_qty'] == {'R1USDT': .5} and pending['positions']['R1USDT'] > 0
    assert case.account.latched_before_send == ['liquidating']
    restarted = Account(1100., quantity=.5)  # Equity recovery cannot release the latch.
    second = L.cmd_run(case.args('run'), case.paths, account=restarted)
    assert second['status'] == 'killed' and second['residual_qty'] == {}
    assert case.account.tags == ['liq1'] and restarted.tags == ['liq2']
    assert L.load_state(case.paths)['positions'] == {}
    assert sorted(p.name for p in case.paths.orders.iterdir()) == ['liq1.csv', 'liq2.csv']


def test_real_client_retry_orders_are_reduce_only_and_have_distinct_ids(case, monkeypatch):
    monkeypatch.setattr('time.sleep', lambda _: None)
    monkeypatch.setattr('download.SYMBOLS', SYMS)
    ex = FakeExchange(positions={'R1USDT': 2.}, fill=.5)
    ex.upnl = {'R1USDT': -100.}
    acct = L.BinanceAccount({}, client=client(ex))
    assert L.cmd_risk(case.args('risk-check'), case.paths, acct)['status'] == 'liquidating'
    ex.fill = 1.
    assert L.cmd_risk(case.args('risk-check'), case.paths, acct)['status'] == 'killed'
    posts = [p for method, path, p in ex.calls if method == 'POST' and path == '/fapi/v1/order']
    assert len(posts) >= 2
    assert all(p['reduceOnly'] == 'true' and p['side'] == 'SELL' for p in posts)
    assert len({p['newClientOrderId'] for p in posts}) == len(posts)
    assert not any(ex.pos.values())


@pytest.mark.parametrize('status', ['liquidating', 'killed'])
def test_legacy_latches_cannot_open_a_new_book(case, status, monkeypatch):
    update_state(case, status=status)
    case.account.equity, case.account.fill = 1100., 0.
    scorer = Mock(side_effect=AssertionError('must not score'))
    monkeypatch.setattr(L, 'refresh_data', Mock(side_effect=AssertionError('must not load data')))
    result = L.cmd_run(case.args('run'), case.paths, scorer=scorer, account=case.account)
    assert result['status'] == 'liquidating'
    scorer.assert_not_called()
    # A direct daily decision must observe the same latch before model preparation.
    result = L.decide(L.load_state(case.paths), None, case.paths, 1, account=case.account, scorer=scorer)
    assert result['status'] == 'liquidating'
    scorer.assert_not_called()


@pytest.mark.parametrize('command', ['on', 'reset-kill-switch', 'off_keep'])
def test_control_commands_cannot_cancel_pending_liquidation(case, command):
    update_state(case, status='liquidating')
    before = case.paths.state.read_bytes()
    with pytest.raises(SystemExit):
        if command == 'on':
            L.cmd_on(case.args('on', '--mode', 'live', '--capital', '1000', '--confirm', L.CONFIRM_WORD, '--no-run'),
                     case.paths, account=case.account)
        elif command == 'off_keep':
            L.cmd_off(case.args('off', '--keep'), case.paths, account=case.account)
        else:
            L.cmd_reset(case.args(command), case.paths, account=case.account)
    assert case.paths.state.read_bytes() == before


@pytest.mark.parametrize('failed_read', [False, True])
def test_legacy_killed_cannot_bypass_guard_with_off_keep(case, failed_read):
    update_state(case, status='killed')
    case.account.fail_read = failed_read
    before = case.paths.state.read_bytes()
    with pytest.raises(SystemExit):
        L.cmd_off(case.args('off', '--keep'), case.paths, account=case.account)
    assert case.paths.state.read_bytes() == before


def test_off_keeps_kill_destination_and_retries_remaining_inventory(case):
    update_state(case, status='liquidating', liquidation_destination='killed')
    case.account.fill = .5
    result = L.cmd_off(case.args('off'), case.paths, account=case.account)
    assert result['status'] == 'liquidating'
    assert L.load_state(case.paths)['liquidation_destination'] == 'killed'


def test_normal_off_waits_for_zero_without_market_data(case, monkeypatch):
    monkeypatch.setattr(L, 'refresh_data', Mock(side_effect=AssertionError('no market required')))
    case.account.fill = .5
    assert L.cmd_off(case.args('off'), case.paths, account=case.account)['status'] == 'liquidating'
    case.account.fill = 1.
    assert L.cmd_run(case.args('run'), case.paths, account=case.account)['status'] == 'off'


def test_off_preview_does_not_hold_account_lock_or_overwrite_live_state(case, monkeypatch):
    market = fresh_market(monkeypatch)
    # The guard runs during the preview's slow data work, and is the only writer.
    guarded_state = []
    def refresh(*_):
        case.account.equity = 1100.
        assert L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'] == 'no_new_decision'
        guarded_state.append(case.paths.state.read_bytes())
    def preview(state, market, paths, workers, **kwargs):
        assert kwargs['account'].dry_run and kwargs['flatten']
        assert paths.root == case.paths.root / 'dry_run'
        state['peak_equity'] = 9999.
        L.save_state(state, paths)
        return {'status': 'ok'}
    monkeypatch.setattr(L, 'refresh_data', refresh)
    monkeypatch.setattr(L, 'decide', preview)
    result = L.cmd_off(case.args('off', '--dry-run'), case.paths, market, Account())
    assert result['status'] == 'ok'
    assert case.paths.state.read_bytes() == guarded_state[0]
    assert L.load_state(case.paths)['peak_equity'] == 1100.
    assert case.account.closes == 0


def test_failed_post_close_read_never_claims_flat_and_can_recover(case):
    case.account.equity, case.account.fail_after_close = 900., True
    first = L.cmd_risk(case.args('risk-check'), case.paths, case.account)
    assert first['status'] == 'liquidating'
    assert L.load_state(case.paths)['live_qty']  # Last confirmed snapshot retained.
    case.account.fail_read = False
    assert L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'] == 'killed'
    assert case.account.closes == 1  # Query confirms prior fills; do not re-send blindly.


def test_failed_submission_remains_latched(case, monkeypatch):
    case.account.equity = 900.
    monkeypatch.setattr(case.account, 'flatten_all', Mock(side_effect=ConnectionError()))
    assert L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'] == 'liquidating'
    assert L.load_state(case.paths)['live_qty']


def test_legacy_killed_query_failure_refuses_reset(case):
    update_state(case, status='killed')
    case.account.fail_read = True
    with pytest.raises(SystemExit):
        L.cmd_reset(case.args('reset-kill-switch'), case.paths, case.account)
    state = L.load_state(case.paths)
    assert state['status'] == 'killed' and state['risk_error'] == 'ConnectionError'


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_equity_fails_closed(case, value, monkeypatch):
    case.account.equity = value
    refresh = Mock(side_effect=AssertionError('guard must stop before data'))
    monkeypatch.setattr(L, 'refresh_data', refresh)
    assert L.cmd_run(case.args('run'), case.paths, account=case.account)['status'] == 'risk_error'
    assert case.account.closes == 0
    refresh.assert_not_called()


def test_failed_initial_position_query_stops_new_decisions(case, monkeypatch):
    case.account.fail_read = True
    refresh = Mock(side_effect=AssertionError('no market work on an unverified account'))
    monkeypatch.setattr(L, 'refresh_data', refresh)
    assert L.cmd_run(case.args('run'), case.paths, account=case.account)['status'] == 'risk_error'
    assert case.account.closes == 0
    refresh.assert_not_called()


def test_daily_drawdown_does_not_inherit_previous_off_destination(case, monkeypatch):
    state = L.load_state(case.paths)
    state['liquidation_destination'] = 'off'  # Prior normal shutdown.
    market = SimpleNamespace(index=pd.DatetimeIndex(['2026-11-13']), symbols=['R1USDT'], N=1)
    monkeypatch.setattr(L, 'Ensemble', lambda *a, **kw: object())
    monkeypatch.setattr(L, 'build_ensemble', lambda *a: object())
    case.account.snapshot = lambda *a: (np.zeros(1), 900.)
    result = L.decide(state, market, case.paths, 1, account=case.account, t=0, scorer=lambda *a: {})
    assert result['status'] == 'killed'
    assert L.load_state(case.paths)['liquidation_destination'] == 'killed'


def test_peak_survives_restart_and_drives_drawdown(case):
    case.account.equity = 1100.
    assert L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'] == 'no_new_decision'
    assert L.load_state(case.paths)['peak_equity'] == 1100.
    restarted = Account(1000.)
    assert L.cmd_risk(case.args('risk-check'), case.paths, restarted)['status'] == 'killed'
    assert restarted.closes == 1
    assert L.load_state(case.paths)['peak_equity'] == 1100.
    L.cmd_reset(case.args('reset-kill-switch'), case.paths, restarted)
    assert L.load_state(case.paths)['peak_equity'] == 1000.


def test_successful_post_close_snapshot_also_updates_peak(case, monkeypatch):
    case.account.equity = 900.
    close = case.account.flatten_all
    def close_then_recover(*args):
        orders = close(*args)
        case.account.equity = 1100.
        return orders
    monkeypatch.setattr(case.account, 'flatten_all', close_then_recover)
    assert L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'] == 'killed'
    state = L.load_state(case.paths)
    assert state['equity'] == state['peak_equity'] == 1100.


@pytest.mark.parametrize('status', ['on', 'liquidating', 'killed'])
def test_dry_run_guard_never_changes_state_or_closes(case, status):
    update_state(case, status=status)
    case.account.equity = 900.
    before = case.paths.state.read_bytes()
    L.cmd_risk(case.args('risk-check', '--dry-run'), case.paths, case.account)
    L.cmd_reset(case.args('reset-kill-switch', '--dry-run'), case.paths, case.account)
    assert case.paths.state.read_bytes() == before
    assert case.account.queries == case.account.closes == 0


def fresh_market(monkeypatch):
    market = SimpleNamespace(index=pd.DatetimeIndex(['2026-11-13 00:00:00']))
    monkeypatch.setattr(L, 'Ensemble', lambda *a, **k: SimpleNamespace(decision_bars=lambda *a, **k: [0]))
    monkeypatch.setattr(L, 'check_data', lambda *a: (True, []))
    return market


@pytest.mark.parametrize('failure', ['timeout', 'stale', 'incomplete'])
def test_guard_precedes_market_failure(case, monkeypatch, failure):
    case.account.equity = 1100.
    market = fresh_market(monkeypatch)
    refresh = Mock()
    monkeypatch.setattr(L, 'refresh_data', refresh)
    now = pd.Timestamp('2026-11-13 04:10')
    if failure == 'timeout':
        refresh.side_effect = TimeoutError('synthetic')
        with pytest.raises(TimeoutError):
            L.cmd_run(case.args('run'), case.paths, now=now, market=market, account=case.account)
    else:
        if failure == 'stale':
            market.index = market.index - pd.Timedelta(days=1)
        else:
            monkeypatch.setattr(L, 'check_data', lambda *a: (False, []))
        result = L.cmd_run(case.args('run'), case.paths, now=now, market=market, account=case.account)
        assert result['status'] == ('stale_data' if failure == 'stale' else 'incomplete_data')
    assert case.account.queries == 1 and L.load_state(case.paths)['peak_equity'] == 1100.


def test_breached_account_closes_before_any_market_work(case, monkeypatch):
    case.account.equity = 900.
    monkeypatch.setattr(L, 'refresh_data', Mock(side_effect=AssertionError('must not update')))
    assert L.cmd_run(case.args('run'), case.paths, account=case.account)['status'] == 'killed'


@pytest.mark.parametrize('slow_phase', ['market', 'scorer'])
def test_guard_during_slow_work_prevents_stale_decision(case, monkeypatch, slow_phase):
    market = fresh_market(monkeypatch)
    def interrupt():
        case.account.equity = 900.
        assert L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'] == 'killed'
    monkeypatch.setattr(L, 'refresh_data', lambda *_: interrupt() if slow_phase == 'market' else None)
    def scorer(*_):
        if slow_phase == 'scorer':
            interrupt()
        return {}
    decide = Mock(side_effect=AssertionError('stale prepared target must not be sent'))
    monkeypatch.setattr(L, 'decide', decide)
    result = L.cmd_run(case.args('run'), case.paths, now=pd.Timestamp('2026-11-13 04:10'),
                       market=market, account=case.account, scorer=scorer)
    assert result['status'] == 'killed'
    decide.assert_not_called()


def test_reset_during_preparation_invalidates_prepared_target(case, monkeypatch):
    market = fresh_market(monkeypatch)
    monkeypatch.setattr(L, 'refresh_data', lambda *_: None)
    def scorer(*_):
        case.account.equity = 900.
        L.cmd_risk(case.args('risk-check'), case.paths, case.account)
        L.cmd_reset(case.args('reset-kill-switch'), case.paths, case.account)
        return {}
    monkeypatch.setattr(L, 'decide', Mock(side_effect=AssertionError('stale generation')))
    result = L.cmd_run(case.args('run'), case.paths, now=pd.Timestamp('2026-11-13 04:10'),
                       market=market, account=case.account, scorer=scorer)
    assert result['status'] == 'account_changed'


def test_account_switch_discards_stale_connection_before_query(case, monkeypatch):
    market = fresh_market(monkeypatch)
    monkeypatch.setattr(L, 'refresh_data', lambda *_: None)
    def scorer(*_):
        update_state(case, control_epoch=1, testnet=True)
        case.account.strategy_equity = Mock(side_effect=AssertionError('old connection cannot query new account'))
        return {}
    result = L.cmd_run(case.args('run'), case.paths, now=pd.Timestamp('2026-11-13 04:10'),
                       market=market, account=case.account, scorer=scorer)
    assert result['status'] == 'account_changed'
    case.account.strategy_equity.assert_not_called()


@pytest.mark.parametrize('phase', ['first_models', 'pending_refit'])
def test_model_preparation_never_holds_account_lock(case, monkeypatch, phase):
    market = fresh_market(monkeypatch)
    panel = SimpleNamespace(timestamps=market.index, symbols=['R1USDT'])
    monkeypatch.setattr('xs_features.build_panel', lambda *_: panel)
    monkeypatch.setattr(L, 'refresh_data', lambda *_: None)
    monkeypatch.setattr(L, 'seq_inputs', lambda *a: (None, None))
    monkeypatch.setattr(L, 'predict_scores', lambda *a: {})
    refit = L.refit_for(market.index[0])
    monkeypatch.setattr(L, 'models_ready', lambda p, date, s: phase == 'pending_refit' and date < refit)
    guard_during_training = []
    def prepare(*a, **kw):
        case.account.equity = 1100.
        guard_during_training.append(L.cmd_risk(case.args('risk-check'), case.paths, case.account)['status'])
    preparation = Mock(side_effect=prepare)
    monkeypatch.setattr(L, 'ensure_models', preparation)  # Never fit a real model.
    monkeypatch.setattr(L, 'decide', lambda *a, **kw: {'status': 'ok'})
    result = L.cmd_run(case.args('run'), case.paths, now=pd.Timestamp('2026-11-13 04:10'),
                       market=market, account=case.account)
    assert result['status'] == 'ok'
    preparation.assert_called_once()
    assert guard_during_training == ['no_new_decision']
    assert L.load_state(case.paths)['peak_equity'] == 1100.


def test_run_checks_account_even_while_pipeline_lock_is_busy(case):
    case.account.equity = 900.
    with (case.paths.root / '.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = L.main(['run', '--out', str(case.paths.root)])
    assert result['status'] == 'killed' and case.account.closes == 1


def test_account_lock_prevents_duplicate_closes(case):
    case.account.equity = 900.
    with L.account_lock(case.paths):
        result = L.main(['risk-check', '--out', str(case.paths.root)])
    assert result['status'] == 'account_busy' and case.account.closes == 0
    assert L.main(['risk-check', '--out', str(case.paths.root)])['status'] == 'killed'
    assert L.main(['risk-check', '--out', str(case.paths.root)])['status'] == 'killed'
    assert case.account.closes == 1


def test_concurrent_scheduler_guards_while_first_run_loads_market(case, monkeypatch):
    market = fresh_market(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    def slow_refresh(*_):
        entered.set()
        assert release.wait(5), 'test must release simulated market download'
    monkeypatch.setattr(L, 'refresh_data', slow_refresh)
    monkeypatch.setattr(L, 'build_market', lambda *a, **kw: market)
    monkeypatch.setattr(L, 'model_scorer', lambda *a: lambda *a: {})
    monkeypatch.setattr(L, 'expected_decision_time', lambda *_: market.index[0])
    monkeypatch.setattr(L.risk, 'check_staleness', lambda *a: {'stale': False})
    decision = Mock(side_effect=AssertionError('no decisions after concurrent liquidation'))
    monkeypatch.setattr(L, 'decide', decision)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(L.main, ['run', '--out', str(case.paths.root)])
        try:
            assert entered.wait(5)
            case.account.equity = 900.
            second = L.main(['run', '--out', str(case.paths.root)])
            assert second['status'] == 'killed'
        finally:
            release.set()
        assert first.result(timeout=5)['status'] == 'killed'
    assert case.account.closes == 1
    decision.assert_not_called()
