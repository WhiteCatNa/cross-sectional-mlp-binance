"""Unit and FastAPI integration tests for the RSI Production Live Trading System."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from binance_futures import BinanceError
from roles.rsi_20261115.live_system.binance_client import (
    HardenedBinanceClient,
    check_capital_lot_adequacy,
)
from roles.rsi_20261115.live_system.live_runner import CONFIRM_LIVE_PHRASE, LiveSystemController
from roles.rsi_20261115.live_system.server import create_app
from roles.rsi_20261115.live_system.strategy_engine import LiveStrategyEngine


@pytest.fixture(scope='module')
def shared_engine():
    return LiveStrategyEngine()


def test_capital_lot_adequacy_blocks_1000_usdt():
    bad = check_capital_lot_adequacy(1000.0, target_vol=0.05, preset_id='gen10_cont_conv', btc_price=95000.0)
    assert bad['level'] == 'ERROR' and not bad['ok']
    good = check_capital_lot_adequacy(25000.0, target_vol=0.05, preset_id='gen10_cont_conv', btc_price=95000.0)
    assert good['level'] == 'OK' and good['ok']


def test_hardened_binance_client_reduce_first_and_margin_setup():
    cli = HardenedBinanceClient(key='k', secret='s', testnet=True, sleep=lambda _: None)
    cli._filters = {
        'BTCUSDT': {'step': 0.001, 'min_qty': 0.001, 'tick': 0.1, 'min_notional': 100.0, 'up': 1.1, 'down': 0.9},
        'ETHUSDT': {'step': 0.001, 'min_qty': 0.001, 'tick': 0.01, 'min_notional': 20.0, 'up': 1.1, 'down': 0.9},
        'SOLUSDT': {'step': 0.01, 'min_qty': 0.01, 'tick': 0.01, 'min_notional': 5.0, 'up': 1.1, 'down': 0.9},
    }
    held = {
        'SOLUSDT': {'qty': 10.0, 'mark': 200.0, 'upnl': 0.0},   # Close completely ($2,000)
        'ETHUSDT': {'qty': 2.0, 'mark': 3000.0, 'upnl': 0.0},   # Reduce from $6,000 -> $3,000
    }
    target = {'BTCUSDT': 4000.0, 'ETHUSDT': 3000.0}
    prices = {'BTCUSDT': 100000.0, 'ETHUSDT': 3000.0, 'SOLUSDT': 200.0}

    orders = cli.plan_orders_reduce_first(target, held, prices)
    phases = [o['phase'] for o in orders]
    assert phases == ['CLOSE', 'REDUCE', 'OPEN_OR_ADD']
    assert orders[0]['symbol'] == 'SOLUSDT' and orders[0]['reduce_only'] is True
    assert orders[1]['symbol'] == 'ETHUSDT' and orders[1]['reduce_only'] is True
    assert orders[2]['symbol'] == 'BTCUSDT' and orders[2]['reduce_only'] is False

    # Verify ensure_margin_and_leverage gracefully ignores -4046 (already CROSSED)
    calls = []
    def fake_req(method, path, params=None, signed=False, retry=True):
        calls.append((method, path, params))
        if path == '/fapi/v1/positionSide/dual':
            return {'dualSidePosition': False}
        if path == '/fapi/v1/marginType':
            raise BinanceError('already crossed', code=-4046, http=400)
        if path == '/fapi/v1/leverage':
            return {'leverage': params['leverage']}
        if path == '/fapi/v1/ticker/bookTicker':
            assert 'symbol' in params
            return {'bidPrice': '99999.0', 'askPrice': '100001.0'}
        raise AssertionError(f'Unexpected call: {path}')

    cli._request = fake_req
    rep = cli.ensure_margin_and_leverage(['BTCUSDT', 'ETHUSDT'], leverage=3)
    assert rep['BTCUSDT']['ok'] and rep['BTCUSDT']['margin_status'] == 'already_set' and rep['BTCUSDT']['leverage'] == 3
    bid, ask = cli.book_symbol('BTCUSDT')
    assert bid == 99999.0 and ask == 100001.0


def test_strategy_engine_all_presets_c0_caps(shared_engine):
    for pid in ('gen10_cont_conv', 'gen12_mamba_dn', 'gen10_dualma_noreinf'):
        tel = shared_engine.compute_preset_telemetry(pid, target_vol=0.05)
        lp = tel['latest_portfolio']
        assert lp['gross'] <= 3.0 + 1e-9
        assert abs(lp['net']) <= 0.5 + 1e-9
        assert max((abs(w) for w in lp['weights'].values()), default=0.0) <= 0.20 + 1e-9
        assert len(tel['series']['dates']) > 500
        assert tel['metrics']['sharpe'] > 1.5


def test_live_controller_paper_lifecycle_and_safety_gates(tmp_path, shared_engine):
    ctrl = LiveSystemController(state_dir=tmp_path, engine=shared_engine)

    # 1. Mainnet Live must reject without explicit CONFIRM_LIVE phrase
    with pytest.raises(PermissionError):
        ctrl.activate(preset='gen10_cont_conv', mode='live', capital=20000.0, confirm='wrong')

    # 2. Paper activate -> dry-run -> rebalance -> risk-check -> kill-switch -> reset
    st = ctrl.activate(preset='gen10_cont_conv', mode='paper', capital=20000.0, target_vol=0.05)
    assert st['status'] == 'on' and st['equity'] == 20000.0

    dr = ctrl.run_rebalance(dry_run_override=True)
    assert dr['status'] == 'dry_run_ok' and len(dr['orders']) > 0
    assert ctrl.load_state()['rebalance_count'] == 0  # dry-run never mutates state

    rb = ctrl.run_rebalance(dry_run_override=False)
    assert rb['status'] == 'ok' and len(rb['orders']) > 0
    st2 = ctrl.load_state()
    assert st2['rebalance_count'] == 1 and len(st2['positions']) > 0

    rk = ctrl.check_intraday_risk()
    assert rk['status'] == 'healthy'

    # Simulate 10% drawdown breach -> automatic kill-switch flatten
    st2['equity'] = 17800.0
    ctrl.save_state(st2)
    rk_kill = ctrl.check_intraday_risk()
    assert rk_kill['status'] == 'killed'
    assert ctrl.load_state()['positions'] == {}

    # Manual reset succeeds once flat
    st_rst = ctrl.reset_kill_switch()
    assert st_rst['status'] == 'off' and st_rst['peak_equity'] == st_rst['equity']


def test_fastapi_server_endpoints(tmp_path, shared_engine):
    ctrl = LiveSystemController(state_dir=tmp_path, engine=shared_engine)
    app = create_app(state_dir=tmp_path, controller=ctrl)
    client = TestClient(app)

    r_html = client.get('/')
    assert r_html.status_code == 200 and 'RSI Quant Terminal' in r_html.text

    r_ov = client.get('/api/overview?preset=gen10_cont_conv')
    assert r_ov.status_code == 200
    body = r_ov.json()
    assert body['active_view_preset'] == 'gen10_cont_conv'
    assert len(body['presets']) == 3 and len(body['preflight']['checks']) == 6

    r_act = client.post('/api/control/activate', json={
        'preset': 'gen12_mamba_dn', 'mode': 'paper', 'capital': 25000.0, 'target_vol': 0.05,
    })
    assert r_act.status_code == 200 and r_act.json()['state']['status'] == 'on'

    r_run = client.post('/api/control/run', json={'dry_run': False})
    assert r_run.status_code == 200 and r_run.json()['status'] == 'ok'

    r_flat = client.post('/api/control/flatten', json={'destination': 'off', 'reason': 'test'})
    assert r_flat.status_code == 200 and r_flat.json()['status'] == 'off'
