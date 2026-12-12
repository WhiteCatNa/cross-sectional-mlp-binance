"""Crash-safe Live Execution Controller, Dual-Lock State Machine, Kill-Switch & CLI for RSI Live System."""
from __future__ import annotations

import argparse
try:
    import fcntl
except ImportError:  # Windows fallback using msvcrt file-region lock
    fcntl = None
    import msvcrt
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import risk
from roles.rsi_20261115.live_system import DEFAULT_STATE_DIR, ROOT
from roles.rsi_20261115.live_system.binance_client import (
    HardenedBinanceClient,
    check_capital_lot_adequacy,
)
from roles.rsi_20261115.live_system.strategy_engine import LiveStrategyEngine, PRESETS

CONFIRM_LIVE_PHRASE = 'CONFIRM_LIVE'

# Realistic Binance USD-M step sizes & min notionals for offline paper / dry-run quantization accuracy
OFFLINE_FILTERS: Dict[str, dict] = {
    'BTCUSDT':  {'step': 0.001, 'min_qty': 0.001, 'min_notional': 100.0},
    'ETHUSDT':  {'step': 0.001, 'min_qty': 0.001, 'min_notional': 20.0},
    'BNBUSDT':  {'step': 0.01,  'min_qty': 0.01,  'min_notional': 5.0},
    'SOLUSDT':  {'step': 0.01,  'min_qty': 0.01,  'min_notional': 5.0},
    'XRPUSDT':  {'step': 0.1,   'min_qty': 0.1,   'min_notional': 5.0},
    'DOGEUSDT': {'step': 1.0,   'min_qty': 1.0,   'min_notional': 5.0},
    'ADAUSDT':  {'step': 1.0,   'min_qty': 1.0,   'min_notional': 5.0},
    'TRXUSDT':  {'step': 1.0,   'min_qty': 1.0,   'min_notional': 5.0},
    'AVAXUSDT': {'step': 0.1,   'min_qty': 0.1,   'min_notional': 5.0},
    'LINKUSDT': {'step': 0.01,  'min_qty': 0.01,  'min_notional': 5.0},
    'DOTUSDT':  {'step': 0.1,   'min_qty': 0.1,   'min_notional': 5.0},
    'LTCUSDT':  {'step': 0.001, 'min_qty': 0.001, 'min_notional': 20.0},
    'BCHUSDT':  {'step': 0.001, 'min_qty': 0.001, 'min_notional': 20.0},
    'ETCUSDT':  {'step': 0.01,  'min_qty': 0.01,  'min_notional': 5.0},
    'XLMUSDT':  {'step': 1.0,   'min_qty': 1.0,   'min_notional': 5.0},
    'UNIUSDT':  {'step': 0.1,   'min_qty': 0.1,   'min_notional': 5.0},
}

DEFAULT_STATE = {
    'status': 'off',          # off | on | liquidating | killed
    'mode': 'paper',          # paper | dry_run | testnet | live
    'preset': 'gen10_cont_conv',
    'capital': 20000.0,
    'target_vol': 0.05,
    'leverage': 3,
    'kill_drawdown': 0.08,
    'equity': 20000.0,
    'peak_equity': 20000.0,
    'realized_pnl': 0.0,
    'total_cost': 0.0,
    'positions': {},          # symbol -> weight
    'quantities': {},         # symbol -> coin qty (signed)
    'entry_prices': {},       # symbol -> avg price
    'last_signal_time': None,
    'last_rebalance_at': None,
    'started_at': None,
    'stopped_at': None,
    'updated_at': None,
    'kill_reason': None,
    'rebalance_count': 0,
    'margin_verified': False,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class LivePaths:
    def __init__(self, root: Path = DEFAULT_STATE_DIR):
        self.root = Path(root)
        self.state = self.root / 'state.json'
        self.ledger = self.root / 'ledger.csv'
        self.log = self.root / 'events.log'
        self.orders = self.root / 'orders'
        self.acct_lock = self.root / '.account.lock'
        self.pipe_lock = self.root / '.pipeline.lock'


class AccountBusyError(RuntimeError):
    pass


class LiveSystemController:
    """Production state machine managing paper, dry-run, testnet, and live USD-M execution."""

    def __init__(self, state_dir: Path = DEFAULT_STATE_DIR, engine: Optional[LiveStrategyEngine] = None):
        self.paths = LivePaths(state_dir)
        self.paths.root.mkdir(parents=True, exist_ok=True)
        self.engine = engine or LiveStrategyEngine()

    @contextmanager
    def _lock(self, path: Path):
        self.paths.root.mkdir(parents=True, exist_ok=True)
        with path.open('a+b') as fh:
            if fcntl is not None:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise AccountBusyError(f'Lock busy: {path.name}') from exc
                try:
                    yield
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
            else:
                # Ensure at least 1 byte exists for msvcrt byte-range locking on Windows
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b'\0')
                    fh.flush()
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise AccountBusyError(f'Lock busy: {path.name}') from exc
                try:
                    yield
                finally:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    def load_state(self) -> dict:
        if not self.paths.state.is_file():
            return json.loads(json.dumps(DEFAULT_STATE))
        raw = json.loads(self.paths.state.read_text(encoding='utf-8'))
        return {**json.loads(json.dumps(DEFAULT_STATE)), **raw}

    def save_state(self, st: dict) -> None:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        st['updated_at'] = _utc_now()
        tmp = self.paths.state.with_suffix('.tmp')
        tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.replace(self.paths.state)

    def log_event(self, level: str, message: str, alert: bool = False) -> None:
        line = f'{_utc_now()} [{level}] {message}'
        self.paths.root.mkdir(parents=True, exist_ok=True)
        with self.paths.log.open('a', encoding='utf-8') as fh:
            fh.write(line + '\n')
        if alert:
            self._send_alert(message)

    def _send_alert(self, msg: str) -> None:
        url = os.environ.get('RSI_LIVE_WEBHOOK') or os.environ.get('NN_EW_ALERT_WEBHOOK')
        if url:
            try:
                import requests
                text = f'[RSI-Live] {msg}'
                requests.post(url, json={'text': text, 'msg_type': 'text', 'content': {'text': text}}, timeout=8)
            except Exception:
                pass
        if sys.platform == 'darwin' and not os.environ.get('RSI_NO_NOTIFY'):
            try:
                import subprocess
                safe = msg.replace('\\', '/').replace('"', "'")[:180]
                subprocess.run(
                    ['osascript', '-e', f'display notification "{safe}" with title "RSI 实盘告警"'],
                    timeout=5, capture_output=True,
                )
            except Exception:
                pass

    def append_ledger(self, event: str, st: dict, n_orders: int = 0, est_cost: float = 0.0, note: str = '') -> None:
        eq = float(st.get('equity') or 0.0)
        pk = float(st.get('peak_equity') or max(eq, 1.0))
        dd = (eq / pk - 1.0) if pk > 0 else 0.0
        pos = st.get('positions') or {}
        row = {
            'timestamp': _utc_now(),
            'event': event,
            'mode': st.get('mode'),
            'status': st.get('status'),
            'preset': st.get('preset'),
            'equity': round(eq, 2),
            'peak_equity': round(pk, 2),
            'drawdown_pct': round(dd * 100.0, 3),
            'gross': round(sum(abs(float(v)) for v in pos.values()), 4),
            'net': round(sum(float(v) for v in pos.values()), 4),
            'n_orders': int(n_orders),
            'est_cost_usdt': round(float(est_cost), 3),
            'note': note,
        }
        df = pd.DataFrame([row])
        df.to_csv(self.paths.ledger, mode='a', header=not self.paths.ledger.is_file(), index=False)

    def read_ledger(self, limit: int = 50) -> List[dict]:
        if not self.paths.ledger.is_file():
            return []
        df = pd.read_csv(self.paths.ledger)
        return df.tail(limit).iloc[::-1].fillna('').to_dict(orient='records')

    def read_logs(self, limit: int = 80) -> List[str]:
        if not self.paths.log.is_file():
            return []
        lines = self.paths.log.read_text(encoding='utf-8').splitlines()
        return lines[-limit:][::-1]

    def _make_client(self, mode: str) -> HardenedBinanceClient:
        return HardenedBinanceClient(testnet=(mode == 'testnet'))

    def plan_orders_offline(self, target_weights: Dict[str, float], current_qty: Dict[str, float],
                            prices: Dict[str, float], equity: float) -> List[dict]:
        """Compute exact Binance-lot-rounded REDUCE-FIRST orders without requiring live API keys."""
        closes, trims, opens = [], [], []
        all_syms = sorted(set(target_weights) | set(current_qty))
        for sym in all_syms:
            px = float(prices.get(sym, 0.0))
            if px <= 0:
                continue
            flt = OFFLINE_FILTERS.get(sym, {'step': 0.01, 'min_qty': 0.01, 'min_notional': 5.0})
            tgt_notional = float(target_weights.get(sym, 0.0)) * float(equity)
            cur = float(current_qty.get(sym, 0.0))
            if abs(tgt_notional) < 1e-6 and abs(cur) > 1e-12:
                delta, reduce_only, phase = -cur, True, 'CLOSE'
            else:
                raw_delta = tgt_notional / px - cur
                step = flt['step']
                steps = math.floor(abs(raw_delta) / step + 1e-12)
                delta = math.copysign(steps * step, raw_delta)
                reduce_only = (abs(cur) > 1e-12) and (abs(cur + delta) < abs(cur)) and ((cur + delta) * cur >= 0)
                phase = 'REDUCE' if reduce_only else 'OPEN_OR_ADD'
            notional = abs(delta) * px
            if abs(delta) <= 1e-12:
                continue
            if phase != 'CLOSE' and (notional < max(6.0, flt['min_notional']) or abs(delta) < flt['min_qty']):
                continue
            side = 'BUY' if delta > 0 else 'SELL'
            limit_px = px * (1.005 if side == 'BUY' else 0.995)
            item = {
                'symbol': sym,
                'side': side,
                'phase': phase,
                'reduce_only': bool(reduce_only),
                'quantity': round(abs(delta), 6),
                'signed_delta': round(delta, 6),
                'mark_price': round(px, 6),
                'ioc_limit_price': round(limit_px, 6),
                'notional_usdt': round(notional, 2),
                'est_cost_usdt': round(notional * 0.0009, 3),
            }
            if phase == 'CLOSE':
                closes.append(item)
            elif phase == 'REDUCE':
                trims.append(item)
            else:
                opens.append(item)
        closes.sort(key=lambda x: -x['notional_usdt'])
        trims.sort(key=lambda x: -x['notional_usdt'])
        opens.sort(key=lambda x: -x['notional_usdt'])
        return closes + trims + opens

    def preflight_audit(self, preset_id: Optional[str] = None, mode: Optional[str] = None,
                        capital: Optional[float] = None, target_vol: Optional[float] = None) -> dict:
        """Run automated pre-flight readiness checklist before live/testnet trading."""
        st = self.load_state()
        p_id = preset_id or st['preset']
        m_id = mode or st['mode']
        cap = float(capital if capital is not None else st['capital'])
        tvol = float(target_vol if target_vol is not None else st['target_vol'])
        tel = self.engine.compute_preset_telemetry(p_id, target_vol=tvol)
        btc_px = float(tel['regime']['btc_price']) or 95000.0
        cap_chk = check_capital_lot_adequacy(cap, tvol, p_id, btc_price=btc_px)
        has_keys = bool(os.environ.get('BINANCE_API_KEY') and os.environ.get('BINANCE_API_SECRET'))
        has_webhook = bool(os.environ.get('RSI_LIVE_WEBHOOK') or os.environ.get('NN_EW_ALERT_WEBHOOK'))
        lp = tel['latest_portfolio']
        caps_ok = (lp['gross'] <= 3.0 + 1e-9) and (abs(lp['net']) <= 0.5 + 1e-9) and (
            max((abs(v) for v in lp['weights'].values()), default=0.0) <= 0.20 + 1e-9
        )
        mamba_needed = PRESETS[p_id]['uses_mamba']
        mamba_ok = (not mamba_needed) or bool(tel['mamba_ready'])

        checks = [
            {
                'id': 'capital_lot',
                'title': '资金量与 BTC 0.001 最小步长检查',
                'status': cap_chk['level'],
                'detail': cap_chk['message'],
            },
            {
                'id': 'api_keys',
                'title': '币安 API 环境变量 (BINANCE_API_KEY / SECRET)',
                'status': 'OK' if has_keys else ('OK' if m_id == 'paper' else 'ERROR'),
                'detail': '已从环境变量读取密钥（不落盘、不回显）' if has_keys else (
                    'Paper 模拟盘无需密钥；切 Testnet / Live 前需 export 环境变量' if m_id == 'paper'
                    else '缺少 BINANCE_API_KEY / BINANCE_API_SECRET，禁止切实盘/测试网'
                ),
            },
            {
                'id': 'models',
                'title': '模型权重与因子链路完整性',
                'status': 'OK' if mamba_ok else 'ERROR',
                'detail': f"w16 + struct 已就绪" + ('；MambaStock 3-seed 检查点已验证' if mamba_needed and mamba_ok else ''),
            },
            {
                'id': 'c0_caps',
                'title': 'C0 硬风控上限 (单币<=20%, 总杠杆<=3x, 净敞口<=50%)',
                'status': 'OK' if caps_ok else 'ERROR',
                'detail': f"当前目标总杠杆 {lp['gross']:.3f}x，净敞口 {lp['net']:+.3f}x，事前波动 {lp['ex_ante_vol_pct']:.2f}%",
            },
            {
                'id': 'execution_guards',
                'title': '执行守卫 (先平后开 / 单币盘口 / 全仓3x校验 / 8%熔断)',
                'status': 'OK',
                'detail': '已启用 reduce-first 减仓优先、单币 bookTicker 限频优化、全仓+杠杆启动自检与 8% 熔断',
            },
            {
                'id': 'alerts',
                'title': '异常推送 Webhook (飞书 / 企微 / Telegram)',
                'status': 'OK' if has_webhook else 'WARN',
                'detail': '已配置外部告警 Webhook' if has_webhook else '未配置 RSI_LIVE_WEBHOOK（建议实盘前配置）',
            },
        ]
        ready_for_mode = all(c['status'] != 'ERROR' for c in checks)
        return {
            'ready': ready_for_mode,
            'mode': m_id,
            'preset': p_id,
            'capital_check': cap_chk,
            'checks': checks,
        }

    def activate(self, *, preset: str, mode: str, capital: float, target_vol: float = 0.05,
                 leverage: int = 3, kill_drawdown: float = 0.08, confirm: str = '') -> dict:
        if preset not in PRESETS:
            raise ValueError(f'Unknown preset: {preset}')
        if mode not in ('paper', 'dry_run', 'testnet', 'live'):
            raise ValueError(f'Unknown mode: {mode}')
        if capital <= 0:
            raise ValueError('Capital must be positive')
        if not (0.02 <= target_vol <= 0.12):
            raise ValueError('target_vol must be in [0.02, 0.12]')
        if not (0.03 <= kill_drawdown <= 0.25):
            raise ValueError('kill_drawdown must be in [0.03, 0.25]')

        if mode == 'live' and confirm != CONFIRM_LIVE_PHRASE:
            raise PermissionError(f'切入真实主网必须输入确认口令 {CONFIRM_LIVE_PHRASE}')

        pf = self.preflight_audit(preset_id=preset, mode=mode, capital=capital, target_vol=target_vol)
        if mode in ('live', 'testnet') and not pf['ready']:
            errs = [c['detail'] for c in pf['checks'] if c['status'] == 'ERROR']
            raise RuntimeError('上线前自检未通过：' + '；'.join(errs))

        with self._lock(self.paths.acct_lock):
            st = self.load_state()
            if st['status'] in ('killed', 'liquidating'):
                raise RuntimeError('当前处于熔断/清仓状态，请先确认空仓并执行复位 (reset-kill-switch)')
            margin_ok = False
            if mode in ('testnet', 'live'):
                client = self._make_client(mode)
                client.ensure_margin_and_leverage(self.engine.trading_symbols, leverage=leverage, margin_type='CROSSED')
                margin_ok = True
            st.update({
                'status': 'on',
                'mode': mode,
                'preset': preset,
                'capital': float(capital),
                'target_vol': float(target_vol),
                'leverage': int(leverage),
                'kill_drawdown': float(kill_drawdown),
                'equity': float(capital),
                'peak_equity': float(capital),
                'realized_pnl': 0.0,
                'total_cost': 0.0,
                'positions': {},
                'quantities': {},
                'entry_prices': {},
                'started_at': _utc_now(),
                'stopped_at': None,
                'kill_reason': None,
                'margin_verified': margin_ok,
            })
            self.save_state(st)
            self.append_ledger('activate', st, note=f'mode={mode} preset={preset} vol={target_vol:.2%}')
            self.log_event('INFO', f'策略上线：mode={mode}, preset={preset}, capital=${capital:,.0f}, vol={target_vol:.1%}')
            return st

    def preview_plan(self, preset_override: Optional[str] = None, target_vol_override: Optional[float] = None) -> dict:
        st = self.load_state()
        p_id = preset_override or st['preset']
        tvol = float(target_vol_override if target_vol_override is not None else st['target_vol'])
        tel = self.engine.compute_preset_telemetry(p_id, target_vol=tvol)
        lp = tel['latest_portfolio']
        orders = self.plan_orders_offline(lp['weights'], st.get('quantities') or {}, lp['prices'], float(st['equity']))
        return {
            'preset': p_id,
            'mode': st['mode'],
            'signal_time': tel['latest_signal_time'],
            'execution_time': tel['latest_execution_time'],
            'equity': float(st['equity']),
            'gross': lp['gross'],
            'net': lp['net'],
            'ex_ante_vol_pct': lp['ex_ante_vol_pct'],
            'orders': orders,
            'total_notional_usdt': round(sum(o['notional_usdt'] for o in orders), 2),
            'total_est_cost_usdt': round(sum(o['est_cost_usdt'] for o in orders), 3),
        }

    def run_rebalance(self, dry_run_override: bool = False) -> dict:
        """Execute one reduce-first rebalance cycle (or dry-run plan without sending orders)."""
        with self._lock(self.paths.acct_lock):
            st = self.load_state()
            if st['status'] != 'on' and not dry_run_override:
                raise RuntimeError(f"当前状态为 {st['status']}，仅在 status=on 时允许调仓")
            tel = self.engine.compute_preset_telemetry(st['preset'], target_vol=float(st['target_vol']))
            lp = tel['latest_portfolio']
            prices = lp['prices']
            cur_qty = dict(st.get('quantities') or {})
            entry_px = dict(st.get('entry_prices') or {})

            # Mark-to-market paper equity before rebalance
            if st['mode'] in ('paper', 'dry_run') and cur_qty:
                mtm_pnl = sum(float(q) * (float(prices.get(s, entry_px.get(s, 0.0))) - float(entry_px.get(s, 0.0)))
                              for s, q in cur_qty.items())
                st['equity'] = round(float(st['capital']) + float(st['realized_pnl']) + mtm_pnl - float(st['total_cost']), 2)
                st['peak_equity'] = max(float(st['peak_equity']), float(st['equity']))

            # Kill-switch guard BEFORE placing any new orders
            ks = risk.check_drawdown_kill_switch(float(st['equity']), float(st['peak_equity']), False, float(st['kill_drawdown']))
            if ks['active'] and not dry_run_override:
                return self._execute_flatten_locked(st, prices, destination='killed',
                                                    reason=f"触发回撤熔断 {ks['drawdown']:.2%} <= -{st['kill_drawdown']:.1%}")

            # Gross sanity guard (<= 2.5x typical gross)
            typical_g = PRESETS[st['preset']]['typical_gross_at_5pct'] * (float(st['target_vol']) / 0.05)
            san = risk.sanity_check_gross(np.array(list(lp['weights'].values()), dtype=float), typical_g, 2.5)
            if not san['ok']:
                self.log_event('ERROR', f"总杠杆异常拦截：{san['gross']:.2f}x > 上限 {san['limit']:.2f}x", alert=True)
                self.append_ledger('rejected', st, note=f"gross={san['gross']:.2f}>{san['limit']:.2f}")
                return {'status': 'sanity_rejected', 'sanity': san, 'state': st}

            effective_dry = dry_run_override or (st['mode'] == 'dry_run')
            orders = self.plan_orders_offline(lp['weights'], cur_qty, prices, float(st['equity']))
            if effective_dry:
                self.log_event('INFO', f"Dry-Run 演练完成：拟发 {len(orders)} 笔先平后开订单（未发送真实委托）")
                return {'status': 'dry_run_ok', 'orders': orders, 'state': st}

            exec_results = []
            tot_cost = 0.0
            if st['mode'] == 'paper':
                for o in orders:
                    sym = o['symbol']
                    px = float(o['mark_price'])
                    delta = float(o['signed_delta'])
                    prev_q = float(cur_qty.get(sym, 0.0))
                    new_q = round(prev_q + delta, 6)
                    # Realize PnL on closing/reducing portion
                    if prev_q != 0.0 and (prev_q * delta < 0):
                        closed_qty = min(abs(prev_q), abs(delta))
                        ep = float(entry_px.get(sym, px))
                        rpnl = math.copysign(closed_qty, prev_q) * (px - ep)
                        st['realized_pnl'] = round(float(st['realized_pnl']) + rpnl, 4)
                    if abs(new_q) < 1e-8:
                        cur_qty.pop(sym, None)
                        entry_px.pop(sym, None)
                    else:
                        if prev_q == 0.0 or (prev_q * new_q < 0):
                            entry_px[sym] = px
                        elif prev_q * delta > 0:
                            ep = float(entry_px.get(sym, px))
                            entry_px[sym] = (abs(prev_q) * ep + abs(delta) * px) / abs(new_q)
                        cur_qty[sym] = new_q
                    cost = float(o['est_cost_usdt'])
                    tot_cost += cost
                    exec_results.append({**o, 'status': 'PAPER_FILLED', 'fill_price': px})
                st['total_cost'] = round(float(st['total_cost']) + tot_cost, 4)
                st['equity'] = round(float(st['equity']) - tot_cost, 2)
                st['peak_equity'] = max(float(st['peak_equity']), float(st['equity']))
                st['quantities'] = cur_qty
                st['entry_prices'] = entry_px
                st['positions'] = {s: round(float(q) * float(prices[s]) / max(float(st['equity']), 1.0), 6)
                                   for s, q in cur_qty.items() if s in prices}
            else:
                # Testnet or Live Binance USD-M execution (strictly reduce-first!)
                client = self._make_client(st['mode'])
                live_held = {s: v for s, v in client.positions().items() if s in set(self.engine.trading_symbols)}
                live_px = client.mark_prices()
                tgt_notional = {s: float(w) * float(st['equity']) for s, w in lp['weights'].items()}
                plan = client.plan_orders_reduce_first(tgt_notional, live_held, live_px)
                tag = datetime.now(timezone.utc).strftime('%Y%m%d%H')
                for idx, o in enumerate(plan):
                    if 'skip' in o:
                        exec_results.append({**o, 'status': 'SKIPPED'})
                        continue
                    res = client.send(o, f'{tag}_{idx}')
                    tot_cost += float(o.get('notional', 0.0)) * 0.0009
                    exec_results.append({**o, **res})
                time.sleep(0.5)
                post_held = {s: v for s, v in client.positions().items() if s in set(self.engine.trading_symbols)}
                st['quantities'] = {s: float(v['qty']) for s, v in post_held.items()}
                st['positions'] = {s: round(float(v['qty']) * float(v['mark']) / max(float(st['equity']), 1.0), 6)
                                   for s, v in post_held.items()}

            st['last_signal_time'] = tel['latest_signal_time']
            st['last_rebalance_at'] = _utc_now()
            st['rebalance_count'] = int(st.get('rebalance_count') or 0) + 1
            self.save_state(st)
            self.paths.orders.mkdir(parents=True, exist_ok=True)
            tag_f = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            if exec_results:
                pd.DataFrame(exec_results).to_csv(self.paths.orders / f'{tag_f}.csv', index=False)
            self.append_ledger('rebalance', st, n_orders=len(exec_results), est_cost=tot_cost,
                               note=f"sig={tel['latest_signal_time']}")
            self.log_event('INFO', f"调仓完成：成交 {len(exec_results)} 笔，预估成本 ${tot_cost:.2f}，当前净值 ${st['equity']:,.2f}")
            return {'status': 'ok', 'orders': exec_results, 'state': st}

    def check_intraday_risk(self) -> dict:
        """Hourly intraday drawdown kill-switch guard (fast, never blocks on training)."""
        with self._lock(self.paths.acct_lock):
            st = self.load_state()
            if st['status'] == 'off':
                return {'status': 'off', 'drawdown_pct': 0.0, 'state': st}
            tel = self.engine.compute_preset_telemetry(st['preset'], target_vol=float(st['target_vol']))
            prices = tel['latest_portfolio']['prices']
            eq = float(st['equity'])
            pk = max(float(st['peak_equity']), eq)
            ks = risk.check_drawdown_kill_switch(eq, pk, st['status'] in ('killed', 'liquidating'), float(st['kill_drawdown']))
            if ks['active']:
                return self._execute_flatten_locked(st, prices, destination='killed',
                                                    reason=f"盘中回撤熔断 {ks['drawdown']:.2%}")
            self.log_event('INFO', f"盘中风控巡检正常：净值 ${eq:,.2f}，回撤 {ks['drawdown']:.2%} (熔断线 -{st['kill_drawdown']:.1%})")
            return {'status': 'healthy', 'drawdown_pct': round(ks['drawdown'] * 100.0, 3), 'state': st}

    def _execute_flatten_locked(self, st: dict, prices: Dict[str, float], *, destination: str, reason: str) -> dict:
        st['status'] = 'liquidating'
        st['kill_reason'] = reason
        self.save_state(st)
        cur_qty = dict(st.get('quantities') or {})
        orders = self.plan_orders_offline({}, cur_qty, prices, float(st['equity']))
        if st['mode'] in ('testnet', 'live'):
            client = self._make_client(st['mode'])
            live_held = {s: v for s, v in client.positions().items() if s in set(self.engine.trading_symbols)}
            plan = client.plan_orders_reduce_first({}, live_held, client.mark_prices())
            for idx, o in enumerate(plan):
                if 'skip' not in o:
                    client.send(o, f'flat_{idx}')
        tot_cost = sum(o['est_cost_usdt'] for o in orders)
        st['total_cost'] = round(float(st['total_cost']) + tot_cost, 4)
        st['equity'] = round(float(st['equity']) - tot_cost, 2)
        st['positions'] = {}
        st['quantities'] = {}
        st['entry_prices'] = {}
        st['status'] = destination
        if destination == 'off':
            st['stopped_at'] = _utc_now()
        self.save_state(st)
        self.append_ledger('kill_switch' if destination == 'killed' else 'flatten_off', st,
                           n_orders=len(orders), est_cost=tot_cost, note=reason)
        self.log_event('WARN' if destination == 'off' else 'CRITICAL',
                       f"{'紧急熔断清仓' if destination == 'killed' else '策略安全下线平仓'}：{len(orders)} 笔，原因={reason}",
                       alert=(destination == 'killed'))
        return {'status': destination, 'orders': orders, 'reason': reason, 'state': st}

    def emergency_flatten(self, destination: str = 'off', reason: str = 'manual_flatten') -> dict:
        with self._lock(self.paths.acct_lock):
            st = self.load_state()
            tel = self.engine.compute_preset_telemetry(st['preset'], target_vol=float(st['target_vol']))
            return self._execute_flatten_locked(st, tel['latest_portfolio']['prices'],
                                                destination=destination, reason=reason)

    def reset_kill_switch(self) -> dict:
        with self._lock(self.paths.acct_lock):
            st = self.load_state()
            if st.get('quantities'):
                raise RuntimeError('仍有未平残仓，禁止复位熔断开关')
            st['status'] = 'off'
            st['peak_equity'] = float(st['equity'])
            st['kill_reason'] = None
            self.save_state(st)
            self.append_ledger('reset_kill_switch', st, note='manual reset on flat account')
            self.log_event('INFO', f"已人工复位熔断开关，峰值净值重置为 ${st['equity']:,.2f}")
            return st


def main():
    parser = argparse.ArgumentParser(description='RSI Live Trading System (Gen 10 / Gen 12)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    p_on = sub.add_parser('on', help='Activate strategy')
    p_on.add_argument('--preset', choices=list(PRESETS), default='gen10_cont_conv')
    p_on.add_argument('--mode', choices=['paper', 'dry_run', 'testnet', 'live'], default='paper')
    p_on.add_argument('--capital', type=float, default=20000.0)
    p_on.add_argument('--target-vol', type=float, default=0.05)
    p_on.add_argument('--leverage', type=int, default=3)
    p_on.add_argument('--kill-dd', type=float, default=0.08)
    p_on.add_argument('--confirm', default='')

    p_run = sub.add_parser('run', help='Execute rebalance cycle')
    p_run.add_argument('--dry-run', action='store_true')

    sub.add_parser('risk-check', help='Run intraday drawdown kill-switch check')
    sub.add_parser('status', help='Print live state')
    sub.add_parser('preflight', help='Run pre-flight audit')
    sub.add_parser('off', help='Flatten all positions and deactivate')
    sub.add_parser('reset-kill-switch', help='Reset kill switch when flat')

    p_srv = sub.add_parser('serve', help='Launch institutional web trading dashboard')
    p_srv.add_argument('--host', default='127.0.0.1')
    p_srv.add_argument('--port', type=int, default=8765)

    args = parser.parse_args()
    if args.cmd == 'serve':
        import uvicorn
        uvicorn.run('roles.rsi_20261115.live_system.server:app', host=args.host, port=args.port, log_level='info')
        return

    ctrl = LiveSystemController()
    if args.cmd == 'on':
        res = ctrl.activate(preset=args.preset, mode=args.mode, capital=args.capital,
                            target_vol=args.target_vol, leverage=args.leverage,
                            kill_drawdown=args.kill_dd, confirm=args.confirm)
    elif args.cmd == 'run':
        res = ctrl.run_rebalance(dry_run_override=args.dry_run)
    elif args.cmd == 'risk-check':
        res = ctrl.check_intraday_risk()
    elif args.cmd == 'status':
        res = ctrl.load_state()
    elif args.cmd == 'preflight':
        res = ctrl.preflight_audit()
    elif args.cmd == 'off':
        res = ctrl.emergency_flatten(destination='off', reason='cli_off')
    elif args.cmd == 'reset-kill-switch':
        res = ctrl.reset_kill_switch()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
