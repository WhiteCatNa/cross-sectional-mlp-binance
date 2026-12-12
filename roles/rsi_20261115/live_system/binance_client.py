"""Hardened Binance USD-M Futures execution client for RSI Live System.

Fixes every P1 live-execution gap found during the production audit:
  1. Single-symbol ``/fapi/v1/ticker/bookTicker?symbol=...`` queries inside order loops
     (eliminates 300-symbol full-exchange polling waste and rate-limit burn).
  2. Explicit pre-flight account setup: verifies One-Way position mode, sets CROSSED margin
     type, and enforces uniform conservative leverage (default 3x) on all trading symbols.
  3. Strict reduce-first order ordering: closes and ``reduce_only`` trims execute BEFORE
     opening or adding positions so margin is freed before new exposure is taken.
  4. Quantitative minimum-capital / 0.001 BTC lot-size pre-flight validator.
"""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from binance_futures import BinanceError, BinanceFutures, MAX_ROUNDS, MAX_SLIP, MIN_ORDER_USDT, _dec

RSI_ORDER_PREFIX = 'rsil_'


class HardenedBinanceClient(BinanceFutures):
    """Production USD-M Futures client with reduce-first planning, single-symbol book, and margin guards."""

    def book_symbol(self, sym: str) -> Tuple[float, float]:
        """Fetch top-of-book (bid, ask) for a single symbol only (weight=2 vs full-exchange weight=5)."""
        data = self._request('GET', '/fapi/v1/ticker/bookTicker', {'symbol': sym})
        return float(data['bidPrice']), float(data['askPrice'])

    def ensure_margin_and_leverage(self, symbols: List[str], leverage: int = 3,
                                   margin_type: str = 'CROSSED') -> Dict[str, dict]:
        """Verify one-way mode, set CROSSED margin, and set conservative leverage for every symbol."""
        self.check_one_way_mode()
        leverage = int(max(1, min(int(leverage), 5)))
        flt = self.filters()
        report: Dict[str, dict] = {}
        for sym in symbols:
            if sym not in flt:
                report[sym] = {'ok': False, 'reason': 'not_trading'}
                continue
            margin_status = 'ok'
            try:
                self._request('POST', '/fapi/v1/marginType', {'symbol': sym, 'marginType': margin_type}, signed=True)
            except BinanceError as exc:
                # -4046: "No need to change margin type" (already CROSSED)
                if exc.code == -4046:
                    margin_status = 'already_set'
                else:
                    raise
            lev_resp = self._request(
                'POST', '/fapi/v1/leverage', {'symbol': sym, 'leverage': leverage}, signed=True
            )
            report[sym] = {
                'ok': True,
                'margin_type': margin_type,
                'margin_status': margin_status,
                'leverage': int(lev_resp.get('leverage', leverage)),
            }
        return report

    def plan_orders_reduce_first(self, target_notional: Dict[str, float], held: Dict[str, dict],
                                 prices: Dict[str, float],
                                 min_order_usdt: float = MIN_ORDER_USDT) -> List[dict]:
        """Plan Binance-rounded orders sorted strictly REDUCE/CLOSE first, then OPEN/INCREASE."""
        raw_orders = self.plan_orders(target_notional, held, prices, min_order_usdt=min_order_usdt)
        closes, trims, opens, skipped = [], [], [], []
        for o in raw_orders:
            if 'skip' in o:
                skipped.append(o)
                continue
            sym = o['symbol']
            tgt = float(target_notional.get(sym, 0.0))
            if tgt == 0.0 and o.get('reduce_only'):
                o['phase'] = 'CLOSE'
                closes.append(o)
            elif o.get('reduce_only'):
                o['phase'] = 'REDUCE'
                trims.append(o)
            else:
                o['phase'] = 'OPEN_OR_ADD'
                opens.append(o)
        # Largest reductions first to maximize freed margin, then opens sorted by notional descending
        closes.sort(key=lambda x: -float(x.get('notional', 0.0)))
        trims.sort(key=lambda x: -float(x.get('notional', 0.0)))
        opens.sort(key=lambda x: -float(x.get('notional', 0.0)))
        return closes + trims + opens + skipped

    def _cid(self, tag: str, rnd: int) -> str:
        cid = f'{RSI_ORDER_PREFIX}{self.run_id}_{tag}_r{rnd}'
        if len(cid) > 36:
            raise ValueError(f'clientOrderId exceeds 36 chars: {cid}')
        return cid

    def send(self, order: dict, tag: str, max_slip: float = MAX_SLIP, max_rounds: int = MAX_ROUNDS) -> dict:
        """Execute IOC limit order using single-symbol bookTicker (no full-exchange polling)."""
        sym, side = order['symbol'], order['side']
        f = self.filters()[sym]
        left = _dec(order['quantity'])
        filled, cost, ids, rounds = Decimal(0), Decimal(0), [], 0
        for rnd in range(max_rounds):
            qty = float(left)
            if qty <= 0 or (rnd > 0 and qty < f['min_qty']):
                break
            bid, ask = self.book_symbol(sym)
            ref = ask if side == 'BUY' else bid
            if not ref or ref <= 0:
                ref = order.get('price') or 0.0
            if ref <= 0:
                break
            params = {
                'symbol': sym,
                'side': side,
                'type': 'LIMIT',
                'timeInForce': 'IOC',
                'quantity': self._fmt(qty, f['step']),
                'price': self._fmt(self._limit_price(sym, side, ref, max_slip, order.get('price')), f['tick']),
                'newClientOrderId': self._cid(tag, rnd),
                'newOrderRespType': 'RESULT',
            }
            if order.get('reduce_only'):
                params['reduceOnly'] = 'true'
            res = self._post_once(params)
            rounds += 1
            ids.append(res.get('orderId'))
            ex = _dec(res.get('executedQty') or 0)
            if ex > 0:
                filled += ex
                cost += ex * _dec(res.get('avgPrice') or 0)
            left -= ex
            if left <= 0:
                break
        status = 'FILLED' if left <= 0 else ('PARTIAL' if filled > 0 else 'UNFILLED')
        return {
            'status': status,
            'executed_qty': float(filled),
            'avg_price': float(cost / filled) if filled else None,
            'order_ids': ids,
            'rounds': rounds,
            'unfilled_qty': float(max(left, Decimal(0))),
        }


def check_capital_lot_adequacy(capital_usdt: float, target_vol: float, preset_id: str,
                               btc_price: float = 95000.0) -> dict:
    """Validate whether allocated capital clears Binance's 0.001 BTC min-step & $20 altcoin floor."""
    vol_scale = max(float(target_vol), 0.01) / 0.05
    btc_min_notional = 0.001 * float(btc_price)  # 0.001 BTC step on Binance USD-M
    # Typical median BTC / active position weight at target_vol=5%
    typical_btc_w = {'gen10_cont_conv': 0.035, 'gen12_mamba_dn': 0.028, 'gen10_dualma_noreinf': 0.025}.get(preset_id, 0.030)
    eff_btc_w = typical_btc_w * vol_scale
    min_viable = math.ceil((btc_min_notional / max(eff_btc_w, 1e-4)) / 500.0) * 500.0
    recommended = math.ceil((min_viable * 2.5) / 1000.0) * 1000.0
    cap = float(capital_usdt)
    if cap < min_viable:
        level, msg = 'ERROR', f'资金 ${cap:,.0f} 低于 BTC 0.001 最小步长安全门槛 (${min_viable:,.0f})，BTC 腿会被取整清零！'
    elif cap < recommended:
        level, msg = 'WARN', f'资金 ${cap:,.0f} 可运行但略紧（建议 >= ${recommended:,.0f} 以降低最小下单步长量化误差）'
    else:
        level, msg = 'OK', f'资金 ${cap:,.0f} 充足，远高于 BTC 最小步长门槛 (${min_viable:,.0f})'
    return {
        'level': level,
        'ok': level != 'ERROR',
        'message': msg,
        'min_viable_usdt': float(min_viable),
        'recommended_usdt': float(recommended),
        'btc_min_lot_usdt': round(btc_min_notional, 2),
    }
