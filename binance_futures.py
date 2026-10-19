"""币安 U 本位永续的最小下单客户端（只给成品 nn_ew_live.py 的实盘模式用）

只用到 5 个接口：exchangeInfo（下单精度）、positionSide/dual（必须是单向持仓）、account（保证金余额）、
positionRisk（当前持仓与标记价格）、order（市价单）。签名按币安文档：查询串 + timestamp + recvWindow 做 HMAC-SHA256。
密钥从环境变量 BINANCE_API_KEY / BINANCE_API_SECRET 读，不写进任何文件。
BINANCE_FAPI_BASE 可改接口地址（例如币安的合约测试网）；--testnet 等价于用 TESTNET_BASE。

这里不做任何策略判断：给它"每个币的目标名义价值"，它算出与当前持仓的差额、按交易所精度取整后下市价单。
"""
import hashlib
import hmac
import math
import os
import time
from decimal import Decimal, ROUND_DOWN
from typing import Dict, List, Optional
from urllib.parse import urlencode

LIVE_BASE = "https://fapi.binance.com"
TESTNET_BASE = "https://testnet.binancefuture.com"
ORDER_PREFIX = "nnew_"           # 本策略下的单的 clientOrderId 前缀，方便在交易所后台筛选
MIN_ORDER_USDT = 6.0             # 低于这个名义价值的调仓不下（币安多数合约最小名义价值 5 USDT）


class BinanceError(RuntimeError):
    pass


class BinanceFutures:
    def __init__(self, key: Optional[str] = None, secret: Optional[str] = None, base: Optional[str] = None,
                 testnet: bool = False, session=None, recv_window: int = 5000):
        self.key = key or os.environ.get("BINANCE_API_KEY")
        self.secret = secret or os.environ.get("BINANCE_API_SECRET")
        if not self.key or not self.secret:
            raise BinanceError("实盘需要环境变量 BINANCE_API_KEY 和 BINANCE_API_SECRET")
        self.base = base or os.environ.get("BINANCE_FAPI_BASE") or (TESTNET_BASE if testnet else LIVE_BASE)
        if session is None:
            import requests
            session = requests.Session()
        self.s = session
        self.recv_window = recv_window
        self._filters = None

    # ------------------------------------------------------------ HTTP
    def _request(self, method: str, path: str, params: Optional[dict] = None, signed: bool = False):
        params = dict(params or {})
        headers = {"X-MBX-APIKEY": self.key}
        if signed:
            params.update(timestamp=int(time.time() * 1000), recvWindow=self.recv_window)
            q = urlencode(params)
            params["signature"] = hmac.new(self.secret.encode(), q.encode(), hashlib.sha256).hexdigest()
        r = self.s.request(method, self.base + path, params=params, headers=headers, timeout=15)
        if r.status_code != 200:
            raise BinanceError(f"{method} {path} 失败：HTTP {r.status_code} {r.text[:300]}")
        return r.json()

    # ------------------------------------------------------------ 查询
    def filters(self) -> Dict[str, dict]:
        """{币: {'step': 数量步长, 'min_qty': 最小数量, 'min_notional': 最小名义价值}}（只含正在交易的 U 本位永续）"""
        if self._filters is None:
            info = self._request("GET", "/fapi/v1/exchangeInfo")
            out = {}
            for s in info["symbols"]:
                if s.get("status") != "TRADING" or s.get("contractType") != "PERPETUAL":
                    continue
                f = {x["filterType"]: x for x in s["filters"]}
                lot = f.get("MARKET_LOT_SIZE") or f["LOT_SIZE"]
                out[s["symbol"]] = {"step": float(lot["stepSize"]), "min_qty": float(lot["minQty"]),
                                    "min_notional": float(f.get("MIN_NOTIONAL", {}).get("notional", 5.0))}
            self._filters = out
        return self._filters

    def check_one_way_mode(self) -> None:
        if self._request("GET", "/fapi/v1/positionSide/dual", signed=True).get("dualSidePosition"):
            raise BinanceError("账户是双向持仓模式；本策略只支持单向持仓（在币安合约设置里改成单向持仓）")

    def equity(self) -> float:
        """账户保证金余额（钱包余额 + 未实现盈亏），USDT"""
        return float(self._request("GET", "/fapi/v2/account", signed=True)["totalMarginBalance"])

    def positions(self) -> Dict[str, dict]:
        """{币: {'qty': 持仓数量（空头为负）, 'mark': 标记价格}}，只含非零持仓"""
        out = {}
        for p in self._request("GET", "/fapi/v2/positionRisk", signed=True):
            q = float(p["positionAmt"])
            if q != 0:
                out[p["symbol"]] = {"qty": q, "mark": float(p["markPrice"])}
        return out

    def mark_prices(self) -> Dict[str, float]:
        return {x["symbol"]: float(x["markPrice"]) for x in self._request("GET", "/fapi/v1/premiumIndex")}

    # ------------------------------------------------------------ 下单
    @staticmethod
    def round_step(qty: float, step: float) -> float:
        """数量按步长向零取整（不会多下）"""
        if step <= 0:
            return qty
        d = (Decimal(str(abs(qty))) / Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN) * Decimal(str(step))
        return math.copysign(float(d), qty)

    def plan_orders(self, target_notional: Dict[str, float], held: Dict[str, dict], prices: Dict[str, float],
                    min_order_usdt: float = MIN_ORDER_USDT) -> List[dict]:
        """目标名义价值（USDT，空头为负） -> 订单列表。target 里没有的已持有币按目标 0 处理（平仓）。
        平仓（目标 0）总是下全量 reduceOnly 单，不受最小名义价值限制；减仓且不反手时也标 reduceOnly"""
        flt = self.filters()
        orders = []
        for sym in sorted(set(target_notional) | set(held)):
            tgt = float(target_notional.get(sym, 0.0))
            cur = float(held.get(sym, {}).get("qty", 0.0))
            px = prices.get(sym) or held.get(sym, {}).get("mark")
            if sym not in flt:
                if cur != 0 or abs(tgt) > 0:
                    orders.append({"symbol": sym, "skip": "交易所没有这个正在交易的合约"})
                continue
            if not px or px <= 0:
                orders.append({"symbol": sym, "skip": "没有价格"})
                continue
            f = flt[sym]
            if tgt == 0 and cur != 0:
                delta, reduce = -cur, True
            else:
                delta = self.round_step(tgt / px - cur, f["step"])
                reduce = cur != 0 and abs(cur + delta) < abs(cur) and (cur + delta) * cur >= 0
            if delta == 0:
                continue
            notional = abs(delta) * px
            if not (tgt == 0 and cur != 0) and (notional < max(min_order_usdt, f["min_notional"])
                                                 or abs(delta) < f["min_qty"]):
                continue
            orders.append({"symbol": sym, "side": "BUY" if delta > 0 else "SELL", "quantity": abs(delta),
                           "reduce_only": bool(reduce), "notional": notional, "price": px})
        return orders

    def send(self, order: dict, tag: str) -> dict:
        step = self.filters()[order["symbol"]]["step"]
        decimals = max(0, -Decimal(str(step)).normalize().as_tuple().exponent)
        params = {"symbol": order["symbol"], "side": order["side"], "type": "MARKET",
                  "quantity": f"{order['quantity']:.{decimals}f}",
                  "newClientOrderId": f"{ORDER_PREFIX}{tag}"[:36], "newOrderRespType": "RESULT"}
        if order.get("reduce_only"):
            params["reduceOnly"] = "true"
        return self._request("POST", "/fapi/v1/order", params, signed=True)
