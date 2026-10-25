"""币安 U 本位永续的下单客户端（只给成品 nn_ew_live.py 的实盘模式用）

用到的接口：time（校时）、exchangeInfo（数量 / 价格精度、最小名义价值、价格偏离限制）、positionSide/dual（必须单向持仓）、
account（保证金余额）、positionRisk（持仓、标记价格、未实现盈亏）、premiumIndex（标记价格）、ticker/bookTicker（买一卖一）、
income（已实现盈亏、资金费、手续费，用来算"本策略自己的权益"）、order（下单 / 查单）。
签名按币安文档：查询串 + timestamp + recvWindow 做 HMAC-SHA256。

密钥只从环境变量 BINANCE_API_KEY / BINANCE_API_SECRET 读，不写进任何文件；报错和日志里不带签名、密钥和完整请求串。
BINANCE_FAPI_BASE 可改接口地址；--testnet 用 TESTNET_BASE（币安合约测试网，密钥要在测试网单独申请）。

下单方式：限价 IOC（立即成交，剩余撤销），价格 = 对手价 ± 滑点上限，所以单笔成交价最差不超过 max_slip；
没成交完的部分按最新对手价再挂，最多 max_rounds 轮，剩下的记为未成交，由调用方对账、告警。
每笔单的 clientOrderId 固定（前缀 + 本次运行编号 + 决策时点 + 序号 + 轮次），网络超时后先按这个 id 查单，查不到才重发，不会重复下单。

这里不做任何策略判断：给它"每个币的目标名义价值"，它算出与当前持仓的差额、按交易所精度取整后下单。
"""
import hashlib
import hmac
import math
import os
import time
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR
from typing import Callable, Dict, List, Optional
from urllib.parse import urlencode

LIVE_BASE = "https://fapi.binance.com"
TESTNET_BASE = "https://testnet.binancefuture.com"
ORDER_PREFIX = "nnew_"           # 本策略下的单的 clientOrderId 前缀，方便在交易所后台筛选
MIN_ORDER_USDT = 6.0             # 低于这个名义价值的调仓不下（币安多数合约最小名义价值 5 USDT）
MAX_SLIP = 0.005                 # 限价单相对对手价最多让 0.5%
MAX_ROUNDS = 3                   # 没成交完的部分最多再挂几轮
RETRIES = 4                      # 网络错误 / 5xx / 限频的重试次数（指数退避 1、2、4、8 秒）
INCOME_TYPES = ("REALIZED_PNL", "FUNDING_FEE", "COMMISSION")


class BinanceError(RuntimeError):
    def __init__(self, msg: str, code: Optional[int] = None, http: Optional[int] = None):
        super().__init__(msg)
        self.code, self.http = code, http


def _dec(x) -> Decimal:
    return Decimal(str(x))


def _base36(n: int) -> str:
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while True:
        n, r = divmod(n, 36)
        out = digits[r] + out
        if n == 0:
            return out


class BinanceFutures:
    def __init__(self, key: Optional[str] = None, secret: Optional[str] = None, base: Optional[str] = None,
                 testnet: bool = False, session=None, recv_window: int = 5000, sleep: Callable = time.sleep,
                 retries: int = RETRIES):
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
        self.sleep = sleep
        self.retries = retries
        self._filters = None
        self._offset_ms = None
        # 每个客户端实例一个短编号，放进 clientOrderId：同一决策点重跑（上次中途退出）时不会和旧单同名，
        # 超时后按 id 查单不会查到上一次运行的单
        self.run_id = _base36(int(time.time() * 1000) % 36 ** 5).rjust(5, "0")

    def __repr__(self):                                         # 不把密钥打进日志
        return f"BinanceFutures(base={self.base!r})"

    # ------------------------------------------------------------ HTTP
    def _now_ms(self) -> int:
        if self._offset_ms is None:                             # 本机时钟和交易所差太多会被拒（-1021），先校时
            try:
                t0 = time.time()
                srv = self._request("GET", "/fapi/v1/time")["serverTime"]
                self._offset_ms = int(srv - (t0 + time.time()) / 2 * 1000)
            except Exception:
                self._offset_ms = 0
        return int(time.time() * 1000) + self._offset_ms

    def _once(self, method: str, path: str, params: dict, signed: bool):
        params = dict(params)
        headers = {"X-MBX-APIKEY": self.key}
        if signed:
            params.update(timestamp=self._now_ms(), recvWindow=self.recv_window)
            params["signature"] = hmac.new(self.secret.encode(), urlencode(params).encode(), hashlib.sha256).hexdigest()
        try:
            r = self.s.request(method, self.base + path, params=params, headers=headers, timeout=15)
        except Exception as e:                                  # 异常串里可能带完整 URL（含签名），只留类型
            raise BinanceError(f"{method} {path} 网络错误：{type(e).__name__}", http=None) from None
        if r.status_code != 200:
            try:
                body = r.json()
                code, msg = body.get("code"), body.get("msg")
            except Exception:
                code, msg = None, r.text[:200]
            raise BinanceError(f"{method} {path} 失败：HTTP {r.status_code} {code} {msg}", code=code, http=r.status_code)
        try:
            return r.json()
        except ValueError:                                      # 200 但不是 JSON（网关 / CDN 页面）：当网络错误，下单时会先查单
            raise BinanceError(f"{method} {path} 返回的不是 JSON", http=None) from None

    def _request(self, method: str, path: str, params: Optional[dict] = None, signed: bool = False,
                 retry: bool = True):
        """retry=True 时网络错误、5xx、429/418 限频和时钟偏差（-1021）指数退避重试；下单不走这里的重试（见 send）"""
        params = params or {}
        for k in range(self.retries + 1):
            try:
                return self._once(method, path, params, signed)
            except BinanceError as e:
                transient = e.http is None or e.http >= 500 or e.http in (418, 429) or e.code == -1021
                if e.code == -1021:
                    self._offset_ms = None
                if not retry or not transient or k == self.retries:
                    raise
                self.sleep(2 ** k)

    # ------------------------------------------------------------ 查询
    def filters(self) -> Dict[str, dict]:
        """{币: {'step', 'min_qty', 'tick', 'min_notional', 'up', 'down'}}（只含正在交易的 U 本位永续）。
        up / down 是限价单相对标记价格的上下限倍数（PERCENT_PRICE）"""
        if self._filters is None:
            info = self._request("GET", "/fapi/v1/exchangeInfo")
            out = {}
            for s in info["symbols"]:
                if s.get("status") != "TRADING" or s.get("contractType") != "PERPETUAL":
                    continue
                f = {x["filterType"]: x for x in s["filters"]}
                lot = f.get("MARKET_LOT_SIZE") or f["LOT_SIZE"]
                lim = f.get("LOT_SIZE") or lot
                pp = f.get("PERCENT_PRICE", {})
                out[s["symbol"]] = {"step": float(lim["stepSize"]), "min_qty": float(lim["minQty"]),
                                    "tick": float(f.get("PRICE_FILTER", {}).get("tickSize") or 0),
                                    "min_notional": float(f.get("MIN_NOTIONAL", {}).get("notional", 5.0)),
                                    "up": float(pp.get("multiplierUp") or 0) or math.inf,
                                    "down": float(pp.get("multiplierDown") or 0)}
            self._filters = out
        return self._filters

    def check_one_way_mode(self) -> None:
        if self._request("GET", "/fapi/v1/positionSide/dual", signed=True).get("dualSidePosition"):
            raise BinanceError("账户是双向持仓模式；本策略只支持单向持仓（在币安合约设置里改成单向持仓）")

    def equity(self) -> float:
        """账户保证金余额（钱包余额 + 未实现盈亏），USDT。只用来防止下单超过账户实际资金，不用于熔断"""
        return float(self._request("GET", "/fapi/v2/account", signed=True)["totalMarginBalance"])

    def positions(self) -> Dict[str, dict]:
        """{币: {'qty': 持仓数量（空头为负）, 'mark': 标记价格, 'upnl': 未实现盈亏}}，只含非零持仓"""
        out = {}
        for p in self._request("GET", "/fapi/v2/positionRisk", signed=True):
            q = float(p["positionAmt"])
            if q != 0:
                out[p["symbol"]] = {"qty": q, "mark": float(p["markPrice"]),
                                    "upnl": float(p.get("unRealizedProfit") or 0.0)}
        return out

    def mark_prices(self) -> Dict[str, float]:
        return {x["symbol"]: float(x["markPrice"]) for x in self._request("GET", "/fapi/v1/premiumIndex")}

    def book(self) -> Dict[str, tuple]:
        """{币: (买一, 卖一)}"""
        return {x["symbol"]: (float(x["bidPrice"]), float(x["askPrice"]))
                for x in self._request("GET", "/fapi/v1/ticker/bookTicker")}

    def income(self, start_ms: int, end_ms: Optional[int] = None) -> List[dict]:
        """[start_ms, end_ms] 之间的已实现盈亏、资金费、手续费流水（全部币，按时间翻页）。
        每条：{'symbol', 'type', 'income', 'asset', 'time', 'id'}；id 用来去重"""
        end_ms = end_ms or self._now_ms()
        out, seen = [], set()
        for typ in INCOME_TYPES:
            lo = int(start_ms)
            while lo <= end_ms:
                page = self._request("GET", "/fapi/v1/income", {"incomeType": typ, "startTime": lo, "endTime": end_ms,
                                                                 "limit": 1000}, signed=True)
                new = 0
                for x in page:
                    key = (typ, str(x.get("tranId")), str(x.get("tradeId", "")), x.get("symbol"))
                    if key in seen:
                        continue
                    seen.add(key)
                    new += 1
                    out.append({"symbol": x.get("symbol", ""), "type": typ, "income": float(x["income"]),
                                "asset": x.get("asset", "USDT"), "time": int(x["time"]), "id": "|".join(key)})
                if len(page) < 1000:
                    break
                nxt = max(int(x["time"]) for x in page)         # 同一毫秒的记录靠 seen 去重
                lo = nxt if new else nxt + 1                    # 整页都见过（同一毫秒超过 1000 条）时往后挪，不死循环
        return sorted(out, key=lambda r: r["time"])

    # ------------------------------------------------------------ 下单
    @staticmethod
    def round_step(qty: float, step: float) -> float:
        """数量按步长向零取整（不会多下）"""
        if step <= 0:
            return qty
        d = (_dec(abs(qty)) / _dec(step)).to_integral_value(rounding=ROUND_DOWN) * _dec(step)
        return math.copysign(float(d), qty)

    @staticmethod
    def round_price(px: float, tick: float, side: str) -> float:
        """买单价格向下、卖单向上取到 tick（都往"对自己更有利"的方向，保证不突破滑点上限）"""
        if tick <= 0:
            return px
        mode = ROUND_FLOOR if side == "BUY" else ROUND_CEILING
        return float((_dec(px) / _dec(tick)).to_integral_value(rounding=mode) * _dec(tick))

    @staticmethod
    def _fmt(x: float, step: float) -> str:
        decimals = max(0, -_dec(step).normalize().as_tuple().exponent) if step > 0 else 8
        return f"{x:.{decimals}f}"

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

    def _limit_price(self, sym: str, side: str, ref: float, max_slip: float, mark: Optional[float] = None) -> float:
        f = self.filters()[sym]
        px = ref * (1 + max_slip) if side == "BUY" else ref * (1 - max_slip)
        if mark:                                                # 不超出交易所的价格偏离限制（否则整单被拒）
            px = min(px, mark * f["up"] * 0.999) if side == "BUY" else max(px, mark * f["down"] * 1.001)
        return self.round_price(px, f["tick"], side)

    def _find(self, sym: str, cid: str) -> Optional[dict]:
        try:
            return self._request("GET", "/fapi/v1/order", {"symbol": sym, "origClientOrderId": cid}, signed=True)
        except BinanceError as e:
            if e.code == -2013:                                  # 订单不存在
                return None
            raise

    def _post_once(self, params: dict) -> dict:
        """下一笔单；网络或服务器错误时按 clientOrderId 查单，确认没下成才重发（不会重复下单）"""
        cid = params["newClientOrderId"]
        for k in range(self.retries + 1):
            try:
                return self._request("POST", "/fapi/v1/order", params, signed=True, retry=False)
            except BinanceError as e:
                transient = e.http is None or e.http >= 500 or e.http in (418, 429) or e.code == -1021
                if not transient or k == self.retries:
                    raise
                self.sleep(2 ** k)
                found = self._find(params["symbol"], cid)
                if found is not None:
                    return found

    def _cid(self, tag: str, rnd: int) -> str:
        cid = f"{ORDER_PREFIX}{self.run_id}_{tag}_r{rnd}"
        if len(cid) > 36:                                       # 币安上限 36 个字符；截断会让不同的单同名
            raise ValueError(f"clientOrderId 太长：{cid}")
        return cid

    def send(self, order: dict, tag: str, max_slip: float = MAX_SLIP, max_rounds: int = MAX_ROUNDS) -> dict:
        """执行一条计划订单：限价 IOC，价格 = 对手价 ± max_slip；没成交完的再挂，最多 max_rounds 轮。
        返回 {'status': FILLED / PARTIAL / UNFILLED, 'executed_qty', 'avg_price', 'order_ids', 'rounds'}"""
        sym, side = order["symbol"], order["side"]
        f = self.filters()[sym]
        left = _dec(order["quantity"])
        filled, cost, ids, rounds = Decimal(0), Decimal(0), [], 0
        for rnd in range(max_rounds):
            qty = float(left)
            if qty <= 0 or (rnd > 0 and qty < f["min_qty"]):
                break
            bid, ask = self.book().get(sym, (0.0, 0.0))
            ref = ask if side == "BUY" else bid
            if not ref or ref <= 0:
                ref = order.get("price") or 0.0
            if ref <= 0:
                break
            params = {"symbol": sym, "side": side, "type": "LIMIT", "timeInForce": "IOC",
                      "quantity": self._fmt(qty, f["step"]),
                      "price": self._fmt(self._limit_price(sym, side, ref, max_slip, order.get("price")), f["tick"]),
                      "newClientOrderId": self._cid(tag, rnd), "newOrderRespType": "RESULT"}
            if order.get("reduce_only"):
                params["reduceOnly"] = "true"
            res = self._post_once(params)
            rounds += 1
            ids.append(res.get("orderId"))
            ex = _dec(res.get("executedQty") or 0)
            if ex > 0:
                filled += ex
                cost += ex * _dec(res.get("avgPrice") or 0)
            left -= ex
            if left <= 0:
                break
        status = "FILLED" if left <= 0 else ("PARTIAL" if filled > 0 else "UNFILLED")
        return {"status": status, "executed_qty": float(filled), "avg_price": float(cost / filled) if filled else None,
                "order_ids": ids, "rounds": rounds, "unfilled_qty": float(max(left, Decimal(0)))}
