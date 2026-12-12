"""成品实盘版：策略权益口径的熔断（审查报告 A）、单币缺数据不清仓（B）、重训当天用旧模型（G）、
限价 IOC 下单 / 幂等重试 / 对账、盘中熔断、上线检查（模拟交易所，不联网）"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402
from test_nn_ew_live import SYMS, FakeResp, random_market, random_scores  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nn_ew_live as L  # noqa: E402
from binance_futures import BinanceError, BinanceFutures  # noqa: E402
from ensemble_strategy import Ensemble  # noqa: E402

PX = 50.0


class FakeExchange:
    """有状态的假交易所：持仓随成交变化；可设成交比例、注入网络错误、收入流水"""

    def __init__(self, positions=None, equity=10000.0, fill=1.0, listed=SYMS[:8]):
        self.calls = []
        self.pos = dict(positions or {})
        self.eq = equity
        self.fill = fill                     # 每笔 IOC 成交比例
        self.listed = list(listed)
        self.incomes = []                    # [{symbol, incomeType, income, asset, time, tranId}]
        self.upnl = {}
        self.fail_next_post = 0              # 接下来几次下单在"交易所已接单"之后返回网络错误
        self.orders = {}                     # clientOrderId -> 回报
        self.fail_get = {}                   # path -> 剩余失败次数（HTTP 500）

    def request(self, method, url, params=None, headers=None, timeout=None):
        path = url.split(".com")[-1]
        params = dict(params or {})
        self.calls.append((method, path, params))
        if self.fail_get.get(path):
            self.fail_get[path] -= 1
            return FakeResp({"code": -1001, "msg": "internal"}, 500)
        if path == "/fapi/v1/time":
            return FakeResp({"serverTime": int(pd.Timestamp.now(tz="UTC").value // 10 ** 6)})
        if path == "/fapi/v1/exchangeInfo":
            return FakeResp({"symbols": [{"symbol": s, "status": "TRADING", "contractType": "PERPETUAL", "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "PERCENT_PRICE", "multiplierUp": "1.05", "multiplierDown": "0.95"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]} for s in self.listed]})
        if path == "/fapi/v1/positionSide/dual":
            return FakeResp({"dualSidePosition": False})
        if path == "/fapi/v2/account":
            return FakeResp({"totalMarginBalance": str(self.eq)})
        if path == "/fapi/v2/positionRisk":
            return FakeResp([{"symbol": s, "positionAmt": str(q), "markPrice": str(PX),
                              "unRealizedProfit": str(self.upnl.get(s, 0.0))} for s, q in self.pos.items() if q])
        if path == "/fapi/v1/premiumIndex":
            return FakeResp([{"symbol": s, "markPrice": str(PX)} for s in SYMS])
        if path == "/fapi/v1/ticker/bookTicker":
            return FakeResp([{"symbol": s, "bidPrice": str(PX - 0.01), "askPrice": str(PX + 0.01)} for s in SYMS])
        if path == "/fapi/v1/income":
            rows = [x for x in self.incomes if x["incomeType"] == params["incomeType"]
                    and params["startTime"] <= x["time"] <= params["endTime"]]
            return FakeResp(rows[:params["limit"]])
        if path == "/fapi/v1/order" and method == "GET":
            o = self.orders.get(params["origClientOrderId"])
            return FakeResp(o) if o else FakeResp({"code": -2013, "msg": "Order does not exist."}, 400)
        if path == "/fapi/v1/order" and method == "POST":
            cid = params["newClientOrderId"]
            if cid in self.orders:
                return FakeResp({"code": -4015, "msg": "Client order id is not valid."}, 400)
            q = float(params["quantity"])
            ex = round(q * self.fill, 3)
            sign = 1 if params["side"] == "BUY" else -1
            self.pos[params["symbol"]] = round(self.pos.get(params["symbol"], 0.0) + sign * ex, 6)
            res = {"status": "FILLED" if ex == q else "EXPIRED", "executedQty": f"{ex:.3f}", "avgPrice": str(PX),
                   "orderId": len(self.orders) + 1, "clientOrderId": cid}
            self.orders[cid] = res
            if self.fail_next_post:
                self.fail_next_post -= 1
                raise ConnectionError(f"timeout {url}?signature=SECRETSIG")
            return FakeResp(res)
        return FakeResp({}, 404)


def client(ex):
    return BinanceFutures("k", "s", session=ex, sleep=lambda s: None)


class ClientTest(unittest.TestCase):
    def test_ioc_limit_with_slippage_cap_and_retry_rounds(self):
        ex = FakeExchange(fill=0.5)
        c = client(ex)
        res = c.send({"symbol": "R1USDT", "side": "BUY", "quantity": 4.0, "price": PX}, "t1")
        posts = [p for m, path, p in ex.calls if path == "/fapi/v1/order" and m == "POST"]
        self.assertEqual(len(posts), 3)                                 # 一共挂 3 轮
        self.assertEqual([p["quantity"] for p in posts], ["4.000", "2.000", "1.000"])
        for p in posts:
            self.assertEqual((p["type"], p["timeInForce"]), ("LIMIT", "IOC"))
            self.assertLessEqual(float(p["price"]), (PX + 0.01) * 1.005)  # 不超过对手价 + 0.5%
        self.assertEqual(res["status"], "PARTIAL")
        self.assertAlmostEqual(res["executed_qty"], 3.5)
        self.assertAlmostEqual(res["unfilled_qty"], 0.5)

    def test_sell_price_rounds_up_and_respects_percent_price(self):
        c = client(FakeExchange())
        self.assertEqual(c.round_price(49.987, 0.01, "SELL"), 49.99)
        self.assertEqual(c.round_price(49.987, 0.01, "BUY"), 49.98)
        px = c._limit_price("R1USDT", "BUY", PX, 0.2, mark=PX)           # 让 20% 会超出 PERCENT_PRICE 的 1.05
        self.assertLess(px, PX * 1.05)

    def test_post_timeout_queries_order_and_does_not_duplicate(self):
        ex = FakeExchange()
        ex.fail_next_post = 1                                            # 交易所接了单，但回包丢了
        c = client(ex)
        res = c.send({"symbol": "R2USDT", "side": "SELL", "quantity": 1.0, "price": PX}, "t2")
        posts = [p for m, path, p in ex.calls if path == "/fapi/v1/order" and m == "POST"]
        self.assertEqual(len(posts), 1)                                  # 查到了，不重发
        self.assertEqual(res["status"], "FILLED")
        self.assertAlmostEqual(ex.pos["R2USDT"], -1.0)

    def test_get_retries_on_5xx(self):
        ex = FakeExchange()
        ex.fail_get["/fapi/v2/account"] = 2
        self.assertEqual(client(ex).equity(), 10000.0)

    def test_errors_do_not_leak_signature(self):
        class Boom:
            def request(self, *a, **k):
                raise ConnectionError("https://fapi.binance.com/fapi/v2/account?signature=SECRETSIG&timestamp=1")
        c = BinanceFutures("k", "s", session=Boom(), sleep=lambda s: None, retries=1)
        with self.assertRaises(BinanceError) as cm:
            c.equity()
        self.assertNotIn("SECRETSIG", str(cm.exception))
        self.assertNotIn("k", repr(c).replace("base", "").replace("fapi.binance.com", "").replace("BinanceFutures", ""))

    def test_income_paginates_and_dedups(self):
        ex = FakeExchange()
        ex.incomes = [{"symbol": "R1USDT", "incomeType": "FUNDING_FEE", "income": "-0.1", "asset": "USDT",
                       "time": 1000 + k // 2, "tranId": k} for k in range(1500)]
        rows = client(ex).income(0, 10 ** 6)
        self.assertEqual(len(rows), 1500)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.m = random_market(self.dir / "data", n_days=300)
        self.S = random_scores(self.m)
        self.scorer = lambda m, t: {n: self.S[n][t] for n in L.MODELS}
        self.paths = L.Paths(self.dir / "live")
        self.patches = [mock.patch.dict(L.CONFIG, sanity_multiple=1e9), mock.patch("time.sleep"),
                        mock.patch("download.SYMBOLS", SYMS)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def args(self, *argv):
        return L.parser().parse_args(list(argv) + ["--skip-update", "--out", str(self.paths.root), "--workers", "1"])

    def now(self):
        t = Ensemble(self.m, budget={}).decision_bars(None, None, include_open=True)[-1]
        return self.m.index[t] + pd.Timedelta(hours=5), t

    def live_on(self, ex, capital=1000.0):
        now, t = self.now()
        acct = L.BinanceAccount({}, client=client(ex))
        r = L.cmd_on(self.args("on", "--mode", "live", "--capital", str(capital), "--confirm", L.CONFIRM_WORD),
                     self.paths, now=now, market=self.m, account=acct, scorer=self.scorer)
        return r, acct, now, t


class StrategyEquityKillSwitch(Base):
    def test_equity_is_strategy_capital_not_account(self):
        ex = FakeExchange(equity=10000.0)
        r, acct, now, t = self.live_on(ex, capital=1000.0)
        self.assertEqual(r["status"], "ok")
        st = L.load_state(self.paths)
        self.assertAlmostEqual(st["equity"], 1000.0)                     # 不是账户的 10000
        gross = sum(abs(q) * PX for q in ex.pos.values())
        listed = np.isin(self.m.symbols, SYMS[:8])                        # 假交易所只上了前 8 个币
        self.assertAlmostEqual(gross / 1000.0, np.abs(r["target"][listed]).sum(), delta=0.01)   # 按 1000 下单

    def test_strategy_loss_triggers_kill_even_if_account_is_big(self):
        ex = FakeExchange(equity=10000.0)
        _, acct, now, t = self.live_on(ex, capital=1000.0)
        st = L.load_state(self.paths)
        # 策略亏 100（已实现 -60、资金费 -10、未实现 -30）= 策略资金的 10%，只是账户的 1%
        ts = st["income_cursor_ms"]          # 不能比"现在"晚：income 查询的 endTime 是当前时刻，CI 跑得快时 +10ms 会落在窗口外
        ex.incomes += [{"symbol": "R1USDT", "incomeType": "REALIZED_PNL", "income": "-60", "asset": "USDT",
                        "time": ts, "tranId": 1},
                       {"symbol": "R2USDT", "incomeType": "FUNDING_FEE", "income": "-10", "asset": "USDT",
                        "time": ts, "tranId": 2},
                       {"symbol": "BTCUSDT_OTHER", "incomeType": "REALIZED_PNL", "income": "+500", "asset": "USDT",
                        "time": ts, "tranId": 3}]                         # 币池外的盈亏不算
        held = [s for s, q in ex.pos.items() if q]
        ex.upnl = {held[0]: -30.0}
        ex.eq = 50000.0                                                   # 充值不影响
        # Fake income happens after setup; advance the query clock explicitly.
        with mock.patch.object(BinanceFutures, "_now_ms", return_value=ts + 1):
            r = L.cmd_run(self.args("run"), self.paths, now=now + pd.Timedelta(hours=1),
                          account=L.BinanceAccount({}, client=client(ex)))
        self.assertEqual(r["status"], "killed")                          # 盘中熔断，不等第二天
        st = L.load_state(self.paths)
        self.assertEqual(st["status"], "killed")
        self.assertAlmostEqual(st["live_pnl"], -70.0)
        self.assertFalse(any(ex.pos.values()))                            # 本策略的仓位都平了
        self.assertTrue((self.paths.root / "alerts.log").exists())

    def test_deposit_does_not_move_equity_and_income_counted_once(self):
        ex = FakeExchange(equity=10000.0)
        _, acct, now, t = self.live_on(ex, capital=1000.0)
        st = L.load_state(self.paths)
        ts = st["income_cursor_ms"] + 5
        ex.incomes.append({"symbol": "R1USDT", "incomeType": "COMMISSION", "income": "-0.5", "asset": "USDT",
                           "time": ts, "tranId": 9})
        ex.eq = 20000.0
        with mock.patch.object(BinanceFutures, "_now_ms", return_value=ts + 1):
            for k in range(3):                                            # 每小时查一次，流水只记一次
                L.cmd_run(self.args("run"), self.paths, now=now + pd.Timedelta(hours=1 + k),
                          account=L.BinanceAccount({}, client=client(ex)))
        st = L.load_state(self.paths)
        self.assertAlmostEqual(st["live_pnl"], -0.5)
        self.assertAlmostEqual(st["equity"], 999.5)
        self.assertEqual(st["status"], "on")

    def test_manual_change_raises_alert(self):
        ex = FakeExchange()
        _, acct, now, t = self.live_on(ex)
        sym = next(s for s, q in ex.pos.items() if q)
        ex.pos[sym] += 1.0                                                # 有人手动加了仓
        L.cmd_run(self.args("run"), self.paths, now=now + pd.Timedelta(hours=1),
                  account=L.BinanceAccount({}, client=client(ex)))
        self.assertIn("不一致", (self.paths.root / "alerts.log").read_text())


class LiveOnChecks(Base):
    def test_live_requires_capital(self):
        with self.assertRaises(SystemExit):
            L.cmd_on(self.args("on", "--mode", "live", "--confirm", L.CONFIRM_WORD), self.paths)

    def test_refuses_existing_positions_in_universe(self):
        ex = FakeExchange(positions={"R3USDT": 2.0, "ETHUSDT_OTHER": 1.0})
        with self.assertRaises(SystemExit):
            self.live_on(ex)
        self.assertFalse(self.paths.state.exists())
        ex = FakeExchange(positions={"ETHUSDT_OTHER": 1.0})               # 币池外的仓位不管
        r, *_ = self.live_on(ex)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(ex.pos["ETHUSDT_OTHER"], 1.0)

    def test_dry_run_sends_nothing_and_saves_nothing(self):
        ex = FakeExchange()
        now, t = self.now()
        r = L.cmd_on(self.args("on", "--mode", "live", "--capital", "1000", "--dry-run"), self.paths, now=now,
                     market=self.m, account=L.BinanceAccount({}, client=client(ex), dry_run=True), scorer=self.scorer)
        self.assertTrue(r["orders"]["status"].isin(["DRY_RUN", "SKIPPED"]).all())
        self.assertTrue((r["orders"]["status"] == "DRY_RUN").any())
        self.assertFalse([1 for m, p, _ in ex.calls if p == "/fapi/v1/order"])
        self.assertFalse(self.paths.state.exists())

    def test_partial_fill_is_reconciled_and_alerted(self):
        ex = FakeExchange(fill=0.3)
        r, acct, now, t = self.live_on(ex)
        rec = sorted((self.paths.root / "reconcile").glob("*.csv"))
        self.assertEqual(len(rec), 1)
        self.assertFalse(pd.read_csv(rec[0])["ok"].all())
        self.assertIn("对账", (self.paths.root / "alerts.log").read_text())
        st = L.load_state(self.paths)
        self.assertEqual(st["live_qty"], {s: q for s, q in ex.pos.items() if q})


class MissingCoinData(Base):
    def cut_coin(self, sym, days):
        """把 sym 最后 days 天的 K 线删掉，模拟这个币下载失败"""
        f = self.dir / "data" / f"{sym}_klines.csv.gz"
        k = pd.read_csv(f)
        k.iloc[:len(k) - days * helpers.BARS_PER_DAY].to_csv(f, index=False)
        from universe import DynamicMarket
        return DynamicMarket(SYMS, data_dir=self.dir / "data")

    def paper_on_yesterday(self):
        now, t = self.now()
        L.cmd_on(self.args("on"), self.paths, now=now - pd.Timedelta("1D"),
                 market=self.m, scorer=self.scorer)
        held = L.load_state(self.paths)["positions"]
        return now, held

    def test_one_day_gap_skips_whole_run(self):
        now, _ = self.now()
        # 昨天上线：在倒数第二个决策点建仓
        t_prev = Ensemble(self.m, budget={}).decision_bars(None, None, include_open=True)[-2]
        st = {**L.DEFAULT_STATE, "status": "on"}
        L.decide(st, self.m, self.paths, 1, account=L.PaperAccount(st), scorer=self.scorer, t=t_prev)
        L.save_state(st, self.paths)
        sym = max(st["positions"], key=lambda s: abs(st["positions"][s]))
        m2 = self.cut_coin(sym, 1)
        r = L.cmd_run(self.args("run"), self.paths, now=now, market=m2, scorer=self.scorer)
        self.assertEqual(r["status"], "incomplete_data")
        self.assertEqual(L.load_state(self.paths)["positions"], st["positions"])   # 没动

    def test_long_gap_live_freezes_coin_if_still_trading(self):
        ex = FakeExchange()
        r, acct, now, t = self.live_on(ex)
        sym = max((s for s in ex.pos if ex.pos[s]), key=lambda s: abs(ex.pos[s]))
        q0 = ex.pos[sym]
        m2 = self.cut_coin(sym, 3)
        ok, freeze = L.check_data(m2, Ensemble(m2, budget={}).decision_bars(None, None, include_open=True)[-1],
                                  L.load_state(self.paths), L.BinanceAccount({}, client=client(ex)), self.paths)
        self.assertTrue(ok)
        self.assertEqual(freeze, [sym])
        res = L.decide(L.load_state(self.paths), m2, self.paths, 1, account=L.BinanceAccount({}, client=client(ex)),
                       scorer=self.scorer, freeze=freeze)
        self.assertNotIn(sym, set(res["orders"].get("symbol", [])))      # 冻结的币不下单
        self.assertEqual(ex.pos[sym], q0)

    def test_long_gap_paper_treated_as_delisted(self):
        m2 = self.cut_coin(SYMS[0], 3)
        t = Ensemble(m2, budget={}).decision_bars(None, None, include_open=True)[-1]
        st = {**L.DEFAULT_STATE, "status": "on", "positions": {SYMS[0]: 0.1}}
        ok, freeze = L.check_data(m2, t, st, L.PaperAccount(st), self.paths)
        self.assertEqual((ok, freeze), (True, []))


class ClientHardening(unittest.TestCase):
    """工程质量复查补的：非 JSON 回包、同一毫秒超过一页的流水、跨运行的 clientOrderId"""

    def test_non_json_200_is_retried_like_a_network_error(self):
        ex = FakeExchange()
        real = ex.request
        bad = {"n": 1}

        class Html(FakeResp):
            def json(self):
                raise ValueError("not json")

        def request(method, url, **kw):
            if url.endswith("/fapi/v2/account") and bad["n"]:
                bad["n"] -= 1
                return Html("<html>gateway</html>")
            return real(method, url, **kw)
        ex.request = request
        self.assertEqual(client(ex).equity(), 10000.0)

    def test_income_page_full_of_one_millisecond_terminates(self):
        ex = FakeExchange()
        ex.incomes = [{"symbol": "R1USDT", "incomeType": "COMMISSION", "income": "-0.01", "asset": "USDT",
                       "time": 1000, "tranId": k} for k in range(1000)]
        ex.incomes.append({"symbol": "R1USDT", "incomeType": "COMMISSION", "income": "-0.01", "asset": "USDT",
                           "time": 2000, "tranId": 5000})
        rows = client(ex).income(0, 10 ** 6)                              # 以前在这里死循环
        self.assertEqual(len(rows), 1001)

    def test_client_order_ids_differ_between_runs_and_fit_binance_limit(self):
        with mock.patch("time.time", return_value=1_761_350_400.123):
            a = client(FakeExchange())
        with mock.patch("time.time", return_value=1_761_354_000.456):
            b = client(FakeExchange())
        ca, cb = a._cid("2026102504_kill_12", 2), b._cid("2026102504_kill_12", 2)
        self.assertNotEqual(ca, cb)
        self.assertLessEqual(len(ca), 36)
        self.assertRegex(ca, r"^[.A-Z:/a-z0-9_-]{1,36}$")
        with self.assertRaises(ValueError):
            a._cid("x" * 40, 0)

    def test_rerun_with_same_tag_does_not_pick_up_old_order(self):
        ex = FakeExchange()
        client(ex).send({"symbol": "R1USDT", "side": "BUY", "quantity": 1.0, "price": PX}, "2026102504_0")
        ex.fail_next_post = 1                                             # 第二次运行：接单后回包丢了
        with mock.patch("time.time", return_value=time_after()):
            res = client(ex).send({"symbol": "R1USDT", "side": "BUY", "quantity": 2.0, "price": PX}, "2026102504_0")
        self.assertAlmostEqual(res["executed_qty"], 2.0)                  # 查到的是这次的单，不是上次的 1.0
        self.assertAlmostEqual(ex.pos["R1USDT"], 3.0)


def time_after():
    import time
    return time.time() + 3600


class DryRunNeverTouchesState(Base):
    def test_run_dry_run_while_online_does_not_record_unsent_orders(self):
        ex = FakeExchange()
        now, t = self.now()
        L.cmd_on(self.args("on", "--mode", "live", "--capital", "1000", "--confirm", L.CONFIRM_WORD, "--no-run"),
                 self.paths, account=L.BinanceAccount({}, client=client(ex)))
        before = L.load_state(self.paths)
        r = L.cmd_run(self.args("run", "--dry-run"), self.paths, now=now, market=self.m,
                      account=L.BinanceAccount({}, client=client(ex)), scorer=self.scorer)
        self.assertTrue((r["orders"]["status"] == "DRY_RUN").any())
        self.assertFalse([1 for m, p, _ in ex.calls if p == "/fapi/v1/order"])
        self.assertEqual(L.load_state(self.paths), before)               # 状态没动：今天的真决策照常执行
        self.assertTrue((self.paths.root / "dry_run" / "orders").exists())
        r = L.cmd_run(self.args("run"), self.paths, now=now, market=self.m,
                      account=L.BinanceAccount({}, client=client(ex)), scorer=self.scorer)
        self.assertEqual(r["status"], "ok")
        self.assertTrue(any(ex.pos.values()))

    def test_off_dry_run_does_not_flatten(self):
        ex = FakeExchange()
        _, acct, now, t = self.live_on(ex)
        pos0 = dict(ex.pos)
        st0 = L.load_state(self.paths)
        r = L.cmd_off(self.args("off", "--dry-run"), self.paths, market=self.m,
                      account=L.BinanceAccount({}, client=client(ex)))
        self.assertEqual(ex.pos, pos0)                                    # 一个仓位都没平
        self.assertTrue((r["orders"]["status"] == "DRY_RUN").all())
        self.assertEqual(L.load_state(self.paths), st0)
        self.assertEqual(L.load_state(self.paths)["status"], "on")

    def test_resume_after_off_keep_requires_same_capital(self):
        ex = FakeExchange()
        _, acct, now, t = self.live_on(ex, capital=1000.0)
        L.cmd_off(self.args("off", "--keep"), self.paths)
        on = lambda cap: L.cmd_on(self.args("on", "--mode", "live", "--capital", str(cap), "--confirm",
                                            L.CONFIRM_WORD, "--no-run"),
                                  self.paths, account=L.BinanceAccount({}, client=client(ex)))
        with self.assertRaises(SystemExit):                               # 调小资金会让权益跳水、立刻熔断
            on(500)
        self.assertEqual(L.load_state(self.paths)["status"], "off")
        self.assertEqual(on(1000)["status"], "on")


class RefitDayUsesPreviousModels(Base):
    def test_previous_models_then_train(self):
        calls = {}
        sc = L.model_scorer(self.paths, 1)
        ready = lambda paths, refit, syms: refit < pd.Timestamp("2021-07-01")      # 只有上一期齐全
        with mock.patch.object(L, "models_ready", ready), \
                mock.patch.object(L, "seq_inputs", lambda m, p: (None, None)), \
                mock.patch.object(L, "predict_scores", lambda p, row, refit, paths, F=None: calls.setdefault(
                    "refit", refit) and {n: np.zeros(p.X.shape[1]) for n in L.MODELS}), \
                mock.patch.object(L, "ensure_models", lambda *a, **k: calls.setdefault("trained", a[2])):
            ts = pd.Timestamp("2021-07-01 00:00")
            t = int(self.m.index.get_loc(ts))
            sc(self.m, t)
        self.assertEqual(calls["refit"], pd.Timestamp("2021-01-01"))
        self.assertNotIn("trained", calls)                               # 决策时不训练
        self.assertEqual(sc.pending_refit, pd.Timestamp("2021-07-01"))


if __name__ == "__main__":
    unittest.main()
