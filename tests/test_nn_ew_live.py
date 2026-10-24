"""成品 nn_ew_live：逐日决策与回测一致、上线 / 下线 / 熔断的状态切换、实盘确认与下单计划、模型存盘
（合成数据，不读 data/、data_live/，不联网）"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nn_ew_live as L  # noqa: E402
from binance_futures import BinanceFutures  # noqa: E402
from ensemble_strategy import Ensemble  # noqa: E402
from universe import DynamicMarket  # noqa: E402

D = helpers.BARS_PER_DAY
SYMS = [f"R{k}USDT" for k in range(10)]


def random_market(d: Path, n_days=420, seed=0, extras=False):
    rng = np.random.default_rng(seed)
    idx = helpers.bar_index(n_days)
    for k, s in enumerate(SYMS):
        close = 50 * np.exp(np.cumsum(rng.normal(0.0001 * (k - 5), 0.012, len(idx))))
        helpers.write_symbol(d, s, helpers.klines_frame(idx, close, 2e8),
                             helpers.standard_funding(idx, 0.00005 * (k - 4)),
                             helpers.premium_frame(idx, 0.0001) if extras else None,
                             helpers.metrics_frame(idx, 1e6 + k) if extras else None)
    return DynamicMarket(SYMS, data_dir=d, extras=extras, extras_lag_days=2 if extras else None)


def random_scores(m, seed=1):
    rng = np.random.default_rng(seed)
    return {n: rng.normal(size=(m.T, m.N)) for n in L.MODELS}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.m = random_market(self.dir / "data")
        self.S = random_scores(self.m)
        self.scorer = lambda m, t: {n: self.S[n][t] for n in L.MODELS}
        self.paths = L.Paths(self.dir / "live")
        self.patch = mock.patch.dict(L.CONFIG, sanity_multiple=1e9)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def args(self, *argv):
        return L.parser().parse_args(list(argv) + ["--skip-update", "--out", str(self.paths.root), "--workers", "1"])

    def now_after_last_decision(self):
        t = Ensemble(self.m, budget={}).decision_bars(None, None, include_open=True)[-1]
        return self.m.index[t] + pd.Timedelta(hours=5), t


class ReplayMatchesBacktest(Base):
    def test_daily_decisions_match_ensemble_run(self):
        """模拟盘逐日调用 decide 的仓位与净值 = 连续回测（Ensemble.run，同样的打分与旋钮）"""
        c = L.CONFIG
        ref = Ensemble(self.m, target_vol=c['target_vol'], smooth=c['smooth'], band=c['band'], max_net=c['max_net'],
                       budget=c['weights'], signals=self.S)
        for n in c['weights']:
            ref.families[n] = [ref.xs_score(self.S[n], frac=c['frac'])]
        start = str(self.m.index[200 * D])
        ws = []
        df = ref.run((start, None), on_step=lambda t, w, **_: ws.append((t, w.copy())))
        self.assertGreater(len(df), 100)
        state = {**L.DEFAULT_STATE, "status": "on"}
        with mock.patch.object(L.risk, "PER_COIN_CAP", 10.0):     # 回测里没有单币上限，比对时放开
            for t, w in ws:
                res = L.decide(state, self.m, self.paths, 1, account=L.PaperAccount(state), scorer=self.scorer, t=t)
                np.testing.assert_allclose(res["target"], w, atol=1e-9)
        # 最后一笔持有期结束后的权益 = 回测净值（记账与 accounting.hold 相同）
        acct = L.PaperAccount(state)
        _, eq = acct.snapshot(Ensemble(self.m, budget={}), ws[-1][0] + L.H)
        self.assertAlmostEqual(eq, float(np.prod(1 + df["net"].values)), places=10)


class OnOffKill(Base):
    def test_on_run_off_cycle(self):
        now, t = self.now_after_last_decision()
        r = L.cmd_on(self.args("on"), self.paths, now=now, market=self.m, scorer=self.scorer)
        self.assertEqual(r["status"], "ok")
        st = L.load_state(self.paths)
        self.assertEqual((st["status"], st["mode"]), ("on", "paper"))
        self.assertTrue(st["positions"])
        self.assertEqual(st["last_decision_time"], str(self.m.index[t]))
        self.assertTrue((self.paths.orders / f"{self.m.index[t]:%Y%m%d%H}.csv").exists())
        # 同一个决策点再跑：不动
        self.assertEqual(L.cmd_run(self.args("run"), self.paths, now=now, market=self.m,
                                   scorer=self.scorer)["status"], "no_new_decision")
        eq_before = st["equity"]
        r = L.cmd_off(self.args("off"), self.paths, market=self.m)
        st = L.load_state(self.paths)
        self.assertEqual(st["status"], "off")
        self.assertEqual(st["positions"], {})
        self.assertLess(st["equity"], eq_before)                  # 平仓成本
        # 下线后 run 不交易
        self.assertEqual(L.cmd_run(self.args("run"), self.paths, now=now + pd.Timedelta("1D"), market=self.m,
                                   scorer=self.scorer)["status"], "off")
        events = pd.read_csv(self.paths.ledger)["event"].tolist()
        self.assertEqual(events, ["on", "decision", "off", "off_done"])

    def test_off_keep_leaves_positions(self):
        now, _ = self.now_after_last_decision()
        L.cmd_on(self.args("on"), self.paths, now=now, market=self.m, scorer=self.scorer)
        pos = L.load_state(self.paths)["positions"]
        L.cmd_off(self.args("off", "--keep"), self.paths, market=self.m)
        st = L.load_state(self.paths)
        self.assertEqual((st["status"], st["positions"]), ("off", pos))

    def test_stale_data_does_not_trade(self):
        now, _ = self.now_after_last_decision()
        r = L.cmd_on(self.args("on"), self.paths, now=now + pd.Timedelta("3D"), market=self.m, scorer=self.scorer)
        self.assertEqual(r["status"], "stale_data")
        self.assertEqual(L.load_state(self.paths)["positions"], {})

    def test_kill_switch_flattens_and_latches_until_reset(self):
        now, t = self.now_after_last_decision()
        L.cmd_on(self.args("on", "--no-run"), self.paths)
        st = L.load_state(self.paths)
        st.update(equity=0.90, peak_equity=1.0)                   # 回撤 10% > 8%
        L.save_state(st, self.paths)
        r = L.cmd_run(self.args("run"), self.paths, now=now, market=self.m, scorer=self.scorer)
        self.assertEqual(r["status"], "killed")
        st = L.load_state(self.paths)
        self.assertEqual((st["status"], st["positions"]), ("killed", {}))
        self.assertEqual(L.cmd_run(self.args("run"), self.paths, now=now + pd.Timedelta("1D"), market=self.m,
                                   scorer=self.scorer)["status"], "killed")
        with self.assertRaises(SystemExit):
            L.cmd_on(self.args("on"), self.paths)
        L.cmd_reset(self.args("reset-kill-switch"), self.paths)
        st = L.load_state(self.paths)
        self.assertEqual(st["status"], "on")
        self.assertAlmostEqual(st["peak_equity"], 0.90)           # 峰值从当前权益重算，不会立刻再熔断

    def test_preset_ew_is_stored_and_used(self):
        now, t = self.now_after_last_decision()
        L.cmd_on(self.args("on", "--preset", "ew"), self.paths, now=now, market=self.m, scorer=self.scorer)
        st = L.load_state(self.paths)
        self.assertEqual(st["config"]["weights"], L.PRESETS["ew"])
        self.assertEqual(L.CONFIG["weights"]["tft"], 2.0)                # 默认是 TFT 2 倍
        with self.assertRaises(SystemExit):                              # 在线时换权重要先下线
            L.cmd_on(self.args("on"), self.paths)

    def test_live_requires_confirmation(self):
        with self.assertRaises(SystemExit):
            L.cmd_on(self.args("on", "--mode", "live"), self.paths)
        self.assertFalse(self.paths.state.exists())


# ---------------------------------------------------------------------- 币安
class FakeResp:
    def __init__(self, data, code=200):
        self.data, self.status_code, self.text = data, code, str(data)

    def json(self):
        return self.data


class FakeSession:
    def __init__(self, positions=None, equity=1000.0):
        self.calls = []
        self.positions = positions or {}
        self.eq = equity

    def request(self, method, url, params=None, headers=None, timeout=None):
        path = url.split("binance.com")[-1]
        self.calls.append((method, path, dict(params or {})))
        if path == "/fapi/v1/exchangeInfo":
            return FakeResp({"symbols": [{"symbol": s, "status": "TRADING", "contractType": "PERPETUAL", "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]} for s in SYMS[:8]]})
        if path == "/fapi/v1/positionSide/dual":
            return FakeResp({"dualSidePosition": False})
        if path == "/fapi/v2/account":
            return FakeResp({"totalMarginBalance": str(self.eq)})
        if path == "/fapi/v2/positionRisk":
            return FakeResp([{"symbol": s, "positionAmt": str(q), "markPrice": "50"} for s, q in self.positions.items()])
        if path == "/fapi/v1/premiumIndex":
            return FakeResp([{"symbol": s, "markPrice": "50"} for s in SYMS])
        if path == "/fapi/v1/order":
            return FakeResp({"status": "FILLED", "executedQty": params["quantity"], "avgPrice": "50", "orderId": 1})
        if path == "/fapi/v1/time":
            return FakeResp({"serverTime": int(pd.Timestamp.now(tz="UTC").value // 10**6)})
        if path == "/fapi/v1/ticker/bookTicker":
            return FakeResp([{"symbol": s, "bidPrice": "49.99", "askPrice": "50.01"} for s in SYMS])
        if path == "/fapi/v1/income":
            return FakeResp([])
        return FakeResp({}, 404)


class BinanceTest(unittest.TestCase):
    def client(self, **kw):
        return BinanceFutures("k", "s", session=FakeSession(**kw))

    def test_signed_request_has_signature(self):
        c = self.client()
        c.equity()
        _, _, params = c.s.calls[-1]
        self.assertIn("signature", params)
        self.assertEqual(len(params["signature"]), 64)

    def test_plan_orders_rounding_close_and_min_notional(self):
        c = self.client()
        held = {"R0USDT": {"qty": 2.0, "mark": 50}, "R1USDT": {"qty": -1.0, "mark": 50},
                "R2USDT": {"qty": 0.5, "mark": 50}}
        tn = {"R1USDT": -20.0, "R2USDT": 25.0 + 1.0, "R3USDT": 123.4567, "R4USDT": 3.0, "R9USDT": 100.0}
        px = {s: 50.0 for s in SYMS}
        o = {x["symbol"]: x for x in c.plan_orders(tn, held, px)}
        self.assertEqual((o["R0USDT"]["side"], o["R0USDT"]["quantity"], o["R0USDT"]["reduce_only"]),
                         ("SELL", 2.0, True))                                   # 目标 0：全量 reduceOnly 平仓
        self.assertEqual((o["R1USDT"]["side"], o["R1USDT"]["quantity"], o["R1USDT"]["reduce_only"]),
                         ("BUY", 0.6, True))                                    # -1.0 -> -0.4：减空
        self.assertNotIn("R2USDT", o)                                           # 差 1 USDT，低于最小名义价值
        self.assertEqual((o["R3USDT"]["side"], o["R3USDT"]["quantity"]), ("BUY", 2.469))   # 向零取整
        self.assertNotIn("R4USDT", o)
        self.assertIn("skip", o["R9USDT"])                                      # 交易所没有这个合约

    def test_live_account_dry_run_sends_nothing_and_real_run_sends_orders(self):
        tmp = tempfile.TemporaryDirectory()
        d = Path(tmp.name)
        m = random_market(d / "data", n_days=300)
        S = random_scores(m)
        scorer = lambda mm, t: {n: S[n][t] for n in L.MODELS}
        paths = L.Paths(d / "live")
        for dry in (True, False):
            sess = FakeSession(positions={"R0USDT": 1.0})
            c = BinanceFutures("k", "s", session=sess)
            state = {**L.DEFAULT_STATE, "status": "on", "mode": "live", "capital": 500.0}
            acct = L.BinanceAccount(state, client=c, dry_run=dry)
            with mock.patch.dict(L.CONFIG, sanity_multiple=1e9), mock.patch("time.sleep"):
                res = L.decide(state, m, paths, 1, account=acct, scorer=scorer)
            sent = [p for meth, path, p in sess.calls if path == "/fapi/v1/order"]
            if dry:
                self.assertEqual(sent, [])
                self.assertTrue(res["orders"]["status"].isin(["DRY_RUN", "SKIPPED"]).all())    # SKIPPED：交易所没有的币
            else:
                self.assertGreater(len(sent), 0)
                self.assertTrue(all(p["newClientOrderId"].startswith("nnew_") for p in sent))
                tgt = dict(zip(m.symbols, res["target"]))
                # 名义价值基数 = min(账户 1000, capital 500)
                big = max(tgt, key=lambda s: abs(tgt[s]) if s in SYMS[:8] else 0)
                o = res["orders"].set_index("symbol").loc[big]
                cur = 1.0 if big == "R0USDT" else 0.0
                self.assertAlmostEqual(cur + (1 if o["side"] == "BUY" else -1) * o["quantity"],
                                       tgt[big] * 500 / 50, delta=0.002)
        tmp.cleanup()


# ---------------------------------------------------------------------- 模型存盘
class ModelStoreTest(unittest.TestCase):
    def test_train_save_predict_and_skip_retrain(self):
        tmp = tempfile.TemporaryDirectory()
        d = Path(tmp.name)
        from xs_features import build_panel
        m = random_market(d / "data", n_days=380, extras=True)
        p = build_panel(m)
        paths = L.Paths(d / "live")
        refit = pd.Timestamp("2021-12-01")
        with mock.patch.object(L, "MODELS", ["listnet_h7", "tft"]):
            import xs_seq_models
            orig = xs_seq_models.fit
            with mock.patch.object(xs_seq_models, "fit", lambda *a, **k: orig(*a, **{**k, 'max_epochs': 2})):
                L.ensure_models(m, p, refit, paths, 1, seeds=range(2))
            files = sorted((paths.models / "20211201").glob("*.pt"))
            self.assertEqual(len(files), 4)
            mt = {f: f.stat().st_mtime for f in files}
            L.ensure_models(m, p, refit, paths, 1, seeds=range(2))           # 已有就不再训练
            self.assertEqual(mt, {f: f.stat().st_mtime for f in files})
            row = len(p.timestamps) - 1
            F, _ = L.seq_inputs(m, p)
            sc = L.predict_scores(p, row, refit, paths, F, seeds=range(2))
            for n in ("listnet_h7", "tft"):
                self.assertEqual(sc[n].shape, (m.N,))
                self.assertTrue(np.isfinite(sc[n][p.mask[row]]).all())
        tmp.cleanup()

    def test_refit_for(self):
        self.assertEqual(L.refit_for("2026-10-17"), pd.Timestamp("2026-07-01"))
        self.assertEqual(L.refit_for("2027-01-01 04:00"), pd.Timestamp("2027-01-01"))
        self.assertEqual(L.refit_for("2026-03-02"), pd.Timestamp("2026-01-01"))


if __name__ == "__main__":
    unittest.main()
