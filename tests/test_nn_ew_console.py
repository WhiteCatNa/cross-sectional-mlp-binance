"""成品 nn_ew 的健康检查（nn_ew_ops）与网页操作界面（nn_ew_console）：只读快照、命令白名单、
实盘确认不能绕过、本机 + 令牌 + Host 检查（合成状态文件，不训练、不联网）"""
import contextlib
import gzip
import http.client
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nn_ew_charts as G  # noqa: E402
import nn_ew_console as C  # noqa: E402
import nn_ew_live as L  # noqa: E402
import nn_ew_ops as O  # noqa: E402

NOW = pd.Timestamp("2026-10-25 09:00")          # 当天应有的决策是 2026-10-25 00:00 那根 K 线


def write_klines(d: Path, last: pd.Timestamp):
    d.mkdir(parents=True, exist_ok=True)
    rows = ["open_time,open,high,low,close,volume"]
    for k in range(3):
        t = last - pd.Timedelta(hours=4 * (2 - k))
        rows.append(f"{int(t.value // 10**6)},1,1,1,1,1")
    with gzip.open(d / "BTCUSDT_klines.csv.gz", "wt") as f:
        f.write("\n".join(rows) + "\n")


def by_name(h):
    return {c["name"]: c for c in h["checks"]}


class Health(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.paths = L.Paths(self.dir / "live")
        self.data = self.dir / "data_live"

    def tearDown(self):
        self.tmp.cleanup()

    def state(self, **kw):
        st = json.loads(json.dumps(L.DEFAULT_STATE))
        st.update(kw)
        L.save_state(st, self.paths)

    def test_fresh_install_is_not_an_error(self):
        h = O.health(self.paths, self.data, NOW, platform_checks=False)
        c = by_name(h)
        self.assertEqual(c["运行状态"]["level"], "info")
        self.assertEqual(c["行情数据"]["level"], "warn")              # 没上线时缺数据只是提醒
        self.assertNotIn("决策进度", c)
        self.assertNotIn("error", [x["level"] for x in h["checks"] if x["name"] != "依赖"])

    def test_online_and_up_to_date(self):
        write_klines(self.data, pd.Timestamp("2026-10-25 04:00"))
        self.state(status="on", last_decision_time="2026-10-25 00:00:00", equity=1.02, peak_equity=1.03)
        c = by_name(O.health(self.paths, self.data, NOW, platform_checks=False))
        self.assertEqual(c["决策进度"]["level"], "ok")
        self.assertEqual(c["行情数据"]["level"], "ok")
        self.assertEqual(c["回撤"]["level"], "ok")
        self.assertEqual(c["模型"]["level"], "warn")                  # 没有模型文件

    def test_late_decision_and_stale_data_are_errors_when_online(self):
        write_klines(self.data, pd.Timestamp("2026-10-23 20:00"))
        self.state(status="on", last_decision_time="2026-10-23 00:00:00")
        h = O.health(self.paths, self.data, NOW + pd.Timedelta(hours=14), platform_checks=False)
        c = by_name(h)
        self.assertEqual(c["决策进度"]["level"], "error")
        self.assertEqual(c["行情数据"]["level"], "error")
        self.assertEqual(h["level"], "error")

    def test_online_but_never_decided_for_long_is_error(self):
        self.state(status="on", started_at="2026-10-24T00:00:00+00:00")
        self.assertEqual(by_name(O.health(self.paths, self.data, NOW, platform_checks=False))["决策进度"]["level"],
                         "error")
        self.state(status="on", started_at="2026-10-25T07:00:00+00:00")
        self.assertEqual(by_name(O.health(self.paths, self.data, NOW, platform_checks=False))["决策进度"]["level"],
                         "warn")

    def test_blocked_run_raises_alert(self):
        self.state(status="on", started_at="2026-10-25T07:00:00+00:00")
        with self.assertRaises((SystemExit, ValueError)), contextlib.redirect_stdout(io.StringIO()):
            L.main(["run", "--skip-update", "--out", str(self.paths.root), "--data-dir", str(self.dir / "nope")])
        self.assertTrue((self.paths.root / "alerts.log").exists())

    def test_slightly_late_is_warning(self):
        self.state(status="on", last_decision_time="2026-10-24 00:00:00")
        c = by_name(O.health(self.paths, self.data, NOW, platform_checks=False))
        self.assertEqual(c["决策进度"]["level"], "warn")

    def test_killed_and_drawdown(self):
        self.state(status="killed", equity=0.91, peak_equity=1.0)
        c = by_name(O.health(self.paths, self.data, NOW, platform_checks=False))
        self.assertEqual(c["运行状态"]["level"], "error")
        self.assertEqual(c["回撤"]["level"], "error")
        self.state(status="on", equity=0.95, peak_equity=1.0)
        self.assertEqual(by_name(O.health(self.paths, self.data, NOW, platform_checks=False))["回撤"]["level"], "warn")

    def test_models_complete(self):
        refit = L.refit_for(NOW)
        d = self.paths.models / f"{refit:%Y%m%d}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
        for n in L.MODELS:
            for s in range(L.CONFIG["seeds"]):
                (d / f"{n}_s{s}.pt").write_bytes(b"")
        self.assertEqual(by_name(O.health(self.paths, self.data, NOW, platform_checks=False))["模型"]["level"], "ok")

    def test_recent_alerts_and_failed_orders(self):
        self.paths.root.mkdir(parents=True)
        (self.paths.root / "alerts.log").write_text("2026-10-20 01:00:00Z  old\n2026-10-25 08:00:00Z  对账：1 个币\n")
        self.paths.orders.mkdir()
        pd.DataFrame({"symbol": ["A", "B"], "status": ["FILLED", "ERROR"]}).to_csv(self.paths.orders / "x.csv",
                                                                                   index=False)
        c = by_name(O.health(self.paths, self.data, NOW, platform_checks=False))
        self.assertEqual(c["告警"]["level"], "warn")
        self.assertIn("1 条", c["告警"]["detail"])
        self.assertEqual(c["最近订单"]["level"], "warn")

    def test_lever_above_sanity_limit_is_error(self):
        self.state(status="on", positions={"A": 0.9, "B": -0.9})
        self.assertEqual(by_name(O.health(self.paths, self.data, NOW, platform_checks=False))["杠杆"]["level"], "error")

    def test_cli_health_exit_code(self):
        self.state(status="killed")
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            L.main(["health", "--out", str(self.paths.root), "--data-dir", str(self.data)])
        self.assertEqual(e.exception.code, 1)

    def test_snapshot_and_status_json(self):
        self.state(status="on", positions={"AUSDT": 0.1, "BUSDT": -0.05}, equity=1.01, peak_equity=1.02)
        L.ledger(self.paths, "decision", L.load_state(self.paths))
        s = O.snapshot(self.paths, self.data, NOW, platform_checks=False)
        self.assertAlmostEqual(s["gross"], 0.15)
        self.assertEqual([p["symbol"] for p in s["positions"]], ["BUSDT", "AUSDT"])
        self.assertEqual(len(s["ledger"]), 1)
        self.assertEqual(s["next_decision"][:16], "2026-10-26T04:00")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            out = L.main(["status", "--json", "--out", str(self.paths.root), "--data-dir", str(self.data)])
        self.assertEqual(json.loads(buf.getvalue())["state"]["status"], "on")
        self.assertEqual(out["state"]["status"], "on")
        json.dumps(out, default=str)


def write_ohlc(d: Path, sym: str, start="2026-01-01", n=6 * 60, seed=0):
    import numpy as np
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="4h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"open_time": (idx - pd.Timestamp(0)) // pd.Timedelta("1ms"), "open": close, "high": close * 1.01,
                       "low": close * 0.99, "close": close, "volume": 1.0})
    df.to_csv(d / f"{sym}_klines.csv.gz", index=False)
    return df


class Charts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.data = self.dir / "data"
        self.paths = L.Paths(self.dir / "live")
        write_ohlc(self.data, "BTCUSDT")
        write_ohlc(self.data, "AUSDT", seed=1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_resample_daily_and_weekly(self):
        k = G.load_klines(self.data, "AUSDT")
        d = G.resample(k, "1d")
        self.assertEqual(len(d), 60)
        first = k.iloc[:6]
        self.assertAlmostEqual(d["high"].iloc[0], first["high"].max())
        self.assertAlmostEqual(d["close"].iloc[0], first["close"].iloc[-1])
        self.assertAlmostEqual(d["volume"].iloc[0], 6.0)
        w = G.resample(k, "1w")
        self.assertTrue((w.index.dayofweek == 0).all())                  # 周线从周一开始
        with self.assertRaises(KeyError):
            G.load_klines(self.data, "../../etc/passwd")

    def test_positions_and_markers(self):
        for t, w in (("2026-01-02", {"AUSDT": 0.02}), ("2026-01-03", {"AUSDT": 0.02}),
                     ("2026-01-04", {"AUSDT": -0.01}), ("2026-01-05", {})):
            L.record_positions(self.paths, pd.Timestamp(t), w, "decision")
        k = G.kline_payload(self.data, self.paths.root, "AUSDT", "1d")
        self.assertEqual([p["value"] for p in k["position"]], [0.02, 0.02, -0.01, 0.0])
        self.assertEqual([(m["from"], m["to"]) for m in k["markers"]], [(0.0, 0.02), (0.02, -0.01), (-0.01, 0.0)])
        a = G.attribution(self.data, self.paths.root)
        self.assertEqual([r["symbol"] for r in a], ["AUSDT"])
        with self.assertRaises(ValueError):
            G.kline_payload(self.data, self.paths.root, "AUSDT", "3m")

    def test_kpis_known_series(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="D")
        r = pd.Series([0.1, -0.5, 0.0, 0.2], index=idx)
        k = G.kpis(r)
        self.assertAlmostEqual(k["total_return"], 1.1 * 0.5 * 1.2 - 1)
        self.assertAlmostEqual(k["max_drawdown"], -0.5)
        self.assertEqual(k["longest_drawdown_days"], 3)
        self.assertAlmostEqual(k["win_rate"], 2 / 3)
        m = G.monthly_table(r)
        self.assertEqual(m[0]["year"], 2025)
        self.assertAlmostEqual(m[0]["months"][0], k["total_return"])
        self.assertIsNone(m[0]["months"][1])

    def test_backtest_performance_matches_splits(self):
        root = self.dir / "bt"
        root.mkdir()
        for sp, start in (("train", "2026-01-01"), ("val", "2026-01-21"), ("test", "2026-02-10")):
            idx = pd.date_range(start, periods=20, freq="D")
            pd.DataFrame({"timestamp": idx, "net": 0.001, "turnover": 0.02}).to_csv(
                root / G.BACKTEST_FILES["tft2"].format(sp), index=False)
        p = G.performance("backtest", self.data, self.paths.root, "tft2", root=root)
        self.assertFalse(p["empty"])
        self.assertEqual([s["name"] for s in p["splits"]], ["训练期", "验证期", "测试期"])
        self.assertAlmostEqual(p["kpis"]["total_return"], 1.001 ** 60 - 1)
        self.assertAlmostEqual(p["kpis_by_split"]["验证期"]["avg_daily_turnover"], 0.02)
        self.assertIn("benchmark", p)
        json.dumps(C._clean(p), allow_nan=False)
        with self.assertRaises(ValueError):
            G.performance("backtest", self.data, self.paths.root, "x", root=root)

    def test_live_performance_from_ledger(self):
        self.assertTrue(G.performance("live", self.data, self.paths.root)["empty"])
        st = json.loads(json.dumps(L.DEFAULT_STATE))
        self.paths.root.mkdir(parents=True)
        rows = []
        for k, eq in enumerate([1.0, 1.01, 1.0, 1.03]):
            rows.append({"logged_at": f"2026-01-0{k + 1} 04:10:00", "event": "on" if k == 0 else "decision",
                         "equity": eq, "peak_equity": 1.03})
        pd.DataFrame(rows, columns=L.LEDGER_COLS).to_csv(self.paths.ledger, index=False)
        p = G.performance("live", self.data, self.paths.root)
        self.assertEqual(len(p["returns"]), 3)
        self.assertAlmostEqual(p["kpis"]["total_return"], 0.03)
        del st

    def test_clean_nan(self):
        self.assertEqual(C._clean({"a": [float("nan"), 1.0, float("inf")]}), {"a": [None, 1.0, None]})


class Actions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs = C.Jobs(Path(self.tmp.name) / "live", Path(self.tmp.name) / "data")

    def tearDown(self):
        self.tmp.cleanup()

    def test_whitelist(self):
        with self.assertRaises(C.Refused):
            self.jobs.argv("rm -rf", {})
        self.assertEqual(self.jobs.argv("off_keep", {})[:2], ["off", "--keep"])
        a = self.jobs.argv("paper_on", {"preset": "ew", "reset_paper": True})
        self.assertEqual(a[:4], ["on", "--preset", "ew", "--reset-paper"])
        self.assertNotIn("live", a)
        with self.assertRaises(C.Refused):
            self.jobs.argv("paper_on", {"preset": "x; rm"})

    def test_live_needs_typed_confirm_and_capital(self):
        with self.assertRaises(C.Refused):
            self.jobs.argv("live_on", {"capital": 1000})
        with self.assertRaises(C.Refused):
            self.jobs.argv("live_on", {"capital": 1000, "confirm": "yes"})
        with self.assertRaises(C.Refused):
            self.jobs.argv("live_on", {"capital": "abc", "confirm": L.CONFIRM_WORD})
        with self.assertRaises(C.Refused):
            self.jobs.argv("live_dry_run", {"capital": -5})
        a = self.jobs.argv("live_on", {"capital": "1000", "confirm": L.CONFIRM_WORD, "testnet": True})
        self.assertEqual(a[:6], ["on", "--mode", "live", "--capital", "1000", "--testnet"])
        self.assertIn("--confirm", a)
        d = self.jobs.argv("live_dry_run", {"capital": 500})
        self.assertIn("--dry-run", d)
        self.assertNotIn("--confirm", d)

    def test_cli_still_refuses_live_without_confirm(self):
        """界面之外的最后一道：命令行本身不写确认词就拒绝实盘"""
        with self.assertRaises(SystemExit) as e:
            L.cmd_on(L.parser().parse_args(["on", "--mode", "live", "--capital", "100", "--out", self.tmp.name]),
                     L.Paths(Path(self.tmp.name)))
        self.assertIn(L.CONFIRM_WORD, str(e.exception))


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        fake = d / "fake_live.py"                    # 代替 nn_ew_live.py：只打印参数，几毫秒结束
        fake.write_text("import sys, time\nprint('ARGS', ' '.join(sys.argv[1:]))\ntime.sleep(0.3)\n")
        cls.jobs = C.Jobs(d / "live", d / "data", script=fake)
        cls.token = "t" * 32
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
        cls.port = cls.srv.server_address[1]
        cls.srv.RequestHandlerClass = C.make_handler(cls.jobs, cls.token, cls.port, platform_checks=False)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.tmp.cleanup()

    def req(self, method, path, body=None, token=True, host=None, origin=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Host": host or f"127.0.0.1:{self.port}", "Content-Type": "application/json"}
        if token:
            h["X-NN-Token"] = self.token if token is True else token
        if origin:
            h["Origin"] = origin
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data.decode()

    def test_page_has_token_and_csp(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/")
        r = c.getresponse()
        html = r.read().decode()
        self.assertEqual(r.status, 200)
        self.assertIn(self.token, html)
        self.assertNotIn("__NN_TOKEN__", html)
        self.assertIn("frame-ancestors 'none'", r.getheader("Content-Security-Policy"))

    def test_api_needs_token_and_right_host(self):
        self.assertEqual(self.req("GET", "/api/snapshot", token=False)[0], 403)
        self.assertEqual(self.req("GET", "/api/snapshot", token="wrong")[0], 403)
        self.assertEqual(self.req("GET", "/api/snapshot", host=f"evil.example:{self.port}")[0], 403)
        self.assertEqual(self.req("GET", "/", token=False, host="evil.example")[0], 403)
        code, s = self.req("GET", "/api/snapshot")
        self.assertEqual(code, 200)
        self.assertEqual(s["state"]["status"], "off")
        self.assertIn("live_on", s["actions"])

    def test_malformed_body(self):
        self.assertEqual(self.req("POST", "/api/action", [1, 2])[0], 400)
        self.assertEqual(self.req("POST", "/api/action", {"action": "health", "params": [1]})[0], 400)

    def test_chart_endpoints(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/static/lightweight-charts.js")
        r = c.getresponse()
        body = r.read()
        self.assertEqual(r.status, 200)
        self.assertIn(b"Lightweight Charts", body[:400])
        self.assertEqual(self.req("GET", "/api/klines?symbol=NOPE&tf=4h")[0], 400)
        self.assertEqual(self.req("GET", "/api/klines?symbol=BTCUSDT", token=False)[0], 403)
        code, d = self.req("GET", "/api/performance?source=live")
        self.assertEqual(code, 200)
        self.assertTrue(d["empty"])
        self.assertEqual(self.req("GET", "/api/performance?source=x")[0], 400)
        self.assertEqual(self.req("GET", "/api/symbols")[0], 200)

    def test_cross_site_post_refused(self):
        code, _ = self.req("POST", "/api/action", {"action": "health"}, origin="https://evil.example")
        self.assertEqual(code, 403)

    def test_live_on_without_confirm_refused(self):
        code, r = self.req("POST", "/api/action", {"action": "live_on", "params": {"capital": 100}})
        self.assertEqual(code, 400)
        self.assertIn(L.CONFIRM_WORD, r["error"])

    def test_job_runs_and_is_audited(self):
        code, j = self.req("POST", "/api/action", {"action": "off_keep", "params": {}})
        self.assertEqual(code, 200)
        code2, _ = self.req("POST", "/api/action", {"action": "run", "params": {}})
        self.assertEqual(code2, 400)                                    # 改状态的命令一次只跑一个
        for _ in range(100):
            code, st = self.req("GET", f"/api/job?id={j['id']}")
            if st["state"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "done")
        self.assertTrue(any("ARGS off --keep --out" in line for line in st["output"]))
        audit = (self.jobs.out / "console_audit.log").read_text()
        self.assertIn('"action": "off_keep"', audit)
        self.assertEqual(self.req("GET", "/api/job?id=nope")[0], 400)

    def test_non_loopback_refused(self):
        with self.assertRaises(SystemExit):
            C.serve(0, self.jobs.out, self.jobs.data_dir, host="0.0.0.0", open_browser=False)


if __name__ == "__main__":
    unittest.main()
