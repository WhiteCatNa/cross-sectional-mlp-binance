"""成品 nn_ew_live 的网页操作界面（只在本机打开，不需要装任何新依赖）

    bash deploy/nn_ew/console.sh                 # 推荐：会先加载 ~/.nn_ew_env（实盘密钥），再打开浏览器
    python nn_ew_console.py                      # 或直接起：http://127.0.0.1:8765
    python nn_ew_console.py --port 9000 --no-browser

界面上能看：状态、权益 / 回撤曲线、持仓、最近订单和对账、告警、日志、健康检查；
能做：模拟盘上线 / 立即运行 / 下线（平仓或保留）/ 熔断复位 / 训练 / 画图，实盘演练（--dry-run）和实盘上线。

安全：
- 只监听 127.0.0.1（不接受其他地址），并检查 Host 头（防 DNS 重绑定）；每次启动生成随机令牌，
  所有 /api 请求都要带它（别的网站拿不到，跨站请求伪造无效）；
- 界面上的每个按钮都只是调用 nn_ew_live.py 的同一条命令（白名单拼参数，不经过 shell），
  所以实盘仍然要 --confirm 实盘：界面要求亲手输入"实盘"并再确认一次，服务端再查一遍，命令行自己也会查；
- 密钥从不经过界面：只在 Mac 的 ~/.nn_ew_env 里，由 console.sh 加载到进程环境变量；界面只显示"已加载 / 未加载"；
- 每次操作都追加到 results/nn_ew/live/console_audit.log，输出存 console_jobs/<编号>.log。
"""
import argparse
import hmac
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import nn_ew_charts
import nn_ew_live as L
import nn_ew_ops

PROJECT_ROOT = Path(__file__).resolve().parent
HTML = PROJECT_ROOT / "deploy" / "nn_ew" / "console.html"
# 页面要的静态文件（图表库是 TradingView 开源的 Lightweight Charts，Apache-2.0，随仓库带着，不用联网）
STATIC = {"/static/lightweight-charts.js": PROJECT_ROOT / "deploy" / "nn_ew" / "vendor"
          / "lightweight-charts.standalone.production.js"}
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Refused(Exception):
    """参数不合法 / 不允许的操作（返回 400，不启动任何进程）"""


def _capital(p) -> str:
    try:
        c = float(p.get("capital"))
    except (TypeError, ValueError):
        raise Refused("实盘要填本策略的资金（USDT）")
    if not (0 < c < 1e8):
        raise Refused("资金要大于 0")
    return f"{c:g}"


def _preset(p) -> list:
    pr = p.get("preset") or "tft2"
    if pr not in L.PRESETS:
        raise Refused(f"未知权重 {pr}")
    return ["--preset", pr]


def _live_common(p) -> list:
    return ["--mode", "live", "--capital", _capital(p)] + (["--testnet"] if p.get("testnet") else [])


def _live_on(p) -> list:
    if p.get("confirm") != L.CONFIRM_WORD:                       # 命令行还会再查一次
        raise Refused(f"实盘上线要在确认框里亲手输入 {L.CONFIRM_WORD}")
    return ["on"] + _live_common(p) + _preset(p) + ["--confirm", L.CONFIRM_WORD]


# 名字 -> (说明, 拼参数, 是否只读)。只有这里列出的命令能从界面执行
ACTIONS = {
    "health": ("健康检查", lambda p: ["health"], True),
    "status": ("状态", lambda p: ["status"], True),
    "report": ("画权益 / 回撤图", lambda p: ["report"], True),
    "paper_on": ("模拟盘上线", lambda p: ["on"] + _preset(p) + (["--reset-paper"] if p.get("reset_paper") else [])
                 + (["--no-run"] if p.get("no_run") else []), False),
    "run": ("立即运行一次", lambda p: ["run"], False),
    "train": ("训练当前模型", lambda p: ["train"], False),
    "off": ("下线并平仓", lambda p: ["off"], False),
    "off_keep": ("下线但保留仓位", lambda p: ["off", "--keep"], False),
    "reset": ("熔断复位", lambda p: ["reset-kill-switch"], False),
    "live_dry_run": ("实盘演练（只算订单）", lambda p: ["on"] + _live_common(p) + _preset(p) + ["--dry-run"], True),
    "live_off_dry_run": ("实盘下线演练", lambda p: ["off", "--dry-run"], True),
    "live_on": ("实盘上线", _live_on, False),
}


class Jobs:
    """在后台跑 nn_ew_live.py 子进程。改状态的命令同一时间只跑一个（nn_ew_live 自己还有文件锁）"""

    def __init__(self, out: Path, data_dir: Path, python: str = sys.executable, script: Optional[Path] = None):
        self.out, self.data_dir, self.python = Path(out), Path(data_dir), python
        self.script = script or PROJECT_ROOT / "nn_ew_live.py"
        self.dir = self.out / "console_jobs"
        self.jobs, self.lock = {}, threading.Lock()

    def argv(self, action: str, params: dict) -> list:
        if action not in ACTIONS:
            raise Refused(f"未知操作 {action}")
        return ACTIONS[action][1](params or {}) + ["--out", str(self.out), "--data-dir", str(self.data_dir)]

    def running(self):
        return [j for j in self.jobs.values() if j["state"] == "running" and not j["readonly"]]

    def start(self, action: str, params: dict, client: str = "") -> dict:
        args = self.argv(action, params)
        label, _, readonly = ACTIONS[action]
        with self.lock:
            busy = self.running()
            if busy and not readonly:
                raise Refused(f"「{busy[0]['label']}」还在运行，等它结束再操作")
            self.dir.mkdir(parents=True, exist_ok=True)
            jid = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
            logf = self.dir / f"{jid}.log"
            job = {"id": jid, "action": action, "label": label, "readonly": readonly, "argv": args,
                   "state": "running", "returncode": None, "started_at": _utc(), "ended_at": None,
                   "log": str(logf)}
            self.jobs[jid] = job
            audit(self.out, {"event": "start", "id": jid, "action": action, "argv": _redact(args), "client": client})
            fh = open(logf, "w")
            fh.write(f"$ nn_ew_live.py {' '.join(_redact(args))}\n")
            fh.flush()
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            try:
                proc = subprocess.Popen([self.python, str(self.script)] + args, cwd=str(PROJECT_ROOT), stdout=fh,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            except OSError as e:
                fh.close()
                job.update(state="failed", returncode=-1, ended_at=_utc())
                raise Refused(f"启动失败：{e}")
            job["pid"] = proc.pid
        threading.Thread(target=self._wait, args=(job, proc, fh), daemon=True).start()
        return dict(job)

    def _wait(self, job, proc, fh):
        rc = proc.wait()
        fh.close()
        job.update(state="done" if rc == 0 else "failed", returncode=rc, ended_at=_utc())
        audit(self.out, {"event": "end", "id": job["id"], "action": job["action"], "returncode": rc})

    def get(self, jid: str, lines: int = 200) -> dict:
        job = self.jobs.get(jid)
        if job is None:
            raise Refused("没有这个任务")
        return {**job, "output": nn_ew_ops.tail(Path(job["log"]), lines)}

    def recent(self, n: int = 15) -> list:
        return [dict(j) for j in sorted(self.jobs.values(), key=lambda j: j["started_at"], reverse=True)[:n]]


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _redact(args):
    return list(args)                     # 参数里本来就没有密钥；留这个口子，以后加参数也不会把秘密写进审计日志


def _clean(x):
    """NaN / inf 不是合法 JSON（浏览器解析会失败），换成 null"""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def audit(out: Path, rec: dict) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "console_audit.log", "a") as f:
        f.write(json.dumps({"at": _utc(), **rec}, ensure_ascii=False) + "\n")


def make_handler(jobs: Jobs, token: str, port: int, platform_checks: bool = True):
    allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}
    paths = L.Paths(jobs.out)

    class H(BaseHTTPRequestHandler):
        server_version = "nn_ew_console"

        def log_message(self, fmt, *args):          # 每次刷新都打一行太吵
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(_clean(body), ensure_ascii=False,
                                                                   default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy",
                                 "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; "
                                 "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _guard(self, need_token=True) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self._send(403, {"error": "Host 不对：只能用 http://127.0.0.1:%d 打开" % port})
                return False
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc not in allowed_hosts:
                self._send(403, {"error": "跨站请求被拒绝"})
                return False
            if need_token and not hmac.compare_digest(self.headers.get("X-NN-Token", ""), token):
                self._send(403, {"error": "令牌不对：刷新页面（控制台重启后令牌会变）"})
                return False
            return True

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                if not self._guard(need_token=False):
                    return
                html = HTML.read_text(encoding="utf-8").replace("__NN_TOKEN__", token)
                return self._send(200, html.encode(), "text/html; charset=utf-8")
            if u.path in STATIC:
                if not self._guard(need_token=False):
                    return
                return self._send(200, STATIC[u.path].read_bytes(), "text/javascript; charset=utf-8")
            if not self._guard():
                return
            q = parse_qs(u.query)
            try:
                if u.path == "/api/snapshot":
                    snap = nn_ew_ops.snapshot(paths, jobs.data_dir, platform_checks=platform_checks)
                    snap.update(jobs=jobs.recent(), keys_loaded=bool(os.environ.get("BINANCE_API_KEY")
                                                                      and os.environ.get("BINANCE_API_SECRET")),
                                webhook=bool(os.environ.get("NN_EW_ALERT_WEBHOOK")),
                                actions={k: {"label": v[0], "readonly": v[2]} for k, v in ACTIONS.items()},
                                confirm_word=L.CONFIRM_WORD)
                    return self._send(200, snap)
                if u.path == "/api/symbols":
                    held = (L.load_state(paths).get("positions") or {})
                    return self._send(200, {"symbols": nn_ew_charts.symbols(jobs.data_dir), "held": held})
                if u.path == "/api/klines":
                    sym, tf = q.get("symbol", [""])[0], q.get("tf", ["4h"])[0]
                    try:
                        return self._send(200, nn_ew_charts.kline_payload(jobs.data_dir, paths.root, sym, tf))
                    except KeyError:
                        raise Refused(f"没有 {sym} 的行情")
                    except ValueError as e:
                        raise Refused(str(e))
                if u.path == "/api/performance":
                    try:
                        return self._send(200, nn_ew_charts.performance(
                            q.get("source", ["live"])[0], jobs.data_dir, paths.root, q.get("preset", ["tft2"])[0]))
                    except ValueError as e:
                        raise Refused(str(e))
                if u.path == "/api/job":
                    return self._send(200, jobs.get(q.get("id", [""])[0]))
                if u.path == "/api/equity.png":
                    f = paths.root / "equity.png"
                    if not f.exists():
                        return self._send(404, {"error": "还没画图：先点「画权益 / 回撤图」"})
                    return self._send(200, f.read_bytes(), "image/png")
            except Refused as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(404, {"error": "没有这个地址"})

        def do_POST(self):
            if not self._guard():
                return
            if urlparse(self.path).path != "/api/action":
                return self._send(404, {"error": "没有这个地址"})
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._send(415, {"error": "要 JSON"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 10_000:
                    raise Refused("请求太大")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict) or not isinstance(body.get("params") or {}, dict):
                    raise Refused("请求格式不对")
                job = jobs.start(str(body.get("action")), body.get("params") or {}, self.client_address[0])
                return self._send(200, job)
            except Refused as e:
                return self._send(400, {"error": str(e)})
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"请求格式不对：{e}"})

    return H


def serve(port: int, out: Path, data_dir: Path, host: str = "127.0.0.1", open_browser: bool = True,
          platform_checks: bool = True):
    if host not in LOOPBACK:
        raise SystemExit("操作界面能下实盘单，只允许监听本机（127.0.0.1）；要在别的设备上看，请用 SSH 端口转发")
    token = secrets.token_urlsafe(24)
    jobs = Jobs(out, data_dir)
    srv = ThreadingHTTPServer((host, port), make_handler(jobs, token, port, platform_checks))
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"nn_ew 操作界面：{url}（Ctrl+C 退出；密钥{'已' if os.environ.get('BINANCE_API_KEY') else '未'}加载）",
          flush=True)
    audit(out, {"event": "console_start", "url": url})
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        audit(out, {"event": "console_stop"})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="只能是本机地址")
    ap.add_argument("--out", default=str(L.OUT))
    ap.add_argument("--data-dir", default=str(L.LIVE_DATA_DIR))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    serve(a.port, Path(a.out), Path(a.data_dir), a.host, not a.no_browser)


if __name__ == "__main__":
    main()
