"""成品 nn_ew_live 的运维：健康检查、给操作界面用的状态快照（只读，不下单、不改状态、不碰密钥）

    python nn_ew_live.py health            # 逐项体检，有"错误"时退出码 1（可以接到监控 / 定时任务）
    python nn_ew_live.py health --json     # 同上，输出 JSON
    python nn_ew_live.py status --json     # 状态快照 JSON（操作界面 nn_ew_console.py 用的就是它）

每一项检查返回 {"name", "level", "detail"}，level 只有 ok / info / warn / error 四种，整体等级取最严重的一项。
密钥文件 ~/.nn_ew_env 只看在不在、权限对不对，从不读内容。
"""
import gzip
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

LEVELS = ("ok", "info", "warn", "error")
ENV_FILE = Path.home() / ".nn_ew_env"
LAUNCHD_LABEL = "com.nnew.live"
REF_SYMBOL = "BTCUSDT"


def _check(name, level, detail):
    assert level in LEVELS, level
    return {"name": name, "level": level, "detail": detail}


def worst(checks) -> str:
    return max((c["level"] for c in checks), key=LEVELS.index, default="ok")


def _ts(x) -> Optional[pd.Timestamp]:
    if not x:
        return None
    t = pd.Timestamp(x)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _now(now=None) -> pd.Timestamp:
    return _ts(now) if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)


def last_bar_time(data_dir: Path, symbol: str = REF_SYMBOL) -> Optional[pd.Timestamp]:
    """data_live/<币>_klines.csv.gz 最后一根 K 线的开盘时刻（只读最后一行，不建整个行情）"""
    f = Path(data_dir) / f"{symbol}_klines.csv.gz"
    if not f.exists():
        return None
    last = None
    with gzip.open(f, "rt") as fh:
        for line in fh:
            last = line
    try:
        return pd.Timestamp(int(last.split(",")[0]), unit="ms")
    except (AttributeError, ValueError, IndexError):
        return None


def tail(path: Path, n: int = 50) -> list:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 64 * 1024))
        lines = f.read().decode("utf-8", "replace").splitlines()
    return lines[-n:]


def lock_busy(paths) -> bool:
    """有别的 nn_ew_live 进程持有锁（正在 run / on / 训练）"""
    lockf = paths.root / ".lock"
    if not lockf.exists():
        return False
    import fcntl
    with open(lockf, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh, fcntl.LOCK_UN)
    return False


def alerts_since(paths, since: pd.Timestamp) -> list:
    out = []
    for line in tail(paths.root / "alerts.log", 500):
        try:
            t = pd.Timestamp(line[:19])
        except ValueError:
            continue
        if t >= since:
            out.append(line)
    return out


def latest_file(d: Path, pattern: str = "*.csv") -> Optional[Path]:
    d = Path(d)
    files = sorted(d.glob(pattern)) if d.exists() else []
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def env_file_check(mode: str) -> dict:
    if not ENV_FILE.exists():
        lvl = "error" if mode == "live" else "info"
        return _check("密钥文件", lvl, f"{ENV_FILE} 不存在" + ("（实盘需要它）" if mode == "live" else "（模拟盘不需要）"))
    perm = ENV_FILE.stat().st_mode & 0o777
    if perm not in (0o600, 0o400):
        return _check("密钥文件", "error", f"{ENV_FILE} 权限是 {perm:o}，别人也能读：chmod 600 {ENV_FILE}")
    return _check("密钥文件", "ok", f"{ENV_FILE} 存在，权限 {perm:o}（内容不读）")


def launchd_check(state_status: str) -> dict:
    if sys.platform != "darwin":
        return _check("定时任务", "info", "不是 Mac，跳过 launchd 检查（别的系统请用 cron 每小时调 deploy/nn_ew/run.sh）")
    plist = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    if not plist.exists():
        lvl = "error" if state_status == "on" else "warn"
        return _check("定时任务", lvl, "没有安装每小时的定时任务：bash deploy/nn_ew/install_mac.sh")
    import subprocess
    try:
        r = subprocess.run(["launchctl", "list", LAUNCHD_LABEL], capture_output=True, timeout=10)
        loaded = r.returncode == 0
    except Exception:
        loaded = False
    if not loaded:
        return _check("定时任务", "error" if state_status == "on" else "warn",
                      f"{plist.name} 在但没有加载：launchctl load {plist}")
    return _check("定时任务", "ok", f"{LAUNCHD_LABEL} 已加载（每小时一次）")


def health(paths, data_dir: Path, now=None, platform_checks: bool = True) -> dict:
    import nn_ew_live as L
    from ensemble_strategy import expected_decision_time
    now = _now(now)
    checks = []
    try:
        state = L.load_state(paths)
    except Exception as e:
        checks.append(_check("状态文件", "error", f"{paths.state} 读不出来：{type(e).__name__}: {e}"))
        return {"level": worst(checks), "checks": checks, "checked_at": now.isoformat()}
    status, mode = state["status"], state.get("mode", "paper")
    name = {"on": "在线", "off": "已下线", "killed": "熔断中"}.get(status, status)
    checks.append(_check("运行状态", {"on": "ok", "off": "info", "killed": "error"}.get(status, "warn"),
                         f"{name}（{'实盘' if mode == 'live' else '模拟盘'}"
                         f"{'，测试网' if state.get('testnet') else ''}）"
                         + ("：回撤熔断已清仓，确认原因后 reset-kill-switch" if status == "killed" else "")))

    expected = expected_decision_time(now)
    last = _ts(state.get("last_decision_time"))
    if status == "on":
        started = _ts(state.get("started_at"))
        hours = (now - started).total_seconds() / 3600 if started is not None else 0.0
        if last is None and (hours > 12 and not lock_busy(paths)):
            checks.append(_check("决策进度", "error", f"上线 {hours:.0f} 小时了还没做过一次决策，也没有进程在训练："
                                                   f"看 alerts.log / nn_ew_live.log 里的报错（常见是数据缺口没补）"))
        elif last is None:
            checks.append(_check("决策进度", "warn", "上线后还没有完成过决策（第一次要先训练模型，可能要几个小时）"))
        elif last >= expected:
            checks.append(_check("决策进度", "ok", f"最近决策 {last:%Y-%m-%d %H:%M} UTC，已是最新"))
        else:
            late = (now - expected).total_seconds() / 3600
            lvl = "error" if late > L.CONFIG["stale_alert_hours"] else "warn"
            checks.append(_check("决策进度", lvl, f"应有的决策 {expected:%Y-%m-%d %H:%M} UTC 还没做，最近一次 "
                                               f"{last:%Y-%m-%d %H:%M}，已晚 {late:.1f} 小时"))

    bar = last_bar_time(data_dir)
    if bar is None:
        checks.append(_check("行情数据", "error" if status == "on" else "warn",
                             f"{Path(data_dir) / (REF_SYMBOL + '_klines.csv.gz')} 不存在：先 python update_data.py --no-tradfi"))
    else:
        age = (now - bar).total_seconds() / 3600
        import risk
        lvl = "ok" if age <= risk.STALENESS_MAX_HOURS else ("warn" if status != "on" else "error")
        checks.append(_check("行情数据", lvl, f"{REF_SYMBOL} 最新 K 线 {bar:%Y-%m-%d %H:%M} UTC（{age:.1f} 小时前；"
                                            f"超过 {risk.STALENESS_MAX_HOURS:.0f} 小时不下单）"))

    refit = L.refit_for(now)
    d = paths.models / f"{refit:%Y%m%d}"
    n_have = len(list(d.glob("*.pt"))) if d.exists() else 0
    n_need = len(L.MODELS) * L.CONFIG["seeds"]
    meta = d / "meta.json"
    if n_have >= n_need and meta.exists():
        checks.append(_check("模型", "ok", f"重训时点 {refit:%Y-%m-%d} 的 {n_need} 个模型齐全"))
    else:
        prev = L.refit_for(refit - pd.Timedelta("1D"))
        pd_ = paths.models / f"{prev:%Y%m%d}"
        prev_ok = pd_.exists() and len(list(pd_.glob("*.pt"))) >= n_need
        checks.append(_check("模型", "warn" if status == "on" else "info",
                             f"重训时点 {refit:%Y-%m-%d} 的模型 {n_have}/{n_need}"
                             + ("；上一期模型齐全，下次决策先用旧模型，下完单再训练" if prev_ok
                                else "；下次决策前要先训练（几个小时），也可以先 python nn_ew_live.py train")))

    eq, pk = float(state.get("equity") or 1), float(state.get("peak_equity") or 1)
    dd = eq / pk - 1 if pk else 0.0
    kill = float((state.get("config") or {}).get("kill_drawdown") or L.CONFIG["kill_drawdown"])
    lvl = "ok" if dd > -kill / 2 else ("warn" if dd > -kill else "error")
    checks.append(_check("回撤", lvl, f"从峰值回撤 {dd:.2%}（{kill:.0%} 熔断）"))

    pos = state.get("positions") or {}
    gross = sum(abs(float(v)) for v in pos.values())
    limit = L.CONFIG["sanity_multiple"] * L.CONFIG["target_vol"] * L.CONFIG["typical_gross_per_vol"]
    checks.append(_check("杠杆", "ok" if gross <= limit else "error",
                         f"总杠杆 {gross:.2f}（拒单线 {limit:.2f}），净敞口 {sum(float(v) for v in pos.values()):+.2f}，"
                         f"{len(pos)} 个币"))

    recent = alerts_since(paths, now - pd.Timedelta("24h"))
    checks.append(_check("告警", "warn" if recent else "ok",
                         f"最近 24 小时 {len(recent)} 条告警" + (f"，最新：{recent[-1][21:120]}" if recent else "")))

    last_orders = latest_file(paths.orders)
    if last_orders is not None:
        try:
            o = pd.read_csv(last_orders)
            bad = int(o["status"].isin(["ERROR", "PARTIAL", "UNFILLED"]).sum()) if "status" in o else 0
            checks.append(_check("最近订单", "warn" if bad else "ok",
                                 f"{last_orders.name}：{len(o)} 行" + (f"，{bad} 笔没有完全成交" if bad else "")))
        except Exception as e:
            checks.append(_check("最近订单", "warn", f"{last_orders.name} 读不出来：{type(e).__name__}"))
    rec = latest_file(paths.root / "reconcile")
    if rec is not None and mode == "live":
        try:
            r = pd.read_csv(rec)
            bad = int((~r["ok"].astype(bool)).sum()) if len(r) else 0
            checks.append(_check("对账", "warn" if bad else "ok", f"{rec.name}：{bad} 个币和目标差超过最小下单额"))
        except Exception as e:
            checks.append(_check("对账", "warn", f"{rec.name} 读不出来：{type(e).__name__}"))

    runlog = paths.root / "launchd.log"
    if status == "on" and platform_checks:
        if runlog.exists():
            age = (datetime.now().timestamp() - runlog.stat().st_mtime) / 3600
            checks.append(_check("定时运行", "ok" if age < 2.5 else "warn",
                                 f"launchd.log {age:.1f} 小时前更新" + ("" if age < 2.5 else "：定时任务可能没在跑（Mac 睡眠？）")))
        else:
            checks.append(_check("定时运行", "warn", "还没有 launchd.log：定时任务从没跑过"))
    if platform_checks:
        checks.append(launchd_check(status))
        checks.append(env_file_check(mode))
    if lock_busy(paths):
        checks.append(_check("进程", "info", "有一个 nn_ew_live 进程正在运行（调仓或训练），这期间别的命令会被拒绝"))

    missing = [m for m in ("torch", "pandas", "numpy", "requests") if importlib.util.find_spec(m) is None]
    checks.append(_check("依赖", "error" if missing else "ok",
                         f"缺 {', '.join(missing)}：pip install -r requirements.txt" if missing else "torch / pandas / numpy / requests 都在"))
    try:
        free = shutil.disk_usage(paths.root if paths.root.exists() else Path.cwd()).free / 2 ** 30
        checks.append(_check("磁盘", "ok" if free > 2 else "warn", f"剩余 {free:.1f} GB"))
    except OSError:
        pass
    return {"level": worst(checks), "checks": checks, "checked_at": now.isoformat()}


def ledger_series(paths, max_points: int = 2000) -> list:
    if not paths.ledger.exists():
        return []
    try:
        lg = pd.read_csv(paths.ledger)
    except Exception:
        return []
    lg = lg[lg["equity"].notna()]
    if len(lg) > max_points:
        lg = lg.iloc[-max_points:]
    out = []
    for r in lg.itertuples(index=False):
        out.append({"t": str(r.logged_at), "event": str(r.event), "equity": float(r.equity),
                    "peak": float(r.peak_equity) if pd.notna(r.peak_equity) else None,
                    "drawdown": float(r.drawdown) if pd.notna(r.drawdown) else None,
                    "gross": float(r.gross) if pd.notna(r.gross) else None,
                    "net": float(r.net) if pd.notna(r.net) else None,
                    "note": "" if pd.isna(r.note) else str(r.note)})
    return out


def orders_table(path: Optional[Path], limit: int = 200) -> dict:
    if path is None or not Path(path).exists():
        return {"file": None, "rows": []}
    try:
        df = pd.read_csv(path).head(limit)
    except Exception:
        return {"file": Path(path).name, "rows": []}
    return {"file": Path(path).name, "columns": list(df.columns),
            "rows": json.loads(df.to_json(orient="records", force_ascii=False))}


def snapshot(paths, data_dir: Path, now=None, platform_checks: bool = True) -> dict:
    """操作界面一次刷新要的全部东西（只读）"""
    import nn_ew_live as L
    from ensemble_strategy import expected_decision_time
    now = _now(now)
    state = L.load_state(paths)
    eq, pk = float(state.get("equity") or 1), float(state.get("peak_equity") or 1)
    pos = sorted(((s, float(v)) for s, v in (state.get("positions") or {}).items()), key=lambda x: x[1])
    nxt = expected_decision_time(now) + pd.Timedelta("1D")
    cfg = state.get("config") or {}
    return {
        "now": now.isoformat(),
        "state": {k: state.get(k) for k in ("status", "mode", "testnet", "capital", "started_at", "stopped_at",
                                             "last_decision_time", "last_decision_bar_time", "updated_at", "live_pnl")},
        "preset": cfg.get("preset", "tft2"),
        "weights": cfg.get("weights") or L.CONFIG["weights"],
        "equity": eq, "peak_equity": pk, "drawdown": eq / pk - 1 if pk else 0.0,
        "kill_drawdown": float(cfg.get("kill_drawdown") or L.CONFIG["kill_drawdown"]),
        "target_vol": float(cfg.get("target_vol") or L.CONFIG["target_vol"]),
        # 决策 K 线（00:00 UTC 开盘）收盘 = 04:00 UTC = 北京 12:00，之后才能下单
        "last_decision_at": (_ts(state.get("last_decision_time")) + pd.Timedelta(hours=4)).isoformat()
        if state.get("last_decision_time") else None,
        "next_decision": (nxt + pd.Timedelta(hours=4)).isoformat(),
        "positions": [{"symbol": s, "weight": w} for s, w in pos],
        "gross": sum(abs(w) for _, w in pos), "net": sum(w for _, w in pos),
        "ledger": ledger_series(paths),
        "orders": orders_table(latest_file(paths.orders)),
        "reconcile": orders_table(latest_file(paths.root / "reconcile")),
        "alerts": tail(paths.root / "alerts.log", 30),
        "log": tail(paths.log, 80),
        "health": health(paths, data_dir, now, platform_checks),
        "busy": lock_busy(paths),
    }


def print_health(h: dict) -> None:
    mark = {"ok": "✓", "info": "·", "warn": "!", "error": "✗"}
    word = {"ok": "正常", "info": "提示", "warn": "注意", "error": "错误"}
    print(f"健康检查：{word[h['level']]}（{h['checked_at'][:16]} UTC）")
    for c in h["checks"]:
        print(f"  {mark[c['level']]} {c['name']}：{c['detail']}")
