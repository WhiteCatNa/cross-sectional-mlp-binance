"""5 个神经网络等权：可以上线、下线的成品（默认模拟盘，实盘要明确确认）

    python nn_ew_live.py on                      # 上线（模拟盘），并立刻跑一次
    python nn_ew_live.py run                     # 每天的例行运行（launchd 每小时调一次；没有新决策时几秒就退出）
    python nn_ew_live.py risk-check              # 只查账户与续平残仓，不下载行情、不训练
    python nn_ew_live.py status                  # 现在的状态、权益、回撤、持仓
    python nn_ew_live.py off                     # 下线：平掉本策略的全部仓位，之后 run 不再交易
    python nn_ew_live.py off --keep              # 下线但不平仓（只是暂停调仓）
    python nn_ew_live.py reset-kill-switch       # 回撤熔断后人工复位（权益峰值从当前权益重新算）
    python nn_ew_live.py train                   # 只训练当前重训时点的模型（第一次上线前可以先跑，最慢的一步）
    python nn_ew_live.py report                  # 画权益 / 回撤图 results/nn_ew/live/equity.png
    python nn_ew_live.py health                  # 健康检查（数据、模型、决策进度、回撤、告警、定时任务…），有错误时退出码 1
    python nn_ew_live.py status --json           # 状态快照 JSON；网页操作界面：python nn_ew_console.py（见 docs/操作界面.md）

    # 实盘（币安 U 本位永续，单向持仓；建议用专门的子账户；完整步骤见 docs/实盘上线.md）：
    export BINANCE_API_KEY=... BINANCE_API_SECRET=...                  # 只放环境变量（或 ~/.nn_ew_env），不写进仓库
    python nn_ew_live.py on --mode live --capital 1000 --testnet --confirm 实盘   # 1) 测试网真下单演练
    python nn_ew_live.py on --mode live --capital 1000 --dry-run      # 2) 真实账户：只算订单，不下单
    python nn_ew_live.py on --mode live --capital 1000 --confirm 实盘  # 3) 真下单

策略（nn_ew_backtest.py 回测过的那一个，参数见 CONFIG）：
- 5 个神经网络 STEC-TFT、TFT、ListNet(h7)、注意力 ListNet(h1)、净夏普网络(h1)，各 10 个种子取 z 分数均值；
- 每个模型各做一个多空组合（打分前 20% 做多、后 20% 做空，按 1/波动加权），缩放到单位波动后相加，
  权重默认 TFT 2、其余各 1（--preset ew 改成纯等权；换权重要先 off 再 on），
  再缩放到目标波动 5%（把 10% 最大回撤当硬线时的杠杆，见 xs_hardline.py），净敞口不超过 50%；
- 每天 04:00 UTC（北京时间 12:00）按 00:00 那根 4 小时 K 线的收盘调仓，仓位平滑 0.3、单币变化小于 0.5% 不调；
- 每年 1 月 1 日、7 月 1 日重训，只用重训时点之前已知的标签；溢价指数、持仓量等每日文件数据滞后 2 天（实盘拿得到的）。
  训练好的模型存盘（results/nn_ew/live/models/<重训时点>/），平时只做预测；
- 风控：数据过期不下单；从峰值回撤 8% 熔断（清仓并停住，直到人工复位）；单币 20%、总杠杆、净敞口上限；
  总杠杆超过回测平均的 2.5 倍拒单；某个币当天没数据时整次不下单（断 2 天以上：交易所还在交易的冻结仓位并告警）。
- 实盘：权益只算本策略自己的（--capital + 上线以来本策略币的已实现盈亏、资金费、手续费 + 未实现盈亏），
  熔断按它算，充值 / 提现 / 账户里别的仓位都不影响；每小时还会查一次权益，盘中破 8% 也立刻清仓；
  下单是限价 IOC（对手价 ± 0.5%），没成交完的再挂两轮，下完对账，有偏差就告警（Mac 通知 + 可选 NN_EW_ALERT_WEBHOOK）。
- 1 月 1 日、7 月 1 日重训当天先用上一期模型决策，下完单再训练新模型。

上线 / 下线：
- 状态写在 results/nn_ew/live/state.json（status = on / liquidating / killed / off）。
  liquidating 保留实际残仓并在后续 run / risk-check 续平，确认零持仓后才转 killed（熔断）或 off（正常下线）；
  killed 继续核查旧版可能遗留的残仓，禁止新开仓；人工复位必须先确认空仓。
- 行情/模型准备使用 .lock；账户查询、下单与状态更新使用独立 .account.lock。
  run 遇到前者忙时仍查风控；后者忙时返回 account_busy，由下一次调度重试。
- 每次决策、上线、下线、熔断都追加一行到 ledger.csv（只追加，不改），每次的订单存 orders/<决策时点>.csv。
"""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config_rl as config
import risk
from ensemble_strategy import Ensemble, H, expected_decision_time

PROJECT_ROOT = Path(__file__).resolve().parent
LIVE_DATA_DIR = PROJECT_ROOT / "data_live"
OUT = config.RESULTS_DIR / "nn_ew" / "live"
MODELS = ['stec_tft', 'tft', 'listnet_h7', 'attn_listnet_h1', 'sharpe_net_h1']
SEQ = {'stec_tft', 'tft'}
# 组合权重：tft2 = 用户 2026-10-17 要求的"等权 + TFT 加重"（TFT 2 倍，成品默认）；ew = 纯等权（on --preset ew）
PRESETS = {'tft2': {**{n: 1.0 for n in MODELS}, 'tft': 2.0}, 'ew': {n: 1.0 for n in MODELS}}
CONFIG = dict(
    weights=PRESETS['tft2'],
    frac=0.2, smooth=0.3, band=0.005, max_net=0.5,
    target_vol=0.05,
    seeds=10,
    extras_lag_days=2,
    refit_months=(1, 7),
    kill_drawdown=risk.DRAWDOWN_KILL_THRESHOLD,     # 8%
    typical_gross_per_vol=7.0,                      # 回测平均总杠杆 ≈ 0.35 @ 目标波动 5%
    sanity_multiple=2.5,                            # 回测里最高 0.69（2 倍平均），2.5 倍以上视为出错
    data_grace_days=2,                              # 单个币数据断了几天以内只等不动（审查报告 B）
    stale_alert_hours=12,                           # 过了应有的决策时点这么久还没决策就告警
)
CONFIRM_WORD = "实盘"

DEFAULT_STATE = {
    "status": "off", "mode": "paper", "testnet": False, "capital": None,
    "started_at": None, "stopped_at": None,
    "last_decision_time": None, "last_decision_bar_time": None,
    "prev_target": {}, "positions": {},
    "equity": 1.0, "peak_equity": 1.0, "pending_cost": 0.0, "equity_pre_cost": None,   # 后两个只给模拟盘记账用
    "updated_at": None, "config": None,
    # 只给实盘：上线以来本策略币池的已实现盈亏 + 资金费 + 手续费（USDT）、income 流水游标、上次记下的交易所持仓数量
    "live_pnl": 0.0, "income_cursor_ms": None, "income_ids_at_cursor": [], "live_qty": None,
    "liquidation_attempt": 0, "liquidation_destination": "killed", "risk_error": None,
    "control_epoch": 0,
}


# ====================================================================== 状态与日志
class Paths:
    def __init__(self, root: Path = OUT):
        self.root = Path(root)
        self.state = self.root / "state.json"
        self.ledger = self.root / "ledger.csv"
        self.log = self.root / "nn_ew_live.log"
        self.orders = self.root / "orders"
        self.models = self.root / "models"


class AccountBusy(RuntimeError):
    """Another process is updating account state or executing orders."""


@contextmanager
def account_lock(paths: Paths):
    """Short account/order lease, independent of the long-running pipeline lock."""
    import fcntl
    paths.root.mkdir(parents=True, exist_ok=True)
    with (paths.root / '.account.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AccountBusy('account state/orders are busy') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def account_command(fn):
    @wraps(fn)
    def locked(a, paths, *args, **kwargs):
        with account_lock(paths):
            return fn(a, paths, *args, **kwargs)
    return locked


def load_state(paths: Paths) -> dict:
    if not paths.state.exists():
        return json.loads(json.dumps(DEFAULT_STATE))
    return {**DEFAULT_STATE, **json.loads(paths.state.read_text())}


def save_state(state: dict, paths: Paths) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    tmp = paths.state.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str))
    tmp.replace(paths.state)


def log(msg: str, paths: Paths) -> None:
    line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z  {msg}"
    print(line, flush=True)
    paths.root.mkdir(parents=True, exist_ok=True)
    with open(paths.log, "a") as f:
        f.write(line + "\n")


def alert(msg: str, paths: Paths) -> None:
    """需要人看的事：写日志和 alerts.log；Mac 上弹系统通知；设置了 NN_EW_ALERT_WEBHOOK 时再 POST 一份
    （JSON {"text": ...}，可接企业微信 / 飞书 / Telegram 机器人等）。告警本身失败不影响交易流程"""
    log("告警：" + msg, paths)
    try:
        with open(paths.root / "alerts.log", "a") as f:
            f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z  {msg}\n")
    except OSError:
        pass
    if sys.platform == "darwin" and not os.environ.get("NN_EW_NO_NOTIFY"):
        try:
            import subprocess
            text = msg.replace("\\", "/").replace('"', "'")[:200]     # 反斜杠和双引号会截断 AppleScript 字符串
            subprocess.run(["osascript", "-e", f'display notification "{text}" with title "nn_ew 实盘告警"'],
                           timeout=10, capture_output=True)
        except Exception:
            pass
    url = os.environ.get("NN_EW_ALERT_WEBHOOK")
    if url:
        try:
            import requests
            text = f"[nn_ew] {msg}"
            requests.post(url, json={"text": text, "msg_type": "text", "content": {"text": text}}, timeout=10)
        except Exception as e:
            log(f"告警 webhook 发送失败：{type(e).__name__}", paths)


LEDGER_COLS = ["logged_at", "event", "mode", "status", "decision", "equity", "peak_equity", "drawdown", "gross", "net",
               "n_orders", "note"]


def ledger(paths: Paths, event: str, state: dict, n_orders=None, note: str = "") -> None:
    eq, pk = state.get("equity"), state.get("peak_equity")
    row = {"logged_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "event": event,
           "mode": state.get("mode"), "status": state.get("status"), "decision": state.get("last_decision_time"),
           "equity": eq, "peak_equity": pk, "drawdown": (eq / pk - 1) if eq and pk else None,
           "gross": float(sum(abs(v) for v in (state.get("positions") or {}).values())),
           "net": float(sum((state.get("positions") or {}).values())), "n_orders": n_orders, "note": note}
    paths.root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=LEDGER_COLS).to_csv(paths.ledger, mode="a", header=not paths.ledger.exists(),
                                                    index=False)


def record_positions(paths: Paths, ts, positions: dict, event: str) -> None:
    """每次调仓后的目标权重追加一行到 positions.jsonl（操作界面画持仓和调仓点、算按币贡献用；只追加）"""
    paths.root.mkdir(parents=True, exist_ok=True)
    with open(paths.root / "positions.jsonl", "a") as f:
        f.write(json.dumps({"t": str(pd.Timestamp(ts)), "event": event,
                            "w": {k: round(float(v), 8) for k, v in (positions or {}).items()}}) + "\n")


def as_vec(d: dict, symbols) -> np.ndarray:
    d = d or {}
    return np.array([float(d.get(s, 0.0)) for s in symbols])


def as_dict(w: np.ndarray, symbols) -> dict:
    return {s: float(v) for s, v in zip(symbols, w) if abs(v) > 1e-10}


# ====================================================================== 数据
def refresh_data(skip: bool) -> None:
    if skip:
        return
    import update_data
    old = sys.argv
    try:
        sys.argv = ["update_data.py", "--no-tradfi"]
        update_data.main()
    finally:
        sys.argv = old


def build_market(data_dir: Path, symbols=None, allow_gaps: bool = False):
    from download import SYMBOLS
    from nn_core import check_gaps
    from universe import DynamicMarket
    m = DynamicMarket(symbols or SYMBOLS, data_dir=data_dir, extras=True, extras_lag_days=CONFIG['extras_lag_days'])
    bad = check_gaps(m)
    if bad and not allow_gaps:
        raise SystemExit(f"{data_dir} 里 2022 年的 K 线缺口没补（{len(bad)} 个币）。先补：\n"
                         f"  python backfill_gaps.py --src {data_dir} --dst {data_dir}_fixed\n"
                         f"  mv {data_dir} {data_dir}_gappy && mv {data_dir}_fixed {data_dir}")
    return m


def refit_for(ts, months=CONFIG['refit_months']) -> pd.Timestamp:
    """ts 当天负责的重训时点：不晚于 ts 的最近一个 1 月 1 日 / 7 月 1 日"""
    ts = pd.Timestamp(ts)
    cands = [pd.Timestamp(year=y, month=mo, day=1) for y in (ts.year - 1, ts.year) for mo in months]
    return max(c for c in cands if c <= ts)


# ====================================================================== 模型：训练存盘、载入预测
_G = {}


def _init(p, F, Yz):
    import torch
    torch.set_num_threads(1)
    _G.update(p=p, F=F, Yz=Yz)


def _train_job(job):
    import torch
    import xs_models
    import xs_seq
    import xs_seq_models
    from nn_core import block, split_rows
    name, refit, seed, path = job
    p, t0 = _G['p'], time.time()
    if name in SEQ:
        tr, va = split_rows(p, refit, xs_seq.HORIZON)
        model = xs_seq_models.fit(name, _G['F'], p.mask, _G['Yz'], tr, va, seed=seed).model
    else:
        kind, h = name.rsplit('_h', 1)
        tr, va = split_rows(p, refit, int(h))
        model = xs_models.FIT[kind](block(p, tr, int(h)), block(p, va, int(h)), seed=seed).model
    tmp = Path(str(path) + ".tmp")
    torch.save(model, tmp)
    tmp.replace(path)
    return name, seed, time.time() - t0


def seq_inputs(m, p):
    import xs_seq
    from nn_core import zscore_paths
    Y, _ = xs_seq.path_returns(m, p.bars)
    return xs_seq.step_features(p), zscore_paths(Y, p.mask)


def model_path(paths: Paths, refit, name, seed) -> Path:
    return paths.models / f"{refit:%Y%m%d}" / f"{name}_s{seed}.pt"


def ensure_models(m, p, refit, paths: Paths, workers: int, F=None, Yz=None, seeds=None) -> None:
    """重训时点 refit 的 5 个模型 × 种子都已存盘；缺的就训练（第一次上线和每半年一次，最慢的一步）"""
    seeds = range(CONFIG['seeds']) if seeds is None else seeds
    d = paths.models / f"{refit:%Y%m%d}"
    meta_f = d / "meta.json"
    if meta_f.exists():
        meta = json.loads(meta_f.read_text())
        if meta['symbols'] != list(p.symbols) or meta['extras_lag_days'] != CONFIG['extras_lag_days']:
            bak = d.with_name(d.name + f"_old{datetime.now():%Y%m%d%H%M%S}")
            d.rename(bak)
            print(f"币池或数据滞后设置变了，旧模型移到 {bak}，重新训练", flush=True)
    d.mkdir(parents=True, exist_ok=True)
    jobs = [(n, refit, s, model_path(paths, refit, n, s)) for n in MODELS for s in seeds
            if not model_path(paths, refit, n, s).exists()]
    if jobs:
        if F is None:
            F, Yz = seq_inputs(m, p)
        jobs.sort(key=lambda j: j[0] not in SEQ)                 # 慢的先派
        print(f"训练重训时点 {refit:%Y-%m-%d} 的模型：{len(jobs)} 次（{workers} 个进程）", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(p, F, Yz)) as ex:
            for k, (n, s, sec) in enumerate(ex.map(_train_job, jobs, chunksize=1), 1):
                print(f"  {k}/{len(jobs)} {n} 种子 {s}：{sec:.0f}s（已用 {time.time() - t0:.0f}s）", flush=True)
    meta_f.write_text(json.dumps({'refit': str(refit), 'symbols': list(p.symbols), 'seeds': list(seeds),
                                  'extras_lag_days': CONFIG['extras_lag_days'], 'data_end': str(m.index[-1]),
                                  'written_at': datetime.now(timezone.utc).isoformat()}, ensure_ascii=False))


def predict_scores(p, row: int, refit, paths: Paths, F=None, seeds=None) -> dict:
    """决策日 row 上每个模型的打分 {模型: [N]}（各种子 z 分数均值，同研究里的 xs_models.ensemble_scores）"""
    import torch
    import xs_models
    import xs_seq_models
    seeds = range(CONFIG['seeds']) if seeds is None else seeds
    rows = np.array([row])
    out = {}
    for n in MODELS:
        preds = []
        for s in seeds:
            model = torch.load(model_path(paths, refit, n, s), weights_only=False)
            if n in SEQ:
                preds.append(xs_seq_models.predict_with(model, F, p.mask, rows))
            else:
                preds.append(xs_models._predict_list(model, p.X[rows], p.mask[rows]))
        out[n] = xs_models.ensemble_scores(preds)[0]
    return out


def build_ensemble(m, scores_at: dict, t: int, weights: Optional[dict] = None) -> Ensemble:
    """把第 t 根 K 线上的打分放进 Ensemble（其余时点为空），组合方式与回测 nn_ew_backtest.backtest 相同"""
    weights = weights or CONFIG['weights']
    sig = {}
    for n, s in scores_at.items():
        a = np.full((m.T, m.N), np.nan)
        a[t] = s
        sig[n] = a
    ens = Ensemble(m, target_vol=CONFIG['target_vol'], smooth=CONFIG['smooth'], band=CONFIG['band'],
                   max_net=CONFIG['max_net'], budget=weights, signals=sig)
    for n in weights:
        ens.families[n] = [ens.xs_score(sig[n], frac=CONFIG['frac'])]
    return ens


# ====================================================================== 账户：模拟盘 / 币安
class PaperAccount:
    """账户状态全在 state 里：上次成交后的权重、成交前权益、这笔换仓的成本。记账与 accounting.hold 逐期相同
    （换仓成本计入成交后第一个持有期的净收益，漂移分母含成本），所以模拟盘净值与连续回测一致"""
    mode = "paper"

    def __init__(self, state):
        self.state = state

    def snapshot(self, ens, t: int, paths: Optional[Paths] = None):
        st = self.state
        w = as_vec(st.get("positions"), ens.m.symbols)
        cost = float(st.get("pending_cost") or 0.0)
        eq = float(st.get("equity_pre_cost") or st.get("equity") or 1.0) if cost else float(st.get("equity") or 1.0)
        t_from = int(ens.index.get_loc(pd.Timestamp(st["last_decision_bar_time"]))) \
            if st.get("last_decision_bar_time") else None
        if t_from is None or t <= t_from:
            return w, eq * (1 - cost)
        while t_from < t:                                   # 中途没有再平衡（跳过的天）按 H 根分段复利
            nxt = min(t_from + H, t)
            ar = np.nan_to_num(ens.settle[nxt] / ens.close[t_from] - 1.0)
            fund = np.nansum(ens.funding[t_from + 1:nxt + 1], axis=0)
            net = float(w @ ar - w @ fund) - cost
            eq *= 1 + net
            w = w * (1 + ar) / max(1 + net, 1e-6)
            cost, t_from = 0.0, nxt
        return w, eq

    def execute(self, ens, t: int, before: np.ndarray, target: np.ndarray, equity: float, tag: str, paths: Paths):
        dw = target - before
        cost = float(np.abs(dw) @ ens.cost_rate(t))
        self.state.update(pending_cost=cost, equity_pre_cost=float(equity))
        side = np.where(dw > 1e-9, "BUY", np.where(dw < -1e-9, "SELL", ""))
        df = pd.DataFrame({"symbol": ens.m.symbols, "side": side, "weight_before": before, "target_weight": target,
                           "delta_weight": dw, "notional_per_1usdt": dw})
        df = df[(np.abs(dw) > 1e-9) | (np.abs(target) > 1e-9)].reset_index(drop=True)
        return equity * (1 - cost), df                      # 显示用：扣掉这笔成本后的权益


class BinanceAccount:
    """实盘：持仓以交易所为准，权益按"本策略自己"记（审查报告 A）：

        策略权益 = 上线时的 capital + 上线以来本策略币池里的已实现盈亏 + 资金费 + 手续费（币安 income 流水）
                   + 本策略币池里持仓的未实现盈亏

    充值、提现、账户里其他币的仓位都不影响它，所以 8% 熔断量的是策略资金的回撤。下单基数 = min(策略权益, 账户保证金余额)。
    前提：本策略币池里的币只由本策略交易（建议用专门的子账户）；上线时这些币必须是空仓（cmd_on 会检查）"""
    mode = "live"

    def __init__(self, state, client=None, dry_run: bool = False, universe=None):
        from binance_futures import BinanceFutures
        self.state = state
        self.c = client or BinanceFutures(testnet=bool(state.get("testnet")))
        self.dry_run = dry_run
        self.universe = set(universe) if universe is not None else None
        self.account_equity = None
        self.held, self.prices = {}, {}
        self.c.check_one_way_mode()

    def _mine(self, sym) -> bool:
        return self.universe is None or sym in self.universe

    def sync_income(self, paths: Optional[Paths] = None) -> float:
        """把上次之后的 income 流水累加进 state['live_pnl']，返回累计值。按时间游标 + 同一毫秒的 id 去重"""
        st = self.state
        cursor = int(st.get("income_cursor_ms") or 0)
        seen = set(st.get("income_ids_at_cursor") or [])
        rows = [r for r in self.c.income(cursor) if not (r["time"] == cursor and r["id"] in seen)]
        pnl = float(st.get("live_pnl") or 0.0)
        for r in rows:
            if not self._mine(r["symbol"]):
                continue
            if r["asset"] != "USDT":                       # 例如开了"用 BNB 抵扣手续费"：这部分不是 USDT，记不进策略权益
                if paths is not None:
                    alert(f"有非 USDT 的 {r['type']} 流水（{r['income']} {r['asset']}，{r['symbol']}），没记进策略权益；"
                          f"建议在币安关掉 BNB 抵扣手续费", paths)
                continue
            pnl += r["income"]
        if rows:
            last = max(r["time"] for r in rows)
            ids = [r["id"] for r in rows if r["time"] == last] + (list(seen) if last == cursor else [])
            st.update(income_cursor_ms=last, income_ids_at_cursor=sorted(set(ids)))
        st["live_pnl"] = pnl
        return pnl

    def strategy_equity(self, paths: Optional[Paths] = None) -> float:
        cap = float(self.state.get("capital") or 0.0)
        pnl = self.sync_income(paths)
        self.held = {s: v for s, v in self.c.positions().items() if self._mine(s)}
        return cap + pnl + sum(v.get("upnl", 0.0) for v in self.held.values())

    def base(self, equity):
        acct = self.account_equity
        return max(0.0, min(equity, acct)) if acct is not None else max(equity, 0.0)

    def snapshot(self, ens, t: int, paths: Optional[Paths] = None):
        if self.universe is None:
            self.universe = set(ens.m.symbols)
        equity = self.strategy_equity(paths)
        self.account_equity = self.c.equity()
        self.prices = self.c.mark_prices()
        b = self.base(equity)
        w = np.array([self.held.get(s, {}).get("qty", 0.0) * self.prices.get(s, 0.0) / b if b > 0 else 0.0
                      for s in ens.m.symbols])
        if paths is not None:
            self.check_unexpected(paths)
        return w, equity

    def check_unexpected(self, paths: Paths) -> None:
        """交易所上的持仓和上次本策略记下的不一样（手动下过单、强平、别的程序）就告警；以交易所为准继续"""
        last = self.state.get("live_qty")
        if last is None:
            return
        flt = self.c.filters()
        diff = {s: (last.get(s, 0.0), self.held.get(s, {}).get("qty", 0.0)) for s in set(last) | set(self.held)}
        diff = {s: v for s, v in diff.items() if abs(v[0] - v[1]) > flt.get(s, {}).get("step", 0.0) / 2 + 1e-12}
        if diff:
            alert("交易所持仓和上次记录不一致（手动下过单、被强平或有别的程序在交易这些币？）："
                  + "，".join(f"{s} 记录 {a:g} 现在 {b:g}" for s, (a, b) in sorted(diff.items())), paths)

    def execute(self, ens, t: int, before, target, equity, tag: str, paths: Paths):
        b = self.base(equity)
        tn = {s: float(w) * b for s, w in zip(ens.m.symbols, target) if abs(w) > 1e-9}
        orders = self.c.plan_orders(tn, self.held, self.prices)
        rows = []
        for k, o in enumerate(orders):
            r = dict(o)
            if "skip" in o:
                r["status"] = "SKIPPED"
                if self.held.get(o["symbol"], {}).get("qty"):
                    alert(f"{o['symbol']} 有持仓但不能下单（{o['skip']}），需要人工处理", paths)
            elif self.dry_run:
                r["status"] = "DRY_RUN"
            else:
                try:
                    res = self.c.send(o, f"{tag}_{k}")
                    r.update(status=res["status"], executed_qty=res["executed_qty"], avg_price=res["avg_price"],
                             unfilled_qty=res["unfilled_qty"], order_id=",".join(map(str, res["order_ids"])))
                except Exception as e:                                   # 单个币失败不影响其他币
                    r.update(status="ERROR", error=str(e)[:300])
                    log(f"下单失败 {o['symbol']}：{e}", paths)
            rows.append(r)
        df = pd.DataFrame(rows)
        if self.dry_run:
            return equity, df
        time.sleep(1)
        equity_after = self.strategy_equity(paths)
        self.reconcile(ens, target, b, df, tag, paths)
        return equity_after, df

    def reconcile(self, ens, target, base, df, tag: str, paths: Paths) -> pd.DataFrame:
        """下单后对账：交易所实际持仓 vs 目标。差额超过最小下单额的币写进 reconcile/<tag>.csv 并告警"""
        flt = self.c.filters()
        rows = []
        for s, w in zip(ens.m.symbols, target):
            if s not in flt:                                     # 交易所没有的币下不了单，plan_orders 已记为 SKIPPED
                continue
            px = self.prices.get(s) or 0.0
            want = float(w) * base / px if px > 0 else 0.0
            have = self.held.get(s, {}).get("qty", 0.0)
            if want == 0 and have == 0:
                continue
            gap = (have - want) * px
            rows.append({"symbol": s, "target_qty": want, "actual_qty": have, "gap_usdt": gap,
                         "ok": abs(gap) < max(binance_min_order(), flt.get(s, {}).get("min_notional", 5.0))
                         or (want == 0 and have == 0)})
        rec = pd.DataFrame(rows, columns=["symbol", "target_qty", "actual_qty", "gap_usdt", "ok"])
        d = paths.root / "reconcile"
        d.mkdir(parents=True, exist_ok=True)
        rec.to_csv(d / f"{tag}.csv", index=False)
        self.state["live_qty"] = {s: v["qty"] for s, v in self.held.items()}
        bad = rec[~rec["ok"].astype(bool)]
        failed = df[df.get("status", pd.Series(dtype=str)).isin(["ERROR", "PARTIAL", "UNFILLED"])] \
            if "status" in df else df.iloc[:0]
        if len(bad) or len(failed):
            alert(f"对账：{len(bad)} 个币的持仓和目标差超过最小下单额，{len(failed)} 笔单没有完全成交"
                  f"（见 reconcile/{tag}.csv、orders/{tag}.csv）；下一次决策会自动补齐", paths)
        return rec

    def flatten_all(self, tag: str, paths: Paths) -> pd.DataFrame:
        """不需要行情数据的清仓（盘中熔断用）：本策略币池里的全部持仓下 reduceOnly 单"""
        self.strategy_equity(paths)
        self.prices = self.c.mark_prices()
        orders = self.c.plan_orders({}, self.held, self.prices)
        rows = []
        for k, o in enumerate(orders):
            r = dict(o)
            if "skip" not in o and not self.dry_run:
                try:
                    res = self.c.send(o, f"{tag}_{k}")
                    r.update(status=res["status"], executed_qty=res["executed_qty"], avg_price=res["avg_price"])
                except Exception as e:
                    r.update(status="ERROR", error=str(e)[:300])
                    alert(f"清仓下单失败 {o['symbol']}：{e}", paths)
            rows.append(r)
        time.sleep(1)
        self.strategy_equity(paths)
        self.state["live_qty"] = {s: v["qty"] for s, v in self.held.items()}
        if self.held:
            alert(f"清仓后还有持仓：{sorted(self.held)}，需要人工处理", paths)
        return pd.DataFrame(rows)


def binance_min_order() -> float:
    from binance_futures import MIN_ORDER_USDT
    return MIN_ORDER_USDT


def make_account(state, dry_run=False, client=None):
    return BinanceAccount(state, client, dry_run) if state.get("mode") == "live" else PaperAccount(state)


# ====================================================================== 主流程
def models_ready(paths: Paths, refit, symbols) -> bool:
    d = paths.models / f"{refit:%Y%m%d}"
    meta_f = d / "meta.json"
    if not meta_f.exists() or json.loads(meta_f.read_text()).get('symbols') != list(symbols):
        return False
    return all(model_path(paths, refit, n, s).exists() for n in MODELS for s in range(CONFIG['seeds']))


def model_scorer(paths: Paths, workers: int):
    """默认打分器：(行情, t) -> {模型: [N]}。当前重训时点的模型还没训练、而上一期的齐全时（1 月 1 日、7 月 1 日当天），
    先用上一期的模型决策，并把新的重训时点记在 score.pending_refit，由 cmd_run 下完单再训练（审查报告 G）；
    第一次上线没有上一期模型，就先训练"""
    def score(m, t):
        from xs_features import build_panel
        p = build_panel(m)
        ts = m.index[t]
        row = int(p.timestamps.get_loc(ts))
        refit = refit_for(ts)
        prev = refit_for(refit - pd.Timedelta("1D"))
        F = Yz = None
        if any(n in SEQ for n in MODELS):
            F, Yz = seq_inputs(m, p)
        if not models_ready(paths, refit, p.symbols) and models_ready(paths, prev, p.symbols):
            score.pending_refit = refit
            return predict_scores(p, row, prev, paths, F)
        ensure_models(m, p, refit, paths, workers, F, Yz)
        return predict_scores(p, row, refit, paths, F)
    score.pending_refit = None
    return score


def decide(state, m, paths: Paths, workers: int, now=None, account=None, flatten: bool = False,
           reason: str = "decision", scorer=None, t: Optional[int] = None, freeze=()) -> dict:
    """在最新的决策 K 线 t*（或给定的 t）上作决策并执行。flatten=True 时目标直接为 0（下线 / 熔断）。
    freeze 里的币（数据断了但交易所还在交易）保持现有仓位不动，不按"不可交易"清仓"""
    account = account or make_account(state)
    account.state = state
    if (state.get('mode') == 'live' and state['status'] in ('liquidating', 'killed')
            and not getattr(account, 'dry_run', False)):
        return intraday_check(state, paths, account)
    ens0 = Ensemble(m, budget={})
    if t is None:
        t = ens0.decision_bars(None, None, include_open=True)[-1]
    ts = m.index[t]
    symbols = list(m.symbols)
    if flatten:
        ens = ens0
        target = np.zeros(m.N)
    else:
        weights = (state.get("config") or {}).get("weights") or CONFIG['weights']
        ens = build_ensemble(m, (scorer or model_scorer(paths, workers))(m, t), t, weights)
    before, equity = account.snapshot(ens, t, paths)
    if not np.isfinite(equity) or not np.isfinite(float(state.get('peak_equity') or equity)):
        raise ValueError('invalid account equity/peak; no orders permitted')
    peak = max(float(state.get("peak_equity") or equity), equity)
    ks = risk.check_drawdown_kill_switch(equity, peak, False, CONFIG['kill_drawdown'])
    killed = ks["active"] and not flatten
    if killed:
        log(f"回撤熔断：权益 {equity:.4f}，峰值 {peak:.4f}，回撤 {ks['drawdown']:.1%}，清仓并停住，直到人工复位", paths)
        if state.get('mode') == 'live' and not getattr(account, 'dry_run', False):
            state['peak_equity'] = peak
            return continue_liquidation(state, paths, account, destination='killed')
        target = np.zeros(m.N)
        flatten = True
    if not flatten:
        prev = as_vec(state.get("prev_target"), symbols) if state.get("prev_target") else None
        target, _ = ens._decide(t, prev, before)
        target = risk.apply_position_caps(target, per_coin_cap=risk.PER_COIN_CAP, gross_cap=config.MAX_LEVERAGE,
                                          net_cap=CONFIG['max_net'])
        for s in freeze:
            j = symbols.index(s)
            target[j] = before[j]
        typical = CONFIG['typical_gross_per_vol'] * CONFIG['target_vol']
        san = risk.sanity_check_gross(target, typical, CONFIG['sanity_multiple'])
        if not san["ok"]:
            log(f"合理性检查没通过：总杠杆 {san['gross']:.2f} 超过 {san['limit']:.2f}，拒单（账户不动）", paths)
            ledger(paths, "rejected", state, note=f"总杠杆 {san['gross']:.2f} > {san['limit']:.2f}")
            return {"status": "sanity_failed", "sanity": san}
    tag = f"{ts:%Y%m%d%H}" + ("" if reason == "decision" else f"_{reason}")
    equity_after, orders = account.execute(ens, t, before, target, equity, tag, paths)
    paths.orders.mkdir(parents=True, exist_ok=True)
    orders.to_csv(paths.orders / f"{tag}.csv", index=False)
    if not np.isfinite(equity_after):
        raise ValueError('invalid post-trade equity')
    peak = max(peak, float(equity_after))
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    state.update(last_decision_time=str(ts) if reason == "decision" or killed else state.get("last_decision_time"),
                 last_decision_bar_time=str(ts),
                 prev_target=as_dict(target, symbols) if not flatten else {},
                 positions=as_dict(target, symbols), equity=float(equity_after), peak_equity=float(peak),
                 updated_at=now.isoformat())
    if killed:
        state["status"] = "killed"
    save_state(state, paths)
    ledger(paths, "kill_switch" if killed else reason, state, n_orders=len(orders))
    record_positions(paths, ts, state["positions"], "kill_switch" if killed else reason)
    log(f"{'熔断清仓' if killed else reason}：决策 {ts}，{len(orders)} 条订单；权益 {equity_after:.4f}，"
        f"回撤 {equity_after / peak - 1:.2%}；总杠杆 {np.abs(target).sum():.2f}，净敞口 {target.sum():+.2f}", paths)
    return {"status": "killed" if killed else "ok", "orders": orders, "target": target, "equity": equity_after}


def missing_coins(m, t: int, state) -> dict:
    """审查报告 B：上一个决策点还在交易、或本策略持有的币，在决策 K 线 t 上却没有数据。
    返回 {币: 断了几天}；update_data 某个币下载失败时会出现，数据回来之前不能把它当成下架清仓"""
    held = {s for s, v in (state.get("positions") or {}).items() if abs(v) > 1e-10}
    prev = max(t - H, 0)
    out = {}
    for j, s in enumerate(m.symbols):
        if m.alive[t, j] or not (m.alive[prev, j] or s in held):
            continue
        out[s] = (t - int(m.last_idx[j])) / H
    return out


def check_data(m, t: int, state, account, paths: Paths):
    """决策前逐币检查数据。断了不到 DATA_GRACE_DAYS 天：整次不下单，下个小时再试（大多是下载抖动）；
    超过的：实盘里交易所还在交易的币冻结仓位并告警，交易所已下架的（或模拟盘）按回测规则当下架处理。
    返回 (能否决策, 冻结的币)"""
    miss = missing_coins(m, t, state)
    if not miss:
        return True, []
    trading = account.c.filters() if isinstance(account, BinanceAccount) else None
    recent = {s: d for s, d in miss.items() if d <= CONFIG['data_grace_days']
              and (trading is None or s in trading)}               # 交易所已经下架的不用等
    if recent:
        log(f"数据不全：{', '.join(f'{s}（断 {d:.1f} 天）' for s, d in sorted(recent.items()))} 在决策 K 线 {m.index[t]} 上没有数据，"
            f"本次不下单，下个小时再试", paths)
        return False, []
    freeze = sorted(s for s in miss if s in trading) if trading is not None else []
    if freeze:
        alert(f"{', '.join(freeze)} 的行情数据已断超过 {CONFIG['data_grace_days']} 天，但交易所还在交易：仓位冻结不动，"
              f"请检查 update_data 为什么拿不到这些币", paths)
    gone = sorted(set(miss) - set(freeze))
    if gone:
        log(f"{', '.join(gone)} 没有数据且已下架或断了超过 {CONFIG['data_grace_days']} 天，按下架处理（清仓）", paths)
    return True, freeze


def record_live_snapshot(state, acct, equity):
    """Keep actual quantity separate from target weights; reject invalid reads."""
    equity = float(equity)
    if not np.isfinite(equity):
        raise ValueError('nonfinite strategy equity')
    peak = float(state.get('peak_equity') or equity)
    if not np.isfinite(peak):
        raise ValueError('nonfinite equity peak')
    quantities, positions = {}, {}
    for symbol, held in acct.held.items():
        quantity, mark = float(held['qty']), float(held['mark'])
        if not np.isfinite(quantity) or not np.isfinite(mark) or mark <= 0:
            raise ValueError('invalid actual position')
        if quantity:
            quantities[symbol] = quantity
            if equity > 0:
                positions[symbol] = quantity * mark / equity
    # Nonpositive equity has no meaningful weight denominator: retain the last
    # weights, label them unavailable, and expose live_qty as residual inventory.
    if equity <= 0 and quantities:
        positions = {s: w for s, w in (state.get('positions') or {}).items() if s in quantities}
    state.update(equity=equity, peak_equity=max(peak, equity), live_qty=quantities, positions=positions,
                 position_weights_valid=equity > 0 or not quantities,
                 updated_at=pd.Timestamp.now(tz='UTC').isoformat())


def continue_liquidation(state, paths: Paths, acct, destination=None):
    """Caller holds account_lock. Persist intent before sending any close orders."""
    if destination is not None:
        state['liquidation_destination'] = destination
    state.update(status='liquidating', prev_target={}, risk_error=None,
                 liquidation_attempt=int(state.get('liquidation_attempt') or 0) + 1)
    save_state(state, paths)
    tag = f"liq{state['liquidation_attempt']}"  # Unique across retries and restarts.
    orders = pd.DataFrame()
    try:
        orders = acct.flatten_all(tag, paths)
        paths.orders.mkdir(parents=True, exist_ok=True)
        orders.to_csv(paths.orders / f'{tag}.csv', index=False)
        record_live_snapshot(state, acct, acct.strategy_equity(paths))
        if not state['live_qty']:
            state['status'] = state.get('liquidation_destination', 'killed')
            if state['status'] == 'off':
                state['stopped_at'] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        state['risk_error'] = type(exc).__name__
        alert(f"清仓尚未确认（{type(exc).__name__}）；保留减仓状态，下次继续对账", paths)
    save_state(state, paths)
    ledger(paths, 'liquidation', state, n_orders=len(orders), note=state['status'])
    record_positions(paths, pd.Timestamp.now(tz="UTC").tz_localize(None),
                     state.get("positions") or {},
                     "kill_switch" if state["status"] == "killed" else "liquidation")
    return {'status': state['status'], 'orders': orders, 'equity': state.get('equity'),
            'residual_qty': state.get('live_qty'), 'risk_error': state.get('risk_error')}


def intraday_check(state, paths: Paths, account=None) -> dict:
    """Exchange-only guard; caller holds account_lock, never needs market/models."""
    try:
        acct = account or make_account(state)
        acct.state = state
        from download import SYMBOLS
        if acct.universe is None:
            acct.universe = set(SYMBOLS)
        equity = acct.strategy_equity(paths)
        # Compare against the prior quantity before replacing its snapshot.
        acct.check_unexpected(paths)
        record_live_snapshot(state, acct, equity)
        peak = state['peak_equity']
        state['risk_error'] = None
        latched = state['status'] in ('liquidating', 'killed')
        ks = risk.check_drawdown_kill_switch(equity, peak, latched, CONFIG['kill_drawdown'])
        if ks['active']:
            if not latched:
                alert(f"盘中熔断：权益 {equity:.2f}，峰值 {peak:.2f}，回撤 {ks['drawdown']:.1%}", paths)
                state['liquidation_destination'] = 'killed'
            if not state['live_qty']:
                state.update(status=state.get('liquidation_destination', 'killed'), positions={}, prev_target={})
                save_state(state, paths)
                if not latched:
                    record_positions(paths, pd.Timestamp.now(tz="UTC").tz_localize(None), {}, "kill_switch")
                return {'status': state['status'], 'equity': equity}
            return continue_liquidation(state, paths, acct)
        save_state(state, paths)
        return {'status': 'no_new_decision', 'equity': equity}
    except Exception as exc:
        state['risk_error'] = type(exc).__name__
        save_state(state, paths)
        alert(f"账户风控查询失败（{type(exc).__name__}），本次禁止新订单", paths)
        return {'status': 'risk_error', 'error': type(exc).__name__}


@account_command
def cmd_risk(a, paths: Paths, account=None):
    state = load_state(paths)
    if state['mode'] != 'live' or state['status'] == 'off' or getattr(a, 'dry_run', False):
        return {'status': state['status']}
    return intraday_check(state, paths, account)


def cmd_run(a, paths: Paths, now=None, market=None, account=None, scorer=None) -> dict:
    state = load_state(paths)
    dry = state.get('mode') == 'live' and getattr(a, 'dry_run', False)
    if state.get('mode') == 'live' and state['status'] != 'off' and not dry:
        guard = cmd_risk(a, paths, account)
        if guard['status'] != 'no_new_decision':
            return guard
        state = load_state(paths)
    if state["status"] != "on":
        log(f"策略{'已下线' if state['status'] == 'off' else '熔断中（python nn_ew_live.py reset-kill-switch 复位）'}，不交易",
            paths)
        return {"status": state["status"]}
    supplied_now = now
    prepared_epoch = int(state.get('control_epoch') or 0)
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    expected = expected_decision_time(now)
    if state.get("last_decision_time") and pd.Timestamp(state["last_decision_time"]) >= expected:
        return {"status": "no_new_decision"}                   # 每小时调用时大多数情况在这里退出，不碰数据
    # Slow market work and model preparation never hold the account/order lease.
    refresh_data(a.skip_update)
    m = market or build_market(Path(a.data_dir), allow_gaps=a.allow_gaps)
    stale = risk.check_staleness(m.index[-1], now)
    last_dec = Ensemble(m, budget={}).decision_bars(None, None, include_open=True)[-1]
    if m.index[last_dec] < expected or stale["stale"]:
        log(f"数据过期：最新 K 线 {m.index[-1]}，决策 K 线 {m.index[last_dec]} 早于应有的 {expected}，本次不下单", paths)
        if now - expected > pd.Timedelta(hours=CONFIG['stale_alert_hours']):
            alert(f"已经 {(now - expected).total_seconds() / 3600:.0f} 小时没能决策（数据过期），请检查数据更新", paths)
        return {"status": "stale_data"}
    acct = account or make_account(state, getattr(a, 'dry_run', False))
    ok, freeze = check_data(m, last_dec, state, acct, paths)
    if not ok:
        if now - expected > pd.Timedelta(hours=CONFIG['stale_alert_hours']):
            alert(f"已经 {(now - expected).total_seconds() / 3600:.0f} 小时没能决策（个别币数据缺失），请检查数据更新", paths)
        return {"status": "incomplete_data"}
    sc = scorer or model_scorer(paths, a.workers)
    scores = sc(m, last_dec)  # Includes first-model preparation, outside account_lock.
    if state.get("mode") == "live" and getattr(a, 'dry_run', False):
        # 演练只算订单：状态拷一份、记录写到 dry_run/ 下，不能把没下的单记成已成交（否则今天的真决策会被跳过）
        log("实盘演练（--dry-run）：只读账户、算订单，不下单，也不改状态", paths)
        st = json.loads(json.dumps(state))
        acct.state, acct.dry_run = st, True
        return decide(st, m, Paths(paths.root / "dry_run"), a.workers, now, acct,
                      scorer=lambda *_: scores, t=last_dec, freeze=freeze)
    with account_lock(paths):
        # A guard/off command may have changed the account during market/model work.
        state = load_state(paths)
        if int(state.get('control_epoch') or 0) != prepared_epoch:
            return {'status': 'account_changed'}
        if state['mode'] == 'live' and state['status'] != 'off':
            guard = intraday_check(state, paths, acct)
            if guard['status'] != 'no_new_decision':
                return guard
        if state['status'] != 'on':
            return {'status': state['status']}
        if state.get('last_decision_time') and pd.Timestamp(state['last_decision_time']) >= m.index[last_dec]:
            return {'status': 'no_new_decision'}
        final_now = pd.Timestamp.now(tz='UTC') if supplied_now is None else now
        if (m.index[last_dec] < expected_decision_time(final_now)
                or risk.check_staleness(m.index[-1], final_now)['stale']):
            return {'status': 'stale_data'}
        res = decide(state, m, paths, a.workers, final_now, acct,
                     scorer=lambda *_: scores, t=last_dec, freeze=freeze)
    pending = getattr(sc, "pending_refit", None)
    if pending is not None and res['status'] == 'ok':           # Training does not hold account_lock.
        log(f"决策用的是上一期模型；现在训练重训时点 {pending:%Y-%m-%d} 的新模型，明天起用", paths)
        from xs_features import build_panel
        p = build_panel(m)
        ensure_models(m, p, pending, paths, a.workers)
    return res


def setup_live(state, acct, a, paths: Paths, prev_capital=None) -> None:
    """实盘上线前：本策略币池里必须是空仓（否则这些仓位的盈亏会混进策略权益）；
    之前 off --keep 留下的本策略仓位可以接着管，权益记账也接着算。新上线时权益 = capital，income 流水从现在起算"""
    from download import SYMBOLS
    acct.universe = set(SYMBOLS)
    held = {s: v["qty"] for s, v in acct.c.positions().items() if s in acct.universe}
    resume = bool(state.get("live_qty")) and set(held) <= set(state["live_qty"])
    if held and not resume:
        msg = (f"账户里本策略币池的币已有持仓：{', '.join(sorted(held))}。实盘要求这些币空仓上线"
               f"（建议用专门的子账户），先手动平掉再 on")
        if a.dry_run:
            log("注意：" + msg, paths)
        else:
            raise SystemExit(msg)
    if resume:
        if prev_capital is not None and float(prev_capital) != float(a.capital):
            # 接着记账时权益 = capital + 累计盈亏，换 capital 会让权益跳变（调小会立刻触发熔断清仓）
            raise SystemExit(f"接着管理 off --keep 留下的仓位时 --capital 必须和上次一样（上次 {prev_capital:g}）；"
                             f"要换资金，先 off（平仓）再用新的 --capital 上线")
        log(f"接着管理 off --keep 留下的 {len(held)} 个仓位，权益记账接着算", paths)
        return
    state.update(equity=float(a.capital), peak_equity=float(a.capital), live_pnl=0.0,
                 income_cursor_ms=int(time.time() * 1000), income_ids_at_cursor=[], live_qty={},
                 positions={}, prev_target={}, last_decision_time=None, last_decision_bar_time=None)
    acct.account_equity = acct.c.equity()
    if acct.account_equity < a.capital:
        log(f"注意：账户保证金 {acct.account_equity:.2f} USDT 少于 --capital {a.capital}，下单按账户实际资金算", paths)


@account_command
def activate(a, paths: Paths, **kw) -> dict:
    state = load_state(paths)
    if a.mode == "live" and not a.dry_run and a.confirm != CONFIRM_WORD:
        raise SystemExit(f"实盘会真的在币安下单，确认的话加 --confirm {CONFIRM_WORD}（或先用 --dry-run 看看会下哪些单）")
    if a.mode == "live" and not (a.capital and a.capital > 0):
        raise SystemExit("实盘必须用 --capital 指定本策略的资金（USDT）：权益、熔断和下单都按这笔资金算，不看整个账户")
    on_preset = (state.get("config") or {}).get("preset", "tft2")
    if state["status"] == "on" and (state["mode"] != a.mode or on_preset != a.preset):
        raise SystemExit(f"现在以 {state['mode']} / {on_preset} 在线；先 off 再换成 {a.mode} / {a.preset}")
    if state["status"] == "on":
        log(f"已经在线（{a.mode} / {a.preset}）", paths)
    elif state["status"] in ("killed", "liquidating"):
        raise SystemExit("熔断中：先 python nn_ew_live.py reset-kill-switch")
    else:
        prev_capital = state.get("capital") if state.get("mode") == "live" else None
        if a.mode != state.get("mode") or a.reset_paper:
            state.update(positions={}, prev_target={}, equity=1.0, peak_equity=1.0, pending_cost=0.0,
                         equity_pre_cost=None, last_decision_time=None, last_decision_bar_time=None)
        state.update(mode=a.mode, testnet=a.testnet, capital=a.capital,
                     config={**CONFIG, 'preset': a.preset, 'weights': PRESETS[a.preset]},
                     started_at=datetime.now(timezone.utc).isoformat(), stopped_at=None,
                     control_epoch=int(state.get('control_epoch') or 0) + 1)
        state["peak_equity"] = state.get("equity")             # 上线时峰值从当前权益起算
        if a.mode == "live":
            acct = kw.get('account') or make_account(state, a.dry_run)
            setup_live(state, acct, a, paths, prev_capital)
            kw['account'] = acct
        if a.mode == "live" and a.dry_run:
            log("实盘演练（--dry-run）：只读账户、算订单，不下单，也不改状态", paths)
            st = dict(state, status="on", last_decision_time=None, prev_target={})
            acct.state, acct.dry_run = st, True
            return {'status': 'dry_run_ready', 'state': st, 'account': acct}
        state["status"] = "on"
        save_state(state, paths)
        ledger(paths, "on", state)
        log(f"上线：{'实盘' if a.mode == 'live' else '模拟盘'}" + (f"，资金上限 {a.capital} USDT" if a.capital else ""),
            paths)
    return {"status": "on"}


def cmd_on(a, paths: Paths, **kw) -> dict:
    ready = activate(a, paths, **kw)
    if ready['status'] == 'dry_run_ready':
        m = kw.get('market') or build_market(Path(a.data_dir), allow_gaps=a.allow_gaps)
        return decide(ready['state'], m, Paths(paths.root / 'dry_run'), a.workers,
                      account=ready['account'], scorer=kw.get('scorer'))
    return ready if a.no_run else cmd_run(a, paths, **kw)


def cmd_off(a, paths: Paths, market=None, account=None) -> dict:
    if getattr(a, 'dry_run', False):
        return stop_account(a, paths, market, account)
    with account_lock(paths):
        return stop_account(a, paths, market, account)


def stop_account(a, paths: Paths, market=None, account=None) -> dict:
    state = load_state(paths)
    if state['status'] in ('liquidating', 'killed') and a.keep:
        raise SystemExit('清仓尚未确认，不能用 off --keep 取消；继续 run 或 risk-check')
    if state["status"] == "off":
        log("已经是下线状态", paths)
        return {"status": "off"}
    if getattr(a, 'dry_run', False):                           # 演练下线：只看会下哪些平仓单，不下单、不改状态
        if state.get("mode") != "live" or a.keep:
            log("--dry-run 下线演练只对实盘平仓有意义，什么都没做", paths)
            return {"status": state["status"]}
        refresh_data(a.skip_update)
        m = market or build_market(Path(a.data_dir), allow_gaps=True)
        st = json.loads(json.dumps(state))
        acct = account or make_account(st, dry_run=True)
        acct.dry_run = True
        log("实盘下线演练（--dry-run）：只算平仓单，不下单，也不改状态", paths)
        return decide(st, m, Paths(paths.root / "dry_run"), a.workers, account=acct, flatten=True, reason="off")
    state['control_epoch'] = int(state.get('control_epoch') or 0) + 1
    save_state(state, paths)
    if state.get('mode') == 'live' and not a.keep:
        acct = account or make_account(state)
        acct.state = state
        if acct.universe is None:
            from download import SYMBOLS
            acct.universe = set(SYMBOLS)
        destination = state.get('liquidation_destination', 'killed') if state['status'] in ('liquidating', 'killed') else 'off'
        return continue_liquidation(state, paths, acct, destination)
    res = {"status": "off"}
    has_pos = any(abs(v) > 1e-10 for v in (state.get("positions") or {}).values()) or state.get("mode") == "live"
    if not a.keep and has_pos:
        refresh_data(a.skip_update)
        m = market or build_market(Path(a.data_dir), allow_gaps=True)
        res = decide(state, m, paths, a.workers, account=account or make_account(state), flatten=True, reason="off")
    state = load_state(paths)
    state.update(status="off", stopped_at=datetime.now(timezone.utc).isoformat(), prev_target={})
    save_state(state, paths)
    ledger(paths, "off_keep" if a.keep else "off_done", state)
    log("下线" + ("（保留现有仓位，不再调仓）" if a.keep else "：本策略仓位已清空"), paths)
    return {**res, "status": "off"}


@account_command
def cmd_reset(a, paths: Paths, account=None) -> dict:
    state = load_state(paths)
    if getattr(a, 'dry_run', False):
        return {'status': state['status'], 'dry_run': True}
    if state['status'] == 'liquidating':
        raise SystemExit('仍在清仓，确认零持仓前不能复位')
    if state["status"] != "killed":
        log("没有处在熔断状态", paths)
        return {"status": state["status"]}
    if state.get('mode') == 'live':
        # Also covers old killed states which used to hide remaining inventory.
        guard = intraday_check(state, paths, account)
        if guard['status'] != 'killed' or state.get('risk_error') or state.get('live_qty'):
            raise SystemExit('账户未确认空仓，不能复位')
    state.update(status="on", peak_equity=state.get("equity"),
                 control_epoch=int(state.get('control_epoch') or 0) + 1)
    save_state(state, paths)
    ledger(paths, "reset_kill_switch", state)
    log("熔断已复位，下一个决策点重新建仓", paths)
    return {"status": "on"}


def cmd_status(a, paths: Paths) -> dict:
    if getattr(a, 'json', False):
        import nn_ew_ops
        snap = nn_ew_ops.snapshot(paths, Path(a.data_dir))
        print(json.dumps(snap, ensure_ascii=False, indent=2, default=str))
        return snap
    state = load_state(paths)
    eq, pk = float(state.get("equity") or 1), float(state.get("peak_equity") or 1)
    pos = pd.Series(state.get("positions") or {}, dtype=float).sort_values()
    name = {"on": "在线", "off": "已下线", "killed": "熔断中", "liquidating": "清仓未完成"}[state["status"]]
    print(f"状态：{name}（{'实盘' if state['mode'] == 'live' else '模拟盘'}，"
          f"权重 {(state.get('config') or {}).get('preset', 'tft2')}"
          f"{'，测试网' if state.get('testnet') else ''}）  上线于 {state.get('started_at')}")
    print(f"最近决策：{state.get('last_decision_time')}   权益 {eq:.4f}   峰值 {pk:.4f}   回撤 {eq / pk - 1:.2%}"
          f"（{CONFIG['kill_drawdown']:.0%} 熔断）")
    if state["mode"] == "live":
        print(f"实盘资金 {state.get('capital')} USDT（权益单位 USDT），上线以来已实现盈亏 + 资金费 + 手续费 "
              f"{float(state.get('live_pnl') or 0):+.2f}；告警见 {paths.root / 'alerts.log'}")
        print(f"交易所最近确认数量：{state.get('live_qty')}；风控查询异常：{state.get('risk_error')}")
    print(f"持仓 {len(pos)} 个币，总杠杆 {pos.abs().sum():.2f}，净敞口 {pos.sum():+.2f}")
    if len(pos):
        print(pd.concat([pos.head(5), pos.tail(5)]).drop_duplicates().round(4).to_string())
    return state


def cmd_health(a, paths: Paths) -> dict:
    import nn_ew_ops
    h = nn_ew_ops.health(paths, Path(a.data_dir))
    if getattr(a, 'json', False):
        print(json.dumps(h, ensure_ascii=False, indent=2))
    else:
        nn_ew_ops.print_health(h)
    return h


def cmd_train(a, paths: Paths) -> None:
    from xs_features import build_panel
    refresh_data(a.skip_update)
    m = build_market(Path(a.data_dir), allow_gaps=a.allow_gaps)
    p = build_panel(m)
    ensure_models(m, p, refit_for(m.index[-1]), paths, a.workers)


def cmd_report(a, paths: Paths) -> Optional[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not paths.ledger.exists():
        print("还没有记录")
        return None
    lg = pd.read_csv(paths.ledger)
    lg = lg[lg['equity'].notna()].copy()
    lg['t'] = pd.to_datetime(lg['logged_at'])
    eq = lg['equity'].astype(float).values
    dd = eq / np.maximum.accumulate(eq) - 1
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    ax[0].plot(lg['t'], eq, color='#2a6fdb')
    ax[0].set_ylabel('equity')
    ax[0].set_title('nn_ew live/paper equity')
    ax[1].fill_between(lg['t'], dd * 100, 0, color='#d9534f', alpha=0.5)
    ax[1].axhline(-CONFIG['kill_drawdown'] * 100, color='k', ls='--', lw=0.8)
    ax[1].set_ylabel('drawdown %')
    fig.tight_layout()
    out = paths.root / "equity.png"
    fig.savefig(out, dpi=120)
    print(out)
    return out


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["on", "off", "run", "risk-check", "status", "reset-kill-switch", "train", "report",
                                    "health"])
    ap.add_argument("--mode", choices=["paper", "live"], default="paper")
    ap.add_argument("--preset", choices=list(PRESETS), default="tft2", help="组合权重：tft2（TFT 2 倍，默认）或 ew（纯等权）")
    ap.add_argument("--confirm", default="", help=f"实盘上线要写 {CONFIRM_WORD}")
    ap.add_argument("--dry-run", action="store_true", help="实盘演练：读账户、算订单，不下单")
    ap.add_argument("--testnet", action="store_true", help="实盘模式改用币安合约测试网")
    ap.add_argument("--capital", type=float, default=None, help="实盘最多用多少 USDT 做基数（默认账户全部保证金）")
    ap.add_argument("--keep", action="store_true", help="off 时不平仓")
    ap.add_argument("--no-run", action="store_true", help="on 之后不立刻运行")
    ap.add_argument("--reset-paper", action="store_true", help="on 时模拟盘权益重新从 1 开始")
    ap.add_argument("--skip-update", action="store_true", help="不先刷新 data_live/")
    ap.add_argument("--allow-gaps", action="store_true")
    ap.add_argument("--data-dir", default=str(LIVE_DATA_DIR))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--json", action="store_true", help="status / health 输出 JSON")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    paths = Paths(Path(a.out))
    fn = {"on": cmd_on, "off": cmd_off, "run": cmd_run, "status": cmd_status, "reset-kill-switch": cmd_reset,
          "train": cmd_train, "report": cmd_report, "risk-check": cmd_risk, "health": cmd_health}[a.cmd]
    if a.cmd == "health":
        h = fn(a, paths)
        if h["level"] == "error":
            raise SystemExit(1)
        return h
    if a.cmd in ("status", "report"):
        return fn(a, paths)
    try:
        return dispatch(a, paths, fn)
    except AccountBusy:
        return {'status': 'account_busy'}


def dispatch(a, paths, fn):
    # Stop/reset/guard need only the short account lease, never the model pipeline.
    if a.cmd in ('risk-check', 'off', 'reset-kill-switch'):
        return fn(a, paths)
    import fcntl
    paths.root.mkdir(parents=True, exist_ok=True)
    with open(paths.root / ".lock", "w") as lock:
        try:                                     # Serialize data/model preparation, not account protection.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if a.cmd == "run":
                checked = cmd_risk(a, paths)
                if checked['status'] in ('liquidating', 'killed', 'risk_error'):
                    return checked
                return {'status': 'busy', 'account_guard': checked['status']}
            raise SystemExit("另一个 nn_ew_live 进程正在运行（可能在训练模型），等它结束再试")
        try:
            return fn(a, paths)
        except AccountBusy:
            raise
        except (SystemExit, Exception) as e:
            # on / run 在线时被拦下（例如数据缺口没补）不能只打一行字就退出：后台跑时没人看得到
            msg = e.code if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
            if a.cmd in ("on", "run") and isinstance(msg, str) and msg and load_state(paths)["status"] == "on":
                alert(f"{a.cmd} 没能完成：{msg.splitlines()[0]}", paths)
            raise


if __name__ == "__main__":
    main()
