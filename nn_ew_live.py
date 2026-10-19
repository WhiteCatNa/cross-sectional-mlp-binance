"""5 个神经网络等权：可以上线、下线的成品（默认模拟盘，实盘要明确确认）

    python nn_ew_live.py on                      # 上线（模拟盘），并立刻跑一次
    python nn_ew_live.py run                     # 每天的例行运行（launchd 每小时调一次；没有新决策时几秒就退出）
    python nn_ew_live.py status                  # 现在的状态、权益、回撤、持仓
    python nn_ew_live.py off                     # 下线：平掉本策略的全部仓位，之后 run 不再交易
    python nn_ew_live.py off --keep              # 下线但不平仓（只是暂停调仓）
    python nn_ew_live.py reset-kill-switch       # 回撤熔断后人工复位（权益峰值从当前权益重新算）
    python nn_ew_live.py train                   # 只训练当前重训时点的模型（第一次上线前可以先跑，最慢的一步）
    python nn_ew_live.py report                  # 画权益 / 回撤图 results/nn_ew/live/equity.png

    # 实盘（币安 U 本位永续，单向持仓；建议用专门的子账户）：
    export BINANCE_API_KEY=... BINANCE_API_SECRET=...
    python nn_ew_live.py on --mode live --capital 1000 --dry-run      # 先看会下哪些单，不真下
    python nn_ew_live.py on --mode live --capital 1000 --confirm 实盘  # 真下单

策略（nn_ew_backtest.py 回测过的那一个，参数见 CONFIG）：
- 5 个神经网络 STEC-TFT、TFT、ListNet(h7)、注意力 ListNet(h1)、净夏普网络(h1)，各 10 个种子取 z 分数均值；
- 每个模型各做一个多空组合（打分前 20% 做多、后 20% 做空，按 1/波动加权），缩放到单位波动后相加，
  权重默认 TFT 2、其余各 1（--preset ew 改成纯等权；换权重要先 off 再 on），
  再缩放到目标波动 5%（把 10% 最大回撤当硬线时的杠杆，见 xs_hardline.py），净敞口不超过 50%；
- 每天 04:00 UTC（北京时间 12:00）按 00:00 那根 4 小时 K 线的收盘调仓，仓位平滑 0.3、单币变化小于 0.5% 不调；
- 每年 1 月 1 日、7 月 1 日重训，只用重训时点之前已知的标签；溢价指数、持仓量等每日文件数据滞后 2 天（实盘拿得到的）。
  训练好的模型存盘（results/nn_ew/live/models/<重训时点>/），平时只做预测；
- 风控：数据过期不下单；从峰值回撤 8% 熔断（清仓并停住，直到人工复位）；单币 20%、总杠杆、净敞口上限；
  总杠杆超过回测平均的 2.5 倍拒单。

上线 / 下线：
- 状态写在 results/nn_ew/live/state.json（status = on / off / killed）。off 和 killed 时 run 什么都不做；
- 每次决策、上线、下线、熔断都追加一行到 ledger.csv（只追加，不改），每次的订单存 orders/<决策时点>.csv。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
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
)
CONFIRM_WORD = "实盘"

DEFAULT_STATE = {
    "status": "off", "mode": "paper", "testnet": False, "capital": None,
    "started_at": None, "stopped_at": None,
    "last_decision_time": None, "last_decision_bar_time": None,
    "prev_target": {}, "positions": {},
    "equity": 1.0, "peak_equity": 1.0, "pending_cost": 0.0, "equity_pre_cost": None,   # 后两个只给模拟盘记账用
    "updated_at": None, "config": None,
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
    from universe import DynamicMarket
    from xs_moo_forward import check_gaps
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
    from xs_nn_study import block, split_rows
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
    from xs_seq_study import zscore_paths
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

    def snapshot(self, ens, t: int):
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
    """实盘：持仓和权益以交易所为准。权益 = 账户保证金余额；下单用的资金 = min(权益, capital)"""
    mode = "live"

    def __init__(self, state, client=None, dry_run: bool = False):
        from binance_futures import BinanceFutures
        self.state = state
        self.c = client or BinanceFutures(testnet=bool(state.get("testnet")))
        self.dry_run = dry_run
        self.c.check_one_way_mode()

    def base(self, equity):
        cap = self.state.get("capital")
        return min(equity, float(cap)) if cap else equity

    def snapshot(self, ens, t: int):
        equity = self.c.equity()
        self.held = self.c.positions()
        self.prices = self.c.mark_prices()
        b = self.base(equity)
        w = np.array([self.held.get(s, {}).get("qty", 0.0) * self.prices.get(s, 0.0) / b if b > 0 else 0.0
                      for s in ens.m.symbols])
        return w, equity

    def execute(self, ens, t: int, before, target, equity, tag: str, paths: Paths):
        b = self.base(equity)
        strategy_syms = set(ens.m.symbols)
        held = {s: v for s, v in self.held.items() if s in strategy_syms}       # 只动本策略币池里的币
        tn = {s: float(w) * b for s, w in zip(ens.m.symbols, target) if abs(w) > 1e-9}
        orders = self.c.plan_orders(tn, held, self.prices)
        rows = []
        for k, o in enumerate(orders):
            r = dict(o)
            if "skip" not in o and not self.dry_run:
                try:
                    res = self.c.send(o, f"{tag}_{k}")
                    r.update(status=res.get("status"), executed_qty=res.get("executedQty"),
                             avg_price=res.get("avgPrice"), order_id=res.get("orderId"))
                except Exception as e:                                   # 单个币失败不影响其他币
                    r.update(status="ERROR", error=str(e)[:300])
                    log(f"下单失败 {o['symbol']}：{e}", paths)
            elif self.dry_run:
                r["status"] = "DRY_RUN"
            rows.append(r)
        df = pd.DataFrame(rows)
        if self.dry_run:
            return equity, df
        time.sleep(1)
        return self.c.equity(), df


def make_account(state, dry_run=False, client=None):
    return BinanceAccount(state, client, dry_run) if state.get("mode") == "live" else PaperAccount(state)


# ====================================================================== 主流程
def model_scorer(paths: Paths, workers: int):
    """默认打分器：(行情, t) -> {模型: [N]}。需要时先训练当前重训时点的模型"""
    def score(m, t):
        from xs_features import build_panel
        p = build_panel(m)
        ts = m.index[t]
        row = int(p.timestamps.get_loc(ts))
        refit = refit_for(ts)
        F = Yz = None
        if any(n in SEQ for n in MODELS):
            F, Yz = seq_inputs(m, p)
        ensure_models(m, p, refit, paths, workers, F, Yz)
        return predict_scores(p, row, refit, paths, F)
    return score


def decide(state, m, paths: Paths, workers: int, now=None, account=None, flatten: bool = False,
           reason: str = "decision", scorer=None, t: Optional[int] = None) -> dict:
    """在最新的决策 K 线 t*（或给定的 t）上作决策并执行。flatten=True 时目标直接为 0（下线 / 熔断）"""
    ens0 = Ensemble(m, budget={})
    if t is None:
        t = ens0.decision_bars(None, None, include_open=True)[-1]
    ts = m.index[t]
    symbols = list(m.symbols)
    account = account or make_account(state)
    if flatten:
        ens = ens0
        target = np.zeros(m.N)
    else:
        weights = (state.get("config") or {}).get("weights") or CONFIG['weights']
        ens = build_ensemble(m, (scorer or model_scorer(paths, workers))(m, t), t, weights)
    before, equity = account.snapshot(ens, t)
    peak = max(float(state.get("peak_equity") or equity), equity)
    ks = risk.check_drawdown_kill_switch(equity, peak, False, CONFIG['kill_drawdown'])
    killed = ks["active"] and not flatten
    if killed:
        log(f"回撤熔断：权益 {equity:.4f}，峰值 {peak:.4f}，回撤 {ks['drawdown']:.1%}，清仓并停住，直到人工复位", paths)
        target = np.zeros(m.N)
        flatten = True
    if not flatten:
        prev = as_vec(state.get("prev_target"), symbols) if state.get("prev_target") else None
        target, _ = ens._decide(t, prev, before)
        target = risk.apply_position_caps(target, per_coin_cap=risk.PER_COIN_CAP, gross_cap=config.MAX_LEVERAGE,
                                          net_cap=CONFIG['max_net'])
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
    log(f"{'熔断清仓' if killed else reason}：决策 {ts}，{len(orders)} 条订单；权益 {equity_after:.4f}，"
        f"回撤 {equity_after / peak - 1:.2%}；总杠杆 {np.abs(target).sum():.2f}，净敞口 {target.sum():+.2f}", paths)
    return {"status": "killed" if killed else "ok", "orders": orders, "target": target, "equity": equity_after}


def cmd_run(a, paths: Paths, now=None, market=None, account=None, scorer=None) -> dict:
    state = load_state(paths)
    if state["status"] != "on":
        log(f"策略{'已下线' if state['status'] == 'off' else '熔断中（python nn_ew_live.py reset-kill-switch 复位）'}，不交易",
            paths)
        return {"status": state["status"]}
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    expected = expected_decision_time(now)
    if state.get("last_decision_time") and pd.Timestamp(state["last_decision_time"]) >= expected:
        return {"status": "no_new_decision"}                   # 每小时调用时大多数情况在这里退出，不碰数据
    refresh_data(a.skip_update)
    m = market or build_market(Path(a.data_dir), allow_gaps=a.allow_gaps)
    stale = risk.check_staleness(m.index[-1], now)
    last_dec = Ensemble(m, budget={}).decision_bars(None, None, include_open=True)[-1]
    if m.index[last_dec] < expected or stale["stale"]:
        log(f"数据过期：最新 K 线 {m.index[-1]}，决策 K 线 {m.index[last_dec]} 早于应有的 {expected}，本次不下单", paths)
        return {"status": "stale_data"}
    acct = account or make_account(state, getattr(a, 'dry_run', False))
    return decide(state, m, paths, a.workers, now, acct, scorer=scorer)


def cmd_on(a, paths: Paths, **kw) -> dict:
    state = load_state(paths)
    if a.mode == "live" and not a.dry_run and a.confirm != CONFIRM_WORD:
        raise SystemExit(f"实盘会真的在币安下单，确认的话加 --confirm {CONFIRM_WORD}（或先用 --dry-run 看看会下哪些单）")
    on_preset = (state.get("config") or {}).get("preset", "tft2")
    if state["status"] == "on" and (state["mode"] != a.mode or on_preset != a.preset):
        raise SystemExit(f"现在以 {state['mode']} / {on_preset} 在线；先 off 再换成 {a.mode} / {a.preset}")
    if state["status"] == "on":
        log(f"已经在线（{a.mode} / {a.preset}）", paths)
    elif state["status"] == "killed":
        raise SystemExit("熔断中：先 python nn_ew_live.py reset-kill-switch")
    else:
        if a.mode != state.get("mode") or a.reset_paper:
            state.update(positions={}, prev_target={}, equity=1.0, peak_equity=1.0, pending_cost=0.0,
                         equity_pre_cost=None, last_decision_time=None, last_decision_bar_time=None)
        state.update(mode=a.mode, testnet=a.testnet, capital=a.capital,
                     config={**CONFIG, 'preset': a.preset, 'weights': PRESETS[a.preset]},
                     started_at=datetime.now(timezone.utc).isoformat(), stopped_at=None)
        state["peak_equity"] = state.get("equity")             # 上线时峰值从当前权益起算
        if a.mode == "live" and a.dry_run:
            log("实盘演练（--dry-run）：只读账户、算订单，不下单，也不改状态", paths)
            st = dict(state, status="on", last_decision_time=None, prev_target={})
            m = kw.get('market') or build_market(Path(a.data_dir), allow_gaps=a.allow_gaps)
            tmp = Paths(paths.root / "dry_run")
            return decide(st, m, tmp, a.workers, account=kw.get('account') or make_account(st, True),
                          scorer=kw.get('scorer'))
        state["status"] = "on"
        save_state(state, paths)
        ledger(paths, "on", state)
        log(f"上线：{'实盘' if a.mode == 'live' else '模拟盘'}" + (f"，资金上限 {a.capital} USDT" if a.capital else ""),
            paths)
    if a.no_run:
        return {"status": "on"}
    return cmd_run(a, paths, **kw)


def cmd_off(a, paths: Paths, market=None, account=None) -> dict:
    state = load_state(paths)
    if state["status"] == "off":
        log("已经是下线状态", paths)
        return {"status": "off"}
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


def cmd_reset(a, paths: Paths) -> dict:
    state = load_state(paths)
    if state["status"] != "killed":
        log("没有处在熔断状态", paths)
        return {"status": state["status"]}
    state.update(status="on", peak_equity=state.get("equity"))
    save_state(state, paths)
    ledger(paths, "reset_kill_switch", state)
    log("熔断已复位，下一个决策点重新建仓", paths)
    return {"status": "on"}


def cmd_status(a, paths: Paths) -> dict:
    state = load_state(paths)
    eq, pk = float(state.get("equity") or 1), float(state.get("peak_equity") or 1)
    pos = pd.Series(state.get("positions") or {}, dtype=float).sort_values()
    name = {"on": "在线", "off": "已下线", "killed": "熔断中"}[state["status"]]
    print(f"状态：{name}（{'实盘' if state['mode'] == 'live' else '模拟盘'}，"
          f"权重 {(state.get('config') or {}).get('preset', 'tft2')}"
          f"{'，测试网' if state.get('testnet') else ''}）  上线于 {state.get('started_at')}")
    print(f"最近决策：{state.get('last_decision_time')}   权益 {eq:.4f}   峰值 {pk:.4f}   回撤 {eq / pk - 1:.2%}"
          f"（{CONFIG['kill_drawdown']:.0%} 熔断）")
    print(f"持仓 {len(pos)} 个币，总杠杆 {pos.abs().sum():.2f}，净敞口 {pos.sum():+.2f}")
    if len(pos):
        print(pd.concat([pos.head(5), pos.tail(5)]).drop_duplicates().round(4).to_string())
    return state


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
    ap.add_argument("cmd", choices=["on", "off", "run", "status", "reset-kill-switch", "train", "report"])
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
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    paths = Paths(Path(a.out))
    fn = {"on": cmd_on, "off": cmd_off, "run": cmd_run, "status": cmd_status, "reset-kill-switch": cmd_reset,
          "train": cmd_train, "report": cmd_report}[a.cmd]
    if a.cmd in ("status", "report"):
        return fn(a, paths)
    import fcntl
    paths.root.mkdir(parents=True, exist_ok=True)
    with open(paths.root / ".lock", "w") as lock:
        try:                                     # 训练可能要几个小时，期间 launchd 每小时的调用直接退出，不会叠着跑
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if a.cmd == "run":
                print("上一次运行还没结束，这次跳过")
                return {"status": "busy"}
            raise SystemExit("另一个 nn_ew_live 进程正在运行（可能在训练模型），等它结束再试")
        return fn(a, paths)


if __name__ == "__main__":
    main()
