"""每日模拟盘运行器（组合策略，币安 U 本位永续）

每次运行：
  1. 刷新 data_live/（导入 update_data.main()，不开子进程；--skip-update 跳过）
  2. 用生产配置（ensemble_strategy.DEFAULT_CONFIG，60 币动态币池）构建组合
  3. 在回测网格上作出最新决策（Ensemble.latest_decision）：回放全部历史决策，并在最后一个网格点 t* 上决策，
     平滑与不调仓区间的状态与连续回测完全一致
  4. 风控：数据是否跟上墙上时钟、回撤熔断（从模拟盘开始那天起算）、单币 / 总杠杆 / 净敞口上限、总杠杆合理性检查
  5. 写状态文件（JSON）和订单文件（CSV），输出都在 results/paper/

不调用任何交易所下单接口，也不需要密钥：只读取本地行情（由 update_data 通过公开接口更新）并写本地文件。
订单差额 = 本次风控后的目标 − 上一笔已确认的模拟账户持仓（再按价格与资金费漂移到本决策）。
基准不是无约束回测的 decision["positions"]（幽灵仓）。熔断或拒单之后，下一轮从账户真实持仓继续。
权益只累乘账户实际持有的权重；空仓期间不随策略涨跌。接实盘时应改为与交易所实际持仓比较。

标记规则（只处理价格。资金费缺失不在这里拒绝）：
- 本段起点收盘价有效：收益 = settle[终点] / close[起点] - 1，与回测相同。
- 退市：这一根以及数据集最后一根上，别的币仍有价格；这只币的价格没有再回来；
  到本段终点，距离最后一笔有效收盘已超过 universe.MAX_GAP 根（6 根 = 24 小时，同一个常数，不另调）。
  用 settle 上的最后成交价结算。仓位留在本轮订单里，按目标权重平掉。
- 暂时缺失，只看本次要标记到的最后一根 t_to：这一根上整段市场都没有价格（行情还没到）才拒绝。
  中间某一段的起点收盘价因为历史上的长缺口是 NaN（例如 2022-04-02 那种不会再补的 12 根洞），
  而 t_to 已经有价格时，这段的起点改用 settle 上的最后成交价，不拒绝。
  拒绝时不写订单，不推进记账检查点。连续拒绝次数写在状态文件旁边的 sidecar。
  第 4 次（超过 3 次）记 ERROR、写告警文件，并以退出码 2 结束。成功标记之后计数归零，并删除告警文件。

进程退出码（python paper_trade.py）：
- 0  正常结束。status 可以是 ok、no_new_decision、stale_data、sanity_failed，或 missing_mark（第 1–3 次拒绝）
- 2  missing_mark_alert。连续第 4 次及以后因为价格暂时缺失而拒绝标记
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config_rl as config
import risk
from download import SYMBOLS
from ensemble_strategy import DEFAULT_CONFIG, Ensemble, H, expected_decision_time
from universe import MAX_GAP, DynamicMarket

PROJECT_ROOT = Path(__file__).resolve().parent
LIVE_DATA_DIR = PROJECT_ROOT / "data_live"
OUT_DIR = config.RESULTS_DIR / "paper"
STATE_FILE = OUT_DIR / "state.json"
ORDERS_FILE = OUT_DIR / "orders.csv"
LOG_FILE = OUT_DIR / "paper_trade.log"
# 连续拒绝计数和告警都放在状态文件同一个目录，不写进 state.json，因此不会推进记账检查点。
# 默认：results/paper/missing_mark_refusals.json 与 results/paper/MISSING_MARK_ALERT.json
REFUSAL_COUNT_FILENAME = "missing_mark_refusals.json"
ALERT_FILENAME = "MISSING_MARK_ALERT.json"
MISSING_MARK_ALERT_AFTER = 3          # 第 4 次连续拒绝（超过 3）才告警
EXIT_OK = 0
EXIT_MISSING_MARK_ALERT = 2
HELD_WEIGHT_EPS = 1e-12

# 当前有价格的币里，最新一根 4h 桶资金费为 NaN 的比例超过该值，视为全市场资金费未更新。
# 预先规定为 0.5，不根据回测调参。恰好等于 0.5 仍标记，不拒绝。
FUNDING_STALE_FRACTION = 0.5


class StaleFundingError(RuntimeError):
    """全市场最新 4h 资金费桶暂时缺失。拒绝本次标记，不写权益。"""

DEFAULT_STATE = {
    "paper_start": None,            # 第一次运行的决策 K 线；回撤熔断从这里起算
    "last_decision_bar": None, "last_decision_time": None,
    "positions": {}, "target_weights": {}, "equity": 1.0, "peak_equity": 1.0,
    "kill_switch_active": False, "updated_at": None,
}


def build_market(data_dir: Path = LIVE_DATA_DIR) -> DynamicMarket:
    return DynamicMarket(SYMBOLS, data_dir=data_dir)


def build_ensemble(market: DynamicMarket, **overrides) -> Ensemble:
    """生产配置 = Ensemble 的默认参数（ensemble_strategy.DEFAULT_CONFIG）；overrides 只用于测试"""
    return Ensemble(market, **overrides)


def latest_grid_decision(ens: Ensemble) -> dict:
    """网格上的最新决策（见 Ensemble.latest_decision），附带 full_df（已完成持有期的历史决策）与网格自检"""
    d = ens.latest_decision(None)
    return {
        "t_star": d["t"], "timestamp": d["timestamp"], "weights": d["weights"], "positions": d["positions"],
        "eligible": d["eligible"], "full_df": d["history"],
        "on_grid_ok": bool(pd.Timestamp(d["timestamp"]).hour == DEFAULT_CONFIG["decision_hour"]),
    }


def load_state(path: Path = STATE_FILE) -> dict:
    if not path.exists():
        return dict(DEFAULT_STATE)
    with open(path) as f:
        state = json.load(f)
    return {**DEFAULT_STATE, **state}


def save_state(state: dict, path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, default=str)
    tmp.replace(path)  # POSIX 上是原子替换


def confirmed_weights(state: dict, symbols) -> np.ndarray:
    """上一笔已确认的模拟账户持仓（当时写下的目标权重，尚未按之后的行情漂移）。没有记录的币视为 0。"""
    held = state.get("positions") or {}
    return np.array([float(held.get(s, 0.0)) for s in symbols], dtype=float)


class MissingMarkError(RuntimeError):
    """持仓币这一段没有可用的价格。禁止把这段缺失记成 0 收益。资金费缺失不在这里拒绝。"""

    def __init__(self, message: str, coins=None, interval_start: str = "", interval_end: str = ""):
        super().__init__(message)
        self.coins = list(coins or [])
        self.interval_start = interval_start
        self.interval_end = interval_end


def _bar_stamp(ens, bar: int) -> str:
    index = getattr(ens, "index", None)
    if index is None:
        return f"bar {int(bar)}"
    return str(pd.Timestamp(index[int(bar)]))


def _symbols_of(ens):
    market = getattr(ens, "m", None)
    if market is not None and getattr(market, "symbols", None) is not None:
        return list(market.symbols)
    if getattr(ens, "symbols", None) is not None:
        return list(ens.symbols)
    return None


def _coin_names(ens, mask) -> list:
    symbols = _symbols_of(ens)
    return [symbols[i] if symbols is not None else f"#{int(i)}" for i in np.flatnonzero(mask)]


def _missing_mark_message(ens, t: int, nxt: int, bad: np.ndarray) -> MissingMarkError:
    names = _coin_names(ens, bad)
    start, end = _bar_stamp(ens, t), _bar_stamp(ens, nxt)
    return MissingMarkError(
        "WARNING: 持仓缺少可标记的价格，拒绝把缺失记为 0 收益。"
        f"币: {', '.join(names)}；区间 {start} -> {end}。"
        "整段市场在这段没有价格（暂时缺失），本段不标记；"
        "模拟盘记账检查点保持上一笔已完整标记的持仓（行情补齐后从同一检查点重算）。",
        names, start, end,
    )


def _others_priced(close: np.ndarray, bar: int, j: int) -> bool:
    """除 j 以外，至少还有一个币在 bar 上有有限收盘价。"""
    if close.shape[1] < 2:
        return False
    finite = np.isfinite(close[bar])
    finite[j] = False
    return bool(finite.any())


def _is_delisted(close: np.ndarray, j: int, t: int, nxt: int) -> bool:
    """退市，而不是行情还没到。

    其余币的数据是齐的：标记这一根上别的币有价格，数据集最后一根上也还有别的币的价格。
    这只币自己的价格没有再回来，并且到本段终点为止，距离最后一笔有效收盘已超过 MAX_GAP 根。
    用终点而不是起点来数这 6 根：日频网格上，下一段的起点可能刚好落在最后价格之后的第 6 根，
    但这一段的终点已经超过 MAX_GAP。只看起点会在每天重试同一段时永远拒绝，平仓单永远写不出来。
    """
    col = close[:, j]
    if np.isfinite(col[t]) or np.isfinite(col[t:]).any():
        return False
    if not _others_priced(close, t, j) or not _others_priced(close, close.shape[0] - 1, j):
        return False
    finite = np.flatnonzero(np.isfinite(col[:t + 1]))
    if len(finite) == 0:
        return False
    return (int(nxt) - int(finite[-1])) > MAX_GAP


def _bar_has_price(close: np.ndarray, bar: int) -> bool:
    """这一根上至少还有一个币有有限收盘价。整段市场都没有，就是行情还没到。"""
    return bool(np.isfinite(close[int(bar)]).any())


def _settle_return(ens, t: int, nxt: int, j: int):
    """起点用 settle 的最后成交价。价格不可用时返回 NaN，不填 0。"""
    start = ens.settle[t, j]
    end = ens.settle[nxt, j]
    if np.isfinite(start) and np.isfinite(end) and start != 0.0:
        return float(end / start - 1.0)
    return np.nan


def _held_price_return(ens, t: int, nxt: int, j: int, t_to: int) -> float:
    """持仓币这一段的价格收益。无法标记时返回 NaN（调用方拒绝，不填 0）。

    起点收盘价有效时与回测相同。退市仍按 _is_delisted 用 settle。
    起点收盘价是 NaN、但本次标记的终点 t_to 已经有价格时，这是历史上的缺口，
    起点改用 settle 的最后成交价。只有 t_to 本身没有价格才留成 NaN，交给调用方拒绝。
    """
    start_close = ens.close[t, j]
    end_settle = ens.settle[nxt, j]
    if np.isfinite(start_close) and np.isfinite(end_settle):
        return float(end_settle / start_close - 1.0)
    if _is_delisted(ens.close, j, t, nxt):
        return _settle_return(ens, t, nxt, j)
    if not np.isfinite(start_close) and _bar_has_price(ens.close, t_to):
        return _settle_return(ens, t, nxt, j)
    return np.nan


def _bar_label(ens, i: int) -> str:
    index = getattr(ens, "index", None)
    if index is None:
        market = getattr(ens, "m", None)
        index = getattr(market, "index", None) if market is not None else None
    if index is None:
        return f"bar {i}"
    return str(pd.Timestamp(index[i]))


def _symbol_names(ens, n: int):
    market = getattr(ens, "m", None)
    names = getattr(market, "symbols", None) if market is not None else None
    if names is None:
        names = getattr(ens, "symbols", None)
    if names is None:
        return [f"coin{j}" for j in range(n)]
    return list(names)


def latest_funding_nan_fraction(ens, t_to: int) -> float:
    """当前有成交（最新价有限）的币里，最新一根 4h 桶资金费为 NaN 的比例。

    没有这种币时返回 0（价格缺失和下架不在这里判断）。
    """
    close = np.asarray(ens.close[int(t_to)], dtype=float)
    fund = np.asarray(ens.funding[int(t_to)], dtype=float)
    live = np.isfinite(close)
    n_live = int(live.sum())
    if n_live == 0:
        return 0.0
    return float((~np.isfinite(fund[live])).sum()) / n_live


def mark_account_hold(ens, t_from, t_to, weights: np.ndarray, log_file: Optional[Path] = None):
    """把已确认权重从 t_from 的收盘漂移到 t_to 的收盘。

    返回 (漂移后权重, 权益乘数)。乘数只含这段时间账户实际持有的权重上的
    价格收益和资金费，不读回测的 full_df。权重为 0 时乘数为 1，权益不动。
    换仓成本在订单确认时另扣，因此接下来的空仓日不会因为上一笔平仓成本再动一次权益。
    两决策点之间若隔了多个调仓周期，按 H 根分段复利（中途没有再平衡）。

    价格：持仓币的起点收盘有效时，用 settle[终点] / close[起点] - 1（回测同一口径）。
    退市（见 _is_delisted）用 settle 的最后成交价结算，不把缺失填成 0。
    拒绝只发生在终点 t_to 整段市场都没有价格时（行情还没到）。中间段的起点因为
    历史上的长缺口是 NaN、而 t_to 已经有价格时，起点改用 settle 的最后成交价。
    权重为 0 的币不参与价格收益，避免 0*NaN。
    资金费只在本函数里处理（价格和下架另算）：
    - 权重为 0 的币不进入资金费点积（0 * NaN 不能把权益变成 NaN）。
    - 有价格、但仍持有、而某个 4h 桶资金费为 NaN：该桶按 0，并用 _log 打 WARNING
      （与其它模拟盘警告同一条路径，写入 log_file；run_once 传入的就是 paper_trade.log）。
    - 当前有价格的币里，最新一根 4h 桶资金费为 NaN 的比例超过 FUNDING_STALE_FRACTION
      时，视为全市场资金费未更新，抛 StaleFundingError，不返回部分标记。
    """
    w = np.asarray(weights, dtype=float).copy()
    if t_from is None or t_to is None or int(t_to) <= int(t_from):
        return w, 1.0
    multiple = 1.0
    t = int(t_from)
    t_to = int(t_to)
    frac = latest_funding_nan_fraction(ens, t_to)
    if frac > FUNDING_STALE_FRACTION:
        raise StaleFundingError(
            f"最新 4h 桶 {_bar_label(ens, t_to)} 上，有价格的币里 {frac:.3f} 资金费为 NaN，"
            f"超过 {FUNDING_STALE_FRACTION:.1f}，全市场资金费暂时缺失")
    while t < t_to:
        nxt = min(t + H, t_to)
        held = np.abs(w) > HELD_WEIGHT_EPS
        ar = np.zeros(len(w), dtype=float)
        for j in np.flatnonzero(held):
            ar[j] = _held_price_return(ens, t, nxt, j, t_to)
        bad = held & ~np.isfinite(ar)
        if np.any(bad):
            raise _missing_mark_message(ens, t, nxt, bad)
        block = np.asarray(ens.funding[t + 1:nxt + 1], dtype=float)
        if block.ndim == 1:
            block = block.reshape(1, -1)
        if block.shape[0] == 0:
            fund = np.zeros(w.shape[0], dtype=float)
        else:
            missing = held & ~np.isfinite(block).all(axis=0)
            if missing.any():
                names = _symbol_names(ens, w.shape[0])
                for j in np.flatnonzero(missing):
                    rows = np.flatnonzero(~np.isfinite(block[:, j]))
                    when = ", ".join(_bar_label(ens, t + 1 + int(r)) for r in rows)
                    _log(f"WARNING: 持仓 {names[j]} 缺少资金费，这些 4h 桶按 0 计入: {when}", log_file)
            fund = np.where(held, np.nansum(block, axis=0), 0.0)
        net = float(w @ ar - w @ fund)
        multiple *= (1.0 + net)
        w = w * (1.0 + ar) / max(1.0 + net, 1e-6)
        t = nxt
    return w, multiple


def refusal_count_path(state_path: Path, override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    return Path(state_path).parent / REFUSAL_COUNT_FILENAME


def alert_file_path(state_path: Path, override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    return Path(state_path).parent / ALERT_FILENAME


def read_refusal_count(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return int(json.load(f).get("consecutive_refusals", 0))


def write_refusal_count(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"consecutive_refusals": int(count)}, f, indent=2)
        f.write("\n")
    tmp.replace(path)


def write_missing_mark_alert(path: Path, error: Exception, count: int, last_marked_decision_time, raised_at) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "level": "ERROR",
        "status": "missing_mark_alert",
        "consecutive_refusals": int(count),
        "alert_after": MISSING_MARK_ALERT_AFTER,
        "message": str(error),
        "coins": list(getattr(error, "coins", []) or []),
        "interval_start": getattr(error, "interval_start", ""),
        "interval_end": getattr(error, "interval_end", ""),
        "last_marked_decision_time": last_marked_decision_time,
        "raised_at": raised_at,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    tmp.replace(path)


def clear_missing_mark_alert(path: Path) -> None:
    if path.exists():
        path.unlink()


def _decision_bar(market, timestamp) -> int:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    loc = market.index.get_loc(ts)
    if not isinstance(loc, (int, np.integer)):
        raise KeyError(f"决策时点 {ts} 不在行情网格上")
    return int(loc)


def build_orders(symbols, positions_before: np.ndarray, target_after: np.ndarray) -> pd.DataFrame:
    positions_before, target_after = np.asarray(positions_before, float), np.asarray(target_after, float)
    delta = target_after - positions_before
    side = np.where(delta > 1e-9, "BUY", np.where(delta < -1e-9, "SELL", "FLAT"))
    df = pd.DataFrame({"symbol": symbols, "side": side, "target_weight": target_after, "delta_weight": delta})
    keep = (df["target_weight"].abs() > 1e-6) | (df["delta_weight"].abs() > 1e-6)
    return df.loc[keep].reset_index(drop=True)


def write_orders(df: pd.DataFrame, path: Path = ORDERS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def refresh_data(skip: bool = False) -> None:
    """导入并调用 update_data.main()；临时替换 sys.argv，避免本脚本的参数被 update_data 的 argparse 误读"""
    if skip:
        return
    import update_data
    old_argv = sys.argv
    try:
        sys.argv = ["update_data.py", "--no-tradfi"]
        update_data.main()
    finally:
        sys.argv = old_argv


def _log(msg: str, log_file: Optional[Path]) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()}  {msg}"
    print(line)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a") as f:
            f.write(line + "\n")


def paper_equity(full_df: pd.DataFrame, paper_start) -> tuple:
    """把给定的净收益序列从 paper_start 起累乘。

    run_once 不用它处理回测 full_df：模拟盘权益来自 mark_account_hold，只累乘账户自己持有的权重。
    """
    if paper_start is None or full_df.empty:
        return 1.0, 1.0
    net = full_df.loc[pd.to_datetime(full_df["timestamp"]) >= pd.Timestamp(paper_start), "net"].values
    if len(net) == 0:
        return 1.0, 1.0
    eq = np.concatenate([[1.0], np.cumprod(1 + net)])
    return float(eq[-1]), float(eq.max())


def run_once(data_dir: Path = LIVE_DATA_DIR, state_path: Path = STATE_FILE, orders_path: Path = ORDERS_FILE,
             log_file: Optional[Path] = LOG_FILE, skip_update: bool = False, reset_kill_switch: bool = False,
             now: Optional[pd.Timestamp] = None, refusal_count_file: Optional[Path] = None,
             alert_file: Optional[Path] = None) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    refresh_data(skip=skip_update)

    market = build_market(data_dir)
    ens = build_ensemble(market)
    decision = latest_grid_decision(ens)
    symbols = market.symbols
    state = load_state(state_path)

    if not decision["on_grid_ok"]:
        _log(f"WARNING: 决策 K 线 {decision['timestamp']} 不在 {DEFAULT_CONFIG['decision_hour']:02d}:00 UTC 网格上", log_file)

    if reset_kill_switch and state.get("kill_switch_active"):
        # 复位同时把权益峰值重置为当前权益：熔断后空仓、权益不再变化，若保留旧峰值，回撤仍超阈值，
        # 同一次运行里会立刻再次触发，等于永久锁死（issue #12）
        _log("手动复位：清除回撤熔断，权益峰值从当前权益重新起算", log_file)
        state["kill_switch_active"] = False
        state["peak_equity"] = None
        save_state(state, state_path)

    stale = risk.check_staleness(market.index[-1], now)
    expected = expected_decision_time(now, DEFAULT_CONFIG["decision_hour"])
    _log(f"最后一根 K 线 {market.index[-1]}（{stale['age_hours']:.1f} 小时前）；决策 K 线 {decision['timestamp']}"
         f"（t*={decision['t_star']}）；按当前时间应有的决策 K 线 {expected}", log_file)

    if state.get("last_decision_time") == str(decision["timestamp"]):
        _log("自上次运行以来没有新的网格决策，不更新订单和状态", log_file)
        return {"status": "no_new_decision", "decision": decision, "stale": stale}

    if decision["timestamp"] < expected or stale["stale"]:
        _log(f"数据过期：决策 K 线 {decision['timestamp']} 早于应有的 {expected}，本次不下单（先检查 update_data）", log_file)
        return {"status": "stale_data", "decision": decision, "stale": stale}

    paper_start = state.get("paper_start") or str(decision["timestamp"])
    t_star = int(decision["t_star"])
    # 从上一笔已确认持仓漂移到本决策。拒单时不写状态，所以这里的起点仍是最后一笔成交，
    # 中间跳过的决策日按“没有再平衡、继续持有”复利，而不是重演无约束回测。
    t_from = _decision_bar(market, state["last_decision_time"]) if state.get("last_decision_time") else None
    count_path = refusal_count_path(state_path, refusal_count_file)
    alert_path = alert_file_path(state_path, alert_file)
    try:
        positions_before, hold_multiple = mark_account_hold(
            ens, t_from, t_star, confirmed_weights(state, symbols), log_file=log_file)
    except (MissingMarkError, StaleFundingError) as e:
        # 只追加 sidecar 计数（价格缺失与全市场资金费缺失共用一个连续拒绝计数）。
        # state.json 的检查点、持仓、权益保持不动，不下单。
        count = read_refusal_count(count_path) + 1
        write_refusal_count(count_path, count)
        if count > MISSING_MARK_ALERT_AFTER:
            write_missing_mark_alert(alert_path, e, count, state.get("last_decision_time"), now.isoformat())
            _log(f"ERROR: {e}", log_file)
            sys.exit(EXIT_MISSING_MARK_ALERT)
        if isinstance(e, StaleFundingError):
            _log(f"WARNING: 全市场资金费暂时缺失，拒绝标记账户：{e}", log_file)
            return {"status": "stale_funding", "decision": decision, "stale": stale,
                    "consecutive_refusals": count}
        _log(str(e), log_file)
        return {"status": "missing_mark", "decision": decision, "error": str(e),
                "consecutive_refusals": count}
    write_refusal_count(count_path, 0)
    clear_missing_mark_alert(alert_path)
    equity = float(state.get("equity") or 1.0) * hold_multiple
    peak_equity = max(float(state.get("peak_equity") or equity), equity)
    ks = risk.check_drawdown_kill_switch(equity, peak_equity, state.get("kill_switch_active", False))
    target = decision["weights"].copy()
    if ks["active"]:
        _log(f"回撤熔断已触发（模拟盘回撤 {ks['drawdown']:.1%}）：目标仓位清零，直到手动复位", log_file)
        target = np.zeros_like(target)

    # 纵深防御：平滑与不调仓区间会混入漂移后的旧仓位，净敞口可能略超上限（回测里训练集最高 0.524、验证集 0.9% 的天数超出），
    # 这里在写出订单前再按上限收紧一次
    target = risk.apply_position_caps(target, per_coin_cap=risk.PER_COIN_CAP, gross_cap=config.MAX_LEVERAGE,
                                      net_cap=DEFAULT_CONFIG["max_net"])

    full_df = decision["full_df"]
    typical_gross = float(full_df["gross"].mean()) if len(full_df) else float(np.abs(target).sum())
    sanity = risk.sanity_check_gross(target, typical_gross or 1.0)
    if not sanity["ok"]:
        _log(f"合理性检查未通过：总杠杆 {sanity['gross']:.2f} 超过 {sanity['limit']:.2f}"
             f"（历史平均 {typical_gross:.2f} 的 {risk.SANITY_GROSS_MULTIPLE} 倍），拒绝写出订单", log_file)
        # 不更新持仓、权益和决策时点：这笔单被拒绝，账户仍停在上一笔已确认持仓上。
        return {"status": "sanity_failed", "decision": decision, "sanity": sanity,
                "positions_before": positions_before}

    dw = np.abs(target - positions_before)
    cost_rate = ens.cost_rate(t_star)
    trade_cost = float(dw @ cost_rate) if np.ndim(cost_rate) else float(dw.sum() * float(cost_rate))
    equity_after = equity * (1.0 - trade_cost)
    orders = build_orders(symbols, positions_before, target)
    write_orders(orders, orders_path)
    new_state = {
        "paper_start": paper_start,
        "last_decision_bar": t_star, "last_decision_time": str(decision["timestamp"]),
        "positions": dict(zip(symbols, target.tolist())), "target_weights": dict(zip(symbols, target.tolist())),
        "equity": equity_after, "peak_equity": peak_equity, "kill_switch_active": bool(ks["active"]),
        "updated_at": now.isoformat(),
    }
    save_state(new_state, state_path)
    _log(f"写出 {len(orders)} 条订单 -> {orders_path}；模拟盘权益 {equity_after:.4f} 峰值 {peak_equity:.4f} "
         f"回撤 {ks['drawdown']:.2%}；总杠杆 {np.abs(target).sum():.2f} 净敞口 {target.sum():+.2f}", log_file)
    return {"status": "ok", "decision": decision, "orders": orders, "state": new_state,
            "positions_before": positions_before}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(LIVE_DATA_DIR), help="行情目录（默认 data_live/）")
    ap.add_argument("--state-file", default=str(STATE_FILE))
    ap.add_argument("--orders-file", default=str(ORDERS_FILE))
    ap.add_argument("--log-file", default=str(LOG_FILE))
    ap.add_argument("--skip-update", action="store_true", help="不先刷新 data_live/（调试 / 离线运行）")
    ap.add_argument("--reset-kill-switch", action="store_true", help="手动清除回撤熔断")
    ap.add_argument("--refusal-count-file", default=None,
                    help=f"连续拒绝计数 sidecar。默认与状态文件同目录的 {REFUSAL_COUNT_FILENAME}")
    ap.add_argument("--alert-file", default=None,
                    help=f"第 4 次连续拒绝写入的告警。默认与状态文件同目录的 {ALERT_FILENAME}")
    args = ap.parse_args(argv)
    return run_once(data_dir=Path(args.data_dir), state_path=Path(args.state_file),
                    orders_path=Path(args.orders_file), log_file=Path(args.log_file),
                    skip_update=args.skip_update, reset_kill_switch=args.reset_kill_switch,
                    refusal_count_file=None if args.refusal_count_file is None else Path(args.refusal_count_file),
                    alert_file=None if args.alert_file is None else Path(args.alert_file))


if __name__ == "__main__":
    main()
