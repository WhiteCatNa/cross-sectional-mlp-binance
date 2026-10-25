"""操作界面的图表数据（只读）：币的 K 线、本策略在这个币上的持仓与调仓点、收益分析（模拟盘 / 实盘 / 回测）

都从本地文件算：data_live/<币>_klines.csv.gz、results/nn_ew/live/ 下的 ledger.csv 和 positions.jsonl、
results/nn_ew/returns_*.csv（nn_ew_backtest.py 跑出来的回测日收益）。不联网、不改任何状态。
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results" / "nn_ew"
DAYS = 365                      # 加密货币全年交易，年化按 365 天
BACKTEST_FILES = {              # 成品口径的回测（实盘口径：每日文件数据滞后 2 天、种子 0~4，目标波动 5%）
    "tft2": "returns_实盘口径种子0~4_TFT2倍_xs_max旋钮_tv0.05_{}.csv",
    "ew": "returns_实盘口径种子0~4_等权_xs_max旋钮_tv0.05_{}.csv",
}
SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"train": "训练期", "val": "验证期", "test": "测试期"}
TIMEFRAMES = {"4h": None, "1d": "1D", "1w": "W-MON"}


# ====================================================================== K 线
def symbols(data_dir: Path) -> list:
    return sorted(f.name[:-len("_klines.csv.gz")] for f in Path(data_dir).glob("*_klines.csv.gz"))


@lru_cache(maxsize=64)
def _klines(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["open_time", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("open_time"), unit="ms")
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_klines(data_dir: Path, symbol: str) -> pd.DataFrame:
    if symbol not in symbols(data_dir):
        raise KeyError(symbol)
    f = Path(data_dir) / f"{symbol}_klines.csv.gz"
    return _klines(str(f), f.stat().st_mtime)


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    rule = TIMEFRAMES[tf]
    if rule is None:
        return df
    g = df.resample(rule, label="left", closed="left")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    return out.dropna(subset=["open"])


def position_history(live_root: Path) -> list:
    """[(决策时点, {币: 权重}), ...]，按时间排序。优先读 positions.jsonl（每次决策后追加），
    没有时退回模拟盘 orders/*.csv 里的 target_weight"""
    live_root = Path(live_root)
    out = []
    f = live_root / "positions.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                rec = json.loads(line)
                out.append((pd.Timestamp(rec["t"]), {k: float(v) for k, v in rec["w"].items()}))
            except (ValueError, KeyError, TypeError):
                continue
    else:
        for o in sorted((live_root / "orders").glob("*.csv")) if (live_root / "orders").exists() else []:
            try:
                df = pd.read_csv(o)
                t = pd.to_datetime(o.stem.split("_")[0], format="%Y%m%d%H")      # 订单文件名 = 决策 K 线时点
            except (ValueError, OSError):
                continue
            if "target_weight" not in df:
                continue
            out.append((t, {s: float(w) for s, w in zip(df["symbol"], df["target_weight"]) if abs(w) > 1e-10}))
    out.sort(key=lambda x: x[0])
    return out


def _sec(ts) -> int:
    return int(pd.Timestamp(ts).value // 10 ** 9)


def kline_payload(data_dir: Path, live_root: Path, symbol: str, tf: str = "4h", limit: int = 5000) -> dict:
    if tf not in TIMEFRAMES:
        raise ValueError(f"周期只能是 {', '.join(TIMEFRAMES)}")
    df = resample(load_klines(data_dir, symbol), tf).iloc[-limit:]
    bars = [{"time": _sec(t), "open": r.open, "high": r.high, "low": r.low, "close": r.close, "volume": r.volume}
            for t, r in zip(df.index, df.itertuples(index=False))]
    hist = position_history(live_root)
    pos, markers, prev = [], [], 0.0
    for t, w in hist:
        cur = float(w.get(symbol, 0.0))
        pos.append({"time": _sec(t), "value": cur})
        if abs(cur - prev) > 1e-6:
            markers.append({"time": _sec(t), "from": prev, "to": cur})
        prev = cur
    return {"symbol": symbol, "tf": tf, "bars": bars, "position": pos, "markers": markers}


# ====================================================================== 收益
def kpis(r: pd.Series, turnover: Optional[pd.Series] = None) -> dict:
    r = r.dropna()
    if len(r) == 0:
        return {}
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    n = len(r)
    ann = eq.iloc[-1] ** (DAYS / n) - 1
    vol = r.std(ddof=1) * np.sqrt(DAYS) if n > 1 else 0.0
    down = r[r < 0].std(ddof=1) * np.sqrt(DAYS) if (r < 0).sum() > 1 else np.nan
    mdd = float(dd.min())
    # 最长回撤持续天数：从创新高到下一次创新高
    under = (dd < 0).astype(int).values
    longest, run = 0, 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    out = {
        "start": str(r.index[0].date()), "end": str(r.index[-1].date()), "days": n,
        "total_return": float(eq.iloc[-1] - 1), "annual_return": float(ann), "annual_vol": float(vol),
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(DAYS)) if n > 1 and r.std(ddof=1) > 0 else None,
        "sortino": float(r.mean() * DAYS / down) if down and np.isfinite(down) and down > 0 else None,
        "max_drawdown": mdd, "calmar": float(ann / -mdd) if mdd < 0 else None,
        "longest_drawdown_days": int(longest),
        "win_rate": float((r > 0).sum() / max(1, (r != 0).sum())),
        "best_day": float(r.max()), "worst_day": float(r.min()),
    }
    if turnover is not None and len(turnover.dropna()):
        out["avg_daily_turnover"] = float(turnover.dropna().mean())
    return out


def monthly_table(r: pd.Series) -> list:
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    years = sorted({y for y, _ in m.index})
    rows = []
    for y in years:
        vals = [float(m.get((y, mo))) if (y, mo) in m.index else None for mo in range(1, 13)]
        ry = r[r.index.year == y]
        rows.append({"year": int(y), "months": vals, "total": float((1 + ry).prod() - 1)})
    return rows


def histogram(r: pd.Series, bins: int = 40) -> dict:
    r = r.dropna()
    if len(r) < 2:
        return {"edges": [], "counts": []}
    lim = float(np.nanpercentile(np.abs(r), 99.5)) or float(np.abs(r).max()) or 0.01
    counts, edges = np.histogram(r.clip(-lim, lim), bins=bins, range=(-lim, lim))
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def rolling(r: pd.Series, window: int) -> list:
    m, s = r.rolling(window).mean(), r.rolling(window).std(ddof=1)
    sh = (m / s * np.sqrt(DAYS)).replace([np.inf, -np.inf], np.nan)
    vol = s * np.sqrt(DAYS)
    return [{"time": _sec(t), "sharpe": float(a), "vol": float(b)}
            for t, a, b in zip(r.index, sh, vol) if pd.notna(a) and pd.notna(b)]


def btc_daily(data_dir: Path, index: pd.DatetimeIndex) -> Optional[pd.Series]:
    try:
        k = load_klines(data_dir, "BTCUSDT")
    except (KeyError, OSError, ValueError):
        return None
    c = k["close"].resample("1D").last().dropna()
    c = c.reindex(index.normalize(), method="ffill")
    if c.isna().all():
        return None
    return c.pct_change().fillna(0.0).set_axis(index)


def backtest_returns(preset: str = "tft2", root: Path = RESULTS) -> tuple:
    parts, splits = [], []
    for sp in SPLITS:
        f = Path(root) / BACKTEST_FILES[preset].format(sp)
        if not f.exists():
            continue
        df = pd.read_csv(f, parse_dates=["timestamp"]).set_index("timestamp")
        parts.append(df)
        splits.append({"name": SPLIT_NAMES[sp], "start": _sec(df.index[0]), "end": _sec(df.index[-1])})
    if not parts:
        return pd.DataFrame(columns=["net", "turnover"]), []
    df = pd.concat(parts).sort_index()
    return df[~df.index.duplicated(keep="last")], splits


def live_returns(live_root: Path) -> pd.DataFrame:
    """模拟盘 / 实盘：ledger.csv 里每次决策后的权益 -> 按天的收益（同一天多次只取最后一次）"""
    f = Path(live_root) / "ledger.csv"
    if not f.exists():
        return pd.DataFrame(columns=["net"])
    lg = pd.read_csv(f)
    lg = lg[lg["equity"].notna()].copy()
    if lg.empty:
        return pd.DataFrame(columns=["net"])
    lg["t"] = pd.to_datetime(lg["logged_at"])
    eq = lg.set_index("t")["equity"].astype(float)
    # 换模式 / 重置（权益跳回 1 或换成 USDT）会让收益失真：从最近一次 on 开始算
    ons = lg.index[lg["event"].eq("on")]
    if len(ons):
        eq = eq.loc[lg.loc[ons[-1], "t"]:]
    daily = eq.groupby(eq.index.normalize()).last()
    return pd.DataFrame({"net": daily.pct_change().dropna()})


def attribution(data_dir: Path, live_root: Path, top: int = 15) -> list:
    """按币的价格贡献：每段持有期 权重 × 这段涨跌（不含资金费和手续费），加总"""
    hist = position_history(live_root)
    if len(hist) < 2:
        return []
    contrib = {}
    for (t0, w), (t1, _) in zip(hist[:-1], hist[1:]):
        for s, wt in w.items():
            try:
                c = load_klines(data_dir, s)["close"]
            except (KeyError, OSError, ValueError):
                continue
            a, b = c.asof(t0 + pd.Timedelta(hours=4)), c.asof(t1 + pd.Timedelta(hours=4))
            if pd.notna(a) and pd.notna(b) and a > 0:
                contrib[s] = contrib.get(s, 0.0) + wt * (b / a - 1)
    rows = sorted(({"symbol": s, "contribution": v} for s, v in contrib.items()), key=lambda x: x["contribution"])
    return rows[:top] + rows[-top:] if len(rows) > 2 * top else rows


def _split_kpis(df: pd.DataFrame, s: dict) -> dict:
    d = df[(df.index >= pd.Timestamp(s["start"], unit="s")) & (df.index <= pd.Timestamp(s["end"], unit="s"))]
    return kpis(d["net"].astype(float), d["turnover"] if "turnover" in d else None)


def performance(source: str, data_dir: Path, live_root: Path, preset: str = "tft2", root: Path = RESULTS) -> dict:
    if source == "backtest":
        if preset not in BACKTEST_FILES:
            raise ValueError(f"未知权重 {preset}")
        df, splits = backtest_returns(preset, root)
        note = ("成品口径回测（数据滞后 2 天、种子 0~4、目标波动 5%，扣手续费和资金费）；训练 / 验证 / 测试期分段，"
                "测试期之后已用过多次，不再是干净的样本外")
    elif source == "live":
        df, splits = live_returns(live_root), []
        note = "模拟盘 / 实盘：ledger.csv 每天最后一次决策后的权益（从最近一次上线算起）"
    else:
        raise ValueError("source 只能是 live 或 backtest")
    if df.empty:
        return {"source": source, "note": note, "empty": True, "splits": splits}
    r = df["net"].astype(float)
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    bench = btc_daily(data_dir, r.index)
    out = {
        "source": source, "preset": preset, "note": note, "empty": False, "splits": splits,
        "equity": [{"time": _sec(t), "value": float(v)} for t, v in eq.items()],
        "drawdown": [{"time": _sec(t), "value": float(v)} for t, v in dd.items()],
        "returns": [{"time": _sec(t), "value": float(v)} for t, v in r.items()],
        "kpis": kpis(r, df["turnover"] if "turnover" in df else None),
        "kpis_by_split": {s["name"]: _split_kpis(df, s) for s in splits},
        "monthly": monthly_table(r),
        "histogram": histogram(r),
        "rolling30": rolling(r, 30), "rolling90": rolling(r, 90),
    }
    if bench is not None:
        beq = (1 + bench).cumprod()
        out["benchmark"] = {"name": "BTC 现货持有", "equity": [{"time": _sec(t), "value": float(v)}
                                                         for t, v in beq.items()],
                            "kpis": kpis(bench), "correlation": float(r.corr(bench)) if r.std() > 0 and bench.std() > 0 else None}
    if source == "live":
        out["attribution"] = attribution(data_dir, live_root)
    return out
