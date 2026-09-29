"""Synthetic-data builders for the hermetic test suite.

Everything here is pure/offline: it writes small, fully-deterministic
Binance-USDT-M-style data files (``<SYM>_klines.csv.gz`` /
``<SYM>_funding.csv.gz`` / ``<SYM>_premium.csv.gz`` / ``<SYM>_metrics4h.csv.gz``)
into a caller-supplied temp directory, matching exactly the column layout
that ``universe.DynamicMarket`` (and ``download.py`` / ``download_extra.py``)
read:

    klines:    open_time, open, high, low, close, volume, close_time,
               quote_volume, trades, taker_buy_base, taker_buy_quote, ignore
    funding:   calc_time, funding_interval_hours, last_funding_rate
    premium:   open_time, premium_open, premium_high, premium_low, premium_close
    metrics4h: open_time, oi, oi_value, top_ls_account, top_ls_position,
               global_ls, taker_ls_vol, n_obs

No test in this suite reads or writes anything under the real project's
``data/`` or ``data_live/`` directories; every DynamicMarket built here is
pointed at a ``tmp_path``-style directory.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BAR_HOURS = 4
BARS_PER_DAY = 24 // BAR_HOURS  # 6
EPOCH = pd.Timestamp(0)
MS = pd.Timedelta("1ms")


def to_ms(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index - EPOCH) // MS, dtype="int64")


def bar_index(n_days: int, start: str = "2021-01-04") -> pd.DatetimeIndex:
    """``n_days`` worth of 4h bars starting at an (arbitrary, deterministic) UTC midnight."""
    return pd.date_range(start, periods=n_days * BARS_PER_DAY, freq=f"{BAR_HOURS}h")


def deterministic_close(n: int, level: float = 100.0, drift: float = 0.0003,
                         wiggle: float = 0.03, phase: float = 0.0) -> np.ndarray:
    """Fully deterministic (no RNG) positive price path: smooth drift + bounded sinusoid.

    Using a closed-form price path (rather than a random walk) means every
    test can independently recompute the exact returns it expects.
    """
    i = np.arange(n, dtype=float)
    return level * np.exp(drift * i + wiggle * np.sin(i / 37.0 + phase))


def klines_frame(index: pd.DatetimeIndex, close, quote_volume=1e8) -> pd.DataFrame:
    n = len(index)
    close = np.broadcast_to(np.asarray(close, dtype=float), (n,)).copy()
    qv = np.broadcast_to(np.asarray(quote_volume, dtype=float), (n,)).copy()
    ms = to_ms(index)
    bar_ms = BAR_HOURS * 3600_000
    return pd.DataFrame({
        "open_time": ms, "open": close, "high": close * 1.0005, "low": close * 0.9995,
        "close": close, "volume": np.where(close > 0, qv / np.maximum(close, 1e-9), 0.0),
        "close_time": ms + bar_ms - 1, "quote_volume": qv, "trades": 100,
        "taker_buy_base": 0.0, "taker_buy_quote": 0.0, "ignore": 0,
    })


def funding_frame(calc_times, rates) -> pd.DataFrame:
    calc_times = np.asarray(calc_times, dtype="int64")
    rates = np.broadcast_to(np.asarray(rates, dtype=float), calc_times.shape)
    return pd.DataFrame({"calc_time": calc_times, "funding_interval_hours": 8,
                         "last_funding_rate": rates})


def standard_funding(index: pd.DatetimeIndex, rate=0.0, every_hours: int = 8) -> pd.DataFrame:
    """One settlement every ``every_hours`` at bars that fall on that cadence
    (e.g. every_hours=8 -> settlements every 2nd 4h bar, the common case)."""
    step = every_hours // BAR_HOURS
    sub = index[::step]
    r = rate(sub) if callable(rate) else rate
    return funding_frame(to_ms(sub), r)


def premium_frame(index: pd.DatetimeIndex, close_val=0.0, hi=None, lo=None) -> pd.DataFrame:
    n = len(index)
    close_val = np.broadcast_to(np.asarray(close_val, dtype=float), (n,))
    hi = close_val if hi is None else np.broadcast_to(np.asarray(hi, dtype=float), (n,))
    lo = close_val if lo is None else np.broadcast_to(np.asarray(lo, dtype=float), (n,))
    return pd.DataFrame({"open_time": to_ms(index), "premium_open": close_val,
                         "premium_high": hi, "premium_low": lo, "premium_close": close_val})


def metrics_frame(index: pd.DatetimeIndex, oi=1.0) -> pd.DataFrame:
    n = len(index)
    oi = np.broadcast_to(np.asarray(oi, dtype=float), (n,))
    ones = np.ones(n)
    return pd.DataFrame({"open_time": to_ms(index), "oi": oi, "oi_value": oi,
                         "top_ls_account": ones, "top_ls_position": ones,
                         "global_ls": ones, "taker_ls_vol": ones, "n_obs": 48})


def write_symbol(data_dir: Path, symbol: str, klines: pd.DataFrame, funding: pd.DataFrame = None,
                  premium: pd.DataFrame = None, metrics: pd.DataFrame = None) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    klines.to_csv(data_dir / f"{symbol}_klines.csv.gz", index=False)
    if funding is not None:
        funding.to_csv(data_dir / f"{symbol}_funding.csv.gz", index=False)
    if premium is not None:
        premium.to_csv(data_dir / f"{symbol}_premium.csv.gz", index=False)
    if metrics is not None:
        metrics.to_csv(data_dir / f"{symbol}_metrics4h.csv.gz", index=False)


def simple_symbol(data_dir: Path, symbol: str, n_days: int = 300, start: str = "2021-01-04",
                   level: float = 100.0, drift: float = 0.0003, wiggle: float = 0.03,
                   phase: float = 0.0, quote_volume=1e8, funding_rate=0.0001,
                   with_extras: bool = False) -> pd.DatetimeIndex:
    """Write one fully-eligible, always-alive symbol with N days of history. Returns its index."""
    idx = bar_index(n_days, start)
    close = deterministic_close(len(idx), level, drift, wiggle, phase)
    kl = klines_frame(idx, close, quote_volume)
    fu = standard_funding(idx, funding_rate)
    pr = premium_frame(idx, funding_rate) if with_extras else None
    me = metrics_frame(idx) if with_extras else None
    write_symbol(data_dir, symbol, kl, fu, pr, me)
    return idx
