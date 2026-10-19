"""Pure risk-control functions for the paper-trading runner (paper_trade.py).

Everything here is a pure function: no I/O, no network, no exchange calls, no
mutable module state. Every function takes plain numbers / numpy arrays and
returns plain numbers / numpy arrays (or a small dict of them), so each rule
can be unit-tested in isolation and composed freely by the caller.

These are an EXTRA, defense-in-depth safety layer applied to the weights that
``ensemble_strategy.Ensemble`` already produced (which itself enforces
``max_net`` / ``max_gross`` / the tiered-cost / eligibility rules) -- the
checks here exist to catch configuration drift, a stale data feed, or a bug
upstream, not to replace the strategy's own risk budget.

Rules implemented (see the docstring of each function for the exact formula):
  - data staleness            -> check_staleness
  - drawdown kill-switch      -> check_drawdown_kill_switch (manual-reset latch)
  - per-coin cap              -> cap_per_coin
  - gross cap                 -> cap_gross
  - net cap                   -> cap_net (mirrors ensemble_strategy.Ensemble.cap_net)
  - "gross > 2x typical" sanity check -> sanity_check_gross
"""
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Defaults. All are plain module-level constants so paper_trade.py has exactly
# one place to look them up; every function also accepts an explicit override.
# ---------------------------------------------------------------------------
STALENESS_MAX_HOURS = 12.0          # last bar older than this -> no new orders (update_data fills recent bars via REST, so the last closed bar is at most ~8h old)
# 熔断只在每天决策时按收盘权益检查，两次检查之间还会继续亏；阈值若等于用户 10% 的回撤上限，实际回撤必然超过 10%
# （issue #19）。提前 2 个百分点触发，给日内和平仓成本留余地
DRAWDOWN_KILL_THRESHOLD = 0.08      # live drawdown from peak equity -> force flat until manual reset
PER_COIN_CAP = 0.20                 # |weight| per symbol
SANITY_GROSS_MULTIPLE = 2.0         # reject targets whose gross exceeds this multiple of the backtest's typical gross


# ---------------------------------------------------------------------------
# 1. Data staleness
# ---------------------------------------------------------------------------
def _naive_utc(ts):
    """Normalize to a tz-naive (UTC-wall-clock) Timestamp, matching the
    convention every market timestamp in this project already uses
    (``pd.to_datetime(..., unit='ms')`` in universe.py / update_data.py's own
    ``pd.Timestamp.now('UTC').tz_localize(None)``). Accepting either a naive
    or a tz-aware input here means callers never have to think about it."""
    import pandas as pd
    ts = pd.Timestamp(ts)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def check_staleness(last_bar_time, now, max_hours: float = STALENESS_MAX_HOURS) -> dict:
    """``last_bar_time`` / ``now`` are anything ``pandas.Timestamp(...)`` accepts
    (a pandas/py datetime, ISO string, ...), naive or tz-aware. Returns
    ``{'stale': bool, 'age_hours': float}``; ``stale=True`` means: do not place
    new orders this run (the data feed is not fresh enough to trust)."""
    last_bar_time, now = _naive_utc(last_bar_time), _naive_utc(now)
    age_hours = (now - last_bar_time).total_seconds() / 3600.0
    return {"stale": age_hours > max_hours, "age_hours": age_hours}


# ---------------------------------------------------------------------------
# 2. Drawdown kill-switch (manual-reset latch)
# ---------------------------------------------------------------------------
def check_drawdown_kill_switch(equity: float, peak_equity: float, currently_active: bool,
                                threshold: float = DRAWDOWN_KILL_THRESHOLD) -> dict:
    """Once the live drawdown from the peak equity breaches ``threshold``, the
    switch LATCHES active: it stays ``True`` (stay flat) on every subsequent
    call regardless of the drawdown recovering, until the CALLER passes
    ``currently_active=False`` (i.e. an operator has manually reset it in the
    state file). This makes the function pure/stateless: the "memory" of the
    latch lives entirely in the state the caller threads back in.

    Returns ``{'active': bool, 'drawdown': float}``; when ``active`` is True,
    the caller must force the target portfolio flat (all-zero weights).
    """
    drawdown = (equity / peak_equity - 1.0) if peak_equity > 0 else 0.0
    active = True if currently_active else (drawdown <= -abs(threshold))
    return {"active": active, "drawdown": drawdown}


# ---------------------------------------------------------------------------
# 3. Per-coin cap
# ---------------------------------------------------------------------------
def cap_per_coin(weights: np.ndarray, max_abs: float = PER_COIN_CAP) -> np.ndarray:
    """Clip every entry to [-max_abs, +max_abs] elementwise."""
    return np.clip(np.asarray(weights, dtype=float), -abs(max_abs), abs(max_abs))


# ---------------------------------------------------------------------------
# 4. Gross cap
# ---------------------------------------------------------------------------
def cap_gross(weights: np.ndarray, max_gross: Optional[float]) -> np.ndarray:
    """Scale the whole vector down (proportionally, preserving sign/relative
    weight) so that sum(|w|) <= max_gross. A no-op if already within bounds or
    if max_gross is None."""
    w = np.asarray(weights, dtype=float).copy()
    if max_gross is None:
        return w
    gross = np.abs(w).sum()
    if gross > max_gross > 0:
        w *= max_gross / gross
    return w


# ---------------------------------------------------------------------------
# 5. Net cap (mirrors ensemble_strategy.Ensemble.cap_net exactly, independently
#    of any Ensemble instance -- see tests/test_production_kit.py for a direct
#    equivalence check against the real Ensemble.cap_net)
# ---------------------------------------------------------------------------
def cap_net(weights: np.ndarray, max_net: Optional[float]) -> np.ndarray:
    """If net exposure sum(w) exceeds +-max_net, shrink ONLY the offending
    side (longs if net is too positive, shorts if too negative) proportionally
    until net is exactly at the cap. A no-op if already within bounds or if
    max_net is None."""
    w = np.asarray(weights, dtype=float).copy()
    if max_net is None:
        return w
    net = w.sum()
    if net > max_net:
        longs = w > 0
        s = w[longs].sum()
        if s > 0:
            w[longs] *= max(s - (net - max_net), 0.0) / s
    elif net < -max_net:
        shorts = w < 0
        s = -w[shorts].sum()
        if s > 0:
            w[shorts] *= max(s - (-net - max_net), 0.0) / s
    return w


# ---------------------------------------------------------------------------
# 6. Sanity check: reject targets whose gross is wildly larger than usual
# ---------------------------------------------------------------------------
def sanity_check_gross(weights: np.ndarray, typical_gross: float,
                        max_multiple: float = SANITY_GROSS_MULTIPLE) -> dict:
    """``typical_gross`` should be the backtest/replay's own historical average
    gross (e.g. ``df['gross'].mean()``), not a hardcoded constant, so the check
    tracks whatever configuration actually produced the reference numbers.
    Returns ``{'ok': bool, 'gross': float, 'limit': float}``; ``ok=False``
    means: refuse to submit these orders and raise an alert (this indicates a
    likely bug upstream, not a rule the strategy is expected to bump into
    during normal operation)."""
    gross = float(np.abs(np.asarray(weights, dtype=float)).sum())
    limit = float(max_multiple) * float(typical_gross)
    return {"ok": gross <= limit, "gross": gross, "limit": limit}


# ---------------------------------------------------------------------------
# Orchestrator: apply the position-level caps in one deterministic order.
# (Staleness and the kill-switch are decision-level, not position-level, so
# paper_trade.py applies those separately before ever calling this.)
# ---------------------------------------------------------------------------
def apply_position_caps(weights: np.ndarray, *, per_coin_cap: Optional[float] = PER_COIN_CAP,
                         gross_cap: Optional[float] = None, net_cap: Optional[float] = None) -> np.ndarray:
    """Per-coin cap, then gross cap, then net cap -- each a no-op if its limit
    is None. Order matters (per-coin first: it can only shrink individual
    entries, so applying gross/net afterwards still respects it apart from
    proportional rescaling, which never increases any single |weight| beyond
    what per-coin already allowed)."""
    w = cap_per_coin(weights, per_coin_cap) if per_coin_cap is not None else np.asarray(weights, dtype=float).copy()
    w = cap_gross(w, gross_cap)
    w = cap_net(w, net_cap)
    return w
