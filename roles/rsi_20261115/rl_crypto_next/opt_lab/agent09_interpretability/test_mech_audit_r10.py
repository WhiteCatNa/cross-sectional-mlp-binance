"""Unit Tests for Opt-09 Round 10 Drawdown Autopsy & Crisis-Alpha Engine (`mech_audit_r10.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r10 import (
    extract_drawdown_episodes,
)


def test_extract_drawdown_episodes_exact_known_curve() -> None:
    # Construct deterministic 4h return series with exact -5% drawdown followed by recovery, then -2% unrecovered
    ts = pd.date_range('2024-01-01', periods=60, freq='4h')
    r = np.zeros(60, dtype=np.float64)
    r[0:10] = 0.005       # rally to peak at bar 9
    r[10] = -0.05         # -5.0% single-bar drawdown
    r[11:25] = 0.005      # recovers above peak
    r[40] = -0.02         # -2.0% drawdown, stays underwater to end

    eps, stats = extract_drawdown_episodes(r, ts, top_k=5, min_depth_pct=0.5)
    assert len(eps) == 2
    assert abs(eps[0]['depth_pct'] - (-5.0)) < 0.05
    assert eps[0]['recovered'] is True
    assert abs(eps[1]['depth_pct'] - (-2.0)) < 0.05
    assert eps[1]['recovered'] is False
    assert abs(stats['mdd_pct'] - (-5.0)) < 0.05
    assert stats['n_episodes_gt_1pct'] == 2
    assert stats['ulcer_index_pct'] > 0.0
    assert stats['daily_cvar99_pct'] <= stats['daily_cvar95_pct'] <= 0.0
