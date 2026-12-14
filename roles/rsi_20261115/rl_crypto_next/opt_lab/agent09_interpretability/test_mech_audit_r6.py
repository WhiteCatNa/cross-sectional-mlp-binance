"""End-to-End Causality, Sign-Odd, and Hard C0 Tests for Opt-09 Round 6 (`mech_audit_r6.py`)."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r6 import (
    build_v17_mechanistic_blend,
    step_4h_weights_to_1h_causal,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def _make_synthetic_family_suite(T: int = 240, N: int = 10, seed: int = 606):
    b = _make_synthetic_bundle(T=T, N=N, seed=seed)
    rng = np.random.default_rng(seed + 1)
    all40 = {}
    v14_16_seeds = {}
    specs = [
        (7, 'V7_Fam1_Test'),
        (9, 'V9_Fam1_Test'),
        (13, 'V13_Fam1_Test'),
        (14, 'V14_Fam1_Test'),
        (15, 'V15_Fam1_Test'),
        (16, 'V16_Fam1_Test'),
        (16, 'V16_Fam2_Test'),
        (16, 'V16_Fam4_Test'),
    ]
    for g, name in specs:
        w = rng.normal(0.01, 0.06, size=(T, N))
        w[:30] = 0.0
        w[~b.alive] = 0.0
        all40[name] = {'gen': g, 'name': name, 'weights_4h': w}
        if g >= 14:
            sw = w[None, :, :] + rng.normal(0.0, 0.01, size=(6, T, N))
            sw[:, :30] = 0.0
            sw[:, ~b.alive] = 0.0
            v14_16_seeds[name] = (sw, w.copy())
    return b, all40, v14_16_seeds


def test_build_v17_mechanistic_blend_end_to_end_causal_signodd_and_c0() -> None:
    """End-to-end 0.00e+00 causal prefix invariance, sign-odd symmetry, and hard C0 caps."""
    b1, all1, seeds1 = _make_synthetic_family_suite(T=240, N=10, seed=606)
    b2 = copy.deepcopy(b1)
    all2 = copy.deepcopy(all1)
    seeds2 = copy.deepcopy(seeds1)

    t0 = 160
    # Corrupt ALL future market data & family weights from t0 onward
    b2.ret1[t0:] = 0.25
    b2.funding[t0:] = -0.04
    b2.vol_ref[t0:] = 0.18
    b2.v6[t0:] = 0.22
    b2.cov_shrunk[t0:] = b2.cov_shrunk[t0:] * 4.0
    for k in all2:
        all2[k]['weights_4h'][t0:] = -all2[k]['weights_4h'][t0:] + 0.09
    for k in seeds2:
        sw, vg = seeds2[k]
        sw[:, t0:] = -sw[:, t0:] + 0.09
        vg[t0:] = -vg[t0:] + 0.09

    u1, bal1 = build_v17_mechanistic_blend(b1, all1, seeds1, oos_start_idx=30)
    u2, bal2 = build_v17_mechanistic_blend(b2, all2, seeds2, oos_start_idx=30)

    # 0.00e+00 causal prefix invariance on < t0
    assert float(np.max(np.abs(u1[:t0] - u2[:t0]))) == 0.0
    assert float(np.max(np.abs(bal1[:t0] - bal2[:t0]))) == 0.0

    # Exact sign-odd equivariance under flipping ALL odd market tensors (w, ret1, funding, X_odd) -> (-w, -ret1, -funding, -X_odd)
    b_neg = copy.deepcopy(b1)
    b_neg.ret1 = -b1.ret1
    b_neg.funding = -b1.funding
    b_neg.X_odd = -b1.X_odd
    all_neg = {k: {**v, 'weights_4h': -v['weights_4h']} for k, v in all1.items()}
    seeds_neg = {k: (-sw, -vg) for k, (sw, vg) in seeds1.items()}
    u_neg, bal_neg = build_v17_mechanistic_blend(b_neg, all_neg, seeds_neg, oos_start_idx=30)
    assert float(np.max(np.abs(u1 + u_neg))) == 0.0
    assert float(np.max(np.abs(bal1 + bal_neg))) == 0.0

    # Hard C0 constraints
    for w_out in (u1, bal1):
        assert float(np.max(np.abs(w_out))) <= 0.18 + 1e-10
        assert float(np.max(np.sum(np.abs(w_out), axis=1))) <= 2.0 + 1e-10
        assert float(np.max(np.abs(np.sum(w_out, axis=1)))) <= 0.05 + 1e-10
        assert float(np.max(np.abs(w_out[~b1.alive]))) == 0.0
        assert float(np.max(np.abs(w_out[:30]))) == 0.0


def test_step_4h_to_1h_causal_prefix_invariance() -> None:
    ts_4h = pd.date_range('2024-01-01', periods=50, freq='4h')
    ts_1h = pd.date_range('2024-01-01', periods=200, freq='1h')
    rng = np.random.default_rng(12)
    w1 = rng.normal(size=(50, 4)).astype(np.float32)
    w2 = w1.copy()
    w2[25:] = 999.0

    s1 = step_4h_weights_to_1h_causal(w1, ts_4h, ts_1h)
    s2 = step_4h_weights_to_1h_causal(w2, ts_4h, ts_1h)
    # 4h bar 25 (open_time = ts_4h[25]) closes at ts_4h[25] + 4h, so first executable at ts_4h[25] + 3h!
    exec_ts = ts_4h[25] + pd.Timedelta(hours=3)
    cut_1h = int(np.searchsorted(ts_1h.as_unit('ns').asi8, exec_ts.value, side='left'))
    assert float(np.max(np.abs(s1[:cut_1h] - s2[:cut_1h]))) == 0.0
    # Verify exact zero-leakage before the first 4h bar closes (hours 0, 1, 2 must be 0.0!)
    assert float(np.max(np.abs(s1[:3]))) == 0.0
    assert np.allclose(s1[3], w1[0])
