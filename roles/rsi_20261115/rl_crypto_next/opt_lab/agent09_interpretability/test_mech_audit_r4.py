"""Unit & Hard-Invariant Tests for Opt-09 Round 4 (`mech_audit_r4.py`)."""
from __future__ import annotations

import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit import _psr_and_dsr
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r4 import (
    apply_c0_heavy_side,
    exact_centered_vs_netshift_decomposition,
    project_c0_heavy_side_bar,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def test_heavy_side_c0_exact_causal_signodd_perm_and_underweight_invariance() -> None:
    rng = np.random.default_rng(404)
    T, N = 120, 16
    alive = np.ones((T, N), dtype=bool)
    alive[:20, -2:] = False
    w1 = rng.normal(0.02, 0.08, size=(T, N))
    w1[:15] = 0.0
    w1[~alive] = 0.0
    # Ensure some exact zero weights exist to verify zero-churn property
    w1[:, 0] = 0.0

    t0 = 75
    w2 = w1.copy()
    w2[t0:] = -w2[t0:] + 0.1
    perm = rng.permutation(N)

    for max_net in (0.05, 0.0):
        o1 = apply_c0_heavy_side(w1, alive, max_net=max_net)
        o2 = apply_c0_heavy_side(w2, alive, max_net=max_net)
        o_neg = apply_c0_heavy_side(-w1, alive, max_net=max_net)
        o_perm = apply_c0_heavy_side(w1[:, perm], alive[:, perm], max_net=max_net)

        assert float(np.max(np.abs(o1[:t0] - o2[:t0]))) == 0.0
        assert float(np.max(np.abs(o1 + o_neg))) < 1e-12
        assert float(np.max(np.abs(o1[:, perm] - o_perm))) < 1e-12
        assert float(np.max(np.abs(o1))) <= 0.18 + 1e-12
        assert float(np.max(np.sum(np.abs(o1), axis=1))) <= 2.0 + 1e-12
        assert float(np.max(np.abs(np.sum(o1, axis=1)))) <= max_net + 1e-10
        assert float(np.max(np.abs(o1[~alive]))) == 0.0
        assert float(np.max(np.abs(o1[:, 0]))) == 0.0  # zero-weight coins NEVER churned!

    # Explicit single-bar underweight invariance test: L=0.60, S=0.20, max_net=0.05 -> S untouched, L scaled to 0.25
    row = np.array([0.15, 0.15, 0.15, 0.15, -0.10, -0.10, 0.0, 0.0])
    al_r = np.ones(8, dtype=bool)
    p = project_c0_heavy_side_bar(row, al_r, max_net=0.05)
    assert abs(float(np.sum(p)) - 0.05) < 1e-12
    assert float(np.max(np.abs(p[4:] - row[4:]))) == 0.0  # shorts and zeros 100% untouched!


def test_exact_centered_vs_netshift_algebraic_identity() -> None:
    b = _make_synthetic_bundle(T=200, N=10, seed=19)
    rng = np.random.default_rng(21)
    w = rng.normal(0.03, 0.06, size=(200, 10))
    w[~b.alive] = 0.0
    oix = np.arange(50, 195)
    prev_ix = oix - 1
    dec = exact_centered_vs_netshift_decomposition(w, b, oix, prev_ix)
    assert dec['identity_max_err'] < 1e-14
    assert abs((dec['gross_centered_pnl_pct'] + dec['gross_netshift_pnl_pct']) - dec['gross_total_pnl_pct']) < 0.03

    # Purely centered portfolio has zero net-shift PnL
    al = b.alive
    w_cen = np.where(al, w - np.sum(w, axis=1, keepdims=True) / np.maximum(np.sum(al, axis=1, keepdims=True), 1), 0.0)
    dec_c = exact_centered_vs_netshift_decomposition(w_cen, b, oix, prev_ix)
    assert dec_c['max_abs_net'] == 0.0
    assert dec_c['gross_netshift_pnl_pct'] == 0.0


def test_dsr_monotonic_in_trial_count() -> None:
    rng = np.random.default_rng(88)
    r = rng.normal(0.001, 0.006, size=900)
    d40 = _psr_and_dsr(r, n_trials=40)['dsr_n40']
    d132 = _psr_and_dsr(r, n_trials=132)['dsr_n40']
    d266 = _psr_and_dsr(r, n_trials=266)['dsr_n40']
    assert d40 >= d132 >= d266
