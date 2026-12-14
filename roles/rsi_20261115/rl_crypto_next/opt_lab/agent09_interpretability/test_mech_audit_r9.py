"""Unit & Algebraic Invariant Tests for Opt-09 Round 9 (`mech_audit_r9.py`)."""
from __future__ import annotations

import copy
import numpy as np

from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r9 import (
    build_signodd_bilinear_design,
    decompose_policy_4part_hierarchy,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.test_mech_audit import (
    _make_synthetic_bundle,
)


def test_bilinear_design_exact_sign_odd_and_zero_centered() -> None:
    b1 = _make_synthetic_bundle(T=220, N=10, seed=909)
    b_flip = copy.deepcopy(b1)
    b_flip.X_odd = -b1.X_odd
    prev_ix = np.arange(40, 200)

    O1, I1, _, _ = build_signodd_bilinear_design(b1, prev_ix)
    O2, I2, _, _ = build_signodd_bilinear_design(b_flip, prev_ix)

    assert float(np.max(np.abs(O1 + O2))) < 1e-12
    assert float(np.max(np.abs(I1 + I2))) < 1e-12
    assert float(np.max(np.abs(np.sum(O1, axis=1)))) < 1e-11
    assert float(np.max(np.abs(np.sum(I1, axis=1)))) < 1e-11


def test_4part_hierarchy_monotonicity_and_synthetic_film_recovery() -> None:
    b = _make_synthetic_bundle(T=260, N=10, seed=910)
    oix = np.arange(50, 250)
    prev_ix = oix - 1
    O_mat, I_mat, odd_names, inter_names = build_signodd_bilinear_design(b, prev_ix)

    # Synthetic pure FiLM bilinear policy: 0.4 * S_CARRY + 0.9 * (S_CARRY x E_VOL_ABS)
    w_full = np.zeros((b.ret1.shape[0], b.ret1.shape[1]), dtype=np.float64)
    idx_inter = inter_names.index('S_CARRY__x__E_VOL_ABS')
    w_full[prev_ix] = 0.04 * O_mat[:, :, 0] + 0.09 * I_mat[:, :, idx_inter]

    res = decompose_policy_4part_hierarchy(w_full, b, oix, prev_ix, O_mat, I_mat, odd_names, inter_names)
    assert res['r2_stage1_lin7_core'] <= res['r2_stage2_plus_film_interactions'] <= res['r2_stage3_all40_plus_film'] <= res['r2_stage4_plus_mdp_memory'] + 1e-4
    assert res['delta_r2_film_interactions'] > 0.50
    top1_key = next(iter(res['top_12_film_interactions_std'].keys()))
    assert top1_key == 'S_CARRY__x__E_VOL_ABS'
