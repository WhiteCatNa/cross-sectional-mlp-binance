"""Unit & Hard-Invariant Tests for Opt-09 Round 2 (`mech_audit_r2.py`)."""
from __future__ import annotations

import numpy as np

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent09_interpretability.mech_audit_r2 import (
    _pca_spectrum_metrics,
    apply_causal_ema_c0,
    apply_causal_signodd_breakout_veto,
    apply_exact_c0_zero_center,
    load_all_40_canonical_families,
)


def _synthetic_inputs(T: int = 120, N: int = 16, seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    alive = np.ones((T, N), dtype=bool)
    alive[:20, -2:] = False
    w = rng.normal(0.0, 0.10, size=(T, N))
    w[:15] = 0.0
    w[~alive] = 0.0
    mom_6 = np.tanh(rng.normal(0.0, 0.9, size=(T, N)))
    mom_6[~alive] = 0.0
    return w, mom_6, alive


def test_c0_transforms_exact_causal_prefix_invariance() -> None:
    """Corrupting bars >= t0 MUST produce 0.00e+00 diff on all bars < t0."""
    w1, m1, al1 = _synthetic_inputs(T=150, N=16, seed=1)
    w2, m2, al2 = w1.copy(), m1.copy(), al1.copy()
    t0 = 90
    w2[t0:] = -w2[t0:] + 0.12
    m2[t0:] = 0.99

    for fn_name, a, b in (
        ('exact_zc', apply_exact_c0_zero_center(w1, al1), apply_exact_c0_zero_center(w2, al2)),
        ('breakout_veto', apply_causal_signodd_breakout_veto(w1, m1, al1, tau=0.45, kappa=1.5),
         apply_causal_signodd_breakout_veto(w2, m2, al2, tau=0.45, kappa=1.5)),
        ('ema_c0', apply_causal_ema_c0(w1, al1, ema_alpha=0.35, oos_start_idx=15),
         apply_causal_ema_c0(w2, al2, ema_alpha=0.35, oos_start_idx=15)),
    ):
        diff = float(np.max(np.abs(a[:t0] - b[:t0])))
        assert diff == 0.0, f'{fn_name} leaked future info: diff={diff}'


def test_c0_transforms_exact_sign_odd_and_perm_equivariance_and_hard_c0() -> None:
    """Verify exact sign-odd symmetry, coin-permutation equivariance, and hard C0 caps."""
    w, m6, alive = _synthetic_inputs(T=120, N=16, seed=2)
    rng = np.random.default_rng(33)
    perm = rng.permutation(16)

    transforms = [
        ('exact_zc',
         apply_exact_c0_zero_center(w, alive),
         apply_exact_c0_zero_center(-w, alive),
         apply_exact_c0_zero_center(w[:, perm], alive[:, perm])),
        ('breakout_veto',
         apply_causal_signodd_breakout_veto(w, m6, alive, tau=0.40, kappa=1.5),
         apply_causal_signodd_breakout_veto(-w, -m6, alive, tau=0.40, kappa=1.5),
         apply_causal_signodd_breakout_veto(w[:, perm], m6[:, perm], alive[:, perm], tau=0.40, kappa=1.5)),
        ('ema_c0',
         apply_causal_ema_c0(w, alive, ema_alpha=0.40, oos_start_idx=15),
         apply_causal_ema_c0(-w, alive, ema_alpha=0.40, oos_start_idx=15),
         apply_causal_ema_c0(w[:, perm], alive[:, perm], ema_alpha=0.40, oos_start_idx=15)),
    ]

    for name, out, out_neg, out_perm in transforms:
        odd_err = float(np.max(np.abs(out + out_neg)))
        perm_err = float(np.max(np.abs(out[:, perm] - out_perm)))
        assert odd_err < 1e-12, f'{name} sign-odd err={odd_err}'
        assert perm_err < 1e-12, f'{name} perm err={perm_err}'

        # Hard C0 constraints
        assert float(np.max(np.abs(out))) <= 0.18 + 1e-12
        assert float(np.max(np.sum(np.abs(out), axis=1))) <= 2.0 + 1e-12
        assert float(np.max(np.abs(np.sum(out, axis=1)))) < 1e-10
        assert float(np.max(np.abs(out[~alive]))) == 0.0
        assert float(np.max(np.abs(out[:15]))) == 0.0


def test_pca_effective_rank_sanity() -> None:
    """Rank-1 matrix -> eff_rank == 1.0; orthogonal K-col matrix -> eff_rank == K."""
    rng = np.random.default_rng(7)
    base = rng.normal(size=(500, 1))
    M_rank1 = np.repeat(base, 10, axis=1)
    p1 = _pca_spectrum_metrics(M_rank1)
    assert abs(p1['participation_ratio_eff_rank'] - 1.0) < 1e-6
    assert abs(p1['shannon_entropy_eff_rank'] - 1.0) < 1e-6

    # Exactly orthonormal columns -> all eigenvalues == 1 -> eff_rank == 8
    Q, _ = np.linalg.qr(rng.normal(size=(500, 8)))
    Q = Q - np.mean(Q, axis=0, keepdims=True)
    p8 = _pca_spectrum_metrics(Q)
    assert p8['participation_ratio_eff_rank'] > 7.9
    assert p8['shannon_entropy_eff_rank'] > 7.9


def test_exact_40_canonical_families_present() -> None:
    fams = load_all_40_canonical_families(NEXT_CKPT_ROOT)
    assert len(fams) == 40
    gens = {v['gen'] for v in fams.values()}
    assert gens == set(range(7, 17))
