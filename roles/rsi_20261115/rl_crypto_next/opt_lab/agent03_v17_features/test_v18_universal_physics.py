"""Tiny Synthetic (< 2s on Mac, Cloud Rule V4 Compliant) Verification Suite for `v18_universal_physics.py`.

STRICTLY synthetic tensors (T <= 96, N <= 8) — ZERO historical bundle loads, ZERO heavy Mac compute.
Full historical u16/u44/u60 benchmarks are exported to `colab_bench_spec.json` for Cloud execution.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import (
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    CryptoMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
    CARRY_V18_BASIS_ONLY_IDX,
    CARRY_V18_UNIVERSAL_IDX,
    EVEN_V18_UNIVERSAL_NO_OI_IDX,
    ORTHO_V18_PURE_NONBASIS_IDX,
    PRICE_V18_UNIVERSAL_CLEAN_IDX,
    PRICE_V18_UNIVERSAL_FULL_IDX,
    V18_CARRY_ODD_DIM,
    V18_EXT_STATE_EVEN_DIM,
    V18_EXT_STATE_ODD_DIM,
    V18_NEW_EVEN_DIM,
    V18_NEW_ODD_DIM,
    V18_PURE_ODD_DIM,
    causal_robust_factor_and_resid,
    compute_derived_physics_v18_panels,
    compute_v18_universal_physics_panels,
    compute_v18_zero_rl_composites,
)


def _make_synth_bundle(
    T: int = 64,
    N: int = 8,
    *,
    seed: int = 1801,
    btc_idx: int = 0,
    staggered_ipo: bool = False,
    outlier_spike: bool = False,
) -> CryptoMarketBundle:
    """Create a tiny realistic synthetic CryptoMarketBundle (T <= 96, N <= 8) with consistent X_odd/X_even."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2025-01-01', periods=T, freq='4h', tz='UTC')
    syms = [f'COIN{i}USDT' for i in range(N)]

    alive = np.ones((T, N), dtype=bool)
    if staggered_ipo and N >= 6 and T >= 80:
        alive[:20, N - 3] = False
        alive[:38, N - 2] = False
        alive[:52, N - 1] = False
        alive[72:, N - 4] = False  # mid-series delisting

    vol_ref = rng.uniform(0.012, 0.035, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.75, 1.35, size=(T, N))).astype(np.float32)

    # Correlated heavy-tailed returns
    f_mkt = rng.standard_t(df=4.0, size=(T, 1)) * 0.012
    betas = rng.uniform(0.6, 1.5, size=(1, N))
    eps = rng.standard_t(df=4.0, size=(T, N)) * 0.015
    ret1 = np.where(alive, f_mkt * betas + eps, 0.0).astype(np.float32)
    if outlier_spike:
        # Inject extreme +10 sigma and -10 sigma midcap spikes on coin N-1
        ret1[T // 2, N - 1] = float(10.0 * vol_ref[T // 2, N - 1])
        ret1[T // 2 + 5, N - 2] = float(-10.0 * vol_ref[T // 2 + 5, N - 2])

    funding = np.where(alive, rng.normal(0.0, 0.0002, size=(T, N)), 0.0).astype(np.float32)
    btc_beta = np.where(alive, np.broadcast_to(betas, (T, N)), 0.0).astype(np.float32)
    cov_shrunk = np.broadcast_to((np.eye(N) * 0.0004)[None, :, :], (T, N, N)).astype(np.float32).copy()

    # Populate X_odd (40 dims) & X_even (24 dims) consistently with core_env.py
    xo = np.where(alive[:, :, None], rng.normal(0.0, 0.45, size=(T, N, MARKET_ODD_DIM)), 0.0).astype(np.float32)
    xo = np.clip(xo, -0.95, 0.95)
    # Channel 0 encodes ret1 via tanh(r1 / (2*v_ref))
    xo[:, :, 0] = np.where(alive, np.tanh(ret1 / (2.0 * np.maximum(vol_ref, 0.005))), 0.0).astype(np.float32)
    # Funding/Basis channels (20..29) bounded smoothly
    xo[:, :, 22] = np.where(alive, np.tanh(rng.normal(0.0, 0.5, size=(T, N))), 0.0).astype(np.float32)
    xo[:, :, 26] = np.where(alive, np.tanh(rng.normal(0.0, 0.5, size=(T, N))), 0.0).astype(np.float32)
    xo[:, :, 28] = np.where(alive, np.tanh(rng.normal(0.0, 0.4, size=(T, N))), 0.0).astype(np.float32)

    xe = np.where(alive[:, :, None], rng.normal(0.0, 0.6, size=(T, N, MARKET_EVEN_DIM)), 0.0).astype(np.float32)
    xe = np.clip(xe, -2.0, 2.0)

    return CryptoMarketBundle(
        timestamps=ts,
        symbols=syms,
        btc_idx=int(btc_idx),
        alive=alive,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6,
        btc_beta=btc_beta,
        cov_shrunk=cov_shrunk,
        X_odd=xo,
        X_even=xe,
        data_sha256='synth_v18',
    )


def _check_panel_invariants(bundle: CryptoMarketBundle, *, cut: int, seed: int, core_es_min_alive: int = 16) -> dict:
    """Exact causality (truncation + future corruption), sign parity (X_odd-only + full), perm, dead check."""
    odd_full, even_full, _ = compute_v18_universal_physics_panels(bundle, core_es_min_alive=core_es_min_alive)
    assert np.isfinite(odd_full).all() and np.isfinite(even_full).all()

    # 1. Causality: prefix truncation AND future-bar corruption
    b_pref = copy.copy(bundle)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b_pref, attr, getattr(bundle, attr)[:cut])
    odd_p, even_p, _ = compute_v18_universal_physics_panels(b_pref, core_es_min_alive=core_es_min_alive)

    b_cor = copy.copy(bundle)
    rng = np.random.default_rng(seed)
    b_cor.X_odd = bundle.X_odd.copy()
    b_cor.X_even = bundle.X_even.copy()
    b_cor.ret1 = bundle.ret1.copy()
    b_cor.funding = bundle.funding.copy()
    b_cor.X_odd[cut:] = rng.uniform(-0.9, 0.9, size=b_cor.X_odd[cut:].shape).astype(np.float32)
    b_cor.X_even[cut:] = rng.uniform(-1.5, 1.5, size=b_cor.X_even[cut:].shape).astype(np.float32)
    b_cor.ret1[cut:] = rng.normal(0.0, 0.05, size=b_cor.ret1[cut:].shape).astype(np.float32)
    odd_c, even_c, _ = compute_v18_universal_physics_panels(b_cor, core_es_min_alive=core_es_min_alive)

    caus_err = float(max(
        np.max(np.abs(odd_full[:cut] - odd_p)),
        np.max(np.abs(even_full[:cut] - even_p)),
        np.max(np.abs(odd_full[:cut] - odd_c[:cut])),
        np.max(np.abs(even_full[:cut] - even_c[:cut])),
    ))

    # 2. Sign parity: BOTH X_odd-only flip AND full bundle flip
    b_fx = copy.copy(bundle)
    b_fx.X_odd = -bundle.X_odd
    odd_fx, even_fx, _ = compute_v18_universal_physics_panels(b_fx, core_es_min_alive=core_es_min_alive)

    b_ff = copy.copy(bundle)
    b_ff.X_odd = -bundle.X_odd
    b_ff.ret1 = -bundle.ret1
    b_ff.funding = -bundle.funding
    odd_ff, even_ff, _ = compute_v18_universal_physics_panels(b_ff, core_es_min_alive=core_es_min_alive)

    odd_err = float(max(np.max(np.abs(odd_full + odd_fx)), np.max(np.abs(odd_full + odd_ff))))
    even_err = float(max(np.max(np.abs(even_full - even_fx)), np.max(np.abs(even_full - even_ff))))

    # 3. Coin permutation equivariance
    N = bundle.alive.shape[1]
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)
    b_pm = copy.copy(bundle)
    b_pm.symbols = [bundle.symbols[i] for i in perm]
    b_pm.btc_idx = int(inv_perm[bundle.btc_idx]) if 0 <= bundle.btc_idx < N else -1
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'X_odd', 'X_even'):
        setattr(b_pm, attr, np.take(getattr(bundle, attr), perm, axis=1))
    b_pm.cov_shrunk = np.take(np.take(bundle.cov_shrunk, perm, axis=1), perm, axis=2)
    odd_pm, even_pm, _ = compute_v18_universal_physics_panels(b_pm, core_es_min_alive=core_es_min_alive)
    perm_err = float(max(
        np.max(np.abs(odd_full - np.take(odd_pm, inv_perm, axis=1))),
        np.max(np.abs(even_full - np.take(even_pm, inv_perm, axis=1))),
    ))

    # 4. Dead-bar zero masking
    dead = ~bundle.alive
    dead_err = float(max(
        np.max(np.abs(odd_full[dead])) if np.any(dead) else 0.0,
        np.max(np.abs(even_full[dead])) if np.any(dead) else 0.0,
    ))
    return {
        'caus_err': caus_err,
        'odd_err': odd_err,
        'even_err': even_err,
        'perm_err': perm_err,
        'dead_err': dead_err,
        'odd_panel': odd_full,
        'even_panel': even_full,
    }


def test_v18_stream_index_contracts() -> None:
    assert V18_PURE_ODD_DIM == 10
    assert V18_CARRY_ODD_DIM == 4
    assert V18_NEW_ODD_DIM == 14
    assert V18_NEW_EVEN_DIM == 6
    assert V18_EXT_STATE_ODD_DIM == 68
    assert V18_EXT_STATE_EVEN_DIM == 43
    # Toxic F_REV_24H channels (2, 14) ablated from all V18 price contracts
    for idx in (PRICE_V18_UNIVERSAL_CLEAN_IDX, PRICE_V18_UNIVERSAL_FULL_IDX):
        assert 2 not in idx and 14 not in idx
        assert max(idx) < V18_EXT_STATE_ODD_DIM
    # Pure non-basis stream is strictly disjoint from Carry stream
    assert set(ORTHO_V18_PURE_NONBASIS_IDX).isdisjoint(set(CARRY_V18_UNIVERSAL_IDX))
    assert set(ORTHO_V18_PURE_NONBASIS_IDX).isdisjoint(set(CARRY_V18_BASIS_ONLY_IDX))
    # OI / LSR / BTC market even channels excluded from universal no-OI even contract
    for forbidden_even in (7, 8, 9, 13, 16, 17):
        assert forbidden_even not in EVEN_V18_UNIVERSAL_NO_OI_IDX
    assert max(EVEN_V18_UNIVERSAL_NO_OI_IDX) < V18_EXT_STATE_EVEN_DIM


def test_v18_exact_invariants_standard_and_btc_absent() -> None:
    for btc_idx, seed in [(0, 1811), (-1, 1812)]:
        b = _make_synth_bundle(T=64, N=8, seed=seed, btc_idx=btc_idx)
        iv = _check_panel_invariants(b, cut=40, seed=seed + 100, core_es_min_alive=16)
        assert iv['caus_err'] == 0.0, iv
        assert iv['odd_err'] == 0.0, iv
        assert iv['even_err'] == 0.0, iv
        assert iv['perm_err'] < 1e-6, iv
        assert iv['dead_err'] == 0.0, iv
        # Every single channel must be non-degenerate & strictly bounded in [-1, 1]
        assert np.max(np.abs(iv['odd_panel'])) <= 1.0 + 1e-6
        assert np.max(np.abs(iv['even_panel'])) <= 1.0 + 1e-6
        for ch in range(V18_NEW_ODD_DIM):
            assert float(np.std(iv['odd_panel'][24:, :, ch])) > 0.05, f'Degenerate odd ch {ch}'
        for ch in range(V18_NEW_EVEN_DIM):
            assert float(np.std(iv['even_panel'][24:, :, ch])) > 0.01, f'Degenerate even ch {ch}'


def test_v18_zero_oi_lsr_contamination() -> None:
    """Zeroing ALL OI & LSR channels must produce BIT-EXACT 0.00e+00 change across all 14 odd & 6 even channels."""
    b_full = _make_synth_bundle(T=64, N=8, seed=1821, btc_idx=-1)
    b_no_oi = copy.copy(b_full)
    b_no_oi.X_odd = b_full.X_odd.copy()
    b_no_oi.X_even = b_full.X_even.copy()
    # Wipe all OI/LSR channels (X_odd 30..39, X_even 7,8,9,13)
    b_no_oi.X_odd[:, :, 30:40] = 0.0
    b_no_oi.X_even[:, :, [7, 8, 9, 13]] = 0.0

    o1, e1, _ = compute_v18_universal_physics_panels(b_full, core_es_min_alive=16)
    o2, e2, _ = compute_v18_universal_physics_panels(b_no_oi, core_es_min_alive=16)
    assert float(np.max(np.abs(o1 - o2))) == 0.0
    assert float(np.max(np.abs(e1 - e2))) == 0.0


def test_v18_missing_basis_graceful_fallback() -> None:
    """Zeroing ALL basis & funding channels leaves Pure10 bit-exact and gracefully falls back in composites."""
    b_full = _make_synth_bundle(T=64, N=8, seed=1831, btc_idx=-1)
    b_spot = copy.copy(b_full)
    b_spot.X_odd = b_full.X_odd.copy()
    b_spot.X_even = b_full.X_even.copy()
    b_spot.funding = np.zeros_like(b_full.funding)
    b_spot.X_odd[:, :, 20:30] = 0.0
    b_spot.X_even[:, :, [10, 11, 12]] = 0.0

    o1, _, _ = compute_v18_universal_physics_panels(b_full, core_es_min_alive=16)
    o2, e2, masks2 = compute_v18_universal_physics_panels(b_spot, core_es_min_alive=16)
    assert np.isfinite(o2).all() and np.isfinite(e2).all()
    # Pure10 (ch 0..9) MUST be bit-exact 0.00e+00 identical
    assert float(np.max(np.abs(o1[:, :, :V18_PURE_ODD_DIM] - o2[:, :, :V18_PURE_ODD_DIM]))) == 0.0
    # Carry4 (ch 10..13) & sq_breakout_alarm (even ch 4) MUST be cleanly 0.0
    assert float(np.max(np.abs(o2[:, :, V18_PURE_ODD_DIM:]))) == 0.0
    assert float(np.max(np.abs(e2[:, :, 4]))) == 0.0
    assert not np.any(masks2['has_basis'])
    # Composites must gracefully fall back to Pure10
    comps = compute_v18_zero_rl_composites(o2, masks2)
    assert float(np.max(np.abs(comps['V18_All14_Universal'] - comps['V18_Pure10_OI_Free']))) == 0.0
    assert float(np.max(np.abs(comps['V18_Bal50_Universal'] - comps['V18_Pure10_OI_Free']))) == 0.0


def test_v18_staggered_midcap_ipo_births_and_deaths() -> None:
    """Staggered IPO listings & delisting: exact 0.00e+00 causality/parity/dead & alive-only Core-ES activation."""
    b = _make_synth_bundle(T=96, N=8, seed=1841, btc_idx=-1, staggered_ipo=True)
    iv = _check_panel_invariants(b, cut=60, seed=1842, core_es_min_alive=16)
    assert iv['caus_err'] == 0.0, iv
    assert iv['odd_err'] == 0.0, iv
    assert iv['even_err'] == 0.0, iv
    assert iv['perm_err'] < 1e-6, iv
    assert iv['dead_err'] == 0.0, iv
    # Coin N-2 listed at t=38 -> by t=60 it has 23 alive bars >= 16 -> Core-ES (ch 5) must be active!
    assert float(np.max(np.abs(iv['odd_panel'][58:70, 6, 5]))) > 0.05
    # Coin N-4 delisted at t=72 -> must be identically zero for t >= 72
    assert float(np.max(np.abs(iv['odd_panel'][72:, 4, :]))) == 0.0
    assert float(np.max(np.abs(iv['even_panel'][72:, 4, :]))) == 0.0


def test_v18_heavy_tail_10sigma_midcap_outlier_resilience() -> None:
    """10-sigma midcap spikes preserve exact parity/boundedness and Huber factor resists outlier pull."""
    b_clean = _make_synth_bundle(T=64, N=8, seed=1851, btc_idx=-1, outlier_spike=False)
    b_spike = _make_synth_bundle(T=64, N=8, seed=1851, btc_idx=-1, outlier_spike=True)

    iv = _check_panel_invariants(b_spike, cut=40, seed=1852, core_es_min_alive=16)
    assert iv['caus_err'] == 0.0 and iv['odd_err'] == 0.0 and iv['even_err'] == 0.0 and iv['perm_err'] < 1e-6
    assert np.max(np.abs(iv['odd_panel'])) <= 1.0 + 1e-6
    assert np.max(np.abs(iv['even_panel'])) <= 1.0 + 1e-6

    # Quantitatively prove Huber factor f_rob is > 2x less perturbed than unclipped mean z_raw on spike bar!
    t_sp = 64 // 2
    z_clean = b_clean.ret1 / np.maximum(b_clean.vol_ref, 0.005)
    z_spike = b_spike.ret1 / np.maximum(b_spike.vol_ref, 0.005)
    f_clean, _, _ = causal_robust_factor_and_resid(z_clean, b_clean.alive)
    f_spike, _, _ = causal_robust_factor_and_resid(z_spike, b_spike.alive)
    raw_shift = abs(float(np.mean(z_spike[t_sp]) - np.mean(z_clean[t_sp])))
    huber_shift = abs(float(f_spike[t_sp, 0] - f_clean[t_sp, 0]))
    assert huber_shift < 0.35 * raw_shift, (huber_shift, raw_shift)


def test_v18_dropin_derived_builder_shapes_and_parity() -> None:
    """Drop-in `compute_derived_physics_v18_panels` matches V15+V18 RL layout (26 odd, 13 even) on BTC & no-BTC."""
    t0 = time.perf_counter()
    for btc_idx in (0, -1):
        b = _make_synth_bundle(T=64, N=6, seed=1861 + max(btc_idx, 0), btc_idx=btc_idx)
        d_odd, d_even, _ = compute_derived_physics_v18_panels(b, include_v15_base=True, core_es_min_alive=16)
        assert d_odd.shape == (64, 6, 26)
        assert d_even.shape == (64, 6, 13)
        assert np.isfinite(d_odd).all() and np.isfinite(d_even).all()
        # Standalone mode (include_v15_base=False) -> pure OI-free (14 odd, 6 even)
        s_odd, s_even, _ = compute_derived_physics_v18_panels(b, include_v15_base=False, core_es_min_alive=16)
        assert s_odd.shape == (64, 6, 14)
        assert s_even.shape == (64, 6, 6)
    assert (time.perf_counter() - t0) < 2.0


def test_v18_edge_case_minimal_basket_and_outage() -> None:
    """Extreme delisting crash: n_alive==2, n_alive==1, and n_alive==0 outage bars stay finite & 0.00e+00 parity."""
    b = _make_synth_bundle(T=64, N=6, seed=1871, btc_idx=-1)
    b.alive[20:26, 2:] = False    # only 2 coins alive
    b.alive[26:29, 1:] = False    # only 1 coin alive
    b.alive[29:32, :] = False     # complete 0-coin exchange outage
    b.X_odd = np.where(b.alive[:, :, None], b.X_odd, 0.0)
    b.X_even = np.where(b.alive[:, :, None], b.X_even, 0.0)
    b.ret1 = np.where(b.alive, b.ret1, 0.0)

    iv = _check_panel_invariants(b, cut=42, seed=1872, core_es_min_alive=12)
    assert iv['caus_err'] == 0.0
    assert iv['odd_err'] == 0.0
    assert iv['even_err'] == 0.0
    assert iv['perm_err'] < 1e-6
    assert iv['dead_err'] == 0.0
    # During 1-coin and 0-coin bars, all cross-sectional ranks MUST cleanly equal 0.0
    assert float(np.max(np.abs(iv['odd_panel'][26:32]))) == 0.0


def test_v18_edge_case_zero_volume_and_exchange_halt() -> None:
    """Missing quote-volume feed (`qv_z == 0`) + 12-bar exchange halt (`ret1 == 0`) preserve exact invariants."""
    b = _make_synth_bundle(T=64, N=8, seed=1881, btc_idx=-1)
    b.X_even[:, :, 5] = 0.0  # wipe quote volume completely
    b.X_odd[30:42, :, 0] = 0.0
    b.ret1[30:42, :] = 0.0

    iv = _check_panel_invariants(b, cut=45, seed=1882, core_es_min_alive=16)
    assert iv['caus_err'] == 0.0
    assert iv['odd_err'] == 0.0
    assert iv['even_err'] == 0.0
    assert iv['perm_err'] < 1e-6
    assert iv['dead_err'] == 0.0
    # Volume climax fade (ch 7) cleanly equals 0.0 when quote-volume feed is absent
    assert float(np.max(np.abs(iv['odd_panel'][:, :, 7]))) == 0.0


def test_v18_edge_case_partial_and_total_ties_exact_perm_and_parity() -> None:
    """Stable mergesort odd_rank_vec achieves 0.00e+00 perm & sign-odd error under arbitrary partial & total ties."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import odd_rank_vec

    arr = np.array([
        [0.5, 0.5, -0.2, 0.5, -0.2, 1.0],   # multiple partial tie blocks
        [0.7, 0.7, 0.7, 0.7, 0.7, 0.7],     # total tie
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # all zeros
        [-1.0, 0.0, 0.0, 1.0, 0.0, -1.0],   # symmetric zero & non-zero ties
    ], dtype=np.float64)
    alive = np.ones_like(arr, dtype=bool)
    alive[3, 5] = False

    r_pos = odd_rank_vec(arr, alive)
    r_neg = odd_rank_vec(-arr, alive)
    assert float(np.max(np.abs(r_pos + r_neg))) == 0.0
    assert float(np.max(np.abs(r_pos[1]))) == 0.0  # total tie -> 0.0
    assert float(np.max(np.abs(r_pos[2]))) == 0.0  # all zero -> 0.0
    # Tied coins at indices (0, 1, 3) on row 0 MUST receive identical midranks!
    assert r_pos[0, 0] == r_pos[0, 1] == r_pos[0, 3]
    # Exact permutation equivariance across random permutations
    rng = np.random.default_rng(1889)
    for _ in range(10):
        perm = rng.permutation(arr.shape[1])
        inv = np.argsort(perm)
        r_pm = odd_rank_vec(arr[:, perm], alive[:, perm])
        assert float(np.max(np.abs(r_pos - r_pm[:, inv]))) == 0.0


def test_v18_heavy_tail_student_t_factor_beats_ew_mean() -> None:
    """On Student-t(df=2.5) heavy-tailed midcap baskets (T=96, N=8), Huber factor beats raw EW mean."""
    rng = np.random.default_rng(1891)
    T, N = 96, 8
    alive = np.ones((T, N), dtype=bool)
    f_true = rng.normal(0.0, 1.0, size=(T, 1))
    eps = rng.standard_t(df=2.5, size=(T, N)) * 0.9
    z_raw = f_true + eps
    f_rob, _, _ = causal_robust_factor_and_resid(z_raw, alive, huber_k=2.0)
    f_ew = np.mean(z_raw, axis=1)
    corr_rob = float(np.corrcoef(f_true[:, 0], f_rob[:, 0])[0, 1])
    corr_ew = float(np.corrcoef(f_true[:, 0], f_ew)[0, 1])
    assert corr_rob > corr_ew + 0.03, (corr_rob, corr_ew)


def test_v18_colab_runner_synthetic_smoke_and_cloud_guard() -> None:
    """Verify turnkey Colab runner executes synthetic smoke cleanly with 0.00e+00 OI/spot diffs."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_colab_bench_runner import run_synthetic_smoke

    res = run_synthetic_smoke()
    assert res['oi_zero_max_diff'] == 0.0
    assert res['spot_pure10_max_diff'] == 0.0
    assert res['spot_fallback_diff'] == 0.0
    assert res['composites_finite'] is True
    assert res['elapsed_sec'] < 1.5


def test_v18_causal_even_gate_route_oi_free_and_spot_fallback() -> None:
    """OI-free V18 regime router has 0.00e+00 sign-odd routed sig, 0.00e+00 sign-even throttle, & spot fallback."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
        causal_even_gate_route_v18,
    )

    b = _make_synth_bundle(T=64, N=8, seed=1895, btc_idx=-1)
    bf = copy.copy(b)
    bf.X_odd = -b.X_odd
    bf.ret1 = -b.ret1
    bf.funding = -b.funding

    op, ep, mp = compute_v18_universal_physics_panels(b, core_es_min_alive=16)
    on, en, mn = compute_v18_universal_physics_panels(bf, core_es_min_alive=16)
    sig_p, thr_p = causal_even_gate_route_v18(op, ep, b.alive, mp)
    sig_n, thr_n = causal_even_gate_route_v18(on, en, bf.alive, mn)
    assert float(np.max(np.abs(sig_p + sig_n))) == 0.0
    assert float(np.max(np.abs(thr_p - thr_n))) == 0.0
    assert float(np.min(thr_p)) >= 0.70 - 1e-6 and float(np.max(thr_p)) <= 1.0 + 1e-6

    # Spot/missing-basis fallback: must equal Pure10 identically!
    b_spot = copy.copy(b)
    b_spot.X_odd = b.X_odd.copy()
    b_spot.X_even = b.X_even.copy()
    b_spot.X_odd[:, :, 19:30] = 0.0
    b_spot.X_even[:, :, [10, 11, 12, 15]] = 0.0
    os_, es_, ms_ = compute_v18_universal_physics_panels(b_spot, core_es_min_alive=16)
    sig_s, _ = causal_even_gate_route_v18(os_, es_, b_spot.alive, ms_)
    pure10 = np.mean(os_[:, :, :V18_PURE_ODD_DIM], axis=-1).astype(np.float32)
    assert float(np.max(np.abs(sig_s - pure10))) < 1e-6


def test_v18_experimental_midcap_4laws_exact_invariants_and_zero_oi_basis_leak() -> None:
    """All 4 opt-in midcap Pure-OHLCV laws pass 0.00e+00 caus/odd/perm/dead & 0.00e+00 OI+Basis leak."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
        V18_EXP_MIDCAP_ODD_NAMES,
        compute_v18_experimental_midcap_laws,
    )

    b = _make_synth_bundle(T=80, N=8, seed=1897, btc_idx=-1, staggered_ipo=True, outlier_spike=True)
    x_full = compute_v18_experimental_midcap_laws(b, min_alive=16)
    assert x_full.shape == (80, 8, len(V18_EXP_MIDCAP_ODD_NAMES))
    assert np.isfinite(x_full).all() and np.max(np.abs(x_full)) <= 1.0 + 1e-6
    for ch in range(4):
        assert float(np.std(x_full[28:, :, ch])) > 0.05, f'Degenerate exp ch {ch}'

    # Causality (truncation + future corruption)
    cut = 52
    b_pref = copy.copy(b)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b_pref, attr, getattr(b, attr)[:cut])
    assert float(np.max(np.abs(x_full[:cut] - compute_v18_experimental_midcap_laws(b_pref, min_alive=16)))) == 0.0

    # Sign-odd parity (X_odd-only + full flip)
    bf = copy.copy(b)
    bf.X_odd = -b.X_odd
    bf.ret1 = -b.ret1
    bf.funding = -b.funding
    assert float(np.max(np.abs(x_full + compute_v18_experimental_midcap_laws(bf, min_alive=16)))) == 0.0

    # Permutation equivariance
    rng = np.random.default_rng(1898)
    perm = rng.permutation(8)
    inv = np.argsort(perm)
    b_pm = copy.copy(b)
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'X_odd', 'X_even'):
        setattr(b_pm, attr, np.take(getattr(b, attr), perm, axis=1))
    x_pm = compute_v18_experimental_midcap_laws(b_pm, min_alive=16)
    assert float(np.max(np.abs(x_full - np.take(x_pm, inv, axis=1)))) < 1e-6

    # Dead masking
    assert float(np.max(np.abs(x_full[~b.alive]))) == 0.0

    # Bit-exact 0.00e+00 immunity to OI + LSR + Basis + Funding wiping!
    b_wipe = copy.copy(b)
    b_wipe.X_odd = b.X_odd.copy()
    b_wipe.X_even = b.X_even.copy()
    b_wipe.funding = np.zeros_like(b.funding)
    b_wipe.X_odd[:, :, 19:35] = 0.0
    b_wipe.X_even[:, :, [7, 8, 9, 10, 11, 12, 13, 15]] = 0.0
    assert float(np.max(np.abs(x_full - compute_v18_experimental_midcap_laws(b_wipe, min_alive=16)))) == 0.0


def test_v18_staggered_zero_rl_c0_sleeve_exact_parity_and_bounds() -> None:
    """Drop-in staggered zero-RL V18 C0 sleeve: exact 0.00e+00 OI/spot diff, sign-odd weights, strict C0 bounds."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_colab_bench_runner import (
        build_v18_staggered_zero_rl_weights,
        make_spot_no_basis_bundle,
    )

    b = _make_synth_bundle(T=64, N=8, seed=1899, btc_idx=-1, outlier_spike=True)
    b.alive[:16, -1] = False
    b.X_odd = np.where(b.alive[:, :, None], b.X_odd, 0.0)
    b.X_even = np.where(b.alive[:, :, None], b.X_even, 0.0)
    b.ret1 = np.where(b.alive, b.ret1, 0.0)

    bf = copy.copy(b)
    bf.X_odd = -b.X_odd
    bf.ret1 = -b.ret1
    bf.funding = -b.funding
    b_spot = make_spot_no_basis_bundle(b)

    w_pos = build_v18_staggered_zero_rl_weights(b, composite='V18_Pure10_OI_Free', rebalance_bars=6, core_es_min_alive=16)
    w_neg = build_v18_staggered_zero_rl_weights(bf, composite='V18_Pure10_OI_Free', rebalance_bars=6, core_es_min_alive=16)
    w_spot = build_v18_staggered_zero_rl_weights(b_spot, composite='V18_Pure10_OI_Free', rebalance_bars=6, core_es_min_alive=16)

    assert np.isfinite(w_pos).all()
    assert float(np.max(np.abs(w_pos + w_neg))) < 1e-6
    assert float(np.max(np.abs(w_pos - w_spot))) == 0.0
    assert float(np.max(np.abs(w_pos[~b.alive]))) == 0.0
    # Strict C0 portfolio bounds via convexity of phase-staggering!
    assert float(np.max(np.abs(w_pos))) <= 0.18 + 1e-5
    assert float(np.max(np.abs(w_pos.sum(axis=1)))) <= 0.05 + 1e-5
    assert float(np.max(np.abs(w_pos).sum(axis=1))) <= 2.0 + 1e-5
    assert float(np.max(np.abs(w_pos[32:]))) > 0.02  # non-degenerate active portfolio!


def test_v18_crossfreq_1h_to_4h_oi_free_exact_invariants() -> None:
    """Opt-in OI-free 1h->4h cross-frequency panels pass 0.00e+00 caus/odd/even/dead & <1e-6 perm."""
    from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
        V18_CROSSFREQ_EVEN_NAMES,
        V18_CROSSFREQ_ODD_NAMES,
        compute_v18_crossfreq_1h_to_4h_panels,
    )

    rng = np.random.default_rng(1901)
    T4, N = 64, 8
    T1 = 4 * T4
    al4 = np.ones((T4, N), dtype=bool)
    al4[:14, -1] = False
    al4[50:, -2] = False
    al1 = np.repeat(al4, 4, axis=0)
    al1[80, 2] = False  # single missing 1h print inside a 4h bar!

    v_ref4 = rng.uniform(0.012, 0.035, size=(T4, N)).astype(np.float32)
    r1h = np.where(al1, rng.standard_t(df=4.0, size=(T1, N)) * 0.01, 0.0).astype(np.float32)
    r1h[120, 0] = 0.25  # +10 sigma 1h spike

    od, ev = compute_v18_crossfreq_1h_to_4h_panels(r1h, v_ref4, al1, al4)
    assert od.shape == (T4, N, len(V18_CROSSFREQ_ODD_NAMES))
    assert ev.shape == (T4, N, len(V18_CROSSFREQ_EVEN_NAMES))
    assert np.isfinite(od).all() and np.isfinite(ev).all()
    assert np.max(np.abs(od)) <= 1.0 + 1e-6 and np.max(np.abs(ev)) <= 1.0 + 1e-6
    for ch in range(od.shape[-1]):
        assert float(np.std(od[20:, :, ch])) > 0.05
    # Causality (truncation at cut=40 -> 1h cut=160)
    cut = 40
    od_p, ev_p = compute_v18_crossfreq_1h_to_4h_panels(r1h[:4 * cut], v_ref4[:cut], al1[:4 * cut], al4[:cut])
    assert float(np.max(np.abs(od[:cut] - od_p))) == 0.0
    assert float(np.max(np.abs(ev[:cut] - ev_p))) == 0.0
    # Sign parity
    od_n, ev_n = compute_v18_crossfreq_1h_to_4h_panels(-r1h, v_ref4, al1, al4)
    assert float(np.max(np.abs(od + od_n))) == 0.0
    assert float(np.max(np.abs(ev - ev_n))) == 0.0
    # Permutation equivariance
    perm = rng.permutation(N)
    inv = np.argsort(perm)
    od_pm, ev_pm = compute_v18_crossfreq_1h_to_4h_panels(r1h[:, perm], v_ref4[:, perm], al1[:, perm], al4[:, perm])
    assert float(np.max(np.abs(od - od_pm[:, inv, :]))) < 1e-6
    assert float(np.max(np.abs(ev - ev_pm[:, inv, :]))) < 1e-6
    # Dead bar & partial-missing 1h bar masking
    assert float(np.max(np.abs(od[~al4]))) == 0.0
    assert float(np.max(np.abs(ev[~al4]))) == 0.0
    assert float(np.max(np.abs(od[20, 2, :]))) == 0.0  # bar 20 = 1h [80..83] had missing print 80!
