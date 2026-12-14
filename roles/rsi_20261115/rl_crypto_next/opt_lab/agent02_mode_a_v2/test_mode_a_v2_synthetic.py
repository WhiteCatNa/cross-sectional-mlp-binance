"""Fast Synthetic Unit & Invariant Test Suite for Mode A v2.4-hr6 & v2.5 (Cloud Rule V4 Compliant).

Runs strictly on tiny in-memory synthetic tensors (`T <= 64, N <= 8`, ZERO disk bundle I/O, `< 2s`).
Proves:
1. Exact `funding_lag = 2` feature-observation invariance (`0.00e+00`) on `T=48, N=6` synthetic 1h bars.
2. Exact `0.00e+00` elimination of the `hr % 8 == 7` 0ms funding-settlement race, exact `0.00e+00`
   `funding_lag = 1` vs `funding_lag = 2` settlement-execution parity (`lock_hr7=True`), and strict
   adverse-funding PnL savings at `hr % 8 == 6` under `funding_lag = 2`.
3. Exact `0.00e+00` prefix causality across all v2.5 / v2.4-hr6 / v2.3 / v2.2 / v2.1 configs (including
   live active rolling quantiles).
4. Exact `0.00e+00` FP32 sign-odd, `0.00e+00` coin-permutation equivariance, and Hard C0 compliance.
5. Strict scale-down-only (`m_t <= 1.0`, `|w_out| <= |w_in|`, `||w_out||_1 <= ||w_in||_1`), scale
   invariance below C0 caps, and crash recovery liveness for Mode A v2.5.
6. Exact UTC 4h-compounded evaluator math, VR clock inflation detection, and event concentration detection.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import HourlyMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.mode_a_v2 import (
    ModeAV2Config,
    apply_1h_firm_ntb_filter,
    apply_1h_mode_a_v2,
    apply_1h_prefunding_trim_hr6,
    apply_1h_sparse_pre2024_brake,
    compare_funding_lag_1_vs_2,
    compound_1h_to_utc_4h,
    deflated_sharpe_ratio_4h,
    eval_1h_as_utc_4h_compounded,
    eval_overlay_concentration_vs_base,
    make_v21_legacy_config,
    make_v22_legacy_config,
    make_v23_legacy_config,
    make_v23_low_to_config,
    make_v24_hr6_fixed_config,
    make_v25_sparse_causal_q_config,
    make_v25_sparse_continuous_p95_config,
    make_v25_sparse_hr6_fund_config,
    make_v25_sparse_low_to_config,
    make_v25_sparse_pre2024_config,
    paired_block_bootstrap_delta_sr_4h,
    project_c0_heavy_side_np,
)

ODD_NAMES_MIN = ['p_mom6h', 'p_mom24h', 'p_rk_id168h', 'c_fund_last', 'c_basis_z168h']
EVEN_NAMES_MIN = ['e_vol6h']


def _make_synthetic_bundle(
    T: int = 48,
    N: int = 6,
    *,
    seed: int = 20261213,
    start: str = '2025-01-01 00:00:00',
    persistent_adverse_funding: bool = False,
    crash_slice: slice | None = None,
) -> HourlyMarketBundle:
    """Construct a lightweight, realistic in-memory `HourlyMarketBundle` (`T <= 64, N <= 8`)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=T, freq='1h')
    hrs = ts.hour.to_numpy(np.int64)
    symbols = [f'COIN{i}USDT' for i in range(N)]

    ret1 = rng.normal(0.0, 0.008, size=(T, N)).astype(np.float32)
    vol_ref = rng.uniform(0.007, 0.013, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.85, 1.25, size=(T, N))).astype(np.float32)

    if crash_slice is not None:
        v6[crash_slice] = (vol_ref[crash_slice] * 3.10).astype(np.float32)
        ret1[crash_slice.start] = (vol_ref[crash_slice.start] * -5.40).astype(np.float32)

    # Funding impulses ONLY on canonical 8h Binance settlement bars (hr % 8 == 0)
    funding = np.zeros((T, N), dtype=np.float32)
    settle_mask = (hrs % 8) == 0
    if persistent_adverse_funding:
        # Coins 0, 1 have strong positive funding (+0.0022); coins 2..N-1 mild negative/neutral
        base_f = np.array([0.0022, 0.0019] + [-0.0002] * max(N - 2, 0), dtype=np.float32)[:N]
        funding[settle_mask] = base_f[None, :]
    else:
        funding[settle_mask] = rng.normal(0.0, 0.0012, size=(int(np.sum(settle_mask)), N)).astype(np.float32)

    # Strictly causal last-nonzero funding (mirrors data_1h.py:608-611)
    f_last = np.zeros((T, N), dtype=np.float64)
    cur = np.zeros(N, dtype=np.float64)
    for t in range(T):
        nz = np.abs(funding[t]) > 0.0
        cur = np.where(nz, funding[t].astype(np.float64), cur)
        f_last[t] = cur
    c_fund_last = np.tanh(f_last / 0.0005).astype(np.float32)

    X_odd = np.zeros((T, N, len(ODD_NAMES_MIN)), dtype=np.float32)
    X_odd[:, :, 0] = rng.uniform(-0.8, 0.8, size=(T, N)).astype(np.float32)      # p_mom6h
    X_odd[:, :, 1] = rng.uniform(-0.8, 0.8, size=(T, N)).astype(np.float32)      # p_mom24h
    X_odd[:, :, 2] = rng.uniform(-0.9, 0.9, size=(T, N)).astype(np.float32)      # p_rk_id168h
    X_odd[:, :, 3] = c_fund_last                                                 # c_fund_last
    X_odd[:, :, 4] = rng.uniform(-0.8, 0.8, size=(T, N)).astype(np.float32)      # c_basis_z168h

    X_even = np.zeros((T, N, len(EVEN_NAMES_MIN)), dtype=np.float32)
    X_even[:, :, 0] = np.tanh(np.log(np.maximum(v6, 1e-4) * np.sqrt(8760.0) / 0.80)).astype(np.float32)

    cov = np.broadcast_to(np.eye(N, dtype=np.float32)[None, :, :], (T, N, N)).copy()
    alive = np.ones((T, N), dtype=bool)
    return HourlyMarketBundle(
        timestamps=ts,
        symbols=symbols,
        X_odd=X_odd,
        X_even=X_even,
        odd_names=list(ODD_NAMES_MIN),
        even_names=list(EVEN_NAMES_MIN),
        ret1=ret1,
        funding=funding,
        v6=v6,
        vol_ref=vol_ref,
        cov_shrunk=cov,
        alive=alive,
        btc_idx=0,
        data_sha256='synthetic_test_sha',
    )


def _make_step_held_4h_weights(
    ts: pd.DatetimeIndex,
    N: int,
    *,
    seed: int = 42,
    long_first_two: bool = False,
) -> np.ndarray:
    """Create 4h step-held 1h weights changing at every 4h close boundary (`hr % 4 == 3`)."""
    rng = np.random.default_rng(seed)
    T = len(ts)
    hrs = ts.hour.to_numpy(np.int64)
    w = np.zeros((T, N), dtype=np.float32)
    cur = np.zeros(N, dtype=np.float64)
    for t in range(T):
        if t == 0 or (int(hrs[t]) % 4) == 3:
            if long_first_two:
                raw = np.zeros(N, dtype=np.float64)
                raw[0] = 0.14 + 0.015 * float(rng.uniform(-1.0, 1.0))
                raw[1] = 0.13 + 0.015 * float(rng.uniform(-1.0, 1.0))
                # Balanced shorts across remaining coins
                short_per = -(raw[0] + raw[1]) / max(N - 2, 1)
                raw[2:] = short_per + 0.01 * rng.uniform(-1.0, 1.0, size=max(N - 2, 0))
            else:
                raw = rng.normal(0.0, 0.09, size=N)
                raw -= np.mean(raw)
            cur = project_c0_heavy_side_np(raw, np.ones(N, dtype=bool), max_coin=0.18, max_net=0.05, max_gross=2.0)
        w[t] = cur.astype(np.float32)
    return w


def _lag_funding_features(bundle: HourlyMarketBundle, lag: int) -> HourlyMarketBundle:
    """Delay `funding` and `c_fund_last` observation by `lag` 1h bars (simulates reporting delay)."""
    if lag <= 0:
        return bundle
    T, N = bundle.funding.shape
    f_lag = np.zeros_like(bundle.funding)
    f_lag[lag:] = bundle.funding[:-lag]
    X_odd = bundle.X_odd.copy()
    c_idx = bundle.odd_names.index('c_fund_last')
    # Hold prior value before first lagged update (at t < lag, zero)
    c_new = np.zeros((T, N), dtype=np.float32)
    c_new[lag:] = bundle.X_odd[:-lag, :, c_idx]
    X_odd[:, :, c_idx] = c_new
    return dataclasses.replace(bundle, funding=f_lag, X_odd=X_odd)


def _flip_bundle(b: HourlyMarketBundle) -> HourlyMarketBundle:
    return dataclasses.replace(
        b,
        X_odd=(-b.X_odd).astype(np.float32),
        ret1=(-b.ret1).astype(np.float32),
        funding=(-b.funding).astype(np.float32),
    )


def _permute_bundle(b: HourlyMarketBundle, perm: np.ndarray) -> HourlyMarketBundle:
    p = np.asarray(perm, dtype=np.int64)
    new_btc = int(np.flatnonzero(p == b.btc_idx)[0])
    return HourlyMarketBundle(
        timestamps=b.timestamps,
        symbols=[b.symbols[i] for i in p],
        X_odd=b.X_odd[:, p, :].copy(),
        X_even=b.X_even[:, p, :].copy(),
        odd_names=list(b.odd_names),
        even_names=list(b.even_names),
        ret1=b.ret1[:, p].copy(),
        funding=b.funding[:, p].copy(),
        v6=b.v6[:, p].copy(),
        vol_ref=b.vol_ref[:, p].copy(),
        cov_shrunk=b.cov_shrunk[:, p, :][:, :, p].copy(),
        alive=b.alive[:, p].copy(),
        btc_idx=new_btc,
        data_sha256=b.data_sha256,
    )


# ---------------------------------------------------------------------------
# Priority 1 Tests: `hr % 8 == 6` Fix & Exact `funding_lag = 2` Invariance
# ---------------------------------------------------------------------------

def test_funding_lag2_feature_invariance_t48_n6() -> None:
    """Delaying observed funding/c_fund_last by lag=1 or lag=2 MUST yield exact 0.00e+00 diff on T=48, N=6."""
    b0 = _make_synthetic_bundle(T=48, N=6, seed=101, persistent_adverse_funding=True)
    b1 = _lag_funding_features(b0, lag=1)
    b2 = _lag_funding_features(b0, lag=2)
    w_in = _make_step_held_4h_weights(b0.timestamps, 6, seed=101, long_first_two=True)

    runners = [
        ('prefund_hr6_trim_locked', lambda b: apply_1h_prefunding_trim_hr6(b, w_in, beta=0.30, lock_hr7=True)),
        ('prefund_hr6_trim_unlocked', lambda b: apply_1h_prefunding_trim_hr6(b, w_in, beta=0.30, lock_hr7=False)),
        ('v24_hr6_fixed', lambda b: apply_1h_mode_a_v2(b, w_in, make_v24_hr6_fixed_config(lock_hr7=False))),
        ('v24_hr6_locked', lambda b: apply_1h_mode_a_v2(b, w_in, make_v24_hr6_fixed_config(lock_hr7=True))),
        ('v25_sparse_hr6_fund', lambda b: apply_1h_mode_a_v2(b, w_in, make_v25_sparse_hr6_fund_config(lock_hr7=True))),
        ('v25_sparse_low_to', lambda b: apply_1h_mode_a_v2(b, w_in, make_v25_sparse_low_to_config(lock_hr7=True))),
    ]
    for name, fn in runners:
        out0 = fn(b0)
        out1 = fn(b1)
        out2 = fn(b2)
        assert float(np.max(np.abs(out0 - out1))) == 0.0, f'{name} failed funding_lag=1 feature invariance'
        assert float(np.max(np.abs(out0 - out2))) == 0.0, f'{name} failed funding_lag=2 feature invariance'


def test_zero_hr7_funding_race_and_exact_funding_lag2_execution_parity_t48_n6() -> None:
    """Prove:
    (a) Zero `hr % 8 == 7` funding dependence (`0.00e+00` when `c_fund_last`/`funding` poisoned at hr%8==7).
    (b) Exact `0.00e+00` execution parity between `funding_lag=1` and `funding_lag=2` for `lock_hr7=True`.
    (c) Real adverse-funding trim at `hr % 8 == 6` strictly improves realized funding PnL under `funding_lag=2`.
    """
    b = _make_synthetic_bundle(T=48, N=6, seed=202, persistent_adverse_funding=True)
    w_in = _make_step_held_4h_weights(b.timestamps, 6, seed=202, long_first_two=True)
    hrs = b.timestamps.hour.to_numpy(np.int64)
    hr6_mask = (hrs % 8) == 6
    hr7_mask = (hrs % 8) == 7

    # (a) Poison funding & c_fund_last aggressively ONLY on hr % 8 == 7 (the old 0ms race bar!)
    b_poi_hr7 = dataclasses.replace(b, funding=b.funding.copy(), X_odd=b.X_odd.copy())
    c_idx = b.odd_names.index('c_fund_last')
    b_poi_hr7.funding[hr7_mask] = -0.05
    b_poi_hr7.X_odd[hr7_mask, :, c_idx] = -9.99

    for name, cfg in [
        ('v24_hr6_fixed', make_v24_hr6_fixed_config(lock_hr7=False)),
        ('v24_hr6_locked', make_v24_hr6_fixed_config(lock_hr7=True)),
        ('v25_sparse_hr6_fund', make_v25_sparse_hr6_fund_config(lock_hr7=True)),
        ('v25_sparse_low_to', make_v25_sparse_low_to_config(lock_hr7=True)),
    ]:
        o_clean = apply_1h_mode_a_v2(b, w_in, cfg)
        o_poi = apply_1h_mode_a_v2(b_poi_hr7, w_in, cfg)
        diff = float(np.max(np.abs(o_clean - o_poi)))
        assert diff == 0.0, f'{name} still depends on hr%8==7 funding! max_diff={diff}'

    # (b) Exact funding_lag=1 vs funding_lag=2 execution parity when lock_hr7=True
    for name, cfg in [
        ('v24_hr6_locked', make_v24_hr6_fixed_config(lock_hr7=True)),
        ('v25_sparse_hr6_fund', make_v25_sparse_hr6_fund_config(lock_hr7=True)),
        ('v25_sparse_low_to', make_v25_sparse_low_to_config(lock_hr7=True)),
    ]:
        w_out = apply_1h_mode_a_v2(b, w_in, cfg)
        # Every hr%8==7 bar must match its preceding hr%8==6 bar bit-for-bit in calm markets
        hr7_idx = np.flatnonzero(hr7_mask)
        assert float(np.max(np.abs(w_out[hr7_idx] - w_out[hr7_idx - 1]))) == 0.0, (
            f'{name} modified weights during hr%8==7 settlement race bar!'
        )
        ev1 = eval_1h_as_utc_4h_compounded(b, w_out, start=None, end=None, funding_lag=1, return_series=True)
        ev2 = eval_1h_as_utc_4h_compounded(b, w_out, start=None, end=None, funding_lag=2, return_series=True)
        assert float(np.max(np.abs(ev1['r1h_by_cost']['1x'] - ev2['r1h_by_cost']['1x']))) == 0.0, (
            f'{name} broke funding_lag=1 vs funding_lag=2 1h return parity!'
        )
        assert ev1['funding_pnl_pct'] == ev2['funding_pnl_pct']
        assert ev1['sharpe_4h_1x'] == ev2['sharpe_4h_1x']

    # (c) Active hr%8==6 pre-funding trim MUST reduce adverse-funding weights & improve funding_pnl under lag=2
    w_trim = apply_1h_mode_a_v2(
        b, w_in, make_v25_sparse_hr6_fund_config(firm_fund_settle_beta=0.35, lock_hr7=True)
    )
    gross_in_hr6 = np.sum(np.abs(w_in[hr6_mask]), axis=1)
    gross_out_hr6 = np.sum(np.abs(w_trim[hr6_mask]), axis=1)
    assert np.all(gross_out_hr6 < gross_in_hr6 - 1e-4), 'hr%8==6 pre-funding trim failed to cut adverse payers!'

    ev_base_lag2 = eval_1h_as_utc_4h_compounded(b, w_in, start=None, end=None, funding_lag=2)
    ev_trim_lag2 = eval_1h_as_utc_4h_compounded(b, w_trim, start=None, end=None, funding_lag=2)
    ev_trim_lag1 = eval_1h_as_utc_4h_compounded(b, w_trim, start=None, end=None, funding_lag=1)
    assert ev_trim_lag2['funding_pnl_pct'] > ev_base_lag2['funding_pnl_pct'] + 0.01, (
        f'Expected hr%8==6 trim to improve lag=2 funding PnL: {ev_trim_lag2["funding_pnl_pct"]} vs {ev_base_lag2["funding_pnl_pct"]}'
    )
    assert ev_trim_lag1['funding_pnl_pct'] == ev_trim_lag2['funding_pnl_pct']


# ---------------------------------------------------------------------------
# Priority 2 & Core Invariants Tests (`T=64, N=8`, `< 1s`)
# ---------------------------------------------------------------------------

def test_exact_prefix_causality_all_modes_t64_n8() -> None:
    """Poisoning all future bars `t > T_cut` MUST yield exact `0.00e+00` change for `t <= T_cut`."""
    b = _make_synthetic_bundle(T=64, N=8, seed=303, crash_slice=slice(16, 22))
    w_in = _make_step_held_4h_weights(b.timestamps, 8, seed=303)
    T_cut = 36

    b_poi = dataclasses.replace(
        b,
        X_odd=b.X_odd.copy(),
        X_even=b.X_even.copy(),
        ret1=b.ret1.copy(),
        funding=b.funding.copy(),
        v6=b.v6.copy(),
        vol_ref=b.vol_ref.copy(),
        cov_shrunk=b.cov_shrunk.copy(),
    )
    b_poi.X_odd[T_cut + 1:] = -5.0
    b_poi.X_even[T_cut + 1:] = 4.0
    b_poi.ret1[T_cut + 1:] = -0.30
    b_poi.funding[T_cut + 1:] = 0.03
    b_poi.v6[T_cut + 1:] = 0.45
    b_poi.vol_ref[T_cut + 1:] = 0.002
    w_poi = w_in.copy()
    w_poi[T_cut + 1:] = -0.17

    configs = [
        ('v25_sparse_pre2024', make_v25_sparse_pre2024_config()),
        # Live rolling quantile path exercised inside T=64 (window=24, min_periods=10)!
        ('v25_sparse_causal_q_live', make_v25_sparse_causal_q_config(rolling_window_bars=24, rolling_min_periods=10)),
        ('v25_sparse_hr6_fund', make_v25_sparse_hr6_fund_config(lock_hr7=True)),
        ('v25_sparse_low_to', make_v25_sparse_low_to_config(lock_hr7=True)),
        ('v24_hr6_fixed', make_v24_hr6_fixed_config(lock_hr7=False)),
        ('v24_hr6_locked', make_v24_hr6_fixed_config(lock_hr7=True)),
        ('v23_legacy', make_v23_legacy_config()),
        ('v23_low_to', make_v23_low_to_config()),
        ('v22_legacy', make_v22_legacy_config()),
        ('v21_legacy', make_v21_legacy_config()),
    ]
    for name, cfg in configs:
        o_clean = apply_1h_mode_a_v2(b, w_in, cfg)
        o_poi = apply_1h_mode_a_v2(b_poi, w_poi, cfg)
        diff = float(np.max(np.abs(o_clean[:T_cut + 1] - o_poi[:T_cut + 1])))
        assert diff == 0.0, f'{name} violated 0.00e+00 prefix causality: {diff}'


def test_exact_sign_odd_perm_equivariance_and_hard_c0_t64_n8() -> None:
    """Verify exact 0.00e+00 FP32 sign-odd, 0.00e+00 coin-permutation equivariance, and Hard C0."""
    b_pos = _make_synthetic_bundle(T=64, N=8, seed=404, crash_slice=slice(18, 24))
    b_pos.alive[20:32, 3] = False
    b_neg = _flip_bundle(b_pos)

    rng = np.random.default_rng(404)
    perm = rng.permutation(8)
    b_perm = _permute_bundle(b_pos, perm)

    w_pos = _make_step_held_4h_weights(b_pos.timestamps, 8, seed=404)
    w_neg = (-w_pos).astype(np.float32)
    w_perm = w_pos[:, perm].copy()

    configs = [
        ('v25_sparse_pre2024', make_v25_sparse_pre2024_config()),
        ('v25_sparse_causal_q_live', make_v25_sparse_causal_q_config(rolling_window_bars=24, rolling_min_periods=10)),
        ('v25_sparse_hr6_fund', make_v25_sparse_hr6_fund_config(lock_hr7=True)),
        ('v25_sparse_low_to', make_v25_sparse_low_to_config(lock_hr7=True)),
        ('v24_hr6_fixed', make_v24_hr6_fixed_config(lock_hr7=False)),
        ('v24_hr6_locked', make_v24_hr6_fixed_config(lock_hr7=True)),
        ('v23_legacy', make_v23_legacy_config()),
        ('v21_legacy', make_v21_legacy_config()),
    ]
    for name, cfg in configs:
        op = apply_1h_mode_a_v2(b_pos, w_pos, cfg)
        on = apply_1h_mode_a_v2(b_neg, w_neg, cfg)
        oq = apply_1h_mode_a_v2(b_perm, w_perm, cfg)

        assert np.isfinite(op).all()
        assert float(np.max(np.abs(op + on))) == 0.0, f'{name} failed 0.00e+00 FP32 sign-odd'
        assert float(np.max(np.abs(oq - op[:, perm]))) == 0.0, f'{name} failed 0.00e+00 perm equivariance'

        assert float(np.max(np.abs(op))) <= 0.18 + 1e-6, f'{name} breached max_coin'
        assert float(np.max(np.sum(np.abs(op), axis=1))) <= 2.0 + 1e-5, f'{name} breached max_gross'
        assert float(np.max(np.abs(np.sum(op, axis=1)))) <= 0.05 + 1e-5, f'{name} breached max_net'
        assert float(np.max(np.abs(op[~b_pos.alive]))) == 0.0, f'{name} non-zero dead coin weight'

    # 10x extreme random unprojected weights must still obey Hard C0 strictly
    w_ext = rng.normal(0.4, 2.0, size=(64, 8)).astype(np.float32)
    for cfg in (make_v25_sparse_pre2024_config(), make_v25_sparse_hr6_fund_config(lock_hr7=True)):
        oe = apply_1h_mode_a_v2(b_pos, w_ext, cfg)
        assert float(np.max(np.abs(oe))) <= 0.18 + 1e-6
        assert float(np.max(np.sum(np.abs(oe), axis=1))) <= 2.0 + 1e-5
        assert float(np.max(np.abs(np.sum(oe, axis=1)))) <= 0.05 + 1e-5
        assert float(np.max(np.abs(oe[~b_pos.alive]))) == 0.0


def test_v25_strict_scale_down_only_and_kelly_invvar_liveness_t64_n8() -> None:
    """Prove Mode A v2.5 is strictly scale-down-only (`<= 1.0`), scale-invariant, and live."""
    b = _make_synthetic_bundle(T=64, N=8, seed=505, crash_slice=slice(14, 20), persistent_adverse_funding=True)
    w_c0 = _make_step_held_4h_weights(b.timestamps, 8, seed=505, long_first_two=True)

    # 1. Pure v2.5 sparse pre2024 & causal-q must satisfy |w_out[t,i]| <= |w_in[t,i]| on EVERY bar & coin!
    for cfg in (
        make_v25_sparse_pre2024_config(),
        make_v25_sparse_causal_q_config(rolling_window_bars=24, rolling_min_periods=10),
        make_v25_sparse_hr6_fund_config(lock_hr7=False),
    ):
        out, diag = apply_1h_mode_a_v2(b, w_c0, cfg, return_diagnostics=True)
        assert diag['max_multiplier'] <= 1.0
        assert float(np.max(diag['m_hist'])) <= 1.0
        assert float(np.max(np.abs(out) - np.abs(w_c0))) <= 1e-6, 'Breached elementwise scale-down-only!'
        assert float(np.max(np.sum(np.abs(out), axis=1) - np.sum(np.abs(w_c0), axis=1))) <= 1e-5

    # 2. Verify Kelly inverse-variance brake engages on synthetic crash & cleanly recovers to 1.0
    out_v25, diag_v25 = apply_1h_mode_a_v2(b, w_c0, make_v25_sparse_pre2024_config(), return_diagnostics=True)
    assert diag_v25['min_multiplier'] < 0.55, f'Expected crash cut < 0.55, got {diag_v25["min_multiplier"]}'
    assert diag_v25['n_brake_episodes'] >= 1
    assert float(diag_v25['m_hist'][-1]) == 1.0
    assert float(np.mean(diag_v25['m_hist'][-16:] == 1.0)) == 1.0

    # 3. Verify exact scale invariance below C0 caps (`w(2*w0) == 2*w(w0)`)
    w_small = (0.4 * w_c0).astype(np.float32)
    o1 = apply_1h_mode_a_v2(b, w_small, make_v25_sparse_pre2024_config())
    o2 = apply_1h_mode_a_v2(b, (2.0 * w_small).astype(np.float32), make_v25_sparse_pre2024_config())
    assert float(np.max(np.abs(o2 - 2.0 * o1))) < 1e-6


def test_utc_4h_compounded_evaluator_vr_inflation_and_concentration_t64_n8() -> None:
    """Verify exact UTC 4h compounding, VR clock inflation detection, and event concentration detection."""
    # 1. Exact (1+r0)(1+r1)(1+r2)(1+r3)-1 compounding check on T=64 UTC hours
    ts = pd.date_range('2025-01-01 00:00:00', periods=64, freq='1h')
    rng = np.random.default_rng(606)
    r1 = rng.normal(0.001, 0.01, size=64)
    r4, ts4 = compound_1h_to_utc_4h(r1, ts, require_complete_bins=True)
    assert len(r4) == 16
    assert list(ts4.hour[:6]) == [0, 4, 8, 12, 16, 20]
    expected_r4 = np.array([np.prod(1.0 + r1[4 * k : 4 * k + 4]) - 1.0 for k in range(16)], dtype=np.float64)
    assert float(np.max(np.abs(r4 - expected_r4))) < 1e-12

    # 2. Positive 1h autocorrelation -> VR > 1 -> 1h sqrt(8760) Sharpe inflates over true UTC 4h Sharpe!
    b = _make_synthetic_bundle(T=64, N=6, seed=607)
    # Build strongly positively autocorrelated 4h-block returns (+drift + block shock repeated 4x)
    block_shocks = np.repeat(rng.normal(0.004, 0.012, size=16), 4)
    b.ret1[:] = 0.0
    b.funding[:] = 0.0
    b.ret1[:, 0] = block_shocks.astype(np.float32)
    b.ret1[:, 1] = (-block_shocks).astype(np.float32)
    w_const = np.zeros((64, 6), dtype=np.float32)
    w_const[:, 0] = 0.15
    w_const[:, 1] = -0.15

    ev = eval_1h_as_utc_4h_compounded(b, w_const, start=None, end=None, cost_mults=(0.0, 1.0))
    assert ev['vr_4h_over_1h_1x'] > 2.0, f'Expected strong positive-autocorr VR > 2.0, got {ev["vr_4h_over_1h_1x"]}'
    assert ev['sharpe_1h_1x'] > ev['sharpe_4h_1x'], 'Expected 1h clock Sharpe to exceed true UTC 4h Sharpe when VR > 1'
    assert ev['vr_inflation_factor_1x'] > 1.3

    # 3. Single-event shock concentration detection
    r4_base = rng.normal(0.002, 0.006, size=40)
    r4_base[15] = -0.09  # single massive crash bar
    r4_cand = r4_base.copy()
    r4_cand[15] = -0.01  # candidate only fixes that ONE single bar!
    conc = eval_overlay_concentration_vs_base(r4_base, r4_cand)
    assert conc['top1_pos_delta_share_pct'] > 99.0
    assert conc['delta_sr_4h'] > 0.5
    assert abs(conc['ex_top3_pos_delta_bars_delta_sr_4h']) < 1e-6, (
        'Ex-top3 delta bars should expose single-event overfit!'
    )

    # 4. Verify evaluator detects funding_lag=1 vs funding_lag=2 divergence when weights jump at hr%8==7
    b_race = _make_synthetic_bundle(T=48, N=6, seed=608, persistent_adverse_funding=True)
    hrs = b_race.timestamps.hour.to_numpy(np.int64)
    w_race = np.zeros((48, 6), dtype=np.float32)
    w_race[:, 0] = 0.15
    w_race[:, 2] = -0.15
    # Simulated 0ms race bug: dump coin 0 ONLY on hr%8==7 (0ms before 00/08/16 UTC settlement!)
    w_race[(hrs % 8) == 7, 0] = 0.0
    w_race[(hrs % 8) == 7, 2] = 0.0
    ev_r1 = eval_1h_as_utc_4h_compounded(b_race, w_race, start=None, end=None, funding_lag=1)
    ev_r2 = eval_1h_as_utc_4h_compounded(b_race, w_race, start=None, end=None, funding_lag=2)
    # Under lag=1 the race dodges funding (~0%), under lag=2 it STILL pays full funding (< -0.15%)!
    assert ev_r1['funding_pnl_pct'] > ev_r2['funding_pnl_pct'] + 0.10


# ---------------------------------------------------------------------------
# Round 7 Hardening Stress Tests (`T <= 64, N <= 8`, `< 1s`)
# ---------------------------------------------------------------------------

def test_dollar_neutral_scale_invariance_with_hr6_funding_t48_n6() -> None:
    """Dollar-neutral scale-down `hr % 8 == 6` trim MUST preserve `net == 0` & exact 1x vs 2x scale invariance!"""
    b = _make_synthetic_bundle(T=48, N=6, seed=701, persistent_adverse_funding=True)
    # Exact dollar-neutral input (mirrors test_mode_a_v2.py scale invariance test!)
    w_1x = np.zeros((48, 6), dtype=np.float32)
    w_1x[:, :3] = 0.04
    w_1x[:, 3:] = -0.04
    w_2x = (2.0 * w_1x).astype(np.float32)

    for name, cfg in (
        ('default_v24_hr6', ModeAV2Config(max_net=0.05)),
        ('v24_hr6_locked', make_v24_hr6_fixed_config(lock_hr7=True)),
        ('v25_sparse_hr6_fund', make_v25_sparse_hr6_fund_config(lock_hr7=True)),
        ('v25_sparse_low_to', make_v25_sparse_low_to_config(lock_hr7=True)),
    ):
        o1 = apply_1h_mode_a_v2(b, w_1x, cfg)
        o2 = apply_1h_mode_a_v2(b, w_2x, cfg)
        assert float(np.max(np.abs(o2 - 2.0 * o1))) < 1e-6, f'Scale invariance broken for {name}'
        # At every hr%8==6 trim bar, |net_after| MUST NOT exceed |net_before| (zero excess net-beta drift!)
        hrs = b.timestamps.hour.to_numpy(np.int64)
        for t_hr6 in np.flatnonzero((hrs % 8) == 6):
            net_before = abs(float(np.sum(o1[t_hr6 - 1])))
            net_after = abs(float(np.sum(o1[t_hr6])))
            assert net_after <= net_before + 1e-6, f'{name} added net drift at t={t_hr6}: {net_before}->{net_after}'
        # Pure no-NTB v2.5 hr6 trim preserves exact dollar neutrality across ALL 48 bars
        if name == 'v25_sparse_hr6_fund':
            assert float(np.max(np.abs(np.sum(o1, axis=1)))) < 1e-6
            assert float(np.max(np.abs(np.sum(o2, axis=1)))) < 1e-6


def test_delisting_relisting_double_crash_and_nan_stress_t64_n8() -> None:
    """Stress-test coin delisting right across `hr=6->7`, relisting, double crash cascade, funding flip storm, and NaNs."""
    b = _make_synthetic_bundle(T=64, N=8, seed=702, crash_slice=slice(10, 14))
    # Add a second back-to-back crash wave at t=28..32
    b.v6[28:32] = (b.vol_ref[28:32] * 3.40).astype(np.float32)
    b.ret1[28] = (b.vol_ref[28] * -5.80).astype(np.float32)

    # Funding sign-flip storm (+0.003 -> -0.003 -> +0.003 on consecutive 8h settlements)
    hrs = b.timestamps.hour.to_numpy(np.int64)
    c_idx = b.odd_names.index('c_fund_last')
    for k, t_set in enumerate(np.flatnonzero((hrs % 8) == 0)):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        b.funding[t_set, :4] = np.float32(0.003 * sgn)
        b.funding[t_set, 4:] = np.float32(-0.003 * sgn)
        b.X_odd[t_set : min(t_set + 8, 64), :4, c_idx] = np.float32(np.tanh(0.003 * sgn / 0.0005))
        b.X_odd[t_set : min(t_set + 8, 64), 4:, c_idx] = np.float32(np.tanh(-0.003 * sgn / 0.0005))

    # Coin 1 delists RIGHT between hr=6 (t=6) and hr=7 (t=7), then relists at t=20!
    b.alive[7:20, 1] = False
    # Inject NaN / zero-vol anomalies on dead & live bars to test sanitization
    b.vol_ref[15, 2] = 0.0
    b.v6[16, 2] = np.nan
    b.X_odd[17, 2, c_idx] = np.nan

    w_in = _make_step_held_4h_weights(b.timestamps, 8, seed=702)
    w_in[18, 0] = np.nan

    b_neg = _flip_bundle(b)
    perm = np.random.default_rng(702).permutation(8)
    b_perm = _permute_bundle(b, perm)

    for cfg in (
        make_v25_sparse_continuous_p95_config(),
        make_v25_sparse_pre2024_config(),
        make_v25_sparse_hr6_fund_config(lock_hr7=True),
        make_v25_sparse_low_to_config(lock_hr7=True),
        make_v24_hr6_fixed_config(lock_hr7=True),
    ):
        op, diag = apply_1h_mode_a_v2(b, w_in, cfg, return_diagnostics=True)
        on = apply_1h_mode_a_v2(b_neg, (-w_in).astype(np.float32), cfg)
        oq = apply_1h_mode_a_v2(b_perm, w_in[:, perm].copy(), cfg)

        assert np.isfinite(op).all()
        assert float(np.max(np.abs(op[~b.alive]))) == 0.0
        assert float(np.max(np.abs(op))) <= 0.18 + 1e-6
        assert float(np.max(np.sum(np.abs(op), axis=1))) <= 2.0 + 1e-5
        assert float(np.max(np.abs(np.sum(op, axis=1)))) <= 0.05 + 1e-5
        assert float(np.max(np.abs(op + on))) == 0.0
        assert float(np.max(np.abs(oq - op[:, perm]))) == 0.0
        # Recovery liveness after double crash cascade (by t=63)
        assert float(diag['m_hist'][-1]) == 1.0


def test_v25_p95_continuous_broader_activation_than_p99_t64_n8() -> None:
    """Verify `v25_sparse_p95` smoothly trims moderate vol waves where `p99` stays silent, strictly <= 1.0."""
    b = _make_synthetic_bundle(T=64, N=8, seed=703)
    # Inject two moderate elevated-vol waves (v6/vol_ref = 2.05 -> above p95=1.70, below p99=2.333!)
    b.v6[10:15] = (b.vol_ref[10:15] * 2.05).astype(np.float32)
    b.v6[34:39] = (b.vol_ref[34:39] * 2.05).astype(np.float32)
    w_c0 = _make_step_held_4h_weights(b.timestamps, 8, seed=703)

    o_p95, d_p95 = apply_1h_mode_a_v2(b, w_c0, make_v25_sparse_continuous_p95_config(), return_diagnostics=True)
    _, d_p99 = apply_1h_mode_a_v2(b, w_c0, make_v25_sparse_pre2024_config(vol_thresh=2.333), return_diagnostics=True)

    assert d_p95['max_multiplier'] <= 1.0
    assert float(np.max(np.abs(o_p95) - np.abs(w_c0))) <= 1e-6
    assert d_p95['n_brake_episodes'] >= 2, f'Expected >=2 moderate episodes, got {d_p95["n_brake_episodes"]}'
    assert d_p95['active_brake_pct'] > d_p99['active_brake_pct']
    assert float(d_p95['m_hist'][-1]) == 1.0


# ---------------------------------------------------------------------------
# Round 8 Audit Tests: Vectorized UTC 4h Parity, Dual-Lag Audit & Calm No-Op
# ---------------------------------------------------------------------------

def test_vectorized_utc_4h_compounding_matches_pandas_reference_t50() -> None:
    """Vectorized `np.multiply.reduceat` MUST match pandas `resample('4h', origin='epoch')` to <1e-14,
    including non-4h-aligned start/end slices and `require_complete_bins=True/False`."""
    # Start at 02:00 UTC (partial first 4h bin [00,04) with 2 bars) and end at 50h (partial last bin with 4 bars)
    ts = pd.date_range('2025-01-01 02:00:00', periods=50, freq='1h')
    rng = np.random.default_rng(801)
    r1 = rng.normal(0.0005, 0.015, size=50)

    s = pd.Series(r1, index=ts, dtype=np.float64)
    ref_all = s.resample('4h', origin='epoch', label='left', closed='left').apply(
        lambda x: float(np.prod(1.0 + x.to_numpy(dtype=np.float64)) - 1.0)
    )
    ref_counts = s.resample('4h', origin='epoch', label='left', closed='left').count()
    ref_full = ref_all[ref_counts == 4]

    r4_all, ts4_all = compound_1h_to_utc_4h(r1, ts, require_complete_bins=False)
    r4_full, ts4_full = compound_1h_to_utc_4h(r1, ts, require_complete_bins=True)

    assert list(ts4_all) == list(ref_all.index)
    assert float(np.max(np.abs(r4_all - ref_all.to_numpy()))) < 1e-14
    assert list(ts4_full) == list(ref_full.index)
    assert float(np.max(np.abs(r4_full - ref_full.to_numpy()))) < 1e-14
    assert len(r4_full) == len(r4_all) - 1  # partial leading 2h bin dropped


def test_compare_funding_lag_1_vs_2_helper_t48_n6() -> None:
    """`compare_funding_lag_1_vs_2` MUST prove exact 0.00e+00 parity on `lock_hr7=True` and catch `hr%8==7` jumps."""
    b = _make_synthetic_bundle(T=48, N=6, seed=802, persistent_adverse_funding=True)
    w_in = _make_step_held_4h_weights(b.timestamps, 6, seed=802, long_first_two=True)

    w_locked = apply_1h_mode_a_v2(b, w_in, make_v25_sparse_hr6_fund_config(lock_hr7=True))
    cmp_locked = compare_funding_lag_1_vs_2(b, w_locked, start=None, end=None)
    assert cmp_locked['exact_parity_1x'] is True
    assert cmp_locked['max_abs_r1h_diff_1x'] == 0.0
    assert cmp_locked['max_abs_r4h_diff_1x'] == 0.0
    assert cmp_locked['hr7_settlement_weight_jump_l1_mean'] == 0.0
    assert cmp_locked['hr7_settlement_weight_jump_l1_max'] == 0.0

    # Raw 4h step-held weights jump at hr%8==7 (4h boundary), so helper detects non-zero hr7 jump
    cmp_raw = compare_funding_lag_1_vs_2(b, w_in, start=None, end=None)
    assert cmp_raw['hr7_settlement_weight_jump_l1_mean'] > 0.01


def test_v25_calm_regime_exact_noop_identity_t48_n6() -> None:
    """In calm markets (`v6/vol_ref < 1.70`, `|ret1|/vol_ref < 4.54`), C0-feasible weights MUST pass
    through Mode A v2.5 (`p95`, `p98`, `p99`) with EXACT `0.00e+00` diff and ZERO added turnover."""
    b = _make_synthetic_bundle(T=48, N=6, seed=803)
    # Force strictly calm vol & shocks
    b.v6[:] = (b.vol_ref * 1.05).astype(np.float32)
    b.ret1[:] = np.clip(b.ret1, -0.015, 0.015).astype(np.float32)
    w_c0 = _make_step_held_4h_weights(b.timestamps, 6, seed=803)

    for cfg in (
        make_v25_sparse_continuous_p95_config(),
        make_v25_sparse_pre2024_config(),
        make_v25_sparse_pre2024_config(vol_thresh=2.333),
    ):
        w_out, diag = apply_1h_mode_a_v2(b, w_c0, cfg, return_diagnostics=True)
        assert float(np.max(np.abs(w_out - w_c0))) <= 1e-6
        assert diag['active_brake_pct'] == 0.0
        assert diag['full_exposure_pct'] == 100.0
        assert diag['n_brake_episodes'] == 0


# ---------------------------------------------------------------------------
# Round 9 Statistical Tests: Honest UTC 4h DSR & 7d Paired Block Bootstrap
# ---------------------------------------------------------------------------

def test_deflated_sharpe_ratio_4h_monotonicity_and_kurtosis_penalty() -> None:
    """`deflated_sharpe_ratio_4h` MUST increase with stronger mean/SR and penalize more trials & fat tails."""
    rng = np.random.default_rng(901)
    noise = rng.normal(0.0, 0.008, size=60)
    r_weak = noise + 0.0005
    r_strong = noise + 0.0060

    d_weak = deflated_sharpe_ratio_4h(r_weak, n_trials=20)
    d_strong_20 = deflated_sharpe_ratio_4h(r_strong, n_trials=20)
    d_strong_200 = deflated_sharpe_ratio_4h(r_strong, n_trials=200)

    assert 0.0 <= d_weak['dsr_4h'] < d_strong_20['dsr_4h'] <= 1.0
    assert d_strong_200['dsr_4h'] <= d_strong_20['dsr_4h']
    assert d_strong_20['z_dsr_4h'] > d_strong_200['z_dsr_4h']


def test_paired_block_bootstrap_delta_sr_4h_detects_broad_improvement() -> None:
    """7-day circular block bootstrap on UTC 4h returns MUST detect broad positive edge and zero diff on identical inputs."""
    rng = np.random.default_rng(902)
    r_base = rng.normal(0.0005, 0.010, size=64)
    r_better = r_base + 0.0035  # uniform positive edge across every 4h bar

    b_same = paired_block_bootstrap_delta_sr_4h(r_base, r_base, block_bars_4h=8, n_boot=200, seed=902)
    assert b_same['delta_sr4_point'] == 0.0
    assert b_same['ci95_lo'] == 0.0 and b_same['ci95_hi'] == 0.0

    b_pos = paired_block_bootstrap_delta_sr_4h(r_base, r_better, block_bars_4h=8, n_boot=200, seed=902)
    assert b_pos['delta_sr4_point'] > 10.0
    assert b_pos['ci95_lo'] > 0.0
    assert b_pos['prob_positive'] > 0.99
