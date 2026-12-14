"""Comprehensive test suite for 1h Binance Perpetuals Data Bundle & Mode A Hybrid Execution/Risk Layer.

Verifies:
1. Cached `u16_binance_1h_bundle.npz` existence, exact 36-odd / 15-even schema, finiteness, and SHA-256 integrity.
2. Exact 1h-vs-4h close price & funding reconciliation (zero double-counting) and strict +4h causal metrics lag.
3. Double-purged 1h walk-forward fold splits (168h purge, 4380h val).
4. Pure 1h feature builder prefix causality (0.00e+00) and sign-flip equivariance.
5. Strict causal 4h -> 1h upsampling alignment and 4h-vs-1h step-held wealth/Sharpe parity.
6. Mode A1 / A2 / Pre-Funding Guard / A3 strict 0.00e+00 prefix causality, 0.00e+00 FP32 sign-flip equivariance,
   strict post-brake zero-centering, and hard C0 compliance (`max_coin<=0.18, max_gross<=2.0, max_net<=0.50`).
7. Live Mode A results JSON & SHA-256 integrity.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import CryptoFoldSplit, eval_crypto_weight_matrix, load_crypto_bundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH, MODE_A_RESULTS_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    EVEN_NAMES_1H,
    ODD_NAMES_1H,
    PURGE_BARS_1H,
    SYMBOLS_16,
    HourlyMarketBundle,
    _build_features_from_raw_panels,
    _load_symbol_metrics4h_causal_1h,
    compute_hourly_fold_splits,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    apply_1h_fast_squeeze_brake,
    apply_1h_full_hybrid,
    apply_1h_pre_funding_crowding_guard,
    apply_1h_staggered_volceil,
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)


@pytest.fixture(scope='module')
def bundle_1h() -> HourlyMarketBundle:
    assert DEFAULT_1H_BUNDLE_PATH.is_file(), f'Missing 1h bundle cache: {DEFAULT_1H_BUNDLE_PATH}'
    return load_hourly_bundle(DEFAULT_1H_BUNDLE_PATH, rebuild=False)


@pytest.fixture(scope='module')
def bundle_4h():
    return load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')


def _slice_bundle(b: HourlyMarketBundle, start: int, end: int) -> HourlyMarketBundle:
    return HourlyMarketBundle(
        timestamps=b.timestamps[start:end],
        symbols=list(b.symbols),
        X_odd=b.X_odd[start:end].copy(),
        X_even=b.X_even[start:end].copy(),
        odd_names=list(b.odd_names),
        even_names=list(b.even_names),
        ret1=b.ret1[start:end].copy(),
        funding=b.funding[start:end].copy(),
        v6=b.v6[start:end].copy(),
        vol_ref=b.vol_ref[start:end].copy(),
        cov_shrunk=b.cov_shrunk[start:end].copy(),
        alive=b.alive[start:end].copy(),
        btc_idx=b.btc_idx,
        data_sha256=b.data_sha256,
    )


def _flip_bundle(b: HourlyMarketBundle) -> HourlyMarketBundle:
    return dataclasses.replace(
        b,
        X_odd=(-b.X_odd).astype(np.float32),
        ret1=(-b.ret1).astype(np.float32),
        funding=(-b.funding).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 1. Bundle Integrity, Schema, Reconciliation & Causal Metrics Lag
# ---------------------------------------------------------------------------

def test_hourly_bundle_schema_finite_and_sha256(bundle_1h: HourlyMarketBundle, bundle_4h) -> None:
    assert BARS_PER_YEAR_1H == 8760
    assert PURGE_BARS_1H == 168
    assert bundle_1h.symbols == list(SYMBOLS_16)
    assert bundle_1h.symbols == bundle_4h.symbols
    assert bundle_1h.btc_idx == 0
    assert bundle_1h.timestamps[0] == pd.Timestamp('2021-01-01 00:00:00')
    assert bundle_1h.timestamps[-1] == pd.Timestamp('2026-08-31 23:00:00')
    assert len(bundle_1h.timestamps) == 4 * len(bundle_4h.timestamps) == 49656

    assert bundle_1h.odd_names == list(ODD_NAMES_1H)
    assert bundle_1h.even_names == list(EVEN_NAMES_1H)
    assert bundle_1h.X_odd.shape == (49656, 16, 36)
    assert bundle_1h.X_even.shape == (49656, 16, 15)
    assert bundle_1h.ret1.shape == (49656, 16)
    assert bundle_1h.funding.shape == (49656, 16)
    assert bundle_1h.v6.shape == (49656, 16)
    assert bundle_1h.vol_ref.shape == (49656, 16)
    assert bundle_1h.cov_shrunk.shape == (49656, 16, 16)
    assert bundle_1h.alive.shape == (49656, 16)
    assert bundle_1h.alive.dtype == np.bool_

    for arr in (
        bundle_1h.X_odd, bundle_1h.X_even, bundle_1h.ret1,
        bundle_1h.funding, bundle_1h.v6, bundle_1h.vol_ref, bundle_1h.cov_shrunk,
    ):
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()

    assert float(np.min(bundle_1h.vol_ref)) >= 0.002 - 1e-7
    assert float(np.min(bundle_1h.v6)) >= 0.002 - 1e-7

    # Companion file SHA-256 verification
    sha_file = DEFAULT_1H_BUNDLE_PATH.with_suffix('.npz.sha256')
    assert sha_file.is_file()
    expected_digest = sha_file.read_text(encoding='utf-8').strip().split()[0]
    actual_digest = hashlib.sha256(DEFAULT_1H_BUNDLE_PATH.read_bytes()).hexdigest()
    assert actual_digest == expected_digest


def test_1h_vs_4h_close_and_funding_reconciliation(bundle_1h: HourlyMarketBundle) -> None:
    diag_path = DEFAULT_1H_BUNDLE_PATH.with_name('u16_binance_1h_reconciliation.json')
    assert diag_path.is_file()
    diag = json.loads(diag_path.read_text(encoding='utf-8'))
    recon = diag['reconciliation']

    # Every 4h bar close matches closing 1h bar (03, 07, 11, 15, 19, 23 UTC) to < 1e-3 full-sample & 0.0 on OOS
    assert recon['total_matched_4h_close_bars'] > 190_000
    assert recon['max_close_rel_err'] < 1e-3, f'Close rel err too high: {recon["max_close_rel_err"]}'
    assert recon['oos_max_close_rel_err'] < 1e-6, f'OOS close rel err too high: {recon["oos_max_close_rel_err"]}'
    assert recon['close_gt_1bp_count'] <= 1

    # Zero funding double-counting: raw 1h->4h bucket sums and OOS alive bucket sums match identically
    assert recon['raw_max_funding_4h_bucket_diff'] < 1e-9
    assert recon['oos_max_funding_4h_bucket_diff'] < 1e-6
    assert recon['max_funding_total_diff'] < 1e-9

    # BTCUSDT settles strictly at 00, 08, 16 UTC -> all non-settlement hours MUST be strictly 0.0
    btc_f = bundle_1h.funding[:, bundle_1h.btc_idx]
    non_settle_mask = ~bundle_1h.timestamps.hour.isin([0, 8, 16])
    assert float(np.max(np.abs(btc_f[non_settle_mask]))) == 0.0
    # Verify non-trivial settlements exist at 00, 08, 16 UTC
    assert int(np.sum(np.abs(btc_f[~non_settle_mask]) > 1e-12)) > 5000


def test_metrics4h_strict_plus_4h_causal_completion_lag() -> None:
    """Verify a 4h metrics row labeled open_time=t0 is ONLY observable at t >= t0 + 4h."""
    ts = pd.date_range('2024-06-01 00:00:00', '2024-06-03 23:00:00', freq='1h')
    m_df = _load_symbol_metrics4h_causal_1h('BTCUSDT', ROOT / 'data', ts, ffill_limit=24)

    raw = pd.read_csv(ROOT / 'data' / 'BTCUSDT_metrics4h.csv.gz', usecols=['open_time', 'oi_value', 'top_ls_position'])
    raw['ts'] = pd.to_datetime(raw['open_time'], unit='ms')
    raw = raw.set_index('ts').sort_index()

    t0 = pd.Timestamp('2024-06-02 04:00:00')
    t_prev = t0 - pd.Timedelta(hours=4)
    val_prev = float(raw.loc[t_prev, 'oi_value'])
    val_t0 = float(raw.loc[t0, 'oi_value'])
    assert val_prev != val_t0

    # During [t0, t0+3h], the [t0, t0+4h) row is NOT YET complete -> must still see t_prev!
    for h in range(4):
        obs_t = t0 + pd.Timedelta(hours=h)
        assert float(m_df.loc[obs_t, 'oi_value']) == pytest.approx(val_prev, rel=1e-12)
    # Starting at t0 + 4h, the completed [t0, t0+4h) row becomes observable!
    assert float(m_df.loc[t0 + pd.Timedelta(hours=4), 'oi_value']) == pytest.approx(val_t0, rel=1e-12)


def test_hourly_fold_splits_double_purged(bundle_1h: HourlyMarketBundle) -> None:
    splits = compute_hourly_fold_splits(bundle_1h.timestamps, REFITS)
    assert len(splits) == len(REFITS) == 6
    for sp in splits:
        assert isinstance(sp, CryptoFoldSplit)
        assert sp.purge_bars == 168
        assert sp.train_start < sp.train_end
        assert sp.train_end + 168 <= sp.val_start
        assert sp.val_end - sp.val_start == 4380
        assert sp.val_end + 168 <= sp.test_start
        assert sp.test_start < sp.test_end
    assert bundle_1h.timestamps[splits[0].test_start] == pd.Timestamp('2024-01-01 00:00:00')
    assert splits[-1].test_end == len(bundle_1h.timestamps)


# ---------------------------------------------------------------------------
# 2. Pure Feature Builder Prefix Causality & Sign-Flip Equivariance
# ---------------------------------------------------------------------------

def test_feature_builder_prefix_causality_and_sign_equivariance() -> None:
    rng = np.random.default_rng(20261212)
    T, N = 800, 16
    ts = pd.date_range('2024-01-01 00:00:00', periods=T, freq='1h')
    syms = list(SYMBOLS_16)

    log_ret = rng.normal(0.0, 0.008, size=(T, N))
    log_c = np.cumsum(log_ret, axis=0)
    close = np.exp(log_c) * 100.0
    qvol = np.exp(rng.normal(15.0, 0.7, size=(T, N)))
    tb_ratio = rng.uniform(0.25, 0.75, size=(T, N))
    tb_qvol = qvol * tb_ratio
    prem = rng.normal(0.0, 0.001, size=(T, N))
    funding = np.where((ts.hour.to_numpy() % 8 == 0)[:, None], rng.normal(0.0, 0.0003, size=(T, N)), 0.0)
    oi_val = np.exp(rng.normal(19.0, 0.3, size=(T, N)))
    ls_top_acc = np.exp(rng.normal(0.0, 0.3, size=(T, N)))
    ls_top_pos = np.exp(rng.normal(0.0, 0.3, size=(T, N)))
    ls_glob = np.exp(rng.normal(0.0, 0.3, size=(T, N)))

    b_clean = _build_features_from_raw_panels(
        ts, syms, close, qvol, tb_qvol, prem, funding, oi_val, ls_top_acc, ls_top_pos, ls_glob
    )

    # A. Prefix causality: poison everything after T_cut
    T_cut = 520
    close_p = close.copy(); close_p[T_cut + 1:] *= 9.5
    qvol_p = qvol.copy(); qvol_p[T_cut + 1:] *= 50.0
    tb_p = tb_qvol.copy(); tb_p[T_cut + 1:] = 0.0
    prem_p = prem.copy(); prem_p[T_cut + 1:] = 0.05
    fund_p = funding.copy(); fund_p[T_cut + 1:] = -0.02
    oi_p = oi_val.copy(); oi_p[T_cut + 1:] *= 0.01
    ls1_p = ls_top_acc.copy(); ls1_p[T_cut + 1:] = 4.9
    ls2_p = ls_top_pos.copy(); ls2_p[T_cut + 1:] = 0.21
    ls3_p = ls_glob.copy(); ls3_p[T_cut + 1:] = 4.8

    b_poison = _build_features_from_raw_panels(
        ts, syms, close_p, qvol_p, tb_p, prem_p, fund_p, oi_p, ls1_p, ls2_p, ls3_p
    )
    assert float(np.max(np.abs(b_clean.X_odd[:T_cut + 1] - b_poison.X_odd[:T_cut + 1]))) == 0.0
    assert float(np.max(np.abs(b_clean.X_even[:T_cut + 1] - b_poison.X_even[:T_cut + 1]))) == 0.0
    assert float(np.max(np.abs(b_clean.ret1[:T_cut + 1] - b_poison.ret1[:T_cut + 1]))) == 0.0
    assert float(np.max(np.abs(b_clean.v6[:T_cut + 1] - b_poison.v6[:T_cut + 1]))) == 0.0
    assert float(np.max(np.abs(b_clean.vol_ref[:T_cut + 1] - b_poison.vol_ref[:T_cut + 1]))) == 0.0
    assert float(np.max(np.abs(b_clean.cov_shrunk[:T_cut + 1] - b_poison.cov_shrunk[:T_cut + 1]))) == 0.0

    # B. Exact sign-oddness of all 36 X_odd channels & sign-evenness of all 15 X_even channels
    close_flip = np.exp(-log_c) * 100.0
    tb_flip = qvol - tb_qvol
    b_flip = _build_features_from_raw_panels(
        ts, syms, close_flip, qvol, tb_flip, -prem, -funding, oi_val,
        1.0 / ls_top_acc, 1.0 / ls_top_pos, 1.0 / ls_glob,
    )
    odd_err = float(np.max(np.abs(b_clean.X_odd + b_flip.X_odd)))
    even_err = float(np.max(np.abs(b_clean.X_even - b_flip.X_even)))
    assert odd_err < 1e-5, f'X_odd sign-oddness violation: max_err={odd_err}'
    assert even_err < 1e-5, f'X_even sign-evenness violation: max_err={even_err}'


# ---------------------------------------------------------------------------
# 3. Causal 4h -> 1h Upsampling & 4h-vs-1h Wealth/Sharpe Parity
# ---------------------------------------------------------------------------

def test_upsample_4h_causal_alignment_and_parity(bundle_4h, bundle_1h: HourlyMarketBundle) -> None:
    # Exact timestamp alignment unit check
    t4 = pd.date_range('2024-01-01 00:00:00', periods=4, freq='4h')
    t1 = pd.date_range('2024-01-01 00:00:00', periods=16, freq='1h')
    w4 = np.arange(1, 5, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32)
    w1 = upsample_4h_weights_causal(w4, t4, t1)

    # Hours 00, 01, 02 have not seen close of 4h bar 00:00 yet -> 0.0
    assert np.all(w1[:3] == 0.0)
    # 4h bar 00:00 closes at 04:00 == close of 1h bar 03:00 -> held on 03, 04, 05, 06
    assert np.all(w1[3:7] == 1.0)
    assert np.all(w1[7:11] == 2.0)
    assert np.all(w1[11:15] == 3.0)
    assert np.all(w1[15:16] == 4.0)

    # Real frozen 4h champion parity test: V15_Fam1 step-held on 1h vs 4h accounting
    v15_p = NEXT_CKPT_ROOT / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz'
    assert v15_p.is_file()
    w4_v15 = load_weights_4h_from_npz(v15_p)
    m4 = eval_crypto_weight_matrix(bundle_4h, w4_v15)
    w1_v15 = upsample_4h_weights_causal(w4_v15, bundle_4h.timestamps, bundle_1h.timestamps)
    m1 = eval_crypto_1h_weight_matrix(bundle_1h, w1_v15)

    # Holding 4h weights constant across 4 constituent 1h bars reproduces 4h wealth, funding, turnover, & daily SR closely
    assert abs(m4['cost1']['tot_ret_pct'] - m1['cost1']['tot_ret_pct']) < 1.5
    assert abs(m4['cost1']['funding_pnl_pct'] - m1['cost1']['funding_pnl_pct']) < 0.15
    assert abs(m4['cost1']['ann_turnover_x'] - m1['cost1']['ann_turnover_x']) < 0.25
    assert abs(m4['cost1']['sharpe_1d'] - m1['cost1']['sharpe_1d']) < 0.08


# ---------------------------------------------------------------------------
# 4. Mode A1 / A2 / Pre-Funding Guard / A3 Causality, Symmetry & C0 Hard Caps
# ---------------------------------------------------------------------------

def test_mode_a_strict_prefix_causality(bundle_1h: HourlyMarketBundle, bundle_4h) -> None:
    """Poisoning all future bars t > T_cut MUST produce 0.00e+00 change for t <= T_cut across all Mode A overlays."""
    v15_p = NEXT_CKPT_ROOT / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz'
    w4_v15 = load_weights_4h_from_npz(v15_p)
    w1_full = upsample_4h_weights_causal(w4_v15, bundle_4h.timestamps, bundle_1h.timestamps)

    # Take a 1000-hour OOS slice starting 2024-06-01
    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2024-06-01 00:00:00')))
    s1 = s0 + 1000
    T_cut = 600
    b_sub = _slice_bundle(bundle_1h, s0, s1)
    w_sub = w1_full[s0:s1].copy()

    # Poison everything strictly after T_cut
    b_poi = _slice_bundle(bundle_1h, s0, s1)
    b_poi.X_odd[T_cut + 1:] = -3.7
    b_poi.X_even[T_cut + 1:] = 4.2
    b_poi.ret1[T_cut + 1:] = -0.22
    b_poi.funding[T_cut + 1:] = 0.015
    b_poi.v6[T_cut + 1:] = 0.45
    b_poi.vol_ref[T_cut + 1:] = 0.002
    b_poi.cov_shrunk[T_cut + 1:] *= 25.0
    w_poi = w_sub.copy()
    w_poi[T_cut + 1:] = -0.17

    overlays = [
        ('A1_staggered_volceil', lambda b, w: apply_1h_staggered_volceil(b, w, n_phases=8, vol_ceil_ann=0.085, max_mult=2.5)),
        ('A2_fast_squeezebrake', lambda b, w: apply_1h_fast_squeeze_brake(b, w, brake_strength=0.45, ema_cover=0.75)),
        ('A_prefund_guard', lambda b, w: apply_1h_pre_funding_crowding_guard(b, w, guard_strength=0.45)),
        ('A3_full_hybrid', lambda b, w: apply_1h_full_hybrid(b, w, n_phases=8, vol_ceil_ann=0.085, max_mult=2.5)),
    ]
    for name, fn in overlays:
        out_clean = fn(b_sub, w_sub)
        out_poi = fn(b_poi, w_poi)
        diff = float(np.max(np.abs(out_clean[:T_cut + 1] - out_poi[:T_cut + 1])))
        assert diff == 0.0, f'{name} violated 0.00e+00 prefix causality: max_diff={diff}'


def test_mode_a_exact_sign_flip_equivariance_and_c0_compliance(bundle_1h: HourlyMarketBundle, bundle_4h) -> None:
    """Verify exact 0.00e+00 FP32 sign-flip equivariance and hard C0 caps across all Mode A overlays."""
    v15_p = NEXT_CKPT_ROOT / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz'
    w4_v15 = load_weights_4h_from_npz(v15_p)
    w1_full = upsample_4h_weights_causal(w4_v15, bundle_4h.timestamps, bundle_1h.timestamps)

    s0 = int(bundle_1h.timestamps.searchsorted(pd.Timestamp('2024-11-01 00:00:00')))
    s1 = s0 + 1200
    b_pos = _slice_bundle(bundle_1h, s0, s1)
    # Inject a dead coin on bars 100..150 to verify dead-coin zeroing
    b_pos.alive[100:150, 3] = False
    b_neg = _flip_bundle(b_pos)
    w_pos = w1_full[s0:s1].copy()
    w_neg = (-w_pos).astype(np.float32)

    overlays = [
        ('A1_staggered_volceil', lambda b, w: apply_1h_staggered_volceil(b, w, n_phases=8, vol_ceil_ann=0.085, max_mult=2.5)),
        ('A2_fast_squeezebrake', lambda b, w: apply_1h_fast_squeeze_brake(b, w, brake_strength=0.45, ema_cover=0.75)),
        ('A_prefund_guard', lambda b, w: apply_1h_pre_funding_crowding_guard(b, w, guard_strength=0.45)),
        ('A3_full_hybrid', lambda b, w: apply_1h_full_hybrid(b, w, n_phases=8, vol_ceil_ann=0.085, max_mult=2.5)),
    ]
    for name, fn in overlays:
        out_pos = fn(b_pos, w_pos)
        out_neg = fn(b_neg, w_neg)
        assert np.isfinite(out_pos).all()
        sym_err = float(np.max(np.abs(out_pos + out_neg)))
        assert sym_err == 0.0, f'{name} violated 0.00e+00 sign-flip equivariance: max_err={sym_err}'

        # Hard C0 compliance on every bar
        assert float(np.max(np.abs(out_pos))) <= 0.18 + 1e-6, f'{name} breached max_coin'
        assert float(np.max(np.sum(np.abs(out_pos), axis=1))) <= 2.0 + 1e-5, f'{name} breached max_gross'
        assert float(np.max(np.abs(np.sum(out_pos, axis=1)))) <= 0.50 + 1e-5, f'{name} breached max_net'
        assert float(np.max(np.abs(out_pos[~b_pos.alive]))) == 0.0, f'{name} non-zero dead coin weight'

    # Stress C0 test under extreme unscaled random weights (10x normal)
    rng = np.random.default_rng(42)
    w_extreme = (rng.normal(0.0, 2.0, size=w_pos.shape)).astype(np.float32)
    w_ex_out = apply_1h_full_hybrid(b_pos, w_extreme, n_phases=8, vol_ceil_ann=0.12, max_mult=3.5)
    assert float(np.max(np.abs(w_ex_out))) <= 0.18 + 1e-6
    assert float(np.max(np.sum(np.abs(w_ex_out), axis=1))) <= 2.0 + 1e-5
    assert float(np.max(np.abs(np.sum(w_ex_out, axis=1)))) <= 0.50 + 1e-5
    assert float(np.max(np.abs(w_ex_out[~b_pos.alive]))) == 0.0

    # Strict post-brake zero-centering test on single-coin synthetic squeeze
    b_sq = _slice_bundle(bundle_1h, s0, s0 + 48)
    b_sq.alive[:] = True
    odd_idx = {k: i for i, k in enumerate(b_sq.odd_names)}
    b_sq.X_odd[:, :, odd_idx['p_mom6h']] = 0.0
    b_sq.X_odd[:, :, odd_idx['p_mom24h']] = 0.0
    b_sq.X_odd[:, :, odd_idx['c_basis_prem1h']] = 0.0
    b_sq.X_odd[:, :, odd_idx['c_basis_prem6h']] = 0.0
    b_sq.v6[:] = b_sq.vol_ref
    # Trigger extreme short squeeze on coin 4 (XRP) at bar 10
    b_sq.X_odd[10:20, 4, odd_idx['p_mom6h']] = 0.95
    b_sq.X_odd[10:20, 4, odd_idx['p_mom24h']] = 0.95
    b_sq.X_odd[10:20, 4, odd_idx['c_basis_prem1h']] = 0.95
    b_sq.v6[10:20, 4] = b_sq.vol_ref[10:20, 4] * 3.0
    w_init = np.zeros((48, 16), dtype=np.float32)
    w_init[:, :8] = -0.10
    w_init[:, 8:] = 0.10
    w_braked = apply_1h_fast_squeeze_brake(b_sq, w_init, brake_strength=0.50, ema_cover=0.80)
    # Coin 4 short must have been reduced in magnitude AND post-brake portfolio remains zero-centered!
    assert abs(float(w_braked[12, 4])) < 0.08
    assert float(np.max(np.abs(np.sum(w_braked[10:20], axis=1)))) < 1e-5


# ---------------------------------------------------------------------------
# 5. Live Mode A Results Artifact Integrity & C0 Audit
# ---------------------------------------------------------------------------

def test_mode_a_results_json_and_sha256() -> None:
    assert MODE_A_RESULTS_PATH.is_file(), f'Missing Mode A results JSON: {MODE_A_RESULTS_PATH}'
    sha_path = MODE_A_RESULTS_PATH.with_suffix('.json.sha256')
    assert sha_path.is_file(), f'Missing Mode A SHA-256: {sha_path}'
    expected = sha_path.read_text(encoding='utf-8').strip().split()[0]
    actual = hashlib.sha256(MODE_A_RESULTS_PATH.read_bytes()).hexdigest()
    assert actual == expected

    rep = json.loads(MODE_A_RESULTS_PATH.read_text(encoding='utf-8'))
    assert 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h' in rep['champions']
    assert 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h' in rep['champions']
    assert 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5' in rep['champions']

    for cname, entry in rep['champions'].items():
        for tag, m in entry['metrics_1h'].items():
            for req in ('cost0', 'cost1', 'cost2', 'stress_and_breadth', 'bear_sr_1x', 'subperiods_6', 'risk_and_bias_audit'):
                assert req in m, f'Missing {req} in {cname}/{tag}'
            aud = m['risk_and_bias_audit']
            assert aud['dead_coin_max_abs_w'] == 0.0
            assert aud['pre_oos_max_abs_w'] == 0.0
            assert aud['max_coin_abs'] <= 0.18 + 1e-4
            assert aud['max_gross'] <= 2.0 + 1e-4
            assert aud['max_abs_net'] <= 0.50 + 1e-4
