"""Turnkey 1-Command Colab Benchmark Executor for `colab_bench_spec.json` (`Opt-16` Ready).

CLOUD RULE V4 GUARD:
  - On Mac (`--synthetic-smoke`, default): runs a complete < 1.5s end-to-end smoke check on tiny
    synthetic tensors (`T=64, N=8`) verifying zero import/key/JSON bugs with ZERO historical loads.
  - On Colab (`--allow-cloud-full-run`): executes ALL 5 historical benchmark jobs (`v18_bench_01..05`)
    strictly on `<= 2026-09-01` frozen `u16`, `u44_midcap` (`u60` minus `u16`), and `u60` bundles,
    and writes `COLAB_V18_BENCH_RESULTS.json` inside `opt_lab/agent03_v17_features/`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    CryptoMarketBundle,
    compute_crypto_fold_splits,
    eval_crypto_weight_matrix,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_feature_full,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    portfolio_1x_oos_returns,
    signal_to_c0_weights,
    verify_panel_invariants,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.run_round3_benchmark import (
    _pack_m,
    _paired_block_bootstrap_delta,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v17_physics_features import (
    compute_v17_new_physics_panels,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
    V18_CROSSFREQ_EVEN_NAMES,
    V18_CROSSFREQ_ODD_NAMES,
    V18_EXP_MIDCAP_ODD_NAMES,
    V18_NEW_EVEN_NAMES,
    V18_NEW_ODD_NAMES,
    V18_PURE_ODD_DIM,
    causal_even_gate_route_v18,
    compute_v18_crossfreq_1h_to_4h_panels,
    compute_v18_experimental_midcap_laws,
    compute_v18_universal_physics_panels,
    compute_v18_zero_rl_composites,
)


def make_u44_midcap_bundle(b60: CryptoMarketBundle, b16: CryptoMarketBundle) -> CryptoMarketBundle:
    """Slice u60 strictly outside u16 (44 midcap coins, btc_idx=-1, btc_ref_ret1=None)."""
    u16_set = set(b16.symbols)
    keep = [i for i, s in enumerate(b60.symbols) if s not in u16_set]
    b44 = copy.copy(b60)
    b44.symbols = [b60.symbols[i] for i in keep]
    b44.btc_idx = -1
    for attr in ('alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'X_odd', 'X_even'):
        setattr(b44, attr, np.take(getattr(b60, attr), keep, axis=1).copy())
    b44.cov_shrunk = np.take(np.take(b60.cov_shrunk, keep, axis=1), keep, axis=2).copy()
    if hasattr(b44, 'btc_ref_ret1'):
        delattr(b44, 'btc_ref_ret1')
    return b44


def make_oi_zeroed_bundle(bundle: CryptoMarketBundle) -> CryptoMarketBundle:
    """Zero ALL OI & LSR channels (`X_odd[:,:,30:35]`, `X_even[:,:,[7,8,9,13]]`)."""
    b = copy.copy(bundle)
    b.X_odd = bundle.X_odd.copy()
    b.X_even = bundle.X_even.copy()
    b.X_odd[:, :, 30:35] = 0.0
    b.X_even[:, :, [7, 8, 9, 13]] = 0.0
    return b


def make_spot_no_basis_bundle(bundle: CryptoMarketBundle) -> CryptoMarketBundle:
    """Zero ALL OI, LSR, Funding & Basis channels (pure OHLCV+Vol spot regime)."""
    b = make_oi_zeroed_bundle(bundle)
    b.funding = np.zeros_like(bundle.funding)
    b.X_odd[:, :, 19:30] = 0.0
    b.X_even[:, :, [10, 11, 12, 15]] = 0.0
    return b


def build_v18_staggered_zero_rl_weights(
    bundle: CryptoMarketBundle,
    *,
    composite: str = 'V18_Pure10_OI_Free',
    rebalance_bars: int = 12,
    start: str | None = None,
    end: str | None = None,
    core_es_min_alive: int = 24,
) -> np.ndarray:
    """Drop-in Zero-Phase-Luck, C0-compliant staggered zero-RL V18 weight matrix `[T, N]` for Colab ensembles.

    Averages across all K = `rebalance_bars` rebalance phases (p = 0..K-1) so phase-timing luck is
    identically zero, convexity preserves exact C0 bounds (net<=0.05, gross<=2.0, cap<=0.18, dead=0),
    and `V18_Pure10_OI_Free` has bit-exact 0.00e+00 OI/LSR/Basis/BTC immunity!
    """
    od, _, masks = compute_v18_universal_physics_panels(bundle, core_es_min_alive=core_es_min_alive)
    comps = compute_v18_zero_rl_composites(od, masks)
    if composite not in comps:
        raise ValueError(f'Unknown V18 composite {composite!r}; choose from {sorted(comps)}')
    sig = comps[composite]
    reb = max(int(rebalance_bars), 1)
    ema = min(0.28 * (reb / 6.0), 0.75)
    s_use = start if start is not None else str(bundle.timestamps[0])
    e_use = end if end is not None else str(bundle.timestamps[-1] + pd.Timedelta(hours=4))
    ws = [
        signal_to_c0_weights(bundle, sig, start=s_use, end=e_use, rebalance_bars=reb, ema_alpha=ema, phase=p)
        for p in range(reb)
    ]
    return np.mean(ws, axis=0).astype(np.float32)


def _panel_fn_v18(b: CryptoMarketBundle) -> tuple[np.ndarray, np.ndarray]:
    od, ev, _ = compute_v18_universal_physics_panels(b, core_es_min_alive=24)
    return od, ev


def _eval_sig_with_lag(bundle: CryptoMarketBundle, sig: np.ndarray, *, reb: int = 6, lag_bars: int = 0) -> dict:
    s_use = sig if lag_bars == 0 else np.vstack([np.zeros((lag_bars, sig.shape[1]), dtype=sig.dtype), sig[:-lag_bars]])
    ema = min(0.28 * (reb / 6.0), 0.75)
    w = signal_to_c0_weights(bundle, s_use, rebalance_bars=reb, ema_alpha=ema)
    m = _pack_m(eval_crypto_weight_matrix(bundle, w))
    m['ret_1x'] = portfolio_1x_oos_returns(bundle, w)
    m['weights'] = w
    return m


def _staggered_c0_weights(bundle: CryptoMarketBundle, sig: np.ndarray, reb: int) -> tuple[np.ndarray, dict]:
    ema = min(0.28 * (reb / 6.0), 0.75)
    ws, srs = [], []
    for p in range(reb):
        wp = signal_to_c0_weights(bundle, sig, rebalance_bars=reb, ema_alpha=ema, phase=p)
        ws.append(wp)
        srs.append(float(_pack_m(eval_crypto_weight_matrix(bundle, wp))['sr_1x']))
    w_stag = np.mean(ws, axis=0).astype(np.float32)
    arr = np.asarray(srs, dtype=np.float64)
    summary = {
        'p0': round(float(arr[0]), 3),
        'min': round(float(arr.min()), 3),
        'median': round(float(np.median(arr)), 3),
        'mean': round(float(arr.mean()), 3),
        'max': round(float(arr.max()), 3),
        'std': round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
        'staggered': _pack_m(eval_crypto_weight_matrix(bundle, w_stag)),
    }
    return w_stag, summary


def _purged_6fold_meta(bundle: CryptoMarketBundle, panel: np.ndarray, *, reb: int = 6) -> dict:
    T, N, M = panel.shape
    ema = min(0.28 * (reb / 6.0), 0.75)
    law_rets = np.zeros((T, M), dtype=np.float64)
    for m_i in range(M):
        wm = signal_to_c0_weights(bundle, panel[:, :, m_i], start=TRAIN_START, end=OOS_END, rebalance_bars=reb, ema_alpha=ema)
        w_prev = np.zeros_like(wm)
        w_prev[1:] = wm[:-1]
        dw = np.abs(wm - w_prev)
        gross_r = (w_prev * bundle.ret1).sum(axis=1) + (w_prev * bundle.funding).sum(axis=1)
        cost_r = 0.0006 * dw.sum(axis=1) + 0.0020 * (bundle.vol_ref * (dw ** 1.5)).sum(axis=1)
        law_rets[:, m_i] = gross_r - cost_r

    splits = compute_crypto_fold_splits(bundle.timestamps)
    tr0 = int(bundle.timestamps.searchsorted(pd.Timestamp(TRAIN_START), side='left'))
    methods = ['EW_1overM', 'Purged_PosSR', 'Purged_InvVol_PosSR', 'Purged_NNRidge_L2', 'Purged_NNRidge_L10']
    sig_meta = {k: np.zeros((T, N), dtype=np.float64) for k in methods}
    for sp in splits:
        R = law_rets[max(tr0, sp.train_start):sp.val_end]
        mu = R.mean(axis=0)
        sd = np.maximum(R.std(axis=0, ddof=1), 1e-8)
        sr = mu / sd * math.sqrt(float(BARS_PER_YEAR))
        w_ew = np.ones(M) / float(M)
        psr = np.maximum(sr, 0.0)
        w_psr = psr / psr.sum() if psr.sum() > 1e-8 else w_ew
        iv = psr / sd
        w_iv = iv / iv.sum() if iv.sum() > 1e-8 else w_ew
        Rz = R / sd[None, :]
        cov_z = (Rz.T @ Rz) / max(len(Rz) - 1, 1)
        mu_z = Rz.mean(axis=0)
        def _nnr(lam: float) -> np.ndarray:
            raw = np.maximum(np.linalg.solve(cov_z + lam * np.eye(M), mu_z), 0.0)
            return raw / raw.sum() if raw.sum() > 1e-8 else w_ew
        w_map = {'EW_1overM': w_ew, 'Purged_PosSR': w_psr, 'Purged_InvVol_PosSR': w_iv, 'Purged_NNRidge_L2': _nnr(2.0), 'Purged_NNRidge_L10': _nnr(10.0)}
        sl = slice(sp.test_start, sp.test_end)
        for meth, wv in w_map.items():
            sig_meta[meth][sl] = np.tensordot(panel[sl], wv, axes=([2], [0]))

    out = {}
    ret_ew = None
    for meth in methods:
        w = signal_to_c0_weights(bundle, sig_meta[meth], start=OOS_START, end=OOS_END, rebalance_bars=reb, ema_alpha=ema)
        m = _pack_m(eval_crypto_weight_matrix(bundle, w))
        r1 = portfolio_1x_oos_returns(bundle, w)
        bt = None if meth == 'EW_1overM' else _paired_block_bootstrap_delta(r1, ret_ew, block_len=42, n_boot=2000, seed=1890)
        if meth == 'EW_1overM':
            ret_ew = r1
        out[meth] = {'oos': m, 'boot_vs_EW': bt}
    return out


def run_synthetic_smoke() -> dict:
    """Cloud Rule V4 Mac-safe < 1.5s end-to-end synthetic smoke check (T=64, N=8)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(18001)
    T, N = 64, 8
    ts = pd.date_range('2025-01-01', periods=T, freq='4h', tz='UTC')
    alive = np.ones((T, N), dtype=bool)
    alive[:16, -1] = False
    vol_ref = rng.uniform(0.015, 0.03, size=(T, N)).astype(np.float32)
    v6 = (vol_ref * rng.uniform(0.8, 1.2, size=(T, N))).astype(np.float32)
    ret1 = np.where(alive, rng.normal(0.0, 0.02, size=(T, N)), 0.0).astype(np.float32)
    xo = np.where(alive[:, :, None], np.clip(rng.normal(0.0, 0.4, size=(T, N, MARKET_ODD_DIM)), -0.95, 0.95), 0.0).astype(np.float32)
    xo[:, :, 0] = np.where(alive, np.tanh(ret1 / (2.0 * vol_ref)), 0.0).astype(np.float32)
    xe = np.where(alive[:, :, None], np.clip(rng.normal(0.0, 0.5, size=(T, N, MARKET_EVEN_DIM)), -2.0, 2.0), 0.0).astype(np.float32)
    b = CryptoMarketBundle(
        timestamps=ts, symbols=[f'M{i}' for i in range(N)], btc_idx=-1, alive=alive,
        ret1=ret1, funding=np.zeros((T, N), dtype=np.float32), vol_ref=vol_ref, v6=v6,
        btc_beta=np.ones((T, N), dtype=np.float32),
        cov_shrunk=np.broadcast_to((np.eye(N) * 0.0004)[None], (T, N, N)).astype(np.float32).copy(),
        X_odd=xo, X_even=xe, data_sha256='smoke',
    )
    b_no_oi = make_oi_zeroed_bundle(b)
    b_spot = make_spot_no_basis_bundle(b)
    o1, e1, m1 = compute_v18_universal_physics_panels(b, core_es_min_alive=16)
    o2, e2, _ = compute_v18_universal_physics_panels(b_no_oi, core_es_min_alive=16)
    o3, e3, m3 = compute_v18_universal_physics_panels(b_spot, core_es_min_alive=16)
    c1 = compute_v18_zero_rl_composites(o1, m1)
    c3 = compute_v18_zero_rl_composites(o3, m3)
    rs1, thr1 = causal_even_gate_route_v18(o1, e1, b.alive, m1)
    exp1 = compute_v18_experimental_midcap_laws(b, min_alive=16)
    exp2 = compute_v18_experimental_midcap_laws(b_spot, min_alive=16)
    al1_s = np.repeat(alive, 4, axis=0)
    r1h_s = np.where(al1_s, rng.normal(0.0, 0.01, size=(4 * T, N)), 0.0).astype(np.float32)
    cf_o, cf_e = compute_v18_crossfreq_1h_to_4h_panels(r1h_s, vol_ref, al1_s, alive)
    res = {
        'mode': 'synthetic_smoke',
        'elapsed_sec': round(time.perf_counter() - t0, 3),
        'shape_odd': list(o1.shape),
        'shape_even': list(e1.shape),
        'shape_exp_midcap': list(exp1.shape),
        'shape_cf_odd': list(cf_o.shape),
        'shape_cf_even': list(cf_e.shape),
        'oi_zero_max_diff': float(max(np.max(np.abs(o1 - o2)), np.max(np.abs(e1 - e2)))),
        'spot_pure10_max_diff': float(np.max(np.abs(o1[:, :, :V18_PURE_ODD_DIM] - o3[:, :, :V18_PURE_ODD_DIM]))),
        'spot_exp_midcap_max_diff': float(np.max(np.abs(exp1 - exp2))),
        'spot_fallback_diff': float(np.max(np.abs(c3['V18_All14_Universal'] - c3['V18_Pure10_OI_Free']))),
        'router_finite': bool(np.isfinite(rs1).all() and np.isfinite(thr1).all()),
        'cf_finite': bool(np.isfinite(cf_o).all() and np.isfinite(cf_e).all()),
        'composites_finite': all(bool(np.isfinite(v).all()) for v in c1.values()),
    }
    assert res['oi_zero_max_diff'] == 0.0
    assert res['spot_pure10_max_diff'] == 0.0
    assert res['spot_exp_midcap_max_diff'] == 0.0
    assert res['spot_fallback_diff'] == 0.0
    assert res['router_finite'] and res['cf_finite'] and res['composites_finite']
    return res


def run_cloud_full_benchmark() -> dict:
    """Execute ALL 5 historical Colab benchmark jobs (`v18_bench_01..05`) strictly on <= 2026-09-01."""
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent
    b60, b16, _, v16_rets_1x = load_bundles_and_v16()
    b44 = make_u44_midcap_bundle(b60, b16)
    b44_no_oi = make_oi_zeroed_bundle(b44)
    b44_spot = make_spot_no_basis_bundle(b44)

    # Job 1: Cross-Universe & Missing-OI / Spot Invariants
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3000])
    invs = {
        'u16': verify_panel_invariants(_panel_fn_v18, b16, cut=6500, seed=18101),
        'u44_midcap': verify_panel_invariants(_panel_fn_v18, b44, cut=6500, seed=18102),
        'u60_slice': verify_panel_invariants(_panel_fn_v18, b60_s, cut=1500, seed=18103),
    }
    od16, ev16, m16 = compute_v18_universal_physics_panels(b16)
    od44, ev44, m44 = compute_v18_universal_physics_panels(b44)
    od60, ev60, m60 = compute_v18_universal_physics_panels(b60)
    od44_no_oi, ev44_no_oi, _ = compute_v18_universal_physics_panels(b44_no_oi)
    od44_spot, _, _ = compute_v18_universal_physics_panels(b44_spot)
    oi_diff_44 = float(max(np.max(np.abs(od44 - od44_no_oi)), np.max(np.abs(ev44 - ev44_no_oi))))
    spot_pure_diff_44 = float(np.max(np.abs(od44[:, :, :V18_PURE_ODD_DIM] - od44_spot[:, :, :V18_PURE_ODD_DIM])))
    assert all(v['all_pass'] for v in invs.values()), invs
    assert oi_diff_44 == 0.0 and spot_pure_diff_44 == 0.0

    # Job 2: Strict Pre-2024 Train-Locked Per-Law & Composite Alpha across u16, u44_midcap, u60
    r4_16, _ = compute_v17_new_physics_panels(b16)
    r4_44, _ = compute_v17_new_physics_panels(b44)
    r4_60, _ = compute_v17_new_physics_panels(b60)
    nb7_idx = [4, 5, 6, 7, 9, 10, 11]
    v15_odd16 = get_v15_odd_panel(b16)

    per_law = {}
    for ch, name in enumerate(V18_NEW_ODD_NAMES):
        tr16 = eval_window_sharpe_fast(b16, signal_to_c0_weights(b16, od16[:, :, ch], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
        tr44 = eval_window_sharpe_fast(b44, signal_to_c0_weights(b44, od44[:, :, ch], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
        tr60 = eval_window_sharpe_fast(b60, signal_to_c0_weights(b60, od60[:, :, ch], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END)
        ev_full = eval_feature_full(b16, b60, od16[:, :, ch], od60[:, :, ch], v16_rets_1x, v15_odd16)
        o44 = _pack_m(eval_crypto_weight_matrix(b44, signal_to_c0_weights(b44, od44[:, :, ch])))
        per_law[name] = {'train': {'u16': tr16, 'u44': tr44, 'u60': tr60}, 'oos_u16_u60': ev_full, 'oos_u44': o44}

    c16 = compute_v18_zero_rl_composites(od16, m16)
    c44 = compute_v18_zero_rl_composites(od44, m44)
    c60 = compute_v18_zero_rl_composites(od60, m60)
    c16['V17_R4_NonBas7'] = np.mean(r4_16[:, :, nb7_idx], axis=-1)
    c44['V17_R4_NonBas7'] = np.mean(r4_44[:, :, nb7_idx], axis=-1)
    c60['V17_R4_NonBas7'] = np.mean(r4_60[:, :, nb7_idx], axis=-1)
    c16['V17_R4_13Law'] = np.mean(r4_16, axis=-1)
    c44['V17_R4_13Law'] = np.mean(r4_44, axis=-1)
    c60['V17_R4_13Law'] = np.mean(r4_60, axis=-1)

    composites = {}
    for cname in c16:
        e16 = _eval_sig_with_lag(b16, c16[cname], reb=6, lag_bars=0)
        e44 = _eval_sig_with_lag(b44, c44[cname], reb=6, lag_bars=0)
        e60 = _eval_sig_with_lag(b60, c60[cname], reb=6, lag_bars=0)
        l24 = _eval_sig_with_lag(b16, c16[cname], reb=6, lag_bars=6)
        l48 = _eval_sig_with_lag(b16, c16[cname], reb=6, lag_bars=12)
        composites[cname] = {
            'u16_oos': {k: v for k, v in e16.items() if k not in ('ret_1x', 'weights')},
            'u44_oos': {k: v for k, v in e44.items() if k not in ('ret_1x', 'weights')},
            'u60_oos': {k: v for k, v in e60.items() if k not in ('ret_1x', 'weights')},
            'lag24h_ret': round(l24['sr_0x'] / max(e16['sr_0x'], 1e-6), 3),
            'lag48h_ret': round(l48['sr_0x'] / max(e16['sr_0x'], 1e-6), 3),
            'corr_F1': round(float(np.corrcoef(e16['ret_1x'], v16_rets_1x['V16_Fam1'])[0, 1]), 3),
        }

    # Job 3: 12-Phase Stagger & 6-Ensemble Grand Apex Bootstrap
    stagger = {}
    w_p10_stag48 = None
    for sname in ('V18_Pure10_OI_Free', 'V18_All14_Universal'):
        stagger[sname] = {}
        for reb in (6, 12, 18):
            ws16, sm16 = _staggered_c0_weights(b16, c16[sname], reb)
            _, sm44 = _staggered_c0_weights(b44, c44[sname], reb)
            _, sm60 = _staggered_c0_weights(b60, c60[sname], reb)
            stagger[sname][f'reb_{reb*4}h'] = {'u16': sm16, 'u44': sm44, 'u60': sm60}
            if sname == 'V18_Pure10_OI_Free' and reb == 12:
                w_p10_stag48 = ws16

    grand_files = [
        ('V16_Fam1', 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz', 'val_gated_weights'),
        ('V16_WtEns_48S', 'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake_oos.npz', 'weights_4h'),
        ('V13toV16_PureNext', 'V13toV16_PureNext_OrthoPhysics_Apex_oos.npz', 'weights_4h'),
        ('V7toV16_PreReg_40F', 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz', 'weights_4h'),
        ('V7toV16_Hier2L_8p5', 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz', 'weights_4h'),
        ('V7toV16_Stag12_8p5', 'V7toV16_GrandApex_Stag12_DVolCorr_Bal_8p5_oos.npz', 'weights_4h'),
    ]
    w_nb7 = signal_to_c0_weights(b16, c16['V17_R4_NonBas7'])
    grand_boot = {}
    for ei, (gn, fn, key) in enumerate(grand_files):
        with np.load(NEXT_CKPT_ROOT / 'v16' / fn, allow_pickle=False) as z:
            wg = np.asarray(z[key], dtype=np.float32)
        rg = portfolio_1x_oos_returns(b16, wg)
        wb_v18 = (0.85 * wg + 0.15 * 0.35 * w_p10_stag48).astype(np.float32)
        wb_v17 = (0.85 * wg + 0.15 * 0.35 * w_nb7).astype(np.float32)
        r_v18 = portfolio_1x_oos_returns(b16, wb_v18)
        r_v17 = portfolio_1x_oos_returns(b16, wb_v17)
        grand_boot[gn] = {
            'base': _pack_m(eval_crypto_weight_matrix(b16, wg)),
            'plus15_v18_pure10_stag48h': _pack_m(eval_crypto_weight_matrix(b16, wb_v18)),
            'boot_v18_vs_base': _paired_block_bootstrap_delta(r_v18, rg, block_len=42, n_boot=2000, seed=1850 + ei),
            'boot_v18_vs_v17_nb7': _paired_block_bootstrap_delta(r_v18, r_v17, block_len=42, n_boot=2000, seed=1860 + ei),
        }

    # Job 4: OI-Free Sign-Even Gate Regime Audit on u16
    ts = b16.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(OOS_START)) & (ts < pd.Timestamp(OOS_END)))
    def _sr(a):
        sd = float(np.std(a, ddof=1))
        return round(float(np.mean(a) / sd * math.sqrt(float(BARS_PER_YEAR))), 3) if sd > 1e-12 else 0.0
    even_gates = {}
    for ch, ename in enumerate(V18_NEW_EVEN_NAMES):
        e64 = ev16[:, :, ch].astype(np.float64)
        al_p = b16.alive[np.maximum(oix - 1, 0)].astype(np.float64)
        g = (e64[np.maximum(oix - 1, 0)] * al_p).sum(axis=1) / np.maximum(al_p.sum(axis=1), 1.0)
        q1, q2 = np.quantile(g, [1 / 3, 2 / 3])
        even_gates[ename] = {
            'oos_f1_lo_hi': [_sr(v16_rets_1x['V16_Fam1'][g <= q1]), _sr(v16_rets_1x['V16_Fam1'][g >= q2])],
            'oos_f2_lo_hi': [_sr(v16_rets_1x['V16_Fam2'][g <= q1]), _sr(v16_rets_1x['V16_Fam2'][g >= q2])],
        }

    # Job 5: Double-Purged 6-Fold Meta-Combiner
    meta = {
        'u16_Pure10': _purged_6fold_meta(b16, od16[:, :, :V18_PURE_ODD_DIM]),
        'u44_Pure10': _purged_6fold_meta(b44, od44[:, :, :V18_PURE_ODD_DIM]),
        'u60_Pure10': _purged_6fold_meta(b60, od60[:, :, :V18_PURE_ODD_DIM]),
        'u16_All14': _purged_6fold_meta(b16, od16),
        'u44_All14': _purged_6fold_meta(b44, od44),
        'u60_All14': _purged_6fold_meta(b60, od60),
    }

    # Job 6: Opt-in Midcap Pure-OHLCV 4 Experimental Laws (Strict Pre-2024 Train Sign-Lock!) & OI-Free Router
    exp16 = compute_v18_experimental_midcap_laws(b16)
    exp44 = compute_v18_experimental_midcap_laws(b44)
    exp60 = compute_v18_experimental_midcap_laws(b60)
    exp_midcap = {}
    for ch, ename in enumerate(V18_EXP_MIDCAP_ODD_NAMES):
        w16_p = signal_to_c0_weights(b16, exp16[:, :, ch], start=TRAIN_START, end=TRAIN_END)
        w60_p = signal_to_c0_weights(b60, exp60[:, :, ch], start=TRAIN_START, end=TRAIN_END)
        m16_p = eval_window_sharpe_fast(b16, w16_p, start=TRAIN_START, end=TRAIN_END)
        m60_p = eval_window_sharpe_fast(b60, w60_p, start=TRAIN_START, end=TRAIN_END)
        sgn = 1.0 if (m16_p['sr_0x'] + m60_p['sr_0x']) >= 0.0 else -1.0
        exp_midcap[ename] = {
            'locked_sign': int(sgn),
            'train_u16': eval_window_sharpe_fast(b16, sgn * w16_p, start=TRAIN_START, end=TRAIN_END),
            'train_u44': eval_window_sharpe_fast(b44, signal_to_c0_weights(b44, sgn * exp44[:, :, ch], start=TRAIN_START, end=TRAIN_END), start=TRAIN_START, end=TRAIN_END),
            'train_u60': eval_window_sharpe_fast(b60, sgn * w60_p, start=TRAIN_START, end=TRAIN_END),
            'oos_u16_u60': eval_feature_full(b16, b60, sgn * exp16[:, :, ch], sgn * exp60[:, :, ch], v16_rets_1x, v15_odd16),
            'oos_u44': _pack_m(eval_crypto_weight_matrix(b44, signal_to_c0_weights(b44, sgn * exp44[:, :, ch]))),
        }

    rs16, thr16 = causal_even_gate_route_v18(od16, ev16, b16.alive, m16)
    rs44, thr44 = causal_even_gate_route_v18(od44, ev44, b44.alive, m44)
    w_rt16 = (signal_to_c0_weights(b16, rs16) * thr16[:, None]).astype(np.float32)
    w_rt44 = (signal_to_c0_weights(b44, rs44) * thr44[:, None]).astype(np.float32)
    router_eval = {
        'u16_routed_throttled': _pack_m(eval_crypto_weight_matrix(b16, w_rt16)),
        'u44_routed_throttled': _pack_m(eval_crypto_weight_matrix(b44, w_rt44)),
    }

    # Job 7: Optional OI-Free 1h -> 4h Cross-Frequency Enrichment on u16 (when 1h bundle present)
    p_1h = NEXT_CKPT_ROOT / 'hourly_1h' / 'u16_binance_1h_bundle.npz'
    cf_eval = {'available': False}
    if p_1h.is_file():
        with np.load(p_1h, allow_pickle=False) as z1:
            r1h = np.asarray(z1['ret1'], dtype=np.float32)
            a1h = np.asarray(z1['alive'], dtype=bool)
        if r1h.shape[0] == 4 * b16.alive.shape[0]:
            cf_od, cf_ev = compute_v18_crossfreq_1h_to_4h_panels(r1h, b16.vol_ref, a1h, b16.alive)
            cf_laws = {}
            for ch, cname in enumerate(V18_CROSSFREQ_ODD_NAMES):
                wp = signal_to_c0_weights(b16, cf_od[:, :, ch], start=TRAIN_START, end=TRAIN_END)
                mp = eval_window_sharpe_fast(b16, wp, start=TRAIN_START, end=TRAIN_END)
                sgn = 1.0 if mp['sr_0x'] >= 0.0 else -1.0
                cf_laws[cname] = {
                    'locked_sign': int(sgn),
                    'train_u16': eval_window_sharpe_fast(b16, sgn * wp, start=TRAIN_START, end=TRAIN_END),
                    'oos_u16': _pack_m(eval_crypto_weight_matrix(b16, signal_to_c0_weights(b16, sgn * cf_od[:, :, ch]))),
                }
            cf_eval = {'available': True, 'odd_laws': cf_laws, 'even_names': list(V18_CROSSFREQ_EVEN_NAMES)}

    res = {
        'mode': 'cloud_full_benchmark',
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'job1_invariants': {'bundles': invs, 'u44_oi_zero_diff': oi_diff_44, 'u44_spot_pure10_diff': spot_pure_diff_44},
        'job2_per_law': per_law,
        'job2_composites': composites,
        'job3_stagger': stagger,
        'job3_grand_apex_boot': grand_boot,
        'job4_even_gates': even_gates,
        'job5_purged_meta': meta,
        'job6_exp_midcap_laws': exp_midcap,
        'job6_oi_free_router': router_eval,
        'job7_crossfreq_1h_to_4h': cf_eval,
    }
    out_path = out_dir / 'COLAB_V18_BENCH_RESULTS.json'
    out_path.write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description='V18 Universal Physics Colab Benchmark Runner (Cloud Rule V4 Safe).')
    parser.add_argument('--synthetic-smoke', action='store_true', default=False, help='Run <1.5s Mac-safe synthetic smoke check.')
    parser.add_argument('--allow-cloud-full-run', action='store_true', default=False, help='Execute full u16/u44/u60 historical jobs on Colab.')
    parser.add_argument('--override-host-check', action='store_true', default=False, help='Manual override if running full suite outside Linux cloud.')
    args = parser.parse_args()

    if args.allow_cloud_full_run:
        if sys.platform == 'darwin' and not args.override_host_check:
            raise RuntimeError('CLOUD RULE V4 BLOCK: Refusing full historical benchmark on macOS! Run on Colab Linux.')
        res = run_cloud_full_benchmark()
        print(f"CLOUD_FULL_BENCH_OK elapsed={res['elapsed_sec']}s")
    else:
        res = run_synthetic_smoke()
        print(f"SYNTHETIC_SMOKE_OK {json.dumps(res)}")


if __name__ == '__main__':
    main()
