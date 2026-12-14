"""Zero-Retuning True Blind Out-of-Time (2026-09..2026-12) + Unseen-16 Zero-Shot GPU Audit Runner.

Strictly uses FROZEN `V16_FAMILIES` (`V16_Fam1..4`) and `SEEDS_V16_GPU[:6]` (6 seeds) with ZERO
hyperparameter changes and `allow_tf32=False` exact FP32 equivariance:

  - Experiment 1 (True Forward Blind on `u16`, `2026-09-01 .. end`):
      Single strictly double-purged fold (`train_end <= 2026-02-16`, `PURGE=42`, `val = 2026-02-23..2026-08-24`,
      `PURGE=42`, `test = 2026-09-01..2026-12-11`). Training reads ONLY frozen pre-2026-09-01 bundles
      (`u60_binance_4h_bundle.npz` / `u16_binance_4h_bundle.npz`) so touching Sept-Dec 2026 during
      training is physically impossible. Rolls out 100% blind on `u16_4h_blind_forward_202612.npz`.
  - Experiment 2b (DOUBLE-BLIND: Unseen-16 Coins x Unseen Future `2026-09-01 .. end`):
      Takes the EXACT SAME 24 trained Experiment-1 `V16_Fam1..4` actors (ZERO retraining, ZERO retuning,
      using the EXACT `u16` val-gated seed alphas!) and rolls them out zero-shot on `unseen16_4h_blind_bundle.npz`
      over `2026-09-01..2026-12-11`.
  - Experiment 2a (6-Fold Walk-Forward Zero-Shot Transfer on Unseen-16, `2024-01-01 .. 2026-09-01`):
      Trains `V16_Fam1` across the 6 canonical walk-forward `REFITS` (`2024-01-01..2026-07-01`) on frozen
      `u60`/`u16` (6 folds x 6 seeds = 36 fold-seeds) and rolls every fold's actor ZERO-SHOT onto
      `unseen16_4h_blind_bundle.npz` across 2.67 full years (100% causal in time AND 100% unseen in coins!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit import (
    BLIND_AUDIT_CKPT_DIR,
    BLIND_FORWARD_START,
    BLIND_RESULTS_JSON,
    U16_FORWARD_BUNDLE_PATH,
    UNSEEN16_BUNDLE_PATH,
)
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    PURGE_BARS,
    WARMUP_BARS,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    _calc_metrics_for_cost,
    compute_crypto_fold_splits,
    load_crypto_bundle,
    load_transfer_bundles_60_to_16,
)
from roles.rsi_20261115.rl_crypto_next.forensics import (
    apply_causal_invcorr_dd_blend,
    apply_causal_prestagger_v6_volceil_v2,
    compute_causal_market_state_vol_panel,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import compute_derived_physics_panels, compute_v13_eff_vol_panel
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    compute_eb_condrg_fold_weights,
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    _causal_roll_max_min_sym,
    _ewma_np,
    _odd_rank_vec,
    build_v15_actor,
    build_v15_critic,
    compute_causal_ew_mkt_beta_panel,
    compute_causal_row_norm_zca_panel,
    compute_derived_physics_v15_panels,
    deterministic_rollout_v15_actor,
    probe_v15_equivariance,
    train_cvar_shac_v15_fold_seed,
)
from roles.rsi_20261115.rl_crypto_next.train_v7 import _save_npz_atomic
from roles.rsi_20261115.rl_crypto_next.train_v14_gpu import _atomic_npy_save
from roles.rsi_20261115.rl_crypto_next.train_v15_gpu import V15FamilySpec
from roles.rsi_20261115.rl_crypto_next.train_v16_gpu import SEEDS_V16_GPU, V16_FAMILIES

SEEDS_BLIND_GPU: tuple[int, ...] = tuple(SEEDS_V16_GPU[:6])  # (10101, 10202, 10303, 10404, 10505, 10606)
SEEDS_BLIND_SMOKE: tuple[int, ...] = (10101,)


# ---------------------------------------------------------------------------
# Unseen-16 External-BTC Loader & Derived Physics Helper (0.00e+00 Parity)
# ---------------------------------------------------------------------------

def load_unseen16_bundle_and_btc_ref(path: Path) -> tuple[CryptoMarketBundle, np.ndarray]:
    """Load `unseen16_4h_blind_bundle.npz` and its read-only external BTCUSDT return benchmark."""
    bundle = load_crypto_bundle(cache_path=path)
    with np.load(path, allow_pickle=False) as z:
        if 'btc_ref_ret1' not in z:
            raise KeyError(f'Missing btc_ref_ret1 in {path}')
        btc_ref_ret1 = np.asarray(z['btc_ref_ret1'], dtype=np.float32)
    if btc_ref_ret1.shape != (len(bundle.timestamps),):
        raise ValueError(f'btc_ref_ret1 shape {btc_ref_ret1.shape} != ({len(bundle.timestamps)},)')
    return bundle, btc_ref_ret1


def compute_derived_physics_v15_panels_with_btc_ref(
    bundle: CryptoMarketBundle,
    btc_ref_ret1: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `models_v15_gpu.compute_derived_physics_v15_panels` supporting external read-only BTC return."""
    if btc_ref_ret1 is None:
        return compute_derived_physics_v15_panels(bundle)

    d_odd_v13, d_even_v13 = compute_derived_physics_panels(bundle)
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    beta = np.asarray(bundle.btc_beta, dtype=np.float64)
    T, N = alive.shape

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    r_btc = np.asarray(btc_ref_ret1, dtype=np.float64).reshape(T, 1)
    r_id = np.where(alive, r1 - beta * r_btc, 0.0)
    z_id = np.clip(np.where(alive, r_id / v_ref, 0.0), -4.0, 4.0)
    qv_z, v_rk, ls_gl = xe[:, :, 5], xe[:, :, 3], xo[:, :, 31]

    rk_id1_ewm504 = _odd_rank_vec(_ewma_np(_odd_rank_vec(r_id, alive).astype(np.float64), 504), alive)
    fip168 = _odd_rank_vec(_ewma_np(np.tanh(z_id / 0.5), 168), alive).astype(np.float64)
    jmp168 = _odd_rank_vec(_ewma_np(z_id * np.maximum(0.0, np.abs(z_id) - 1.8), 168), alive).astype(np.float64)
    rk_fip_jump168 = _odd_rank_vec(fip168 - jmp168, alive)
    mx168, mn168 = _causal_roll_max_min_sym(z_id, alive, 168, min_periods=30)
    rk_maxmin_168e18 = (-_odd_rank_vec(_ewma_np(mx168 + mn168, 18), alive)).astype(np.float32)
    rk_wyckoff_qv336 = (-_odd_rank_vec(_ewma_np(np.tanh(z_id) * qv_z, 336), alive)).astype(np.float32)
    rk_ls_glob_e42 = (-_odd_rank_vec(_ewma_np(ls_gl, 42), alive)).astype(np.float32)
    lp = np.cumsum(r1, axis=0)
    hi336, lo336 = _causal_roll_max_min_sym(lp, alive, 336, min_periods=42)
    donch336 = np.where((hi336 - lo336) > 1e-8, (lp - 0.5 * (hi336 + lo336)) / (hi336 - lo336 + 1e-4), 0.0)
    rk_donch336_lv = _odd_rank_vec(donch336 * (1.0 - 0.5 * v_rk), alive)
    w4_odd = np.stack([rk_id1_ewm504, rk_fip_jump168, rk_maxmin_168e18, rk_wyckoff_qv336, rk_ls_glob_e42, rk_donch336_lv], axis=-1).astype(np.float32)

    z_s3 = z_id + np.vstack([np.zeros((1, N)), z_id[:-1]]) + np.vstack([np.zeros((2, N)), z_id[:-2]])
    vr3 = _ewma_np(z_s3 * z_s3, 84) / (3.0 * np.maximum(_ewma_np(z_id * z_id, 84), 0.1)) - 1.0
    id_vr3_e84 = np.where(alive, np.tanh(vr3 * 2.0), 0.0).astype(np.float32)
    prem_e6 = np.arctanh(np.clip(xo[:, :, 27], -0.995, 0.995)) * 0.002
    f42_r = np.arctanh(np.clip(xo[:, :, 21], -0.995, 0.995)) * 0.006 / 42.0
    bf_disloc_raw = np.where(alive, np.tanh(np.abs(prem_e6 - 6.0 * f42_r) / v_ref * 10.0), 0.0).astype(np.float32)
    w4_even = np.stack([id_vr3_e84, bf_disloc_raw], axis=-1).astype(np.float32)

    return np.concatenate([d_odd_v13, w4_odd], axis=-1), np.concatenate([d_even_v13, w4_even], axis=-1)


def _ensure_blind_shared_panels(
    bundle: CryptoMarketBundle,
    spec: V15FamilySpec,
    env_cfg: CryptoEnvConfig,
    tag: str,
    btc_ref_ret1: np.ndarray | None = None,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    shm_root = Path('/dev/shm') if Path('/dev/shm').is_dir() else Path(tempfile.gettempdir())
    cdir = shm_root / 'rl_crypto_blind_v16_cache'
    cdir.mkdir(parents=True, exist_ok=True)
    ext_flag = 'extbtc' if btc_ref_ret1 is not None else 'intbtc'
    key = (
        f'{tag}_{bundle.data_sha256[:12]}_w{env_cfg.corr_window}_l{int(round(env_cfg.corr_lam*1000))}'
        f'_v{int(round(env_cfg.vol_floor_rel*1000))}_s{int(round(env_cfg.squeeze_v6_mult*1000))}_rn1'
    )
    dkey = f'{tag}_{bundle.data_sha256[:12]}_w4laws_v15_{ext_flag}'
    mkey = f'{tag}_{bundle.data_sha256[:12]}_prem42_r{max(int(env_cfg.rebalance_bars),6)}_m{int(spec.use_prem42_mkt_vol)}'
    p_veff = cdir / f'{key}_veff.npy'
    p_pcorr = cdir / f'{key}_pcorr_rn.npy'
    p_dodd = cdir / f'{dkey}_dodd.npy'
    p_deven = cdir / f'{dkey}_deven.npy'
    p_mbeta = cdir / f'{dkey}_ewbeta.npy'
    p_mmkt = cdir / f'{mkey}_mmkt.npy'
    if not p_veff.is_file():
        _atomic_npy_save(p_veff, compute_v13_eff_vol_panel(bundle, squeeze_v6_mult=env_cfg.squeeze_v6_mult, vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor))
    if not p_pcorr.is_file():
        _atomic_npy_save(p_pcorr, compute_causal_row_norm_zca_panel(bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam))
    if not (p_dodd.is_file() and p_deven.is_file()):
        do, de = compute_derived_physics_v15_panels_with_btc_ref(bundle, btc_ref_ret1=btc_ref_ret1)
        _atomic_npy_save(p_dodd, do)
        _atomic_npy_save(p_deven, de)
    if not p_mbeta.is_file():
        _atomic_npy_save(p_mbeta, compute_causal_ew_mkt_beta_panel(bundle, window=126))
    if not p_mmkt.is_file():
        mm = compute_causal_market_state_vol_panel(bundle, mode='prem42_z', strength=0.36, tau=1.50, rebalance_bars=max(int(env_cfg.rebalance_bars), 6)) if spec.use_prem42_mkt_vol else np.ones(bundle.X_odd.shape[0], dtype=np.float32)
        _atomic_npy_save(p_mmkt, mm)
    return p_veff, p_pcorr, p_dodd, p_deven, p_mbeta, p_mmkt


# ---------------------------------------------------------------------------
# Strict Blind Splits & Canonical Blind Evaluator (Exact Core Accounting)
# ---------------------------------------------------------------------------

def compute_forward_blind_split(
    timestamps: pd.DatetimeIndex,
    *,
    blind_start: str = BLIND_FORWARD_START,
    purge_bars: int = PURGE_BARS,
    val_bars: int = 1095,
    warmup_bars: int = WARMUP_BARS,
) -> CryptoFoldSplit:
    """Single strictly double-purged forward blind fold (train | purge=42 | val | purge=42 | blind_test)."""
    cut_ts = pd.Timestamp(blind_start)
    test_start = int(timestamps.searchsorted(cut_ts, side='left'))
    test_end = int(len(timestamps))
    val_end = test_start - int(purge_bars)
    val_start = val_end - int(val_bars)
    train_end = val_start - int(purge_bars)
    if not (warmup_bars < train_end < val_start < val_end < test_start < test_end):
        raise ValueError(
            f'Invalid forward blind split indices: warmup={warmup_bars} train_end={train_end} '
            f'val=({val_start},{val_end}) test=({test_start},{test_end})'
        )
    assert train_end + int(purge_bars) <= val_start
    assert val_end + int(purge_bars) <= test_start
    assert timestamps[val_end - 1] < cut_ts
    return CryptoFoldSplit(
        refit=blind_start,
        train_start=int(warmup_bars),
        train_end=int(train_end),
        val_start=int(val_start),
        val_end=int(val_end),
        test_start=int(test_start),
        test_end=int(test_end),
        purge_bars=int(purge_bars),
    )


def _make_ew_benchmark_weights(bundle: CryptoMarketBundle, start: str, end: str, rebalance_bars: int = 6) -> np.ndarray:
    """Equal-weight 1/N long-only benchmark across alive coins on [start, end), gross=1.0."""
    ts = bundle.timestamps
    T, N = bundle.alive.shape
    w = np.zeros((T, N), dtype=np.float32)
    idx = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    if len(idx) == 0:
        return w
    w_cur = np.zeros(N, dtype=np.float32)
    for k, t in enumerate(idx):
        al = bundle.alive[t]
        if (k % max(int(rebalance_bars), 1)) == 0 or np.sum(np.abs(w_cur)) <= 1e-8:
            na = int(np.sum(al))
            w_cur = np.where(al, 1.0 / float(max(na, 1)), 0.0).astype(np.float32)
        else:
            w_cur = np.where(al, w_cur, 0.0).astype(np.float32)
        w[t] = w_cur
    return w


def _make_btc_buyhold_weights(u16_bundle: CryptoMarketBundle, start: str, end: str) -> np.ndarray:
    """100% long BTCUSDT perp Buy-and-Hold on [start, end)."""
    ts = u16_bundle.timestamps
    T, N = u16_bundle.alive.shape
    w = np.zeros((T, N), dtype=np.float32)
    idx = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    if len(idx) > 0:
        w[idx, int(u16_bundle.btc_idx)] = u16_bundle.alive[idx, int(u16_bundle.btc_idx)].astype(np.float32)
    return w


def _block_bootstrap_sr_ci95(
    nr: np.ndarray,
    *,
    block_len: int = 42,
    n_boot: int = 2000,
    seed: int = 202612,
) -> dict:
    """Deterministic circular block-bootstrap 95% CI for annualized 4h Sharpe (42-bar = 7d blocks)."""
    x = np.asarray(nr, dtype=np.float64)
    T = len(x)
    if T < 12:
        return {'block_len': int(block_len), 'n_boot': 0, 'sr_se': 0.0, 'ci95_lo': 0.0, 'ci95_hi': 0.0, 'prob_gt_0': 0.5}
    blk = min(max(int(block_len), 1), T)
    n_blocks = int(math.ceil(float(T) / float(blk)))
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, T, size=(int(n_boot), n_blocks))
    offsets = np.arange(blk, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(int(n_boot), n_blocks * blk)[:, :T] % T
    samp = x[idx]
    mu = np.mean(samp, axis=1)
    sd = np.std(samp, axis=1, ddof=1)
    sr = np.where(sd > 1e-12, (mu / np.maximum(sd, 1e-12)) * math.sqrt(float(BARS_PER_YEAR)), 0.0)
    lo, hi = np.percentile(sr, [2.5, 97.5])
    return {
        'block_len': int(blk),
        'n_boot': int(n_boot),
        'sr_se': round(float(np.std(sr, ddof=1)), 4),
        'ci95_lo': round(float(lo), 4),
        'ci95_hi': round(float(hi), 4),
        'prob_gt_0': round(float(np.mean(sr > 0.0)), 4),
    }


def eval_blind_weight_matrix(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str,
    end: str,
    pre_oos_start: str | None = None,
    btc_ret_override: np.ndarray | None = None,
    subperiods_spec: list[tuple[str, str, str]] | None = None,
    refits_in_window: tuple[str, ...] | None = None,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> dict:
    """Strict canonical 1x/2x/3x accounting on arbitrary blind [start, end) window with optional external BTC ref."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    if len(oix) < 6:
        raise ValueError(f'Too few OOS bars ({len(oix)}) in [{start}, {end})')
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_idx], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64)
    if 'BTCUSDT' not in bundle.symbols and btc_ret_override is None:
        raise ValueError('btc_ret_override (real BTCUSDT return) is required when BTCUSDT is not in bundle.symbols!')
    btc_oos = (
        np.asarray(btc_ret_override[oix], dtype=np.float64)
        if btc_ret_override is not None
        else r_oos[:, int(bundle.btc_idx)]
    )
    ts_oos = ts[oix]

    c1 = _calc_metrics_for_cost(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 1.0, fee_rate, impact_coef)
    c2 = _calc_metrics_for_cost(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 2.0, fee_rate, impact_coef)

    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    gross_bar = np.sum(we * r_oos - we * f_oos, axis=1)
    cost_1x_bar = float(fee_rate) * np.sum(dw_abs, axis=1) + float(impact_coef) * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    nr_1x_bar = gross_bar - cost_1x_bar
    nr_2x_bar = gross_bar - 2.0 * cost_1x_bar

    def _sr4(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return float(np.mean(arr) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0

    sr_0x = _sr4(gross_bar)
    sr_3x = _sr4(gross_bar - 3.0 * cost_1x_bar)
    slope = float(sr_0x - c1['sharpe_4h'])
    be_x = float(sr_0x / max(slope, 1e-8)) if sr_0x > 0 else 0.0

    coin_net = np.sum(we * r_oos - we * f_oos - (float(fee_rate) * dw_abs + float(impact_coef) * sig_oos * (dw_abs ** 1.5)), axis=0)
    coin_gross_exposure = np.sum(np.abs(we), axis=0)
    tot_gross = max(float(np.sum(coin_gross_exposure)), 1e-12)
    coin_attr = {
        s: {
            'net_pnl_pct': round(float(coin_net[j] * 100.0), 2),
            'gross_share_pct': round(float(coin_gross_exposure[j] / tot_gross * 100.0), 2),
        }
        for j, s in enumerate(bundle.symbols)
    }

    def _ex_indices(drop_idx: list[int], mult: float) -> float:
        keep = np.ones(we.shape[1], dtype=bool)
        keep[drop_idx] = False
        we_k, wp_k = we[:, keep], wp[:, keep]
        dw_k = np.abs(we_k - wp_k)
        gr_k = np.sum(we_k * r_oos[:, keep] - we_k * f_oos[:, keep], axis=1)
        c_k = float(fee_rate) * np.sum(dw_k, axis=1) + float(impact_coef) * np.sum(sig_oos[:, keep] * (dw_k ** 1.5), axis=1)
        return round(_sr4(gr_k - float(mult) * c_k), 4)

    ranked_coins = sorted(range(len(bundle.symbols)), key=lambda j: coin_net[j], reverse=True)
    trx_idx = bundle.symbols.index('TRXUSDT') if 'TRXUSDT' in bundle.symbols else None
    ex_trx_1x = _ex_indices([trx_idx], 1.0) if trx_idx is not None else None
    ex_trx_2x = _ex_indices([trx_idx], 2.0) if trx_idx is not None else None

    subperiods_out: dict[str, dict] = {}
    if subperiods_spec is None:
        if pd.Timestamp(start) >= pd.Timestamp('2026-09-01'):
            subperiods_spec = [
                ('26Sep', '2026-09-01', '2026-10-01'),
                ('26Oct', '2026-10-01', '2026-11-01'),
                ('26Nov', '2026-11-01', '2026-12-01'),
                ('26Dec', '2026-12-01', end),
            ]
        else:
            subperiods_spec = [
                ('24H1', '2024-01-01', '2024-07-01'),
                ('24H2', '2024-07-01', '2025-01-01'),
                ('25H1', '2025-01-01', '2025-07-01'),
                ('25H2', '2025-07-01', '2026-01-01'),
                ('26H1', '2026-01-01', '2026-07-01'),
                ('26JulAug', '2026-07-01', '2026-09-01'),
            ]

    for sp_name, s0, s1 in subperiods_spec:
        m = (ts_oos >= pd.Timestamp(s0)) & (ts_oos < pd.Timestamp(s1))
        if int(np.sum(m)) >= 6:
            eq_s = np.cumprod(np.maximum(1.0 + nr_1x_bar[m], 1e-6))
            pk_s = np.maximum.accumulate(eq_s)
            f_sub = np.sum(-np.sum(we[m] * f_oos[m], axis=1)) * 100.0
            subperiods_out[sp_name] = {
                'sharpe_4h_1x': round(_sr4(nr_1x_bar[m]), 4),
                'sharpe_4h_2x': round(_sr4(nr_2x_bar[m]), 4),
                'ret_pct_1x': round(float((eq_s[-1] - 1.0) * 100.0), 2),
                'funding_pnl_pct': round(float(f_sub), 2),
                'mdd_pct_1x': round(float(np.min(eq_s / pk_s - 1.0) * 100.0), 2),
                'bars_4h': int(np.sum(m)),
            }

    per_fold_sr: dict[str, float] = {}
    if refits_in_window:
        for fi, r_str in enumerate(refits_in_window):
            s_ts = pd.Timestamp(r_str)
            e_ts = pd.Timestamp(refits_in_window[fi + 1]) if fi + 1 < len(refits_in_window) else pd.Timestamp(end)
            m = (ts_oos >= s_ts) & (ts_oos < e_ts)
            if np.any(m):
                per_fold_sr[r_str] = round(_sr4(nr_1x_bar[m]), 4)

    bear_m = (ts_oos >= pd.Timestamp('2025-09-01')) & (ts_oos < pd.Timestamp(end))
    bear_sr = round(_sr4(nr_1x_bar[bear_m]), 4) if int(np.sum(bear_m)) >= 6 else 0.0

    dead_max = float(np.max(np.abs(we[~bundle.alive[prev_idx]]))) if np.any(~bundle.alive[prev_idx]) else 0.0
    pre_cut = pd.Timestamp(pre_oos_start if pre_oos_start is not None else start)
    pre_oos_max = float(np.max(np.abs(weights_4h[ts < pre_cut]))) if np.any(ts < pre_cut) else 0.0
    audit = {
        'dead_coin_max_abs_w': round(dead_max, 8),
        'pre_oos_max_abs_w': round(pre_oos_max, 8),
        'max_coin_abs': round(float(np.max(np.abs(we))), 4),
        'max_gross': round(float(np.max(np.sum(np.abs(we), axis=1))), 4),
        'max_abs_net': round(float(np.max(np.abs(np.sum(we, axis=1)))), 4),
        'mean_gross': round(float(np.mean(np.sum(np.abs(we), axis=1))), 4),
        'pct_long_bars': round(float(np.mean(np.sum(we, axis=1) > 0) * 100.0), 2),
    }

    boot_1x = _block_bootstrap_sr_ci95(nr_1x_bar, block_len=42, n_boot=2000, seed=202612)
    boot_2x = _block_bootstrap_sr_ci95(nr_2x_bar, block_len=42, n_boot=2000, seed=202613)

    return {
        'window': {'start': start, 'end': end, 'first_bar_utc': str(ts_oos[0]), 'last_bar_utc': str(ts_oos[-1]), 'bars_4h': int(len(oix))},
        'cost1': c1,
        'cost2': c2,
        'block_bootstrap_42b_ci95': {'cost1_sr4h': boot_1x, 'cost2_sr4h': boot_2x},
        'bear_sr_1x': bear_sr,
        'risk_and_bias_audit': audit,
        'coin_attr': coin_attr,
        'stress_and_breadth': {
            'sharpe_4h_0x': round(sr_0x, 4),
            'sharpe_4h_3x': round(sr_3x, 4),
            'break_even_x': round(be_x, 3),
            'ex_trx_1x_sr': ex_trx_1x,
            'ex_trx_2x_sr': ex_trx_2x,
            'top1_coin': bundle.symbols[ranked_coins[0]],
            'top1_net_pnl_pct': coin_attr[bundle.symbols[ranked_coins[0]]]['net_pnl_pct'],
            'top1_gross_share_pct': coin_attr[bundle.symbols[ranked_coins[0]]]['gross_share_pct'],
            'ex_top1_1x_sr': _ex_indices(ranked_coins[:1], 1.0),
            'ex_top1_2x_sr': _ex_indices(ranked_coins[:1], 2.0),
            'ex_top2_1x_sr': _ex_indices(ranked_coins[:2], 1.0),
            'ex_top3_1x_sr': _ex_indices(ranked_coins[:3], 1.0),
            'pos_coins': int(sum(1 for v in coin_attr.values() if v['net_pnl_pct'] > 0.0)),
            'total_coins': int(len(bundle.symbols)),
            'per_fold_1x_sr': per_fold_sr,
        },
        'subperiods': subperiods_out,
    }


def _compute_single_fold_val_alphas(
    val_ws: list[np.ndarray | None],
    bundle_val: CryptoMarketBundle,
    split: CryptoFoldSplit,
    spec: V15FamilySpec,
) -> tuple[np.ndarray, dict]:
    S = len(val_ws)
    rcfg = spec.build_reward_cfg()
    if all(x is not None for x in val_ws) and (split.val_end - 1 - split.val_start) >= 24:
        wv_batch = np.stack([x for x in val_ws if x is not None], axis=0)
        vm = eval_val_r6_metrics_batch(
            wv_batch, bundle_val, split.val_start, split.val_end,
            fee_rate=rcfg.fee_rate, impact_coef=rcfg.impact_coef,
            funding_reward_mult=rcfg.funding_reward_mult, w_cost_extra=rcfg.w_cost_extra,
            target_vol_ann=rcfg.target_vol_ann,
        )
        alpha, diag = compute_eb_condrg_fold_weights(wv_batch, vm, rebalance_bars=spec.rebalance_bars)
        diag['refit'] = split.refit
        return alpha.astype(np.float64), diag
    return np.full(S, 1.0 / float(S), dtype=np.float64), {'refit': split.refit, 'n_eff': float(S), 'lam_eb': 0.0}


# ---------------------------------------------------------------------------
# Parallel CUDA Workers (Exp 1 + Exp 2b Double-Blind, and Exp 2a WF6 Unseen)
# ---------------------------------------------------------------------------

def _exp1_and_2b_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V15FamilySpec,
    shac_cfg: CVaRSHACConfigV15,
    fwd_split: CryptoFoldSplit,
    unseen_fwd_start: int,
    unseen_fwd_end: int,
    bundle_dir: Path,
    u16_fwd_path: Path,
    unseen_path: Path,
    dev_str: str,
    t_paths: tuple[Path, ...],
    u16_e_paths: tuple[Path, ...],
    unseen_e_paths: tuple[Path, ...],
):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda_v14()
    tf32_off = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    assert tf32_off, 'Worker TF32 must be disabled!'
    dev = torch.device(dev_str)

    if spec.use_60_transfer:
        t_bundle = load_crypto_bundle(cache_path=bundle_dir / 'u60_binance_4h_bundle.npz')
    else:
        t_bundle = load_crypto_bundle(cache_path=bundle_dir / 'u16_binance_4h_bundle.npz')
    u16_ext = load_crypto_bundle(cache_path=u16_fwd_path)
    unseen_b, _ = load_unseen16_bundle_and_btc_ref(unseen_path)

    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(u16_ext.symbols)]
    t_env = FastV15CryptoEnv(
        t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        train_clip_ret=0.18 if spec.use_60_transfer else 0.0,
        train_clip_fund=0.0050 if spec.use_60_transfer else 0.0,
        unclipped_coin_idx=u16_idx_in_train,
        precomputed_v_eff=np.load(t_paths[0]), precomputed_p_corr=np.load(t_paths[1]),
        precomputed_d_odd=np.load(t_paths[2]), precomputed_d_even=np.load(t_paths[3]),
        precomputed_mkt_beta=np.load(t_paths[4]), precomputed_m_mkt=np.load(t_paths[5]),
    )
    u16_env = FastV15CryptoEnv(
        u16_ext, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        precomputed_v_eff=np.load(u16_e_paths[0]), precomputed_p_corr=np.load(u16_e_paths[1]),
        precomputed_d_odd=np.load(u16_e_paths[2]), precomputed_d_even=np.load(u16_e_paths[3]),
        precomputed_mkt_beta=np.load(u16_e_paths[4]), precomputed_m_mkt=np.load(u16_e_paths[5]),
    )
    unseen_env = FastV15CryptoEnv(
        unseen_b, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        precomputed_v_eff=np.load(unseen_e_paths[0]), precomputed_p_corr=np.load(unseen_e_paths[1]),
        precomputed_d_odd=np.load(unseen_e_paths[2]), precomputed_d_even=np.load(unseen_e_paths[3]),
        precomputed_mkt_beta=np.load(unseen_e_paths[4]), precomputed_m_mkt=np.load(unseen_e_paths[5]),
    )

    out = []
    for si, sd in seed_pairs:
        t_fs = time.perf_counter()
        actor, critic, flog = train_cvar_shac_v15_fold_seed(
            t_bundle, u16_ext, fwd_split, env_cfg, reward_cfg, shac_cfg,
            seed=int(sd * 100 + 6), device=dev, train_env_cached=t_env, eval_env_cached=u16_env,
        )
        # Zero-shot double-blind rollout of EXACT SAME actor onto Unseen-16 (2026-09-01..end)
        w_unseen_seg, _ = deterministic_rollout_v15_actor(
            actor, unseen_env, t_start=unseen_fwd_start, t_end=unseen_fwd_end, cfg=shac_cfg, record_gates=False
        )
        flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
        flog['outer_seed'] = int(sd)
        w_u16_seg = flog.pop('w_test_oos')
        w_u16_val = flog.pop('w_val_oos')
        eq_p = probe_v15_equivariance(actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar) if si == 0 else None
        print(f'    [BlindFwd {spec.name}][W{worker_id}] seed={sd} done in {flog["train_sec"]}s', flush=True)
        out.append((si, w_u16_seg, w_u16_val, w_unseen_seg, flog, eq_p))
    return tf32_off, out


def _exp2a_wf_unseen_gpu_worker(
    worker_id: int,
    seed_pairs: list[tuple[int, int]],
    spec: V15FamilySpec,
    shac_cfg: CVaRSHACConfigV15,
    splits_use: list[CryptoFoldSplit],
    unseen_fold_ranges: list[tuple[int, int]],
    bundle_dir: Path,
    unseen_path: Path,
    dev_str: str,
    t_paths: tuple[Path, ...],
    u16_e_paths: tuple[Path, ...],
    unseen_e_paths: tuple[Path, ...],
):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    enforce_exact_fp32_cuda_v14()
    tf32_off = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    assert tf32_off, 'Worker TF32 must be disabled!'
    dev = torch.device(dev_str)

    bundle_60, bundle_16, _ = load_transfer_bundles_60_to_16(cache_dir=bundle_dir, end_exclusive='2026-09-01')
    unseen_b, _ = load_unseen16_bundle_and_btc_ref(unseen_path)
    env_cfg = spec.build_env_cfg()
    reward_cfg = spec.build_reward_cfg()
    u16_idx_in_train = [i for i, s in enumerate(bundle_60.symbols) if s in set(bundle_16.symbols)]

    t_env = FastV15CryptoEnv(
        bundle_60, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        train_clip_ret=0.18, train_clip_fund=0.0050, unclipped_coin_idx=u16_idx_in_train,
        precomputed_v_eff=np.load(t_paths[0]), precomputed_p_corr=np.load(t_paths[1]),
        precomputed_d_odd=np.load(t_paths[2]), precomputed_d_even=np.load(t_paths[3]),
        precomputed_mkt_beta=np.load(t_paths[4]), precomputed_m_mkt=np.load(t_paths[5]),
    )
    u16_env = FastV15CryptoEnv(
        bundle_16, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        precomputed_v_eff=np.load(u16_e_paths[0]), precomputed_p_corr=np.load(u16_e_paths[1]),
        precomputed_d_odd=np.load(u16_e_paths[2]), precomputed_d_even=np.load(u16_e_paths[3]),
        precomputed_mkt_beta=np.load(u16_e_paths[4]), precomputed_m_mkt=np.load(u16_e_paths[5]),
    )
    unseen_env = FastV15CryptoEnv(
        unseen_b, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
        precomputed_v_eff=np.load(unseen_e_paths[0]), precomputed_p_corr=np.load(unseen_e_paths[1]),
        precomputed_d_odd=np.load(unseen_e_paths[2]), precomputed_d_even=np.load(unseen_e_paths[3]),
        precomputed_mkt_beta=np.load(unseen_e_paths[4]), precomputed_m_mkt=np.load(unseen_e_paths[5]),
    )

    T_un, N_un = unseen_b.X_odd.shape[0], unseen_b.X_odd.shape[1]
    out = []
    for si, sd in seed_pairs:
        w_unseen_seed = np.zeros((T_un, N_un), dtype=np.float32)
        w_u16_vals = []
        flogs = []
        for fi, sp in enumerate(splits_use):
            t_fs = time.perf_counter()
            actor, _, flog = train_cvar_shac_v15_fold_seed(
                bundle_60, bundle_16, sp, env_cfg, reward_cfg, shac_cfg,
                seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=u16_env,
            )
            u_s, u_e = unseen_fold_ranges[fi]
            w_u_seg, _ = deterministic_rollout_v15_actor(
                actor, unseen_env, t_start=u_s, t_end=u_e, cfg=shac_cfg, record_gates=False
            )
            w_unseen_seed[u_s:u_e] = w_u_seg
            flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
            flog['outer_seed'] = int(sd)
            flog.pop('w_test_oos', None)
            w_u16_vals.append(flog.pop('w_val_oos'))
            flogs.append(flog)
        print(f'    [WF6 Unseen16 {spec.name}][W{worker_id}] seed={sd} ({len(splits_use)} folds) done', flush=True)
        out.append((si, w_unseen_seed, w_u16_vals, flogs))
    return tf32_off, out


# ---------------------------------------------------------------------------
# Main Audit Orchestrator
# ---------------------------------------------------------------------------

def _build_blind_ensembles(bundle: CryptoMarketBundle, fam_vg_map: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    w_raw = np.mean(np.stack(list(fam_vg_map.values()), axis=0), axis=0).astype(np.float32)
    w_inv = apply_causal_invcorr_dd_blend(
        bundle, fam_vg_map, vol_window=84, corr_window=168, dd_k=30.0,
        rebalance_bars=1, ema_alpha=1.0, deadband=0.0, apply_squeeze_brake=False,
    )
    w_bal = apply_causal_prestagger_v6_volceil_v2(bundle, w_inv, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
    w_gro = apply_causal_prestagger_v6_volceil_v2(bundle, w_inv, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5)
    return [
        ('V16_Blind_Raw', w_raw),
        ('V16_Blind_InvCorrDD', w_inv),
        ('V16_Blind_PreStagV6_Bal8p5', w_bal),
        ('V16_Blind_PreStagV6_Grow12p0', w_gro),
    ]


def _print_scorecard(title: str, rows: list[tuple[str, dict]]) -> None:
    print(f'\n=== {title} ===', flush=True)
    for name, m in rows:
        c1, c2, sb = m['cost1'], m['cost2'], m['stress_and_breadth']
        ci = m.get('block_bootstrap_42b_ci95', {}).get('cost1_sr4h', {})
        ci_s = f'CI95=[{ci["ci95_lo"]:+.2f},{ci["ci95_hi"]:+.2f}]' if ci else ''
        print(
            f'{name:44s} 1x={c1["sharpe_4h"]:+.2f} {ci_s:18s} 2x={c2["sharpe_4h"]:+.2f} 3x={sb["sharpe_4h_3x"]:+.2f} '
            f'BE={sb["break_even_x"]:.1f}x Ret={c1["tot_ret_pct"]:+.1f}% MDD={c1["mdd_pct"]:+.1f}% '
            f'TO={c1["ann_turnover_x"]:.1f}x aSR={c1["ex_btc_alpha_sharpe_1d"]:+.2f} beta={c1["beta_btc"]:+.2f} '
            f'pos={sb["pos_coins"]}/{sb["total_coins"]}',
            flush=True,
        )


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Zero-Retuning Blind Out-of-Time + Unseen-16 GPU Stress-Test Audit')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--bundle-dir', type=Path, default=BUNDLE_CACHE_DIR)
    parser.add_argument('--u16-fwd-bundle', type=Path, default=U16_FORWARD_BUNDLE_PATH)
    parser.add_argument('--unseen16-bundle', type=Path, default=UNSEEN16_BUNDLE_PATH)
    parser.add_argument('--ckpt-dir', type=Path, default=BLIND_AUDIT_CKPT_DIR)
    parser.add_argument('--out-json', type=Path, default=BLIND_RESULTS_JSON)
    parser.add_argument('--gpu-workers', type=int, default=4)
    parser.add_argument('--skip-wf-unseen', action='store_true', help='Skip Exp 2a (6-fold WF on Unseen-16 2024..2026-09)')
    parser.add_argument('--smoke', action='store_true', help='Fast <15s CPU smoke test verifying equivariance & C0')
    args = parser.parse_args(argv)

    enforce_exact_fp32_cuda_v14()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    t_all = time.perf_counter()

    # Load frozen pre-2026-09-01 training bundles + isolated blind evaluation bundles
    bundle_60, bundle_16_frozen, _ = load_transfer_bundles_60_to_16(cache_dir=args.bundle_dir, end_exclusive='2026-09-01')
    u16_ext = load_crypto_bundle(cache_path=args.u16_fwd_bundle)
    unseen_b, unseen_btc_ref = load_unseen16_bundle_and_btc_ref(args.unseen16_bundle)

    # Hard zero-overlap & causality assertions before training a single step
    assert set(unseen_b.symbols).isdisjoint(set(bundle_60.symbols) | set(bundle_16_frozen.symbols)), 'Unseen-16 overlaps u60/u16!'
    assert len(bundle_60.timestamps) == len(bundle_16_frozen.timestamps)
    assert bundle_60.timestamps[-1] < pd.Timestamp(BLIND_FORWARD_START)

    fwd_split = compute_forward_blind_split(u16_ext.timestamps, blind_start=BLIND_FORWARD_START)
    assert bundle_60.X_odd.shape[0] <= fwd_split.test_start, 'Training bundle must NOT contain blind forward bars!'
    fwd_end_excl = (u16_ext.timestamps[-1] + pd.Timedelta(hours=4)).strftime('%Y-%m-%d %H:%M:%S')

    unseen_fwd_start = int(unseen_b.timestamps.searchsorted(pd.Timestamp(BLIND_FORWARD_START), side='left'))
    unseen_fwd_end = int(len(unseen_b.timestamps))
    unseen_fwd_end_excl = (unseen_b.timestamps[-1] + pd.Timedelta(hours=4)).strftime('%Y-%m-%d %H:%M:%S')

    wf_splits_all = compute_crypto_fold_splits(bundle_16_frozen.timestamps, REFITS, end_exclusive='2026-09-01')

    if args.smoke:
        base_cfg = CVaRSHACConfigV15(d_model=16, d_critic=16, num_envs=2, horizon=4, total_iters=2, critic_epochs=1)
        fams = (V16_FAMILIES[0], V16_FAMILIES[1])
        seeds = SEEDS_BLIND_SMOKE
        wf_splits = wf_splits_all[:2]
        wf_refits = REFITS[:2]
        wf_end_str = REFITS[2]
    else:
        base_cfg = CVaRSHACConfigV15(d_model=64, d_critic=64, num_envs=16, horizon=24, total_iters=32, critic_epochs=3)
        fams = V16_FAMILIES
        seeds = SEEDS_BLIND_GPU
        wf_splits = wf_splits_all
        wf_refits = REFITS
        wf_end_str = '2026-09-01'

    tf32_disabled = (not bool(torch.backends.cuda.matmul.allow_tf32) and not bool(torch.backends.cudnn.allow_tf32)) if torch.cuda.is_available() else True
    print(
        f'[Blind OOS Audit] dev={dev} | tf32_disabled={tf32_disabled} | seeds={len(seeds)} | fams={len(fams)} '
        f'| u16_fwd={u16_ext.timestamps[fwd_split.test_start]}..{u16_ext.timestamps[-1]} ({fwd_split.test_end - fwd_split.test_start} bars) '
        f'| unseen16_fwd={unseen_b.timestamps[unseen_fwd_start]}..{unseen_b.timestamps[-1]} ({unseen_fwd_end - unseen_fwd_start} bars)',
        flush=True,
    )

    # ------------------------------------------------------------------
    # EXPERIMENT 1 (u16 Forward Blind) + EXPERIMENT 2b (Unseen-16 Double-Blind)
    # ------------------------------------------------------------------
    T_u16, N_u16 = u16_ext.X_odd.shape[0], u16_ext.X_odd.shape[1]
    T_un, N_un = unseen_b.X_odd.shape[0], unseen_b.X_odd.shape[1]
    exp1_fams_out: dict[str, dict] = {}
    exp2b_fams_out: dict[str, dict] = {}
    u16_vg_map: dict[str, np.ndarray] = {}
    unseen_vg_map: dict[str, np.ndarray] = {}
    eq_probe_overall: dict | None = None

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    for spec in fams:
        shac_cfg = spec.build_shac_cfg(base_cfg)
        ckpt_p = Path(args.ckpt_dir) / f'{spec.name}_blind_fwd_oos.npz'
        sig = {
            'version': 'rl_crypto_v16_blind_fwd_v1',
            'family': spec.to_dict(),
            'shac_cfg': shac_cfg.to_dict(),
            'train_sha': bundle_60.data_sha256 if spec.use_60_transfer else bundle_16_frozen.data_sha256,
            'u16_fwd_sha': u16_ext.data_sha256,
            'unseen16_sha': unseen_b.data_sha256,
            'fwd_split': fwd_split.to_dict(),
            'seeds': list(seeds),
        }
        loaded = None
        if ckpt_p.is_file() and not args.smoke:
            with np.load(ckpt_p, allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                if meta.get('signature') == sig:
                    loaded = (
                        np.asarray(z['u16_seed_weights'], dtype=np.float32),
                        np.asarray(z['u16_val_gated_weights'], dtype=np.float32),
                        np.asarray(z['unseen_seed_weights'], dtype=np.float32),
                        np.asarray(z['unseen_val_gated_weights'], dtype=np.float32),
                        meta,
                    )

        if loaded is not None:
            u16_sw, u16_wg, un_sw, un_wg, meta = loaded
            eq_probe, fold_logs, elapsed = meta['equivariance_probe'], meta['fold_logs'], float(meta['elapsed_sec'])
            val_alphas, val_diag = meta['val_alphas'], meta['val_diag']
            print(f'  [Exp1+2b {spec.name}] Resumed from {ckpt_p}', flush=True)
        else:
            t0 = time.perf_counter()
            u16_sw = np.zeros((len(seeds), T_u16, N_u16), dtype=np.float32)
            un_sw = np.zeros((len(seeds), T_un, N_un), dtype=np.float32)
            val_ws: list[np.ndarray | None] = [None] * len(seeds)
            fold_logs: list[dict] = []
            eq_probe = None

            env_cfg, reward_cfg = spec.build_env_cfg(), spec.build_reward_cfg()
            t_bundle = bundle_60 if spec.use_60_transfer else bundle_16_frozen
            ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9) if hasattr(os, 'sysconf') else 32.0
            max_w_ram = 4 if (ram_gb >= 24.0 or not spec.use_60_transfer) else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_w_ram, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1

            if n_workers > 1:
                t_paths = _ensure_blind_shared_panels(t_bundle, spec, env_cfg, 'u60' if spec.use_60_transfer else 'u16frz')
                u16_e_paths = _ensure_blind_shared_panels(u16_ext, spec, env_cfg, 'u16fwd')
                un_e_paths = _ensure_blind_shared_panels(unseen_b, spec, env_cfg, 'unseen16', btc_ref_ret1=unseen_btc_ref)
                buckets = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    wres = pool.starmap(
                        _exp1_and_2b_gpu_worker,
                        [
                            (
                                wi, bkt, spec, shac_cfg, fwd_split, unseen_fwd_start, unseen_fwd_end,
                                Path(args.bundle_dir), Path(args.u16_fwd_bundle), Path(args.unseen16_bundle),
                                str(dev), t_paths, u16_e_paths, un_e_paths,
                            )
                            for wi, bkt in enumerate(buckets) if bkt
                        ],
                    )
                per_seed_log = {}
                for w_tf32, chunk in wres:
                    tf32_disabled = tf32_disabled and bool(w_tf32)
                    for si, w_u16_seg, w_val, w_un_seg, flog, eq_p in chunk:
                        u16_sw[si, fwd_split.test_start:fwd_split.test_end] = w_u16_seg
                        un_sw[si, unseen_fwd_start:unseen_fwd_end] = w_un_seg
                        val_ws[si] = w_val
                        per_seed_log[si] = flog
                        if eq_p is not None:
                            eq_probe = eq_p
                fold_logs = [per_seed_log[si] for si in range(len(seeds))]
            else:
                u16_idx_in_train = [i for i, s in enumerate(t_bundle.symbols) if s in set(u16_ext.symbols)]
                d_odd_un, d_even_un = compute_derived_physics_v15_panels_with_btc_ref(unseen_b, btc_ref_ret1=unseen_btc_ref)
                t_env = FastV15CryptoEnv(
                    t_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
                    train_clip_ret=0.18 if spec.use_60_transfer else 0.0,
                    train_clip_fund=0.0050 if spec.use_60_transfer else 0.0,
                    unclipped_coin_idx=u16_idx_in_train,
                )
                u16_env = FastV15CryptoEnv(u16_ext, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol)
                un_env = FastV15CryptoEnv(
                    unseen_b, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=spec.use_prem42_mkt_vol,
                    precomputed_d_odd=d_odd_un, precomputed_d_even=d_even_un,
                )
                for si, sd in enumerate(seeds):
                    t_fs = time.perf_counter()
                    actor, critic, flog = train_cvar_shac_v15_fold_seed(
                        t_bundle, u16_ext, fwd_split, env_cfg, reward_cfg, shac_cfg,
                        seed=int(sd * 100 + 6), device=dev, train_env_cached=t_env, eval_env_cached=u16_env,
                    )
                    w_un_seg, _ = deterministic_rollout_v15_actor(
                        actor, un_env, t_start=unseen_fwd_start, t_end=unseen_fwd_end, cfg=shac_cfg, record_gates=False
                    )
                    flog['train_sec'] = round(time.perf_counter() - t_fs, 2)
                    flog['outer_seed'] = int(sd)
                    u16_sw[si, fwd_split.test_start:fwd_split.test_end] = flog.pop('w_test_oos')
                    un_sw[si, unseen_fwd_start:unseen_fwd_end] = w_un_seg
                    val_ws[si] = flog.pop('w_val_oos')
                    fold_logs.append(flog)
                    if si == 0:
                        eq_probe = probe_v15_equivariance(actor, critic, device=dev, n_coins_list=(60, 16), lambda_cvar=shac_cfg.lambda_cvar)

            alpha, val_diag = _compute_single_fold_val_alphas(val_ws, u16_ext, fwd_split, spec)
            val_alphas = [round(float(x), 5) for x in alpha.tolist()]
            u16_wg = np.zeros((T_u16, N_u16), dtype=np.float32)
            un_wg = np.zeros((T_un, N_un), dtype=np.float32)
            u16_wg[fwd_split.test_start:fwd_split.test_end] = np.tensordot(
                alpha.astype(np.float32), u16_sw[:, fwd_split.test_start:fwd_split.test_end, :], axes=([0], [0])
            )
            un_wg[unseen_fwd_start:unseen_fwd_end] = np.tensordot(
                alpha.astype(np.float32), un_sw[:, unseen_fwd_start:unseen_fwd_end, :], axes=([0], [0])
            )
            elapsed = round(time.perf_counter() - t0, 2)
            meta = {
                'signature': sig, 'equivariance_probe': eq_probe, 'fold_logs': fold_logs,
                'val_alphas': val_alphas, 'val_diag': val_diag, 'elapsed_sec': elapsed,
                'allow_tf32_disabled': bool(tf32_disabled),
            }
            if not args.smoke:
                _save_npz_atomic(
                    ckpt_p,
                    u16_seed_weights=u16_sw, u16_val_gated_weights=u16_wg,
                    unseen_seed_weights=un_sw, unseen_val_gated_weights=un_wg,
                    meta=np.array(json.dumps(meta)),
                )

        if eq_probe_overall is None and eq_probe is not None:
            eq_probe_overall = eq_probe
        u16_vg_map[spec.name] = u16_wg
        unseen_vg_map[spec.name] = un_wg
        u16_eq = np.mean(u16_sw, axis=0).astype(np.float32)
        un_eq = np.mean(un_sw, axis=0).astype(np.float32)

        exp1_fams_out[spec.name] = {
            'spec': spec.to_dict(), 'elapsed_sec': elapsed, 'equivariance_probe': eq_probe,
            'val_alphas': val_alphas, 'val_diag': val_diag,
            'metrics': eval_blind_weight_matrix(u16_ext, u16_wg, start=BLIND_FORWARD_START, end=fwd_end_excl),
            'metrics_equal_weight': eval_blind_weight_matrix(u16_ext, u16_eq, start=BLIND_FORWARD_START, end=fwd_end_excl),
        }
        exp2b_fams_out[spec.name] = {
            'zero_shot_from_exp1_u16_alphas': val_alphas,
            'metrics': eval_blind_weight_matrix(unseen_b, un_wg, start=BLIND_FORWARD_START, end=unseen_fwd_end_excl, btc_ret_override=unseen_btc_ref),
            'metrics_equal_weight': eval_blind_weight_matrix(unseen_b, un_eq, start=BLIND_FORWARD_START, end=unseen_fwd_end_excl, btc_ret_override=unseen_btc_ref),
        }

    # Build Exp 1 & Exp 2b ensembles + benchmarks
    exp1_ens_out: dict[str, dict] = {}
    for ename, wm in _build_blind_ensembles(u16_ext, u16_vg_map):
        if not args.smoke:
            _save_npz_atomic(Path(args.ckpt_dir) / f'exp1_u16_{ename}_oos.npz', weights_4h=wm, data_sha256=np.array(u16_ext.data_sha256))
        exp1_ens_out[ename] = {'metrics': eval_blind_weight_matrix(u16_ext, wm, start=BLIND_FORWARD_START, end=fwd_end_excl)}

    exp1_bench_out = {
        'BTC_BuyHold': {'metrics': eval_blind_weight_matrix(u16_ext, _make_btc_buyhold_weights(u16_ext, BLIND_FORWARD_START, fwd_end_excl), start=BLIND_FORWARD_START, end=fwd_end_excl)},
        'EW16_BuyHold': {'metrics': eval_blind_weight_matrix(u16_ext, _make_ew_benchmark_weights(u16_ext, BLIND_FORWARD_START, fwd_end_excl), start=BLIND_FORWARD_START, end=fwd_end_excl)},
    }

    exp2b_ens_out: dict[str, dict] = {}
    for ename, wm in _build_blind_ensembles(unseen_b, unseen_vg_map):
        if not args.smoke:
            _save_npz_atomic(Path(args.ckpt_dir) / f'exp2b_unseen16_{ename}_oos.npz', weights_4h=wm, data_sha256=np.array(unseen_b.data_sha256))
        exp2b_ens_out[ename] = {'metrics': eval_blind_weight_matrix(unseen_b, wm, start=BLIND_FORWARD_START, end=unseen_fwd_end_excl, btc_ret_override=unseen_btc_ref)}

    exp2b_bench_out = {
        'BTC_BuyHold': {'metrics': eval_blind_weight_matrix(u16_ext, _make_btc_buyhold_weights(u16_ext, BLIND_FORWARD_START, fwd_end_excl), start=BLIND_FORWARD_START, end=fwd_end_excl)},
        'EW_Unseen16_BuyHold': {'metrics': eval_blind_weight_matrix(unseen_b, _make_ew_benchmark_weights(unseen_b, BLIND_FORWARD_START, unseen_fwd_end_excl), start=BLIND_FORWARD_START, end=unseen_fwd_end_excl, btc_ret_override=unseen_btc_ref)},
    }

    # ------------------------------------------------------------------
    # EXPERIMENT 2a: 6-Fold Walk-Forward Zero-Shot V16_Fam1 on Unseen-16 (2024-01..2026-09)
    # ------------------------------------------------------------------
    exp2a_out: dict = {'skipped': bool(args.skip_wf_unseen)}
    if not args.skip_wf_unseen:
        fam1 = V16_FAMILIES[0]
        shac_cfg1 = fam1.build_shac_cfg(base_cfg)
        unseen_fold_ranges: list[tuple[int, int]] = []
        for fi, r_str in enumerate(wf_refits):
            stop_str = wf_refits[fi + 1] if fi + 1 < len(wf_refits) else wf_end_str
            u_s = int(unseen_b.timestamps.searchsorted(pd.Timestamp(r_str), side='left'))
            u_e = int(unseen_b.timestamps.searchsorted(pd.Timestamp(stop_str), side='left'))
            unseen_fold_ranges.append((u_s, u_e))

        wf_ckpt_p = Path(args.ckpt_dir) / 'V16_Fam1_unseen16_wf6_oos.npz'
        wf_sig = {
            'version': 'rl_crypto_v16_unseen16_wf6_v1',
            'family': fam1.to_dict(), 'shac_cfg': shac_cfg1.to_dict(),
            'u60_sha': bundle_60.data_sha256, 'u16_sha': bundle_16_frozen.data_sha256,
            'unseen16_sha': unseen_b.data_sha256, 'refits': list(wf_refits), 'seeds': list(seeds),
        }
        wf_loaded = None
        if wf_ckpt_p.is_file() and not args.smoke:
            with np.load(wf_ckpt_p, allow_pickle=False) as z:
                wmeta = json.loads(str(z['meta']))
                if wmeta.get('signature') == wf_sig:
                    wf_loaded = (np.asarray(z['unseen_seed_weights'], dtype=np.float32), np.asarray(z['unseen_val_gated_weights'], dtype=np.float32), wmeta)

        if wf_loaded is not None:
            wf_sw, wf_wg, wmeta = wf_loaded
            wf_elapsed = float(wmeta['elapsed_sec'])
            wf_alphas = wmeta['fold_val_alphas']
            print(f'  [Exp2a WF6 Unseen-16] Resumed from {wf_ckpt_p}', flush=True)
        else:
            t_wf = time.perf_counter()
            wf_sw = np.zeros((len(seeds), T_un, N_un), dtype=np.float32)
            wf_val_ws: list[list[np.ndarray | None]] = [[None] * len(seeds) for _ in range(len(wf_splits))]
            env_cfg1, reward_cfg1 = fam1.build_env_cfg(), fam1.build_reward_cfg()
            ram_gb = (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9) if hasattr(os, 'sysconf') else 32.0
            max_w_ram = 4 if (ram_gb >= 24.0 or not fam1.use_60_transfer) else 2
            n_workers = min(max(int(args.gpu_workers), 1), max_w_ram, len(seeds)) if (dev.type == 'cuda' and not args.smoke) else 1

            if n_workers > 1:
                t_paths = _ensure_blind_shared_panels(bundle_60, fam1, env_cfg1, 'u60')
                u16_e_paths = _ensure_blind_shared_panels(bundle_16_frozen, fam1, env_cfg1, 'u16frz')
                un_e_paths = _ensure_blind_shared_panels(unseen_b, fam1, env_cfg1, 'unseen16', btc_ref_ret1=unseen_btc_ref)
                buckets = [[] for _ in range(n_workers)]
                for si, sd in enumerate(seeds):
                    buckets[si % n_workers].append((si, int(sd)))
                ctx = mp.get_context('spawn')
                with ctx.Pool(processes=n_workers) as pool:
                    wres = pool.starmap(
                        _exp2a_wf_unseen_gpu_worker,
                        [
                            (
                                wi, bkt, fam1, shac_cfg1, wf_splits, unseen_fold_ranges,
                                Path(args.bundle_dir), Path(args.unseen16_bundle),
                                str(dev), t_paths, u16_e_paths, un_e_paths,
                            )
                            for wi, bkt in enumerate(buckets) if bkt
                        ],
                    )
                for w_tf32, chunk in wres:
                    tf32_disabled = tf32_disabled and bool(w_tf32)
                    for si, w_seed_un, w_vals, _ in chunk:
                        wf_sw[si] = w_seed_un
                        for fi, wv in enumerate(w_vals):
                            wf_val_ws[fi][si] = wv
            else:
                u16_idx_in_train = [i for i, s in enumerate(bundle_60.symbols) if s in set(bundle_16_frozen.symbols)]
                d_odd_un, d_even_un = compute_derived_physics_v15_panels_with_btc_ref(unseen_b, btc_ref_ret1=unseen_btc_ref)
                t_env = FastV15CryptoEnv(
                    bundle_60, env_cfg=env_cfg1, reward_cfg=reward_cfg1, device=dev, use_prem42_mkt_vol=fam1.use_prem42_mkt_vol,
                    train_clip_ret=0.18, train_clip_fund=0.0050, unclipped_coin_idx=u16_idx_in_train,
                )
                u16_env = FastV15CryptoEnv(bundle_16_frozen, env_cfg=env_cfg1, reward_cfg=reward_cfg1, device=dev, use_prem42_mkt_vol=fam1.use_prem42_mkt_vol)
                un_env = FastV15CryptoEnv(
                    unseen_b, env_cfg=env_cfg1, reward_cfg=reward_cfg1, device=dev, use_prem42_mkt_vol=fam1.use_prem42_mkt_vol,
                    precomputed_d_odd=d_odd_un, precomputed_d_even=d_even_un,
                )
                for si, sd in enumerate(seeds):
                    for fi, sp in enumerate(wf_splits):
                        actor, _, flog = train_cvar_shac_v15_fold_seed(
                            bundle_60, bundle_16_frozen, sp, env_cfg1, reward_cfg1, shac_cfg1,
                            seed=int(sd * 100 + fi), device=dev, train_env_cached=t_env, eval_env_cached=u16_env,
                        )
                        u_s, u_e = unseen_fold_ranges[fi]
                        w_u_seg, _ = deterministic_rollout_v15_actor(actor, un_env, t_start=u_s, t_end=u_e, cfg=shac_cfg1, record_gates=False)
                        wf_sw[si, u_s:u_e] = w_u_seg
                        wf_val_ws[fi][si] = flog.pop('w_val_oos')

            wf_wg = np.zeros((T_un, N_un), dtype=np.float32)
            wf_alphas = []
            for fi, sp in enumerate(wf_splits):
                alpha, _ = _compute_single_fold_val_alphas(wf_val_ws[fi], bundle_16_frozen, sp, fam1)
                wf_alphas.append([round(float(x), 5) for x in alpha.tolist()])
                u_s, u_e = unseen_fold_ranges[fi]
                wf_wg[u_s:u_e] = np.tensordot(alpha.astype(np.float32), wf_sw[:, u_s:u_e, :], axes=([0], [0]))

            wf_elapsed = round(time.perf_counter() - t_wf, 2)
            wmeta = {'signature': wf_sig, 'fold_val_alphas': wf_alphas, 'elapsed_sec': wf_elapsed}
            if not args.smoke:
                _save_npz_atomic(wf_ckpt_p, unseen_seed_weights=wf_sw, unseen_val_gated_weights=wf_wg, meta=np.array(json.dumps(wmeta)))

        wf_eq = np.mean(wf_sw, axis=0).astype(np.float32)
        wf_bal = apply_causal_prestagger_v6_volceil_v2(unseen_b, wf_wg, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5)
        wf_gro = apply_causal_prestagger_v6_volceil_v2(unseen_b, wf_wg, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5)

        wf_strat_mats = {
            'V16_Fam1_ZeroShot_ValGated': wf_wg,
            'V16_Fam1_ZeroShot_EqualWeight': wf_eq,
            'V16_Fam1_ZeroShot_PreStagV6_Bal8p5': wf_bal,
            'V16_Fam1_ZeroShot_PreStagV6_Grow12p0': wf_gro,
        }
        wf_btc_w = _make_btc_buyhold_weights(bundle_16_frozen, '2024-01-01', wf_end_str)
        wf_ew_w = _make_ew_benchmark_weights(unseen_b, '2024-01-01', wf_end_str)

        # Headline Window B1 (2025-09-01..2026-09-01, 1 full year with 100% live warmed OI/LSR metrics!)
        window_b1_out: dict = {'available': False}
        window_pre_metrics_out: dict = {'available': False}
        if pd.Timestamp(wf_end_str) >= pd.Timestamp('2026-09-01'):
            b1_strats = {
                k: {'metrics': eval_blind_weight_matrix(unseen_b, wm, start='2025-09-01', end='2026-09-01', pre_oos_start='2024-01-01', btc_ret_override=unseen_btc_ref, refits_in_window=('2025-07-01', '2026-01-01', '2026-07-01'))}
                for k, wm in wf_strat_mats.items()
            }
            b1_bench = {
                'BTC_BuyHold': {'metrics': eval_blind_weight_matrix(bundle_16_frozen, _make_btc_buyhold_weights(bundle_16_frozen, '2025-09-01', '2026-09-01'), start='2025-09-01', end='2026-09-01')},
                'EW_Unseen16_BuyHold': {'metrics': eval_blind_weight_matrix(unseen_b, _make_ew_benchmark_weights(unseen_b, '2025-09-01', '2026-09-01'), start='2025-09-01', end='2026-09-01', btc_ret_override=unseen_btc_ref)},
            }
            window_b1_out = {
                'available': True,
                'label': 'full_live_metrics_klines_premium_funding_oi_lsr',
                'window_start': '2025-09-01',
                'window_end': '2026-09-01',
                'strategies': b1_strats,
                'benchmarks': b1_bench,
            }
            pre_strats = {
                k: {'metrics': eval_blind_weight_matrix(unseen_b, wm, start='2024-01-01', end='2025-09-01', btc_ret_override=unseen_btc_ref)}
                for k, wm in wf_strat_mats.items()
            }
            window_pre_metrics_out = {
                'available': True,
                'label': 'price_funding_only_no_oi_metrics',
                'window_start': '2024-01-01',
                'window_end': '2025-09-01',
                'strategies': pre_strats,
            }

        exp2a_out = {
            'skipped': False,
            'family': fam1.name,
            'window_start': '2024-01-01',
            'window_end': wf_end_str,
            'metrics_note': '2025-09-01..2026-09-01 (Window B1) has 100% live warmed OI/LSR metrics; 2024-01-01..2025-09-01 is price_funding_only_no_oi_metrics',
            'refits': list(wf_refits),
            'elapsed_sec': wf_elapsed,
            'fold_u16_val_alphas': wf_alphas,
            'window_b1_full_metrics_2025_09_to_2026_09': window_b1_out,
            'window_pre_metrics_2024_01_to_2025_09_price_funding_only_no_oi_metrics': window_pre_metrics_out,
            'strategies': {
                k: {'metrics': eval_blind_weight_matrix(unseen_b, wm, start='2024-01-01', end=wf_end_str, btc_ret_override=unseen_btc_ref, refits_in_window=wf_refits)}
                for k, wm in wf_strat_mats.items()
            },
            'benchmarks': {
                'BTC_BuyHold': {'metrics': eval_blind_weight_matrix(bundle_16_frozen, wf_btc_w, start='2024-01-01', end=wf_end_str, refits_in_window=wf_refits)},
                'EW_Unseen16_BuyHold': {'metrics': eval_blind_weight_matrix(unseen_b, wf_ew_w, start='2024-01-01', end=wf_end_str, btc_ret_override=unseen_btc_ref, refits_in_window=wf_refits)},
            },
        }

    gpu_name = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
    report = {
        'version': 'rl_crypto_v16_blind_oos_audit_v1',
        'smoke': bool(args.smoke),
        'device': str(dev),
        'gpu_name': gpu_name,
        'allow_tf32_disabled': bool(tf32_disabled),
        'elapsed_sec': round(time.perf_counter() - t_all, 2),
        'seeds': list(seeds),
        'purge_bars': PURGE_BARS,
        'equivariance_probe': eq_probe_overall,
        'data_integrity': {
            'u60_frozen_sha256': bundle_60.data_sha256,
            'u16_frozen_sha256': bundle_16_frozen.data_sha256,
            'u16_forward_sha256': u16_ext.data_sha256,
            'unseen16_sha256': unseen_b.data_sha256,
            'u16_symbols': u16_ext.symbols,
            'unseen16_symbols': unseen_b.symbols,
            'unseen16_overlap_with_u60_or_u16': sorted(set(unseen_b.symbols) & (set(bundle_60.symbols) | set(bundle_16_frozen.symbols))),
            'forward_split': fwd_split.to_dict(),
            'forward_train_end_utc': str(u16_ext.timestamps[fwd_split.train_end - 1]),
            'forward_val_window_utc': [str(u16_ext.timestamps[fwd_split.val_start]), str(u16_ext.timestamps[fwd_split.val_end - 1])],
            'forward_test_window_utc': [str(u16_ext.timestamps[fwd_split.test_start]), str(u16_ext.timestamps[fwd_split.test_end - 1])],
        },
        'experiment_1_u16_true_forward_blind': {
            'families': exp1_fams_out,
            'ensembles': exp1_ens_out,
            'benchmarks': exp1_bench_out,
        },
        'experiment_2b_unseen16_double_blind_forward': {
            'families': exp2b_fams_out,
            'ensembles': exp2b_ens_out,
            'benchmarks': exp2b_bench_out,
        },
        'experiment_2a_unseen16_wf6_zeroshot_2024_2026': exp2a_out,
    }

    atomic_json_write(args.out_json, report)
    digest = hashlib.sha256(args.out_json.read_bytes()).hexdigest()
    args.out_json.with_suffix('.json.sha256').write_text(f'{digest}  {args.out_json.name}\n', encoding='utf-8')
    report['output_sha256'] = digest

    _print_scorecard(
        f'EXP 1: True Forward Blind u16 ({BLIND_FORWARD_START} .. {u16_ext.timestamps[-1].strftime("%Y-%m-%d")})',
        [(k, v['metrics']) for k, v in exp1_fams_out.items()]
        + [(k, v['metrics']) for k, v in exp1_ens_out.items()]
        + [(k, v['metrics']) for k, v in exp1_bench_out.items()],
    )
    _print_scorecard(
        f'EXP 2b: DOUBLE-BLIND Unseen-16 x Future ({BLIND_FORWARD_START} .. {unseen_b.timestamps[-1].strftime("%Y-%m-%d")})',
        [(k, v['metrics']) for k, v in exp2b_fams_out.items()]
        + [(k, v['metrics']) for k, v in exp2b_ens_out.items()]
        + [(k, v['metrics']) for k, v in exp2b_bench_out.items()],
    )
    if not exp2a_out.get('skipped'):
        if exp2a_out.get('window_b1_full_metrics_2025_09_to_2026_09', {}).get('available'):
            wb1 = exp2a_out['window_b1_full_metrics_2025_09_to_2026_09']
            _print_scorecard(
                'EXP 2a-B1 (HEADLINE FULL-METRICS): Zero-Shot V16_Fam1 on Unseen-16 (2025-09-01 .. 2026-09-01)',
                [(k, v['metrics']) for k, v in wb1['strategies'].items()]
                + [(k, v['metrics']) for k, v in wb1['benchmarks'].items()],
            )
        _print_scorecard(
            f'EXP 2a-FULL: 6-Fold Walk-Forward Zero-Shot V16_Fam1 on Unseen-16 (2024-01-01 .. {wf_end_str})',
            [(k, v['metrics']) for k, v in exp2a_out['strategies'].items()]
            + [(k, v['metrics']) for k, v in exp2a_out['benchmarks'].items()],
        )
    print(f'\nWrote {args.out_json} (SHA-256 {digest[:16]}..., elapsed={report["elapsed_sec"]}s)', flush=True)
    return report


if __name__ == '__main__':
    main()
